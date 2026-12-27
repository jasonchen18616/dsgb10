//! Native OpenAI Responses API: POST /v1/responses, GET /v1/responses/{id} and
//! POST /v1/responses/{id}/cancel.
//!
//! A Responses request is normalized into the Chat-shaped request the rest of this crate already
//! runs (`prepare` → session prefix reuse → engine → typed `Delta`s). The answer is then written in
//! OpenAI's Responses wire format: output items, a response object, and the named SSE event
//! lifecycle. Responses is stateless when `store=false`; otherwise the response object and the
//! message history are kept in a bounded in-memory store for GET, previous_response_id,
//! background and cancel.

use crate::encoding::{api_tool_name, Delta, Encoding};
use crate::history_images::{HistoryImages, ImagePool};
use crate::server::{
    admit, check_auth, collect, dump, refused, start, stream, ApiError, App, End, Finish, Wire,
};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
#[cfg(unix)]
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::task::AbortHandle;

mod tools;
use tools::{tools_from_responses, ToolIndex};

const RESPONSE_STORE_MAX: usize = 512;
const RESPONSE_STORE_TTL_S: u64 = 3600;

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Response IDs are bearer capabilities for GET/cancel; use the OS CSPRNG, not the time/counter
/// `App::random_hex` used for display-only request IDs. This mirrors anthropic message IDs.
pub(crate) fn os_random_hex(n: usize) -> std::io::Result<String> {
    let mut b = vec![0u8; (n + 1) / 2];
    #[cfg(unix)]
    std::fs::File::open("/dev/urandom")?.read_exact(&mut b)?;
    #[cfg(not(unix))]
    tokio_rustls::rustls::crypto::ring::default_provider().secure_random.fill(&mut b)
        .map_err(|_| std::io::Error::other("OS random generator failed"))?;
    Ok(hex_encode(&b)[..n].to_string())
}

// ------------------------------------------------------------------ response store

/// Persistent wire history. Each stored response adds only its own input and output; branching,
/// queued snapshots and eviction of an ancestor do not copy or invalidate the shared prefix.
#[derive(Clone, Default)]
struct History(Option<Arc<Segment>>);

struct Segment {
    previous: History,
    items: Vec<Value>,
    images: HistoryImages,
}

impl History {
    fn append(&mut self, items: Vec<Value>, images: HistoryImages) {
        if !items.is_empty() {
            let previous = std::mem::take(self);
            self.0 = Some(Arc::new(Segment { previous, items, images }));
        }
    }

    /// Flatten only for a live request, outside the store lock. Normalize one item at a time.
    fn replay(&self) -> (impl Iterator<Item = Value> + '_, HistoryImages) {
        let mut segments = Vec::new();
        let mut images = HistoryImages::default();
        let mut tail = self.0.as_deref();
        while let Some(segment) = tail {
            segments.push(segment);
            images.extend(&segment.images);
            tail = segment.previous.0.as_deref();
        }
        (segments.into_iter().rev().flat_map(|s| s.items.iter().cloned()), images)
    }
}

impl Drop for History {
    fn drop(&mut self) {
        // A single surviving descendant may own thousands of otherwise evicted turns.
        while let Some(tail) = self.0.take() {
            let Some(mut segment) = Arc::into_inner(tail) else { break };
            self.0 = segment.previous.0.take();
        }
    }
}

struct Stored {
    response: Value,
    /// The wire input items of this response and, after it finishes, its output items. A later
    /// request with `previous_response_id` starts from this list, as SGLang's `msg_store` does.
    history: History,
    abort: Option<AbortHandle>,
    last_used: u64,
}

/// Bounded in-memory Responses store. It never outlives the dsfront process.
pub struct ResponseStore {
    inner: Mutex<StoreInner>,
    images: ImagePool,
}

#[derive(Default)]
struct StoreInner {
    entries: HashMap<String, Stored>,
    order: VecDeque<String>,
}

impl ResponseStore {
    pub fn new() -> Self {
        Self { inner: Mutex::new(StoreInner::default()), images: ImagePool::default() }
    }

    fn touch(g: &mut StoreInner, id: &str) {
        if let Some(pos) = g.order.iter().position(|x| x == id) {
            g.order.remove(pos);
        }
        g.order.push_back(id.to_string());
    }

    fn gc(g: &mut StoreInner) {
        let now = unix_now();
        let expired: Vec<String> = g
            .entries
            .iter()
            .filter(|(_, e)| {
                let active = matches!(e.response.get("status").and_then(Value::as_str), Some("queued" | "in_progress"));
                !active && now.saturating_sub(e.last_used) > RESPONSE_STORE_TTL_S
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired {
            g.entries.remove(&id);
            g.order.retain(|x| x != &id);
        }
        while g.entries.len() > RESPONSE_STORE_MAX {
            let pos = g.order.iter().position(|id| {
                g.entries.get(id).is_some_and(|e| {
                    !matches!(e.response.get("status").and_then(Value::as_str), Some("queued" | "in_progress"))
                })
            });
            let Some(pos) = pos else { break };
            if let Some(id) = g.order.remove(pos) {
                g.entries.remove(&id);
            }
        }
    }

    fn insert_inner(&self, id: &str, response: Value, history: History, abort: Option<AbortHandle>) {
        let mut g = self.inner.lock().unwrap();
        let now = unix_now();
        g.entries.insert(id.to_string(), Stored { response, history, abort, last_used: now });
        Self::touch(&mut g, id);
        Self::gc(&mut g);
    }

    /// Retain a new response object (usually status queued/in_progress) and its input history.
    fn insert(&self, response: &Value, history: History, abort: Option<AbortHandle>) {
        let Some(id) = response.get("id").and_then(Value::as_str) else { return };
        self.insert_inner(id, response.clone(), history, abort);
    }

    /// GET /v1/responses/{id}: returns a clone, refreshing the LRU timestamp.
    pub fn get(&self, id: &str) -> Option<Value> {
        let mut g = self.inner.lock().unwrap();
        let v = g.entries.get(id).map(|e| e.response.clone());
        if v.is_some() {
            if let Some(e) = g.entries.get_mut(id) {
                e.last_used = unix_now();
            }
            Self::touch(&mut g, id);
        }
        v
    }

    fn history(&self, id: &str) -> Option<History> {
        self.inner.lock().unwrap().entries.get(id).map(|e| e.history.clone())
    }

    pub fn status(&self, id: &str) -> Option<String> {
        self.inner.lock().unwrap().entries.get(id).and_then(|e| e.response.get("status").and_then(Value::as_str).map(str::to_string))
    }

    /// Move a pending response to in_progress; false if it was cancelled or already terminal.
    pub fn begin(&self, id: &str) -> bool {
        let mut g = self.inner.lock().unwrap();
        let Some(e) = g.entries.get_mut(id) else { return false };
        if e.response.get("status").and_then(Value::as_str) == Some("queued") {
            e.response["status"] = json!("in_progress");
        }
        matches!(e.response.get("status").and_then(Value::as_str), Some("in_progress"))
    }

    /// Replace a pending response with its terminal object. A cancelled response is never
    /// overwritten by a late completion.
    fn complete(&self, id: &str, response: Value, history: Option<History>) -> bool {
        let output = response.get("output").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut g = self.inner.lock().unwrap();
        if let Some(e) = g.entries.get_mut(id) {
            if !matches!(e.response.get("status").and_then(Value::as_str), Some("queued" | "in_progress")) {
                return false;
            }
            e.response = response;
            if let Some(history) = history {
                e.history = history;
            }
            e.history.append(output, HistoryImages::default());
            e.last_used = unix_now();
            return true;
        }
        let Some(mut history) = history else {
            return false; // a cancelled, evicted background job must not reappear with output-only history
        };
        history.append(output, HistoryImages::default());
        let last_used = unix_now();
        g.entries.insert(id.to_string(), Stored { response, history, abort: None, last_used });
        Self::touch(&mut g, id);
        Self::gc(&mut g);
        true
    }

    pub fn set_abort(&self, id: &str, abort: AbortHandle) {
        let mut g = self.inner.lock().unwrap();
        if let Some(e) = g.entries.get_mut(id) {
            if matches!(e.response.get("status").and_then(Value::as_str), Some("queued" | "in_progress")) {
                e.abort = Some(abort);
            }
        }
    }

    /// Cancel an in-flight response. Terminal responses are returned unchanged (a second cancel is
    /// a no-op), matching SGLang. Returns the response and an optional task abort handle.
    pub fn cancel(&self, id: &str) -> Option<(Value, Option<AbortHandle>)> {
        let mut g = self.inner.lock().unwrap();
        let e = g.entries.get_mut(id)?;
        let active = matches!(e.response.get("status").and_then(Value::as_str), Some("queued" | "in_progress"));
        if active {
            e.response["status"] = json!("cancelled");
            e.response["error"] = Value::Null;
            e.last_used = unix_now();
        }
        Some((e.response.clone(), if active { e.abort.clone() } else { None }))
    }

    /// Drop a foreground response that failed before any response object was emitted. A cancelled
    /// response keeps its cancelled status.
    pub fn mark_failed_if_pending(&self, id: &str, error: Value) -> Option<Value> {
        let mut g = self.inner.lock().unwrap();
        let e = g.entries.get_mut(id)?;
        if matches!(e.response.get("status").and_then(Value::as_str), Some("queued" | "in_progress")) {
            let status = Value::String("failed".into());
            e.response["status"] = status;
            e.response["error"] = error;
        }
        Some(e.response.clone())
    }
}

/// A response envelope built from the original Responses request. `output`, `usage`, `error` and
/// `incomplete_details` are the fields that change over the response's life.
fn response_json(
    ctx: &ResponseContext,
    status: &str,
    output: Vec<Value>,
    usage: Option<Value>,
    error: Value,
    incomplete_details: Value,
) -> Value {
    let q = &ctx.request;
    let mut r = json!({
        "id": ctx.id,
        "object": "response",
        "created_at": ctx.created_at,
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "instructions": q.get("instructions").cloned().unwrap_or(Value::Null),
        "max_output_tokens": q.get("max_output_tokens").cloned().unwrap_or(Value::Null),
        "model": ctx.model,
        "output": output,
        "parallel_tool_calls": q.get("parallel_tool_calls").cloned().unwrap_or(json!(true)),
        "previous_response_id": q.get("previous_response_id").cloned().unwrap_or(Value::Null),
        "reasoning": q.get("reasoning").cloned().unwrap_or(Value::Null),
        "store": ctx.store,
        "temperature": q.get("temperature").cloned().unwrap_or(Value::Null),
        "text": q.get("text").cloned().unwrap_or(json!({"format": {"type": "text"}})),
        "tool_choice": q.get("tool_choice").cloned().unwrap_or(json!("auto")),
        "tools": q.get("tools").cloned().unwrap_or(json!([])),
        "top_p": q.get("top_p").cloned().unwrap_or(Value::Null),
        "truncation": q.get("truncation").cloned().unwrap_or(json!("disabled")),
        "usage": usage,
        "user": q.get("user").cloned().unwrap_or(Value::Null),
        "metadata": q.get("metadata").cloned().unwrap_or(json!({})),
        "background": ctx.background,
    });
    if let Some(v) = q.get("max_tool_calls").filter(|v| !v.is_null()) {
        r["max_tool_calls"] = v.clone();
    }
    if let Some(v) = q.get("service_tier").filter(|v| !v.is_null()) {
        r["service_tier"] = v.clone();
    }
    r
}

fn usage_json(u: &crate::server::Usage) -> Value {
    let cached = u.cached.min(u.prompt as u32);
    json!({
        "input_tokens": u.prompt,
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
        "output_tokens": u.completion,
        "output_tokens_details": {"reasoning_tokens": u.reasoning},
        "total_tokens": u.prompt + u.completion
    })
}

// ------------------------------------------------------------------ reasoning opaque state

const REASONING_STATE_PREFIX: &str = "dsgb10-reasoning-v1.";

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 15) as usize] as char);
    }
    s
}

fn hex_decode(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16)?;
        let lo = (b[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

/// Opaque, replayable reasoning state for `reasoning.encrypted_content`. Like SGLang's, this is an
/// encoding, not encryption: the client treats it as opaque and replays it with `store=false`.
fn encode_reasoning_state(text: &str) -> String {
    format!("{REASONING_STATE_PREFIX}{}", hex_encode(text.as_bytes()))
}

fn decode_reasoning_state(blob: &Value) -> Option<String> {
    let s = blob.as_str()?.strip_prefix(REASONING_STATE_PREFIX)?;
    let bytes = hex_decode(s)?;
    String::from_utf8(bytes).ok()
}

// ------------------------------------------------------------------ request normalization

fn bad(msg: impl Into<String>) -> ApiError {
    ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

fn a_bool(v: &Value, field: &str, default: bool) -> Result<bool, ApiError> {
    match v.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(bad(format!("{field} must be a boolean"))),
    }
}

fn a_opt_string(v: &Value, field: &str) -> Result<Option<String>, ApiError> {
    match v.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(bad(format!("{field} must be a string"))),
    }
}

// json! serializes its arguments by reference. Insert owned content directly instead of
// copying every image data URL again when wrapping a message or content part.
fn with_content(mut message: Value, content: Value) -> Value {
    message["content"] = content;
    message
}

fn label_developer_content(content: Value) -> Value {
    const LABEL: &str = "Developer instructions:\n";
    match content {
        Value::String(s) => Value::String(format!("{LABEL}{s}")),
        Value::Array(mut parts) => {
            for p in &mut parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    p["text"] = Value::String(format!("{LABEL}{t}"));
                    return Value::Array(parts);
                }
            }
            parts.insert(0, json!({"type": "text", "text": LABEL}));
            Value::Array(parts)
        }
        other => other,
    }
}

fn normalize_image(mut part: Value) -> Result<Value, String> {
    if part.get("type").and_then(Value::as_str) == Some("image_url") {
        return Ok(part);
    }
    let (url, detail) = match part.get_mut("image_url").map(Value::take) {
        Some(url @ Value::String(_)) => (url, part.get("detail").and_then(Value::as_str).unwrap_or("auto").to_string()),
        Some(Value::Object(mut o)) => {
            let u = o.remove("url").filter(Value::is_string).ok_or("input_image.image_url needs a url")?;
            let d = o.get("detail").or_else(|| part.get("detail")).and_then(Value::as_str).unwrap_or("auto").to_string();
            (u, d)
        }
        _ if part.get("file_id").is_some() => return Err("input_image.file_id is not supported; send image_url as a data URL".into()),
        _ => return Err("input_image needs image_url".into()),
    };
    let mut img = Map::new();
    img.insert("url".into(), url);
    img.insert("detail".into(), Value::String(detail));
    for k in ["min_dynamic_patch", "max_dynamic_patch"] {
        if let Some(v) = part.get_mut(k).filter(|v| !v.is_null()) {
            img.insert(k.into(), v.take());
        }
    }
    let mut out = json!({"type": "image_url"});
    out["image_url"] = Value::Object(img);
    Ok(out)
}

/// Convert one Responses content array to the chat content shape used by the encoder. OpenAI's
/// Responses spelling is `input_text`/`output_text` and `input_image`; chat is `text`/`image_url`.
fn normalize_content(content: Value) -> Result<Value, String> {
    match content {
        Value::Null => Ok(json!("")),
        Value::String(_) => Ok(content),
        Value::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for p in parts {
                let ty = p.get("type").and_then(Value::as_str).ok_or("a content part needs a string type")?;
                match ty {
                    "input_text" | "output_text" | "text" => {
                        let text = p.get("text").and_then(Value::as_str).unwrap_or("");
                        out.push(json!({"type": "text", "text": text}));
                    }
                    "input_image" | "image_url" => out.push(normalize_image(p)?),
                    "input_file" | "input_audio" | "audio" | "video" | "video_url" | "input_video" => {
                        return Err(format!("content part type '{ty}' is not supported; only text and input_image are"));
                    }
                    other => return Err(format!("unsupported content part type '{other}'")),
                }
            }
            Ok(Value::Array(out))
        }
        _ => Err("content must be a string or a list of parts".into()),
    }
}

fn custom_tool_input_payload(input: &str) -> String {
    json!({"input": input}).to_string()
}

fn decode_custom_tool_input(arguments: &str, mut m: Map<String, Value>) -> String {
    match m.remove("input") {
        Some(Value::String(s)) => s,
        Some(other) => other.to_string(),
        None if m.len() == 1 => m.into_values().next().map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).unwrap_or_default(),
        None => arguments.to_string(),
    }
}

/// SGLang's Responses adapter coerces replayed arguments to a JSON-object string: chat templates
/// parse `function.arguments` unconditionally, and clients can echo a truncated/dict-shaped value.
fn normalize_call_arguments(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Object(_)) => s.clone(),
            _ => "{}".into(),
        },
        Some(Value::Object(m)) => Value::Object(m.clone()).to_string(),
        _ => "{}".into(),
    }
}

/// A Responses tool output (function/custom output) as the content of one chat `tool` message.
/// Text alone stays a string (the old, exact shape).  When the output contains `input_image` blocks
/// (DSH's screenshot / image-reading tools) they must survive: the content becomes an ordered chat
/// content array of `text` + `image_url` parts.  Dropping them would leave the model only the text
/// file path and silently disable vision for every tool-delivered image.
fn tool_output_content(output: Value) -> Result<Value, String> {
    match output {
        Value::String(_) => Ok(output),
        Value::Null => Ok(Value::String(String::new())),
        Value::Array(parts) => {
            let mut blocks = Vec::new();
            let mut text = String::new();
            let mut any_image = false;
            let flush = |blocks: &mut Vec<Value>, text: &mut String| {
                if !text.is_empty() {
                    blocks.push(json!({"type": "text", "text": std::mem::take(text)}));
                }
            };
            for p in parts {
                match p {
                    Value::String(s) => text.push_str(&s),
                    Value::Object(ref o) => {
                        let ty = o.get("type").and_then(Value::as_str);
                        if matches!(ty, Some("input_image" | "image_url")) {
                            any_image = true;
                            flush(&mut blocks, &mut text);
                            blocks.push(normalize_image(p)?);
                        } else if let Some(t) = o.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    _ => {}
                }
            }
            if any_image {
                flush(&mut blocks, &mut text);
                Ok(Value::Array(blocks))
            } else {
                Ok(Value::String(text))
            }
        }
        other => Ok(Value::String(other.to_string())),
    }
}

fn reasoning_text_from_item(item: &Value) -> Option<String> {
    fn collect(v: Option<&Value>) -> Vec<String> {
        v.and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                    .filter(|t| !t.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }
    let mut parts = collect(item.get("summary"));
    if parts.is_empty() {
        parts = collect(item.get("content"));
    }
    if parts.is_empty() {
        if let Some(s) = decode_reasoning_state(item.get("encrypted_content").unwrap_or(&Value::Null)) {
            if !s.is_empty() {
                parts.push(s);
            }
        }
    }
    if parts.is_empty() { None } else { Some(parts.join("\n")) }
}

/// One Responses input item → zero or more chat messages.
fn normalize_input_item(mut item: Value) -> Result<Vec<Value>, String> {
    let o = item.as_object_mut().ok_or("an input item must be an object")?;
    let ty = o.get("type").and_then(Value::as_str);
    match ty {
        Some(kind @ ("function_call" | "custom_tool_call")) => {
            let call_id = o.get("call_id").or_else(|| o.get("id")).and_then(Value::as_str).ok_or_else(|| format!("{kind} needs call_id"))?;
            let name = o.get("name").and_then(Value::as_str).ok_or_else(|| format!("{kind} needs name"))?;
            let args = if kind == "custom_tool_call" {
                custom_tool_input_payload(o.get("input").and_then(Value::as_str).unwrap_or(""))
            } else {
                normalize_call_arguments(o.get("arguments"))
            };
            let mut tc = json!({"id": call_id, "type": "function", "function": {"name": name, "arguments": args}});
            if let Some(ns) = o.get("namespace").filter(|v| !v.is_null()) {
                let ns = ns.as_str().ok_or("tool call namespace must be a string")?;
                tools::validate_part(ns, "namespace")?;
                tc["namespace"] = json!(ns);
            }
            Ok(vec![json!({"role": "assistant", "content": "", "tool_calls": [tc]})])
        }
        Some("function_call_output") | Some("custom_tool_call_output") => {
            let call_id = o.get("call_id").and_then(Value::as_str).ok_or("function_call_output needs call_id")?;
            let msg = json!({"role": "tool", "tool_call_id": call_id});
            let content = tool_output_content(o.remove("output").unwrap_or(Value::Null))?;
            Ok(vec![with_content(msg, content)])
        }
        Some("reasoning") => Ok(reasoning_text_from_item(&item)
            .map(|text| vec![json!({"role": "assistant", "reasoning_content": text})])
            .unwrap_or_default()),
        Some("message") | None => {
            let content = o.remove("content").unwrap_or(Value::Null);
            let role = o.get("role").and_then(Value::as_str).ok_or("a message input item needs role")?;
            let content = normalize_content(content)?;
            match role {
                "system" | "user" => Ok(vec![with_content(json!({"role": role}), content)]),
                "assistant" => {
                    // encoding.rs's assistant branch renders content through `or_empty`, which
                    // would stringify a content-part array as Python-style JSON. Chat messages
                    // use a string; join the normalized text parts back into one.
                    let flat = match content {
                        Value::Array(parts) => Value::String(
                            parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join(""),
                        ),
                        other => other,
                    };
                    Ok(vec![with_content(json!({"role": "assistant"}), flat)])
                }
                "developer" => Ok(vec![with_content(json!({"role": "system"}), label_developer_content(content))]),
                "tool" => {
                    let id = o.get("tool_call_id").and_then(Value::as_str).ok_or("role tool needs tool_call_id")?;
                    let has_image = content.as_array().is_some_and(|p| p.iter().any(|b| b.get("type").and_then(Value::as_str) == Some("image_url")));
                    let content = if has_image {
                        content
                    } else {
                        Value::String(match content {
                            Value::String(s) => s,
                            Value::Array(parts) => parts
                                .iter()
                                .filter_map(|p| p.get("text").and_then(Value::as_str))
                                .collect::<Vec<_>>()
                                .join(""),
                            other => other.to_string(),
                        })
                    };
                    Ok(vec![with_content(json!({"role": "tool", "tool_call_id": id}), content)])
                }
                other => Err(format!("unsupported role {other:?}")),
            }
        }
        Some(other) => Err(format!("unsupported Responses input item type {other:?}")),
    }
}

fn append_content(dst: &mut Value, src: &Value) {
    if src.is_null() || src == &json!("") || src.as_array().is_some_and(|a| a.is_empty()) {
        return;
    }
    let empty = dst.is_null() || dst == &json!("") || dst.as_array().is_some_and(|a| a.is_empty());
    if empty {
        *dst = src.clone();
        return;
    }
    if let (Some(a), Some(b)) = (dst.as_str(), src.as_str()) {
        *dst = json!(format!("{a}\n\n{b}"));
        return;
    }
    fn as_parts(v: &Value) -> Vec<Value> {
        match v {
            Value::Null => Vec::new(),
            Value::String(s) => {
                if s.is_empty() { Vec::new() } else { vec![json!({"type": "text", "text": s})] }
            }
            Value::Array(a) => a.clone(),
            other => vec![other.clone()],
        }
    }
    let mut parts = as_parts(dst);
    parts.extend(as_parts(src));
    *dst = Value::Array(parts);
}

/// One Responses assistant turn is usually several input items (a reasoning item, message output,
/// one or more function_call items). They must render as one chat assistant message.
fn merge_assistant(messages: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(messages.len());
    for m in messages {
        let is_assistant = m.get("role").and_then(Value::as_str) == Some("assistant");
        if is_assistant && out.last().and_then(|p| p.get("role")).and_then(Value::as_str) == Some("assistant") {
            let prev = out.last_mut().unwrap();
            let src_content = m.get("content").cloned().unwrap_or(Value::Null);
            let dst_content = prev.get("content").cloned().unwrap_or(Value::Null);
            let mut merged = dst_content;
            append_content(&mut merged, &src_content);
            prev["content"] = merged;
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                let mut all = prev.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                all.extend(calls.iter().cloned());
                prev["tool_calls"] = Value::Array(all);
            }
            if let Some(r) = m.get("reasoning_content").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                let joined = match prev.get("reasoning_content").and_then(Value::as_str) {
                    Some(p) if !p.is_empty() => format!("{p}\n{r}"),
                    _ => r.to_string(),
                };
                prev["reasoning_content"] = json!(joined);
            }
            continue;
        }
        out.push(m);
    }
    out
}

fn coalesce_system(messages: Vec<Value>) -> Vec<Value> {
    let mut chunks: Vec<String> = Vec::new();
    let mut rest: Vec<Value> = Vec::new();
    for m in messages {
        if m.get("role").and_then(Value::as_str) == Some("system") {
            match m.get("content") {
                Some(Value::String(s)) => chunks.push(s.clone()),
                Some(Value::Array(parts)) => {
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            chunks.push(t.to_string());
                        }
                    }
                }
                _ => {}
            }
        } else {
            rest.push(m);
        }
    }
    if chunks.is_empty() {
        return rest;
    }
    let mut out = vec![json!({"role": "system", "content": chunks.join("\n\n")})];
    out.extend(rest);
    out
}

fn normalize_history(history: impl IntoIterator<Item = Value>) -> Result<Vec<Value>, ApiError> {
    let mut msgs = Vec::new();
    for (i, item) in history.into_iter().enumerate() {
        let got = normalize_input_item(item).map_err(|e| bad(format!("input[{i}]: {e}")))?;
        msgs.extend(got);
    }
    Ok(coalesce_system(merge_assistant(msgs)))
}

/// Responses text.format → the Chat response_format the encoder renders as a schema instruction.
fn text_response_format(request: &Value) -> Result<Option<Value>, ApiError> {
    let Some(text) = request.get("text").filter(|v| !v.is_null()) else { return Ok(None) };
    let obj = text.as_object().ok_or_else(|| bad("text must be an object"))?;
    let Some(format) = obj.get("format").filter(|v| !v.is_null()) else { return Ok(None) };
    let fo = format.as_object().ok_or_else(|| bad("text.format must be an object"))?;
    let ty = fo.get("type").and_then(Value::as_str).ok_or_else(|| bad("text.format.type must be a string"))?;
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(json!({"type": "json_object"}))),
        "json_schema" => {
            let name = fo.get("name").and_then(Value::as_str).ok_or_else(|| bad("text.format.name is required"))?;
            let schema = fo.get("schema").cloned().ok_or_else(|| bad("text.format.schema is required"))?;
            let mut js = Map::new();
            js.insert("name".into(), json!(name));
            if let Some(v) = fo.get("description").filter(|v| !v.is_null()) {
                js.insert("description".into(), v.clone());
            }
            js.insert("schema".into(), schema);
            if let Some(v) = fo.get("strict").filter(|v| !v.is_null()) {
                js.insert("strict".into(), v.clone());
            }
            Ok(Some(json!({"type": "json_schema", "json_schema": Value::Object(js)})))
        }
        other => Err(bad(format!("unsupported text.format.type {other:?}"))),
    }
}

/// Everything needed to turn a Responses request into the existing pipeline, and to write its
/// answer back.
struct Parsed {
    chat: Value,
    history: History,
    history_images: HistoryImages,
    stream: bool,
    background: bool,
    store: bool,
    tool_index: ToolIndex,
    wants_summary: bool,
    include_encrypted: bool,
}

impl Parsed {
    #[cfg(test)]
    fn from_request(responses: &ResponseStore, request: &mut Value) -> Result<Self, ApiError> {
        Self::from_upload(responses, request, 0)
    }

    fn from_upload(responses: &ResponseStore, request: &mut Value, excess: usize) -> Result<Self, ApiError> {
        // The response envelope never echoes input, which may contain many large data URLs.
        let input = request.as_object_mut().ok_or_else(|| bad("the request body must be a JSON object"))?.remove("input");
        let stream = a_bool(request, "stream", false)?;
        let background = a_bool(request, "background", false)?;
        let store = a_bool(request, "store", true)?;
        if background && !store {
            return Err(bad("background=true requires store=true"));
        }
        let instructions = a_opt_string(request, "instructions")?;

        let prev_id = a_opt_string(request, "previous_response_id")?;
        let mut history = if let Some(ref id) = prev_id {
            if !id.starts_with("resp_") {
                return Err(bad(format!("Invalid 'previous_response_id': '{id}'. Expected an ID that begins with 'resp_'.")));
            }
            responses.history(id).ok_or_else(|| {
                ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", format!("Response with id '{id}' not found."))
            })?
        } else {
            History::default()
        };
        let mut incoming = Vec::new();
        match input {
            Some(s @ Value::String(_)) => incoming.push(with_content(json!({"role": "user"}), s)),
            Some(Value::Array(a)) => {
                for (i, item) in a.into_iter().enumerate() {
                    if item.is_string() {
                        incoming.push(with_content(json!({"role": "user"}), item));
                    } else if item.is_object() {
                        incoming.push(item);
                    } else {
                        return Err(bad(format!("input[{i}] must be an object or string")));
                    }
                }
            }
            Some(Value::Null) | None => return Err(bad("input is required")),
            Some(_) => return Err(bad("input must be a string or a list of items")),
        }

        // Expired entries must not pin the image budget until another insert succeeds. The
        // selected prefix is already held by this request even if its store entry expires.
        if store {
            ResponseStore::gc(&mut responses.inner.lock().unwrap());
        }
        let delta = HistoryImages::compact(&mut incoming, store.then_some(&responses.images), excess)?;
        if store {
            history.append(std::mem::take(&mut incoming), delta.clone());
        }
        let (items, mut history_images) = history.replay();
        if !store { history_images.extend(&delta); }
        let mut messages = normalize_history(items.chain(incoming))?;
        if !store {
            history = History::default();
        }
        if let Some(ins) = instructions.as_deref().filter(|s| !s.is_empty()) {
            let mut all = Vec::with_capacity(messages.len() + 1);
            all.push(json!({"role": "system", "content": ins}));
            all.extend(messages);
            // instructions and developer/system input items form one leading system block.
            messages = coalesce_system(all);
        }
        if messages.is_empty() {
            return Err(bad("input contains no message"));
        }

        let (tools, tool_index) = tools_from_responses(request)?;
        let tool_choice = request.get("tool_choice").cloned().unwrap_or(json!("auto"));
        let choice_is_none = tool_choice.as_str() == Some("none");
        let named_choice = tool_index.choice(&tool_choice)?;

        let response_format = text_response_format(request)?;
        let reasoning = request.get("reasoning").and_then(Value::as_object);
        let wants_summary = reasoning.and_then(|r| r.get("summary")).is_some_and(|v| !v.is_null());
        let include_encrypted = request
            .get("include")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("reasoning.encrypted_content")));
        let wants_logprobs = request
            .get("include")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|v| v.as_str() == Some("message.output_text.logprobs")));
        if wants_logprobs && stream {
            return Err(bad("logprobs are not supported in streaming mode"));
        }
        if tool_choice.as_str() == Some("required") && tools.is_empty() {
            return Err(bad("tool_choice=\"required\" requires at least one function or custom tool"));
        }
        // dsgb10's engine has no grammar/constrained decoding hook, so SGLang-style hard
        // tool_choice enforcement is unavailable. Make the requested choice explicit to the model
        // instead of silently ignoring it. (auto needs no hint; none removes the tools in prepare.)
        let mut tool_directive: Option<String> = None;
        if !tools.is_empty() {
            if tool_choice.as_str() == Some("required") {
                tool_directive = Some("Tool choice is required: call at least one of the provided tools now; do not answer with plain text.".into());
            } else if let Some(name) = named_choice {
                tool_directive = Some(format!(
                    "Tool choice is forced: call the '{name}' tool now; do not answer with plain text."
                ));
            }
            if request.get("parallel_tool_calls").and_then(Value::as_bool) == Some(false) {
                let more = "Call at most one tool in this response.";
                tool_directive = Some(match tool_directive {
                    Some(s) => format!("{s} {more}"),
                    None => more.into(),
                });
            }
        }
        if let Some(directive) = tool_directive {
            if messages[0].get("role").and_then(Value::as_str) == Some("system") {
                let old = messages[0].get("content").and_then(Value::as_str).unwrap_or("");
                messages[0]["content"] = json!(format!("{old}\n\n{directive}"));
            } else {
                messages.insert(0, json!({"role": "system", "content": directive}));
            }
        }

        let mut chat = Map::new();
        chat.insert("messages".into(), Value::Array(messages));
        chat.insert("stream".into(), json!(stream));
        if !tools.is_empty() {
            chat.insert("tools".into(), Value::Array(tools));
        }
        if choice_is_none {
            chat.insert("tool_choice".into(), json!("none"));
        } else if tool_choice != json!("auto") && !tool_choice.is_null() {
            chat.insert("tool_choice".into(), tool_choice.clone());
        }
        if let Some(v) = request.get("max_output_tokens").filter(|v| !v.is_null()).or_else(|| request.get("max_tokens").filter(|v| !v.is_null())) {
            chat.insert("max_tokens".into(), v.clone());
        }
        for k in ["temperature", "top_p", "top_k", "seed", "stop", "chat_template_kwargs", "thinking", "parallel_tool_calls"] {
            if let Some(v) = request.get(k).filter(|v| !v.is_null()) {
                chat.insert(k.into(), v.clone());
            }
        }
        if let Some(r) = reasoning {
            // A Responses reasoning object defaults its effort to "medium" (SGLang's non-Harmony
            // contract): reasoning:{} / summary-only still asks the model to think. `none` turns
            // thinking off in prepare's existing effort/off-switch rules.
            let effort = r.get("effort").filter(|v| !v.is_null()).cloned().unwrap_or(json!("medium"));
            chat.insert("reasoning_effort".into(), effort);
            // Carry the original object too, so the Chat-side extensions reasoning.enabled and
            // reasoning.reasoning_effort keep working and explicit off-switches participate.
            chat.insert("reasoning".into(), Value::Object(r.clone()));
        }
        if let Some(rf) = response_format {
            chat.insert("response_format".into(), rf);
        }
        if wants_logprobs {
            chat.insert("logprobs".into(), json!(true));
            if let Some(v) = request.get("top_logprobs").filter(|v| !v.is_null()) {
                chat.insert("top_logprobs".into(), v.clone());
            }
        }

        Ok(Parsed { chat: Value::Object(chat), history, history_images, stream, background, store, tool_index, wants_summary, include_encrypted })
    }
}

// ------------------------------------------------------------------ response context / SSE state

struct ResponseContext {
    id: String,
    created_at: u64,
    model: String,
    request: Value,
    store: bool,
    background: bool,
    tool_index: ToolIndex,
    wants_summary: bool,
    include_encrypted: bool,
    encoding: Encoding,
    item_seed: String,
}

impl ResponseContext {
    fn new(app: &App, request: Value, parsed: &Parsed) -> Result<Self, ApiError> {
        let id = os_random_hex(32).map(|x| format!("resp_{x}")).map_err(|e| {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("could not allocate response id: {e}"))
        })?;
        let item_seed = os_random_hex(8).map_err(|e| {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", format!("could not allocate item ids: {e}"))
        })?;
        Ok(Self {
            id,
            created_at: unix_now(),
            model: app.cfg.model_name.clone(),
            request,
            store: parsed.store,
            background: parsed.background,
            tool_index: parsed.tool_index.clone(),
            wants_summary: parsed.wants_summary,
            include_encrypted: parsed.include_encrypted,
            encoding: app.cfg.encoding,
            item_seed,
        })
    }

    fn initial(&self, status: &str) -> Value {
        response_json(self, status, Vec::new(), None, Value::Null, Value::Null)
    }
}

fn push_ev(out: &mut Vec<(String, Value)>, seq: &mut u64, ty: &str, mut data: Value) {
    data["type"] = json!(ty);
    data["sequence_number"] = json!(*seq);
    *seq += 1;
    out.push((ty.to_string(), data));
}

/// The output-item state machine used by both a full (non-streaming) response and the SSE wire.
/// Tool starts reserve one ID and index but do not enter outputs (and hence replay history)
/// until the parser commits a complete invocation with the matching End.
struct ResponsesState {
    ctx: ResponseContext,
    seq: u64,
    next_id: u64,
    outputs: Vec<Value>,
    open: Option<OpenItem>,
    tool: Option<OpenTool>,
    bad_tool: bool,
    terminal: Option<Value>,
    logprobs: Option<Value>,
}

enum OpenItem {
    Reasoning { index: usize, item_id: String, text: String },
    Message { index: usize, item_id: String, text: String },
}

struct OpenTool {
    call_index: usize,
    item: Value,
    args: String,
    custom_cursor: Option<usize>,
}

impl OpenTool {
    // The shared DSML parser writes this exact prefix and escapes whole UTF-8 slices. Decode
    // only the new slice, never the growing prefix. An alternate wrapper or split escape falls
    // back to the completed object, resuming after any input already sent, not the JSON wrapper.
    const INPUT_PREFIX: &'static str = "{\"input\": \"";

    fn custom_piece(&mut self) -> Option<String> {
        let cursor = self.custom_cursor?;
        if self.args.len() <= cursor || !self.args.starts_with(Self::INPUT_PREFIX) {
            return None;
        }
        self.custom_cursor = None;
        let quoted = format!("\"{}\"", &self.args[cursor..]);
        let mut strings = serde_json::Deserializer::from_str(&quoted).into_iter::<String>();
        let piece = strings.next()?.ok()?;
        // A real (unescaped) closing quote terminates input before our synthetic quote.
        if strings.byte_offset() == quoted.len() {
            self.custom_cursor = Some(self.args.len());
        }
        if let Value::String(sent) = &mut self.item["input"] {
            sent.push_str(&piece);
        }
        Some(piece)
    }
}

impl ResponsesState {
    fn new(ctx: ResponseContext) -> Self {
        Self { ctx, seq: 0, next_id: 0, outputs: Vec::new(), open: None, tool: None, bad_tool: false, terminal: None, logprobs: None }
    }

    fn new_id(&mut self, prefix: &str) -> String {
        let n = self.next_id;
        self.next_id += 1;
        format!("{prefix}_{}{:08x}", self.ctx.item_seed, n)
    }

    fn start(&mut self, out: &mut Vec<(String, Value)>) {
        let r = self.ctx.initial("in_progress");
        push_ev(out, &mut self.seq, "response.created", json!({"response": r}));
        push_ev(out, &mut self.seq, "response.in_progress", json!({"response": r}));
    }

    fn close_open(&mut self, out: &mut Vec<(String, Value)>) {
        let Some(open) = self.open.take() else { return };
        match open {
            OpenItem::Reasoning { index, item_id, text } => {
                if self.ctx.wants_summary {
                    push_ev(out, &mut self.seq, "response.reasoning_summary_text.done", json!({
                        "item_id": item_id, "output_index": index, "summary_index": 0, "text": text
                    }));
                    push_ev(out, &mut self.seq, "response.reasoning_summary_part.done", json!({
                        "item_id": item_id, "output_index": index, "summary_index": 0,
                        "part": {"type": "summary_text", "text": text}
                    }));
                } else {
                    push_ev(out, &mut self.seq, "response.reasoning_text.done", json!({
                        "item_id": item_id, "output_index": index, "content_index": 0, "text": text
                    }));
                }
                let mut item = json!({
                    "id": item_id, "type": "reasoning", "status": "completed",
                    "summary": if self.ctx.wants_summary { json!([{"type": "summary_text", "text": text}]) } else { json!([]) },
                    "content": [{"type": "reasoning_text", "text": text}]
                });
                if self.ctx.include_encrypted {
                    item["encrypted_content"] = json!(encode_reasoning_state(&text));
                }
                push_ev(out, &mut self.seq, "response.output_item.done", json!({"output_index": index, "item": item}));
                self.outputs.push(item);
            }
            OpenItem::Message { index, item_id, text } => {
                let part = json!({
                    "type": "output_text", "text": text, "annotations": [],
                    "logprobs": self.logprobs.clone().unwrap_or(Value::Null)
                });
                push_ev(out, &mut self.seq, "response.output_text.done", json!({
                    "item_id": item_id, "output_index": index, "content_index": 0, "text": text, "logprobs": []
                }));
                push_ev(out, &mut self.seq, "response.content_part.done", json!({
                    "item_id": item_id, "output_index": index, "content_index": 0, "part": part
                }));
                let item = json!({
                    "id": item_id, "type": "message", "status": "completed", "role": "assistant", "content": [part]
                });
                push_ev(out, &mut self.seq, "response.output_item.done", json!({"output_index": index, "item": item}));
                self.outputs.push(item);
            }
        }
    }

    fn reasoning_delta(&mut self, s: String, out: &mut Vec<(String, Value)>) {
        if s.is_empty() { return; }
        if matches!(self.open, Some(OpenItem::Message { .. })) {
            self.close_open(out);
        }
        if !matches!(self.open, Some(OpenItem::Reasoning { .. })) {
            let index = self.outputs.len();
            let item_id = self.new_id("rs");
            push_ev(out, &mut self.seq, "response.output_item.added", json!({
                "output_index": index,
                "item": {"id": item_id, "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
            }));
            if self.ctx.wants_summary {
                push_ev(out, &mut self.seq, "response.reasoning_summary_part.added", json!({
                    "item_id": item_id, "output_index": index, "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""}
                }));
            }
            self.open = Some(OpenItem::Reasoning { index, item_id, text: String::new() });
        }
        let (item_id, index) = match &mut self.open {
            Some(OpenItem::Reasoning { index, item_id, text }) => {
                text.push_str(&s);
                (item_id.clone(), *index)
            }
            _ => unreachable!(),
        };
        if self.ctx.wants_summary {
            push_ev(out, &mut self.seq, "response.reasoning_summary_text.delta", json!({
                "item_id": item_id, "output_index": index, "summary_index": 0, "delta": s
            }));
        } else {
            push_ev(out, &mut self.seq, "response.reasoning_text.delta", json!({
                "item_id": item_id, "output_index": index, "content_index": 0, "delta": s
            }));
        }
    }

    fn content_delta(&mut self, s: String, out: &mut Vec<(String, Value)>) {
        if s.is_empty() { return; }
        if matches!(self.open, Some(OpenItem::Reasoning { .. })) {
            self.close_open(out);
        }
        if !matches!(self.open, Some(OpenItem::Message { .. })) {
            let index = self.outputs.len();
            let item_id = self.new_id("msg");
            push_ev(out, &mut self.seq, "response.output_item.added", json!({
                "output_index": index,
                "item": {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
            }));
            push_ev(out, &mut self.seq, "response.content_part.added", json!({
                "item_id": item_id, "output_index": index, "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []}
            }));
            self.open = Some(OpenItem::Message { index, item_id, text: String::new() });
        }
        let (item_id, index) = match &mut self.open {
            Some(OpenItem::Message { index, item_id, text }) => {
                text.push_str(&s);
                (item_id.clone(), *index)
            }
            _ => unreachable!(),
        };
        push_ev(out, &mut self.seq, "response.output_text.delta", json!({
            "item_id": item_id, "output_index": index, "content_index": 0, "delta": s, "logprobs": []
        }));
    }

    fn tool_start(&mut self, call_index: usize, name: &str, out: &mut Vec<(String, Value)>) {
        self.close_open(out);
        // Resolve against the full DSML identity before splitting off the wire namespace.
        let Some(custom) = self.ctx.tool_index.is_custom(name) else {
            self.bad_tool = true;
            return;
        };
        let (ns, name) = api_tool_name(self.ctx.encoding, name);
        let item_id = self.new_id(if custom { "ctc" } else { "fc" });
        let call_id = self.new_id("call");
        let mut item = json!({"id": item_id, "status": "in_progress", "call_id": call_id, "name": name});
        if custom {
            item["type"] = json!("custom_tool_call");
            item["input"] = json!("");
        } else {
            item["type"] = json!("function_call");
            item["arguments"] = json!("");
        }
        if let Some(ns) = ns {
            item["namespace"] = json!(ns);
        }
        push_ev(out, &mut self.seq, "response.output_item.added", json!({"output_index": self.outputs.len(), "item": item}));
        self.tool = Some(OpenTool { call_index, item, args: String::new(), custom_cursor: custom.then_some(OpenTool::INPUT_PREFIX.len()) });
    }

    fn tool_args(&mut self, i: usize, frag: String, out: &mut Vec<(String, Value)>) {
        let Some(tool) = self.tool.as_mut().filter(|t| t.call_index == i) else {
            self.bad_tool = true;
            return;
        };
        tool.args.push_str(&frag);
        let (ty, delta) = if tool.item.get("input").is_some() {
            let Some(piece) = tool.custom_piece() else { return };
            ("response.custom_tool_call_input.delta", piece)
        } else {
            ("response.function_call_arguments.delta", frag)
        };
        if !delta.is_empty() {
            push_ev(out, &mut self.seq, ty, json!({
                "item_id": tool.item["id"], "output_index": self.outputs.len(), "delta": delta
            }));
        }
    }

    fn tool_end(&mut self, i: usize, out: &mut Vec<(String, Value)>) {
        let Some(OpenTool { mut item, args, .. }) = self.tool.take().filter(|t| t.call_index == i) else {
            self.bad_tool = true;
            return;
        };
        let Ok(Value::Object(params)) = serde_json::from_str::<Value>(&args) else {
            self.bad_tool = true;
            return;
        };
        let index = self.outputs.len();
        if let Some(sent) = item.get("input").and_then(Value::as_str) {
            let payload = decode_custom_tool_input(&args, params);
            let Some(mut tail) = payload.strip_prefix(sent) else {
                self.bad_tool = true;
                return;
            };
            // Only a noncanonical or fragmented custom wrapper may need buffered replay.
            while !tail.is_empty() {
                let mut n = tail.len().min(1024);
                while !tail.is_char_boundary(n) { n -= 1; }
                push_ev(out, &mut self.seq, "response.custom_tool_call_input.delta", json!({
                    "item_id": item["id"], "output_index": index, "delta": &tail[..n]
                }));
                tail = &tail[n..];
            }
            push_ev(out, &mut self.seq, "response.custom_tool_call_input.done", json!({
                "item_id": item["id"], "output_index": index, "input": payload
            }));
            item["input"] = Value::String(payload);
        } else {
            push_ev(out, &mut self.seq, "response.function_call_arguments.done", json!({
                "item_id": item["id"], "output_index": index, "name": item["name"], "arguments": args
            }));
            item["arguments"] = Value::String(args);
        }
        item["status"] = json!("completed");
        push_ev(out, &mut self.seq, "response.output_item.done", json!({"output_index": index, "item": item}));
        self.outputs.push(item);
    }

    fn delta(&mut self, d: Delta, out: &mut Vec<(String, Value)>) {
        if self.bad_tool || self.terminal.is_some() { return; }
        if self.tool.is_some() && !matches!(&d, Delta::ToolCallArgs(..) | Delta::ToolCallEnd(_)) {
            self.bad_tool = true;
            return;
        }
        match d {
            Delta::Reasoning(s) => self.reasoning_delta(s, out),
            Delta::Content(s) => self.content_delta(s, out),
            Delta::ToolCallStart(i, name) => self.tool_start(i, &name, out),
            Delta::ToolCallArgs(i, frag) => self.tool_args(i, frag, out),
            Delta::ToolCallEnd(i) => self.tool_end(i, out),
            Delta::ToolCall(i, name, args) => {
                self.tool_start(i, &name, out);
                self.tool_args(i, args, out);
                self.tool_end(i, out);
            }
        }
    }

    fn finish(&mut self, end: &End, out: &mut Vec<(String, Value)>) -> Value {
        self.close_open(out);
        let pending = self.tool.take().is_some();
        let (status, error) = if self.bad_tool || (pending && end.finish != Finish::Length) {
            ("failed", json!({"code":"server_error", "message":"Invalid or incomplete tool invocation"}))
        } else if end.finish == Finish::Length {
            ("incomplete", Value::Null)
        } else {
            ("completed", Value::Null)
        };
        let incomplete = if status == "incomplete" { json!({"reason": "max_output_tokens"}) } else { Value::Null };
        let response = response_json(&self.ctx, status, self.outputs.clone(), Some(usage_json(&end.usage)), error, incomplete);
        push_ev(out, &mut self.seq, &format!("response.{status}"), json!({"response": response}));
        self.terminal = Some(response.clone());
        response
    }

    fn fail(&mut self, e: &ApiError, out: &mut Vec<(String, Value)>) -> Value {
        self.open = None;
        self.tool = None;
        let response = response_json(
            &self.ctx,
            "failed",
            self.outputs.clone(),
            None,
            json!({"code": "server_error", "message": e.message}),
            Value::Null,
        );
        push_ev(out, &mut self.seq, "response.failed", json!({"response": response}));
        self.terminal = Some(response.clone());
        response
    }
}

fn axum_events(v: Vec<(String, Value)>) -> Vec<Event> {
    v.into_iter().map(|(ty, data)| Event::default().event(ty).data(data.to_string())).collect()
}

/// SSE wire for the shared `stream` driver. It owns the history seed unless a queued background
/// response already holds it in the store, in which case only the output needs appending.
struct ResponsesWire {
    app: Arc<App>,
    state: ResponsesState,
    history: Option<History>, // None only if queued input is already in the store
    finished: bool,
}

impl ResponsesWire {
    fn new(app: Arc<App>, ctx: ResponseContext, history: Option<History>) -> Self {
        Self { app, state: ResponsesState::new(ctx), history, finished: false }
    }

    fn store_terminal(&mut self) {
        if !self.state.ctx.store {
            self.finished = true;
            return;
        }
        if let Some(resp) = self.state.terminal.clone() {
            self.app.responses.complete(&self.state.ctx.id, resp, self.history.take());
        }
        self.finished = true;
    }
}

impl Wire for ResponsesWire {
    fn start(&mut self, _prompt_tokens: usize) -> Vec<Event> {
        let mut ev = Vec::new();
        self.state.start(&mut ev);
        axum_events(ev)
    }

    fn delta(&mut self, d: Delta) -> Vec<Event> {
        let mut ev = Vec::new();
        self.state.delta(d, &mut ev);
        axum_events(ev)
    }

    fn finish(&mut self, end: &End) -> Vec<Event> {
        let mut ev = Vec::new();
        self.state.finish(end, &mut ev);
        self.store_terminal();
        axum_events(ev)
    }

    fn error(&mut self, e: &ApiError) -> Vec<Event> {
        let mut ev = Vec::new();
        self.state.fail(e, &mut ev);
        self.store_terminal();
        axum_events(ev)
    }
}

impl Drop for ResponsesWire {
    fn drop(&mut self) {
        if !self.finished {
            self.app.responses.mark_failed_if_pending(
                &self.state.ctx.id,
                json!({"code": "server_error", "message": "client disconnected"}),
            );
        }
    }
}

// ------------------------------------------------------------------ HTTP handlers

fn response_err(e: ApiError) -> Response {
    e.response()
}

pub async fn retrieve(State(app): State<Arc<App>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return response_err(e);
    }
    if !id.starts_with("resp_") {
        return bad(format!("Invalid 'response_id': '{id}'. Expected an ID that begins with 'resp_'.")).response();
    }
    match app.responses.get(&id) {
        Some(v) => (StatusCode::OK, [("content-type", "application/json")], v.to_string()).into_response(),
        None => ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", format!("Response with id '{id}' not found.")).response(),
    }
}

pub async fn cancel(State(app): State<Arc<App>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return response_err(e);
    }
    if !id.starts_with("resp_") {
        return bad(format!("Invalid 'response_id': '{id}'. Expected an ID that begins with 'resp_'.")).response();
    }
    let Some((value, abort)) = app.responses.cancel(&id) else {
        return ApiError::new(StatusCode::NOT_FOUND, "invalid_request_error", format!("Response with id '{id}' not found.")).response();
    };
    if let Some(abort) = abort {
        abort.abort();
    }
    (StatusCode::OK, [("content-type", "application/json")], value.to_string()).into_response()
}

pub async fn create(State(app): State<Arc<App>>, headers: HeaderMap, body: axum::body::Body) -> Response {
    let (body, excess, permit) = match crate::server::upload(&app, &headers, body).await {
        Ok(x) => x,
        Err(e) => return response_err(e),
    };
    let received_at = std::time::Instant::now();
    let mut request: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad(format!("invalid JSON: {e}")).response(),
    };
    drop(body);
    // Parsing consumes input; only --dump-dir needs a second copy of the original request.
    let record = app.cfg.dump_dir.as_ref().map(|_| request.clone());
    let mut parsed = match Parsed::from_upload(&app.responses, &mut request, excess) {
        Ok(p) => p,
        Err(e) => return response_err(e),
    };
    if parsed.tool_index.grouped && !app.cfg.encoding.is_1017_plus() {
        return bad("namespace tools require --encoding 1017 or 1214").response();
    }
    drop(permit);

    // A background request should return a queued response object before waiting for the gate.
    // The stream flag is the only switch admit uses to avoid waiting at the gate, so borrow it
    // for submission and restore the non-stream pipeline flag below.
    let mut admit_chat = parsed.chat.take();
    if parsed.background && !parsed.stream {
        admit_chat["stream"] = json!(true);
    }
    let admitted = match admit(&app, admit_chat, record, received_at).await {
        Ok(a) => a,
        Err(e) => return response_err(e),
    };
    let mut p = admitted.p;
    let pass = admitted.pass;
    let record = admitted.req;
    let ctx = match ResponseContext::new(&app, request, &parsed) {
        Ok(c) => c,
        Err(e) => return response_err(e),
    };
    p.history_images = parsed.history_images;
    let history = parsed.history;

    if parsed.background && !parsed.stream {
        p.stream = false;
        let queued = ctx.initial("queued");
        // background=true requires store=true. Keep the input visible for replay while queued.
        app.responses.insert(&queued, history, None);
        let id = ctx.id.clone();
        let app2 = app.clone();
        let handle = tokio::spawn(async move {
            let pass = match pass {
                Some(p) => p,
                None => match app2.gate.enter(&app2.engine).await {
                    Ok(p) => p,
                    Err(r) => {
                        let e = refused(r);
                        let mut wire = ResponsesWire::new(app2.clone(), ctx, None);
                        let _ = wire.error(&e);
                        return;
                    }
                },
            };
            if !app2.responses.begin(&ctx.id) {
                return; // cancelled before the worker got the gate
            }
            let mut wire = ResponsesWire::new(app2.clone(), ctx, None);
            let mut gen = match start(&app2, &p, pass, received_at).await {
                Ok(g) => g,
                Err(e) => {
                    let _ = wire.error(&e);
                    return;
                }
            };
            dump(&app2, &record, &p, &gen);
            drop((record, p));
            let (deltas, end) = match collect(&mut gen).await {
                Ok(x) => x,
                Err(e) => {
                    let _ = wire.error(&e);
                    return;
                }
            };
            for d in deltas {
                let _ = wire.delta(d);
            }
            let _ = wire.finish(&end);
        });
        app.responses.set_abort(&id, handle.abort_handle());
        return (StatusCode::OK, [("content-type", "application/json")], queued.to_string()).into_response();
    }

    let mut wire = ResponsesWire::new(app.clone(), ctx, Some(history));
    if parsed.stream {
        return stream(app, p, record, pass, received_at, wire);
    }

    // Foreground errors do not expose a response ID. Do not retain an unreachable history
    // (or its image budget) on validation, prefill or decode failure.
    let mut gen = match start(&app, &p, pass.expect("a non-stream request passed the gate"), received_at).await {
        Ok(g) => g,
        Err(e) => return response_err(e),
    };
    dump(&app, &record, &p, &gen);
    drop((record, p));
    let (deltas, end) = match collect(&mut gen).await {
        Ok(x) => x,
        Err(e) => return response_err(e),
    };
    if !crate::server::gen_token_logprobs(&gen).is_empty() {
        wire.state.logprobs = Some(Value::Array(crate::server::gen_token_logprobs(&gen).to_vec()));
    }
    for d in deltas {
        let _ = wire.delta(d);
    }
    let _ = wire.finish(&end);
    let response = wire.state.terminal.clone().unwrap_or(Value::Null);
    (StatusCode::OK, [("content-type", "application/json")], response.to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> Value {
        json!({
            "model": "m",
            "input": "hello",
            "max_output_tokens": 9,
            "reasoning": {"effort": "low"},
            "include": ["reasoning.encrypted_content"]
        })
    }

    #[test]
    fn reasoning_state_round_trips() {
        let text = "a thought with\nnewlines and 中文";
        let blob = encode_reasoning_state(text);
        assert_eq!(decode_reasoning_state(&json!(blob)), Some(text.to_string()));
        assert_eq!(decode_reasoning_state(&json!("wrong")), None);
    }

    #[test]
    fn input_items_become_chat_messages() {
        let hist = vec![
            json!({"role": "developer", "content": [{"type":"input_text", "text": "be exact"}]}),
            json!({"role": "user", "content": [{"type":"input_text","text":"see"}, {"type":"input_image","image_url":"data:image/png;base64,QUJD"}]}),
            json!({"type":"reasoning", "summary": [{"type":"summary_text","text":"thinking"}], "content": []}),
            json!({"type":"message", "role":"assistant", "content":[{"type":"output_text","text":"calling"}]}),
            json!({"type":"function_call", "call_id":"call_1", "name":"lookup", "arguments":"{\"q\":1}"}),
            json!({"type":"function_call_output", "call_id":"call_1", "output":"found"}),
        ];
        let msgs = normalize_history(hist).unwrap();
        assert_eq!(msgs[0], json!({"role":"system", "content":"Developer instructions:\nbe exact"}));
        assert_eq!(msgs[1]["content"][1]["type"], "image_url");
        assert_eq!(msgs[1]["content"][1]["image_url"]["detail"], "auto");
        assert_eq!(msgs[2]["reasoning_content"], "thinking");
        assert_eq!(msgs[2]["content"], json!("calling"));
        assert_eq!(msgs[2]["tool_calls"][0]["id"], "call_1");
        assert_eq!(msgs[3], json!({"role":"tool","tool_call_id":"call_1","content":"found"}));
        // instructions and a developer item are one leading system block
        assert_eq!(
            coalesce_system({
                let mut v = vec![json!({"role":"system","content":"top"})];
                v.extend(msgs.clone());
                v
            })[0]["content"],
            "top\n\nDeveloper instructions:\nbe exact"
        );
    }

    #[test]
    fn tools_and_text_format_convert() {
        let (tools, index) = tools_from_responses(&json!({"tools": [
            {"type":"function", "name":"f", "description":"d", "parameters":{"type":"object"}, "strict": true},
            {"type":"custom", "name":"c", "description":"raw input", "format":{"type":"grammar","syntax":"lark","definition":"start: /.+/"}}
        ]})).unwrap();
        assert_eq!(index.is_custom("c"), Some(true));
        assert_eq!(tools[0]["function"]["strict"], json!(true));
        assert_eq!(tools[1]["function"]["parameters"]["required"], json!(["input"]));
        assert_eq!(index.is_custom("f"), Some(false));
        assert!(tools_from_responses(&json!({"tools":[{"type":"web_search"}]})).is_err());
        assert_eq!(
            text_response_format(&json!({"text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object"}}}})).unwrap().unwrap()["json_schema"]["name"],
            json!("x")
        );
        assert_eq!(text_response_format(&json!({"text":{"format":{"type":"text"}}})).unwrap(), None);
    }

    #[test]
    fn grouped_tools_preserve_order_schema_echo_and_exact_prompt() {
        use crate::encoding::{encode_messages, EncodeOptions, ThinkingMode};
        let store = ResponseStore::new();
        let f = json!({"type":"function","name":"read","description":"Read data.",
            "strict":true,"parameters":{"type":"object","properties":{"key":{"type":"string"}}}});
        let mut request = json!({"input":"go", "tools":[
            {"type":"namespace","name":"fs","description":"File tools.","tools":[f,
                {"type":"custom","name":"apply","format":{"type":"grammar","syntax":"lark","definition":"start: /.+/"}}]},
            f, {"type":"namespace","name":"db","description":"Database tools.","tools":[f]}],
            "tool_choice":{"type":"function","namespace":"db","name":"read"}});
        let original = request["tools"].clone();
        let parsed = Parsed::from_request(&store, &mut request).unwrap();
        assert_eq!(request["tools"], original);
        let ts = parsed.chat["tools"].as_array().unwrap();
        assert_eq!(ts.len(), 4);
        assert_eq!(ts[0]["function"]["parameters"], f["parameters"]);
        assert_eq!(ts[0]["function"]["strict"], true);
        assert!(ts[1]["function"]["description"].as_str().unwrap().contains("lark grammar"));
        assert_eq!(ts[2]["function"]["name"], "read");
        assert!(parsed.chat["messages"][0]["content"].as_str().unwrap().contains("'db::read'"));
        let mut flat = f.clone();
        flat["namespace"] = json!({"name":"fs","description":"File tools."});
        let (flat, _) = tools_from_responses(&json!({"tools":[flat]})).unwrap();
        for encoding in [Encoding::V41_1017, Encoding::V41_1214] {
            let opt = EncodeOptions { encoding, ..EncodeOptions::new(ThinkingMode::Chat) };
            let prompt = |decls: &[Value]| encode_messages(&[json!({"role":"system","content":"","tools":decls}),
                json!({"role":"user","content":"go"})], &opt).unwrap().0;
            assert_eq!(prompt(&ts[..1]), prompt(&flat));
            let full = prompt(ts);
            assert!(full.contains("File tools.\\nRead data."));
            assert!(full.find("fs::read").unwrap() < full.find("fs::apply").unwrap());
            assert!(full.find("fs::apply").unwrap() < full.find("db::read").unwrap());
        }
    }

    #[test]
    fn namespace_calls_do_not_collide_or_lose_identity_on_replay() {
        let store = ResponseStore::new();
        let mut req = json!({"input":"use both", "tools":[
            {"type":"namespace","name":"a","tools":[{"type":"custom","name":"read"}]},
            {"type":"namespace","name":"b","tools":[{"type":"function","name":"read"}]},
            {"type":"function","name":"read"}]});
        let p = Parsed::from_request(&store, &mut req).unwrap();
        let mut st = tool_state();
        st.ctx.encoding = Encoding::V41_1214;
        st.ctx.request = req;
        st.ctx.tool_index = p.tool_index;
        let mut ev = Vec::new();
        st.start(&mut ev);
        for (i, name) in ["a::read", "b::read", "read"].iter().enumerate() {
            st.delta(Delta::ToolCall(i, (*name).into(), r#"{"input":"hello"}"#.into()), &mut ev);
        }
        let r = st.finish(&tool_end(Finish::ToolCalls), &mut ev);
        let calls = &r["output"];
        assert_eq!(r["status"], "completed");
        assert_eq!(calls[0]["type"], "custom_tool_call");
        assert_eq!(calls[0]["namespace"], "a");
        assert_eq!(calls[0]["input"], "hello");
        assert_eq!(calls[1]["type"], "function_call");
        assert_eq!(calls[1]["namespace"], "b");
        assert_eq!(calls[2]["type"], "function_call");
        assert!(calls[2].get("namespace").is_none());
        assert!(store.complete("resp_tools", r.clone(), Some(p.history)));
        let mut next = json!({"previous_response_id":"resp_tools", "input":[
            {"type":"custom_tool_call_output","call_id":calls[0]["call_id"],"output":"ok"},
            {"type":"function_call_output","call_id":calls[1]["call_id"],"output":"ok"},
            {"type":"function_call_output","call_id":calls[2]["call_id"],"output":"ok"}]});
        let next = Parsed::from_request(&store, &mut next).unwrap();
        for i in 0..3 {
            let tc = &next.chat["messages"][1]["tool_calls"][i];
            assert_eq!(tc["function"]["name"], "read");
            assert_eq!(tc["namespace"], calls[i]["namespace"]);
            assert_eq!(tc["id"], calls[i]["call_id"]);
            assert_eq!(tc["function"]["arguments"], r#"{"input":"hello"}"#);
        }
    }

    #[test]
    fn namespace_validation_and_choice_never_guess_between_groups() {
        let f = json!({"type":"function", "name":"run"});
        let group = |name: &str, tools: Value| json!({"type":"namespace", "name":name, "tools":tools});
        let a = group("a", json!([f]));
        let b = group("b", json!([f]));
        let parse = |tools: Value, choice: Value| Parsed::from_request(&ResponseStore::new(),
            &mut json!({"input":"go", "tools":tools, "tool_choice":choice}));
        let both = json!([a,b]);
        assert!(parse(both.clone(), f.clone()).is_err());
        assert!(parse(both.clone(), json!({"type":"function","namespace":"c","name":"run"})).is_err());
        assert!(parse(both.clone(), json!({"type":"custom","namespace":"a","name":"run"})).is_err());
        assert!(parse(both.clone(), json!({"type":"function","name":"a::run"})).is_ok());
        assert!(parse(json!([a,b,f]), f.clone()).is_ok());
        for ts in [json!([a,a]),json!([a,{"type":"custom","name":"a::run"}]),
            json!([group("bad::ns", json!([f]))]),json!([group("a", json!([]))]),
            json!([group("a", json!([{"type":"function","name":"b::run"}]))]),
            json!([group("a", json!([{"type":"function","name":"run","namespace":"b"}]))]),
            json!([group("a", json!([{"type":"namespace","name":"b","tools":[f]}]))]),
            json!([group("a", json!([{"type":"function","name":"run","defer_loading":true}]))]),
            json!([{"type":"namespace","name":"a","description":"x".repeat(2<<20),"tools":[f,f]}])] {
            assert!(parse(ts, json!("auto")).is_err());
        }
        for name in ["run", "other::run", "a::bad"] {
            let mut st = tool_state();
            st.ctx.tool_index = parse(both.clone(), json!("auto")).unwrap().tool_index;
            let mut ev = Vec::new();
            st.delta(Delta::ToolCall(0, name.into(), "{}".into()), &mut ev);
            let r = st.finish(&tool_end(Finish::ToolCalls), &mut ev);
            assert_eq!(r["status"], "failed");
            assert_eq!(r["output"], json!([]));
            assert!(!ev.iter().any(|(ty, _)| ty.starts_with("response.output_item")));
        }
    }

    #[test]
    fn function_call_output_keeps_images_in_order() {
        let hist = vec![
            json!({"type":"function_call", "call_id":"call_img", "name":"read_image", "arguments":"{}"}),
            json!({"type":"function_call_output", "call_id":"call_img", "output":[
                {"type":"input_text", "text":"<path>screenshot.png</path>"},
                {"type":"input_image", "image_url":"data:image/png;base64,QUJD"},
                {"type":"input_image", "image_url":{"url":"data:image/png;base64,REVG","detail":"high"}}
            ]}),
            json!({"type":"function_call_output", "call_id":"call_txt", "output":[
                {"type":"input_text", "text":"plain "}, {"type":"input_text", "text":"text"}
            ]}),
        ];
        let msgs = normalize_history(hist).unwrap();
        assert_eq!(msgs[0]["tool_calls"][0]["id"], "call_img");
        let imgs = msgs[1]["content"].as_array().unwrap();
        assert_eq!(imgs[0], json!({"type":"text", "text":"<path>screenshot.png</path>"}));
        assert_eq!(imgs[1]["type"], "image_url");
        assert_eq!(imgs[1]["image_url"]["url"], "data:image/png;base64,QUJD");
        assert_eq!(imgs[2]["type"], "image_url");
        assert_eq!(imgs[2]["image_url"]["detail"], "high");
        // A tool output without an image keeps the previous string content exactly.
        assert_eq!(msgs[2]["content"], "plain text");
        // role:"tool" message content arrays also keep their image blocks.
        let m = normalize_input_item(json!({"type":"message", "role":"tool", "tool_call_id":"c",
            "content":[{"type":"input_text","text":"see"}, {"type":"input_image","image_url":"data:image/png;base64,QUJD"}]})).unwrap();
        assert_eq!(m[0]["content"][1]["image_url"]["url"], "data:image/png;base64,QUJD");
    }

    #[test]
    fn stateless_images_move_into_chat_without_copying_urls() {
        let mut request = json!({"store":false, "stream":true, "input":[
            {"role":"user", "content":[{"type":"input_image", "image_url":"data:image/png;base64,QUJD"}]},
            {"type":"function_call_output", "call_id":"c", "output":[
                "before", {"type":"input_image", "image_url":{"url":"data:image/png;base64,REVG"},
                    "detail":"high", "min_dynamic_patch":1, "max_dynamic_patch":4}, "after"
            ]}
        ]});
        let user_url = request["input"][0]["content"][0]["image_url"].as_str().unwrap().as_ptr();
        let tool_url = request["input"][1]["output"][1]["image_url"]["url"].as_str().unwrap().as_ptr();
        let parsed = Parsed::from_request(&ResponseStore::new(), &mut request).unwrap();
        assert!(parsed.history.0.is_none());
        assert!(request.get("input").is_none());
        let msgs = &parsed.chat["messages"];
        assert_eq!(msgs[0]["content"][0]["image_url"]["url"].as_str().unwrap().as_ptr(), user_url);
        let blocks = &msgs[1]["content"];
        assert_eq!(blocks[0]["text"], "before");
        assert_eq!(blocks[1]["image_url"]["url"].as_str().unwrap().as_ptr(), tool_url);
        assert_eq!(blocks[1]["image_url"]["detail"], "high");
        assert_eq!(blocks[1]["image_url"]["min_dynamic_patch"], 1);
        assert_eq!(blocks[1]["image_url"]["max_dynamic_patch"], 4);
        assert_eq!(blocks[2]["text"], "after");
    }

    #[test]
    fn queued_history_replays_compact_input_and_appends_output_once() {
        let store = ResponseStore::new();
        let mut request = json!({"background":true, "input":[
            {"type":"custom_tool_call_output", "call_id":"c", "output":[
                {"type":"input_image", "image_url":"data:image/png;base64,QUJD"}
            ]}
        ]});
        let mut input = request["input"][0].clone();
        let parsed = Parsed::from_request(&store, &mut request).unwrap();
        let record = parsed.chat["messages"][0]["content"][0]["image_url"].clone();
        assert!(record["url"].as_str().unwrap().starts_with("ds-internal:"));
        input["output"][0]["image_url"] = record["url"].clone();
        store.insert(&json!({"id":"resp_a", "status":"queued"}), parsed.history, None);
        drop(parsed.history_images);
        let queued = store.history("resp_a").unwrap();
        assert_eq!(queued.replay().0.collect::<Vec<_>>(), vec![input.clone()]);
        assert!(store.begin("resp_a"));
        let output = json!({"type":"message", "role":"assistant", "content":"answer"});
        let terminal = json!({"status":"completed", "output":[output]});
        assert!(store.complete("resp_a", terminal.clone(), None));
        assert!(!store.complete("resp_a", terminal.clone(), None));
        assert_eq!(queued.replay().0.count(), 1); // a prior snapshot did not grow in place
        let mut next = json!({"store":false, "previous_response_id":"resp_a", "input":"next"});
        let parsed = Parsed::from_request(&store, &mut next).unwrap();
        let msgs = &parsed.chat["messages"];
        assert_eq!(msgs[0]["content"][0]["image_url"], record);
        assert_eq!(parsed.history_images.resolve(&record).unwrap().unwrap().as_slice(), b"ABC");
        assert_eq!(msgs[1]["content"], "answer");
        assert_eq!(msgs[2]["content"], "next");
        assert!(parsed.history.0.is_none());
        assert_eq!(store.history("resp_a").unwrap().replay().0.collect::<Vec<_>>(), vec![input, output]);
        assert!(!store.complete("resp_evicted", terminal, None));
        assert!(store.get("resp_evicted").is_none());
    }

    #[test]
    fn stored_images_keep_order_and_scope_across_tool_outputs() {
        let store = ResponseStore::new();
        let mut request = json!({"input":[
            {"role":"user", "content":[{"type":"input_image", "image_url":"data:image/png;base64,QUJD"}]},
            {"type":"function_call_output", "call_id":"c", "output":[
                "before", {"type":"input_image", "image_url":{"url":"data:image/png;base64,REVG", "detail":"high"},
                    "min_dynamic_patch":1,"max_dynamic_patch":4}, "after",
                {"type":"image_url", "image_url":"https://example.org/image"}
            ]},
            {"role":"tool", "tool_call_id":"t", "content":[
                {"type":"image_url", "image_url":{"url":"data:image/jpeg;base64,QUJD"}}
            ]}
        ]});
        let parsed = Parsed::from_request(&store, &mut request).unwrap();
        assert!(!parsed.chat.to_string().contains("base64"));
        assert!(parsed.history.replay().0.all(|item| !item.to_string().contains("base64")));
        let msgs = parsed.chat["messages"].as_array().unwrap();
        let tool = &msgs[1]["content"];
        assert_eq!(tool[0]["text"], "before");
        assert_eq!(tool[1]["image_url"]["detail"], "high");
        assert_eq!(tool[1]["image_url"]["max_dynamic_patch"], 4);
        assert_eq!(tool[2]["text"], "after");
        let (_, records) = crate::encoding::process_image_messages(msgs).unwrap();
        assert_eq!(records.len(), 4);
        let images = &parsed.history_images;
        let a = images.resolve(&records[0]).unwrap().unwrap();
        assert_eq!(a.as_slice(), b"ABC");
        assert_eq!(images.resolve(&records[1]).unwrap().unwrap().as_slice(), b"DEF");
        assert_eq!(records[2]["url"], "https://example.org/image");
        assert!(images.resolve(&records[2]).unwrap().is_none());
        assert!(Arc::ptr_eq(&a, &images.resolve(&records[3]).unwrap().unwrap()));
        assert!(store.complete("resp_a", json!({"status":"completed"}), Some(parsed.history)));
        let other = Parsed::from_request(&store, &mut json!({"input":"unrelated"})).unwrap();
        assert!(other.history_images.resolve(&records[0]).is_err());
        for store_flag in [true, false] {
            // Even a valid URL in the selected prefix cannot be supplied as a fresh image.
            let mut forged = json!({"store":store_flag,"previous_response_id":"resp_a", "input":[
                {"type":"custom_tool_call_output","call_id":"t","output":[
                    {"type":"image_url","image_url":{"url":records[0]["url"]}}
                ]}
            ]});
            let err = Parsed::from_request(&store, &mut forged).err().unwrap();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn cancellation_and_eviction_release_only_unreferenced_images() {
        let store = ResponseStore::new();
        let mut request = json!({"background":true,"input":[
            {"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,QUJD"}]}
        ]});
        let parsed = Parsed::from_request(&store, &mut request).unwrap();
        let record = parsed.chat["messages"][0]["content"][0]["image_url"].clone();
        let weak = Arc::downgrade(&parsed.history_images.resolve(&record).unwrap().unwrap());
        store.insert(&json!({"id":"resp_a", "status":"queued"}), parsed.history, None);
        drop(parsed.history_images);
        let child = Parsed::from_request(&store, &mut json!({"previous_response_id":"resp_a","input":"next"})).unwrap();
        let tail = child.history.0.as_ref().unwrap();
        assert_eq!(tail.items.len(), 1);
        assert!(Arc::ptr_eq(tail.previous.0.as_ref().unwrap(), store.history("resp_a").unwrap().0.as_ref().unwrap()));
        assert_eq!(store.cancel("resp_a").unwrap().0["status"], "cancelled");
        assert!(!store.begin("resp_a"));
        assert!(!store.complete("resp_a", json!({"status":"completed"}), None));
        store.inner.lock().unwrap().entries.get_mut("resp_a").unwrap().last_used = 0;
        assert!(store.complete("resp_b", json!({"status":"completed"}), Some(child.history)));
        drop(child.history_images);
        assert!(store.get("resp_a").is_none());
        let active = Parsed::from_request(&store, &mut json!({"previous_response_id":"resp_b","store":false,"input":"more"})).unwrap();
        {
            let mut g = store.inner.lock().unwrap();
            g.entries.get_mut("resp_b").unwrap().last_used = 0;
            ResponseStore::gc(&mut g);
        }
        assert!(store.get("resp_b").is_none());
        assert_eq!(active.history_images.resolve(&record).unwrap().unwrap().as_slice(), b"ABC");
        drop(active);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn deep_history_replays_and_drops_iteratively() {
        let mut history = History::default();
        for n in 0..10_000 {
            history.append(vec![Value::from(n)], HistoryImages::default());
        }
        assert!(history.replay().0.eq((0..10_000).map(Value::from)));
    }

    fn tool_state() -> ResponsesState {
        ResponsesState::new(ResponseContext {
            id: "resp_tools".into(), created_at: 1, model: "m".into(), request: req(),
            store: true, background: true, tool_index: tools_from_responses(&json!({"tools":[{"type":"custom","name":"patch"}]})).unwrap().1,
            wants_summary: false, include_encrypted: false, encoding: Encoding::V41_1017, item_seed: "seed".into(),
        })
    }

    fn tool_end(finish: Finish) -> End {
        End { finish, usage: crate::server::Usage { prompt: 9, cached: 3, completion: 4, reasoning: 1 }, stop_sequence: None }
    }

    #[test]
    fn dsml_streams_function_and_custom_before_end_and_replays_queued_history() {
        use crate::encoding::{render_tool_calls, ControlMarker, StreamParser, ThinkingMode, DSML, EOS};
        let store = ResponseStore::new();
        let mut st = tool_state();
        let input = Parsed::from_request(&store, &mut req()).unwrap();
        store.insert(&st.ctx.initial("queued"), input.history, None);
        assert!(store.begin("resp_tools"));
        let payload = "前🙂\"\\\n\u{0001}尾";
        let calls = render_tool_calls(&[
            (json!("fs::write"), json!({"file":"名字", "n":3})),
            (json!("patch"), json!({"input":payload})),
        ]);
        let text = format!("go{calls}{EOS}");
        let mut p = StreamParser::with_tools_streaming(ThinkingMode::Chat, true, true);
        let mut ev = Vec::new();
        st.start(&mut ev);
        let mut deltas = Vec::new();
        for (i, ch) in text.char_indices() {
            let s = &text[i..];
            let markers: &[(usize, ControlMarker)] = if s.starts_with(DSML) { &[(0, ControlMarker::Dsml)] }
                else if s.starts_with(EOS) { &[(0, ControlMarker::Eos)] } else { &[] };
            p.push_marked(&s[..ch.len_utf8()], markers, &mut deltas);
            for d in deltas.drain(..) { st.delta(d, &mut ev); }
            if ch == '名' || ch == '前' {
                assert_eq!(ev.last().unwrap().1["delta"], json!(ch.to_string()));
                assert_eq!(p.tool_calls_seen(), if ch == '名' { 0 } else { 1 });
                assert_eq!(store.history("resp_tools").unwrap().replay().0.count(), 1);
            }
        }
        p.finish(&mut deltas);
        assert!(p.saw_eos && deltas.is_empty() && !p.tool_call_incomplete());
        let result = st.finish(&tool_end(Finish::ToolCalls), &mut ev);
        assert_eq!(result["status"], "completed");
        assert_eq!(result["usage"]["total_tokens"], 13);
        assert_eq!(result["output"][1]["namespace"], "fs");
        assert_eq!(result["output"][2]["input"], payload);
        for (index, kind, field) in [(1usize,"function_call_arguments","arguments"), (2,"custom_tool_call_input","input")] {
            let item = &result["output"][index];
            let events: Vec<_> = ev.iter().filter(|(_, v)| v["output_index"] == json!(index)).collect();
            let added = &events[0].1["item"];
            assert_eq!(added["status"], "in_progress");
            assert_eq!(added["id"], item["id"]);
            assert_eq!(added["call_id"], item["call_id"]);
            let mut joined = String::new();
            assert!(events.len() > 4);
            for (ty, data) in &events[1..events.len() - 2] {
                assert_eq!(ty, &format!("response.{kind}.delta"));
                assert_eq!(data["item_id"], item["id"]);
                joined.push_str(data["delta"].as_str().unwrap());
            }
            let done = events[events.len() - 2];
            assert_eq!(done.0, format!("response.{kind}.done"));
            assert_eq!(done.1[field], joined);
            assert_eq!(item[field], joined);
            assert_eq!(events.last().unwrap().1["item"], *item);
        }
        for (i, (_, v)) in ev.iter().enumerate() { assert_eq!(v["sequence_number"], json!(i)); }
        assert!(store.complete("resp_tools", result.clone(), None));
        assert!(!store.complete("resp_tools", result.clone(), None));
        let mut next = json!({"previous_response_id":"resp_tools", "input":[
            {"type":"function_call_output", "call_id":result["output"][1]["call_id"], "output":"ok"},
            {"type":"custom_tool_call_output", "call_id":result["output"][2]["call_id"], "output":"ok"}
        ]});
        let next = Parsed::from_request(&store, &mut next).unwrap();
        let replay = &next.chat["messages"][1]["tool_calls"];
        assert_eq!(replay.as_array().unwrap().len(), 2);
        assert_eq!(replay[0]["id"], result["output"][1]["call_id"]);
        assert_eq!(replay[0]["function"]["arguments"], result["output"][1]["arguments"]);
        assert_eq!(replay[1]["function"]["arguments"], custom_tool_input_payload(payload));
    }

    #[test]
    fn split_custom_escape_falls_back_without_duplicate_prefix() {
        let mut st = tool_state();
        let mut ev = Vec::new();
        st.delta(Delta::ToolCallStart(0, "patch".into()), &mut ev);
        let tail = "色".repeat(1000);
        for frag in ["{\"input\": \"first", "\\uD83", "D\\uDE00", &tail, "\"}"] {
            st.delta(Delta::ToolCallArgs(0, frag.into()), &mut ev);
        }
        assert_eq!(ev[1].1["delta"], "first");
        st.delta(Delta::ToolCallEnd(0), &mut ev);
        let pieces: Vec<_> = ev.iter().filter_map(|(_, v)| v["delta"].as_str()).collect();
        assert!(pieces.len() >= 4);
        assert_eq!(pieces.concat(), format!("first😀{tail}"));
        assert_eq!(st.outputs[0]["input"], pieces.concat());
    }

    #[test]
    fn incomplete_calls_never_commit_to_output_or_history() {
        for (name, terminate, failure) in [("patch", false, false), ("write", true, false), ("patch", false, true)] {
            let mut st = tool_state();
            let mut ev = Vec::new();
            st.delta(Delta::ToolCall(0, "good".into(), "{}".into()), &mut ev);
            ev.clear();
            st.delta(Delta::ToolCallStart(1, name.into()), &mut ev);
            st.delta(Delta::ToolCallArgs(1, "{\"input\": \"partial".into()), &mut ev);
            if terminate { st.delta(Delta::ToolCallEnd(1), &mut ev); }
            let r = if failure { st.fail(&bad("engine error"), &mut ev) }
                else { st.finish(&tool_end(Finish::Length), &mut ev) };
            assert_eq!(r["status"], if failure || terminate { "failed" } else { "incomplete" });
            assert!(!ev.iter().any(|(ty, _)| ty.ends_with(".done") || ty == "response.completed"));
            assert_eq!(r["output"].as_array().unwrap().len(), 1);
            let store = ResponseStore::new();
            assert!(store.complete("resp_tools", r, Some(History::default())));
            let history = store.history("resp_tools").unwrap();
            assert_eq!(history.replay().0.collect::<Vec<_>>(), st.outputs);
        }
    }

    #[test]
    fn stream_state_emits_ordered_events_and_terminal_usage() {
        let req = req();
        let parsed = Parsed { chat: json!({}), history: History::default(), history_images: HistoryImages::default(), stream: true, background: false, store: false, tool_index: ToolIndex::default(), wants_summary: false, include_encrypted: true };
        let ctx = ResponseContext {
            id: "resp_test".into(), created_at: 1, model: "m".into(), request: req,
            store: false, background: false, tool_index: ToolIndex::default(), wants_summary: false, include_encrypted: true,
            encoding: Encoding::V41, item_seed: "seed".into(),
        };
        let mut st = ResponsesState::new(ctx);
        let mut ev = Vec::new();
        st.start(&mut ev);
        st.delta(Delta::Reasoning("think".into()), &mut ev);
        st.delta(Delta::Content("hello".into()), &mut ev);
        st.delta(Delta::ToolCall(0, "f".into(), "{\"x\":1}".into()), &mut ev);
        let end = End { finish: Finish::ToolCalls, usage: crate::server::Usage { prompt: 10, cached: 4, completion: 3, reasoning: 1 }, stop_sequence: None };
        let finalv = st.finish(&end, &mut ev);
        assert_eq!(finalv["object"], "response");
        assert_eq!(finalv["status"], "completed");
        assert_eq!(finalv["output"].as_array().unwrap().len(), 3);
        assert_eq!(finalv["output"][0]["type"], "reasoning");
        assert!(finalv["output"][0]["encrypted_content"].is_string());
        assert_eq!(finalv["output"][1]["type"], "message");
        assert_eq!(finalv["output"][1]["content"][0]["text"], "hello");
        assert_eq!(finalv["output"][2]["type"], "function_call");
        assert_eq!(finalv["output"][2]["arguments"], "{\"x\":1}");
        assert_eq!(finalv["usage"]["input_tokens"], 10);
        assert_eq!(finalv["usage"]["input_tokens_details"]["cached_tokens"], 4);
        assert_eq!(ev[0].0, "response.created");
        assert_eq!(ev[1].0, "response.in_progress");
        assert_eq!(ev.last().unwrap().0, "response.completed");
        for (i, (_, v)) in ev.iter().enumerate() {
            assert_eq!(v["sequence_number"], json!(i as u64));
            assert_eq!(v["type"], ev[i].0);
        }
        let names: Vec<&str> = ev.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"response.output_item.added"));
        assert!(names.contains(&"response.output_text.delta"));
        assert!(names.contains(&"response.function_call_arguments.delta"));
        assert!(names.contains(&"response.output_item.done"));
        assert_eq!(parsed.stream, true);
    }
}
