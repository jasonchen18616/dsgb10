//! The Anthropic Messages API: POST /v1/messages (streaming and not) and /v1/messages/count_tokens.
//!
//! A request is translated into the OpenAI-shaped request the chat route takes (`to_chat_request`),
//! and from there it goes through the same pipeline: the same chat encoding, effort and thinking
//! rules, session prefix reuse, gate, stops and loop guard. Only the answer is written differently
//! (`Out`): content blocks for reasoning (thinking), text and tool calls (tool_use), Anthropic's stop
//! reasons and usage, and its SSE events.
//!
//! The reasoning goes back to the client as a thinking block with an opaque signature. Clients
//! (Claude Code among them) return it with the conversation's next turn, where it is rendered back as
//! the turn's `reasoning_content`. DeepSeek's encoding keeps that reasoning on every assistant turn of a
//! conversation that has tools, so the next prompt starts with the previous prompt and the model's own
//! output, and the session table reuses it (reported as cache_read_input_tokens). `cache_control`
//! marks are ignored: every prompt's longest known prefix is reused whether it is marked or not.
//!
//! Clients rewrite the tool calls they send back: Claude Code drops a leading `cd <cwd> &&` from a Bash
//! command and adds defaults (`"replace_all": false` first in an Edit's input). Rendered as sent, the
//! previous turn's prompt would end inside the model's own output, and so would the reuse. So the
//! server remembers the arguments of every tool call it answered with (`ToolMemory`, by tool_use id)
//! and renders those, as the model wrote them, when the call comes back.

use crate::encoding::Delta;
use crate::server::{admit_with_tools, check_auth, collect, dump, prepare_with_tools, start, stream, ApiError, App, End, Finish, Flavor, Wire};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Read};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};

mod tool_updates;
use tool_updates::ToolReplay;

/// A prefix of the system prompt parts that are dropped: Claude Code's `x-anthropic-billing-header: …`
/// part changes with every request, and kept, it would end the reusable prefix at the first tokens.
const DROPPED_SYSTEM_PREFIX: &str = "x-anthropic-";

/// What a tool result's image (or another block that is not text) becomes: the model reads text only
/// there.
fn placeholder(kind: &str) -> String {
    format!("[{kind} omitted: not supported in tool results]")
}

/// The arguments of the tool calls this server answered with, as the model wrote them, by tool_use id
/// (see the module doc), the oldest forgotten first beyond `max_calls` calls or `max_bytes` bytes.
pub struct ToolMemory {
    max_calls: usize,
    max_bytes: usize,
    inner: Mutex<MemoryInner>,
}

#[derive(Default)]
struct MemoryInner {
    calls: HashMap<String, (IpAddr, String, String)>,
    order: VecDeque<String>,
    bytes: usize,
}

impl ToolMemory {
    pub fn new(max_calls: usize, max_bytes: usize) -> Self {
        ToolMemory { max_calls, max_bytes, inner: Mutex::new(MemoryInner::default()) }
    }

    pub fn remember(&self, peer: IpAddr, id: String, name: String, arguments: String) {
        let mut m = self.inner.lock().unwrap();
        let size = id.len() + name.len() + arguments.len();
        if let Some((_, n, a)) = m.calls.insert(id.clone(), (peer, name, arguments)) {
            m.bytes -= id.len() + n.len() + a.len();
        } else {
            m.order.push_back(id);
        }
        m.bytes += size;
        while m.calls.len() > self.max_calls || m.bytes > self.max_bytes {
            let Some(old) = m.order.pop_front() else { break };
            if let Some((_, n, a)) = m.calls.remove(&old) {
                m.bytes -= old.len() + n.len() + a.len();
            }
        }
    }

    /// Only recall arguments for the issuing TCP peer and matching tool name.
    fn recall(&self, peer: IpAddr, id: &str, name: &str) -> Option<String> {
        let m = self.inner.lock().unwrap();
        m.calls.get(id).filter(|(owner, n, _)| *owner == peer && n == name).map(|(_, _, a)| a.clone())
    }

    /// Honor each issued tool ID once per submitted history. A duplicate can
    /// use its client input, but cannot multiply a large remembered payload.
    fn request_recall(&self, peer: IpAddr) -> impl Fn(&str, &str) -> Option<String> + '_ {
        let seen = RefCell::new(HashSet::<String>::new());
        move |id, name| {
            if seen.borrow().contains(id) {
                return None;
            }
            let args = self.recall(peer, id, name)?;
            seen.borrow_mut().insert(id.to_owned());
            Some(args)
        }
    }
}

/// How a request's tool_use blocks are rendered: the arguments a tool call had when the model wrote it,
/// if the server still knows them (by id and name), else the input the client sent.
pub type Recall<'a> = &'a dyn Fn(&str, &str) -> Option<String>;

fn system_part(i: usize, b: &Value) -> Result<&str, String> {
    match b {
        Value::String(s) => Ok(s),
        Value::Object(o) => match (o.get("type").and_then(Value::as_str), o.get("text")) {
            (None | Some("text"), Some(Value::String(t))) => Ok(t),
            (Some("text"), _) => Err(format!("system[{i}].text must be a string")),
            (t, _) => Err(format!("system[{i}]: unsupported block type {}", t.unwrap_or("(none)"))),
        },
        _ => Err(format!("system[{i}] must be a text block")),
    }
}

/// The text of a system prompt: a string, or a list of text blocks (or strings), joined by blank lines.
fn system_text(v: Option<&Value>) -> Result<Option<String>, String> {
    let parts: Vec<String> = match v {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items.iter().enumerate().map(|(i, b)| system_part(i, b).map(str::to_owned)).collect::<Result<_, _>>()?,
        Some(_) => return Err("system must be a string or a list of text blocks".into()),
    };
    let kept: Vec<String> = parts.into_iter().filter(|p| !p.trim_start().starts_with(DROPPED_SYSTEM_PREFIX)).collect();
    Ok(if kept.is_empty() { None } else { Some(kept.join("\n\n")) })
}

/// An image block as an OpenAI image_url part (the vision path takes data: URLs and http(s) URLs).
fn image_part(b: &Value, at: &str) -> Result<Value, String> {
    let src = b.get("source").and_then(Value::as_object).ok_or(format!("{at}: an image needs a source"))?;
    let url = match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mt = src.get("media_type").and_then(Value::as_str).ok_or(format!("{at}: a base64 image needs a media_type"))?;
            let data = src.get("data").and_then(Value::as_str).ok_or(format!("{at}: a base64 image needs data"))?;
            format!("data:{mt};base64,{data}")
        }
        Some("url") => src.get("url").and_then(Value::as_str).ok_or(format!("{at}: a url image needs a url"))?.to_string(),
        t => return Err(format!("{at}: image source type {} is not supported (base64 or url)", t.unwrap_or("(none)"))),
    };
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// A document block's text: a plain-text source, or a content source of text blocks. Other documents
/// (PDF) are refused rather than silently dropped.
fn document_text(b: &Value, at: &str) -> Result<String, String> {
    let src = b.get("source").ok_or(format!("{at}: a document needs a source"))?;
    let text = match src.get("type").and_then(Value::as_str) {
        Some("text") => src.get("data").and_then(Value::as_str).unwrap_or("").to_string(),
        Some("content") => match src.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(items)) => items.iter().filter_map(|i| i.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join("\n\n"),
            _ => String::new(),
        },
        t => return Err(format!("{at}: document source type {} is not supported (text documents only)", t.unwrap_or("(none)"))),
    };
    Ok(match b.get("title").and_then(Value::as_str) {
        Some(title) if !title.is_empty() => format!("{title}\n\n{text}"),
        _ => text,
    })
}

/// A tool_result block's content as text: a string, or its blocks' texts joined by blank lines (the
/// way the encoding joins a tool result's blocks), anything that is not text as a placeholder.
fn tool_result_text(b: &Value) -> String {
    let text = match b.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|it| match (it.get("type").and_then(Value::as_str), it.get("text").and_then(Value::as_str)) {
                (Some("text"), Some(t)) => t.to_string(),
                (Some(kind), _) => placeholder(kind),
                (None, _) => match it {
                    Value::String(s) => s.clone(),
                    _ => placeholder("block"),
                },
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        Some(other) => other.to_string(),
    };
    if b.get("is_error").and_then(Value::as_bool) == Some(true) {
        format!("Error: {text}")
    } else {
        text
    }
}

/// Like `tool_result_text`, but keeps Anthropic `image` blocks in a tool_result: a text-only result
/// still becomes a string; one with images becomes an ordered chat content array of text/image_url
/// parts so tool screenshots reach the native vision path instead of an "[image omitted]"
/// placeholder.
fn tool_result_content(b: &Value, at: &str) -> Result<Value, String> {
    let Some(items) = b.get("content").and_then(Value::as_array) else {
        return Ok(Value::String(tool_result_text(b)));
    };
    if !items.iter().any(|it| it.get("type").and_then(Value::as_str) == Some("image")) {
        return Ok(Value::String(tool_result_text(b)));
    }
    let mut blocks: Vec<Value> = Vec::new();
    let mut pending = String::new();
    let flush = |blocks: &mut Vec<Value>, pending: &mut String| {
        if !pending.is_empty() {
            blocks.push(json!({"type": "text", "text": std::mem::take(pending)}));
        }
    };
    for (k, it) in items.iter().enumerate() {
        match (it.get("type").and_then(Value::as_str), it.get("text").and_then(Value::as_str)) {
            (Some("text"), Some(t)) => {
                if !pending.is_empty() {
                    pending.push_str("\n\n");
                }
                pending.push_str(t);
            }
            (Some("image"), _) => {
                flush(&mut blocks, &mut pending);
                blocks.push(image_part(it, &format!("{at}.content[{k}]"))?);
            }
            (Some(kind), _) => {
                if !pending.is_empty() {
                    pending.push_str("\n\n");
                }
                pending.push_str(&placeholder(kind));
            }
            (None, _) => {
                if let Some(s) = it.as_str() {
                    if !pending.is_empty() {
                        pending.push_str("\n\n");
                    }
                    pending.push_str(s);
                } else {
                    if !pending.is_empty() {
                        pending.push_str("\n\n");
                    }
                    pending.push_str(&placeholder("block"));
                }
            }
        }
    }
    flush(&mut blocks, &mut pending);
    if b.get("is_error").and_then(Value::as_bool) == Some(true) {
        if let Some(first_text) = blocks.iter_mut().find(|x| x.get("type").and_then(Value::as_str) == Some("text")) {
            let old = first_text.get("text").and_then(Value::as_str).unwrap_or("").to_string();
            first_text["text"] = json!(format!("Error: {old}"));
        } else {
            blocks.insert(0, json!({"type": "text", "text": "Error: "}));
        }
    }
    Ok(Value::Array(blocks))
}

/// One Anthropic message as OpenAI messages: an assistant message as one, a user message as a `tool`
/// message per tool result (first, the order the encoding merges them in) and then one user message
/// with the rest, and a system message within the conversation (Claude Code sends its environment
/// that way) as a system message, which the encoding renders where it stands.
fn convert_message(i: usize, m: &Value, out: &mut Vec<Value>, recall: Recall, tools: &mut ToolReplay) -> Result<(), String> {
    let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
    let role = match o.get("role").and_then(Value::as_str) {
        Some(r @ ("user" | "assistant")) => r,
        Some("system") => {
            if let Some(blocks) = o.get("content").and_then(Value::as_array).filter(|bs| bs.iter().any(tool_updates::is_update)) {
                return tools.system(i, blocks, out);
            }
            let text = system_text(o.get("content")).map_err(|e| format!("messages[{i}]: {e}"))?;
            out.push(json!({"role": "system", "content": text.unwrap_or_default()}));
            return Ok(());
        }
        Some(r) => return Err(format!("messages[{i}]: unsupported role {r:?} (user, assistant or system)")),
        None => return Err(format!("messages[{i}] has no role")),
    };
    let blocks = match o.get("content") {
        None | Some(Value::Null) => {
            out.push(json!({"role": role, "content": ""}));
            return Ok(());
        }
        Some(Value::String(s)) => {
            out.push(json!({"role": role, "content": s}));
            return Ok(());
        }
        Some(Value::Array(blocks)) => blocks,
        Some(_) => return Err(format!("messages[{i}].content must be a string or a list of content blocks")),
    };
    if let Some(j) = blocks.iter().position(tool_updates::is_update) {
        return Err(format!("messages[{i}].content[{j}]: tool updates require role system"));
    }
    let kind_of = |b: &Value| b.get("type").and_then(Value::as_str).map(str::to_string);
    if role == "assistant" {
        let (mut reasoning, mut has_thinking, mut text, mut calls) = (String::new(), false, String::new(), Vec::new());
        for (j, b) in blocks.iter().enumerate() {
            let at = format!("messages[{i}].content[{j}]");
            match kind_of(b).as_deref() {
                Some("text") => text.push_str(b.get("text").and_then(Value::as_str).unwrap_or("")),
                Some("thinking") => {
                    has_thinking = true;
                    reasoning.push_str(b.get("thinking").and_then(Value::as_str).unwrap_or(""));
                }
                Some("tool_use") => {
                    let id = b.get("id").and_then(Value::as_str).ok_or(format!("{at}: tool_use needs an id"))?;
                    let name = b.get("name").and_then(Value::as_str).ok_or(format!("{at}: tool_use needs a name"))?;
                    let input = match b.get("input") {
                        None | Some(Value::Null) => json!({}),
                        Some(v) => v.clone(),
                    };
                    let arguments = recall(id, name).unwrap_or_else(|| input.to_string());
                    calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}));
                }
                // the model never wrote these: nothing of them goes back into its prompt
                Some("redacted_thinking") => {}
                other => eprintln!("anthropic: {at}: assistant block type {} skipped", other.unwrap_or("(none)")),
            }
        }
        let mut msg = json!({"role": "assistant", "content": text});
        if has_thinking {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = Value::Array(calls);
        }
        out.push(msg);
        return Ok(());
    }
    let mut parts: Vec<Value> = Vec::new();
    let mut results: Vec<Value> = Vec::new();
    for (j, b) in blocks.iter().enumerate() {
        let at = format!("messages[{i}].content[{j}]");
        match kind_of(b).as_deref() {
            Some("text") => parts.push(json!({"type": "text", "text": b.get("text").and_then(Value::as_str).unwrap_or("")})),
            Some("image") => parts.push(image_part(b, &at)?),
            Some("document") => parts.push(json!({"type": "text", "text": document_text(b, &at)?})),
            Some("tool_result") => {
                let id = b.get("tool_use_id").and_then(Value::as_str).ok_or(format!("{at}: tool_result needs a tool_use_id"))?;
                let content = tool_result_content(b, &at)?;
                results.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
            }
            other => eprintln!("anthropic: {at}: user block type {} skipped", other.unwrap_or("(none)")),
        }
    }
    let had_results = !results.is_empty();
    out.append(&mut results);
    if !parts.is_empty() || !had_results {
        let content = if parts.iter().all(|p| p["type"] == "text") {
            json!(parts.iter().map(|p| p["text"].as_str().unwrap_or("")).collect::<Vec<_>>().join("\n\n"))
        } else {
            Value::Array(parts)
        };
        out.push(json!({"role": "user", "content": content}));
    }
    Ok(())
}

/// A custom tool as an OpenAI function tool; None for a server tool (web search and the like), which
/// this server does not run.
fn convert_tool(i: usize, t: &Value) -> Result<Option<Value>, String> {
    let o = t.as_object().ok_or(format!("tools[{i}] is not an object"))?;
    match o.get("type").and_then(Value::as_str) {
        None | Some("custom") => {}
        Some(kind) => {
            eprintln!("anthropic: tools[{i}]: server tool {kind} skipped (not supported)");
            return Ok(None);
        }
    }
    let name = o.get("name").and_then(Value::as_str).ok_or(format!("tools[{i}] needs a name"))?;
    let mut f = Map::new();
    f.insert("name".into(), json!(name));
    if let Some(d) = o.get("description").filter(|v| !v.is_null()) {
        f.insert("description".into(), d.clone());
    }
    f.insert("parameters".into(), o.get("input_schema").filter(|v| !v.is_null()).cloned().unwrap_or(json!({"type": "object", "properties": {}})));
    Ok(Some(json!({"type": "function", "function": f})))
}

/// Anthropic's `budget_tokens` as one of the effort names, for a request that names no effort.
fn effort_for_budget(budget: i64) -> &'static str {
    match budget {
        i64::MIN..=4095 => "low",
        4096..=16383 => "medium",
        16384..=32767 => "high",
        _ => "max",
    }
}

/// A translated Messages request. Only this adapter can supply in-history declarations
/// and an independently computed set of names allowed in the next answer.
pub struct Translated {
    pub chat: Value,
    pub active_tools: Option<HashSet<String>>,
}

/// The OpenAI-shaped request (the chat route's) that an Anthropic Messages request asks for.
///
/// - thinking: `enabled` and `adaptive` switch thinking on (the model has no adaptive mode), `disabled`
///   off; without the field the server default (--thinking) holds. `display: omitted` is not honoured:
///   the reasoning is the conversation's history (the client sends it back), so it is always returned.
/// - effort: `output_config.effort` (low, medium, high, xhigh, max), else the tier of
///   `thinking.budget_tokens`; it says how much only, so on its own it does not switch thinking on.
/// - tool_choice `none` offers no tools; `auto`, `any` and `tool` offer them all (the model cannot be
///   made to call one).
pub fn to_chat_request(req: &Value, recall: Recall) -> Result<Translated, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let mut messages = Vec::new();
    if let Some(sys) = system_text(r.get("system"))? {
        messages.push(json!({"role": "system", "content": sys}));
    }
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    let mut tools = ToolReplay::new(req)?;
    for (i, m) in msgs.iter().enumerate() {
        convert_message(i, m, &mut messages, recall, &mut tools)?;
    }
    let mut out = Map::new();
    out.insert("messages".into(), Value::Array(messages));
    let active_tools = tools.finish(req, &mut out)?;
    if let Some(tc) = r.get("tool_choice").filter(|v| !v.is_null()) {
        match tc.get("type").and_then(Value::as_str) {
            Some("none") => {
                out.insert("tool_choice".into(), json!("none"));
            }
            Some("auto" | "any" | "tool") => {}
            _ => return Err(format!("invalid tool_choice {tc}; allowed types: auto, any, tool, none")),
        }
    }
    for k in ["max_tokens", "temperature", "top_p", "top_k", "stream"] {
        if let Some(v) = r.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    match r.get("stop_sequences") {
        None | Some(Value::Null) => {}
        Some(v @ (Value::Array(_) | Value::String(_))) => {
            out.insert("stop".into(), v.clone());
        }
        Some(_) => return Err("stop_sequences must be a list of strings".into()),
    }
    // thinking and effort
    let thinking = r.get("thinking").filter(|v| !v.is_null());
    let mut on = false;
    if let Some(t) = thinking {
        let kind = t.get("type").and_then(Value::as_str);
        match kind {
            Some("enabled" | "adaptive") => on = true,
            Some("disabled") => {}
            _ => return Err(format!("invalid thinking {t}; allowed types: enabled, disabled, adaptive")),
        }
        out.insert("thinking".into(), json!({"type": if on { "enabled" } else { "disabled" }}));
    }
    let effort = r.get("output_config").and_then(|c| c.get("effort")).filter(|v| !v.is_null()).cloned().or_else(|| {
        let budget = thinking.filter(|_| on).and_then(|t| t.get("budget_tokens")).and_then(Value::as_i64)?;
        Some(json!(effort_for_budget(budget)))
    });
    if let Some(e) = effort {
        out.insert("chat_template_kwargs".into(), json!({"reasoning_effort": e}));
    }
    Ok(Translated { chat: Value::Object(out), active_tools })
}

// ------------------------------------------------------------------ the answer

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Thinking,
    Text,
}

/// The answer as Anthropic content blocks, built from the model's deltas: as SSE event payloads for a
/// stream, and as the whole message for an answer that is not streamed. Each event's `type` is its SSE
/// event name.
pub(crate) struct Out {
    id: String,
    model: String,
    blocks: Vec<Value>,
    /// the block being written (always the last one)
    open: Option<Kind>,
    calls: usize,
    /// the tool calls written since `take_calls` was last asked: (id, name, the model's arguments)
    written: Vec<(String, String, String)>,
    /// incrementally streamed tool_use block currently open: (block_index, id, name, args_buf)
    open_tool: Option<(usize, String, String, String)>,
}

impl Out {
    pub(crate) fn new(hex: &str, model: String) -> Self {
        Out { id: format!("msg_{hex}"), model, blocks: Vec::new(), open: None, calls: 0, written: Vec::new(), open_tool: None }
    }

    /// The opaque signature of a thinking block. Nothing checks it: clients only keep it and send it
    /// back with the block.
    fn signature(&self) -> String {
        format!("dsfront-{}", self.id)
    }

    pub(crate) fn start(&self, prompt_tokens: usize) -> Vec<Value> {
        vec![json!({"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": prompt_tokens, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}}})]
    }

    fn close(&mut self, ev: &mut Vec<Value>) {
        let Some(kind) = self.open.take() else { return };
        let index = self.blocks.len() - 1;
        if kind == Kind::Thinking {
            let sig = self.signature();
            self.blocks[index]["signature"] = json!(sig);
            ev.push(json!({"type": "content_block_delta", "index": index, "delta": {"type": "signature_delta", "signature": sig}}));
        }
        ev.push(json!({"type": "content_block_stop", "index": index}));
    }

    fn open(&mut self, kind: Kind, ev: &mut Vec<Value>) {
        if self.open == Some(kind) {
            return;
        }
        self.close(ev);
        let block = match kind {
            Kind::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
            Kind::Text => json!({"type": "text", "text": ""}),
        };
        ev.push(json!({"type": "content_block_start", "index": self.blocks.len(), "content_block": block}));
        self.blocks.push(block);
        self.open = Some(kind);
    }

    pub(crate) fn delta(&mut self, d: Delta) -> Vec<Value> {
        let mut ev = Vec::new();
        // A streamed tool is provisional until its matching End; no generic block close
        // (including a text fallback) may turn the empty start placeholder into a real call.
        if self.open_tool.is_some() && !matches!(&d, Delta::ToolCallArgs(i, _) | Delta::ToolCallEnd(i) if *i == self.calls) {
            return ev;
        }
        match d {
            Delta::Reasoning(s) | Delta::Content(s) if s.is_empty() => {}
            Delta::Reasoning(s) => {
                self.open(Kind::Thinking, &mut ev);
                let index = self.blocks.len() - 1;
                if let Value::String(dst) = &mut self.blocks[index]["thinking"] {
                    dst.push_str(&s);
                }
                ev.push(json!({"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": s}}));
            }
            Delta::Content(s) => {
                self.open(Kind::Text, &mut ev);
                let index = self.blocks.len() - 1;
                if let Value::String(dst) = &mut self.blocks[index]["text"] {
                    dst.push_str(&s);
                }
                ev.push(json!({"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": s}}));
            }
            Delta::ToolCallStart(i, name) => {
                if i != self.calls { return ev; }
                self.close(&mut ev);
                let id = format!("toolu_{}_{}", &self.id[4..], self.calls);
                let index = self.blocks.len();
                ev.push(json!({"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}));
                self.open_tool = Some((index, id, name, String::new()));
            }
            Delta::ToolCallArgs(_, frag) => {
                if let Some((index, _, _, ref mut buf)) = self.open_tool {
                    buf.push_str(&frag);
                    ev.push(json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": frag}}));
                }
            }
            Delta::ToolCallEnd(_) => {
                if let Some((index, id, name, args)) = self.open_tool.take() {
                    if let Ok(input @ Value::Object(_)) = serde_json::from_str::<Value>(&args) {
                        self.blocks.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                        self.written.push((id, name, args));
                        self.calls += 1;
                        ev.push(json!({"type": "content_block_stop", "index": index}));
                    } else {
                        self.open_tool = Some((index, id, name, args));
                    }
                }
            }
            Delta::ToolCall(_, name, args) => {
                match serde_json::from_str::<Value>(&args) {
                    Ok(input @ Value::Object(_)) => {
                        self.close(&mut ev);
                        let id = format!("toolu_{}_{}", &self.id[4..], self.calls);
                        self.calls += 1;
                        self.written.push((id.clone(), name.clone(), args));
                        let index = self.blocks.len();
                        ev.push(json!({"type": "content_block_start", "index": index, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}));
                        ev.push(json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}));
                        ev.push(json!({"type": "content_block_stop", "index": index}));
                        self.blocks.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                    }
                    _ => {
                        // Do not turn malformed tool arguments into an executable `{}` tool_use call,
                        // and do not log raw potentially sensitive argument bytes.
                        eprintln!("anthropic: {}: tool call {name} has non-object arguments ({} bytes); emitting as text", self.id, args.len());
                        self.open(Kind::Text, &mut ev);
                        let index = self.blocks.len() - 1;
                        let fallback = format!("[malformed tool call {name}: {args}]");
                        if let Value::String(dst) = &mut self.blocks[index]["text"] {
                            dst.push_str(&fallback);
                        }
                        ev.push(json!({"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": fallback}}));
                    }
                }
            }
        }
        ev
    }

    /// The tool calls written since the last time this was asked, for the ToolMemory.
    pub(crate) fn take_calls(&mut self) -> Vec<(String, String, String)> {
        std::mem::take(&mut self.written)
    }

    /// Close the last block, and give an answer with nothing but reasoning an empty text block: clients
    /// expect a block besides thinking.
    fn conclude(&mut self, ev: &mut Vec<Value>) {
        self.close(ev);
        if !self.blocks.iter().any(|b| b["type"] != "thinking") {
            self.open(Kind::Text, ev);
            self.close(ev);
        }
    }

    pub(crate) fn finish(&mut self, end: &End) -> Vec<Value> {
        if self.open_tool.is_some() {
            return vec![json!({"type": "error", "error": {"type": "api_error", "message": "Incomplete tool invocation"}})];
        }
        let mut ev = Vec::new();
        self.conclude(&mut ev);
        ev.push(json!({"type": "message_delta", "delta": {"stop_reason": stop_reason(end), "stop_sequence": end.stop_sequence}, "usage": usage(end)}));
        ev.push(json!({"type": "message_stop"}));
        ev
    }

    /// The whole message, for an answer that is not streamed.
    pub(crate) fn message(&mut self, end: &End) -> Value {
        self.conclude(&mut Vec::new());
        json!({"id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": self.blocks,
               "stop_reason": stop_reason(end), "stop_sequence": end.stop_sequence, "usage": usage(end)})
    }
}

fn stop_reason(end: &End) -> &'static str {
    match end.finish {
        Finish::ToolCalls => "tool_use",
        Finish::Length => "max_tokens",
        Finish::Stop if end.stop_sequence.is_some() => "stop_sequence",
        Finish::Stop => "end_turn",
    }
}

/// Anthropic's usage: input_tokens are the prompt tokens not read from the cache (the session table's
/// reused prefix), which are cache_read_input_tokens. Nothing is written to a cache on request, so
/// cache_creation_input_tokens is 0.
fn usage(end: &End) -> Value {
    let cached = (end.usage.cached as usize).min(end.usage.prompt);
    json!({"input_tokens": end.usage.prompt - cached, "cache_creation_input_tokens": 0,
           "cache_read_input_tokens": cached, "output_tokens": end.usage.completion})
}

fn event(v: Value) -> Event {
    let name = v["type"].as_str().unwrap_or("message").to_string();
    Event::default().event(name).data(v.to_string())
}

/// Anthropic's SSE stream: named events, a `ping` event to keep it alive, an `error` event to end a
/// failed one.
struct AnthropicWire(Out, Arc<App>, IpAddr);

/// Remember the tool calls `out` has written.
fn remember_calls(app: &App, peer: IpAddr, out: &mut Out) {
    for (id, name, args) in out.take_calls() {
        app.tool_memory.remember(peer, id, name, args);
    }
}

impl Wire for AnthropicWire {
    fn start(&mut self, prompt_tokens: usize) -> Vec<Event> {
        self.0.start(prompt_tokens).into_iter().map(event).collect()
    }
    fn delta(&mut self, d: Delta) -> Vec<Event> {
        let events = self.0.delta(d).into_iter().map(event).collect();
        remember_calls(&self.1, self.2, &mut self.0);
        events
    }
    fn finish(&mut self, end: &End) -> Vec<Event> {
        self.0.finish(end).into_iter().map(event).collect()
    }
    fn error(&mut self, e: &ApiError) -> Vec<Event> {
        vec![event(e.anthropic_json())]
    }
    fn keep_alive(&self) -> KeepAlive {
        KeepAlive::new().interval(crate::server::KEEP_ALIVE).event(Event::default().event("ping").data(r#"{"type":"ping"}"#))
    }
}

/// The request's JSON and its translation, or the error to answer with.
fn read_request(app: &App, peer: IpAddr, headers: &HeaderMap, body: &[u8]) -> Result<Translated, ApiError> {
    check_auth(app, headers)?;
    let req: Value = serde_json::from_slice(body).map_err(|e| ApiError::bad_request(format!("invalid JSON: {e}")))?;
    to_chat_request(&req, &app.tool_memory.request_recall(peer)).map_err(ApiError::bad_request)
}

// A returned tool ID now grants access to remembered arguments. Message IDs
// that prefix those tool IDs need OS entropy, not time/counter uniqueness.
fn message_id_hex(mut entropy: impl Read) -> io::Result<String> {
    use std::fmt::Write;
    let mut bytes = [0_u8; 16];
    entropy.read_exact(&mut bytes)?;
    let mut s = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        write!(s, "{byte:02x}").expect("writing to String cannot fail");
    }
    Ok(s)
}

/// POST /v1/messages
pub async fn messages(State(app): State<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, headers: HeaderMap, body: axum::body::Body) -> Response {
    let fail = |e: ApiError| e.response_as(Flavor::Anthropic);
    let peer = peer.ip().to_canonical();
    let (body, excess, permit) = match crate::server::upload(&app, &headers, body).await {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    let received_at = std::time::Instant::now();
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(x) => x,
        Err(e) => return fail(ApiError::bad_request(format!("invalid JSON: {e}"))),
    };
    drop(body);
    let images = match crate::history_images::HistoryImages::compact_messages(&mut req, true, excess) {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    drop(permit);
    let Translated { chat, active_tools } = match to_chat_request(&req, &app.tool_memory.request_recall(peer)) {
        Ok(x) => x,
        Err(e) => return fail(ApiError::bad_request(e)),
    };
    if req.get("max_tokens").is_none_or(Value::is_null) {
        return fail(ApiError::bad_request("max_tokens: field required"));
    }
    let model = req.get("model").and_then(Value::as_str).unwrap_or(&app.cfg.model_name).to_string();
    let id = match std::fs::File::open("/dev/urandom").and_then(message_id_hex) {
        Ok(id) => id,
        Err(e) => {
            eprintln!("anthropic: could not obtain message ID entropy: {e}");
            return fail(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "could not allocate message ID"));
        }
    };
    let mut a = match admit_with_tools(&app, chat, Some(req), received_at, active_tools).await {
        Ok(a) => a,
        Err(e) => return fail(e),
    };
    a.p.history_images = images;
    let mut out = Out::new(&id, model);
    if a.p.stream {
        let wire = AnthropicWire(out, app.clone(), peer);
        return stream(app, a.p, a.req, a.pass, a.received_at, wire);
    }
    let mut gen = match start(&app, &a.p, a.pass.expect("a request that is not a stream has passed the gate"), a.received_at).await {
        Ok(g) => g,
        Err(e) => return fail(e),
    };
    dump(&app, &a.req, &a.p, &gen);
    drop((a.req, a.p));
    let (deltas, end) = match collect(&mut gen).await {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    for d in deltas {
        out.delta(d);
    }
    remember_calls(&app, peer, &mut out);
    let body = out.message(&end);
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// POST /v1/messages/count_tokens: the prompt the request would be answered with, in tokens (images
/// count as their placeholders). The engine is not involved.
pub async fn count_tokens(State(app): State<Arc<App>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, headers: HeaderMap, body: Bytes) -> Response {
    let fail = |e: ApiError| e.response_as(Flavor::Anthropic);
    let Translated { mut chat, active_tools } = match read_request(&app, peer.ip().to_canonical(), &headers, &body) {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    drop(body);
    chat.as_object_mut().unwrap().remove("stream");
    let p = match prepare_with_tools(&app.cfg, &chat, active_tools) {
        Ok(p) => p,
        Err(e) => return fail(ApiError::bad_request(e)),
    };
    let app2 = app.clone();
    let ep = crate::encoding::EncodedPrompt { text: p.prompt, special_spans: p.special_spans };
    let n = match tokio::task::spawn_blocking(move || app2.tok.encode_prompt(&ep, app2.cfg.tokenize_threads).len()).await {
        Ok(n) => n,
        Err(e) => return fail(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string())),
    };
    (StatusCode::OK, [("content-type", "application/json")], json!({"input_tokens": n}).to_string()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::{Encoding, ThinkingMode};
    use crate::server::{prepare, tests::cfg, ServerConfig, Usage};
    const PEER: IpAddr = IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);

    fn chat(req: Value) -> Value {
        to_chat_request(&req, &|_, _| None).unwrap_or_else(|e| panic!("{req}: {e}")).chat
    }

    fn prompt(cfg: &ServerConfig, req: &Value) -> String {
        prepare(cfg, req).unwrap_or_else(|e| panic!("{req}: {e}")).prompt
    }

    #[test]
    fn system_prompt_and_billing_header() {
        let c = chat(json!({"max_tokens": 9, "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.1; cch=abcde;"},
            {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Be brief."}],
            "messages": [{"role": "user", "content": "hi"}]}));
        assert_eq!(c["messages"][0], json!({"role": "system", "content": "You are Claude Code.\n\nBe brief."}));
        // the header changes per request; the prompts of two requests differing only there are the same
        let a = |h: &str| prompt(&cfg(), &chat(json!({"system": [{"type": "text", "text": h}, {"type": "text", "text": "S"}], "messages": [{"role": "user", "content": "q"}]})));
        assert_eq!(a("x-anthropic-billing-header: cch=11111;"), a("x-anthropic-billing-header: cch=22222;"));
        assert_eq!(chat(json!({"system": "plain", "messages": [{"role": "user", "content": "q"}]}))["messages"][0]["content"], "plain");
        assert_eq!(chat(json!({"system": [], "messages": [{"role": "user", "content": "q"}]}))["messages"][0]["role"], "user");
        assert!(to_chat_request(&json!({"system": [{"type": "image"}], "messages": [{"role": "user", "content": "q"}]}), &|_, _| None).is_err());
    }

    #[test]
    fn content_blocks() {
        let c = chat(json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig"},
                {"type": "redacted_thinking", "data": "xx"},
                {"type": "text", "text": "Let me look."},
                {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "/a", "n": 2}},
                {"type": "tool_use", "id": "toolu_2", "name": "Ls", "input": {}}]},
            {"role": "user", "content": [
                {"type": "text", "text": "note"},
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "file a"},
                {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true, "content": [{"type": "text", "text": "x"}, {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]},
            {"role": "user", "content": [{"type": "document", "title": "T", "source": {"type": "text", "media_type": "text/plain", "data": "doc"}}]}
        ]}));
        assert_eq!(
            c["messages"],
            json!([
                {"role": "user", "content": "a\n\nb"},
                {"role": "assistant", "content": "Let me look.", "reasoning_content": "hmm", "tool_calls": [
                    {"id": "toolu_1", "type": "function", "function": {"name": "Read", "arguments": "{\"path\":\"/a\",\"n\":2}"}},
                    {"id": "toolu_2", "type": "function", "function": {"name": "Ls", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "toolu_1", "content": "file a"},
                {"role": "tool", "tool_call_id": "toolu_2", "content": [{"type": "text", "text": "Error: x"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
                {"role": "user", "content": "note"},
                {"role": "user", "content": "T\n\ndoc"}
            ])
        );
        // images: an image_url part (now accepted by the native vision path even without --vision-addr)
        let c = chat(json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "what"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
            {"type": "image", "source": {"type": "url", "url": "https://x/y.png"}}]}]}));
        assert_eq!(c["messages"][0]["content"], json!([{"type": "text", "text": "what"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "image_url", "image_url": {"url": "https://x/y.png"}}]));
        assert_eq!(prepare(&cfg(), &c).unwrap().images.len(), 2);
        // a system message within the conversation (Claude Code's environment) stays where it is
        let c = chat(json!({"system": "S", "messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": [{"type": "text", "text": "# Env"}]}]}));
        assert_eq!(c["messages"], json!([{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}, {"role": "system", "content": "# Env"}]));
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let p = prompt(&ServerConfig { encoding, ..cfg() }, &c);
            assert!(p.contains("hi<｜System｜># Env<｜Assistant｜>"), "{p}");
        }
        for bad in [
            json!({"messages": [{"role": "developer", "content": "x"}]}),
            json!({"messages": []}),
            json!({"messages": [{"role": "user", "content": [{"type": "document", "source": {"type": "base64", "data": "x"}}]}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "tool_result"}]}]}),
            json!({"messages": [{"role": "user", "content": "x"}], "tool_choice": {"type": "sometimes"}}),
            json!({"messages": [{"role": "user", "content": "x"}], "thinking": {"type": "maybe"}}),
        ] {
            assert!(to_chat_request(&bad, &|_, _| None).is_err(), "{bad}");
        }
    }

    #[test]
    fn tools_and_parameters() {
        let c = chat(json!({"model": "claude-x", "max_tokens": 100, "temperature": 0.5, "top_p": 0.9, "top_k": 20, "stream": true,
            "stop_sequences": ["END"], "metadata": {"user_id": "u"},
            "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}, "cache_control": {"type": "ephemeral"}},
                      {"type": "web_search_20250305", "name": "web_search"},
                      {"name": "NoSchema"}],
            "messages": [{"role": "user", "content": "x"}]}));
        assert_eq!(c["tools"], json!([
            {"type": "function", "function": {"name": "Bash", "description": "run", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "NoSchema", "parameters": {"type": "object", "properties": {}}}}]));
        assert_eq!((c["max_tokens"].clone(), c["stop"].clone(), c["top_k"].clone(), c["stream"].clone()), (json!(100), json!(["END"]), json!(20), json!(true)));
        let p = prepare(&cfg(), &c).unwrap();
        assert!(p.tools && p.stream && p.stops == vec!["END".to_string()] && p.max_tokens == 100 && p.top_k == 20);
        assert!(p.prompt.contains("Bash") && !p.prompt.contains("web_search"));
        // tool_choice none: no tools in the prompt
        let mut r = json!({"tools": [{"name": "Bash", "input_schema": {"type": "object"}}], "tool_choice": {"type": "none"}, "messages": [{"role": "user", "content": "x"}]});
        assert!(!prepare(&cfg(), &chat(r.clone())).unwrap().tools);
        r["tool_choice"] = json!({"type": "any"});
        assert!(prepare(&cfg(), &chat(r)).unwrap().tools);
    }

    #[test]
    fn thinking_and_effort() {
        let base = json!({"max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]});
        let with = |extra: Value, cfg: &ServerConfig| {
            let mut r = base.clone();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &chat(r)).unwrap()
        };
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let off = ServerConfig { encoding, ..cfg() };
            let on = ServerConfig { encoding, default_thinking: true, ..cfg() };
            for (extra, mode_off, mode_on, budget) in [
                // no opinion: the server default, at its effort
                (json!({}), ThinkingMode::Chat, ThinkingMode::Thinking, 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 31999}}), ThinkingMode::Thinking, ThinkingMode::Thinking, 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}), ThinkingMode::Thinking, ThinkingMode::Thinking, 50),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 64000}}), ThinkingMode::Thinking, ThinkingMode::Thinking, 100),
                (json!({"thinking": {"type": "adaptive"}}), ThinkingMode::Thinking, ThinkingMode::Thinking, 75),
                (json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}), ThinkingMode::Thinking, ThinkingMode::Thinking, 100),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "high"}}), ThinkingMode::Thinking, ThinkingMode::Thinking, 75),
                (json!({"thinking": {"type": "disabled"}}), ThinkingMode::Chat, ThinkingMode::Chat, 75),
                (json!({"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}}), ThinkingMode::Chat, ThinkingMode::Chat, 100),
                // an effort alone does not switch thinking on
                (json!({"output_config": {"effort": "low"}}), ThinkingMode::Chat, ThinkingMode::Thinking, 50),
            ] {
                for (cfg, want) in [(&off, mode_off), (&on, mode_on)] {
                    let p = with(extra.clone(), cfg);
                    assert_eq!(p.mode, want, "{extra} {encoding:?} default_thinking={}", cfg.default_thinking);
                    if want == ThinkingMode::Thinking {
                        assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{extra}");
                    }
                }
            }
        }
        let mut r = base.clone();
        r["output_config"] = json!({"effort": "extreme"});
        assert!(prepare(&cfg(), &chat(r)).is_err());
    }

    /// The prompt of an Anthropic conversation is the prompt of the same conversation sent to the chat
    /// route, reasoning and tool calls included.
    #[test]
    fn same_prompt_as_the_chat_route() {
        let anthropic = json!({"max_tokens": 100, "thinking": {"type": "enabled", "budget_tokens": 20000},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cch=1;"}, {"type": "text", "text": "SYS"}],
            "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}],
            "messages": [
                {"role": "user", "content": "Weather in Paris and Rome?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Two calls.", "signature": "s"},
                    {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": {"city": "Paris", "days": 2}},
                    {"type": "tool_use", "id": "toolu_b", "name": "get_weather", "input": {"city": "Rome", "days": 1}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_b", "content": "sunny"},
                    {"type": "tool_result", "tool_use_id": "toolu_a", "content": [{"type": "text", "text": "rain"}]}]}]});
        let openai = json!({"max_tokens": 100, "thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": "high"},
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}],
            "messages": [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "Weather in Paris and Rome?"},
                {"role": "assistant", "content": null, "reasoning_content": "Two calls.", "tool_calls": [
                    {"id": "toolu_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"}},
                    {"id": "toolu_b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\", \"days\": 1}"}}]},
                {"role": "tool", "tool_call_id": "toolu_b", "content": "sunny"},
                {"role": "tool", "tool_call_id": "toolu_a", "content": "rain"}]});
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            let a = prompt(&cfg, &chat(anthropic.clone()));
            assert_eq!(a, prompt(&cfg, &openai), "{encoding:?}");
            // the reasoning of the turn that called the tools is in the prompt
            assert!(a.contains("Two calls.</think>"), "{a}");
        }
    }

    /// Turn N+1's prompt starts with turn N's prompt and the model's output, as the client sends it back
    /// (thinking block, text, tool calls): so the session table reuses all of it.
    #[test]
    fn next_turn_extends_the_last() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            let tools = json!([{"name": "Bash", "description": "Run a command", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}]);
            let mut messages = vec![json!({"role": "user", "content": "List the files."})];
            let req = |messages: &Vec<Value>| json!({"max_tokens": 100, "thinking": {"type": "adaptive"}, "tools": tools, "system": "S", "messages": messages});
            let turn1 = prompt(&cfg, &chat(req(&messages)));
            // what the model wrote, as the stream parser splits it and Out turns it into blocks
            let mut out = Out::new("abc", "m".into());
            let calls = crate::encoding::render_tool_calls(&[(json!("Bash"), json!({"command": "ls -la"}))]);
            let generated = format!("I should run ls.</think>Running it.{calls}");
            let mut parser = crate::encoding::StreamParser::with_tools(ThinkingMode::Thinking, true);
            let mut deltas = Vec::new();
            parser.push(&generated, &mut deltas);
            parser.finish(&mut deltas);
            for d in deltas {
                out.delta(d);
            }
            let end = End { finish: Finish::ToolCalls, usage: Usage { prompt: 10, cached: 0, completion: 5, reasoning: 1 }, stop_sequence: None };
            let msg = out.message(&end);
            assert_eq!(msg["stop_reason"], "tool_use");
            let id = msg["content"][2]["id"].clone();
            messages.push(json!({"role": "assistant", "content": msg["content"]}));
            messages.push(json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id, "content": "a b c"}]}));
            let turn2 = prompt(&cfg, &chat(req(&messages)));
            let first = format!("{turn1}{generated}");
            assert!(turn2.starts_with(&first), "{encoding:?}\nturn 1 + output:\n{first:?}\nturn 2:\n{turn2:?}");
        }
    }

    /// A client that rewrites the tool calls it sends back (Claude Code drops a leading `cd <cwd> &&`
    /// and puts defaults first) still gets the whole previous turn reused: the server renders the calls
    /// as the model wrote them. Without the memory, the prompt would leave the previous turn's.
    #[test]
    fn rewritten_tool_calls_are_rendered_as_written() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            let tools = json!([
                {"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}, "description": {"type": "string"}}}},
                {"name": "Edit", "input_schema": {"type": "object", "properties": {"replace_all": {"type": "boolean"}, "file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}}}]);
            let req = |messages: &Vec<Value>| json!({"max_tokens": 100, "thinking": {"type": "adaptive"}, "tools": tools, "messages": messages});
            let mut messages = vec![json!({"role": "user", "content": "Fix it."})];
            let turn1 = prompt(&cfg, &chat(req(&messages)));
            let calls = crate::encoding::render_tool_calls(&[
                (json!("Bash"), json!({"command": "cd /w && python3 -m unittest", "description": "Run tests"})),
                (json!("Edit"), json!({"file_path": "/w/a.py", "old_string": "a", "new_string": "b"})),
            ]);
            let generated = format!("Run and fix.</think>{calls}");
            let mut parser = crate::encoding::StreamParser::with_tools(ThinkingMode::Thinking, true);
            let mut deltas = Vec::new();
            parser.push(&generated, &mut deltas);
            parser.finish(&mut deltas);
            let memory = ToolMemory::new(100, 1 << 20);
            let mut out = Out::new("abc", "m".into());
            for d in deltas {
                out.delta(d);
            }
            for (id, name, args) in out.take_calls() {
                memory.remember(PEER, id, name, args);
            }
            let end = End { finish: Finish::ToolCalls, usage: Usage { prompt: 10, cached: 0, completion: 5, reasoning: 1 }, stop_sequence: None };
            let mut content = out.message(&end)["content"].clone();
            // what Claude Code sends back
            content[1]["input"] = json!({"command": "python3 -m unittest", "description": "Run tests"});
            content[2]["input"] = json!({"replace_all": false, "file_path": "/w/a.py", "old_string": "a", "new_string": "b"});
            let ids = [content[1]["id"].clone(), content[2]["id"].clone()];
            messages.push(json!({"role": "assistant", "content": content}));
            messages.push(json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": ids[0], "content": "FAIL"},
                {"type": "tool_result", "tool_use_id": ids[1], "content": "edited"}]}));
            let first = format!("{turn1}{generated}");
            let recalled = to_chat_request(&req(&messages), &memory.request_recall(PEER)).unwrap();
            let turn2 = prompt(&cfg, &recalled.chat);
            assert!(turn2.starts_with(&first), "{encoding:?}\nturn 1 + output:\n{first:?}\nturn 2:\n{turn2:?}");
            // as sent, the prompt leaves the previous turn's inside the model's output
            assert!(!prompt(&cfg, &chat(req(&messages))).starts_with(&first));
        }
    }

    #[test]
    fn message_ids_use_all_entropy_and_fail_closed() {
        let data = [0x00, 0xf1, 0x02, 0xe3, 0x04, 0xd5, 0x06, 0xc7, 0x08, 0xb9, 0x0a, 0xab, 0x0c, 0x9d, 0x0e, 0x8f];
        assert_eq!(message_id_hex(&data[..]).unwrap(), "00f102e304d506c708b90aab0c9d0e8f");
        assert!(message_id_hex(&data[..15]).is_err());
    }

    #[test]
    fn tool_memory_stays_on_the_issuing_peer() {
        let origin = "127.0.0.1".parse().unwrap();
        let different_peer = "127.0.0.2".parse().unwrap();
        let m = ToolMemory::new(3, 1000);
        m.remember(origin, "toolu_123".into(), "Edit".into(), "{}".into());
        assert_eq!(m.request_recall(different_peer)("toolu_123", "Edit"), None);
        assert_eq!(m.request_recall(origin)("toolu_123", "Edit").as_deref(), Some("{}"));
    }

    #[test]
    fn each_tool_id_can_recall_once_per_request() {
        let m = ToolMemory::new(3, 1000);
        m.remember(PEER, "toolu_123".into(), "Edit".into(), "{}".into());
        let recall = m.request_recall(PEER);
        assert_eq!(recall("toolu_123", "Other"), None);
        assert_eq!(recall("toolu_123", "Edit").as_deref(), Some("{}"));
        assert_eq!(recall("toolu_123", "Edit"), None);
        assert_eq!(m.request_recall(PEER)("toolu_123", "Edit").as_deref(), Some("{}"));
    }

    #[test]
    fn tool_memory_is_bounded() {
        let m = ToolMemory::new(3, 1000);
        for i in 0..4 {
            m.remember(PEER, format!("t{i}"), "f".into(), format!("{{\"i\": {i}}}"));
        }
        assert_eq!(m.recall(PEER, "t0", "f"), None, "the oldest is forgotten beyond max_calls");
        assert_eq!(m.recall(PEER, "t3", "f").as_deref(), Some("{\"i\": 3}"));
        assert_eq!(m.recall(PEER, "t3", "g"), None, "a call to another tool is not this one");
        m.remember(PEER, "big".into(), "f".into(), "x".repeat(990));
        assert_eq!((m.recall(PEER, "t1", "f"), m.recall(PEER, "t2", "f"), m.recall(PEER, "t3", "f")), (None, None, None), "beyond max_bytes the oldest go");
        assert!(m.recall(PEER, "big", "f").is_some());
        m.remember(PEER, "big".into(), "f".into(), "{}".into());
        assert_eq!(m.recall(PEER, "big", "f").as_deref(), Some("{}"));
    }

    fn end(finish: Finish, stop: Option<&str>) -> End {
        End { finish, usage: Usage { prompt: 1000, cached: 800, completion: 42, reasoning: 7 }, stop_sequence: stop.map(str::to_string) }
    }

    #[test]
    fn stream_events() {
        let mut out = Out::new("abc", "claude-x".into());
        let mut ev = out.start(1000);
        assert_eq!(ev[0]["message"]["usage"]["input_tokens"], 1000);
        assert_eq!(ev[0]["message"]["id"], "msg_abc");
        for d in [
            Delta::Reasoning("Think".into()),
            Delta::Reasoning("ing.".into()),
            Delta::Content("".into()),
            Delta::Content("Hello".into()),
            Delta::Content(" there".into()),
            Delta::ToolCall(0, "Bash".into(), r#"{"command": "ls"}"#.into()),
            Delta::ToolCall(1, "Read".into(), "not json".into()),
        ] {
            ev.extend(out.delta(d));
        }
        ev.extend(out.finish(&end(Finish::ToolCalls, None)));
        let kinds: Vec<String> = ev
            .iter()
            .map(|e| {
                let t = e["type"].as_str().unwrap().to_string();
                match e["delta"]["type"].as_str().or(e["content_block"]["type"].as_str()) {
                    Some(k) if t != "message_delta" => format!("{t}:{k}:{}", e["index"]),
                    _ => t,
                }
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "message_start",
                "content_block_start:thinking:0",
                "content_block_delta:thinking_delta:0",
                "content_block_delta:thinking_delta:0",
                "content_block_delta:signature_delta:0",
                "content_block_stop",
                "content_block_start:text:1",
                "content_block_delta:text_delta:1",
                "content_block_delta:text_delta:1",
                "content_block_stop",
                "content_block_start:tool_use:2",
                "content_block_delta:input_json_delta:2",
                "content_block_stop",
                "content_block_start:text:3",
                "content_block_delta:text_delta:3",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(ev[11]["delta"]["partial_json"], r#"{"command":"ls"}"#);
        assert!(ev[14]["delta"]["text"].as_str().unwrap().contains("malformed tool call Read"));
        assert_eq!(ev[10]["content_block"], json!({"type": "tool_use", "id": "toolu_abc_0", "name": "Bash", "input": {}}));
        assert_eq!(ev[16]["delta"], json!({"stop_reason": "tool_use", "stop_sequence": null}));
        assert_eq!(ev[16]["usage"], json!({"input_tokens": 200, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 800, "output_tokens": 42}));
        // the whole message agrees with the stream
        let msg = out.message(&end(Finish::ToolCalls, None));
        assert_eq!(msg["content"][0], json!({"type": "thinking", "thinking": "Thinking.", "signature": "dsfront-msg_abc"}));
        assert_eq!(msg["content"][1], json!({"type": "text", "text": "Hello there"}));
        assert_eq!(msg["content"][2]["input"], json!({"command": "ls"}));
        assert_eq!(msg["content"].as_array().unwrap().len(), 4);
    }

    #[test]
    fn incremental_tools_commit_at_end_only() {
        let mut out = Out::new("abc", "m".into());
        out.delta(Delta::Content("Hi".into()));
        let ev = out.delta(Delta::ToolCallStart(0, "Edit".into()));
        assert_eq!(ev[0]["type"], "content_block_stop");
        assert_eq!(ev[1]["index"], 1);
        assert_eq!(ev[1]["content_block"]["id"], "toolu_abc_0");
        for frag in ["{\"s\": \"", "hi🙂", "\"}"] {
            let ev = out.delta(Delta::ToolCallArgs(0, frag.into()));
            assert_eq!(ev[0]["index"], 1);
            assert_eq!(ev[0]["delta"]["partial_json"], frag);
            assert!(out.take_calls().is_empty());
        }
        let ev = out.delta(Delta::ToolCallEnd(0));
        assert_eq!(ev, [json!({"type":"content_block_stop", "index":1})]);
        assert_eq!(out.take_calls(), [("toolu_abc_0".to_string(), "Edit".to_string(), "{\"s\": \"hi🙂\"}".to_string())]);
        assert_eq!(out.blocks[1]["input"]["s"], "hi🙂");
        out.delta(Delta::ToolCallStart(1, "Edit".into()));
        out.delta(Delta::ToolCallArgs(1, "{".into()));
        assert!(out.delta(Delta::ToolCallEnd(1)).is_empty());
        let ev = out.finish(&end(Finish::Length, None));
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0]["type"], "error");
        assert_eq!(out.blocks.len(), 2);
        assert!(out.take_calls().is_empty());
    }

    #[test]
    fn stop_reasons_and_empty_answers() {
        for (finish, stop, want) in [
            (Finish::Stop, None, "end_turn"),
            (Finish::Stop, Some("END"), "stop_sequence"),
            (Finish::Length, None, "max_tokens"),
            (Finish::ToolCalls, None, "tool_use"),
        ] {
            let msg = Out::new("x", "m".into()).message(&end(finish, stop));
            assert_eq!((msg["stop_reason"].as_str().unwrap(), msg["stop_sequence"].as_str()), (want, stop));
            // nothing said: one empty text block
            assert_eq!(msg["content"], json!([{"type": "text", "text": ""}]));
        }
        // only reasoning: an empty text block after it, in the stream too
        let mut out = Out::new("x", "m".into());
        out.delta(Delta::Reasoning("r".into()));
        let ev = out.finish(&end(Finish::Length, None));
        let types: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(types, ["content_block_delta", "content_block_stop", "content_block_start", "content_block_stop", "message_delta", "message_stop"]);
        assert_eq!(ev[2]["content_block"], json!({"type": "text", "text": ""}));
    }

    #[test]
    fn errors_read_as_anthropic_errors() {
        let e = ApiError::bad_request("nope");
        assert_eq!(e.anthropic_json(), json!({"type": "error", "error": {"type": "invalid_request_error", "message": "nope"}}));
        for (status, kind) in [(401, "authentication_error"), (429, "rate_limit_error"), (503, "overloaded_error"), (500, "api_error"), (413, "request_too_large")] {
            let e = ApiError::new(StatusCode::from_u16(status).unwrap(), "x", "m");
            assert_eq!(e.anthropic_json()["error"]["type"], kind);
        }
    }
}
