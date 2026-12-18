//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions, /health, /metrics; and
//! the Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) on the same pipeline (anthropic.rs).
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{
    api_tool_name, encode_messages_prompt, ControlMarker, Delta, EncodeOptions, EncodedPrompt, Encoding, StreamParser,
    ThinkingMode, DSML, EOS, THINK_END,
};
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_KEEP, FLAG_LOGPROBS, FLAG_SEED};
use crate::pyjson::truthy;
use crate::session::{ImageHistory, ImageMark, SessionTable};
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::collections::{HashSet, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio::time::Instant as TokioInstant;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub api_key: Option<String>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
    /// Copy drafts (`--prediction`): pass a request's `prediction` text to the engine as token ids (drafts
    /// only: the engine verifies every token, so the reply is the same with or without it). Off: the
    /// field is ignored, as it always was.
    pub prediction: bool,
    /// The most prediction tokens sent (`--prediction-max`); a longer one is cut there.
    pub prediction_max: usize,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub loop_guard: Option<LoopGuard>,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the legacy vision encoder's address (host:port), still used for video decoding;
    /// images themselves encode in the engine and do not require it
    pub vision_addr: Option<String>,
    /// --max-image-rows: legacy whole-request budget. Paged rank 0 uses its prefill window.
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// Opt-in total HTTP size for compactable inline image bodies only (0: no extension).
    pub max_inline_bytes: usize,
    /// Maximum sessions tracked in the frontend prefix-reuse table (--table-sessions).
    pub table_max_sessions: usize,
    /// Maximum aggregate token IDs held across the frontend prefix-reuse table (--table-tokens).
    pub table_max_tokens: usize,
}

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

/// Scrapes read completed-request counters together so their deltas cover the same requests.
#[derive(Clone, Copy, Default)]
struct CompletionMetrics {
    prompt_tokens: u64,
    cached_tokens: u64,
    ttft: Duration,
    prefill: Duration,
    /// engine time between receiving the submit and starting it (`Done.queue_us`): waiting for a slot
    queue: Duration,
    /// engine time from the first token to the end (`Done.decode_us`)
    decode: Duration,
    count: u64,
}

/// A request's share of the `context_tokens` gauge: its prompt, plus each token the engine sends,
/// held from the start until DONE or until the request is dropped, whichever comes first.
struct ContextShare {
    gauge: Arc<AtomicU64>,
    held: u64,
}

impl ContextShare {
    fn new(gauge: &Arc<AtomicU64>, prompt: usize) -> ContextShare {
        gauge.fetch_add(prompt as u64, Ordering::Relaxed);
        ContextShare { gauge: gauge.clone(), held: prompt as u64 }
    }

    fn grow(&mut self, n: usize) {
        self.gauge.fetch_add(n as u64, Ordering::Relaxed);
        self.held += n as u64;
    }
}

impl Drop for ContextShare {
    fn drop(&mut self) {
        self.gauge.fetch_sub(self.held, Ordering::Relaxed);
    }
}

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    pub pressure: crate::pressure::PressureMonitor,
    /// Anthropic route: the arguments of the tool calls answered, as the model wrote them (anthropic.rs)
    pub tool_memory: crate::anthropic::ToolMemory,
    sessions: Mutex<SessionTable>,
    think_end_id: Option<u32>,
    eos_id: Option<u32>,
    dsml_id: Option<u32>,
    counter: AtomicU64,
    completion_metrics: Mutex<CompletionMetrics>,
    /// prompt plus tokens so far, summed over the requests in flight (see `ContextShare`)
    context_tokens: Arc<AtomicU64>,
    /// OpenAI Responses objects retained for GET, previous_response_id and background requests.
    pub responses: crate::responses::ResponseStore,
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id(THINK_END);
        let eos_id = tok.token_id(EOS);
        let dsml_id = tok.token_id(DSML);
        let gate = Gate::new(cfg.hold);
        let max_sessions = cfg.table_max_sessions.max(1);
        let max_tokens = cfg.table_max_tokens.max(1);
        let pressure_on = std::env::var("DSGB10_MEMORY_GUARD").map(|v| v != "0").unwrap_or(true);
        Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            pressure: crate::pressure::PressureMonitor::new(pressure_on),
            tool_memory: crate::anthropic::ToolMemory::new(16384, 64 << 20),
            sessions: Mutex::new(SessionTable::new(max_sessions, max_tokens)),
            think_end_id,
            eos_id,
            dsml_id,
            counter: AtomicU64::new(0),
            completion_metrics: Mutex::default(),
            context_tokens: Arc::default(),
            responses: crate::responses::ResponseStore::new(),
        })
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().save(path, max_age_s) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    pub(crate) fn random_hex(&self, n: usize) -> String {
        // splitmix64 over time and a counter: ids only need to be unique
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            s.push_str(&format!("{z:016x}"));
        }
        s.truncate(n);
        s
    }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/responses", post(crate::responses::create))
        .route("/v1/responses/{response_id}", get(crate::responses::retrieve))
        .route("/v1/responses/{response_id}/cancel", post(crate::responses::cancel))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route("/v1/messages/count_tokens", post(crate::anthropic::count_tokens));
    body_limit(routes, max_body).layer(axum::middleware::from_fn(access_log)).with_state(app)
}

// One line per request: wall time (UTC+8), the connected peer, the API family, HTTP version, method,
// path, status and handler time.  The peer comes from ConnectInfo (main serves with
// into_make_service_with_connect_info); a route test without it prints "-".
fn access_utc8() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as i64 + 8 * 3600;
    let days = secs.div_euclid(86400);
    let sod = secs.rem_euclid(86400);
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    if m <= 2 { y += 1; }
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}+08:00", sod / 3600, (sod % 3600) / 60, sod % 60)
}

fn protocol_label(path: &str) -> &'static str {
    match path {
        "/v1/chat/completions" => "openai-chat",
        "/v1/messages" => "anthropic-messages",
        "/v1/messages/count_tokens" => "anthropic-count-tokens",
        "/v1/responses" => "openai-responses",
        "/v1/models" => "openai-models",
        p if p.starts_with("/v1/responses/") => "openai-responses",
        _ => "other",
    }
}

async fn access_log(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let peer = req.extensions().get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|c| c.0.ip().to_string()).unwrap_or_else(|| "-".into());
    let method = req.method().clone();
    let path = match req.uri().path() {
        p if p.starts_with("/v1/responses/") => "/v1/responses/[private]".to_string(),
        p => p.to_string(),
    };
    let version = format!("{:?}", req.version());
    let t = Instant::now();
    let res = next.run(req).await;
    if path != "/health" && path != "/metrics" {
        eprintln!("access {} ip={} proto={} http={} {} {} status={} {:.0}ms",
            access_utc8(), peer, protocol_label(&path), version, method, path, res.status().as_u16(),
            t.elapsed().as_secs_f64() * 1e3);
    }
    res
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

/// Generation routes authenticate before allocation. Extra space is only for inline images;
/// callers must compact at least `excess` bytes before releasing the large-body permit. The
/// normal limit still applies to chunked requests and routes that do not perform compaction.
pub(crate) async fn upload(app: &App, headers: &HeaderMap, body: axum::body::Body)
    -> Result<(Bytes, usize, Option<tokio::sync::SemaphorePermit<'static>>), ApiError>
{
    static LARGE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);
    check_auth(app, headers)?;
    let normal = app.cfg.max_body_bytes;
    let size = headers.get("content-length").and_then(|s| s.to_str().ok()).and_then(|s| s.parse::<usize>().ok());
    let cap = if app.cfg.dump_dir.is_some() { normal } else { normal.max(app.cfg.max_inline_bytes) };
    let too_large = || ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "request_too_large", "request exceeds the HTTP body limit");
    let declared = size.unwrap_or(normal);
    if declared > cap { return Err(too_large()); }
    let permit = if declared > normal {
        let snapshot = app.pressure.sample();
        if app.pressure.check_admit(true).is_err() || snapshot.avail_mib < 3072 + 4 * (declared >> 20) as u64 {
            return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "memory_pressure", "retry large image upload later"));
        }
        Some(LARGE.try_acquire().map_err(|_| ApiError { retry_after: Some(IMAGE_RETRY_AFTER_S),
            ..ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", "another large image upload is in progress") })?)
    } else { None };
    let read = axum::body::to_bytes(body, declared);
    let bytes = if permit.is_some() {
        tokio::time::timeout(Duration::from_secs(180), read).await
            .map_err(|_| ApiError::new(StatusCode::REQUEST_TIMEOUT, "timeout", "image upload timed out"))?
    } else { read.await }.map_err(|_| too_large())?;
    let excess = bytes.len().saturating_sub(normal);
    // Bound DOM expansion before serde_json. Canonical base64 cannot contain structural tokens.
    if excess > 0 && bytes.iter().filter(|&&b| matches!(b, b',' | b'[' | b'{')).take(500001).count() > 500000 {
        return Err(too_large());
    }
    Ok((bytes, excess, permit))
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError::new(status, kind, msg).response()
}

/// The API a request came in through, which its answer and its errors are written in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flavor {
    OpenAi,
    Anthropic,
}

/// A request's failure: its status, error type and message, and for a refusal that may pass later
/// the Retry-After. The answer, or once a stream has started (a stream that waited at the gate), its
/// error event.
#[derive(Debug)]
pub(crate) struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) kind: String,
    pub(crate) message: String,
    pub(crate) retry_after: Option<u64>,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, kind: &str, message: impl Into<String>) -> Self {
        ApiError { status, kind: kind.to_string(), message: message.into(), retry_after: None }
    }
    pub(crate) fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
    pub(crate) fn json(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": null, "code": self.status.as_u16()}})
    }
    /// The Anthropic error body: its error types follow the status, as Anthropic's own do.
    pub(crate) fn anthropic_json(&self) -> Value {
        let kind = match self.status.as_u16() {
            400 => "invalid_request_error",
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            503 | 529 => "overloaded_error",
            _ => "api_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": self.message}})
    }
    pub(crate) fn response_as(&self, flavor: Flavor) -> Response {
        let body = match flavor {
            Flavor::OpenAi => self.json(),
            Flavor::Anthropic => self.anthropic_json(),
        };
        let mut resp = (self.status, [("content-type", "application/json")], body.to_string()).into_response();
        if let Some(s) = self.retry_after {
            resp.headers_mut().insert("retry-after", s.into());
        }
        resp
    }
    pub(crate) fn response(&self) -> Response {
        self.response_as(Flavor::OpenAi)
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
pub(crate) fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError { retry_after: Some(RETRY_AFTER_S), ..ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg) }
}

/// What a request refused by the engine's native-vision row store is told to wait before trying
/// again. The engine admits on actual unique resident rows, so this is a rare capacity fallback,
/// not the old per-request `1100 × images` estimate gate.
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
pub(crate) const KEEP_ALIVE: Duration = Duration::from_secs(5);

fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

/// The key in `Authorization: Bearer` (OpenAI clients, and Anthropic ones given an auth token) or in
/// `x-api-key` (Anthropic clients given an API key); either one that matches will do.
pub(crate) fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim);
    let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim);
    // constant-time comparison
    let matches = |got: &str| got.len() == key.len() && got.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if [bearer, x_api_key].into_iter().flatten().any(matches) {
        Ok(())
    } else {
        Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

/// Prometheus exposition with the TensorFold names consumed by sparkDash.
async fn metrics(State(app): State<Arc<App>>) -> Response {
    let (running, waiting) = app.gate.load();
    let generated = app.engine.generation_tokens();
    let completed = *app.completion_metrics.lock().unwrap();
    let context = app.context_tokens.load(Ordering::Relaxed);
    let (table_sessions, table_tokens) = {
        let t = app.sessions.lock().unwrap();
        (t.len(), t.total_tokens())
    };
    let mut body = format!(
        "# TYPE tensorfold:requests_running gauge\ntensorfold:requests_running {running}\n\
# TYPE tensorfold:requests_waiting gauge\ntensorfold:requests_waiting {waiting}\n\
# TYPE tensorfold:generation_tokens_total counter\ntensorfold:generation_tokens_total {generated}\n\
# TYPE tensorfold:prompt_tokens_total counter\ntensorfold:prompt_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_cached_total counter\ntensorfold:prompt_tokens_cached_total {}\n\
# TYPE tensorfold:time_to_first_token_seconds summary\ntensorfold:time_to_first_token_seconds_sum {}\n\
tensorfold:time_to_first_token_seconds_count {}\n\
# TYPE tensorfold:request_prefill_seconds summary\ntensorfold:request_prefill_seconds_sum {}\n\
tensorfold:request_prefill_seconds_count {}\n\
# TYPE tensorfold:request_queue_seconds summary\ntensorfold:request_queue_seconds_sum {}\n\
tensorfold:request_queue_seconds_count {}\n\
# TYPE tensorfold:request_decode_seconds summary\ntensorfold:request_decode_seconds_sum {}\n\
tensorfold:request_decode_seconds_count {}\n\
# TYPE tensorfold:context_tokens gauge\ntensorfold:context_tokens {context}\n\
# TYPE tensorfold:session_table_sessions gauge\ntensorfold:session_table_sessions {table_sessions}\n\
# TYPE tensorfold:session_table_tokens gauge\ntensorfold:session_table_tokens {table_tokens}\n",
        completed.prompt_tokens,
        completed.cached_tokens,
        completed.ttft.as_secs_f64(),
        completed.count,
        completed.prefill.as_secs_f64(),
        completed.count,
        completed.queue.as_secs_f64(),
        completed.count,
        completed.decode.as_secs_f64(),
        completed.count,
    );
    // the context window from the engine's HELLO: absent while it is not connected, so a scraper
    // shows no value rather than a zero denominator
    if let Some(info) = app.engine.info() {
        body.push_str(&format!(
            "# TYPE tensorfold:max_context_tokens gauge\ntensorfold:max_context_tokens {}\n",
            info.max_context
        ));
    }
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4")], body).into_response()
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let max_len = app.engine.info().map(|i| i.max_context);
    // OpenAI's list, with the fields of Anthropic's beside them (type, display_name, created_at; has_more,
    // first_id, last_id), so that either kind of client reads it
    let name = &app.cfg.model_name;
    let inputs = if app.engine.has_vision() { json!(["text", "image"]) } else { json!(["text"]) };
    let body = json!({"object": "list", "data": [{
        "id": name, "object": "model", "created": 0, "owned_by": "dsgb10",
        "root": name, "max_model_len": max_len,
        "api_capabilities": {"anthropic_messages": {"tool_update": "in-history", "system_prompt_update": "in-history"}},
        "context_window": max_len, "max_output_tokens": app.cfg.max_tokens_cap,
        "input_modalities": inputs, "output_modalities": ["text"],
        "type": "model", "display_name": name, "created_at": "1970-01-01T00:00:00Z"}],
        "has_more": false, "first_id": name, "last_id": name});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    pub prompt: String,
    pub special_spans: Option<Vec<(usize, usize)>>,
    pub mode: ThinkingMode,
    pub tools: bool,
    /// Only dynamic Messages requests constrain generated names by their final tool set.
    active_tools: Option<Arc<HashSet<String>>>,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Vec<Value>,
    pub history_images: crate::history_images::HistoryImages,
    /// copy drafts: the texts of the request's `prediction` (OpenAI's predicted outputs), in order; empty
    /// for none or for a shape this server does not know
    pub prediction: Vec<String>,
}

impl Prepared {
    fn parser(&self) -> StreamParser {
        // Even after the last removal, an authenticated call must be checked, not
        // returned as raw DSML. Static requests keep their usual no-tools mode.
        let mut parser = StreamParser::with_tools_streaming(self.mode, self.tools || self.active_tools.is_some(), self.stream);
        parser.active_tools = self.active_tools.clone();
        parser
    }
}

/// The request's `prediction` as texts: `{"type": "content", "content": "text"}` or `"content": [{"type":
/// "text", "text": "..."}, ...]` (OpenAI's predicted-outputs shape). It only ever drafts, so anything else
/// (another type, wrong value types, empty or oversized text) is no prediction rather than an error.
pub fn prediction_texts(v: Option<&Value>) -> Vec<String> {
    const MAX_BYTES: usize = 4 << 20;
    let Some(p) = v.and_then(Value::as_object) else { return Vec::new() };
    if p.get("type").and_then(Value::as_str) != Some("content") {
        return Vec::new();
    }
    let mut out = Vec::new();
    match p.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => {
            for part in a {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push(t.to_string()),
                    _ => return Vec::new(),
                }
            }
        }
        _ => {}
    }
    out.retain(|s| !s.is_empty());
    if out.iter().map(String::len).sum::<usize>() > MAX_BYTES {
        out.clear();
    }
    out
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(50)), ("medium", None),
    ("high", Some(75)), ("xhigh", Some(75)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let f = t.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").map_or(false, Value::is_string) {
        return Err("each tool function needs a name".into());
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict", "namespace"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the API, as 1017's tool_calls_to_openai_format makes it: a `namespace::name` the
/// model wrote is the bare name, with the namespace beside the function (api_tool_name).
fn tool_call_json(enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let (ns, name) = api_tool_name(enc, name);
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    if let Some(ns) = ns {
        call["namespace"] = json!(ns);
    }
    call
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::Array(parts)) => {
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("image_url" | "image") if vision => {}
                        Some("input_image" | "video_url" | "input_audio" | "audio_url") if vision => {
                            return Err("audio and video input are not supported; images go in image_url parts".into())
                        }
                        Some("image_url" | "image" | "input_image" | "video_url" | "input_audio" | "audio_url") => {
                            return Err("image, audio and video input are not supported".into())
                        }
                        _ => {}
                    }
                }
                Value::Array(parts.clone())
            }
            Some(c) => c.clone(),
        };
        n.insert("content".into(), content);
        for k in ["name", "tool_calls", "tool_call_id", "reasoning_content"] {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    Ok(out)
}

pub fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    prepare_with_tools(cfg, req, None)
}

pub(crate) fn prepare_with_tools(cfg: &ServerConfig, req: &Value, active_tools: Option<HashSet<String>>) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let mut messages = convert_messages(msgs, true)?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);
    // Only the Messages adapter produces trusted, in-history tool declarations.
    // Never let Chat or Responses bypass their top-level tool settings this way.
    if active_tools.is_some() {
        for (src, dst) in msgs.iter().zip(&mut messages) {
            if let Some(ts) = src.get("tools").and_then(Value::as_array).filter(|_| src["role"] == "system") {
                dst["tools"] = Value::Array(ts.iter().map(tool_payload).collect::<Result<_, _>>()?);
            }
        }
    }
    // OpenAI chat's response_format is rendered by the encoder as a schema instruction on the
    // first system message. The Responses route synthesizes it from text.format; accepting the
    // top-level field here also lets chat clients use the same encoder support.
    if let Some(rf) = r.get("response_format").filter(|v| !v.is_null()) {
        if messages[0]["role"] != "system" {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        messages[0].as_object_mut().unwrap().insert("response_format".into(), rf.clone());
    }

    // tools, hosted on a leading system message
    let tool_choice_none = r.get("tool_choice").and_then(Value::as_str) == Some("none");
    let tools: Vec<Value> = match r.get("tools") {
        Some(Value::Array(ts)) if !ts.is_empty() && !tool_choice_none => ts.iter().map(tool_payload).collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    let has_tools = active_tools.as_ref().map_or(!tools.is_empty(), |names| !names.is_empty());
    if !tools.is_empty() {
        if messages[0]["role"] != "system" {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools));
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (encoded, images) = encode_messages_prompt(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    let prompt = encoded.text;
    let special_spans = encoded.special_spans;
    if images.len() > crate::protocol::MAX_IMAGE_DESCRIPTORS {
        return Err(format!("at most {} image descriptors per request", crate::protocol::MAX_IMAGE_DESCRIPTORS));
    }

    // sampling and limits
    let max_tokens = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => cfg.max_tokens_cap,
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(cfg.max_tokens_cap as u64) as u32,
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = fnum("top_k")?.map_or(0, |k| if k > 0.0 { k as u32 } else { 0 });
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let logprobs = truthy(r.get("logprobs"));
    let top_logprobs = match r.get("top_logprobs").filter(|v| !v.is_null()) {
        None => 0u32,
        Some(v) => match num_i64(v) {
            Some(n) if (0..=20).contains(&n) => {
                if !logprobs {
                    return Err("top_logprobs requires logprobs: true".into());
                }
                n as u32
            }
            _ => return Err("top_logprobs must be an integer in 0..=20".into()),
        },
    };
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = truthy(r.get("ignore_eos"));
    let stream = truthy(r.get("stream"));
    let include_usage = truthy(r.get("stream_options").and_then(|s| s.get("include_usage")));
    Ok(Prepared {
        prompt,
        special_spans,
        mode,
        tools: has_tools,
        active_tools: active_tools.map(Arc::new),
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        logprobs,
        top_logprobs,
        stops,
        stop_ids,
        ignore_eos,
        prediction: if cfg.prediction { prediction_texts(r.get("prediction")) } else { Vec::new() },
        images,
        history_images: Default::default(),
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    fn from_output(parser: &StreamParser, stopped: Option<Finish>, reason: DoneReason) -> Result<Self, &'static str> {
        // A final decoder/stop-matcher flush can expose a parse error even after engine DONE.
        if let Some(error) = parser.tool_error() {
            return Err(error);
        }
        // A previous successful call must not make a cut-off second invocation executable.
        Ok(if parser.tool_call_incomplete() {
            Finish::Length
        } else if parser.tool_calls_seen() > 0 {
            Finish::ToolCalls
        } else if let Some(f) = stopped {
            f
        } else {
            match reason {
                DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                _ => Finish::Length,
            }
        })
    }

    fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

pub(crate) struct Usage {
    pub(crate) prompt: usize,
    pub(crate) cached: u32,
    pub(crate) completion: usize,
    pub(crate) reasoning: usize,
}

/// How a generation ended: why, what it took, and the stop string that ended it, if one did.
pub(crate) struct End {
    pub(crate) finish: Finish,
    pub(crate) usage: Usage,
    pub(crate) stop_sequence: Option<String>,
}

impl Usage {
    fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
pub(crate) struct Gen {
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    req_id: u64,
    session_id: u64,
    prompt_text: String,
    /// The prompt text the session table stores. For image requests this is the canonical decoding
    /// of the expanded prompt ids (the placeholder repeated once per image row).
    finish_text: String,
    /// For an image request: the image history to commit atomically in `finish` (never at plan
    /// time, so a concurrent fork of the idle session still sees its completed old snapshot).
    image_history: Option<ImageHistory>,
    pub(crate) prompt_ids: Vec<u32>,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    stop_in_bytes: usize,
    stop_out_bytes: usize,
    pending_markers: Vec<(usize, ControlMarker)>,
    parser: StreamParser,
    dec: StreamDecoder,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    want_logprobs: bool,
    n_top_logprobs: usize,
    token_logprobs: Vec<Value>,
    stream_logprobs: Vec<Value>,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    done: bool,
    /// We called engine.cancel ourselves (stop string or loop guard); the engine may have fed
    /// tokens the frontend never received, so an image session must not be committed from this.
    cancelled: bool,
    received_at: Instant,
    t0: Instant,
    first_token: Option<Instant>,
    /// this request in the `context_tokens` gauge until DONE (or until it is dropped)
    context: Option<ContextShare>,
}

impl Gen {
    fn abandon_session(&self) {
        self.app.sessions.lock().unwrap().abandon(self.session_id);
        self.app.engine.release(self.session_id);
    }

    fn fail(&mut self, message: String) -> Option<Result<End, String>> {
        if !self.done && !self.cancelled {
            self.app.engine.cancel(self.req_id);
        }
        self.done = true;
        self.context.take();
        self.abandon_session();
        Some(Err(message))
    }

    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<End, String>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                // No DONE: unknown engine state, not a normal cancelled text prefix.
                None => return self.fail("engine stream ended".into()),
            };
            match ev {
                EngineEvent::Tokens(t) => {
                    if !t.ids.is_empty() {
                        self.first_token.get_or_insert_with(Instant::now);
                    }
                    if let Some(c) = &mut self.context {
                        c.grow(t.ids.len());
                    }
                    for (idx, &id) in t.ids.iter().enumerate() {
                        self.ids.push(id);
                        if self.stopped.is_some() {
                            continue;
                        }
                        self.kept = self.ids.len();
                        let tb = self.app.tok.token_bytes(id);
                        self.gen_bytes.extend_from_slice(tb);
                        self.gen_ends.push(self.gen_bytes.len());
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        if self.want_logprobs {
                            let lp = t.logprobs.as_ref().and_then(|v| v.get(idx).copied()).unwrap_or(0.0);
                            let mut top_arr = Vec::new();
                            if self.n_top_logprobs > 0 {
                                if let Some(top) = &t.top {
                                    let base = idx * self.n_top_logprobs;
                                    let end = (base + self.n_top_logprobs).min(top.len());
                                    for &(tid, tlp) in &top[base..end] {
                                        let tbytes = self.app.tok.token_bytes(tid);
                                        top_arr.push(json!({
                                            "token": String::from_utf8_lossy(tbytes),
                                            "logprob": tlp,
                                            "bytes": tbytes,
                                        }));
                                    }
                                }
                            }
                            let entry = json!({
                                "token": String::from_utf8_lossy(tb),
                                "logprob": lp,
                                "bytes": tb,
                                "top_logprobs": top_arr,
                            });
                            self.token_logprobs.push(entry.clone());
                            self.stream_logprobs.push(entry);
                        }
                        let mut text = String::new();
                        self.dec.push(&self.app.tok, id, &mut text);
                        let marker = if self.app.think_end_id == Some(id) {
                            Some(ControlMarker::ThinkEnd)
                        } else if self.app.eos_id == Some(id) {
                            Some(ControlMarker::Eos)
                        } else if self.app.dsml_id == Some(id) {
                            Some(ControlMarker::Dsml)
                        } else {
                            None
                        };
                        let hit = self.push_stop_text(&text, marker, out);
                        if self.parser.tool_error().is_some() {
                            break;
                        }
                        if hit {
                            self.stopped = Some(Finish::Stop);
                            self.cancelled = true;
                            self.app.engine.cancel(self.req_id);
                        } else if let Some(g) = &self.app.cfg.loop_guard {
                            let out_ids = &self.ids[..self.kept];
                            let from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                            let start = if from == 0 { 0 } else { self.gen_ends[from - 1] };
                            let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                            if let Some(keep) = g.check(out_ids, &tail) {
                                eprintln!("req {}: repetition loop after {} tokens; keeping {keep}", self.req_id, out_ids.len());
                                self.stopped = Some(Finish::Stop);
                                self.cancelled = true;
                                self.app.engine.cancel(self.req_id);
                            }
                        }
                    }
                    // Do not keep decoding invisible tokens. Also check a stop ID's flush.
                    if let Some(error) = self.parser.tool_error() {
                        return self.fail(error.into());
                    }
                    if !out.is_empty() {
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    self.done = true;
                    // the engine is done with it: its tokens leave the in-flight context now
                    self.context.take();
                    if d.reason == DoneReason::Error {
                        return self.fail(if d.error.is_empty() { "engine error".into() } else { d.error });
                    }
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    self.parser.finish(out);
                    let finish = match Finish::from_output(&self.parser, self.stopped, d.reason) {
                        Ok(finish) => finish,
                        Err(e) => return self.fail(e.into()),
                    };
                    let kept = &self.ids[..self.kept];
                    let reasoning = match self.app.think_end_id {
                        Some(te) if self.parser_was_thinking() => kept.iter().position(|&x| x == te).unwrap_or(kept.len()),
                        _ => 0,
                    };
                    // An image session is only safe to reuse when its stored ids cover everything
                    // the engine kept. After our own cancel, or an engine-side cancel, that is not
                    // guaranteed (queued/fed tokens the frontend never received); discard it.
                    let discard_image = self.image_history.is_some()
                        && (self.cancelled || d.reason == DoneReason::Cancelled);
                    let evicted = if discard_image || self.parser.tool_call_incomplete() {
                        self.abandon_session();
                        Vec::new()
                    } else {
                        self.app.sessions.lock().unwrap().finish(
                            self.session_id,
                            &self.finish_text,
                            &self.prompt_ids,
                            &self.ids,
                            &self.app.tok,
                            self.image_history.as_ref(),
                        )
                    };
                    for s in evicted {
                        self.app.engine.release(s);
                    }
                    let usage = Usage { prompt: self.prompt_ids.len(), cached: d.cached_tokens, completion: self.kept, reasoning };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    if let Some(first_token) = self.first_token {
                        let mut completed = self.app.completion_metrics.lock().unwrap();
                        let prompt = usage.prompt as u64;
                        completed.prompt_tokens += prompt;
                        completed.cached_tokens += u64::from(usage.cached).min(prompt);
                        completed.ttft += first_token - self.received_at;
                        completed.prefill += Duration::from_micros(d.prefill_us);
                        completed.queue += Duration::from_micros(d.queue_us);
                        completed.decode += Duration::from_micros(d.decode_us);
                        completed.count += 1;
                    }
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}; ttft {:.3} s, {:.1} tok/s; handler_ttft_ms={}",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        ttft,
                        if total > ttft { usage.completion as f64 / (total - ttft) } else { 0.0 },
                        self.first_token.map(|t| (t - self.received_at).as_millis().to_string()).unwrap_or_else(|| "-".into())
                    );
                    let stop_sequence = if finish == Finish::Stop { self.stopper.matched().map(str::to_string) } else { None };
                    return Some(Ok(End { finish, usage, stop_sequence }));
                }
            }
        }
    }

    /// Forward decoded text (and optional authenticated control marker) through StopMatcher into
    /// StreamParser while preserving exact byte offsets across StopMatcher holdback.
    fn push_stop_text(&mut self, text: &str, marker: Option<ControlMarker>, out: &mut Vec<Delta>) -> bool {
        if let Some(kind) = marker {
            if !text.is_empty() {
                self.pending_markers.push((self.stop_in_bytes, kind));
            }
        }
        self.stop_in_bytes += text.len();
        let (pass, hit) = self.stopper.push(text);
        self.emit_passed(&pass, out);
        if hit {
            self.pending_markers.clear();
        }
        hit
    }

    fn emit_passed(&mut self, pass: &str, out: &mut Vec<Delta>) {
        if pass.is_empty() {
            return;
        }
        let start = self.stop_out_bytes;
        let end = start + pass.len();
        self.stop_out_bytes = end;
        let mut local = Vec::new();
        self.pending_markers.retain(|&(abs_off, kind)| {
            if abs_off < start {
                false
            } else if abs_off < end {
                local.push((abs_off - start, kind));
                false
            } else {
                true
            }
        });
        self.parser.push_marked(pass, &local, out);
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut rest = String::new();
        self.dec.finish(&mut rest);
        let hit = self.push_stop_text(&rest, None, out);
        if !hit {
            let tail = self.stopper.finish();
            self.emit_passed(&tail, out);
        }
    }

    fn parser_was_thinking(&self) -> bool {
        self.prompt_text.ends_with(crate::encoding::THINK_START)
    }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if !self.done {
            // The client went away mid-request.
            self.app.engine.cancel(self.req_id);
            if self.image_history.is_some() || self.parser.tool_call_incomplete() {
                // The engine may have fed more tokens than we received before the cancel took
                // effect; a text session can tolerate that (ids define its KV), an image session
                // cannot (image marks would not cover the engine-only suffix). Never commit a
                // partially streamed tool invocation to either kind of session.
                self.abandon_session();
            } else {
                // A cancelled text session keeps what it processed, of which what we received is
                // a prefix: still good for the conversation's next turn.
                let evicted = self.app.sessions.lock().unwrap().finish(
                    self.session_id,
                    &self.finish_text,
                    &self.prompt_ids,
                    &self.ids,
                    &self.app.tok,
                    None,
                );
                for s in evicted {
                    self.app.engine.release(s);
                }
            }
        }
    }
}

/// Ensures a planned session and its fork-parent reservation are cleaned up if `start()` is
/// cancelled or fails before `Gen` takes ownership.
struct PlanGuard {
    app: Arc<App>,
    session_id: u64,
    base_session_id: u64,
    active: bool,
}

impl PlanGuard {
    fn disarm(mut self) {
        self.active = false;
        let evicted = self.app.sessions.lock().unwrap().unpin_fork(self.base_session_id);
        for s in evicted {
            self.app.engine.release(s);
        }
    }
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        if self.active {
            let evicted = {
                let mut t = self.app.sessions.lock().unwrap();
                t.unplan(self.session_id);
                t.unpin_fork(self.base_session_id)
            };
            for s in evicted {
                self.app.engine.release(s);
            }
        }
    }
}

pub(crate) async fn start(app: &Arc<App>, p: &Prepared, pass: Pass, received_at: Instant) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    if !p.images.is_empty() {
        return start_images(app, p, pass, info, received_at).await;
    }
    let (plan, prediction, guard) = {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let special_spans = p.special_spans.clone();
        let parts = p.prediction.clone();
        tokio::task::spawn_blocking(move || {
            // copy drafts: the prediction's ids, its parts kept apart by an id the engine never drafts
            let mut pred: Vec<u32> = Vec::new();
            for part in &parts {
                if pred.len() >= app2.cfg.prediction_max {
                    break;
                }
                if !pred.is_empty() {
                    pred.push(u32::MAX);
                }
                pred.extend(app2.tok.encode_parallel(part, app2.cfg.tokenize_threads));
            }
            pred.truncate(app2.cfg.prediction_max);
            let (plan, released) = if special_spans.is_some() {
                let ids = app2.tok.encode_prompt(&EncodedPrompt { text, special_spans }, app2.cfg.tokenize_threads);
                let mut t = app2.sessions.lock().unwrap();
                t.plan_ids(ids)
            } else {
                let mut t = app2.sessions.lock().unwrap();
                t.plan(&text, &app2.tok, app2.cfg.tokenize_threads)
            };
            // This job can outlive start(). Deliver every eviction after unlocking, even if
            // the caller has already gone and the returned guard will be dropped immediately.
            for s in released {
                app2.engine.release(s);
            }
            let guard = PlanGuard {
                app: app2,
                session_id: plan.session_id,
                base_session_id: plan.base_session_id,
                active: true,
            };
            (plan, pred, guard)
        })
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        drop(guard);
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("the prompt is {} tokens; the context window is {ctx}", plan.ids.len()),
        ));
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            // An image -> text fork has no image payload, but must still hard-cap KV
            // before the first removed span. A normal byte planner's hint is advisory.
            | if plan.cross_kind { crate::protocol::FLAG_REUSE_CAP } else { 0 }
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if p.logprobs { FLAG_LOGPROBS } else { 0 }
            | if prediction.is_empty() { 0 } else { crate::protocol::FLAG_PREDICTION },
        n_top_logprobs: p.top_logprobs,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: None,
        prediction,
    };
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => {
            guard.disarm();
            x
        }
        Err(e) => {
            drop(guard);
            return Err(unavailable(e));
        }
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {}", plan.describe(p.prompt.len()));
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prompt_text: p.prompt.clone(),
        finish_text: p.prompt.clone(),
        image_history: None,
        context: Some(ContextShare::new(&app.context_tokens, plan.ids.len())),
        prompt_ids: plan.ids,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        stop_in_bytes: 0,
        stop_out_bytes: 0,
        pending_markers: Vec::new(),
        parser: p.parser(),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs as usize,
        token_logprobs: Vec::new(),
        stream_logprobs: Vec::new(),
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        done: false,
        cancelled: false,
        received_at,
        t0: Instant::now(),
        first_token: None,
    })
}

fn vision_error(e: String) -> ApiError {
    if crate::vision::is_request_error(&e) {
        ApiError::bad_request(e)
    } else if crate::vision::is_row_store_busy(&e) {
        ApiError { retry_after: Some(IMAGE_RETRY_AFTER_S), ..ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", e) }
    } else {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e)
    }
}

/// All occurrences count toward context. With paged rank 0 send only descriptors here; even
/// the prefix may be requested later if the selected KV snapshot is older than prefix_hint.
async fn start_images(app: &Arc<App>, p: &Prepared, pass: Pass, info: crate::protocol::HelloEngine, received_at: Instant) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    let image_timeout = Duration::from_secs(90 + 20 * p.images.len().min(100).saturating_sub(1) as u64);
    // Tokenizing placeholders does not depend on vision. Expand them only after both jobs finish.
    let mut batch = app.engine.vision_batch().map_err(|e| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e))?;
    let started = Instant::now();
    let ep = EncodedPrompt { text: p.prompt.clone(), special_spans: p.special_spans.clone() };
    let tok = app.tok.clone();
    let threads = app.cfg.tokenize_threads;
    let tokenization = tokio::task::spawn_blocking(move || (tok.encode_prompt(&ep, threads), started.elapsed()));
    let (enc, stats, image_flags) = if let Some(epoch) = batch.paged_epoch {
        let (enc, pages) = crate::vision::paged::describe(&p.images, &p.history_images, epoch,
            info.max_context as usize, image_timeout).await.map_err(vision_error)?;
        batch.pages = Some(pages);
        (enc, None, crate::protocol::FLAG_IMAGES_PAGED)
    } else {
        let (enc, stats) = crate::vision::encode_native(&mut batch, &p.images, &p.history_images,
            image_timeout, app.cfg.max_image_rows).await.map_err(vision_error)?;
        (enc, Some(stats), crate::protocol::FLAG_IMAGES_LEASE)
    };
    let (ids, tokenize) = tokenization.await.map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?;
    let (ids, starts) = crate::vision::expand(&ids, &enc.rows).map_err(bad)?;
    // Paged marks include the connection epoch, grid and full original SHA; legacy marks hash rows.
    let fingerprints = crate::vision::row_fingerprints(&enc);
    let (n_images, n_rows, encoder_ms) = (enc.rows.len(), enc.rows.iter().sum::<u32>(), enc.ms);
    let marks: Vec<ImageMark> = (0..n_images)
        .map(|i| ImageMark { start: starts[i] as usize, rows: enc.rows[i], fingerprint: fingerprints[i] })
        .collect();
    let ctx = info.max_context as usize;
    if ids.len() >= ctx {
        return Err(bad(format!("the prompt is {} tokens with its images; the context window is {ctx}", ids.len())));
    }
    let max_new = (p.max_tokens as usize).min(ctx - ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let (plan, released, guard) = {
        let mut t = app.sessions.lock().unwrap();
        let (plan, released) = t.plan_images(ids, &marks);
        let guard = PlanGuard {
            app: app.clone(),
            session_id: plan.session_id,
            base_session_id: plan.base_session_id,
            active: true,
        };
        (plan, released, guard)
    };
    for s in released {
        app.engine.release(s);
    }
    let (session_id, base_session_id, reused) = (plan.session_id, plan.base_session_id, plan.reused);
    // Image sessions compare ids and marks, never text. Don't materialize up to a million
    // placeholder spellings solely to measure the rendered byte length.
    let plan_desc = plan.describe(plan.ids.iter().map(|&id| app.tok.token_bytes(id).len()).sum());
    let ids = plan.ids;
    let history = ImageHistory { prompt_tokens: ids.len(), marks };
    let submit = Submit {
        req_id: 0,
        session_id,
        base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: crate::protocol::FLAG_IMAGES
            | image_flags
            | FLAG_KEEP
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if p.logprobs { FLAG_LOGPROBS } else { 0 }
            | crate::protocol::FLAG_REUSE_CAP,
        n_top_logprobs: p.top_logprobs,
        prefix_hint: reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: ids.clone(),
        images: Some(match &batch.pages {
            Some(pages) => pages.payload(&starts),
            None => crate::vision::payload(&starts, enc),
        }),
        prediction: Vec::new(),
    };
    let (req_id, rx) = match batch.submit(submit) {
        Ok(x) => {
            guard.disarm();
            x
        }
        Err(e) => {
            drop(guard);
            return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e));
        }
    };
    let timings = match stats {
        Some(s) => format!("encoder {encoder_ms:.0} ms; lookup_hits={} batches={} patch_bytes={}", s.hits, s.lookups, s.patch_bytes),
        None => format!("paged metadata_ms={encoder_ms:.0} leases=0"),
    };
    eprintln!("req {req_id} images: {n_images} ({n_rows} rows), {timings}; prompt {} ids, prefix {} ids; {plan_desc}; tokenize_ms={} handler_to_submit_ms={}",
        ids.len(), reused, tokenize.as_millis(), received_at.elapsed().as_millis());
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id,
        prompt_text: p.prompt.clone(),
        finish_text: String::new(),
        image_history: Some(history),
        context: Some(ContextShare::new(&app.context_tokens, ids.len())),
        prompt_ids: ids,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        stop_in_bytes: 0,
        stop_out_bytes: 0,
        pending_markers: Vec::new(),
        parser: p.parser(),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs as usize,
        token_logprobs: Vec::new(),
        stream_logprobs: Vec::new(),
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        done: false,
        cancelled: false,
        received_at,
        t0: Instant::now(),
        first_token: None,
    })
}

/// A request that may be answered: its prompt, the record --dump-dir keeps of it, and its pass at the
/// gate (none for a stream that waits there: it starts at once and waits inside).
pub(crate) struct Admitted {
    pub(crate) p: Prepared,
    pub(crate) req: Value,
    pub(crate) pass: Option<Pass>,
    pub(crate) received_at: Instant,
}

/// What every generating route does with an OpenAI-shaped request before it answers: video expanded,
/// the prompt rendered, and the gate. `record` is what --dump-dir writes as the
/// request (the client's own body when the route translated it), by default `req` itself.
pub(crate) async fn admit(app: &Arc<App>, req: Value, record: Option<Value>, received_at: Instant) -> Result<Admitted, ApiError> {
    admit_with_tools(app, req, record, received_at, None).await
}

pub(crate) async fn admit_with_tools(app: &Arc<App>, mut req: Value, record: Option<Value>, received_at: Instant,
                                    active_tools: Option<HashSet<String>>) -> Result<Admitted, ApiError> {
    let has_media = req.get("messages").and_then(Value::as_array).map_or(false, |ms| {
        ms.iter().any(|m| {
            m.get("content").and_then(Value::as_array).map_or(false, |parts| {
                parts.iter().any(|p| matches!(p.get("type").and_then(Value::as_str), Some("image_url" | "video_url" | "input_image")))
            })
        })
    });
    if let Err((lvl, avail_mib)) = app.pressure.check_admit(has_media) {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "memory_pressure",
            format!("server under unified-memory pressure ({}, {avail_mib} MiB available); retry shortly", lvl.as_str()),
        ));
    }
    if let Err(e) = crate::video::expand(&mut req, app.cfg.vision_addr.as_deref()).await {
        return Err(if e.starts_with("cannot read") { ApiError::bad_request(e) } else { ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) });
    }
    let p = prepare_with_tools(&app.cfg, &req, active_tools).map_err(ApiError::bad_request)?;
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() { record.unwrap_or(req) } else { Value::Null };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return Ok(Admitted { p, req, pass: None, received_at });
    }
    let pass = app.gate.enter(&app.engine).await.map_err(refused)?;
    Ok(Admitted { p, req, pass: Some(pass), received_at })
}

fn generation_error(e: String) -> ApiError {
    if e.starts_with("numerical_corruption") {
        ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "numerical_error", e)
    } else if e.starts_with("vision:") || crate::vision::is_request_error(&e) || crate::vision::is_row_store_busy(&e) {
        vision_error(e)
    } else {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e)
    }
}

/// A non-streamed answer: everything the model said, and how it ended.
pub(crate) async fn collect(gen: &mut Gen) -> Result<(Vec<Delta>, End), ApiError> {
    let mut all = Vec::new();
    let mut out = Vec::new();
    loop {
        let end = gen.next(&mut out).await;
        all.append(&mut out);
        match end {
            None => continue,
            Some(Ok(end)) => return Ok((all, end)),
            Some(Err(e)) => return Err(generation_error(e)),
        }
    }
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: axum::body::Body) -> Response {
    let (body, excess, permit) = match upload(&app, &headers, body).await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let received_at = Instant::now();
    let mut req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    let images = match crate::history_images::HistoryImages::compact_messages(&mut req, false, excess) {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    drop(permit);
    let Admitted { mut p, req, pass, received_at } = match admit(&app, req, None, received_at).await {
        Ok(a) => a,
        Err(e) => return e.response(),
    };
    p.history_images = images;
    if p.stream {
        let wire = OpenAiWire { id: format!("chatcmpl-{}", app.random_hex(24)), created: now_secs(), include_usage: p.include_usage, app: app.clone() };
        return stream(app, p, req, pass, received_at, wire);
    }
    let mut gen = match start(&app, &p, pass.expect("a request that is not a stream has passed the gate"), received_at).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req, &p, &gen);
    let (mode, logprobs) = (p.mode, p.logprobs);
    drop((req, p));
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = app.cfg.model_name.clone();
    // non-streaming
    let (deltas, End { finish, usage, .. }) = match collect(&mut gen).await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for d in deltas {
        match d {
            Delta::Reasoning(s) => reasoning.push_str(&s),
            Delta::Content(s) => content.push_str(&s),
            Delta::ToolCall(_, name, args) => calls.push(tool_call_json(app.cfg.encoding, None, app.random_hex(24), &name, args)),
            // Non-stream parsers only produce complete ToolCall deltas.
            Delta::ToolCallStart(_, _) | Delta::ToolCallArgs(_, _) | Delta::ToolCallEnd(_) => {}
        }
    }
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let logprobs_val = if logprobs { json!({"content": gen.token_logprobs}) } else { Value::Null };
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": logprobs_val, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// The request's record, with --dump-dir.
pub(crate) fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        let rec = json!({"request": req, "prompt": p.prompt, "ids": gen.prompt_ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

/// Logprob entries accumulated for a non-stream response (one per generated token).
pub(crate) fn gen_token_logprobs(gen: &Gen) -> &[Value] {
    &gen.token_logprobs
}

/// How a streamed route writes SSE events from the shared `stream` driver.
pub(crate) trait Wire: Send + 'static {
    /// Emitted once the engine has accepted the request and its prompt token count is known.
    fn start(&mut self, prompt_tokens: usize) -> Vec<Event>;
    /// Emitted for each parsed piece of the model's output.
    fn delta(&mut self, d: Delta) -> Vec<Event>;
    /// Emitted with optional per-token logprobs when the client requested `logprobs: true`.
    fn delta_with_logprobs(&mut self, d: Delta, _lp: Option<Vec<Value>>) -> Vec<Event> {
        self.delta(d)
    }
    /// Emitted when generation ends cleanly.
    fn finish(&mut self, end: &End) -> Vec<Event>;
    /// Emitted if the stream fails while waiting at the gate, starting, or mid-generation.
    fn error(&mut self, e: &ApiError) -> Vec<Event>;
    /// What a stream sends when nothing else has been sent for KEEP_ALIVE.
    fn keep_alive(&self) -> KeepAlive {
        KeepAlive::new().interval(KEEP_ALIVE)
    }
}

/// OpenAI's chat.completion.chunk stream, ended by `[DONE]`.
struct OpenAiWire {
    app: Arc<App>,
    id: String,
    created: u64,
    include_usage: bool,
}

impl OpenAiWire {
    fn chunk(&self, delta: Value, logprobs: Value, finish: Option<&str>) -> Event {
        let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.app.cfg.model_name,
                       "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}]});
        Event::default().data(v.to_string())
    }
}

impl Wire for OpenAiWire {
    fn start(&mut self, _prompt_tokens: usize) -> Vec<Event> {
        vec![self.chunk(json!({"role": "assistant", "content": ""}), Value::Null, None)]
    }
    fn delta(&mut self, d: Delta) -> Vec<Event> {
        self.delta_with_logprobs(d, None)
    }
    fn delta_with_logprobs(&mut self, d: Delta, lp: Option<Vec<Value>>) -> Vec<Event> {
        let delta = match d {
            Delta::Reasoning(s) => json!({"reasoning_content": s}),
            Delta::Content(s) => json!({"content": s}),
            Delta::ToolCall(i, name, args) => {
                json!({"tool_calls": [tool_call_json(self.app.cfg.encoding, Some(i), self.app.random_hex(24), &name, args)]})
            }
            Delta::ToolCallStart(i, name) => {
                json!({"tool_calls": [tool_call_json(self.app.cfg.encoding, Some(i), self.app.random_hex(24), &name, String::new())]})
            }
            Delta::ToolCallArgs(i, frag) => json!({"tool_calls": [{"index": i, "function": {"arguments": frag}}]}),
            Delta::ToolCallEnd(_) => return Vec::new(),
        };
        let lp_val = match lp {
            Some(v) if !v.is_empty() => json!({"content": v}),
            _ => Value::Null,
        };
        vec![self.chunk(delta, lp_val, None)]
    }
    fn finish(&mut self, end: &End) -> Vec<Event> {
        let mut events = vec![self.chunk(json!({}), Value::Null, Some(end.finish.as_str()))];
        if self.include_usage {
            let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                           "model": self.app.cfg.model_name, "choices": [], "usage": end.usage.json()});
            events.push(Event::default().data(v.to_string()));
        }
        events.push(Event::default().data("[DONE]"));
        events
    }
    fn error(&mut self, e: &ApiError) -> Vec<Event> {
        vec![Event::default().data(e.json().to_string()), Event::default().data("[DONE]")]
    }
}

/// Send events in order; false once the client has gone.
async fn send_all(tx: &mpsc::Sender<Event>, events: Vec<Event>) -> bool {
    for e in events {
        if tx.send(e).await.is_err() {
            return false;
        }
    }
    true
}

const MAX_SSE_HOLD_MS: u64 = 35;
const MAX_PENDING_EVENTS: usize = 32;

fn sse_pace_ms(interval_ms: f64, cap_ms: f64) -> f64 {
    interval_ms.clamp(cap_ms.min(6.0), cap_ms)
}

/// Smooth bursts of verified tokens, not engine reads. The FIFO is bounded independently
/// of the client-facing channel; a slow client still applies normal send backpressure.
struct SsePacer {
    cap_ms: f64,
    pending: VecDeque<(Event, TokioInstant)>,
    last_send: Option<TokioInstant>,
    step_start: Option<TokioInstant>,
    burst: usize,
    step_ema_ms: f64,
    burst_ema: f64,
}

impl SsePacer {
    fn new(setting: Option<&str>) -> Self {
        let cap_ms = setting.and_then(|s| s.parse::<u64>().ok()).unwrap_or(0).min(MAX_SSE_HOLD_MS);
        Self {
            cap_ms: cap_ms as f64, pending: VecDeque::new(), last_send: None, step_start: None,
            burst: 0, step_ema_ms: 38.0, burst_ema: 2.0,
        }
    }

    fn observe(&mut self, now: TokioInstant, added: usize) {
        if let Some(start) = self.step_start {
            let ms = now.saturating_duration_since(start).as_secs_f64() * 1e3;
            if ms <= 8.0 {
                self.burst += added;
                return;
            }
            // Estimate step duration and events per step together. Ignore long pauses.
            if ms <= 120.0 {
                self.step_ema_ms = 0.8 * self.step_ema_ms + 0.2 * ms;
                self.burst_ema = 0.8 * self.burst_ema + 0.2 * self.burst as f64;
            }
        }
        self.step_start = Some(now);
        self.burst = added;
    }

    fn deadline(&self) -> TokioInstant {
        let queued = self.pending[0].1;
        let Some(prev) = self.last_send else { return queued };
        let mut ms = sse_pace_ms(self.step_ema_ms / self.burst_ema.max(1.0), self.cap_ms);
        if self.pending.len() > 8 {
            ms = self.cap_ms.min(2.0); // catch up
        } else if self.pending.len() == 1 && self.step_ema_ms > 28.0 {
            ms = (ms * 1.15).min(self.cap_ms); // a small reserve for slow singleton steps
        }
        (prev + Duration::from_secs_f64(ms / 1e3)).min(queued + Duration::from_millis(MAX_SSE_HOLD_MS))
    }

    async fn wait_due(&self) {
        let at = self.deadline();
        if at > TokioInstant::now() {
            tokio::time::sleep_until(at).await;
        }
    }

    async fn send_front(&mut self, tx: &mpsc::Sender<Event>) -> bool {
        let (event, _) = self.pending.pop_front().expect("a queued SSE event");
        if tx.send(event).await.is_err() {
            return false;
        }
        self.last_send = Some(TokioInstant::now());
        true
    }

    async fn flush(&mut self, tx: &mpsc::Sender<Event>) -> bool {
        while !self.pending.is_empty() {
            if !self.send_front(tx).await {
                return false;
            }
        }
        true
    }

    async fn push(&mut self, tx: &mpsc::Sender<Event>, events: Vec<Event>, urgent: bool) -> bool {
        if self.cap_ms == 0.0 {
            return send_all(tx, events).await;
        }
        let now = TokioInstant::now();
        if !events.is_empty() {
            self.observe(now, events.len());
        }
        // Send the entire first delta (including any block/item headers) without delay.
        // Tool boundaries flush the preceding FIFO, even if the wire emits no end event.
        if self.last_send.is_none() || urgent || self.pending.len() + events.len() > MAX_PENDING_EVENTS {
            if !self.flush(tx).await {
                return false;
            }
            if !events.is_empty() {
                if !send_all(tx, events).await {
                    return false;
                }
                self.last_send = Some(TokioInstant::now());
            }
        } else {
            self.pending.extend(events.into_iter().map(|event| (event, now)));
        }
        true
    }
}

/// A streamed answer, written by `wire`. Without a pass it waits at the gate first: the stream starts
/// at once with a comment saying why, and a refusal (the hold limit, a shutdown) is its error event.
/// Any stream gets the wire's keep-alive after KEEP_ALIVE without an event (waiting at the gate, or
/// for a long prefill).
pub(crate) fn stream<W: Wire>(app: Arc<App>, p: Prepared, req: Value, pass: Option<Pass>, received_at: Instant, mut wire: W) -> Response {
    let keep_alive = wire.keep_alive();
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    biased;
                    _ = tx.closed() => return, // the client went away: counted out at the gate
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => {
                            send_all(&tx, wire.error(&refused(r))).await;
                            return;
                        }
                    },
                }
            }
        };
        let started = tokio::select! {
            // PlanGuard rolls back abandoned planning jobs. Once submitted, Gen owns cancellation.
            biased;
            _ = tx.closed() => return,
            result = start(&app, &p, pass, received_at) => result,
        };
        let mut gen = match started {
            Ok(g) => g,
            Err(e) => {
                send_all(&tx, wire.error(&e)).await;
                return;
            }
        };
        dump(&app, &req, &p, &gen);
        drop((req, p)); // pending owns recoverable compressed sources; do not retain base64 through decode
        if !send_all(&tx, wire.start(gen.prompt_ids.len())).await {
            return;
        }
        let mut pacer = SsePacer::new(std::env::var("DSGB10_SSE_PACE_MS").ok().as_deref());
        let mut out = Vec::new();
        loop {
            // Gen::next only suspends in rx.recv(), with all consumed tokens already in Gen
            // and no pending output in `out`. A timer can safely interrupt that wait.
            let end = tokio::select! {
                biased;
                _ = tx.closed() => return,
                _ = pacer.wait_due(), if !pacer.pending.is_empty() => {
                    if !pacer.send_front(&tx).await {
                        return;
                    }
                    continue;
                }
                result = gen.next(&mut out) => result,
            };
            let mut lp_once = if gen.want_logprobs && !gen.stream_logprobs.is_empty() {
                Some(std::mem::take(&mut gen.stream_logprobs))
            } else {
                None
            };
            for d in out.drain(..) {
                let urgent = matches!(d, Delta::ToolCallStart(..) | Delta::ToolCallEnd(_) | Delta::ToolCall(..));
                let lp = if matches!(d, Delta::Content(_)) { lp_once.take() } else { None };
                if !pacer.push(&tx, wire.delta_with_logprobs(d, lp), urgent).await {
                    return; // client gone; dropping gen cancels the request
                }
            }
            let Some(end) = end else { continue };
            // Include deltas emitted by parser.finish(), in order, before either terminal.
            if !pacer.flush(&tx).await || tx.is_closed() {
                return;
            }
            let terminal = match end {
                Ok(end) => wire.finish(&end),
                Err(e) => wire.error(&generation_error(e)),
            };
            send_all(&tx, terminal).await;
            break;
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(keep_alive).into_response()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn sse_pacing_is_opt_in_and_respects_small_caps_and_queue_age() {
        for setting in [None, Some(""), Some("0"), Some("-1"), Some("NaN")] {
            assert_eq!(SsePacer::new(setting).cap_ms, 0.0);
        }
        for cap in [0.0, 1.0, 5.0, 6.0, 24.0, 35.0] {
            assert_eq!(sse_pace_ms(2.0, cap), cap.min(6.0));
            assert_eq!(sse_pace_ms(19.0, cap), cap.min(19.0));
            assert_eq!(sse_pace_ms(50.0, cap), cap);
        }
        let mut p = SsePacer::new(Some("999"));
        assert_eq!(p.cap_ms, 35.0);
        let at = TokioInstant::now();
        p.observe(at, 2);
        p.observe(at + Duration::from_millis(4), 2);
        p.observe(at + Duration::from_millis(20), 1);
        assert!(p.step_ema_ms < 38.0 && p.burst_ema > 2.0);
        p.pending.push_back((Event::default(), at));
        p.last_send = Some(at + Duration::from_millis(34));
        assert_eq!(p.deadline(), at + Duration::from_millis(35));
        p.last_send = Some(at);
        for _ in 0..8 {
            p.pending.push_back((Event::default(), at));
        }
        assert_eq!(p.deadline(), at + Duration::from_millis(2));
        p.cap_ms = 1.0;
        assert_eq!(p.deadline(), at + Duration::from_millis(1));
    }

    #[tokio::test]
    async fn sse_pacing_flushes_first_delta_and_tool_boundaries_in_order() {
        let (tx, rx) = mpsc::channel(16);
        let mut p = SsePacer::new(Some("24"));
        let ev = |s: &str| Event::default().data(s);
        assert!(p.push(&tx, vec![ev("header"), ev("first")], false).await);
        assert_eq!(rx.len(), 2);
        assert!(p.push(&tx, vec![ev("text")], false).await);
        assert_eq!(rx.len(), 2);
        assert!(p.push(&tx, vec![ev("tool")], true).await);
        assert_eq!(rx.len(), 4);
        assert!(p.push(&tx, vec![ev("arguments")], false).await);
        assert!(p.push(&tx, Vec::new(), true).await); // Chat's ToolCallEnd is silent
        assert_eq!(rx.len(), 5);
        assert!(p.push(&tx, vec![ev("tail")], false).await);
        assert!(p.flush(&tx).await);
        drop(tx);
        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
        let body = Sse::new(stream).into_response().into_body();
        let bytes = axum::body::to_bytes(body, 4096).await.unwrap();
        let data: Vec<_> = std::str::from_utf8(&bytes).unwrap().lines().filter_map(|s| s.strip_prefix("data:")).map(str::trim).collect();
        assert_eq!(data, ["header", "first", "text", "tool", "arguments", "tail"]);
    }

    #[tokio::test]
    async fn sse_pacing_bounds_backlog_and_stops_on_disconnect() {
        let (tx, rx) = mpsc::channel(MAX_PENDING_EVENTS + 4);
        let mut p = SsePacer::new(Some("1"));
        for _ in 0..MAX_PENDING_EVENTS + 2 {
            assert!(p.push(&tx, vec![Event::default().data("x")], false).await);
            assert!(p.pending.len() <= MAX_PENDING_EVENTS);
        }
        assert_eq!(rx.len() + p.pending.len(), MAX_PENDING_EVENTS + 2);
        assert!(p.push(&tx, vec![Event::default().data("last")], false).await);
        drop(rx);
        assert!(!p.flush(&tx).await);
    }

    #[test]
    fn unfinished_second_tool_overrides_previous_success() {
        let calls = crate::encoding::render_tool_calls(&[
            (json!("read"), json!({"path": "a"})), (json!("write"), json!({"text": "payload"})),
        ]);
        let parse = |s: &str, streaming| {
            let mut parser = StreamParser::with_tools_streaming(ThinkingMode::Chat, true, streaming);
            let marks: Vec<_> = s.match_indices(DSML).map(|(offset, _)| (offset, ControlMarker::Dsml)).collect();
            let mut deltas = Vec::new();
            parser.push_marked(s, &marks, &mut deltas);
            parser.finish(&mut deltas);
            parser
        };
        for streaming in [true, false] {
            let cut = parse(&calls[..calls.find("payload").unwrap() + 3], streaming);
            assert_eq!(cut.tool_calls_seen(), 1);
            assert_eq!(Finish::from_output(&cut, None, DoneReason::Length), Ok(Finish::Length));
            assert_eq!(Finish::from_output(&cut, Some(Finish::Stop), DoneReason::Cancelled), Ok(Finish::Length));
            let malformed = parse(&calls.replace("true\">payload", "false\">payload"), streaming);
            assert_eq!(malformed.tool_calls_seen(), 1);
            assert_eq!(Finish::from_output(&malformed, None, DoneReason::Stop), Err("Malformed DSML tool invocation"));
            assert_eq!(Finish::from_output(&parse(&calls, streaming), None, DoneReason::Stop), Ok(Finish::ToolCalls));
        }
    }

    #[test]
    fn dynamic_messages_check_names_before_streaming_or_emitting_calls() {
        use crate::anthropic::to_chat_request;
        for streaming in [true, false] {
            let req = json!({"tools":[{"name":"old"},{"name":"new","defer_loading":true},{"name":"later","defer_loading":true}],
                "stream":streaming,"messages":[{"role":"user","content":"go"},{"role":"system","content":[
                    {"type":"tool_removal","tool":{"type":"tool_reference","name":"old"}},
                    {"type":"tool_addition","tool":{"type":"tool_reference","name":"new"}}]}]});
            let t = to_chat_request(&req, &|_, _| None).unwrap();
            let prepared = prepare_with_tools(&cfg(), &t.chat, t.active_tools).unwrap();
            for name in ["new", "old", "later", "invented"] {
                let mut parser = prepared.parser();
                let mut deltas = vec![];
                let text = crate::encoding::render_tool_calls(&[(json!(name), json!({"x":42}))]);
                for (i, c) in text.char_indices() {
                    let marks: &[(usize, ControlMarker)] = if text[i..].starts_with(DSML) { &[(0, ControlMarker::Dsml)] } else { &[] };
                    parser.push_marked(&text[i..i + c.len_utf8()], marks, &mut deltas);
                }
                parser.finish(&mut deltas);
                let result = Finish::from_output(&parser, None, DoneReason::Stop);
                if name == "new" {
                    assert_eq!(result, Ok(Finish::ToolCalls));
                    assert_eq!(parser.tool_calls_seen(), 1);
                } else {
                    assert!(result.unwrap_err().contains("not active"));
                    assert!(deltas.is_empty(), "{name}: {deltas:?}");
                }
            }
            let all_removed = json!({"stream":streaming,"tools":[{"name":"old"}],"messages":[
                {"role":"user","content":"go"},{"role":"system","content":[
                    {"type":"tool_removal","tool":{"type":"tool_reference","name":"old"}}]}]});
            let empty = to_chat_request(&all_removed, &|_, _| None).unwrap();
            let mut parser = prepare_with_tools(&cfg(), &empty.chat, empty.active_tools).unwrap().parser();
            let text = crate::encoding::render_tool_calls(&[(json!("old"), json!({}))]);
            let marks: Vec<_> = text.match_indices(DSML).map(|(offset, _)| (offset, ControlMarker::Dsml)).collect();
            let mut out = vec![];
            parser.push_marked(&text, &marks, &mut out);
            assert!(out.is_empty() && parser.tool_error().is_some());
            // An untrusted Chat request cannot inject a system tool list into the adapter path.
            let plain = prepare(&cfg(), &json!({"messages":[{"role":"system","content":"s","tools":t.chat["messages"][1]["tools"]},
                {"role":"user","content":"go"}]})).unwrap();
            assert!(!plain.tools && !plain.prompt.contains("## Tools"));
        }
    }

    #[test]
    fn context_share_holds_prompt_and_tokens_until_dropped() {
        let gauge = Arc::new(AtomicU64::new(0));
        let mut a = ContextShare::new(&gauge, 10);
        let b = ContextShare::new(&gauge, 5);
        a.grow(3);
        assert_eq!(gauge.load(Ordering::Relaxed), 18);
        drop(b);
        assert_eq!(gauge.load(Ordering::Relaxed), 13, "a request leaves exactly its own share");
        let mut slot = Some(a);
        slot.take();
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "taking the share at DONE releases it");
    }

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            api_key: None,
            max_tokens_cap: 32768,
            prediction: true,
            prediction_max: 65536,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            loop_guard: None,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_inline_bytes: 0,
            table_max_sessions: 256,
            table_max_tokens: 16 << 20,
        }
    }

    #[test]
    fn predictions() {
        let m = json!([{"role": "user", "content": "hi"}]);
        let p = |pred: Value| prepare(&cfg(), &json!({"messages": m, "prediction": pred})).unwrap().prediction;
        assert_eq!(p(json!({"type": "content", "content": "abc"})), vec!["abc".to_string()]);
        assert_eq!(
            p(json!({"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]})),
            vec!["a".to_string(), "b".to_string()]
        );
        // anything else is no prediction, never an error
        for bad in [
            json!(null),
            json!("text"),
            json!(7),
            json!([1, 2]),
            json!({}),
            json!({"type": "content"}),
            json!({"type": "content", "content": 5}),
            json!({"type": "content", "content": ""}),
            json!({"type": "other", "content": "abc"}),
            json!({"content": "abc"}),
            json!({"type": "content", "content": [{"type": "image", "text": "a"}]}),
            json!({"type": "content", "content": [{"type": "text"}]}),
            json!({"type": "content", "content": ["a"]}),
            json!({"type": "content", "content": {"text": "a"}}),
        ] {
            assert!(p(bad.clone()).is_empty(), "{bad}");
        }
        // off (the default): the field is ignored
        let mut c = cfg();
        c.prediction = false;
        let off = prepare(&c, &json!({"messages": m, "prediction": {"type": "content", "content": "abc"}})).unwrap();
        assert!(off.prediction.is_empty());
        assert!(prepare(&cfg(), &json!({"messages": m})).unwrap().prediction.is_empty());
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is the server's default effort (--effort), as before
        assert_eq!(effort_budget(Some(&json!("medium")), 60).unwrap(), 60);
        assert_eq!(effort_budget(None, 60).unwrap(), 60);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 50), (json!("medium"), 75), (json!("xhigh"), 75), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 50,
                    "high" | "xhigh" => 75,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r["messages"][0]["content"] = json!(vec![image.clone(); 100]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 100);
        r["messages"][0]["content"] = json!(vec![image; 1000]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 1000);
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let _ = s.write_all(&vec![b' '; len]).await; // the server may answer 413 and close before it is all sent
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    #[test]
    fn tool_payload_preserves_nested_function_namespace() {
        let t = json!({
            "type": "function",
            "function": {"name": "search", "namespace": "web", "description": "Find pages"}
        });
        let p = tool_payload(&t).unwrap();
        assert_eq!(p["function"]["namespace"], json!("web"));
        assert_eq!(p["function"]["name"], json!("search"));
    }
}
