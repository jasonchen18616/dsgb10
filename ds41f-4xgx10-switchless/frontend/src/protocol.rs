//! Frames of the front-end ↔ rank-0 protocol (docs/protocol.md, engine/common/frontend_protocol.h).
//! An 8-byte header `{u32 size; u16 type; u16 reserved}`, then `size` payload bytes: a fixed
//! little-endian struct followed by arrays.

use tokio::io::{AsyncRead, AsyncReadExt};

pub const VERSION: u32 = 1;
pub const DEFAULT_SOCKET: &str = "/tmp/dsgb10-engine.sock";
/// Up to 100 image spans, plus room for a 1M-token prompt and framing.
pub const MAX_FRAME: usize = crate::vision::MAX_IMAGES * crate::vision::MAX_IMAGE_ROWS * crate::vision::IMAGE_DIM * 2 + (8 << 20);
/// Safety bounds for paged SUBMIT and one VISION_SUPPLY, not legacy image or lease limits.
pub const MAX_IMAGE_DESCRIPTORS: usize = 16384;
pub const MAX_VISION_PATCHES: usize = 16384;
pub const MAX_VISION_ERROR_BYTES: usize = 1024;
const PATCH_WORDS: usize = 588;
const VISION_PAGE_HEADER: usize = 24; // VisionNeed or VisionSupply
const MAX_VISION_SUPPLY_BYTES: usize = VISION_PAGE_HEADER + MAX_VISION_PATCHES * PATCH_WORDS * 2;

/// A SUBMIT's fields before stop_ids[] (docs/protocol.md).
const SUBMIT_FIXED: usize = 72;

pub const T_HELLO: u16 = 0x01;
pub const T_SUBMIT: u16 = 0x02;
pub const T_CANCEL: u16 = 0x03;
pub const T_RELEASE: u16 = 0x04;
/// engine-native vision (vision_preproc + engine/vision): request id, nh, nw, n patches, reserved, bf16 patches
pub const T_VISION_PREPARE: u16 = 0x05;
/// Return an unconsumed native-vision lease (u64 lease id); unknown/repeated ids are a no-op.
pub const T_VISION_RELEASE: u16 = 0x06;
// Only send LOOKUP if the current HELLO_ENGINE frame advertised this bit in its header.
pub const CAP_VISION_LOOKUP: u16 = 1;
pub const T_VISION_LOOKUP: u16 = 0x07;
pub const T_VISION_LOOKUP_RESULT: u16 = 0x85;
/// Only send a paged SUBMIT if the current HELLO_ENGINE advertised this header bit.
pub const CAP_VISION_PAGED: u16 = 2;
pub const T_VISION_SUPPLY: u16 = 0x08;
pub const T_VISION_NEED: u16 = 0x86;
pub const T_HELLO_ENGINE: u16 = 0x81;
pub const T_TOKENS: u16 = 0x82;
pub const T_DONE: u16 = 0x83;
/// result of T_VISION_PREPARE: id, rows, status, error_len, reserved, lease, digest[32]; then error
/// bytes when status != 0. Status 0 returns only the header (no rows): the engine holds them under `lease`.
pub const T_VISION_RESULT: u16 = 0x84;

pub const FLAG_SEED: u32 = 1;
pub const FLAG_KEEP: u32 = 2;
pub const FLAG_LOGPROBS: u32 = 4;
/// vision: the image part (vision::payload) follows prompt[]
pub const FLAG_IMAGES: u32 = 8;
/// vision lease: the image part after prompt[] is `u32 n`, `ImageSpan spans[n]`, then `n` u64 lease
/// ids (from T_VISION_RESULT) instead of the bf16 rows. Used together with FLAG_IMAGES.
pub const FLAG_IMAGES_LEASE: u32 = 64;
/// With FLAG_IMAGES and FLAG_REUSE_CAP, never FLAG_IMAGES_LEASE: `u32 n`, n spans, then
/// n sources (u32 patch height, u32 patch width, SHA-256 of the original image bytes).
pub const FLAG_IMAGES_PAGED: u32 = 128;
/// copy drafts: the client's `prediction` as token ids after prompt[], their count in the header's
/// reserved word. Drafts only (the engine verifies every token); only requests with a prediction set
/// it, and only with `--prediction`.
pub const FLAG_PREDICTION: u32 = 16;
/// vision: prefix_hint is a hard upper bound on the engine's LCP reuse for this request. The
/// front-end set it to the last token before any changed/removed/reordered image.
pub const FLAG_REUSE_CAP: u32 = 32;

pub const TOK_LOGPROBS: u32 = 1;
pub const TOK_TOP: u32 = 2;

/// A VISION_RESULT: on status 0, `lease` names the bf16 rows kept by the engine and `digest` is their
/// SHA-256; otherwise `error` is not empty. `data` is the legacy inline field and is always empty.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionResult {
    pub id: u64,
    pub rows: u32,
    pub error: String,
    pub data: Vec<u8>,
    pub lease: u64,
    pub digest: [u8; 32],
}

/// Only learned from a successful engine reply, never supplied by an HTTP client.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionKey {
    pub rows: u32,
    pub digest: [u8; 32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoneReason {
    Stop = 0,
    Length = 1,
    Cancelled = 2,
    Context = 3,
    Error = 4,
}

impl DoneReason {
    pub fn from_u32(v: u32) -> DoneReason {
        match v {
            0 => DoneReason::Stop,
            1 => DoneReason::Length,
            2 => DoneReason::Cancelled,
            3 => DoneReason::Context,
            _ => DoneReason::Error,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Submit {
    pub req_id: u64,
    pub session_id: u64,
    pub base_session_id: u64,
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub max_new_tokens: u32,
    pub flags: u32,
    pub n_top_logprobs: u32,
    pub prefix_hint: u32,
    pub stop_ids: Vec<u32>,
    pub prompt: Vec<u32>,
    /// Image part after prompt[] and optional prediction[]: spans and inline rows, leases or
    /// paged sources, selected by the flags. None for text.
    pub images: Option<Vec<u8>>,
    /// copy drafts: the prediction's token ids (with FLAG_PREDICTION); empty for none
    pub prediction: Vec<u32>,
}

impl Submit {
    /// The image part's spans, (start, rows, hash) each, checked against the prompt: every span lies
    /// within it, on image placeholders, in order and without overlap. Empty for a text request.
    pub fn image_spans(&self) -> Result<Vec<(u32, u32, u64)>, String> {
        let Some(part) = &self.images else { return Ok(Vec::new()) };
        let mut r = R { p: part, i: 0 };
        let n = r.image_count(self.flags, self.prompt.len())?;
        let mut spans = Vec::with_capacity(n);
        let mut end = 0usize;
        for _ in 0..n {
            let (start, rows, hash) = r.image_span()?;
            let a = start as usize;
            let b = a.checked_add(rows as usize).ok_or("image span overflow")?;
            if a < end || b > self.prompt.len() || self.prompt[a..b].iter().any(|&id| id != crate::vision::IMAGE_TOKEN_ID) {
                return Err(format!("image span {start}+{rows} is not on image placeholders of the prompt"));
            }
            end = b;
            spans.push((start, rows, hash));
        }
        Ok(spans)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HelloEngine {
    pub version: u32,
    pub max_context: u32,
    pub vocab_size: u32,
    pub eos_id: u32,
    pub max_sessions: u32,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tokens {
    pub req_id: u64,
    pub ids: Vec<u32>,
    pub logprobs: Option<Vec<f32>>,
    /// n_top (id, logprob) pairs per token
    pub top: Option<Vec<(u32, f32)>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub req_id: u64,
    pub reason: DoneReason,
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub completion_tokens: u32,
    pub queue_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub error: String,
}

/// A decoded frame, either direction.
#[derive(Clone, Debug, PartialEq)]
pub enum Frame {
    Hello { version: u32 },
    Submit(Submit),
    Cancel { req_id: u64 },
    Release { session_id: u64 },
    VisionPrepare { id: u64, n_vit_h: u32, n_vit_w: u32, patches: Vec<u16> },
    VisionRelease { lease: u64 },
    VisionLookup { id: u64, keys: Vec<VisionKey> },
    VisionLookupResult { id: u64, busy: bool, leases: Vec<u64> },
    VisionNeed { req_id: u64, ticket: u64, index: u32 },
    VisionSupply { req_id: u64, ticket: u64, index: u32, patches: Vec<u16>, error: String },
    HelloEngine(HelloEngine),
    Tokens(Tokens),
    Done(Done),
    VisionResult(VisionResult),
}

// ------------------------------------------------------------------ encoding

struct W(Vec<u8>);

impl W {
    fn new(ty: u16) -> W {
        let mut v = Vec::with_capacity(64);
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&ty.to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        W(v)
    }
    fn u32(&mut self, x: u32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn u64(&mut self, x: u64) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn f32(&mut self, x: f32) -> &mut Self {
        self.0.extend_from_slice(&x.to_le_bytes());
        self
    }
    fn patches(&mut self, patches: &[u16]) {
        for x in patches {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
    }
    fn u32s(&mut self, xs: &[u32]) -> &mut Self {
        self.0.reserve(xs.len() * 4);
        for x in xs {
            self.0.extend_from_slice(&x.to_le_bytes());
        }
        self
    }
    fn finish(mut self) -> Vec<u8> {
        let size = (self.0.len() - 8) as u32;
        self.0[..4].copy_from_slice(&size.to_le_bytes());
        self.0
    }
}

/// Serialize directly from the preprocessing cache. No intermediate clone of a multi-MiB image.
pub(crate) fn vision_prepare(id: u64, h: u32, w: u32, patches: &[u16]) -> Vec<u8> {
    assert_eq!(patches.len(), h as usize * w as usize * PATCH_WORDS);
    let mut buf = W::new(T_VISION_PREPARE);
    buf.0.reserve_exact(24 + patches.len() * 2);
    buf.u64(id).u32(h).u32(w).u32(h * w).u32(0);
    buf.patches(patches);
    buf.finish()
}

/// Serialize one borrowed patch buffer, or just a bounded UTF-8 error for the matching NEED.
pub(crate) fn vision_supply(req_id: u64, ticket: u64, index: u32, patches: &[u16], error: &str) -> Vec<u8> {
    let mut buf = W::new(T_VISION_SUPPLY);
    buf.u64(req_id).u64(ticket).u32(index).u32(u32::from(!error.is_empty()));
    if error.is_empty() {
        assert!(!patches.is_empty() && patches.len() <= MAX_VISION_PATCHES * PATCH_WORDS && patches.len() % PATCH_WORDS == 0);
        buf.0.reserve_exact(patches.len() * 2);
        buf.patches(patches);
    } else {
        let mut n = error.len().min(MAX_VISION_ERROR_BYTES);
        while !error.is_char_boundary(n) {
            n -= 1;
        }
        buf.0.extend_from_slice(&error.as_bytes()[..n]);
    }
    buf.finish()
}

impl Frame {
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Frame::Hello { version } => {
                let mut w = W::new(T_HELLO);
                w.u32(*version).u32(0);
                w.finish()
            }
            Frame::Submit(s) => {
                let mut w = W::new(T_SUBMIT);
                // the whole frame at once: growing by doubling would hold up to twice an image part
                let npred = if s.flags & FLAG_PREDICTION != 0 { s.prediction.len() as u32 } else { 0 };
                w.0.reserve_exact(SUBMIT_FIXED + 4 * (s.stop_ids.len() + s.prompt.len() + npred as usize) + s.images.as_ref().map_or(0, Vec::len));
                w.u64(s.req_id).u64(s.session_id).u64(s.base_session_id).u64(s.seed);
                w.f32(s.temperature).f32(s.top_p).u32(s.top_k).u32(s.max_new_tokens);
                w.u32(s.flags).u32(s.n_top_logprobs).u32(s.prefix_hint);
                w.u32(s.stop_ids.len() as u32).u32(s.prompt.len() as u32).u32(npred);
                w.u32s(&s.stop_ids).u32s(&s.prompt);
                if npred > 0 {
                    w.u32s(&s.prediction);
                }
                if let Some(img) = &s.images {
                    w.0.extend_from_slice(img);
                }
                w.finish()
            }
            Frame::Cancel { req_id } => {
                let mut w = W::new(T_CANCEL);
                w.u64(*req_id);
                w.finish()
            }
            Frame::Release { session_id } => {
                let mut w = W::new(T_RELEASE);
                w.u64(*session_id);
                w.finish()
            }
            Frame::VisionPrepare { id, n_vit_h, n_vit_w, patches } => vision_prepare(*id, *n_vit_h, *n_vit_w, patches),
            Frame::VisionNeed { req_id, ticket, index } => {
                let mut w = W::new(T_VISION_NEED);
                w.u64(*req_id).u64(*ticket).u32(*index).u32(0);
                w.finish()
            }
            Frame::VisionSupply { req_id, ticket, index, patches, error } => vision_supply(*req_id, *ticket, *index, patches, error),
            Frame::VisionLookup { id, keys } => {
                let mut w = W::new(T_VISION_LOOKUP);
                w.u64(*id).u32(keys.len() as u32).u32(0);
                for key in keys {
                    w.u32(key.rows);
                    w.0.extend_from_slice(&key.digest);
                }
                w.finish()
            }
            Frame::VisionLookupResult { id, busy, leases } => {
                let mut w = W::new(T_VISION_LOOKUP_RESULT);
                w.u64(*id).u32(leases.len() as u32).u32(u32::from(*busy));
                for &lease in leases {
                    w.u64(lease);
                }
                w.finish()
            }
            Frame::VisionRelease { lease } => {
                let mut w = W::new(T_VISION_RELEASE);
                w.u64(*lease);
                w.finish()
            }
            Frame::HelloEngine(h) => {
                let mut w = W::new(T_HELLO_ENGINE);
                w.u32(h.version).u32(h.max_context).u32(h.vocab_size).u32(h.eos_id).u32(h.max_sessions);
                w.u32(h.name.len() as u32);
                w.0.extend_from_slice(h.name.as_bytes());
                w.finish()
            }
            Frame::Tokens(t) => {
                let mut w = W::new(T_TOKENS);
                let flags = if t.logprobs.is_some() { TOK_LOGPROBS } else { 0 } | if t.top.is_some() { TOK_TOP } else { 0 };
                w.u64(t.req_id).u32(t.ids.len() as u32).u32(flags).u32s(&t.ids);
                if let Some(lp) = &t.logprobs {
                    for x in lp {
                        w.f32(*x);
                    }
                }
                if let Some(top) = &t.top {
                    for (id, lp) in top {
                        w.u32(*id).f32(*lp);
                    }
                }
                w.finish()
            }
            Frame::Done(d) => {
                let mut w = W::new(T_DONE);
                w.u64(d.req_id).u32(d.reason as u32).u32(d.prompt_tokens).u32(d.cached_tokens).u32(d.completion_tokens);
                w.u64(d.queue_us).u64(d.prefill_us).u64(d.decode_us).u32(d.error.len() as u32).u32(0);
                w.0.extend_from_slice(d.error.as_bytes());
                w.finish()
            }
            Frame::VisionResult(v) => {
                let mut w = W::new(T_VISION_RESULT);
                let status = if v.error.is_empty() { 0 } else { 1 };
                w.u64(v.id).u32(v.rows).u32(status).u32(v.error.len() as u32).u32(0);
                w.u64(v.lease);
                w.0.extend_from_slice(&v.digest);
                if status != 0 {
                    w.0.extend_from_slice(v.error.as_bytes());
                }
                w.finish()
            }
        }
    }

    /// Decode one frame's payload. `n_top` is the request's n_top_logprobs, needed to size the
    /// top-logprob array of a TOKENS frame (pass 0 if it is not known; such arrays are then rejected).
    pub fn decode(ty: u16, p: &[u8], n_top: impl Fn(u64) -> u32) -> Result<Frame, String> {
        let mut r = R { p, i: 0 };
        let f = match ty {
            T_HELLO => {
                let version = r.u32()?;
                r.u32()?;
                Frame::Hello { version }
            }
            T_SUBMIT => {
                let req_id = r.u64()?;
                let session_id = r.u64()?;
                let base_session_id = r.u64()?;
                let seed = r.u64()?;
                let temperature = r.f32()?;
                let top_p = r.f32()?;
                let top_k = r.u32()?;
                let max_new_tokens = r.u32()?;
                let flags = r.u32()?;
                let n_top_logprobs = r.u32()?;
                let prefix_hint = r.u32()?;
                let n_stop = r.u32()? as usize;
                let n_prompt = r.u32()? as usize;
                let n_pred = r.u32()? as usize;
                let stop_ids = r.u32s(n_stop)?;
                let prompt = r.u32s(n_prompt)?;
                let prediction = if flags & FLAG_PREDICTION != 0 { r.u32s(n_pred)? } else { Vec::new() };
                // One common span table, then exactly one of sources, lease ids or inline rows.
                let images = if flags & (FLAG_IMAGES | FLAG_IMAGES_LEASE | FLAG_IMAGES_PAGED) != 0 {
                    let start = r.i;
                    let n = r.image_count(flags, n_prompt)?;
                    let mut rows = 0usize;
                    let mut lengths = Vec::new();
                    for _ in 0..n {
                        let span = r.image_span()?.1;
                        rows += span as usize;
                        if flags & FLAG_IMAGES_PAGED != 0 { lengths.push(span); }
                    }
                    if flags & FLAG_IMAGES_PAGED != 0 {
                        if prefix_hint as usize > n_prompt || rows >= n_prompt {
                            return Err("invalid paged prefix or image count".into());
                        }
                        for span in lengths {
                            let (h, w) = (u64::from(r.u32()?), u64::from(r.u32()?));
                            if !(1..=MAX_VISION_PATCHES as u64).contains(&(h*w)) ||
                                h.div_ceil(3) * (w.div_ceil(3) + 1) + 2 != u64::from(span) {
                                return Err("invalid paged image patch grid".into());
                            }
                            if r.bytes(32)? == [0; 32] { return Err("empty image digest".into()); }
                        }
                    } else if flags & FLAG_IMAGES_LEASE != 0 {
                        r.bytes(n * 8)?; // n lease ids, consumed by the engine
                    } else {
                        r.bytes(rows * crate::vision::IMAGE_DIM * 2)
                            .map_err(|_| "SUBMIT: the image rows do not match the spans".to_string())?;
                    }
                    Some(r.p[start..r.i].to_vec())
                } else {
                    None
                };
                Frame::Submit(Submit {
                    req_id,
                    session_id,
                    base_session_id,
                    seed,
                    temperature,
                    top_p,
                    top_k,
                    max_new_tokens,
                    flags,
                    n_top_logprobs,
                    prefix_hint,
                    stop_ids,
                    prompt,
                    images,
                    prediction,
                })
            }
            T_CANCEL => Frame::Cancel { req_id: r.u64()? },
            T_RELEASE => Frame::Release { session_id: r.u64()? },
            T_VISION_RELEASE => Frame::VisionRelease { lease: r.u64()? },
            T_VISION_NEED | T_VISION_SUPPLY => {
                let req_id = r.u64()?;
                let ticket = r.u64()?;
                let index = r.u32()?;
                let status = r.u32()?; // reserved on NEED
                if index as usize >= MAX_IMAGE_DESCRIPTORS {
                    return Err("invalid paged image index".into());
                }
                let n = p.len() - r.i;
                match (ty, status) {
                    (T_VISION_NEED, 0) => Frame::VisionNeed { req_id, ticket, index },
                    (T_VISION_SUPPLY, 0) if n > 0 && n % (2 * PATCH_WORDS) == 0 && p.len() <= MAX_VISION_SUPPLY_BYTES => {
                        let patches = r.bytes(n)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                        Frame::VisionSupply { req_id, ticket, index, patches, error: String::new() }
                    }
                    (T_VISION_SUPPLY, 1) if (1..=MAX_VISION_ERROR_BYTES).contains(&n) => {
                        let error = std::str::from_utf8(r.bytes(n)?).map_err(|_| "invalid VISION_SUPPLY error text")?.to_owned();
                        Frame::VisionSupply { req_id, ticket, index, patches: Vec::new(), error }
                    }
                    _ => return Err("invalid VISION_NEED or VISION_SUPPLY".into()),
                }
            }
            T_VISION_LOOKUP | T_VISION_LOOKUP_RESULT => {
                let id = r.u64()?;
                let n = r.u32()? as usize;
                let status = r.u32()?;
                if !(1..=crate::vision::MAX_IMAGES).contains(&n) || status > u32::from(ty == T_VISION_LOOKUP_RESULT) {
                    return Err("invalid vision lookup header".into());
                }
                if ty == T_VISION_LOOKUP {
                    let mut keys = Vec::with_capacity(n);
                    for _ in 0..n {
                        let rows = r.u32()?;
                        let digest = r.bytes(32)?.try_into().unwrap();
                        if !(3..=crate::vision::MAX_IMAGE_ROWS).contains(&(rows as usize)) || digest == [0; 32] {
                            return Err("invalid vision lookup key".into());
                        }
                        keys.push(VisionKey { rows, digest });
                    }
                    Frame::VisionLookup { id, keys }
                } else {
                    let mut leases = Vec::with_capacity(n);
                    for _ in 0..n {
                        let lease = r.u64()?;
                        if lease != 0 && (status != 0 || leases.contains(&lease)) {
                            return Err("invalid vision lookup grants".into());
                        }
                        leases.push(lease);
                    }
                    Frame::VisionLookupResult { id, busy: status != 0, leases }
                }
            }
            T_VISION_PREPARE => {
                let id = r.u64()?;
                let n_vit_h = r.u32()?;
                let n_vit_w = r.u32()?;
                let n_patches = r.u32()? as usize;
                r.u32()?;
                if n_patches > crate::vision::MAX_IMAGES * crate::vision::MAX_IMAGE_ROWS {
                    return Err(format!("VISION_PREPARE with {n_patches} patches"));
                }
                let mut patches = Vec::with_capacity(n_patches * PATCH_WORDS);
                for _ in 0..n_patches * PATCH_WORDS { patches.push(r.u16()?); }
                Frame::VisionPrepare { id, n_vit_h, n_vit_w, patches }
            }
            T_HELLO_ENGINE => {
                let version = r.u32()?;
                let max_context = r.u32()?;
                let vocab_size = r.u32()?;
                let eos_id = r.u32()?;
                let max_sessions = r.u32()?;
                let n = r.u32()? as usize;
                let name = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::HelloEngine(HelloEngine { version, max_context, vocab_size, eos_id, max_sessions, name })
            }
            T_TOKENS => {
                let req_id = r.u64()?;
                let n = r.u32()? as usize;
                let flags = r.u32()?;
                let ids = r.u32s(n)?;
                let logprobs = if flags & TOK_LOGPROBS != 0 { Some((0..n).map(|_| r.f32()).collect::<Result<Vec<_>, _>>()?) } else { None };
                let top = if flags & TOK_TOP != 0 {
                    let k = n_top(req_id) as usize;
                    Some((0..n * k).map(|_| Ok((r.u32()?, r.f32()?))).collect::<Result<Vec<_>, String>>()?)
                } else {
                    None
                };
                Frame::Tokens(Tokens { req_id, ids, logprobs, top })
            }
            T_DONE => {
                let req_id = r.u64()?;
                let reason = DoneReason::from_u32(r.u32()?);
                let prompt_tokens = r.u32()?;
                let cached_tokens = r.u32()?;
                let completion_tokens = r.u32()?;
                let queue_us = r.u64()?;
                let prefill_us = r.u64()?;
                let decode_us = r.u64()?;
                let n = r.u32()? as usize;
                r.u32()?;
                let error = String::from_utf8_lossy(r.bytes(n)?).into_owned();
                Frame::Done(Done { req_id, reason, prompt_tokens, cached_tokens, completion_tokens, queue_us, prefill_us, decode_us, error })
            }
            T_VISION_RESULT => {
                let id = r.u64()?;
                let rows = r.u32()?;
                let status = r.u32()?;
                let error_len = r.u32()? as usize;
                r.u32()?;
                let lease = r.u64()?;
                let digest: [u8; 32] = r.bytes(32)?.try_into().unwrap();
                if status != 0 {
                    let error = String::from_utf8_lossy(r.bytes(error_len)?).into_owned();
                    Frame::VisionResult(VisionResult { id, rows, error, data: Vec::new(), lease, digest })
                } else {
                    if error_len != 0 {
                        return Err("VISION_RESULT: successful result has an error length".into());
                    }
                    Frame::VisionResult(VisionResult { id, rows, error: String::new(), data: Vec::new(), lease, digest })
                }
            }
            _ => return Err(format!("unknown frame type {ty:#x}")),
        };
        if r.i != p.len() {
            return Err(format!("frame type {ty:#x}: {} trailing bytes", p.len() - r.i));
        }
        Ok(f)
    }
}

struct R<'a> {
    p: &'a [u8],
    i: usize,
}

impl<'a> R<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p.len() - self.i < n {
            return Err("truncated frame".into());
        }
        let b = &self.p[self.i..self.i + n];
        self.i += n;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, String> {
        let b = self.bytes(n.checked_mul(4).ok_or("bad length")?)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn image_count(&mut self, flags: u32, prompt_len: usize) -> Result<usize, String> {
        let max = if flags & FLAG_IMAGES_PAGED != 0 {
            let required = FLAG_IMAGES | FLAG_REUSE_CAP;
            if flags & (required | FLAG_IMAGES_LEASE) != required {
                return Err("invalid paged SUBMIT flags".into());
            }
            MAX_IMAGE_DESCRIPTORS.min(prompt_len / 3)
        } else {
            crate::vision::MAX_IMAGES
        };
        let n = self.u32()? as usize;
        if !(1..=max).contains(&n) {
            return Err(format!("SUBMIT with {n} images"));
        }
        Ok(n)
    }
    fn image_span(&mut self) -> Result<(u32, u32, u64), String> {
        let (start, rows, hash) = (self.u32()?, self.u32()?, self.u64()?);
        if !(3..=crate::vision::MAX_IMAGE_ROWS).contains(&(rows as usize)) {
            return Err(format!("SUBMIT with an image span of {rows} rows"));
        }
        Ok((start, rows, hash))
    }
}

/// Read one frame: (type, payload). Ok(None) on a clean end of stream between frames.
pub async fn read_frame<Rd: AsyncRead + Unpin>(rd: &mut Rd) -> std::io::Result<Option<(u16, Vec<u8>)>> {
    Ok(read_with_flags(rd).await?.map(|(ty, _, p)| (ty, p)))
}

pub(crate) async fn read_with_flags<Rd: AsyncRead + Unpin>(rd: &mut Rd) -> std::io::Result<Option<(u16, u16, Vec<u8>)>> {
    let mut h = [0u8; 8];
    match rd.read_exact(&mut h).await {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let size = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
    let ty = u16::from_le_bytes(h[4..6].try_into().unwrap());
    let flags = u16::from_le_bytes(h[6..8].try_into().unwrap());
    let valid = match ty {
        T_VISION_LOOKUP_RESULT => size <= 16 + 8 * crate::vision::MAX_IMAGES,
        T_VISION_NEED => flags == 0 && size == VISION_PAGE_HEADER,
        T_VISION_SUPPLY => flags == 0 && size > VISION_PAGE_HEADER && size <= MAX_VISION_SUPPLY_BYTES,
        _ => size <= MAX_FRAME,
    };
    if !valid {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("invalid frame type {ty:#x} header: {size} bytes, flags {flags:#x}")));
    }
    let mut p = vec![0u8; size];
    rd.read_exact(&mut p).await?;
    Ok(Some((ty, flags, p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paged_submit(n: usize) -> Submit {
        let mut part = W(Vec::new());
        part.u32(n as u32);
        for i in 0..n {
            part.u32(4 * i as u32).u32(4).u64(i as u64 + 1);
        }
        for _ in 0..n {
            part.u32(1).u32(1);
            part.0.extend_from_slice(&[0x37; 32]);
        }
        Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES | FLAG_REUSE_CAP | FLAG_IMAGES_PAGED | FLAG_PREDICTION,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt: [vec![crate::vision::IMAGE_TOKEN_ID; 4 * n], vec![7]].concat(),
            images: Some(part.0),
            prediction: vec![7, 8],
        }
    }

    #[test]
    fn paged_submit_bounds_and_layout() {
        let decode = |s| Frame::decode(T_SUBMIT, &Frame::Submit(s).encode()[8..], |_| 0);
        for n in [101, MAX_IMAGE_DESCRIPTORS] {
            let s = paged_submit(n);
            assert_eq!(s.images.as_ref().unwrap().len(), 4 + n * (16 + 40));
            assert_eq!(s.image_spans().unwrap()[n - 1], (4 * (n - 1) as u32, 4, n as u64));
            assert_eq!(decode(s.clone()).unwrap(), Frame::Submit(s));
        }
        assert!(decode(paged_submit(0)).is_err());
        assert!(decode(paged_submit(MAX_IMAGE_DESCRIPTORS + 1)).is_err());
        let mut short = paged_submit(101);
        short.prompt.pop(); // must leave room for trailing text
        assert!(decode(short).is_err());
        let mut lease = paged_submit(101);
        lease.flags = FLAG_IMAGES | FLAG_IMAGES_LEASE | FLAG_REUSE_CAP;
        lease.images.as_mut().unwrap().truncate(4 + 101 * (16 + 8));
        assert!(decode(lease).is_err(), "legacy requests are still capped at 100");

        let s = paged_submit(2);
        for flags in [s.flags & !FLAG_IMAGES, s.flags & !FLAG_REUSE_CAP, s.flags | FLAG_IMAGES_LEASE] {
            assert!(decode(Submit { flags, ..s.clone() }).is_err());
        }
        let mut b = Frame::Submit(s).encode();
        let start = 8 + SUBMIT_FIXED + 4 * (1 + 9 + 2); // stop, prompt, prediction
        let source = start + 4 + 2 * 16;
        assert_eq!(b.len(), source + 2 * 40);
        for end in [start, source - 1, source, b.len() - 1] {
            assert!(Frame::decode(T_SUBMIT, &b[8..end], |_| 0).is_err());
        }
        let mut zero = b.clone();
        zero[source + 8..source + 40].fill(0);
        assert!(Frame::decode(T_SUBMIT, &zero[8..], |_| 0).is_err());
        for (at, value) in [(start, u32::MAX), (start + 8, 2), (start + 8, 1101), (source, 0), (source, 4), (source + 4, u32::MAX)] {
            let mut bad = b.clone();
            bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
            assert!(Frame::decode(T_SUBMIT, &bad[8..], |_| 0).is_err());
        }
        b.extend_from_slice(&[0; 16]); // no lease ids or rows
        assert!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).is_err());
    }

    #[test]
    fn vision_need_and_supply_wire_and_bounds() {
        let (req_id, ticket, index) = (0x1112_1314_1516_1718, 0x2122_2324_2526_2728, 123);
        let need = Frame::VisionNeed { req_id, ticket, index };
        let b = need.encode();
        assert_eq!(&b[..8], &[24, 0, 0, 0, 0x86, 0, 0, 0]);
        assert_eq!(&b[8..16], &req_id.to_le_bytes());
        assert_eq!(&b[16..24], &ticket.to_le_bytes());
        assert_eq!(&b[24..], &[123, 0, 0, 0, 0, 0, 0, 0]);
        let decode = |p: &[u8]| Frame::decode(T_VISION_NEED, p, |_| 0);
        assert_eq!(decode(&b[8..]).unwrap(), need);
        assert!(decode(&b[8..31]).is_err());
        assert!(decode(&[&b[8..], &[0]].concat()).is_err());
        for at in [24, 28] { // invalid index or nonzero reserved
            let mut bad = b.clone();
            bad[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(decode(&bad[8..]).is_err());
        }

        let decode = |p: &[u8]| Frame::decode(T_VISION_SUPPLY, p, |_| 0);
        let patches = vec![0x3f80; 2 * 588];
        let mut ok = vision_supply(req_id, ticket, index, &patches, "");
        assert_eq!((ok.len(), ok.capacity()), (32 + 2 * 588 * 2, 32 + 2 * 588 * 2));
        assert_eq!(&ok[4..8], &[0x08, 0, 0, 0]);
        assert_eq!(&ok[8..32], &b[8..]);
        assert_eq!(&ok[32..34], &[0x80, 0x3f]);
        assert_eq!(decode(&ok[8..]).unwrap(), Frame::VisionSupply { req_id, ticket, index, patches, error: String::new() });
        for end in [31, 32, ok.len() - 2, ok.len() - 1] {
            assert!(decode(&ok[8..end]).is_err());
        }
        ok[28] = 2;
        assert!(decode(&ok[8..]).is_err());
        assert!(decode(&vec![0; MAX_VISION_SUPPLY_BYTES + 2 * PATCH_WORDS]).is_err());

        let err = Frame::VisionSupply { req_id, ticket, index, patches: Vec::new(), error: "x".repeat(1024) };
        let mut bad = err.encode();
        assert_eq!(&bad[28..32], &[1, 0, 0, 0]);
        assert_eq!(decode(&bad[8..]).unwrap(), err);
        assert!(decode(&bad[8..32]).is_err());
        bad.push(b'x');
        assert!(decode(&bad[8..]).is_err());
        bad[32] = 0xff;
        assert!(decode(&bad[8..33]).is_err());
        let long = vision_supply(req_id, ticket, index, &[], &"界".repeat(342));
        assert_eq!(&long[32..], "界".repeat(341).as_bytes());
    }

    #[tokio::test]
    async fn paged_frame_headers_checked_before_payload() {
        // Header alone must yield InvalidData, not an EOF from trying to read the payload.
        for (ty, size, flags) in [(T_VISION_NEED, 23, 0u16), (T_VISION_NEED, 25, 0), (T_VISION_NEED, 24, 2),
                                  (T_VISION_SUPPLY, 24, 0), (T_VISION_SUPPLY, MAX_VISION_SUPPLY_BYTES + 1, 0), (T_VISION_SUPPLY, 25, 1)] {
            let mut h = W::new(ty).finish();
            h[..4].copy_from_slice(&(size as u32).to_le_bytes());
            h[6..8].copy_from_slice(&flags.to_le_bytes());
            assert_eq!(read_frame(&mut h.as_slice()).await.unwrap_err().kind(), std::io::ErrorKind::InvalidData);
        }
        let mut h = W::new(T_HELLO_ENGINE).finish();
        h[6..8].copy_from_slice(&3u16.to_le_bytes());
        let (_, caps, _) = read_with_flags(&mut h.as_slice()).await.unwrap().unwrap();
        assert_eq!(caps, CAP_VISION_LOOKUP | CAP_VISION_PAGED);
    }

    #[test]
    fn vision_lookup_wire_and_bounds() {
        let key = VisionKey { rows: 189, digest: [13; 32] };
        let q = Frame::VisionLookup { id: 17, keys: vec![key; 3] };
        let a = Frame::VisionLookupResult { id: 17, busy: false, leases: vec![111, 0, 112] };
        for (frame, ty, width) in [(q, T_VISION_LOOKUP, 36), (a, T_VISION_LOOKUP_RESULT, 8)] {
            let b = frame.encode();
            assert_eq!(b.len(), 8 + 16 + 3 * width);
            assert_eq!(u16::from_le_bytes(b[4..6].try_into().unwrap()), ty);
            let decode = |p: &[u8]| Frame::decode(ty, p, |_| 0);
            assert_eq!(decode(&b[8..]).unwrap(), frame);
            assert!(decode(&b[8..b.len() - 1]).is_err());
            for (at, value) in [(8, 0u32), (8, 101), (12, 2)] {
                let mut p = b[8..].to_vec();
                p[at..at + 4].copy_from_slice(&value.to_le_bytes());
                assert!(decode(&p).is_err());
            }
        }
        for (busy, leases) in [(true, vec![0, 0]), (true, vec![1, 0]), (false, vec![1, 1])] {
            let b = Frame::VisionLookupResult { id: 1, busy, leases: leases.clone() }.encode();
            assert_eq!(Frame::decode(T_VISION_LOOKUP_RESULT, &b[8..], |_| 0).is_ok(), leases == [0, 0]);
        }
    }

    #[test]
    fn a_submit_with_images_is_one_allocation() {
        let img = vec![7u8; 4 + 16 + 3 * crate::vision::IMAGE_DIM * 2];
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1, 2],
            prompt: vec![5; 1000],
            images: Some(img.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s).encode();
        let want = 8 + SUBMIT_FIXED + 4 * 2 + 4 * 1000 + img.len();
        assert_eq!((b.len(), b.capacity()), (want, want), "sized once, not grown by doubling");
        assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()) as usize, want - 8);
        assert!(b[want - img.len()..] == img[..], "the image part follows prompt[] unchanged");
    }

    #[test]
    fn vision_result_is_a_64_byte_lease_header_without_rows() {
        let mut digest = [0u8; 32];
        for (i, b) in digest.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(3).wrapping_add(7);
        }
        let ok = VisionResult {
            id: 0x0102_0304_0506_0708,
            rows: 383,
            error: String::new(),
            data: vec![9; 64], // legacy field: never part of the lease frame
            lease: 0x1112_1314_1516_1718,
            digest,
        };
        let b = Frame::VisionResult(ok.clone()).encode();
        assert_eq!(b.len(), 8 + 64, "status 0: header + digest only, no inline rows");
        let p = &b[8..];
        assert_eq!(u64::from_le_bytes(p[0..8].try_into().unwrap()), ok.id);
        assert_eq!(u32::from_le_bytes(p[8..12].try_into().unwrap()), ok.rows);
        assert_eq!(u32::from_le_bytes(p[12..16].try_into().unwrap()), 0, "status");
        assert_eq!(u32::from_le_bytes(p[16..20].try_into().unwrap()), 0, "error_len");
        assert_eq!(u32::from_le_bytes(p[20..24].try_into().unwrap()), 0, "reserved");
        assert_eq!(u64::from_le_bytes(p[24..32].try_into().unwrap()), ok.lease);
        assert_eq!(&p[32..64], &digest);
        let mut decoded_ok = ok.clone();
        decoded_ok.data.clear(); // the legacy field is not transmitted
        assert_eq!(Frame::decode(T_VISION_RESULT, p, |_| 0).unwrap(), Frame::VisionResult(decoded_ok));
        // The old inline-row layout (rows after the header) is no longer a valid result.
        assert!(Frame::decode(T_VISION_RESULT, &[p, &[0u8; 16]].concat(), |_| 0).is_err());

        let err = VisionResult {
            id: 7,
            rows: 0,
            error: "native vision is not configured".into(),
            data: Vec::new(),
            lease: 0,
            digest: [0; 32],
        };
        let b = Frame::VisionResult(err.clone()).encode();
        assert_eq!(b.len(), 8 + 64 + err.error.len(), "status 1: header then error text");
        let p = &b[8..];
        assert_eq!(u32::from_le_bytes(p[12..16].try_into().unwrap()), 1, "status");
        assert_eq!(u32::from_le_bytes(p[16..20].try_into().unwrap()) as usize, err.error.len());
        assert_eq!(Frame::decode(T_VISION_RESULT, p, |_| 0).unwrap(), Frame::VisionResult(err));
    }

    /// The mock engine takes a SUBMIT's image part under the checks rank 0 applies (serve.cpp).
    #[test]
    fn image_part_roundtrip_and_checks() {
        use crate::vision::{Encoded, IMAGE_DIM, IMAGE_TOKEN_ID};
        let rows = vec![3u32, 4];
        let n = 7 * IMAGE_DIM * 2;
        let mut data = vec![0u8; 4 + 16 * 2 + n];
        data[4 + 16 * 2..].iter_mut().enumerate().for_each(|(i, b)| *b = (i % 251) as u8);
        let part = crate::vision::payload(
            &[1, 5],
            Encoded { rows, hashes: vec![11, 22], data, leases: Vec::new(), fingerprints: None, ms: 0.0 },
        );
        let mut prompt = vec![0u32; 10];
        prompt[1..4].fill(IMAGE_TOKEN_ID);
        prompt[5..9].fill(IMAGE_TOKEN_ID);
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(part.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        assert_eq!(s.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
        // what rank 0 refuses, the mock refuses: a row short, a row over, no images, a span out of range
        let with = |part: Vec<u8>| Frame::decode(T_SUBMIT, &Frame::Submit(Submit { images: Some(part), ..s.clone() }).encode()[8..], |_| 0);
        assert!(with(part[..part.len() - 2].to_vec()).is_err());
        assert!(with([part.clone(), vec![0, 0]].concat()).is_err());
        let mut none = part.clone();
        none[..4].copy_from_slice(&0u32.to_le_bytes());
        assert!(with(none).is_err());
        let mut short = part.clone();
        short[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(with(short).is_err());
        // a text SUBMIT must not carry extra bytes, as before
        let mut text = Frame::Submit(Submit { flags: 0, images: None, ..s.clone() }).encode();
        text.extend_from_slice(&[0; 4]);
        assert!(Frame::decode(T_SUBMIT, &text[8..], |_| 0).is_err());
        // spans must sit on image placeholders of the prompt
        let mut off = s.clone();
        off.prompt[1] = 0;
        assert!(off.image_spans().is_err());
    }

    #[test]
    fn lease_submit_is_span_table_then_lease_ids_without_rows() {
        use crate::vision::{Encoded, IMAGE_TOKEN_ID};
        let digests = vec![[0x11; 32], [0x22; 32]];
        let enc = Encoded {
            rows: vec![3, 4],
            hashes: vec![11, 22],
            data: Vec::new(),
            leases: vec![7, 0x0102_0304_0506_0708],
            fingerprints: Some(digests.clone()),
            ms: 0.0,
        };
        let part = crate::vision::payload(&[1, 5], enc);
        let mut want = 2u32.to_le_bytes().to_vec();
        for (start, rows, hash) in [(1u32, 3u32, 11u64), (5, 4, 22)] {
            want.extend_from_slice(&start.to_le_bytes());
            want.extend_from_slice(&rows.to_le_bytes());
            want.extend_from_slice(&hash.to_le_bytes());
        }
        want.extend_from_slice(&7u64.to_le_bytes());
        want.extend_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(part, want, "u32 n, n spans, then n u64 leases; no rows");
        assert_eq!(part.len(), 4 + 2 * 16 + 2 * 8);

        let mut prompt = vec![0u32; 10];
        prompt[1..4].fill(IMAGE_TOKEN_ID);
        prompt[5..9].fill(IMAGE_TOKEN_ID);
        let s = Submit {
            req_id: 1,
            session_id: 2,
            base_session_id: 0,
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            max_new_tokens: 8,
            flags: FLAG_IMAGES | FLAG_IMAGES_LEASE | FLAG_REUSE_CAP,
            n_top_logprobs: 0,
            prefix_hint: 0,
            stop_ids: vec![1],
            prompt,
            images: Some(part.clone()),
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        assert_eq!(s.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
        // Lease-only flag also selects the same layout (the engine accepts either bit selecting it).
        let mut lease_only = s.clone();
        lease_only.flags = FLAG_IMAGES_LEASE;
        let decoded = Frame::decode(T_SUBMIT, &Frame::Submit(lease_only).encode()[8..], |_| 0).unwrap();
        let Frame::Submit(decoded) = decoded else { panic!("expected SUBMIT") };
        assert_eq!(decoded.image_spans().unwrap(), vec![(1, 3, 11), (5, 4, 22)]);
        // A missing lease id, an extra byte, or inline rows appended to a lease frame are refused.
        let with = |part: Vec<u8>| Frame::decode(T_SUBMIT, &Frame::Submit(Submit { images: Some(part), ..s.clone() }).encode()[8..], |_| 0);
        assert!(with(part[..part.len() - 1].to_vec()).is_err());
        assert!(with(part[..part.len() - 8].to_vec()).is_err());
        assert!(with([part.clone(), vec![0]].concat()).is_err());
        assert!(with([part[..4 + 32].to_vec(), vec![0u8; 3 * 5120 * 2]].concat()).is_err());
    }

    #[test]
    fn vision_release_is_a_u64_lease_frame() {
        let f = Frame::VisionRelease { lease: 0x1112_1314_1516_1718 };
        let b = f.encode();
        assert_eq!(b.len(), 8 + 8);
        assert_eq!(u16::from_le_bytes(b[4..6].try_into().unwrap()), T_VISION_RELEASE);
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 0x1112_1314_1516_1718);
        assert_eq!(Frame::decode(T_VISION_RELEASE, &b[8..], |_| 0).unwrap(), f);
        assert!(Frame::decode(T_VISION_RELEASE, &b[8..12], |_| 0).is_err());
    }

    #[test]
    fn roundtrip_and_layout() {
        let s = Submit {
            req_id: 7,
            session_id: 9,
            base_session_id: 3,
            seed: 42,
            temperature: 0.5,
            top_p: 0.95,
            top_k: 20,
            max_new_tokens: 100,
            flags: FLAG_SEED | FLAG_KEEP,
            n_top_logprobs: 0,
            prefix_hint: 5,
            stop_ids: vec![1],
            prompt: vec![0, 10, 20],
            images: None,
            prediction: Vec::new(),
        };
        let b = Frame::Submit(s.clone()).encode();
        assert_eq!(b.len(), 8 + 72 + 4 + 12); // header, SubmitHeader, stop id, prompt
        assert_eq!(u32::from_le_bytes(b[8 + 64..8 + 68].try_into().unwrap()), 3); // n_prompt at offset 64
        assert_eq!(u32::from_le_bytes(b[8 + 68..8 + 72].try_into().unwrap()), 0); // reserved: no prediction
        assert_eq!(Frame::decode(T_SUBMIT, &b[8..], |_| 0).unwrap(), Frame::Submit(s.clone()));
        // copy drafts: a prediction rides after the prompt, its count in the reserved word; without the flag
        // the frame is the one of before, whatever the field holds
        let mut p = s.clone();
        p.prediction = vec![5, 6];
        assert_eq!(Frame::Submit(p.clone()).encode(), b);
        p.flags |= FLAG_PREDICTION;
        let bp = Frame::Submit(p.clone()).encode();
        assert_eq!(bp.len(), b.len() + 8);
        assert_eq!(u32::from_le_bytes(bp[8 + 68..8 + 72].try_into().unwrap()), 2);
        assert_eq!(Frame::decode(T_SUBMIT, &bp[8..], |_| 0).unwrap(), Frame::Submit(p));
        let d = Done {
            req_id: 1,
            reason: DoneReason::Length,
            prompt_tokens: 3,
            cached_tokens: 2,
            completion_tokens: 4,
            queue_us: 5,
            prefill_us: 6,
            decode_us: 7,
            error: "x".into(),
        };
        let b = Frame::Done(d.clone()).encode();
        assert_eq!(b.len(), 8 + 56 + 1);
        assert_eq!(Frame::decode(T_DONE, &b[8..], |_| 0).unwrap(), Frame::Done(d));
        let t = Tokens { req_id: 2, ids: vec![5, 6], logprobs: Some(vec![-0.5, -1.0]), top: Some(vec![(5, -0.5), (6, -1.0)]) };
        let b = Frame::Tokens(t.clone()).encode();
        assert_eq!(Frame::decode(T_TOKENS, &b[8..], |_| 1).unwrap(), Frame::Tokens(t));
    }
}
