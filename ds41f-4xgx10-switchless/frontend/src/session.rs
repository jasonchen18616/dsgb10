//! Session matching for exact prefix reuse (docs/protocol.md, "Sessions and exact prefix reuse").
//!
//! Clients do not name their conversation, so a request is matched by text: the session whose text
//! (prompt plus generated output) shares the longest prefix with the new prompt. The shared part is
//! sent as that session's own token ids, which is what is in the engine's KV state; the rest is
//! tokenised on its own from a cut next to an added token, where tokenisation restarts anyway.
//!
//! The table outlives a stop (`save`, `load`; docs/engine.md, "Kept sessions"): the engine keeps its
//! sessions across a planned stop, and the table is what finds them again. It holds the conversations'
//! text, so its file is ours alone: mode 0600 in a directory of mode 0700, written whole or not at all.

use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::watch;

/// Bytes of shared text below which a match is not worth a session (a BOS and a few tokens).
const MIN_SHARED: usize = 64;
/// A request continues a session in place when the shared text reaches this close to the end of
/// the session's prompt; the encoding may rewrite the tail of the prompt (`<think>` → `</think>`).
const PROMPT_SLACK: usize = 16;

struct Session {
    text: String,
    ids: Vec<u32>,
    /// ends[i] = byte length of the text of ids[..=i]
    ends: Vec<usize>,
    prompt_len: usize,
    busy: bool,
    /// Loaded from the text index, but not yet used here. Rank 0 may have kept
    /// far fewer sessions than the index, or none at all after a binary change.
    restored: bool,
    last_used: u64,
    /// Unix time of its last request: a saved table leaves out what is older than its limit.
    t_used: u64,
    /// A completed ID never changes kind. A different kind can fork its verified text prefix.
    kind: SessionKind,
}

impl Session {
    /// Prefer a current session over a slightly longer, unconfirmed saved branch.
    /// Bounded by one CED tail (128 tokens); never change actual IDs
    /// or the verified cap. This ranks candidates, not a claim of engine residency.
    fn prefix_score(&self, len: usize) -> (usize, bool) {
        let discount = if self.restored { (len / 16).min(128) } else { 0 };
        (len - discount, !self.restored)
    }
}

/// One image occurrence in an expanded prompt. `start` is its first token position in the prompt
/// ids and `rows` is the span length. `fingerprint` binds the full original SHA, grid and engine
/// connection epoch for paged input, or the exact BF16 rows for legacy leases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageMark {
    pub start: usize,
    pub rows: u32,
    pub fingerprint: [u8; 32],
}

/// The image marks of one completed prompt, in prompt order, plus the prompt's token length
/// (before generated tokens).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageHistory {
    pub prompt_tokens: usize,
    pub marks: Vec<ImageMark>,
}

/// Image KV includes data that is not identified by the placeholder tokens alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionKind {
    Text,
    Image(ImageHistory),
}

#[derive(Default)]
pub struct Plan {
    pub session_id: u64,
    /// The session a new session may fork from (0 = none).
    pub base_session_id: u64,
    /// Tokenization cut for ordinary text, hard reuse limit for images and cross-kind forks.
    pub reused: usize,
    /// A change of kind always uses a fresh child and a capped SUBMIT, even without new images.
    pub cross_kind: bool,
    /// The engine may hold a generated suffix not committed to this text index.
    pub prompt_only: bool,
    pub ids: Vec<u32>,
    /// For the log, counts only: the session whose text shares the most with the prompt (0: none
    /// shares any), the bytes it shares, and the ids its history has in common with `ids`.
    pub matched: u64,
    pub shared: usize,
    pub common: usize,
}

impl Plan {
    /// Where the request starts, for the log (no text, no ids): a continuation of a session, a
    /// fork of one (the engine starts from it if it holds it), or a new session that names none.
    pub fn describe(&self, prompt_bytes: usize) -> String {
        let of = format!("{} of {prompt_bytes} bytes, {} ids in common", self.shared, self.common);
        if self.base_session_id != 0 {
            let transition = if self.cross_kind { "; text-only prefix across modalities" } else { "" };
            format!("session {}, a fork of {}: it shares {of}{transition}", self.session_id, self.base_session_id)
        } else if self.matched == self.session_id {
            format!("session {} in place: it shares {of}", self.session_id)
        } else if self.matched != 0 {
            format!("session {}, new: the best match, session {}, shares {} bytes (under {MIN_SHARED})", self.session_id, self.matched, self.shared)
        } else {
            format!("session {}, new: no session shares a byte", self.session_id)
        }
    }
}

pub struct SessionTable {
    sessions: HashMap<u64, Session>,
    /// Awaiting engine DONE after a disconnect. Never plan from the previous, possibly
    /// superseded history. Removing the sender wakes retries *after* commit or abandonment.
    cancelling: HashMap<u64, (String, watch::Sender<()>)>,
    /// Refcounted reservations for fork parents that have been planned but not yet submitted.
    fork_pins: HashMap<u64, usize>,
    next_id: u64,
    clock: u64,
    max_sessions: usize,
    max_tokens: usize,
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 64 <= n && a[i..i + 64] == b[i..i + 64] {
        i += 64;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

/// The longest prefix of `common` token ids for which the two mark lists put the same image
/// fingerprints and spans on every position. A changed, removed or reordered image ends the safe
/// prefix at the first position that differs; the state before that position is still reusable.
fn same_image_prefix(old: &[ImageMark], new: &[ImageMark], common: usize) -> usize {
    let (mut i, mut j) = (0usize, 0usize);
    loop {
        let a = old.get(i).filter(|m| m.start < common);
        let b = new.get(j).filter(|m| m.start < common);
        match (a, b) {
            (None, None) => return common,
            (Some(a), Some(b)) => {
                if a.start != b.start || a.rows != b.rows || a.fingerprint != b.fingerprint {
                    return a.start.min(b.start);
                }
                i += 1;
                j += 1;
            }
            (Some(a), None) => return a.start,
            (None, Some(b)) => return b.start,
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

const TABLE_MAGIC: &[u8; 8] = b"DSFT0001";

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(1469598103934665603u64, |h, &x| (h ^ x as u64).wrapping_mul(1099511628211))
}

/// The directory is ours and nobody else's (made 0700 if it was ours but open to others).
fn private_dir(dir: &Path) -> Result<(), String> {
    let me = std::fs::metadata("/proc/self").map_err(|e| format!("/proc/self: {e}"))?.uid();
    let m = std::fs::symlink_metadata(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !m.is_dir() || m.uid() != me {
        return Err(format!("{} is not a directory of ours", dir.display()));
    }
    let abs = std::fs::canonicalize(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if abs.ancestors().any(|a| a.join(".git").exists()) {
        return Err(format!("{} is in a git tree, where no conversation goes", dir.display()));
    }
    if m.mode() & 0o077 != 0 {
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    Ok(())
}

struct Bytes<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.b.len() - self.at < n {
            return Err("cut short".into());
        }
        self.at += n;
        Ok(&self.b[self.at - n..self.at])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

impl SessionTable {
    /// Holds up to `max_sessions` sessions and `max_tokens` ids in total. Ids start from the clock,
    /// so that a table begun afresh never reuses an earlier one's ids, whose sessions the engine may
    /// still keep.
    pub fn new(max_sessions: usize, max_tokens: usize) -> Self {
        SessionTable {
            sessions: HashMap::new(),
            cancelling: HashMap::new(),
            fork_pins: HashMap::new(),
            next_id: (unix_now() << 20).max(1),
            clock: 0,
            max_sessions,
            max_tokens,
        }
    }

    /// The table for the next start: the sessions not in a request and used within `max_age_s`,
    /// written to `path` under a temporary name (mode 0600), synced and renamed into place. The
    /// directory must be ours alone. Returns how many sessions it holds.
    pub fn save(&self, path: &Path, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let now = unix_now();
        let (mut body, mut n) = (Vec::new(), 0u64);
        for (&id, s) in &self.sessions {
            if s.busy || now.saturating_sub(s.t_used) > max_age_s || !matches!(s.kind, SessionKind::Text) {
                continue;
            }
            n += 1;
            for v in [id, s.last_used, s.t_used, s.prompt_len as u64, s.text.len() as u64] {
                body.extend(v.to_le_bytes());
            }
            body.extend(s.text.as_bytes());
            body.extend((s.ids.len() as u64).to_le_bytes());
            for &x in &s.ids {
                body.extend(x.to_le_bytes());
            }
        }
        let mut f = TABLE_MAGIC.to_vec();
        for v in [now, self.next_id, self.clock, n, body.len() as u64, fnv(&body)] {
            f.extend(v.to_le_bytes());
        }
        f.extend(body);
        let tmp = PathBuf::from(format!("{}.new", path.display()));
        let _ = std::fs::remove_file(&tmp);
        let write = || -> std::io::Result<()> {
            let mut o = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
            o.write_all(&f)?;
            o.sync_all()?;
            drop(o);
            std::fs::rename(&tmp, path)?;
            if let Some(d) = path.parent() {
                std::fs::File::open(d)?.sync_all()?;
            }
            Ok(())
        };
        write().map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("{}: {e}", path.display())
        })?;
        Ok(n as usize)
    }

    /// The table an earlier run saved at `path`, when the file is whole, ours alone (mode 0600, in a
    /// directory of ours) and at most `max_age_s` old. The file goes once read: a crash from then on
    /// starts afresh. Sessions not used within `max_age_s`, or whose ids do not spell their text with
    /// this tokenizer, are left out. Err holds the reason ("" when there is no file).
    pub fn load(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        if let Err(e) = std::fs::symlink_metadata(path) {
            return Err(if e.kind() == std::io::ErrorKind::NotFound { String::new() } else { format!("{}: {e}", path.display()) });
        }
        let r = self.load_file(path, tok, max_age_s);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.new", path.display()));
        r
    }

    fn load_file(&mut self, path: &Path, tok: &Tokenizer, max_age_s: u64) -> Result<usize, String> {
        private_dir(path.parent().unwrap_or(Path::new(".")))?;
        let me = std::fs::metadata("/proc/self").map_err(|e| e.to_string())?.uid();
        let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        if !m.is_file() || m.uid() != me || m.mode() & 0o777 != 0o600 {
            return Err(format!("{} is not a file of ours of mode 0600", path.display()));
        }
        let mut f = Vec::new();
        file.read_to_end(&mut f).map_err(|e| e.to_string())?;
        if f.len() < 56 || &f[..8] != TABLE_MAGIC {
            return Err("not a saved table".into());
        }
        let mut h = Bytes { b: &f[8..56], at: 0 };
        let (written, next_id, clock, n, body_len, hash) = (h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?, h.u64()?);
        let now = unix_now();
        if now.saturating_sub(written) > max_age_s {
            return Err(format!("saved {} s ago", now.saturating_sub(written)));
        }
        let body = &f[56..];
        if body.len() as u64 != body_len || fnv(body) != hash {
            return Err("incomplete or damaged".into());
        }
        let mut r = Bytes { b: body, at: 0 };
        let mut got = HashMap::new();
        for _ in 0..n {
            let (id, last_used, t_used, prompt_len, text_len) = (r.u64()?, r.u64()?, r.u64()?, r.u64()? as usize, r.u64()? as usize);
            let text = r.take(text_len)?;
            let n_ids = r.u64()? as usize;
            let raw = r.take(n_ids.checked_mul(4).ok_or("a bad count")?)?;
            let ids: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let Ok(text) = std::str::from_utf8(text) else { continue };
            let vocab = tok.vocab_size() as u32;
            if id == 0 || now.saturating_sub(t_used) > max_age_s || prompt_len > text.len() || ids.iter().any(|&x| x >= vocab) {
                continue;
            }
            let mut ends = Vec::with_capacity(ids.len());
            let mut at = 0;
            for &x in &ids {
                at += tok.token_bytes(x).len();
                ends.push(at);
            }
            if at != text.len() || tok.decode_bytes(&ids) != text.as_bytes() {
                continue; // another tokenizer's ids
            }
            got.insert(id, Session {
                text: text.to_string(), ids, ends, prompt_len, busy: false, restored: true,
                last_used, t_used, kind: SessionKind::Text,
            });
        }
        if r.at != body.len() {
            return Err("a bad body".into());
        }
        let k = got.len();
        self.next_id = self.next_id.max(next_id).max(got.keys().max().map_or(0, |m| m + 1));
        self.clock = self.clock.max(clock);
        self.sessions = got;
        let _ = self.evict(0, 0);
        Ok(k)
    }

    fn new_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Bound detached cleanups even if a peer stops responding to CANCEL.
    pub(crate) fn begin_cancel(&mut self, id: u64, prompt: String) -> bool {
        if self.cancelling.len() >= 16 || !self.sessions.get(&id).is_some_and(|s| s.busy) {
            return false;
        }
        self.cancelling.insert(id, (prompt, watch::channel(()).0));
        true
    }

    /// Give an immediate continuation a chance to see the checkpoint. The rendered
    /// stem (allow a rewritten assistant marker) is a wait hint ONLY: all reuse still
    /// requires the ordinary ID, image fingerprint and engine restart checks.
    pub(crate) fn pending_retry(&self, prompt: &str) -> Option<watch::Receiver<()>> {
        self.cancelling.values().filter(|(old, _)| {
            let stem = old.len() - (old.len() / 4).min(128);
            stem != 0 && prompt.as_bytes().starts_with(&old.as_bytes()[..stem])
        }).max_by_key(|(old, _)| old.len()).map(|(_, tx)| tx.subscribe())
    }

    /// Choose the session and the token ids for a prompt. The chosen session is busy until
    /// `finish`, `abandon` or `unplan`. Returns the plan and the sessions to RELEASE on the engine.
    pub fn plan(&mut self, text: &str, tok: &Tokenizer, threads: usize) -> (Plan, Vec<u64>) {
        self.clock += 1;
        // Preserve the exact original tokenization cut, even on a saved branch. Rank
        // alternative KV sources only *after* the new prompt IDs have been assembled.
        let mut top: Option<(u64, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            if !matches!(s.kind, SessionKind::Text) || self.cancelling.contains_key(&id) {
                continue;
            }
            let n = common_prefix(text.as_bytes(), s.text.as_bytes());
            if n == 0 {
                continue;
            }
            let in_place = !s.busy && n + PROMPT_SLACK >= s.prompt_len;
            let key = (n, in_place, s.last_used, id);
            if top.is_none_or(|(bid, bn, bip, blu)| key > (bn, bip, blu, bid)) {
                top = Some((id, n, in_place, s.last_used));
            }
        }
        let top = top.map(|(id, n, _, _)| (id, n));
        let best = top.filter(|&(_, n)| n >= MIN_SHARED);
        let (mut plan, cut) = match best {
            None => (Plan::default(), 0),
            Some((sid, mut shared)) => {
                while !text.is_char_boundary(shared) {
                    shared -= 1;
                }
                let s = &self.sessions[&sid];
                // The last cut point within the shared text that is a token boundary of the session
                // and an edge of an added token in the new text.
                let mut cut = (0, 0); // (byte position, ids before it)
                for (a, e) in tok.added_spans(text) {
                    if a > shared {
                        break;
                    }
                    for p in [a, e] {
                        if p <= shared && p > cut.0 {
                            if let Ok(k) = s.ends.binary_search(&p) {
                                cut = (p, k + 1);
                            }
                        }
                    }
                }
                let ids = s.ids[..cut.1].to_vec();
                let in_place = !s.busy && shared + PROMPT_SLACK >= s.prompt_len;
                let plan = if in_place {
                    Plan { session_id: sid, reused: cut.1, ids, ..Plan::default() }
                } else {
                    Plan { base_session_id: sid, reused: cut.1, ids, ..Plan::default() }
                };
                (plan, cut.0)
            }
        };
        plan.ids.extend(tok.encode_parallel(&text[cut..], threads));
        if let Some((sid, n)) = top {
            plan.matched = sid;
            plan.shared = n;
            let s = &self.sessions[&sid].ids;
            plan.common = s.iter().zip(&plan.ids).take_while(|(a, b)| a == b).count();
        }
        // Only now are the exact IDs (including the model's original generated IDs) known.
        // Image histories have no byte string and must not be used for the tokenizer cut.
        if plan.shared >= MIN_SHARED && self.sessions[&plan.matched].restored {
            return self.plan_tokenized_text(plan.ids);
        }
        self.reserve_best(plan, None)
    }

    /// Choose the session for already-tokenized prompt IDs (used by `Encoding::V41_1214`, where
    /// template control tokens and literal text of the same spelling have different token IDs).
    /// Matches sessions by longest shared token-ID prefix so control vs. plain tokens never collide.
    pub fn plan_ids(&mut self, ids: Vec<u32>) -> (Plan, Vec<u64>) {
        self.clock += 1;
        self.plan_tokenized_text(ids)
    }

    fn plan_tokenized_text(&mut self, ids: Vec<u32>) -> (Plan, Vec<u64>) {
        let mut top: Option<(u64, usize, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            if !matches!(s.kind, SessionKind::Text) || self.cancelling.contains_key(&id) {
                continue;
            }
            let common = s.ids.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            if common == 0 {
                continue;
            }
            let shared_bytes = s.ends.get(common - 1).copied().unwrap_or(0);
            let in_place = !s.busy && shared_bytes + PROMPT_SLACK >= s.prompt_len;
            let key = (shared_bytes >= MIN_SHARED, s.prefix_score(common), common, in_place, s.last_used, id);
            if top.is_none_or(|(bid, n, bytes, bip, blu)| {
                key > (bytes >= MIN_SHARED, self.sessions[&bid].prefix_score(n), n, bip, blu, bid)
            }) {
                top = Some((id, common, shared_bytes, in_place, s.last_used));
            }
        }
        let mut plan = Plan { ids, ..Plan::default() };
        if let Some((sid, common, shared_bytes, in_place, _)) = top {
            plan.matched = sid;
            plan.shared = shared_bytes;
            plan.common = common;
            if shared_bytes >= MIN_SHARED {
                plan.reused = common;
                if in_place { plan.session_id = sid; } else { plan.base_session_id = sid; }
            }
        }
        self.reserve_best(plan, None)
    }

    /// Choose the session for an already-tokenized prompt with images. `ids` is the prompt after
    /// `vision::expand` (each image placeholder is `rows` copies of IMAGE_TOKEN_ID), and `marks`
    /// carries each span and its strong input identity in prompt order.
    ///
    /// The engine's LCP has no knowledge of images: every image position has the same
    /// IMAGE_TOKEN_ID. Thus a candidate is usable up to the first image layout difference.
    /// The prefix before such a difference is still reused: the new session forks from the old
    /// one with `FLAG_REUSE_CAP`/`prefix_hint = safe prefix`, and the engine clamps its LCP to
    /// that value. Append-only turns with the same old images keep matching in place; a changed,
    /// reordered or removed image only loses the suffix from that image onward.
    ///
    /// Only an idle image session can be continued in place. Busy candidates are skipped; image
    /// forks use the capped path above so the engine never sees an unverified image prefix.
    pub fn plan_images(&mut self, ids: Vec<u32>, marks: &[ImageMark]) -> (Plan, Vec<u64>) {
        self.clock += 1;
        let limit = ids.len().saturating_sub(1);
        let mut top: Option<(u64, usize, usize, bool, u64)> = None;
        for (&id, s) in &self.sessions {
            if s.busy {
                continue;
            }
            let SessionKind::Image(hist) = &s.kind else { continue };
            let common = s.ids.iter().zip(&ids).take_while(|(a, b)| a == b).count();
            let p = same_image_prefix(&hist.marks, marks, common.min(limit));
            if p == 0 {
                continue;
            }
            let shared_bytes = s.ends.get(p - 1).copied().unwrap_or(0);
            if shared_bytes < MIN_SHARED {
                continue;
            }
            // Don't let a short edit inside PROMPT_SLACK change an image already visible
            // to a queued fork. Only an unchanged image history may grow in place.
            let in_place = shared_bytes + PROMPT_SLACK >= s.prompt_len
                && marks.starts_with(&hist.marks) && !self.fork_pins.contains_key(&id);
            let key = (p, in_place, s.last_used, id);
            if top.map_or(true, |(bid, bp, _, bip, blu)| key > (bp, bip, blu, bid)) {
                top = Some((id, p, shared_bytes, in_place, s.last_used));
            }
        }
        let mut plan = Plan { ids, ..Plan::default() };
        if let Some((sid, p, shared_bytes, in_place, _)) = top {
            if in_place { plan.session_id = sid; } else { plan.base_session_id = sid; }
            plan.reused = p;
            plan.matched = sid;
            plan.shared = shared_bytes;
            plan.common = p;
        }
        self.reserve_best(plan, Some(marks))
    }

    /// Also consider an idle parent of the opposite kind. Only a better verified text
    /// prefix score can displace a same-kind match. Never splice IDs into the new prompt:
    /// that could shift image spans or change the 1214 control/literal token boundaries.
    /// Allocate and pin only the winning plan. A fresh ID keeps the parent valid across
    /// pre-submit rollback, cancellation, concurrent text forks and persistence.
    fn reserve_best(&mut self, mut plan: Plan, images: Option<&[ImageMark]>) -> (Plan, Vec<u64>) {
        let limit = plan.ids.len().saturating_sub(1);
        let minimum = if plan.session_id != 0 || plan.base_session_id != 0 {
            self.sessions[&plan.matched].prefix_score(plan.common)
        } else { (0, true) };
        if minimum < (limit, true) {
            let mut best = None;
            for (&id, s) in &self.sessions {
                if s.busy { continue; }
                let marks = match (&s.kind, images) {
                    (SessionKind::Text, Some(new)) => new,
                    (SessionKind::Image(old), None) => &old.marks,
                    _ => continue,
                };
                // Exactly one side has images. Even a literal token identical to the image
                // placeholder cannot authorize KV at or beyond the first marked position.
                let Some(first) = marks.first() else { continue };
                let cap = limit.min(first.start).min(s.ids.len());
                if s.prefix_score(cap) <= minimum { continue; }
                let p = s.ids[..cap].iter().zip(&plan.ids).take_while(|(a, b)| a == b).count();
                let score = s.prefix_score(p);
                if p == 0 || score <= minimum { continue; }
                let bytes = s.ends[p - 1];
                if bytes < MIN_SHARED { continue; }
                let key = (score, p, s.last_used, id);
                if best.is_none_or(|(prior, _)| key > prior) {
                    best = Some((key, bytes));
                }
            }
            if let Some(((_, p, _, id), bytes)) = best {
                plan.session_id = 0;
                plan.base_session_id = id;
                plan.matched = id;
                plan.shared = bytes;
                plan.common = p;
                plan.reused = p;
                plan.cross_kind = true;
            }
        }
        // A prompt-only text entry (also recognizable after save/load) must not
        // authorize a longer engine-only tool tail. Use the actual common ID count,
        // not the byte planner's potentially much earlier tokenizer cut.
        if images.is_none() && !plan.cross_kind && (plan.session_id != 0 || plan.base_session_id != 0) {
            let s = &self.sessions[&plan.matched];
            if s.prompt_len == s.text.len() {
                plan.prompt_only = true;
                plan.reused = plan.common.min(limit);
            }
        }
        if plan.session_id == 0 {
            plan.session_id = self.new_id();
        }
        let clock = self.clock;
        if plan.base_session_id != 0 {
            if let Some(base) = self.sessions.get_mut(&plan.base_session_id) {
                base.last_used = clock;
            }
            *self.fork_pins.entry(plan.base_session_id).or_insert(0) += 1;
        }
        let s = self.sessions.entry(plan.session_id).or_insert_with(|| Session {
            text: String::new(),
            ids: Vec::new(),
            ends: Vec::new(),
            prompt_len: 0,
            busy: false,
            restored: false,
            last_used: clock,
            t_used: 0,
            kind: SessionKind::Text,
        });
        s.busy = true;
        s.last_used = clock;
        s.t_used = unix_now();
        let released = self.evict(plan.session_id, plan.base_session_id);
        (plan, released)
    }

    /// Release one fork-parent reservation once the child request has been submitted or abandoned.
    pub fn unpin_fork(&mut self, base_session_id: u64) -> Vec<u64> {
        if base_session_id != 0 {
            if let Some(n) = self.fork_pins.get_mut(&base_session_id) {
                if *n <= 1 {
                    self.fork_pins.remove(&base_session_id);
                } else {
                    *n -= 1;
                }
            }
        }
        self.evict(0, 0)
    }

    /// Record what the session holds after a request: the prompt and the generated ids.
    /// Enforces table limits after storing the new tokens and returns any evicted session ids.
    pub fn finish(
        &mut self,
        session_id: u64,
        prompt_text: &str,
        prompt_ids: &[u32],
        generated: &[u32],
        tok: &Tokenizer,
        image: Option<&ImageHistory>,
    ) -> Vec<u64> {
        self.cancelling.remove(&session_id);
        let Some(s) = self.sessions.get_mut(&session_id) else { return Vec::new() };
        let gen_bytes = tok.decode_bytes(generated);
        if image.is_some() && std::str::from_utf8(&gen_bytes).is_err() {
            // Without a text replay of every generated id, the stored ids would be shorter than
            // the engine's kept image history. Drop the image session and release it (return it
            // as a victim for the caller) instead of committing a history with unknown marks.
            self.sessions.remove(&session_id);
            return vec![session_id];
        }
        let mut text = if image.is_some() { String::new() } else { prompt_text.to_string() };
        let mut ids = prompt_ids.to_vec();
        // Generated text that is not valid UTF-8 cannot come back verbatim; keep the prompt only.
        if let Ok(g) = std::str::from_utf8(&gen_bytes) {
            if image.is_none() { text.push_str(g); }
            ids.extend_from_slice(generated);
        }
        let mut ends = Vec::with_capacity(ids.len());
        let mut at = 0;
        for &id in &ids {
            at += tok.token_bytes(id).len();
            ends.push(at);
        }
        debug_assert!(image.is_some() || at == text.len());
        s.prompt_len = if image.is_some() {
            ends.get(prompt_ids.len().wrapping_sub(1)).copied().unwrap_or(0)
        } else { prompt_text.len() };
        s.text = text;
        s.ids = ids;
        s.ends = ends;
        s.restored = false;
        s.kind = match image {
            Some(h) => SessionKind::Image(h.clone()),
            None => SessionKind::Text,
        };
        s.busy = false;
        self.evict(session_id, 0)
    }

    /// The request failed: forget the session (the engine's copy is in an unknown state; the
    /// caller releases it).
    pub fn abandon(&mut self, session_id: u64) {
        self.cancelling.remove(&session_id);
        self.sessions.remove(&session_id);
    }

    /// Roll back a plan that never reached SUBMIT. In-place plans still hold the previous
    /// completed ids and image history; new sessions (including forks) are empty reservations.
    /// Remove the reservation *before* unpin_fork runs eviction against the table limits.
    pub fn unplan(&mut self, session_id: u64) {
        if let Some(s) = self.sessions.get_mut(&session_id) {
            if s.ids.is_empty() {
                self.sessions.remove(&session_id);
            } else {
                s.busy = false;
            }
        }
    }

    /// Drop least recently used idle sessions over the limits; returns their ids.
    /// Protects `keep` (the newly planned session), `base` (its fork parent), and any pinned fork parents.
    fn evict(&mut self, keep: u64, base: u64) -> Vec<u64> {
        let mut out = Vec::new();
        loop {
            let total: usize = self.sessions.values().map(|s| s.ids.len()).sum();
            if self.sessions.len() <= self.max_sessions && total <= self.max_tokens {
                return out;
            }
            let victim = self
                .sessions
                .iter()
                .filter(|(&id, s)| id != keep && id != base && !s.busy && !self.fork_pins.contains_key(&id))
                .min_by_key(|(&id, s)| (s.last_used, id))
                .map(|(&id, _)| id);
            match victim {
                Some(id) => {
                    self.sessions.remove(&id);
                    out.push(id);
                }
                None => return out,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn total_tokens(&self) -> usize {
        self.sessions.values().map(|s| s.ids.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENIZER: &str = "/data/models/DeepSeek-V4.1-Flash-UNCENSORED-FP8/tokenizer.json";

    fn test_tokenizer() -> Option<Tokenizer> {
        if let Ok(path) = std::env::var("DSGB10_TEST_TOKENIZER") {
            Some(Tokenizer::from_file(&path).expect("invalid DSGB10_TEST_TOKENIZER"))
        } else {
            Tokenizer::from_file(TOKENIZER).ok()
        }
    }

    #[test]
    fn evict_protects_fork_base_at_capacity() {
        let mut t = SessionTable::new(3, 1000);
        for id in 1..=3u64 {
            t.sessions.insert(
                id,
                Session {
                    text: format!("session-{id}"),
                    ids: vec![1, 2, 3],
                    ends: vec![1, 2, 3],
                    prompt_len: 3,
                    busy: false,
                    restored: false,
                    last_used: id, // id=1 is the oldest
                    t_used: 0,
                    kind: SessionKind::Text,
                },
            );
        }
        // Forking from the oldest session (id=1) into new session id=4 must evict id=2, never id=1.
        t.sessions.insert(
            4,
            Session { text: String::new(), ids: Vec::new(), ends: Vec::new(), prompt_len: 0, busy: true, restored: false, last_used: 4, t_used: 0, kind: SessionKind::Text },
        );
        let released = t.evict(4, 1);
        assert_eq!(released, vec![2], "oldest unprotected victim is evicted, fork base is preserved");
        assert!(t.sessions.contains_key(&1), "fork base must remain in table");
        assert!(t.sessions.contains_key(&4), "new session must remain in table");

        // Concurrent fork pin must also protect session 1 during a later unrelated eviction.
        *t.fork_pins.entry(1).or_insert(0) += 1;
        t.sessions.insert(
            5,
            Session { text: String::new(), ids: Vec::new(), ends: Vec::new(), prompt_len: 0, busy: true, restored: false, last_used: 5, t_used: 0, kind: SessionKind::Text },
        );
        let released2 = t.evict(5, 0);
        assert_eq!(released2, vec![3], "pinned fork parent must not be evicted by concurrent plan");
        assert!(t.sessions.contains_key(&1));
        let released3 = t.unpin_fork(1);
        assert!(released3.is_empty());
    }

    #[test]
    fn unplan_keeps_a_text_continuation_and_removes_empty_reservations() {
        let mut t = SessionTable::new(1, 1000);
        let ids: Vec<u32> = (0..100).collect();
        t.sessions.insert(7, Session {
            text: "x".repeat(100), ids: ids.clone(), ends: (1..=100).collect(), prompt_len: 90,
            busy: false, restored: false, last_used: 1, t_used: 0, kind: SessionKind::Text,
        });
        let (p, _) = t.plan_ids((0..120).collect());
        assert_eq!((p.session_id, p.base_session_id, p.reused), (7, 0, 100));
        // Two concurrent children pin the same parent; when the parent is rolled back it
        // becomes idle, but cannot be evicted until both children release their pins.
        let (a, _) = t.plan_ids(ids.clone());
        let (b, _) = t.plan_ids(ids.clone());
        assert_eq!((a.base_session_id, b.base_session_id, t.fork_pins[&7]), (7, 7, 2));
        t.unplan(p.session_id);
        assert!(t.unpin_fork(p.base_session_id).is_empty());
        for fork in [a, b] {
            t.unplan(fork.session_id);
            assert!(t.unpin_fork(fork.base_session_id).is_empty());
            assert!(!t.sessions.contains_key(&fork.session_id));
        }
        assert!(t.fork_pins.is_empty() && !t.sessions[&7].busy);
        assert_eq!(t.sessions[&7].ids, ids);
        let (retry, _) = t.plan_ids((0..120).collect());
        assert_eq!((retry.session_id, retry.reused), (7, 100));
        let (new, _) = t.plan_ids(vec![5000, 5001]);
        t.unplan(new.session_id);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn reuses_the_models_own_ids() {
        let Some(tok) = test_tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let sys = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.";
        let p1 = format!("{sys}<｜User｜>hello<｜Assistant｜></think>");
        let (plan, _) = t.plan(&p1, &tok, 1);
        assert_eq!(plan.ids, tok.encode(&p1));
        // the model spelled "Hi there" in single letters, which BPE would never produce
        let mut gen: Vec<u32> = "Hi there".chars().map(|c| tok.encode(&c.to_string())[0]).collect();
        gen.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        t.finish(plan.session_id, &p1, &plan.ids, &gen, &tok, None);
        let p2 = format!("{p1}Hi there<｜end▁of▁sentence｜><｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = t.plan(&p2, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        let mut want = plan.ids.clone();
        want.extend(&gen);
        want.extend(tok.encode("<｜User｜>next<｜Assistant｜></think>"));
        assert_eq!(plan2.ids, want);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // the same system prompt in another conversation forks instead of taking over the session
        let p3 = format!("{sys}<｜User｜>something else entirely<｜Assistant｜></think>");
        let (plan3, _) = t.plan(&p3, &tok, 1);
        assert_ne!(plan3.session_id, plan.session_id);
        assert_eq!(plan3.base_session_id, plan.session_id);
        assert_eq!(tok.decode(&plan3.ids), p3);
    }

    #[test]
    fn the_plan_says_where_it_starts() {
        let Some(tok) = test_tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        // pi-like: a long system text that ends with the time, then the tools and the first message
        let body = "You are an expert coding assistant. Read files, run commands and edit code.\n".repeat(40);
        let conv = |time: &str, msg: &str| {
            format!("<｜begin▁of▁sentence｜><｜System｜>{body}Current date and time: Monday, October 12, 2026 at {time}\n\n## Tools\n\nnone<｜User｜>{msg}<｜Assistant｜></think>")
        };
        let a = conv("09:14:08 AM", "fix the build");
        let (pa, _) = t.plan(&a, &tok, 1);
        assert_eq!(pa.describe(a.len()), format!("session {}, new: no session shares a byte", pa.session_id));
        t.finish(pa.session_id, &a, &pa.ids, &tok.encode("Done."), &tok, None);
        // another conversation, a minute later: a fork of the first, which has every id before the time
        let b = conv("09:15:31 AM", "write the tests");
        let (pb, _) = t.plan(&b, &tok, 1);
        assert_eq!(pb.base_session_id, pa.session_id);
        assert_eq!(pb.ids, tok.encode(&b), "the ids are a cold run's");
        let head = tok.encode(&b[..b.find("09:15").unwrap()]).len();
        assert!(pb.common + 2 >= head && pb.common <= head + 2, "{} ids in common, {head} before the time", pb.common);
        let d = pb.describe(b.len());
        assert!(d.starts_with(&format!("session {}, a fork of {}: it shares ", pb.session_id, pa.session_id)), "{d}");
        assert!(d.ends_with(&format!("of {} bytes, {} ids in common", b.len(), pb.common)), "{d}");
        // the next turn of the first: in place
        let a2 = format!("{a}Done.<｜end▁of▁sentence｜><｜User｜>thanks<｜Assistant｜></think>");
        let (pa2, _) = t.plan(&a2, &tok, 1);
        assert_eq!(pa2.session_id, pa.session_id);
        assert!(pa2.describe(a2.len()).starts_with(&format!("session {} in place: it shares ", pa.session_id)));
        t.finish(pa2.session_id, &a2, &pa2.ids, &tok.encode("Sure."), &tok, None);
        // a prompt that shares only the BOS and a few bytes: a new session, which names no base
        let c = "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>";
        let (pc, _) = t.plan(c, &tok, 1);
        assert_eq!(pc.base_session_id, 0);
        let n = common_prefix(c.as_bytes(), a.as_bytes());
        assert!(n > 0 && n < MIN_SHARED);
        let d = pc.describe(c.len());
        assert!(d.starts_with(&format!("session {}, new: the best match, session ", pc.session_id)), "{d}");
        assert!(d.ends_with(&format!(", shares {n} bytes (under 64)")), "{d}");
    }

    #[test]
    fn a_saved_table_finds_its_sessions_again() {
        let Some(tok) = test_tokenizer() else { return };
        let dir = std::env::temp_dir().join(format!("dsfront-table-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        let mut t = SessionTable::new(8, 1 << 20);
        let p1 = "<｜begin▁of▁sentence｜><｜System｜>You are a careful assistant who answers briefly and well.<｜User｜>hello<｜Assistant｜></think>";
        let (plan, _) = t.plan(p1, &tok, 1);
        let gen = tok.encode("Hi there.");
        t.finish(plan.session_id, p1, &plan.ids, &gen, &tok, None);
        let (busy, _) = t.plan("<｜begin▁of▁sentence｜><｜System｜>Another conversation, still in its request, which is not saved.", &tok, 1);
        let repo = dir.join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir(repo.join("run")).unwrap();
        let e = t.save(&repo.join("run/front.table"), 3600).unwrap_err();
        assert!(e.contains("git tree"), "{e}");
        assert!(!repo.join("run/front.table").exists() && !repo.join("run/front.table.new").exists());
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(t.save(&path, 3600), Ok(1));
        let m = std::fs::metadata(&path).unwrap();
        assert_eq!(m.mode() & 0o777, 0o600);
        assert_eq!(std::fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
        let mut u = SessionTable::new(8, 1 << 20);
        assert_eq!(u.load(&path, &tok, 3600), Ok(1));
        assert!(!path.exists(), "the file goes once read");
        assert!(u.next_id > busy.session_id, "ids go on after the saved table's");
        let p2 = format!("{p1}Hi there.<｜User｜>next<｜Assistant｜></think>");
        let (plan2, _) = u.plan(&p2, &tok, 1);
        assert_eq!(plan2.session_id, plan.session_id);
        assert_eq!(plan2.reused, plan.ids.len() + gen.len());
        assert_eq!(tok.decode(&plan2.ids), p2);
        // nothing there, a damaged file, a file open to others: nothing taken, the file gone
        assert_eq!(u.load(&path, &tok, 3600), Err(String::new()));
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let k = b.len() - 3;
        b[k] ^= 1;
        std::fs::write(&path, &b).unwrap();
        assert_eq!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600), Err("incomplete or damaged".into()));
        assert!(!path.exists());
        t.save(&path, 3600).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).is_err());
        // a table saved long ago, a session not used within the limit: left out
        t.save(&path, 3600).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b[8..16].copy_from_slice(&1u64.to_le_bytes());
        std::fs::write(&path, &b).unwrap();
        assert!(SessionTable::new(8, 1 << 20).load(&path, &tok, 3600).unwrap_err().starts_with("saved"));
        t.sessions.get_mut(&plan.session_id).unwrap().t_used = 1;
        assert_eq!(t.save(&path, 3600), Ok(0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn mark(start: usize, rows: u32, byte: u8) -> ImageMark {
        ImageMark { start, rows, fingerprint: [byte; 32] }
    }

    /// A completed image session with synthetic 100-byte-per-token ends (no tokenizer needed).
    fn image_session(_id: u64, ids: Vec<u32>, marks: Vec<ImageMark>, last_used: u64) -> Session {
        let n = ids.len();
        Session {
            text: String::new(),
            ids,
            ends: (1..=n).map(|i| i * 100).collect(),
            prompt_len: n * 100,
            busy: false,
            restored: false,
            last_used,
            t_used: 0,
            kind: SessionKind::Image(ImageHistory { prompt_tokens: n, marks }),
        }
    }

    #[test]
    fn recovering_tool_is_not_a_fork_parent_until_ack_and_stays_capped_after_restore() {
        let Some(tok) = test_tokenizer() else { return };
        let mut t = SessionTable::new(8, 10000);
        let text = "remember this input. ".repeat(60);
        let ids = tok.encode(&text);
        let (first, _) = t.plan_ids(ids.clone());
        let id = first.session_id;
        t.finish(id, &text, &ids, &tok.encode("old response"), &tok, None);
        let (next, _) = t.plan_ids(ids.clone());
        assert_eq!(next.session_id, id);
        assert!(t.begin_cancel(id, text.clone()));
        assert!(t.pending_retry("another request").is_none());
        let waiting = t.pending_retry(&format!("{text}continue")).unwrap();
        let (other, _) = t.plan_ids(ids.clone());
        assert_eq!((other.base_session_id, other.reused), (0, 0));
        t.unplan(other.session_id);
        assert!(!waiting.has_changed().unwrap());
        t.finish(id, &text, &ids, &[], &tok, None);
        assert!(waiting.has_changed().is_err());
        assert!(t.pending_retry(&text).is_none());
        let mut longer = ids.clone();
        longer.extend(tok.encode("unconfirmed"));
        let (p, _) = t.plan_ids(longer.clone());
        assert!(p.prompt_only && p.session_id == id && p.reused == ids.len());
        t.unplan(id);
        let dir = std::env::temp_dir().join(format!("dsfront-cancel-{}-{id}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("front.table");
        assert_eq!(t.save(&path, 3600), Ok(1));
        let mut loaded = SessionTable::new(8, 10000);
        assert_eq!(loaded.load(&path, &tok, 3600), Ok(1));
        std::fs::remove_dir(dir).unwrap();
        let (p, _) = loaded.plan_ids(longer);
        assert!(p.prompt_only && p.session_id == id && p.reused == ids.len());
    }

    #[test]
    fn image_checkpoint_caps_replay_and_retains_original_fingerprints() {
        let Some(tok) = test_tokenizer() else { return };
        let mut t = SessionTable::new(8, 10000);
        let mut ids = tok.encode(&"image prompt ".repeat(100));
        let start = ids.len();
        ids.extend([crate::vision::IMAGE_TOKEN_ID; 3]);
        ids.extend(tok.encode("what color?"));
        let history = ImageHistory { prompt_tokens: ids.len(), marks: vec![mark(start, 3, 1)] };
        let (p, _) = t.plan_images(ids.clone(), &history.marks);
        let id = p.session_id;
        assert!(t.begin_cancel(id, "read image".into()));
        t.finish(id, "", &ids, &[], &tok, Some(&history));
        let mut next = ids.clone();
        next.extend(tok.encode("partial answer"));
        let (p, _) = t.plan_images(next.clone(), &history.marks);
        assert_eq!((p.session_id, p.reused), (id, ids.len()));
        t.unplan(id);
        let (p, _) = t.plan_images(next, &[mark(start, 3, 2)]);
        assert_eq!((p.base_session_id, p.reused), (id, start));
    }

    #[test]
    fn unplan_keeps_image_history_and_unpins_after_removing_the_fork() {
        let ids = vec![0u32, 7, 7, 100, 100, 100, 8];
        let marks = vec![mark(3, 3, 1)];
        let mut t = SessionTable::new(1, 1000);
        t.sessions.insert(1, image_session(1, ids.clone(), marks.clone(), 3));
        let (fork, released) = t.plan_images(ids.clone(), &[mark(3, 3, 9)]);
        assert_eq!((fork.base_session_id, fork.reused), (1, 3));
        assert!(released.is_empty());
        t.unplan(fork.session_id);
        assert!(t.unpin_fork(fork.base_session_id).is_empty());
        assert!(t.fork_pins.is_empty() && t.len() == 1);

        let mut next = ids.clone();
        next.extend([9, 100, 100, 8]);
        let (p, _) = t.plan_images(next, &[mark(3, 3, 1), mark(8, 2, 2)]);
        assert_eq!((p.session_id, p.reused), (1, ids.len()));
        t.unplan(p.session_id);
        assert!(t.unpin_fork(p.base_session_id).is_empty());
        let old = &t.sessions[&1];
        assert!(!old.busy);
        assert_eq!(old.ids, ids);
        assert_eq!(old.kind, SessionKind::Image(ImageHistory { prompt_tokens: ids.len(), marks }));
    }

    #[test]
    fn image_plan_appends_new_image_on_the_same_session() {
        let old_ids = vec![0u32, 7, 7, 100, 100, 100, 8];
        let old_marks = vec![mark(3, 3, 1)];
        let mut t = SessionTable::new(8, 1 << 20);
        t.sessions.insert(1, image_session(1, old_ids.clone(), old_marks.clone(), 3));
        // The next turn keeps the old image at the same span and adds another image after it.
        let mut new_ids = old_ids.clone();
        new_ids.extend([9, 100, 100, 8, 3]);
        let mut new_marks = old_marks.clone();
        new_marks.push(mark(8, 2, 2));
        let (plan, released) = t.plan_images(new_ids.clone(), &new_marks);
        assert!(released.is_empty());
        assert_eq!(plan.session_id, 1, "same old image prefix continues in place");
        assert_eq!(plan.base_session_id, 0);
        assert_eq!(plan.reused, old_ids.len());
        assert_eq!(plan.ids, new_ids);
        assert!(t.sessions.get(&1).unwrap().busy);
    }

    #[test]
    fn image_plan_forks_before_a_changed_image() {
        let ids = vec![0u32, 7, 7, 100, 100, 100, 8];
        let mut t = SessionTable::new(8, 1 << 20);
        t.sessions.insert(1, image_session(1, ids.clone(), vec![mark(3, 3, 1)], 3));
        // Same ids (all IMAGE_TOKEN_ID positions identical), different rows fingerprint. The two
        // leading text ids before the image are still reusable.
        let (plan, _) = t.plan_images(ids.clone(), &[mark(3, 3, 9)]);
        assert_ne!(plan.session_id, 1);
        assert_eq!(plan.base_session_id, 1);
        assert_eq!(plan.reused, 3, "only the text before the changed image is safe");
        assert_eq!(plan.matched, 1);
        assert_eq!(plan.common, 3);
        assert_eq!(plan.shared, 300);
        assert_eq!(t.fork_pins.get(&1), Some(&1));
    }

    #[test]
    fn image_plan_forks_up_to_the_first_changed_reordered_or_removed_image() {
        let ids = vec![0u32, 100, 100, 7, 100, 100, 8];
        let both = vec![mark(1, 2, 1), mark(4, 2, 2)];
        for (bad, want) in [
            // swapped images (same lengths)
            (vec![mark(1, 2, 2), mark(4, 2, 1)], 1),
            // first image changed while the second is the same
            (vec![mark(1, 2, 3), mark(4, 2, 2)], 1),
            // second image removed: token pattern can still match one IMAGE_TOKEN_ID run
            (vec![mark(1, 2, 1)], 4),
            // one image split into two spans
            (vec![mark(1, 1, 1), mark(2, 1, 1), mark(4, 2, 2)], 1),
        ] {
            let mut t = SessionTable::new(8, 1 << 20);
            t.sessions.insert(1, image_session(1, ids.clone(), both.clone(), 3));
            let (plan, _) = t.plan_images(ids.clone(), &bad);
            assert_ne!(plan.session_id, 1);
            assert_eq!(plan.base_session_id, 1);
            assert_eq!(plan.reused, want);
            assert_eq!(plan.common, want);
        }
    }

    #[test]
    fn image_plan_skips_a_busy_matching_session_and_never_forks() {
        let old_ids = vec![0u32, 100, 100, 7];
        let mut t = SessionTable::new(8, 1 << 20);
        let mut s = image_session(1, old_ids.clone(), vec![mark(1, 2, 1)], 3);
        s.busy = true;
        t.sessions.insert(1, s);
        let new_ids = vec![0u32, 100, 100, 7, 8];
        let (plan, _) = t.plan_images(new_ids, &[mark(1, 2, 1)]);
        assert_ne!(plan.session_id, 1);
        assert_eq!(plan.base_session_id, 0, "a busy image session is not a safe fork base");
        assert_eq!(plan.reused, 0);
        assert!(t.fork_pins.is_empty());
    }

    #[test]
    fn image_plan_forks_up_to_an_idle_partial_match() {
        let old_ids = vec![0u32, 7, 7, 100, 100, 100, 8];
        let mut t = SessionTable::new(8, 1 << 20);
        t.sessions.insert(1, image_session(1, old_ids, vec![mark(3, 3, 1)], 3));
        let new_ids = vec![0u32, 7, 7, 100, 100, 99, 99, 99];
        let (plan, _) = t.plan_images(new_ids, &[mark(3, 2, 1)]);
        assert_ne!(plan.session_id, 1);
        assert_eq!(plan.base_session_id, 1);
        assert_eq!(plan.reused, 3);
        assert_eq!(plan.common, 3);
        assert_eq!(t.fork_pins.get(&1), Some(&1));
    }

    fn text_session(ids: Vec<u32>, last_used: u64) -> Session {
        let mut s = image_session(0, ids, vec![], last_used);
        s.kind = SessionKind::Text;
        s
    }

    #[test]
    fn saved_but_unverified_branch_does_not_shadow_a_hot_near_tie() {
        let mut t = SessionTable::new(8, 1 << 20);
        let mut old = text_session(vec![7; 180003], 99);
        old.restored = true;
        t.sessions.insert(1, old);
        t.sessions.insert(2, text_session(vec![7; 180002], 1));
        let (p, _) = t.plan_images(vec![7; 180393], &[mark(180010, 184, 2)]);
        assert_eq!((p.base_session_id, p.reused), (2, 180002));
        t.unplan(p.session_id);
        t.unpin_fork(p.base_session_id);
        let (p, _) = t.plan_ids(vec![7; 180020]);
        assert_eq!((p.session_id, p.reused), (2, 180002));
        t.unplan(p.session_id);
        // A clearly longer restored match can still use a valid persisted snapshot.
        t.sessions.remove(&2);
        t.sessions.insert(3, text_session(vec![7; 129692], 1));
        let (p, _) = t.plan_images(vec![7; 180393], &[mark(180010, 184, 2)]);
        assert_eq!((p.base_session_id, p.reused), (1, 180003));
    }

    #[test]
    fn first_images_fork_the_longer_hot_text_not_an_unrelated_image_session() {
        let mut t = SessionTable::new(8, 1 << 20);
        let mut ids = vec![7; 180012];
        t.sessions.insert(1, text_session(ids.clone(), 2));
        let mut decoy = ids.clone();
        decoy[129692] = 8;
        t.sessions.insert(2, image_session(2, decoy, vec![mark(150000, 4, 1)], 9));
        ids.extend(vec![crate::vision::IMAGE_TOKEN_ID; 646]);
        ids.push(5);
        let marks = [mark(180012, 322, 2), mark(180334, 324, 3)];
        let (plan, _) = t.plan_images(ids.clone(), &marks);
        assert_eq!(plan.ids, ids);
        assert_eq!((plan.base_session_id, plan.common, plan.reused), (1, 180012, 180012));
        assert!(plan.cross_kind && !t.sessions[&1].busy && !t.sessions[&2].busy);
        assert_eq!(t.fork_pins.len(), 1);
        assert_eq!(t.fork_pins[&1], 1);
        assert_ne!(plan.session_id, plan.base_session_id);
        t.unplan(plan.session_id);
        assert!(t.unpin_fork(plan.base_session_id).is_empty());
        assert!(t.fork_pins.is_empty());
        assert_eq!(t.len(), 2);
        let (text, _) = t.plan_ids(vec![7; 180012]);
        assert_eq!(text.session_id, 1);
        assert!(!text.cross_kind);
    }

    #[test]
    fn cross_kind_never_reuses_a_placeholder_even_when_ids_are_identical() {
        let ids = vec![0, crate::vision::IMAGE_TOKEN_ID, crate::vision::IMAGE_TOKEN_ID, 7];
        let mut t = SessionTable::new(8, 1 << 20);
        t.sessions.insert(2, text_session(ids.clone(), 3));
        let (plan, _) = t.plan_images(ids.clone(), &[mark(1, 2, 1)]);
        assert!(plan.cross_kind);
        assert_eq!((plan.base_session_id, plan.reused), (2, 1));
        assert_ne!(plan.session_id, 2);

        let mut t = SessionTable::new(8, 1 << 20);
        t.sessions.insert(3, image_session(3, ids.clone(), vec![mark(1, 2, 1)], 3));
        let (plan, _) = t.plan_ids(ids);
        assert!(plan.cross_kind);
        assert_eq!((plan.base_session_id, plan.reused), (3, 1));
        assert_ne!(plan.session_id, 3);
        t.abandon(plan.session_id);
        t.unpin_fork(plan.base_session_id);
        assert!(matches!(t.sessions[&3].kind, SessionKind::Image(_)));
    }

    #[test]
    fn cross_kind_obeys_token_mismatch_minimum_busy_and_last_token() {
        let old = vec![1, 2, 3, 4, 5, 6];
        for (busy, first, bytes, expected) in [(false, 0, 100, 0), (false, 2, 15, 0),
                                                 (true, 4, 100, 0), (false, 4, 100, 3)] {
            let mut t = SessionTable::new(8, 1000);
            let mut s = text_session(old.clone(), 1);
            s.busy = busy;
            s.ends = (1..=6).map(|i| i * bytes).collect();
            t.sessions.insert(7, s);
            let (p, _) = t.plan_images(vec![1, 2, 3, 9, 100, 100], &[mark(first, 2, 1)]);
            assert_eq!(p.reused, expected);
            assert_eq!(p.cross_kind, expected != 0);
            assert_eq!(t.sessions[&7].busy, busy);
        }
        let mut t = SessionTable::new(8, 1000);
        t.sessions.insert(3, image_session(3, old, vec![mark(4, 2, 1)], 3));
        let (p, _) = t.plan_ids(vec![1, 2, 3]);
        assert_eq!((p.base_session_id, p.reused), (3, 2));
    }

    #[test]
    fn same_kind_wins_ties_and_changed_marks_cannot_mutate_the_parent() {
        let mut t = SessionTable::new(8, 1000);
        let ids = vec![7, 7, 7, 100, 100, 8];
        let mut image = image_session(1, ids.clone(), vec![mark(3, 2, 1)], 1);
        image.prompt_len = image.ends[2] + 1; // within PROMPT_SLACK even at a changed image
        t.sessions.insert(1, image);
        t.sessions.insert(2, text_session(ids.clone(), 999));
        let (p, _) = t.plan_images(ids.clone(), &[mark(3, 2, 2)]);
        assert_eq!((p.base_session_id, p.reused), (1, 3));
        assert!(!p.cross_kind && !t.sessions[&1].busy);
        let (second, _) = t.plan_images(ids, &[mark(3, 2, 1)]);
        assert_eq!((second.base_session_id, second.reused), (1, 5));
        assert_eq!(t.fork_pins[&1], 2);
    }

    #[test]
    fn legacy_text_matches_image_only_after_tokenization() {
        let Some(tok) = test_tokenizer() else { return };
        let mut t = SessionTable::new(8, 1000);
        let text = "safe text-only prefix ".repeat(12);
        let ids = tok.encode(&text);
        let pos = ids.len() - 2;
        t.sessions.insert(7, image_session(7, ids.clone(), vec![mark(pos, 2, 8)], 1));
        let (p, _) = t.plan(&text, &tok, 1);
        assert_eq!(p.ids, ids);
        assert!(p.cross_kind);
        assert_eq!((p.base_session_id, p.reused), (7, pos));
    }

    #[test]
    fn legacy_saved_cut_keeps_noncanonical_generated_ids() {
        let Some(tok) = test_tokenizer() else { return };
        let mut t = SessionTable::new(8, 1 << 20);
        let head = format!("<｜begin▁of▁sentence｜><｜User｜>{}<｜Assistant｜>", " hello".repeat(300));
        let old = tok.encode(&head);
        let mut letters: Vec<_> = "Hi there".chars().map(|c| tok.encode(&c.to_string())[0]).collect();
        letters.push(tok.token_id("<｜end▁of▁sentence｜>").unwrap());
        for (id, generated) in [(1, letters.as_slice()), (2, &[][..])] {
            t.sessions.insert(id, text_session(Vec::new(), id));
            t.finish(id, &head, &old, generated, &tok, None);
        }
        t.sessions.get_mut(&1).unwrap().restored = true;
        let next = format!("{head}Hi there<｜end▁of▁sentence｜><｜User｜>next");
        let (p, _) = t.plan(&next, &tok, 1);
        assert_eq!(&p.ids[old.len()..old.len() + letters.len()], &letters);
        assert_eq!(p.session_id, 2, "use the current parent without retokenizing the suffix");
    }
}
