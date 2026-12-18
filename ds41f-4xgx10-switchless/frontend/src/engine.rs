//! Client side of the rank-0 socket: one connection, many requests multiplexed by req_id.
//! Reconnects with backoff; requests in flight when the connection drops end with an error.

use crate::protocol::{read_frame, read_with_flags, vision_prepare, Done, DoneReason, Frame, HelloEngine, Submit, Tokens, VisionKey, CAP_VISION_LOOKUP, VERSION};
use crate::vision::paged::Pages;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::net::UnixStream;
use tokio::sync::{mpsc, oneshot, watch};

#[derive(Debug)]
pub enum Event {
    Tokens(Tokens),
    Done(Done),
}

struct Pending {
    tx: mpsc::UnboundedSender<Event>,
    n_top: u32,
    pages: Option<Arc<Pages>>,
}

#[derive(Default)]
struct Conn {
    tx: Option<mpsc::UnboundedSender<Vec<u8>>>,
    pending: HashMap<u64, Pending>,
    vision: HashMap<u64, oneshot::Sender<VisionReply>>,
    hints: Option<Arc<Mutex<RowHints>>>,
    paged_epoch: Option<u64>,
}

// Tiny, connection-local hints survive patch LRU eviction. No image bytes or leases live here.
// A hint is not proof of residency: the engine still has to grant a new lease.
#[derive(Default)]
struct RowHints {
    clock: u64,
    by_image: HashMap<[u8; 32], (VisionKey, u64)>,
}

// Tie all releases to the original writer: lease numbers may be reused after a rank-0 restart.
// A reply owns its leases *before* entering the oneshot, including when the waiter is cancelled
// between delivery and polling. Only a successful SUBMIT disarms it.
struct VisionReply {
    frame: Frame,
    release: Option<mpsc::UnboundedSender<Vec<u8>>>,
}

impl Drop for VisionReply {
    fn drop(&mut self) {
        let Some(tx) = &self.release else { return };
        let ids = match &self.frame {
            Frame::VisionResult(v) => std::slice::from_ref(&v.lease),
            Frame::VisionLookupResult { leases, .. } => leases.as_slice(),
            _ => return,
        };
        for &lease in ids {
            if lease != 0 {
                let _ = tx.send(Frame::VisionRelease { lease }.encode());
            }
        }
    }
}

/// One HTTP request, from the first vision RPC through tokenization and SUBMIT.
pub(crate) struct VisionBatch<'a> {
    client: &'a EngineClient,
    writer: mpsc::UnboundedSender<Vec<u8>>,
    hints: Option<Arc<Mutex<RowHints>>>,
    replies: Vec<VisionReply>,
    pub paged_epoch: Option<u64>,
    pub pages: Option<Arc<Pages>>,
}

impl VisionBatch<'_> {
    pub fn hint(&self, image: &[u8; 32]) -> Option<VisionKey> {
        let mut hints = self.hints.as_ref()?.lock().unwrap();
        hints.clock = hints.clock.wrapping_add(1);
        let now = hints.clock;
        let (key, last) = hints.by_image.get_mut(image)?;
        *last = now;
        Some(*key)
    }

    pub fn remember(&self, image: [u8; 32], key: VisionKey) {
        let Some(hints) = &self.hints else { return };
        let mut hints = hints.lock().unwrap();
        hints.clock = hints.clock.wrapping_add(1);
        let now = hints.clock;
        hints.by_image.insert(image, (key, now));
        if hints.by_image.len() > 4096 {
            let oldest = *hints.by_image.iter().min_by_key(|(_, (_, last))| *last).unwrap().0;
            hints.by_image.remove(&oldest);
        }
    }

    async fn rpc(&mut self, encode: impl FnOnce(u64) -> Vec<u8>) -> Result<&Frame, String> {
        let id = self.client.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let bytes = encode(id); // never serialize a large patch frame under the connection lock
        let (tx, rx) = oneshot::channel();
        {
            let mut c = self.client.inner.conn.lock().unwrap();
            if !c.tx.as_ref().is_some_and(|t| t.same_channel(&self.writer)) {
                return Err("vision connection changed".into());
            }
            c.vision.insert(id, tx);
            if self.writer.send(bytes).is_err() {
                c.vision.remove(&id);
                return Err("engine not connected".into());
            }
        }
        self.replies.push(rx.await.map_err(|_| "vision connection lost")?);
        Ok(&self.replies.last().unwrap().frame)
    }

    pub async fn prepare(&mut self, h: u32, w: u32, patches: &[u16]) -> Result<(VisionKey, u64), String> {
        let Frame::VisionResult(v) = self.rpc(|id| vision_prepare(id, h, w, patches)).await? else {
            return Err("expected vision result".into());
        };
        if !v.error.is_empty() {
            return Err(v.error.clone());
        }
        if v.lease == 0 || v.digest == [0; 32] {
            return Err("engine vision result: missing lease or digest".into());
        }
        Ok((VisionKey { rows: v.rows, digest: v.digest }, v.lease))
    }

    pub async fn lookup(&mut self, keys: Vec<VisionKey>) -> Result<&[u64], String> {
        let n = keys.len();
        if self.hints.is_none() || !(1..=crate::vision::MAX_IMAGES).contains(&n) {
            return Err("invalid or unsupported vision lookup".into());
        }
        match self.rpc(|id| Frame::VisionLookup { id, keys }.encode()).await? {
            Frame::VisionLookupResult { busy: true, .. } => Err("native vision lease store is full".into()),
            Frame::VisionLookupResult { leases, .. } if leases.len() == n => Ok(leases),
            _ => Err("invalid vision lookup result".into()),
        }
    }

    pub fn submit(mut self, s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        let sent = self.client.submit_on(s, Some(&self.writer), self.pages.take())?;
        for reply in &mut self.replies {
            reply.release = None;
        }
        Ok(sent)
    }
}

struct Inner {
    path: PathBuf,
    conn: Mutex<Conn>,
    next_req: AtomicU64,
    generation_tokens: AtomicU64,
    info: watch::Sender<Option<HelloEngine>>,
}

#[derive(Clone)]
pub struct EngineClient {
    inner: Arc<Inner>,
}

impl EngineClient {
    /// Start connecting to the engine socket (in the background, forever).
    pub fn start(path: PathBuf) -> EngineClient {
        let (info, _) = watch::channel(None);
        let inner = Arc::new(Inner {
            path,
            conn: Mutex::new(Conn::default()),
            next_req: AtomicU64::new(1),
            generation_tokens: AtomicU64::new(0),
            info,
        });
        tokio::spawn(run(inner.clone()));
        EngineClient { inner }
    }

    /// The engine's HELLO while connected.
    pub fn info(&self) -> Option<HelloEngine> {
        self.inner.info.borrow().clone()
    }

    /// Advertise image input only when the connected rank reports native vision.
    pub(crate) fn has_vision(&self) -> bool {
        let c = self.inner.conn.lock().unwrap();
        c.tx.is_some() && (c.hints.is_some() || c.paged_epoch.is_some())
    }

    pub(crate) fn generation_tokens(&self) -> u64 {
        self.inner.generation_tokens.load(Ordering::Relaxed)
    }

    pub async fn wait_connected(&self, timeout: Duration) -> Option<HelloEngine> {
        let mut rx = self.inner.info.subscribe();
        let _ = tokio::time::timeout(timeout, rx.wait_for(|i| i.is_some())).await;
        self.info()
    }

    /// Send a request (its req_id is assigned here). Events arrive on the receiver; the last one is
    /// always Done.
    pub fn submit(&self, s: Submit) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        self.submit_on(s, None, None)
    }

    fn submit_on(&self, mut s: Submit, expected: Option<&mpsc::UnboundedSender<Vec<u8>>>, pages: Option<Arc<Pages>>) -> Result<(u64, mpsc::UnboundedReceiver<Event>), String> {
        if (s.flags & crate::protocol::FLAG_IMAGES_PAGED != 0) != pages.is_some() {
            return Err("missing or unexpected image sources".into());
        }
        s.req_id = self.inner.next_req.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::unbounded_channel();
        let req_id = s.req_id;
        let n_top = if s.flags & crate::protocol::FLAG_LOGPROBS != 0 { s.n_top_logprobs } else { 0 };
        let bytes = Frame::Submit(s).encode();
        let mut c = self.inner.conn.lock().unwrap();
        let wtx = c.tx.clone().ok_or("engine not connected")?;
        if expected.is_some_and(|t| !t.same_channel(&wtx)) {
            return Err("vision connection changed before submit".into());
        }
        c.pending.insert(req_id, Pending { tx, n_top, pages });
        if wtx.send(bytes).is_err() {
            c.pending.remove(&req_id);
            return Err("engine not connected".into());
        }
        Ok((req_id, rx))
    }

    pub(crate) fn vision_batch(&self) -> Result<VisionBatch<'_>, String> {
        let c = self.inner.conn.lock().unwrap();
        let writer = c.tx.clone().ok_or("engine not connected")?;
        Ok(VisionBatch { client: self, writer, hints: c.hints.clone(), replies: Vec::new(), paged_epoch: c.paged_epoch, pages: None })
    }

    pub fn cancel(&self, req_id: u64) {
        // Drop recoverable sources even if a queued request won't receive DONE until much later.
        // Keep n_top and tx for late TOKENS and DONE. A running worker owns only its one image.
        let pages = {
            let mut c = self.inner.conn.lock().unwrap();
            if let Some(tx) = &c.tx {
                let _ = tx.send(Frame::Cancel { req_id }.encode());
            }
            c.pending.get_mut(&req_id).and_then(|p| p.pages.take())
        };
        drop(pages);
    }

    pub fn release(&self, session_id: u64) {
        self.send(Frame::Release { session_id });
    }

    fn send(&self, f: Frame) {
        if let Some(tx) = &self.inner.conn.lock().unwrap().tx {
            let _ = tx.send(f.encode());
        }
    }
}

async fn run(inner: Arc<Inner>) {
    let mut backoff = Duration::from_millis(100);
    let mut logged_down = false;
    loop {
        match UnixStream::connect(&inner.path).await {
            Ok(stream) => {
                backoff = Duration::from_millis(100);
                logged_down = false;
                match connection(&inner, stream).await {
                    Ok(()) => eprintln!("engine: connection closed"),
                    Err(e) => eprintln!("engine: connection lost: {e}"),
                }
                inner.info.send_replace(None);
                let pending = {
                    let mut c = inner.conn.lock().unwrap();
                    c.tx = None;
                    c.vision.clear();
                    c.hints = None;
                    c.paged_epoch = None;
                    std::mem::take(&mut c.pending)
                };
                for (req_id, p) in pending {
                    let _ = p.tx.send(Event::Done(Done {
                        req_id,
                        reason: DoneReason::Error,
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        queue_us: 0,
                        prefill_us: 0,
                        decode_us: 0,
                        error: "engine connection lost".into(),
                    }));
                }
            }
            Err(e) => {
                if !logged_down {
                    eprintln!("engine: cannot connect to {}: {e}; retrying", inner.path.display());
                    logged_down = true;
                }
            }
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(2));
    }
}

async fn connection(inner: &Arc<Inner>, stream: UnixStream) -> Result<(), String> {
    let (mut rd, mut wr) = stream.into_split();
    wr.write_all(&Frame::Hello { version: VERSION }.encode()).await.map_err(|e| e.to_string())?;
    let (ty, flags, p) = read_with_flags(&mut rd).await.map_err(|e| e.to_string())?.ok_or("closed before HELLO")?;
    let hello = match Frame::decode(ty, &p, |_| 0)? {
        Frame::HelloEngine(h) => h,
        f => return Err(format!("expected HELLO, got {f:?}")),
    };
    if hello.version != VERSION {
        return Err(format!("engine speaks protocol version {}, we speak {VERSION}", hello.version));
    }
    eprintln!(
        "engine: connected to {} ({}; context {}, vocab {}, eos {}, {} sessions)",
        inner.path.display(),
        hello.name,
        hello.max_context,
        hello.vocab_size,
        hello.eos_id,
        hello.max_sessions
    );
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    {
        let mut c = inner.conn.lock().unwrap();
        c.hints = (flags & CAP_VISION_LOOKUP != 0).then(Default::default);
        static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);
        c.paged_epoch = (flags & crate::protocol::CAP_VISION_PAGED != 0)
            .then(|| NEXT_EPOCH.fetch_add(1, Ordering::Relaxed));
        c.tx = Some(tx.clone());
    }
    inner.info.send_replace(Some(hello));
    let writer = tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    // Backpressure is local to page generation: never stall TOKENS, DONE, or cancellation.
    // There is one active pull per rank-0 pager. Bound overlap with cancelled jobs, too.
    static WORKERS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(2);
    let result = loop {
        let (ty, p) = match read_frame(&mut rd).await {
            Ok(Some(f)) => f,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e.to_string()),
        };
        let frame = {
            let c = inner.conn.lock().unwrap();
            Frame::decode(ty, &p, |id| c.pending.get(&id).map_or(0, |p| p.n_top))
        };
        match frame {
            Ok(Frame::Tokens(t)) => {
                // The engine has already generated these IDs even if the HTTP request stops reading.
                inner.generation_tokens.fetch_add(t.ids.len() as u64, Ordering::Relaxed);
                let c = inner.conn.lock().unwrap();
                if let Some(p) = c.pending.get(&t.req_id) {
                    let _ = p.tx.send(Event::Tokens(t));
                }
            }
            Ok(Frame::Done(d)) => {
                let p = inner.conn.lock().unwrap().pending.remove(&d.req_id);
                if let Some(p) = p {
                    let _ = p.tx.send(Event::Done(d));
                }
            }
            Ok(Frame::VisionNeed { req_id, ticket, index }) => {
                let source = inner.conn.lock().unwrap().pending.get(&req_id)
                    .filter(|p| !p.tx.is_closed()).and_then(|p| p.pages.as_ref()?.source(index));
                let reply = tx.clone(); // an old job must not write to a replacement engine
                let permit = WORKERS.try_acquire();
                let owner = Arc::downgrade(inner);
                tokio::spawn(async move {
                    use crate::protocol::vision_supply;
                    let bytes = match (source, permit) {
                        (Some(source), Ok(permit)) => tokio::task::spawn_blocking(move || {
                            let _permit = permit;
                            match source.patches() {
                                Ok(p) => vision_supply(req_id, ticket, index, &p, ""),
                                Err(e) => vision_supply(req_id, ticket, index, &[], &e),
                            }
                        }).await.unwrap_or_else(|_| vision_supply(req_id, ticket, index, &[], "vision worker failed")),
                        (None, _) => vision_supply(req_id, ticket, index, &[], "vision source no longer available"),
                        _ => vision_supply(req_id, ticket, index, &[], "native vision source store is busy"),
                    };
                    if let Some(inner) = owner.upgrade() {
                        if inner.conn.lock().unwrap().pending.get(&req_id).is_some_and(|p| p.pages.is_some()) {
                            let _ = reply.send(bytes);
                        }
                    }
                });
            }
            Ok(f @ (Frame::VisionResult(_) | Frame::VisionLookupResult { .. })) => {
                let id = match &f {
                    Frame::VisionResult(v) => v.id,
                    Frame::VisionLookupResult { id, .. } => *id,
                    _ => unreachable!(),
                };
                let reply = VisionReply { frame: f, release: Some(tx.clone()) };
                let waiter = inner.conn.lock().unwrap().vision.remove(&id);
                if let Some(waiter) = waiter {
                    let _ = waiter.send(reply); // on cancellation, dropping the reply returns every grant
                }
            }
            Ok(f) => break Err(format!("unexpected frame from engine: {f:?}")),
            Err(e) => break Err(e),
        }
    };
    writer.abort();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn vision_peer(caps: u16) -> (EngineClient, UnixStream) {
        let (socket, mut peer) = UnixStream::pair().unwrap();
        let inner = Arc::new(Inner {
            path: PathBuf::new(), conn: Mutex::new(Conn::default()), next_req: AtomicU64::new(1),
            generation_tokens: AtomicU64::new(0), info: watch::channel(None).0,
        });
        let client = EngineClient { inner: inner.clone() };
        tokio::spawn(async move { connection(&inner, socket).await });
        assert_eq!(from_client(&mut peer).await, Frame::Hello { version: VERSION });
        let mut hello = Frame::HelloEngine(HelloEngine {
            version: VERSION, max_context: 4096, vocab_size: 10, eos_id: 1, max_sessions: 2, name: "test".into(),
        }).encode();
        hello[6..8].copy_from_slice(&caps.to_le_bytes());
        peer.write_all(&hello).await.unwrap();
        assert!(client.wait_connected(Duration::from_secs(2)).await.is_some());
        assert_eq!(client.has_vision(), caps & (CAP_VISION_LOOKUP | crate::protocol::CAP_VISION_PAGED) != 0);
        (client, peer)
    }

    async fn from_client(peer: &mut UnixStream) -> Frame {
        let (ty, payload) = read_frame(peer).await.unwrap().unwrap();
        Frame::decode(ty, &payload, |_| 0).unwrap()
    }

    #[tokio::test]
    async fn paged_source_survives_replay_and_releases_on_cancel_before_done() {
        use crate::protocol::*;
        use base64::Engine as _;
        let timeout = Duration::from_secs(10);
        tokio::time::timeout(timeout, async {
            let (client, mut peer) = vision_peer(CAP_VISION_PAGED).await;
            let mut batch = client.vision_batch().unwrap();
            let mut png = std::io::Cursor::new(Vec::new());
            image::RgbImage::new(96, 96).write_to(&mut png, image::ImageFormat::Png).unwrap();
            let records = [serde_json::json!({"data": base64::engine::general_purpose::STANDARD.encode(png.get_ref())})];
            let (enc, pages) = crate::vision::paged::describe(&records, &Default::default(),
                batch.paged_epoch.unwrap(), 4096, timeout).await.unwrap();
            let (prompt, starts) = crate::vision::expand(&[crate::vision::IMAGE_TOKEN_ID, 2], &enc.rows).unwrap();
            let images = Some(pages.payload(&starts));
            let lifetime = Arc::downgrade(&pages);
            batch.pages = Some(pages);
            let (req_id, mut rx) = batch.submit(Submit {
                req_id: 0, session_id: 1, base_session_id: 0, seed: 0, temperature: 0., top_p: 1., top_k: 0,
                max_new_tokens: 1, flags: FLAG_IMAGES | FLAG_IMAGES_PAGED | FLAG_REUSE_CAP,
                n_top_logprobs: 0, prefix_hint: 0, stop_ids: vec![], prompt, images, prediction: vec![],
            }).unwrap();
            assert!(matches!(from_client(&mut peer).await, Frame::Submit(_)));
            for ticket in [1, 2] {
                peer.write_all(&Frame::VisionNeed { req_id, ticket, index: 0 }.encode()).await.unwrap();
                let Frame::VisionSupply { req_id: id, ticket: t, index, patches, error } = from_client(&mut peer).await else { panic!() };
                assert_eq!((id, t, index), (req_id, ticket, 0));
                assert!(error.is_empty());
                assert_eq!(patches.len(), 39 * 39 * 588);
            }
            client.cancel(req_id);
            assert!(lifetime.upgrade().is_none());
            assert_eq!(from_client(&mut peer).await, Frame::Cancel { req_id });
            peer.write_all(&Frame::Done(Done { req_id, reason: DoneReason::Cancelled, prompt_tokens: 185,
                cached_tokens: 0, completion_tokens: 0, queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new() }).encode()).await.unwrap();
            assert!(matches!(rx.recv().await, Some(Event::Done(_))));
        }).await.expect("paged exchange timed out");
    }

    #[tokio::test]
    async fn mixed_renewal_preserves_ordinals_and_releases_on_error() {
        use crate::vision::{encode_native, row_fingerprints};
        use base64::Engine as _;
        use sha2::{Digest, Sha256};
        tokio::time::timeout(Duration::from_secs(10), async {
            let (client, mut peer) = vision_peer(CAP_VISION_LOOKUP).await;
            let mut batch = client.vision_batch().unwrap();
            let a = VisionKey { rows: 20, digest: [1; 32] };
            batch.remember(Sha256::digest(b"ABC").into(), a);
            // B is no longer in the engine cache; the exact original bytes must be used for PREPARE.
            let mut buf = std::io::Cursor::new(Vec::new());
            image::RgbImage::new(32, 32).write_to(&mut buf, image::ImageFormat::Png).unwrap();
            let png = buf.into_inner();
            let b = VisionKey { rows: crate::vision_preproc::prepare_image(&png).unwrap().rows, digest: [2; 32] };
            batch.remember(Sha256::digest(&png).into(), b);
            let records = [serde_json::json!({"data":"QUJD"}),
                           serde_json::json!({"data":base64::engine::general_purpose::STANDARD.encode(png)}),
                           serde_json::json!({"url":"data:image/png;base64,QUJD"})];
            let caller = async {
                let history = crate::history_images::HistoryImages::default();
                let (enc, stats) = encode_native(&mut batch, &records, &history, Duration::from_secs(8), 1000).await.unwrap();
                assert_eq!((stats.lookups, stats.hits), (1, 2));
                assert!(stats.patch_bytes > 0);
                assert_eq!(enc.leases, [71, 73, 72]);
                assert_eq!(row_fingerprints(&enc), [a.digest, [3; 32], a.digest]);
                drop(batch); // e.g. context validation failed after encoding
                let mut second = client.vision_batch().unwrap();
                let over = [records[0].clone(), records[2].clone(), serde_json::json!({"url":"invalid"})];
                let err = encode_native(&mut second, &over, &history, Duration::from_secs(2), 39).await.unwrap_err();
                assert!(err.starts_with("at most 39 image tokens"));
                // Only the next valid batch reaches the peer, not the over-limit one.
                let (warm, stats) = encode_native(&mut second, &over[..2], &history, Duration::from_secs(2), 40).await.unwrap();
                assert_eq!(warm.leases, [74, 75]);
                assert_eq!((stats.lookups, stats.hits, stats.patch_bytes), (1, 2, 0));
            };
            let responder = async {
                let Frame::VisionLookup { id, keys } = from_client(&mut peer).await else { panic!() };
                assert_eq!(keys, [a, b, a]);
                peer.write_all(&Frame::VisionLookupResult { id, busy: false, leases: vec![71, 0, 72] }.encode()).await.unwrap();
                let Frame::VisionPrepare { id, .. } = from_client(&mut peer).await else { panic!() };
                peer.write_all(&Frame::VisionResult(crate::protocol::VisionResult {
                    id, rows: b.rows, error: String::new(), data: Vec::new(), lease: 73, digest: [3; 32],
                }).encode()).await.unwrap();
                for lease in [71, 72, 73] {
                    assert_eq!(from_client(&mut peer).await, Frame::VisionRelease { lease });
                }
                let Frame::VisionLookup { id, .. } = from_client(&mut peer).await else { panic!() };
                peer.write_all(&Frame::VisionLookupResult { id, busy: false, leases: vec![74, 75] }.encode()).await.unwrap();
                for lease in [74, 75] {
                    assert_eq!(from_client(&mut peer).await, Frame::VisionRelease { lease });
                }
            };
            tokio::join!(caller, responder);
        }).await.expect("mixed lookup exchange stalled");
    }

    #[tokio::test]
    async fn queued_lookup_reply_cancellation_and_reconnect_are_connection_local() {
        let (client, _peer) = vision_peer(CAP_VISION_LOOKUP).await;
        let mut old = client.vision_batch().unwrap();
        let key = VisionKey { rows: 9, digest: [1; 32] };
        old.remember([1; 32], key);
        let (old_tx, mut old_rx) = mpsc::unbounded_channel();
        let (sent, waiting) = oneshot::channel();
        let reply = VisionReply {
            frame: Frame::VisionLookupResult { id: 4, busy: false, leases: vec![90, 0, 91] },
            release: Some(old_tx),
        };
        assert!(sent.send(reply).is_ok());
        drop(waiting); // delivered, but not yet polled by the waiter
        for lease in [90, 91] {
            assert_eq!(old_rx.try_recv().unwrap(), Frame::VisionRelease { lease }.encode());
        }
        assert!(old_rx.try_recv().is_err());
        let (new_tx, mut new_rx) = mpsc::unbounded_channel();
        *client.inner.conn.lock().unwrap() = Conn { tx: Some(new_tx), hints: Some(Default::default()), ..Conn::default() };
        assert!(client.vision_batch().unwrap().hint(&[1; 32]).is_none());
        assert!(old.lookup(vec![key]).await.is_err());
        let s = Submit { req_id: 0, session_id: 1, base_session_id: 0, seed: 0, temperature: 0., top_p: 1., top_k: 0,
            max_new_tokens: 1, flags: 0, n_top_logprobs: 0, prefix_hint: 0, stop_ids: vec![], prompt: vec![0], images: None, prediction: vec![] };
        assert!(old.submit(s).is_err());
        assert!(new_rx.try_recv().is_err());
        let (legacy, _peer) = vision_peer(0).await;
        let batch = legacy.vision_batch().unwrap();
        batch.remember([1; 32], key);
        assert!(batch.hint(&[1; 32]).is_none());
    }

    #[tokio::test]
    async fn generation_counts_tokens_before_delivery_and_after_receiver_drop() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let (socket, mut peer) = UnixStream::pair().unwrap();
            let (info, _) = watch::channel(None);
            let inner = Arc::new(Inner {
                path: PathBuf::new(),
                conn: Mutex::new(Conn::default()),
                next_req: AtomicU64::new(1),
                generation_tokens: AtomicU64::new(0),
                info,
            });
            let client = EngineClient { inner: inner.clone() };
            let task = tokio::spawn(async move { connection(&inner, socket).await });
            let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Hello { version: VERSION }));
            let hello = Frame::HelloEngine(HelloEngine { version: VERSION, max_context: 128, vocab_size: 10, eos_id: 1, max_sessions: 2, name: "test".into() });
            peer.write_all(&hello.encode()).await.unwrap();
            assert!(client.wait_connected(Duration::from_secs(2)).await.is_some());

            let submit = |session_id| Submit {
                req_id: 0,
                session_id,
                base_session_id: 0,
                seed: 0,
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                max_new_tokens: 9,
                flags: 0,
                n_top_logprobs: 0,
                prefix_hint: 0,
                stop_ids: vec![1],
                prompt: vec![4],
                images: None,
                prediction: Vec::new(),
            };
            let (request, pending) = client.submit(submit(1)).unwrap();
            let (marker, mut marker_events) = client.submit(submit(2)).unwrap();
            for req_id in [request, marker] {
                let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
                assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Submit(s) if s.req_id == req_id));
            }

            let tokens = |ids| Frame::Tokens(Tokens { req_id: request, ids, logprobs: None, top: None }).encode();
            peer.write_all(&tokens(vec![5, 6, 7])).await.unwrap();
            // DONE for a second request proves the real reader processed the earlier TOKENS frame.
            let done = Frame::Done(Done {
                req_id: marker, reason: DoneReason::Cancelled, prompt_tokens: 1, cached_tokens: 0,
                completion_tokens: 0, queue_us: 0, prefill_us: 0, decode_us: 0, error: String::new(),
            });
            peer.write_all(&done.encode()).await.unwrap();
            assert!(matches!(marker_events.recv().await, Some(Event::Done(d)) if d.req_id == marker));
            assert_eq!(pending.len(), 1, "the first tokens are still buffered for the HTTP request");
            assert_eq!(client.generation_tokens(), 3, "decoded tokens count before HTTP delivery");

            drop(pending);
            peer.write_all(&tokens(vec![8, 9])).await.unwrap();
            drop(peer);
            task.await.unwrap().unwrap();
            assert_eq!(client.generation_tokens(), 5, "decoded tokens count after the HTTP request drops");
        }).await.expect("rank-zero exchange timed out");
    }

    #[tokio::test]
    async fn vision_result_for_a_dropped_caller_releases_its_lease() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let (socket, mut peer) = UnixStream::pair().unwrap();
            let (info, _) = watch::channel(None);
            let inner = Arc::new(Inner {
                path: PathBuf::new(),
                conn: Mutex::new(Conn::default()),
                next_req: AtomicU64::new(1),
                generation_tokens: AtomicU64::new(0),
                info,
            });
            let client = EngineClient { inner: inner.clone() };
            let task = tokio::spawn(async move { connection(&inner, socket).await });
            let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Hello { version: VERSION }));
            let hello = Frame::HelloEngine(HelloEngine {
                version: VERSION, max_context: 128, vocab_size: 10, eos_id: 1, max_sessions: 2, name: "test".into(),
            });
            peer.write_all(&hello.encode()).await.unwrap();
            assert!(client.wait_connected(Duration::from_secs(2)).await.is_some());

            let waiting = tokio::spawn({
                let client = client.clone();
                async move { client.vision_batch().unwrap().prepare(1, 1, &[0u16; 588]).await }
            });
            let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
            assert_eq!(ty, crate::protocol::T_VISION_PREPARE);
            let id = u64::from_le_bytes(payload[..8].try_into().unwrap());
            waiting.abort();
            assert!(waiting.await.unwrap_err().is_cancelled());

            // The engine's successful result arrives after the waiter (and its receiver) is gone:
            // connection must give the lease straight back instead of dropping it.
            let result = Frame::VisionResult(crate::protocol::VisionResult {
                id, rows: 3, error: String::new(), data: Vec::new(), lease: 77, digest: [7; 32],
            });
            peer.write_all(&result.encode()).await.unwrap();
            let (ty, payload) = read_frame(&mut peer).await.unwrap().unwrap();
            assert_eq!(ty, crate::protocol::T_VISION_RELEASE);
            assert_eq!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::VisionRelease { lease: 77 });
            drop(peer);
            task.await.unwrap().unwrap();
        }).await.expect("dropped-caller vision release timed out");
    }
}
