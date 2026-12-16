//! Vision (docs/vision.md): the image encoder's client. The encoder (tools/vision/vision_encoder.py, the
//! checkpoint's own ViT + aligner) turns each image record of a request into its span's rows: bf16
//! [rows][5120] for `[IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]`. The prompt's
//! placeholder ids are expanded into that many image ids, and the rows go to the engine with the SUBMIT
//! (protocol FLAG_IMAGES). Text requests never come here.
//!
//! Wire format (TCP, loopback): request u32 len + JSON {"images": [record, ...]}; reply u32 len + JSON
//! {"ok", "error", "images": [{"rows", "hash", "grid", "ms", "bytes"}]}, then u64 len + the rows.
//! The request also carries "max_rows", the cap on the rows of all its images together, so that an
//! encoder that knows it stops early; the reply's JSON is checked against the cap here before any of
//! the rows are read.

use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_rustls::rustls::pki_types::ServerName;
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use tokio_rustls::TlsConnector;
use url::{Host, Url};

/// `<｜deepseek_image｜>`: the placeholder the chat encoding writes, and the id of every span position.
pub const IMAGE_TOKEN_ID: u32 = 129264;
pub const IMAGE_DIM: usize = 5120;
/// The encoder's JSON reply for images is a few hundred bytes per image.
const MAX_HEADER: usize = 16 << 20;
pub const MAX_IMAGES: usize = 100;
pub const MAX_IMAGE_ROWS: usize = 1100;
/// The default cap on the rows (image tokens) of all the images of one request (--max-image-rows).
/// Memory follows rows, not the number of images: a row is 10 KiB here (bf16 x 5120) and again in the
/// engine, so 100 full-size images (994 rows each) are ~1 GB per copy. 40,000 rows is what 100 images
/// of ~380 rows, or 40 full-size ones, take.
pub const DEFAULT_MAX_IMAGE_ROWS: usize = 40_000;
/// What the engine's frame limit has room for; --max-image-rows cannot be raised past it.
pub const MAX_TOTAL_IMAGE_ROWS: usize = MAX_IMAGES * MAX_IMAGE_ROWS;

/// The default for --max-image-rows-in-flight: two requests at the default request cap.
pub const DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT: usize = 2 * DEFAULT_MAX_IMAGE_ROWS;

/// The most rows `n_images` images can take, before the encoder has said what they do take:
/// MAX_IMAGE_ROWS each, and no more than the request cap (over it the request is refused anyway).
pub fn rows_estimate(n_images: usize, max_rows: usize) -> usize {
    (n_images * MAX_IMAGE_ROWS).min(max_rows.min(MAX_TOTAL_IMAGE_ROWS))
}

/// The rows held by the image requests in flight, against a limit (server.rs `hold_image_rows`).
#[derive(Debug)]
pub struct RowsInFlight {
    max: usize,
    held: std::sync::Mutex<usize>,
}

/// One request's share of the rows in flight; dropping it gives the rows back.
#[derive(Debug)]
pub struct RowsHeld {
    budget: std::sync::Arc<RowsInFlight>,
    rows: std::sync::Mutex<usize>,
}

impl RowsInFlight {
    pub fn new(max: usize) -> std::sync::Arc<RowsInFlight> {
        std::sync::Arc::new(RowsInFlight { max, held: std::sync::Mutex::new(0) })
    }

    pub fn max(&self) -> usize {
        self.max
    }

    pub fn in_flight(&self) -> usize {
        *self.held.lock().unwrap()
    }

    /// Hold `rows` if they fit under the limit with what is held already; otherwise the rows in flight.
    pub fn reserve(self: &std::sync::Arc<Self>, rows: usize) -> Result<RowsHeld, usize> {
        let mut held = self.held.lock().unwrap();
        if *held + rows > self.max {
            return Err(*held);
        }
        *held += rows;
        Ok(RowsHeld { budget: self.clone(), rows: std::sync::Mutex::new(rows) })
    }
}

impl RowsHeld {
    pub fn rows(&self) -> usize {
        *self.rows.lock().unwrap()
    }

    /// Hold `rows` from now on, when that is less than what is held (it never grows: growing could
    /// pass the limit).
    pub fn shrink_to(&self, rows: usize) {
        let mut mine = self.rows.lock().unwrap();
        if rows < *mine {
            *self.budget.held.lock().unwrap() -= *mine - rows;
            *mine = rows;
        }
    }
}

impl Drop for RowsHeld {
    fn drop(&mut self) {
        let mine = *self.rows.lock().unwrap();
        *self.budget.held.lock().unwrap() -= mine;
    }
}

#[derive(Debug, Clone)]
pub struct Encoded {
    /// rows per image, in prompt order
    pub rows: Vec<u32>,
    pub hashes: Vec<u64>,
    /// Legacy inline image part, as `payload` completes it: room for the span table (u32 n and 16 bytes
    /// per image), then every image's rows, bf16 little-endian, in order. The rows are read from the
    /// encoder straight into their place here, so the front-end holds them once, not once as the reply
    /// and again as the SUBMIT's part. Native encoding leaves this empty: the rows stay in the engine.
    pub data: Vec<u8>,
    /// Engine row leases, in prompt order; empty for the legacy inline encoder path.
    pub leases: Vec<u64>,
    /// SHA-256 digests supplied by the engine for the exact leased bf16 rows; None computes them from
    /// the legacy inline buffer in `data`.
    pub fingerprints: Option<Vec<[u8; 32]>>,
    pub ms: f64,
}

/// Strong identity for the image KV inputs. Native encoding uses the engine's SHA-256 of the exact
/// bf16 rows it holds under the lease; the legacy inline path hashes the rows in `data` with a schema
/// tag, the row count, and the image width bound in. The encoder's `hashes` field is only 64 bits and
/// may be absent (0), so it is not a safe cache key.
pub fn row_fingerprints(e: &Encoded) -> Vec<[u8; 32]> {
    if let Some(f) = &e.fingerprints {
        assert_eq!(f.len(), e.rows.len(), "one engine digest per image");
        return f.clone();
    }
    let mut out = Vec::with_capacity(e.rows.len());
    let mut at = span_table_len(e.rows.len());
    for &rows in &e.rows {
        let n = rows as usize * IMAGE_DIM * 2;
        let mut h = Sha256::new();
        h.update(b"dsfront-image-rows-v1\0");
        h.update((IMAGE_DIM as u32).to_le_bytes());
        h.update(rows.to_le_bytes());
        h.update(&e.data[at..at + n]);
        out.push(h.finalize().into());
        at += n;
    }
    debug_assert_eq!(at, e.data.len());
    out
}

/// A loopback encoder RPC whose answer is its JSON header: video expansion (video.rs), which returns
/// frame records and no binary data. Image rows go through `encode`, which checks the header against
/// the row cap before it reads them.
pub(crate) async fn exchange(addr: &str, body: &Value, timeout: Duration, max_data: usize) -> Result<(Value, Vec<u8>), String> {
    let body = body.to_string().into_bytes();
    if body.len() > 256 << 20 {
        return Err("media request exceeds 256 MiB".into());
    }
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| e.to_string())?;
        s.write_all(&body).await.map_err(|e| e.to_string())?;
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > 128 << 20 {
            return Err("image encoder: JSON reply too large".into());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        let n = u64::from_le_bytes(n8) as usize;
        if n > max_data {
            return Err("image encoder: reply too large".to_string());
        }
        let mut data = vec![0u8; n];
        s.read_exact(&mut data).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((h, data))
    };
    tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())?
}

/// Whether an error of `encode` is the request's fault (answered 400) rather than the encoder's (503).
pub fn is_request_error(e: &str) -> bool {
    e.starts_with("cannot read") || e.starts_with("at most ")
}

fn too_many_rows(max_rows: usize, total: usize) -> String {
    // video frames are images by now (video.rs): they count like any other
    format!("at most {max_rows} image tokens per request (--max-image-rows); the images and video frames of this request take {total}")
}

/// The rows and hash of each image from the encoder's reply header, checked against the request and the
/// cap on its rows in total. Nothing of the rows themselves has been read or allocated at this point.
fn spans(h: &Value, n_records: usize, max_rows: usize) -> Result<(Vec<u32>, Vec<u64>), String> {
    if h.get("ok").and_then(Value::as_bool) != Some(true) {
        let e = h.get("error").and_then(Value::as_str).unwrap_or("unknown error");
        // an encoder that knows the cap stops at the image that crosses it
        if h.get("code").and_then(Value::as_str) == Some("too_many_rows") && e.starts_with("at most ") {
            return Err(e.to_string());
        }
        return Err(format!("cannot read the image: {e}"));
    }
    let imgs = h.get("images").and_then(Value::as_array).ok_or("image encoder: no images in its reply")?;
    if imgs.len() != n_records {
        return Err("image encoder: wrong number of images".into());
    }
    let mut rows = Vec::new();
    let mut hashes = Vec::new();
    for i in imgs {
        let r = i.get("rows").and_then(Value::as_u64).ok_or("image encoder: rows")?;
        if !(3..=MAX_IMAGE_ROWS as u64).contains(&r) {
            return Err("image encoder: bad span".into());
        }
        rows.push(r as u32);
        hashes.push(i.get("hash").and_then(Value::as_u64).unwrap_or(0));
    }
    let total: usize = rows.iter().map(|&r| r as usize).sum();
    if total > max_rows {
        return Err(too_many_rows(max_rows, total));
    }
    Ok((rows, hashes))
}

/// The images' rows from the encoder. `max_rows` caps the rows of all the images together: over it the
/// request is refused (an error that `is_request_error`) before any row is read from the encoder.
pub async fn encode(addr: &str, records: &[Value], timeout: Duration, max_rows: usize) -> Result<Encoded, String> {
    if records.len() > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images per request"));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let t0 = Instant::now();
    let fut = async {
        let mut s = TcpStream::connect(addr).await.map_err(|e| format!("the image encoder is not reachable: {e}"))?;
        // serialised from the records where they are (no copy of them first), and freed once sent:
        // inline images are megabytes each, and the wait for the encoder is the long part
        let body = EncodeRequest { images: records, max_rows }.to_bytes()?;
        s.write_all(&(body.len() as u32).to_le_bytes()).await.map_err(|e| e.to_string())?;
        s.write_all(&body).await.map_err(|e| e.to_string())?;
        drop(body);
        let mut n4 = [0u8; 4];
        s.read_exact(&mut n4).await.map_err(|e| format!("image encoder: {e}"))?;
        let header_len = u32::from_le_bytes(n4) as usize;
        if header_len > MAX_HEADER {
            return Err("image encoder: JSON reply too large".to_string());
        }
        let mut h = vec![0u8; header_len];
        s.read_exact(&mut h).await.map_err(|e| format!("image encoder: {e}"))?;
        let h: Value = serde_json::from_slice(&h).map_err(|e| format!("image encoder: {e}"))?;
        // the spans, and the cap on their rows, before the rows: a refused request reads and allocates none
        let (rows, hashes) = spans(&h, records.len(), max_rows)?;
        let total: usize = rows.iter().map(|&r| r as usize).sum();
        let mut n8 = [0u8; 8];
        s.read_exact(&mut n8).await.map_err(|e| format!("image encoder: {e}"))?;
        if u64::from_le_bytes(n8) != (total * IMAGE_DIM * 2) as u64 {
            return Err("image encoder: the rows do not match the spans".to_string());
        }
        let table = span_table_len(rows.len());
        let mut data = vec![0u8; table + total * IMAGE_DIM * 2];
        s.read_exact(&mut data[table..]).await.map_err(|e| format!("image encoder: {e}"))?;
        Ok::<_, String>((rows, hashes, data))
    };
    let (rows, hashes, data) = tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())??;
    Ok(Encoded {
        rows,
        hashes,
        data,
        leases: Vec::new(),
        fingerprints: None,
        ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// The encoder's per-image limits, as enforced by tools/vision/vision_encoder.py.
const MAX_IMAGE_BYTES: usize = 32 << 20;
const IMAGE_FETCH_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_REDIRECTS: usize = 10;

fn image_too_large() -> String {
    format!("image larger than {MAX_IMAGE_BYTES} bytes")
}

fn check_image_size(raw: Vec<u8>) -> Result<Vec<u8>, String> {
    if raw.len() > MAX_IMAGE_BYTES {
        return Err(image_too_large());
    }
    Ok(raw)
}

/// Decode base64 the way the Python encoder does (`base64.b64decode`): discard bytes outside the
/// base64 alphabet, then require standard padding.
fn decode_base64(s: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    if !s.is_ascii() {
        return Err("the image data is not ASCII base64".into());
    }
    let filtered: Vec<u8> =
        s.bytes().filter(|b| b.is_ascii_alphanumeric() || matches!(*b, b'+' | b'/' | b'=')).collect();
    base64::engine::general_purpose::STANDARD
        .decode(&filtered)
        .map_err(|e| format!("the image data is not valid base64: {e}"))
}

fn decode_data_url(url: &str) -> Result<Vec<u8>, String> {
    let (header, payload) = url.split_once(',').unwrap_or((url, ""));
    if !header.contains(";base64") {
        return Err(format!("Unsupported data URL encoding: {header}"));
    }
    decode_base64(payload)
}

/// Image bytes from a record without going to the network: `data`, Anthropic `source.data`,
/// `source.url` (data URL) or a top-level data URL, in that order, like image_processor.py.
fn decode_image_record(record: &Value) -> Result<Vec<u8>, String> {
    let obj = record.as_object().ok_or("Cannot load image from record: not an object")?;
    if let Some(Value::String(data)) = obj.get("data") {
        return decode_base64(data);
    }
    if let Some(Value::Object(src)) = obj.get("source") {
        if let Some(d) = src.get("data") {
            if !d.is_null() {
                let s = d.as_str().ok_or("the image source data is not a base64 string")?;
                return decode_base64(s);
            }
        }
        if crate::pyjson::truthy(src.get("url")) {
            let u = src.get("url").and_then(Value::as_str).ok_or("Cannot load image from record: ['url']")?;
            if u.starts_with("data:") {
                return decode_data_url(u);
            }
            if u.starts_with("http://") || u.starts_with("https://") {
                return Err("internal error: image URL was not fetched".into());
            }
            return Err("image url must be a data: URL or http(s)".into());
        }
    }
    if let Some(Value::String(url)) = obj.get("url") {
        if !url.is_empty() {
            if url.starts_with("data:") {
                return decode_data_url(url);
            }
            if url.starts_with("http://") || url.starts_with("https://") {
                return Err("internal error: image URL was not fetched".into());
            }
            return Err("image url must be a data: URL or http(s)".into());
        }
    }
    let keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    Err(format!("Cannot load image from record: {keys:?}"))
}

/// One record's image bytes, following tools/vision/vision_encoder.py `fetch`: HTTP(S) URLs and
/// data URLs only (never local paths), public addresses only, at most 32 MiB, 20 s per image.
async fn fetch_image_record(record: &Value) -> Result<Vec<u8>, String> {
    let obj = record.as_object().ok_or("Cannot load image from record: not an object")?;
    if let Some(Value::String(url)) = obj.get("url") {
        if url.starts_with("http://") || url.starts_with("https://") {
            let raw = fetch_image_url(url).await?;
            return check_image_size(raw);
        }
        if !url.is_empty() && !url.starts_with("data:") {
            return Err("image url must be a data: URL or http(s)".into());
        }
    }
    if let Some(Value::Object(src)) = obj.get("source") {
        if crate::pyjson::truthy(src.get("url")) && !crate::pyjson::truthy(src.get("data")) {
            let url = src.get("url").and_then(Value::as_str).ok_or("Cannot load image from record: ['url']")?;
            let raw = if url.starts_with("http://") || url.starts_with("https://") {
                fetch_image_url(url).await?
            } else if url.starts_with("data:") {
                decode_data_url(url)?
            } else {
                return Err("image url must be a data: URL or http(s)".into());
            };
            return check_image_size(raw);
        }
    }
    check_image_size(decode_image_record(record)?)
}

/// Why an image URL/host was not fetched (kept separate so every fetch layer is checked).
fn host_label(host: &Host<&str>) -> String {
    match host {
        Host::Domain(d) => d.to_string(),
        Host::Ipv4(ip) => ip.to_string(),
        Host::Ipv6(ip) => ip.to_string(),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let x = u32::from_be_bytes(ip.octets());
    let octet = x >> 24;
    !(octet == 0
        || octet == 10
        || octet == 127
        || (x & 0xffff_0000) == 0xa9fe_0000 // 169.254.0.0/16 link-local
        || (x & 0xffc0_0000) == 0x6440_0000 // 100.64.0.0/10 shared
        || (x & 0xfff0_0000) == 0xac10_0000 // 172.16.0.0/12 private
        || (x & 0xffff_0000) == 0xc0a8_0000 // 192.168.0.0/16 private
        || (x & 0xfffe_0000) == 0xc612_0000 // 198.18.0.0/15 benchmarking
        || (x & 0xffff_ff00) == 0xc000_0000 // 192.0.0.0/24 protocol assignments
        || (x & 0xffff_ff00) == 0xc000_0200 // 192.0.2.0/24 documentation
        || (x & 0xffff_ff00) == 0xc058_6300 // 192.88.99.0/24 deprecated relay
        || (x & 0xffff_ff00) == 0xc633_6400 // 198.51.100.0/24 documentation
        || (x & 0xffff_ff00) == 0xcb00_7100 // 203.0.113.0/24 documentation
        || x >= 0xe000_0000) // multicast (224/4), reserved (240/4), broadcast
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    if ip.is_unspecified() || ip.is_loopback() || ip.is_multicast() || ip.is_unique_local() || ip.is_unicast_link_local() {
        return false;
    }
    let s = ip.segments();
    if (s[0] & 0xffc0) == 0xfec0 {
        return false; // deprecated site-local fec0::/10
    }
    if s[..6] == [0, 0, 0, 0, 0, 0] {
        return false; // IPv4-compatible / unspecified
    }
    if (s[0] == 0x2001 && s[1] == 0x0db8) // 2001:db8::/32 documentation
        || (s[0] == 0x0100 && s[1] == 0 && s[2] == 0 && s[3] == 0) // 100::/64 discard
        || (s[0] == 0x2001 && s[1] == 0x0002 && s[2] == 0) // 2001:2::/48 benchmarking
        || (s[0] == 0x2001 && ((s[1] & 0xfff0) == 0x0010 || (s[1] & 0xfff0) == 0x0020)) // ORCHID / ORCHIDv2
        || (s[0] == 0x2001 && s[1] == 0) // Teredo 2001::/32
        || (s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001) // 64:ff9b:1::/48 local-use NAT64
    {
        return false;
    }
    if s[0] == 0x2002 {
        // 6to4 embeds the IPv4 destination in the next two segments.
        let v4 = Ipv4Addr::new((s[1] >> 8) as u8, s[1] as u8, (s[2] >> 8) as u8, s[2] as u8);
        return is_public_v4(v4);
    }
    if s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
        // NAT64 64:ff9b::/96 embeds the IPv4 destination in the last two segments.
        let v4 = Ipv4Addr::new((s[6] >> 8) as u8, s[6] as u8, (s[7] >> 8) as u8, s[7] as u8);
        return is_public_v4(v4);
    }
    true
}

fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_v4(v4),
        IpAddr::V6(v6) => is_public_v6(v6),
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

struct HttpResponse {
    status: u16,
    location: Option<String>,
    body: Vec<u8>,
}

struct HttpReader<'a, S> {
    stream: &'a mut S,
    buf: Vec<u8>,
    pos: usize,
}

impl<'a, S: AsyncRead + Unpin> HttpReader<'a, S> {
    async fn fill(&mut self) -> Result<bool, String> {
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let mut tmp = [0u8; 8192];
        let n = self.stream.read(&mut tmp).await.map_err(|e| format!("could not read the image: {e}"))?;
        if n == 0 {
            return Ok(false);
        }
        self.buf.extend_from_slice(&tmp[..n]);
        Ok(true)
    }

    async fn read_line(&mut self, limit: usize) -> Result<Vec<u8>, String> {
        loop {
            if let Some(i) = find_bytes(&self.buf[self.pos..], b"\r\n") {
                let line = self.buf[self.pos..self.pos + i].to_vec();
                self.pos += i + 2;
                return Ok(line);
            }
            if self.buf.len() - self.pos > limit {
                return Err("invalid HTTP response from the image server".into());
            }
            if !self.fill().await? {
                return Err("the image response ended early".into());
            }
        }
    }

    async fn read_exact_n(&mut self, n: usize, out: &mut Vec<u8>, max: usize) -> Result<(), String> {
        let mut left = n;
        while left > 0 {
            let avail = self.buf.len() - self.pos;
            if avail > 0 {
                let take = avail.min(left);
                if out.len() + take > max {
                    return Err(image_too_large());
                }
                out.extend_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                left -= take;
            } else if !self.fill().await? {
                return Err("the image response ended early".into());
            }
        }
        Ok(())
    }

    async fn read_to_end(&mut self, max: usize) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        loop {
            let avail = self.buf.len() - self.pos;
            if avail > 0 {
                if out.len() + avail > max {
                    return Err(image_too_large());
                }
                out.extend_from_slice(&self.buf[self.pos..]);
                self.pos = self.buf.len();
            }
            if !self.fill().await? {
                break;
            }
        }
        Ok(out)
    }
}

async fn read_chunked<S: AsyncRead + Unpin>(reader: &mut HttpReader<'_, S>, max: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let line = reader.read_line(1024).await?;
        let text = std::str::from_utf8(&line).map_err(|_| "invalid chunked HTTP response from the image server")?;
        let hex = text.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(hex, 16)
            .map_err(|_| "invalid chunked HTTP response from the image server".to_string())?;
        if size == 0 {
            loop {
                if reader.read_line(16 << 10).await?.is_empty() {
                    break;
                }
            }
            break;
        }
        if size > max.saturating_sub(out.len()) {
            return Err(image_too_large());
        }
        reader.read_exact_n(size, &mut out, max).await?;
        if !reader.read_line(2).await?.is_empty() {
            return Err("invalid chunked HTTP response from the image server".into());
        }
    }
    Ok(out)
}

/// A GET over an already-connected stream. Only status 2xx bodies are read; redirects and errors
/// return the headers and leave the connection to be dropped.
async fn http_get<S: AsyncRead + AsyncWrite + Unpin>(stream: &mut S, request: &[u8]) -> Result<HttpResponse, String> {
    stream.write_all(request).await.map_err(|e| format!("could not send the image request: {e}"))?;
    stream.flush().await.map_err(|e| format!("could not send the image request: {e}"))?;
    let mut buf = Vec::with_capacity(8192);
    let head_end = loop {
        if let Some(i) = find_bytes(&buf, b"\r\n\r\n") {
            break i + 4;
        }
        if buf.len() > 64 << 10 {
            return Err("image response headers are too large".into());
        }
        let mut tmp = [0u8; 8192];
        let n = stream.read(&mut tmp).await.map_err(|e| format!("could not read the image: {e}"))?;
        if n == 0 {
            return Err("the image response ended early".into());
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]);
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or("invalid HTTP response from the image server")?;
    if !status_line.starts_with("HTTP/1.") {
        return Err("invalid HTTP response from the image server".into());
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or("invalid HTTP status from the image server")?;
    let mut location = None;
    let mut content_length = None;
    let mut chunked = false;
    let mut transfer_encoding = false;
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else { continue };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "location" => location = Some(value.to_string()),
            "content-length" => {
                content_length = Some(
                    value.parse::<usize>().map_err(|_| "invalid Content-Length from the image server".to_string())?,
                );
            }
            "transfer-encoding" => {
                transfer_encoding = true;
                chunked = value.split(',').any(|v| v.trim().eq_ignore_ascii_case("chunked"));
            }
            "content-encoding" if !value.is_empty() && !value.eq_ignore_ascii_case("identity") => {
                return Err(format!("unsupported image Content-Encoding: {value}"));
            }
            _ => {}
        }
    }
    if !(200..300).contains(&status) {
        return Ok(HttpResponse { status, location, body: Vec::new() });
    }
    if transfer_encoding && !chunked {
        return Err("unsupported Transfer-Encoding from the image server".into());
    }
    let mut reader = HttpReader { stream, buf: buf[head_end..].to_vec(), pos: 0 };
    let body = if chunked {
        read_chunked(&mut reader, MAX_IMAGE_BYTES).await?
    } else if let Some(n) = content_length {
        if n > MAX_IMAGE_BYTES {
            return Err(image_too_large());
        }
        let mut body = Vec::with_capacity(n);
        reader.read_exact_n(n, &mut body, MAX_IMAGE_BYTES).await?;
        body
    } else {
        reader.read_to_end(MAX_IMAGE_BYTES).await?
    };
    Ok(HttpResponse { status, location, body })
}

fn tls_client_config() -> Result<Arc<ClientConfig>, String> {
    static CONFIG: OnceLock<Result<Arc<ClientConfig>, String>> = OnceLock::new();
    let result = CONFIG.get_or_init(|| {
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(file) = std::env::var("SSL_CERT_FILE") {
            if !file.is_empty() {
                files.push(file.into());
            }
        }
        for path in [
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/cert.pem",
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
        ] {
            if std::path::Path::new(path).exists() {
                files.push(path.into());
            }
        }
        let mut roots = RootCertStore::empty();
        let mut added = 0usize;
        for file in files {
            let Ok(pem) = std::fs::read(&file) else { continue };
            let mut reader = std::io::Cursor::new(pem.as_slice());
            let certs: Vec<_> = rustls_pemfile::certs(&mut reader).filter_map(Result::ok).collect();
            let (valid, _) = roots.add_parsable_certificates(certs);
            added += valid;
        }
        if added == 0 {
            return Err("no trusted CA certificates found for image URL fetching".into());
        }
        let provider = Arc::new(tokio_rustls::rustls::crypto::ring::default_provider());
        let config = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("TLS configuration: {e}"))?
            .with_root_certificates(roots)
            .with_no_client_auth();
        Ok::<_, String>(Arc::new(config))
    });
    result.clone()
}

/// One GET to one hop of an image URL, after resolving its host and checking every address is
/// public. DNS is resolved once here and the connection goes to one of those checked addresses.
async fn fetch_url_once(url: &Url) -> Result<HttpResponse, String> {
    let host = url.host().ok_or("image URL has no host")?;
    let port = url.port_or_known_default().ok_or("image URL has no port")?;
    let https = match url.scheme() {
        "http" => false,
        "https" => true,
        _ => return Err("image url must be a data: URL or http(s)".into()),
    };
    let label = host_label(&host);
    let addrs: Vec<SocketAddr> = match host {
        Host::Domain(domain) => {
            tokio::net::lookup_host((domain, port))
                .await
                .map_err(|e| format!("cannot resolve image URL host {domain}: {e}"))?
                .collect()
        }
        Host::Ipv4(ip) => vec![SocketAddr::new(IpAddr::V4(ip), port)],
        Host::Ipv6(ip) => vec![SocketAddr::new(IpAddr::V6(ip), port)],
    };
    if addrs.is_empty() {
        return Err(format!("image URL host {label} did not resolve to any address"));
    }
    if addrs.iter().any(|a| !is_public_ip(a.ip())) {
        return Err(format!("image URL host {label} is not a public address"));
    }
    let host_header = match host {
        Host::Domain(d) => d.to_string(),
        Host::Ipv4(ip) => ip.to_string(),
        Host::Ipv6(ip) => format!("[{ip}]"),
    };
    let host_header = if let Some(p) = url.port() {
        format!("{host_header}:{p}")
    } else {
        host_header
    };
    let mut target = url.path().to_string();
    if target.is_empty() {
        target.push('/');
    }
    if let Some(q) = url.query() {
        target.push('?');
        target.push_str(q);
    }
    let request = format!(
        "GET {target} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: dsgx10-vision/1\r\nAccept: */*\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n"
    );
    let mut tcp = None;
    let mut last_err = String::new();
    for addr in addrs {
        match TcpStream::connect(addr).await {
            Ok(s) => {
                tcp = Some(s);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let tcp = tcp.ok_or_else(|| format!("could not connect to image URL host {label}: {last_err}"))?;
    if https {
        let config = tls_client_config()?;
        let connector = TlsConnector::from(config);
        let name = ServerName::try_from(label.clone()).map_err(|_| format!("invalid TLS server name for {label}"))?;
        let mut tls = connector
            .connect(name, tcp)
            .await
            .map_err(|e| format!("could not establish TLS with image URL host {label}: {e}"))?;
        http_get(&mut tls, request.as_bytes()).await
    } else {
        let mut tcp = tcp;
        http_get(&mut tcp, request.as_bytes()).await
    }
}

async fn fetch_image_url(url: &str) -> Result<Vec<u8>, String> {
    let mut url = Url::parse(url).map_err(|e| format!("image URL is not valid: {e}"))?;
    for redirects in 0..=MAX_REDIRECTS {
        let response = fetch_url_once(&url).await?;
        match response.status {
            200..=299 => return Ok(response.body),
            301 | 302 | 303 | 307 | 308 => {
                if redirects == MAX_REDIRECTS {
                    return Err("too many image URL redirects".into());
                }
                let location = response.location.ok_or("image URL redirected without a Location")?;
                url = url.join(&location).map_err(|e| format!("image URL redirect is not valid: {e}"))?;
                if !matches!(url.scheme(), "http" | "https") || url.host().is_none() {
                    return Err("image url must be a data: URL or http(s)".into());
                }
            }
            code => return Err(format!("the server answered HTTP {code}")),
        }
    }
    Err("too many image URL redirects".into())
}

// Prepared-patch cache for the native path: keyed by sha256(raw image bytes), LRU by patch bytes.
// Preprocessing (decode/resize/bf16 patchify) is deterministic; the engine has its own independent
// LRU keyed by sha256(patches)+grid, so a repeated image skips both Pillow work and the ViT.
#[derive(Clone)]
struct PreparedCacheEntry {
    vit_h: u32,
    vit_w: u32,
    rows: u32,
    patches: Arc<Vec<u16>>,
    bytes: usize,
    used: u64,
}

#[derive(Default)]
struct PreparedCache {
    map: HashMap<[u8; 32], PreparedCacheEntry>,
    bytes: usize,
    clock: u64,
}

const PREPARED_CACHE_BYTES: usize = 512 << 20;
const PREPARED_CACHE_ENTRIES: usize = 4096;
static PREPARED_CACHE: OnceLock<std::sync::Mutex<PreparedCache>> = OnceLock::new();

fn prepared_cache_get(digest: &[u8; 32]) -> Option<(u32, u32, u32, Arc<Vec<u16>>)> {
    let m = PREPARED_CACHE.get_or_init(|| std::sync::Mutex::new(PreparedCache::default()));
    let mut c = m.lock().unwrap();
    let clock = c.clock.wrapping_add(1);
    c.clock = clock;
    let e = c.map.get_mut(digest)?;
    e.used = clock;
    Some((e.vit_h, e.vit_w, e.rows, e.patches.clone()))
}

fn prepared_cache_put(digest: [u8; 32], vit_h: u32, vit_w: u32, rows: u32, patches: Arc<Vec<u16>>) {
    let bytes = patches.len().saturating_mul(2);
    if bytes == 0 || bytes > PREPARED_CACHE_BYTES {
        return;
    }
    let m = PREPARED_CACHE.get_or_init(|| std::sync::Mutex::new(PreparedCache::default()));
    let mut c = m.lock().unwrap();
    if c.map.contains_key(&digest) {
        return;
    }
    while !c.map.is_empty() && (c.bytes + bytes > PREPARED_CACHE_BYTES || c.map.len() >= PREPARED_CACHE_ENTRIES) {
        let victim = c.map.iter().min_by_key(|(_, e)| e.used).map(|(k, _)| *k).unwrap();
        if let Some(e) = c.map.remove(&victim) {
            c.bytes -= e.bytes;
        }
    }
    let clock = c.clock.wrapping_add(1);
    c.clock = clock;
    c.bytes += bytes;
    c.map.insert(digest, PreparedCacheEntry { vit_h, vit_w, rows, patches, bytes, used: clock });
}

/// Engine-native image encoding: fetch/preprocess each record here, ask the engine's vision tower
/// for its span rows, and assemble the same SUBMIT image buffer as the Python encoder path. The
/// records, row cap and request/encoder error split (`is_request_error`) stay those of `encode`.
pub async fn encode_native(
    engine: &crate::engine::EngineClient,
    records: &[Value],
    timeout: Duration,
    max_rows: usize,
) -> Result<Encoded, String> {
    if records.len() > MAX_IMAGES {
        return Err(format!("at most {MAX_IMAGES} images per request"));
    }
    let max_rows = max_rows.min(MAX_TOTAL_IMAGE_ROWS);
    let t0 = Instant::now();
    let fut = async {
        let mut rows: Vec<u32> = Vec::with_capacity(records.len());
        let mut hashes: Vec<u64> = Vec::with_capacity(records.len());
        let mut leases: Vec<u64> = Vec::with_capacity(records.len());
        let mut fingerprints: Vec<[u8; 32]> = Vec::with_capacity(records.len());
        let mut total = 0usize;
        for record in records {
            let raw = tokio::time::timeout(IMAGE_FETCH_TIMEOUT, fetch_image_record(record))
                .await
                .map_err(|_| "cannot read the image: the image fetch timed out".to_string())?
                .map_err(|e| format!("cannot read the image: {e}"))?;
            let digest = Sha256::digest(&raw);
            let mut key = [0u8; 32];
            key.copy_from_slice(&digest);
            let hash = u64::from_le_bytes(digest[..8].try_into().unwrap());
            let (vit_h, vit_w, nrows, patches) = if let Some(c) = prepared_cache_get(&key) {
                (c.0, c.1, c.2 as usize, c.3)
            } else {
                let prepared = tokio::task::spawn_blocking(move || crate::vision_preproc::prepare_image(&raw))
                    .await
                    .map_err(|e| format!("image preprocessing failed: {e}"))??;
                let nrows = prepared.rows;
                let (vit_h, vit_w) = (prepared.vit_h, prepared.vit_w);
                let patches = Arc::new(prepared.patches);
                prepared_cache_put(key, vit_h, vit_w, nrows, patches.clone());
                (vit_h, vit_w, nrows as usize, patches)
            };
            if !(3..=MAX_IMAGE_ROWS).contains(&nrows) {
                return Err("cannot read the image: bad image span".into());
            }
            total += nrows;
            if total > max_rows {
                return Err(too_many_rows(max_rows, total));
            }
            let result = engine.encode_vision(vit_h, vit_w, patches.as_ref().clone()).await?;
            if result.rows as usize != nrows {
                return Err(format!("engine vision result: expected {nrows} rows, got {} rows", result.rows));
            }
            if result.lease == 0 || result.digest == [0u8; 32] {
                return Err("engine vision result: missing lease or digest".into());
            }
            rows.push(nrows as u32);
            hashes.push(hash);
            leases.push(result.lease);
            fingerprints.push(result.digest);
        }
        Ok::<_, String>((rows, hashes, leases, fingerprints))
    };
    let (rows, hashes, leases, fingerprints) =
        tokio::time::timeout(timeout, fut).await.map_err(|_| "the image encoder timed out".to_string())??;
    Ok(Encoded {
        rows,
        hashes,
        data: Vec::new(),
        leases,
        fingerprints: Some(fingerprints),
        ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}

/// The prompt's ids with each placeholder expanded into its image's span, and the spans' starts.
pub fn expand(ids: &[u32], rows: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
    let n = ids.iter().filter(|&&t| t == IMAGE_TOKEN_ID).count();
    if n != rows.len() {
        return Err(format!("the prompt has {n} image placeholders for {} images", rows.len()));
    }
    let extra: usize = rows.iter().map(|&r| r as usize - 1).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut starts = Vec::with_capacity(rows.len());
    let mut k = 0;
    for &t in ids {
        if t == IMAGE_TOKEN_ID {
            starts.push(out.len() as u32);
            out.extend(std::iter::repeat(IMAGE_TOKEN_ID).take(rows[k] as usize));
            k += 1;
        } else {
            out.push(t);
        }
    }
    Ok((out, starts))
}

/// The bytes of the SUBMIT's span table for n images: u32 n, then {u32 start, u32 rows, u64 hash} each.
fn span_table_len(n: usize) -> usize {
    4 + 16 * n
}

/// The SUBMIT's image part (after prompt[]): u32 n, {u32 start, u32 rows, u64 hash} per image, then
/// the legacy inline rows in `e.data` or, with leases (`FLAG_IMAGES_LEASE`), n u64 lease ids and no rows.
/// The legacy rows are already in place: this writes the table in front of them and hands the buffer
/// over, without copying the rows.
pub fn payload(starts: &[u32], e: Encoded) -> Vec<u8> {
    assert_eq!(starts.len(), e.rows.len(), "one span per image");
    if !e.leases.is_empty() {
        assert_eq!(e.leases.len(), starts.len(), "one lease per image");
        assert_eq!(e.hashes.len(), starts.len(), "one hash per image");
        let mut v = Vec::with_capacity(span_table_len(starts.len()) + 8 * starts.len());
        v.extend_from_slice(&(starts.len() as u32).to_le_bytes());
        for i in 0..starts.len() {
            v.extend_from_slice(&starts[i].to_le_bytes());
            v.extend_from_slice(&e.rows[i].to_le_bytes());
            v.extend_from_slice(&e.hashes[i].to_le_bytes());
        }
        for lease in &e.leases {
            v.extend_from_slice(&lease.to_le_bytes());
        }
        return v;
    }
    let mut v = e.data;
    let table = &mut v[..span_table_len(starts.len())];
    table[..4].copy_from_slice(&(starts.len() as u32).to_le_bytes());
    for i in 0..starts.len() {
        let at = 4 + 16 * i;
        table[at..at + 4].copy_from_slice(&starts[i].to_le_bytes());
        table[at + 4..at + 8].copy_from_slice(&e.rows[i].to_le_bytes());
        table[at + 8..at + 16].copy_from_slice(&e.hashes[i].to_le_bytes());
    }
    v
}

/// The encoder's request, serialised from the image records in place.
#[derive(serde::Serialize)]
struct EncodeRequest<'a> {
    images: &'a [Value],
    max_rows: usize,
}

impl EncodeRequest<'_> {
    /// The request's JSON in a buffer of exactly its size: measured first, so that megabytes of inline
    /// images are not also held in the slack of a buffer grown by doubling.
    fn to_bytes(&self) -> Result<Vec<u8>, String> {
        struct Count(usize);
        impl std::io::Write for Count {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0 += b.len();
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut n = Count(0);
        serde_json::to_writer(&mut n, self).map_err(|e| e.to_string())?;
        let mut v = Vec::with_capacity(n.0);
        serde_json::to_writer(&mut v, self).map_err(|e| e.to_string())?;
        Ok(v)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn expands_placeholders() {
        let (ids, st) = expand(&[0, 5, IMAGE_TOKEN_ID, 6, IMAGE_TOKEN_ID], &[3, 4]).unwrap();
        assert_eq!(ids.len(), 3 + 3 + 4);
        assert_eq!(st, vec![2, 6]);
        assert!(ids[2..5].iter().all(|&t| t == IMAGE_TOKEN_ID) && ids[5] == 6);
        assert!(expand(&[IMAGE_TOKEN_ID], &[3, 3]).is_err());
    }

    /// A stand-in for tools/vision/vision_encoder.py: answers one request with `reply`, then the rows
    /// of its images (zeros) when `send_rows`; otherwise it sends nothing more and keeps the connection
    /// open. Returns its address and, when it is done, the request it was sent.
    pub(crate) async fn fake_encoder(reply: Value, send_rows: bool) -> (String, tokio::task::JoinHandle<Value>) {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let h = tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut n4 = [0u8; 4];
            s.read_exact(&mut n4).await.unwrap();
            let mut body = vec![0u8; u32::from_le_bytes(n4) as usize];
            s.read_exact(&mut body).await.unwrap();
            let hdr = reply.to_string().into_bytes();
            s.write_all(&(hdr.len() as u32).to_le_bytes()).await.unwrap();
            s.write_all(&hdr).await.unwrap();
            if send_rows {
                let rows: u64 = reply["images"].as_array().map_or(0, |a| a.iter().map(|i| i["rows"].as_u64().unwrap()).sum());
                let n = rows as usize * IMAGE_DIM * 2;
                s.write_all(&(n as u64).to_le_bytes()).await.unwrap();
                let _ = s.write_all(&row_bytes(n)).await;
            } else {
                // the client must answer from the header alone: nothing else ever comes
                let _ = s.read(&mut [0u8; 1]).await;
            }
            serde_json::from_slice(&body).unwrap()
        });
        (addr, h)
    }

    /// What the stand-in encoder sends as rows: a pattern, so that a test sees where each byte lands.
    fn row_bytes(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i % 251) as u8).collect()
    }

    #[tokio::test]
    async fn rows_land_in_the_submit_part_without_a_copy() {
        let rows = [3u32, 5, 4];
        let (addr, _enc) = fake_encoder(reply_with_rows(&rows), true).await;
        let e = encode(&addr, &records(3), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        let n = 12 * IMAGE_DIM * 2;
        assert_eq!(e.data.len(), 4 + 16 * 3 + n, "room for the span table, then the rows");
        let (at, hashes) = (e.data.as_ptr(), e.hashes.clone());
        let part = payload(&[7, 20, 40], e);
        assert_eq!(part.as_ptr(), at, "the same buffer: the rows are not copied");
        // the layout the engine reads (docs/protocol.md): u32 n, {u32 start, u32 rows, u64 hash} each, the rows
        let mut want = 3u32.to_le_bytes().to_vec();
        for (i, (start, r)) in [7u32, 20, 40].iter().zip(rows).enumerate() {
            want.extend_from_slice(&start.to_le_bytes());
            want.extend_from_slice(&r.to_le_bytes());
            want.extend_from_slice(&hashes[i].to_le_bytes());
        }
        want.extend_from_slice(&row_bytes(n));
        assert!(part == want, "span table and rows as before");
        // and the request the encoder gets is the same JSON as before, plus the cap
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        let recs = vec![json!({"url": "data:image/png;base64,QUJD", "detail": "high"})];
        encode(&addr, &recs, T, 123).await.unwrap();
        assert_eq!(enc.await.unwrap(), json!({"images": recs, "max_rows": 123}));
        let bytes = EncodeRequest { images: &recs, max_rows: 123 }.to_bytes().unwrap();
        assert_eq!(bytes, json!({"images": recs, "max_rows": 123}).to_string().into_bytes());
        assert_eq!(bytes.capacity(), bytes.len(), "sized once");
    }

    pub(crate) fn reply_with_rows(rows: &[u32]) -> Value {
        json!({"ok": true, "images": rows.iter().enumerate().map(|(i, r)| json!({"rows": r, "hash": i})).collect::<Vec<_>>()})
    }

    fn records(n: usize) -> Vec<Value> {
        vec![json!({"url": "data:image/png;base64,AAAA"}); n]
    }

    const T: Duration = Duration::from_secs(20);

    #[test]
    fn rows_in_flight() {
        assert_eq!(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, 80_000);
        // the estimate before the encoder answers: 1100 a picture, at most the request cap
        assert_eq!(rows_estimate(1, DEFAULT_MAX_IMAGE_ROWS), 1100);
        assert_eq!(rows_estimate(36, DEFAULT_MAX_IMAGE_ROWS), 39_600);
        assert_eq!(rows_estimate(37, DEFAULT_MAX_IMAGE_ROWS), 40_000);
        assert_eq!(rows_estimate(100, usize::MAX), MAX_TOTAL_IMAGE_ROWS);
        let b = RowsInFlight::new(10);
        let x = b.reserve(6).unwrap();
        assert_eq!(b.reserve(5).unwrap_err(), 6, "5 more do not fit: told what is in flight, and nothing is taken");
        let y = b.reserve(4).unwrap();
        assert_eq!((b.in_flight(), b.reserve(1).is_err()), (10, true));
        x.shrink_to(2);
        assert_eq!((x.rows(), b.in_flight()), (2, 6));
        x.shrink_to(9); // never grows
        assert_eq!((x.rows(), b.in_flight()), (2, 6));
        drop(y);
        assert_eq!(b.in_flight(), 2);
        drop(x);
        assert_eq!(b.in_flight(), 0);
        assert!(b.reserve(11).is_err() && b.reserve(10).is_ok());
        // from many threads at once the limit holds and everything comes back
        let b = RowsInFlight::new(1000);
        let over = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let (b, over) = (b.clone(), over.clone());
                std::thread::spawn(move || {
                    for i in 0..20_000 {
                        if let Ok(h) = b.reserve(300 + i % 7) {
                            if b.in_flight() > 1000 {
                                over.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            h.shrink_to(100);
                        }
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|t| t.join().unwrap());
        assert!(!over.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(b.in_flight(), 0);
    }

    #[tokio::test]
    async fn hundred_small_images_pass() {
        // 100 images of 383 rows (a 768 x 768 picture) are 38,300 rows: under the default cap
        let rows = vec![383u32; 100];
        assert!(rows.iter().sum::<u32>() as usize <= DEFAULT_MAX_IMAGE_ROWS);
        let (h, _) = spans(&reply_with_rows(&rows), 100, DEFAULT_MAX_IMAGE_ROWS).unwrap();
        assert_eq!(h, rows);
        // and end to end with the stand-in encoder (short spans, so the test moves 3 MB rather than 392)
        let (addr, enc) = fake_encoder(reply_with_rows(&[3; 100]), true).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap();
        assert_eq!((e.rows.len(), e.data.len()), (100, 4 + 16 * 100 + 300 * IMAGE_DIM * 2));
        let sent = enc.await.unwrap();
        assert_eq!(sent["max_rows"], DEFAULT_MAX_IMAGE_ROWS, "the encoder is told the cap");
        assert_eq!(sent["images"].as_array().unwrap().len(), 100);
    }

    #[tokio::test]
    async fn rows_over_the_cap_are_refused_before_any_row_is_read() {
        // 41 full-size images (994 rows each) are 40,754 rows: over the default cap of 40,000
        let (addr, _enc) = fake_encoder(reply_with_rows(&[994; 41]), false).await;
        let t0 = Instant::now();
        let e = encode(&addr, &records(41), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 40000 image tokens per request (--max-image-rows); the images and video frames of this request take 40754");
        assert!(is_request_error(&e), "answered 400, not 503");
        assert!(t0.elapsed() < Duration::from_secs(5), "refused from the reply's header, without waiting for rows");
        // 40 of them are exactly 39,760: allowed
        assert!(spans(&reply_with_rows(&[994; 40]), 40, DEFAULT_MAX_IMAGE_ROWS).is_ok());
    }

    #[tokio::test]
    async fn the_cap_is_a_setting() {
        // exactly at the cap passes, one row over does not
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 12).is_ok());
        assert!(spans(&reply_with_rows(&[3, 4, 5]), 3, 11).unwrap_err().starts_with("at most 11 image tokens"));
        // raised, 100 full-size images fit; the engine's frame limit is the ceiling whatever is asked
        assert!(spans(&reply_with_rows(&[994; 100]), 100, MAX_TOTAL_IMAGE_ROWS).is_ok());
        let (addr, enc) = fake_encoder(reply_with_rows(&[3]), true).await;
        encode(&addr, &records(1), T, usize::MAX).await.unwrap();
        assert_eq!(enc.await.unwrap()["max_rows"], MAX_TOTAL_IMAGE_ROWS);
        assert!(MAX_TOTAL_IMAGE_ROWS * IMAGE_DIM * 2 + (8 << 20) <= crate::protocol::MAX_FRAME);
    }

    #[tokio::test]
    async fn errors_are_sorted_into_the_requests_and_the_encoders() {
        // an encoder that knows the cap stops early and says so: the request's fault
        let stop = json!({"ok": false, "code": "too_many_rows", "error": "at most 40000 image tokens per request; the first 41 of 100 images already take 40754"});
        let (addr, _enc) = fake_encoder(stop, false).await;
        let e = encode(&addr, &records(100), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("at most 40000 image tokens") && is_request_error(&e), "{e}");
        // an unreadable image: the request's fault, as before
        let (addr, _enc) = fake_encoder(json!({"ok": false, "error": "cannot identify image file"}), false).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "cannot read the image: cannot identify image file");
        assert!(is_request_error(&e));
        // more than 100 images never reaches the encoder
        let e = encode("127.0.0.1:1", &records(101), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert_eq!(e, "at most 100 images per request");
        // a broken or absent encoder is not the request's fault
        let (addr, _enc) = fake_encoder(reply_with_rows(&[3, 3]), true).await;
        let e = encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(!is_request_error(&e), "{e}");
        let (addr, _enc) = fake_encoder(reply_with_rows(&[2000]), true).await;
        assert!(!is_request_error(&encode(&addr, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err()));
        let gone = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap().local_addr().unwrap().to_string();
        let e = encode(&gone, &records(1), T, DEFAULT_MAX_IMAGE_ROWS).await.unwrap_err();
        assert!(e.starts_with("the image encoder is not reachable") && !is_request_error(&e), "{e}");
    }

    #[test]
    fn row_fingerprints_hash_each_images_actual_rows() {
        let rows = vec![3u32, 2u32];
        let table = span_table_len(rows.len());
        let mut data = vec![0u8; table + 5 * IMAGE_DIM * 2];
        data[table] = 1; // image 0, first byte
        data[table + 3 * IMAGE_DIM * 2] = 2; // image 1, first byte
        let e = Encoded {
            rows: rows.clone(),
            hashes: vec![11, 12],
            data,
            leases: Vec::new(),
            fingerprints: None,
            ms: 0.0,
        };
        let f = row_fingerprints(&e);
        assert_eq!(f.len(), 2);
        assert_ne!(f[0], f[1]);
        // The encoder's optional 64-bit hashes are not part of the fingerprint.
        let mut e2 = e.clone();
        e2.hashes = vec![0, 0];
        assert_eq!(row_fingerprints(&e2), f);
        // A byte change in image 1's rows changes only image 1's fingerprint.
        let mut e3 = e.clone();
        e3.data[table + 3 * IMAGE_DIM * 2] ^= 1;
        let f3 = row_fingerprints(&e3);
        assert_eq!(f3[0], f[0]);
        assert_ne!(f3[1], f[1]);
        // The span table is not part of any row fingerprint either.
        let mut e4 = e.clone();
        e4.data[0] = 0xff;
        assert_eq!(row_fingerprints(&e4), f);
    }

    #[test]
    fn row_fingerprints_prefer_engine_digests_of_leased_rows() {
        let d0 = [0x11; 32];
        let d1 = [0x22; 32];
        let mut e = Encoded {
            rows: vec![3, 2],
            hashes: vec![0, 0],
            data: Vec::new(),
            leases: vec![17, 18],
            fingerprints: Some(vec![d0, d1]),
            ms: 0.0,
        };
        assert_eq!(row_fingerprints(&e), vec![d0, d1], "engine digests are returned verbatim");
        // When fingerprints are supplied they win over any legacy data buffer.
        e.data = vec![0xaa; 64];
        assert_eq!(row_fingerprints(&e), vec![d0, d1]);
    }

    #[test]
    fn image_urls_only_resolve_to_public_addresses() {
        for ip in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "2001:4860:4860::8888"] {
            assert!(is_public_ip(ip.parse().unwrap()), "{ip}");
        }
        for ip in [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "127.0.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "192.0.0.1",
            "192.0.2.1",
            "192.168.1.1",
            "198.18.0.1",
            "198.51.100.1",
            "203.0.113.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "fc00::1",
            "fe80::1",
            "fec0::1",
            "ff02::1",
            "2001:db8::1",
            "2001:11::1",
            "2001:20::1",
            "100::1",
            "2002:7f00:0001::1",
            "64:ff9b::7f00:1",
        ] {
            assert!(!is_public_ip(ip.parse().unwrap()), "{ip}");
        }
        assert!(is_public_ip("2002:0808:0808::1".parse().unwrap()));
        assert!(is_public_ip("64:ff9b::808:808".parse().unwrap()));
    }

    #[test]
    fn data_urls_and_records_match_the_python_loader() {
        assert_eq!(decode_data_url("data:image/png;base64,QUJD").unwrap(), b"ABC");
        assert_eq!(decode_base64(" QU\nJD ").unwrap(), b"ABC");
        assert!(decode_data_url("data:image/png,QUJD").unwrap_err().contains("Unsupported data URL encoding"));
        assert!(decode_base64("QUJ").is_err());
        // `data` wins over `url`; source.data beats source.url.
        let rec = json!({"data": "QUJD", "url": "data:image/png;base64,REVG"});
        assert_eq!(decode_image_record(&rec).unwrap(), b"ABC");
        let rec = json!({"source": {"data": "QUJD", "url": "data:image/png;base64,REVG"}});
        assert_eq!(decode_image_record(&rec).unwrap(), b"ABC");
        let rec = json!({"source": {"url": "data:image/png;base64,REVG"}});
        assert_eq!(decode_image_record(&rec).unwrap(), b"DEF");
        assert!(decode_image_record(&json!({"url": "file:///etc/passwd"})).unwrap_err().contains("data: URL or http(s)"));
    }

    #[tokio::test]
    async fn http_get_handles_fixed_and_chunked_bodies_and_the_cap() {
        async fn exchange(reply: &'static [u8]) -> Result<HttpResponse, String> {
            let (mut client, mut server) = tokio::io::duplex(4096);
            let writer = tokio::spawn(async move {
                server.write_all(reply).await.unwrap();
                let _ = server.shutdown().await;
                server
            });
            let r = http_get(&mut client, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n").await;
            writer.await.unwrap();
            r
        }
        let r = exchange(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nABC").await.unwrap();
        assert_eq!((r.status, r.body.as_slice()), (200, b"ABC".as_slice()));
        let r = exchange(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nABC\r\n2\r\nDE\r\n0\r\n\r\n").await.unwrap();
        assert_eq!(r.body, b"ABCDE");
        let r = exchange(b"HTTP/1.1 302 Found\r\nLocation: /next\r\nContent-Length: 999999999\r\n\r\n").await.unwrap();
        assert_eq!((r.status, r.location.as_deref()), (302, Some("/next")));
        let e = match exchange(b"HTTP/1.1 200 OK\r\nContent-Length: 33554433\r\n\r\n").await {
            Err(e) => e,
            Ok(_) => panic!("a body over 32 MiB must be refused"),
        };
        assert_eq!(e, "image larger than 33554432 bytes");
    }
}
