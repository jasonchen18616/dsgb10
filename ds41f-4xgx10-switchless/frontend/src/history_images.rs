//! Inline images in Responses history. The store indexes *bytes* weakly for deduplication;
//! only a selected history (or a request using it) owns the bytes and can resolve its URLs.

use crate::server::ApiError;
use axum::http::StatusCode;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

const PREFIX: &str = "ds-internal:";
const DEFAULT_BYTES: usize = 512 << 20;
const MAX_SOURCES: usize = 65_536; // also bound index metadata for very small images

fn reserved(url: &str) -> bool {
    url.trim_start()
        .get(..PREFIX.len())
        .is_some_and(|s| s.eq_ignore_ascii_case(PREFIX))
}

type HashedImage = ([u8; 32], Arc<Vec<u8>>);
type Sources = HashMap<Arc<str>, HashedImage>;

/// A delta in the store, or a flat lookup for one prepared request. Not a global URL registry.
#[derive(Clone, Default)]
pub struct HistoryImages(Arc<Sources>);

impl std::fmt::Debug for HistoryImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistoryImages")
            .field("count", &self.0.len())
            .finish()
    }
}

impl HistoryImages {
    pub fn resolve(&self, record: &Value) -> Result<Option<Arc<Vec<u8>>>, String> {
        Ok(self.resolve_hashed(record)?.map(|(_, bytes)| bytes))
    }

    pub fn resolve_hashed(&self, record: &Value) -> Result<Option<HashedImage>, String> {
        let Some(url) = record
            .get("url")
            .and_then(Value::as_str)
            .filter(|u| reserved(u))
        else {
            return Ok(None);
        };
        self.0
            .get(url)
            .cloned()
            .map(Some)
            .ok_or_else(|| "cannot read image: invalid internal history reference".into())
    }

    pub(crate) fn extend(&mut self, delta: &Self) {
        if delta.0.is_empty() {
            return;
        }
        if self.0.is_empty() {
            *self = delta.clone();
        } else {
            Arc::make_mut(&mut self.0).extend(delta.0.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
    }

    /// Visit only new wire image parts, never the trusted prefix or arbitrary tool arguments,
    /// schemas or text. Stateless inputs still reject reserved URLs, but otherwise move unchanged.
    pub(crate) fn compact(items: &mut [Value], pool: Option<&ImagePool>, excess: usize) -> Result<Self, ApiError> {
        let mut images = Self::default();
        let mut saved = 0;
        let pool = pool.or_else(|| (excess > 0).then(transient_pool));
        for item in items {
            let field = match item.get("type").and_then(Value::as_str) {
                Some("function_call_output" | "custom_tool_call_output") => "output",
                Some("message") | None => "content",
                _ => continue,
            };
            let Some(parts) = item.get_mut(field).and_then(Value::as_array_mut) else {
                continue;
            };
            for part in parts {
                if !matches!(
                    part.get("type").and_then(Value::as_str),
                    Some("input_image" | "image_url")
                ) {
                    continue;
                }
                let url = match part.get_mut("image_url") {
                    Some(Value::String(url)) => url,
                    Some(Value::Object(obj)) => match obj.get_mut("url") {
                        Some(Value::String(url)) => url,
                        _ => continue,
                    },
                    _ => continue,
                };
                if reserved(url) {
                    return Err(ApiError::bad_request(
                        "internal image URLs are not allowed in input",
                    ));
                }
                if let Some(pool) = pool.filter(|_| url.starts_with("data:")) {
                    let (id, image) = pool.intern(url)?;
                    saved += url.len().saturating_sub(id.len());
                    *url = id.to_string(); // release the original base64 allocation
                    Arc::make_mut(&mut images.0).insert(id, image);
                }
            }
        }
        check_compacted(saved, excess)?;
        Ok(images)
    }

    // Over the ordinary body limit, compact before any chat or Anthropic message clones. Only
    // recognized inline images count toward the extension. Never interpret arbitrary JSON strings.
    pub(crate) fn compact_messages(req: &mut Value, anthropic: bool, excess: usize) -> Result<Self, ApiError> {
        fn visit(content: &mut Value, anthropic: bool, images: &mut HistoryImages, saved: &mut usize) -> Result<(), ApiError> {
            let Some(parts) = content.as_array_mut() else { return Ok(()) };
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str);
                if kind == Some("tool_result") {
                    if let Some(c) = part.get_mut("content") { visit(c, anthropic, images, saved)?; }
                } else if anthropic && kind == Some("image") {
                    let Some(source) = part.get_mut("source") else { continue };
                    if source["type"] != "base64" || !source["media_type"].is_string() { continue; }
                    let Some(data) = source["data"].as_str() else { continue };
                    let (id, image) = transient_pool().intern_bytes(crate::vision::inline_base64(data).map_err(ApiError::bad_request)?)?;
                    *saved += data.len().saturating_sub(id.len());
                    *source = serde_json::json!({"type":"url", "url":id.as_ref()});
                    Arc::make_mut(&mut images.0).insert(id, image);
                } else if !anthropic && kind == Some("image_url") {
                    let Some(value) = part.get_mut("image_url") else { continue };
                    let url = if value.is_string() { value } else if let Some(url) = value.get_mut("url") { url } else { continue };
                    let Some(data) = url.as_str().filter(|s| s.starts_with("data:")) else { continue };
                    let (id, image) = transient_pool().intern(data)?;
                    *saved += data.len().saturating_sub(id.len());
                    *url = Value::String(id.to_string());
                    Arc::make_mut(&mut images.0).insert(id, image);
                }
            }
            Ok(())
        }
        let mut images = Self::default();
        let mut saved = 0;
        if excess > 0 {
            if let Some(messages) = req.get_mut("messages").and_then(Value::as_array_mut) {
                for msg in messages {
                    if let Some(c) = msg.get_mut("content") { visit(c, anthropic, &mut images, &mut saved)?; }
                }
            }
            check_compacted(saved, excess)?;
        }
        Ok(images)
    }
}

fn check_compacted(saved: usize, excess: usize) -> Result<(), ApiError> {
    if saved < excess {
        return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "request_too_large",
            "only inline images may exceed the ordinary body limit"));
    }
    Ok(())
}

// Not the Responses store. Stateless payloads remain usable if the history quota is full.
fn transient_pool() -> &'static ImagePool {
    static POOL: std::sync::OnceLock<ImagePool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| ImagePool { index: Mutex::default(), limit: DEFAULT_BYTES })
}

struct Source {
    id: Arc<str>,
    bytes: Weak<Vec<u8>>,
    charge: usize,
}

#[derive(Default)]
struct Index {
    by_hash: HashMap<[u8; 32], Source>,
    bytes: usize,
}

pub(crate) struct ImagePool {
    index: Mutex<Index>,
    limit: usize,
}

impl Default for ImagePool {
    fn default() -> Self {
        let limit = std::env::var("DSGB10_HISTORY_IMAGE_MIB")
            .ok()
            .and_then(|x| x.parse::<usize>().ok())
            .and_then(|x| x.checked_mul(1 << 20))
            .unwrap_or(DEFAULT_BYTES);
        Self {
            index: Mutex::default(),
            limit,
        }
    }
}

impl ImagePool {
    fn intern(&self, url: &str) -> Result<(Arc<str>, HashedImage), ApiError> {
        // Never hold the store or dedup lock over decoding or hashing.
        let raw = crate::vision::inline_bytes(url).map_err(ApiError::bad_request)?;
        self.intern_bytes(raw)
    }

    fn intern_bytes(&self, raw: Vec<u8>) -> Result<(Arc<str>, HashedImage), ApiError> {
        let digest: [u8; 32] = Sha256::digest(&raw).into();
        let charge = raw.capacity().max(1);
        let mut index = self.index.lock().unwrap();
        if let Some(source) = index.by_hash.get(&digest) {
            if let Some(bytes) = source.bytes.upgrade() {
                return Ok((source.id.clone(), (digest, bytes)));
            }
            let stale = index.by_hash.remove(&digest).unwrap();
            index.bytes -= stale.charge;
        }
        let full = |idx: &Index| {
            charge > self.limit.saturating_sub(idx.bytes) || idx.by_hash.len() >= MAX_SOURCES
        };
        if full(&index) {
            // Weak entries retain no payload. Sweep lazily rather than scanning the whole index
            // per image. A live request still counts even after its response has been evicted.
            index.by_hash.retain(|_, s| s.bytes.strong_count() != 0);
            index.bytes = index.by_hash.values().map(|s| s.charge).sum();
            if full(&index) {
                return Err(ApiError::new(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request_too_large",
                    "stored image capacity exceeded; retry later or use store=false",
                ));
            }
        }
        let nonce = crate::responses::os_random_hex(32).map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("could not allocate image id: {e}"),
            )
        })?;
        let id: Arc<str> = format!("{PREFIX}{nonce}").into();
        let bytes = Arc::new(raw);
        index.by_hash.insert(
            digest,
            Source {
                id: id.clone(),
                bytes: Arc::downgrade(&bytes),
                charge,
            },
        );
        index.bytes += charge;
        Ok((id, (digest, bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_upload_allowance_is_for_image_data_only() {
        let data = "QUJD".repeat(100);
        let url = format!("data:image/png;base64,{data}");
        let mut incoming = vec![serde_json::json!({"role":"user","content":[{"type":"input_image","image_url":url}]})];
        let images = HistoryImages::compact(&mut incoming, None, 350).unwrap();
        let id = &incoming[0]["content"][0]["image_url"];
        assert_eq!(images.resolve(&serde_json::json!({"url":id})).unwrap().unwrap().len(), 300);
        let mut text = serde_json::json!({"messages":[{"role":"user", "content":data}]});
        assert_eq!(HistoryImages::compact_messages(&mut text, false, 1).unwrap_err().status, 413);
        let mut chat = serde_json::json!({"messages":[{"role":"tool", "content":[{"type":"image_url","image_url":{"url":url}}]}]});
        let images = HistoryImages::compact_messages(&mut chat, false, 350).unwrap();
        let rec = &chat["messages"][0]["content"][0]["image_url"];
        assert_eq!(images.resolve(rec).unwrap().unwrap().len(), 300);
        let mut anthropic = serde_json::json!({"messages":[{"role":"user", "content":[{"type":"tool_result", "content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":data}}]}]}]});
        let images = HistoryImages::compact_messages(&mut anthropic, true, 350).unwrap();
        let rec = &anthropic["messages"][0]["content"][0]["content"][0]["source"];
        assert_eq!(images.resolve(rec).unwrap().unwrap().len(), 300);
    }
    use serde_json::json;

    #[test]
    fn dedup_budget_counts_live_bytes_and_reclaims_expired_sources() {
        let pool = ImagePool {
            index: Mutex::default(),
            limit: 3,
        };
        let (id, (hash, a)) = pool.intern("data:image/png;base64,QUJD").unwrap();
        let (same_id, (_, b)) = pool.intern("data:image/jpeg;base64,QUJD").unwrap();
        assert_eq!(id, same_id);
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(hash, <[u8; 32]>::from(Sha256::digest(b"ABC")));
        drop(a);
        let err = pool.intern("data:image/png;base64,REVG").unwrap_err();
        assert_eq!(err.status, StatusCode::PAYLOAD_TOO_LARGE);
        drop(b);
        let (_, (_, c)) = pool.intern("data:image/png;base64,REVG").unwrap();
        assert_eq!(c.as_slice(), b"DEF");
        assert_eq!(pool.index.lock().unwrap().by_hash.len(), 1);
    }

    #[test]
    fn refs_are_opaque_store_local_and_never_resolved_as_remote_urls() {
        let make = || {
            let mut input = [json!({"role":"user", "content":[
                {"type":"input_image", "image_url":"data:image/png;base64,QUJD"}
            ]})];
            let images = HistoryImages::compact(&mut input, Some(&ImagePool::default()), 0).unwrap();
            let record = json!({"url":input[0]["content"][0]["image_url"]});
            (images, record)
        };
        let (images, record) = make();
        let (other, other_record) = make();
        assert_ne!(record, other_record);
        assert!(other.resolve(&record).is_err());
        assert!(images.resolve(&json!({"url":"ds-internal:bogus"})).is_err());
        assert!(images
            .resolve(&json!({"url":"data:image/png;base64,QUJD"}))
            .unwrap()
            .is_none());
        let (hash, raw) = images.resolve_hashed(&record).unwrap().unwrap();
        assert_eq!(hash, <[u8; 32]>::from(Sha256::digest(raw.as_slice())));
        assert_eq!(format!("{images:?}"), "HistoryImages { count: 1 }");
        assert!(Arc::ptr_eq(&images.0, &images.clone().0));
    }
}
