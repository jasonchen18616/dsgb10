//! A paged request owns recoverable compressed sources until DONE, not a lease per occurrence.
//! Only rank 0 knows which part of the prefix it can actually restore, including on resume.
use super::{fetch_image_record, prepared_cache_get, prepared_cache_put, span_table_len, Encoded,
            IMAGE_FETCH_TIMEOUT, MAX_IMAGE_ROWS};
use crate::history_images::HistoryImages;
use crate::protocol::{MAX_IMAGE_DESCRIPTORS, MAX_VISION_PATCHES};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

// Shared limit for all requests' transient bytes, independent of the stored-history byte budget.
// Never wait with a partial reservation: two competing requests could wait for each other.
static SOURCES: OnceLock<Arc<Semaphore>> = OnceLock::new();
const SOURCE_BYTES: usize = 512 << 20;

pub(crate) struct Source {
    bytes: Arc<Vec<u8>>,
    _permit: Option<OwnedSemaphorePermit>,
    digest: [u8; 32],
    h: u32,
    w: u32,
    rows: u32,
}

pub(crate) struct Pages {
    images: Vec<Arc<Source>>,
}

impl Pages {
    pub fn payload(&self, starts: &[u32]) -> Vec<u8> {
        let n = self.images.len();
        assert_eq!(n, starts.len());
        let mut v = Vec::with_capacity(span_table_len(n) + 40 * n);
        v.extend_from_slice(&(n as u32).to_le_bytes());
        for (start, img) in starts.iter().zip(&self.images) {
            v.extend_from_slice(&start.to_le_bytes());
            v.extend_from_slice(&img.rows.to_le_bytes());
            v.extend_from_slice(&img.digest[..8]); // informational only; never use for identity
        }
        for img in &self.images {
            v.extend_from_slice(&img.h.to_le_bytes());
            v.extend_from_slice(&img.w.to_le_bytes());
            v.extend_from_slice(&img.digest);
        }
        v
    }

    pub fn source(&self, index: u32) -> Option<Arc<Source>> {
        self.images.get(index as usize).cloned()
    }
}

impl Source {
    /// Blocking worker holds one source only. No second URL fetch, even on disk eviction.
    pub fn patches(&self) -> Result<Arc<Vec<u16>>, String> {
        let s = self;
        let (h, w, rows, patches) = match prepared_cache_get(&s.digest) {
            Some(c) => c,
            None => {
                let p = crate::vision_preproc::prepare_image(&s.bytes)
                    .map_err(|_| "cannot read image: pixel decoding or preprocessing failed".to_string())?;
                let patches = Arc::new(p.patches);
                prepared_cache_put(s.digest, p.vit_h, p.vit_w, p.rows, patches.clone());
                (p.vit_h, p.vit_w, p.rows, patches)
            }
        };
        if (h, w, rows) != (s.h, s.w, s.rows) || patches.len() != h as usize * w as usize * 588 {
            return Err("cannot read image: descriptor does not match decoded pixels".into());
        }
        Ok(patches)
    }
}

pub(crate) async fn describe(records: &[Value], history: &HistoryImages, epoch: u64, ctx: usize,
                             timeout: Duration) -> Result<(Encoded, Arc<Pages>), String> {
    if records.is_empty() || records.len() > MAX_IMAGE_DESCRIPTORS {
        return Err(format!("at most {MAX_IMAGE_DESCRIPTORS} image descriptors per request"));
    }
    let start = Instant::now();
    let fut = async {
        let mut unique: HashMap<[u8; 32], Arc<Source>> = HashMap::new();
        let mut images = Vec::with_capacity(records.len());
        let mut rows = Vec::with_capacity(records.len());
        let mut marks = Vec::with_capacity(records.len());
        let mut total = 0usize;
        for (i, record) in records.iter().enumerate() {
            if i % 32 == 31 { tokio::task::yield_now().await; }
            let (digest, bytes, stored) = match history.resolve_hashed(record)? {
                Some((digest, bytes)) => (digest, bytes, true),
                None => {
                    let raw = tokio::time::timeout(IMAGE_FETCH_TIMEOUT, fetch_image_record(record)).await
                        .map_err(|_| "cannot read the image: the image fetch timed out".to_string())?
                        .map_err(|e| format!("cannot read the image: {e}"))?;
                    (Sha256::digest(&raw).into(), Arc::new(raw), false)
                }
            };
            let img = if let Some(img) = unique.get(&digest) {
                img.clone()
            } else {
                let permit = if stored { None } else {
                    let budget = SOURCES.get_or_init(|| Arc::new(Semaphore::new(SOURCE_BYTES)));
                    Some(budget.clone().try_acquire_many_owned(bytes.capacity().try_into().unwrap_or(u32::MAX))
                        .map_err(|_| "native vision source store is busy".to_string())?)
                };
                let (h, w, rows) = crate::vision_preproc::image_grid(&bytes)
                    .map_err(|e| format!("cannot read image {}: {e}", i + 1))?;
                if !(3..=MAX_IMAGE_ROWS).contains(&(rows as usize))
                    || !(1..=MAX_VISION_PATCHES).contains(&(h as usize * w as usize)) {
                    return Err("cannot read image: invalid grid".into());
                }
                let img = Arc::new(Source { bytes, _permit: permit, digest, h, w, rows });
                unique.insert(digest, img.clone());
                img
            };
            total += img.rows as usize;
            if total >= ctx {
                return Err(format!("cannot read image history: image tokens alone reach the {ctx} token context window"));
            }
            // A stricter identity than comparing output tensors: different encodings of the same
            // pixels may miss, but cannot alias. Never reuse across reconnects or legacy marks.
            let mut hash = Sha256::new();
            hash.update(b"dsfront-source-v1\0");
            hash.update(epoch.to_le_bytes());
            hash.update(digest);
            hash.update(img.h.to_le_bytes());
            hash.update(img.w.to_le_bytes());
            marks.push(hash.finalize().into());
            rows.push(img.rows);
            images.push(img);
        }
        let enc = Encoded { rows, hashes: Vec::new(), leases: Vec::new(), data: Vec::new(),
            fingerprints: Some(marks), ms: start.elapsed().as_secs_f64() * 1e3 };
        Ok((enc, Arc::new(Pages { images })))
    };
    tokio::time::timeout(timeout, fut).await.map_err(|_| "image metadata timed out".to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn image(color: u8) -> Value {
        let mut buf = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_pixel(72, 60, image::Rgb([color, 0, 0]))
            .write_to(&mut buf, image::ImageFormat::Png).unwrap();
        serde_json::json!({"data":base64::engine::general_purpose::STANDARD.encode(buf.get_ref())})
    }

    #[tokio::test]
    async fn thousand_images_are_references_not_leases_and_change_attribution_is_exact() {
        let mut records = vec![image(0); 1000];
        let t = Duration::from_secs(10);
        let hist = HistoryImages::default();
        let (e, p) = describe(&records, &hist, 1, 1 << 20, t).await.unwrap();
        assert_eq!(e.rows.len(), 1000);
        assert!(e.rows.iter().sum::<u32>() > 110000 && e.leases.is_empty());
        assert!(Arc::ptr_eq(&p.images[0], &p.images[999]));
        assert_eq!(p.payload(&[0; 1000]).len(), 4 + 56 * 1000);
        assert!(p.source(1000).is_none());
        assert!(Arc::ptr_eq(&p.source(0).unwrap().patches().unwrap(), &p.source(999).unwrap().patches().unwrap()));
        records[1] = image(255);
        let (other, _) = describe(&records[..2], &hist, 1, 1 << 20, t).await.unwrap();
        let (reconnect, _) = describe(&records[..1], &hist, 2, 1 << 20, t).await.unwrap();
        let old = e.fingerprints.unwrap();
        let new = other.fingerprints.unwrap();
        assert_eq!(old[0], new[0]);
        assert_ne!(old[1], new[1]);
        assert_ne!(old[0], reconnect.fingerprints.unwrap()[0]);
        assert!(describe(&records, &hist, 1, 1024, t).await.is_err());
    }
}
