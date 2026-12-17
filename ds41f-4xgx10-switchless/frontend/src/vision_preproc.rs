//! CPU-only, pure-Rust image preprocessing for the vision tower.
//!
//! This mirrors the reference pipeline in `ref/inference/image_processor.py` (called by
//! `tools/vision/vision_encoder.py`):
//!
//! 1. decode the bytes, apply EXIF orientation losslessly, and convert to RGB;
//! 2. enforce `vision_min_pixels` (295,936 = 544^2 for the current checkpoint), round the
//!    dimensions up to whole 14-pixel patches, then shrink them with `solve_resize_ratio` if
//!    the LLM token grid would exceed `vision_max_n_token` (1024);
//! 3. `ImageOps.pad(..., color=(127, 127, 127))` with Pillow's BICUBIC filter (or a direct
//!    resize when a non-null `vision_max_wh_ratio` applies), including Pillow's Python
//!    `round()` (ties-to-even) for the contain target and the integer pad offset;
//! 4. normalize each RGB byte as float32 `((x / 255 - 0.5) / 0.5)`, convert to bfloat16
//!    with round-to-nearest-even, and lay the patches out as
//!    `[n_vit_h, n_vit_w, 3, 14, 14]` flattened to `[N, 3*14*14]`.
//!
//! The resampler is a port of Pillow 10.4.0 `src/libImaging/Resample.c`: keys cubic with
//! `a = -0.5`, a support radius scaled by `max(in/out, 1)`, weights normalized in `double`,
//! quantized to 22 fractional bits, and horizontal-then-vertical separable passes where the
//! horizontal pass rounds to 8 bits before the vertical pass. The Pillow contain/pad sizing
//! rules are in `src/PIL/ImageOps.py`.
//!
//! Decoding is intentionally done by the `image` crate. PNG (including palette, alpha and
//! 16-bit variants), GIF, BMP and the tested lossless/lossy WebP inputs decode identically to
//! Pillow; JPEG uses `zune-jpeg`, which is not libjpeg-turbo, so JPEG decoder output can differ
//! by a few LSBs before resampling. [`prepare_rgb`] is the replacement seam: a caller that needs
//! bit-exact JPEG decoding can supply oriented RGB8 from libjpeg-turbo and reuse all sizing,
//! BICUBIC and bf16 code unchanged.
//!
//! Only this file needs `mod vision_preproc;` (or `pub mod vision_preproc;`) in `lib.rs`.

use std::io::Cursor;

use image::{metadata::Orientation, DynamicImage, ImageDecoder, ImageReader};

/// The values the current checkpoint puts in `ref/inference/config.json`.
pub const DEFAULT_PATCH_SIZE: u32 = 14;
pub const DEFAULT_DOWNSAMPLE_RATIO: u32 = 3;
pub const DEFAULT_MAX_N_TOKEN: u64 = 1024;
pub const DEFAULT_MIN_PIXELS: u64 = 295_936; // 544 * 544
pub const PAD_COLOR: [u8; 3] = [127, 127, 127];

/// Pillow's hard decompression-bomb limit for the encoder: it sets
/// `Image.MAX_IMAGE_PIXELS = 40_000_000`, and Pillow raises above `2 * MAX_IMAGE_PIXELS`.
/// Up to this many pixels the reference succeeds (with a warning above 40M), so do we.
pub const MAX_IMAGE_PIXELS: u64 = 2 * 40_000_000;

/// Configuration for [`prepare_image_with_config`]. [`DEFAULT_CONFIG`] reproduces the current
/// `ref/inference/config.json` (`vision_max_wh_ratio` is `null`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub patch_size: u32,
    pub downsample_ratio: u32,
    pub max_n_token: u64,
    pub min_pixels: u64,
    /// `None` is the config's `null`; `Some(r)` enables `plan_image_grid`'s width clamp and
    /// `load_image`'s direct-resize branch.
    pub max_wh_ratio: Option<f64>,
    pub pad_color: [u8; 3],
}

pub const DEFAULT_CONFIG: Config = Config {
    patch_size: DEFAULT_PATCH_SIZE,
    downsample_ratio: DEFAULT_DOWNSAMPLE_RATIO,
    max_n_token: DEFAULT_MAX_N_TOKEN,
    min_pixels: DEFAULT_MIN_PIXELS,
    max_wh_ratio: None,
    pad_color: PAD_COLOR,
};

impl Default for Config {
    fn default() -> Self {
        DEFAULT_CONFIG
    }
}

/// Result of preprocessing one image.
///
/// * `vit_h` / `vit_w` are the ViT patch-grid dimensions (`best_height / patch_size`,
///   `best_width / patch_size`), as in the reference's `n_vit_h` / `n_vit_w`.
/// * `llm_h` / `llm_w` are the aligner's 3x3-downsampled token-grid dimensions.
/// * `width` / `height` are the padded RGB image's pixel dimensions (`vit_w * patch_size`,
///   `vit_h * patch_size`).
/// * `rows` is the number of LLM span rows (`llm_h * (llm_w + 1) + 2`), i.e. the reference's
///   `image_token_types(...).numel()`, not the ViT patch count. The patch count is
///   `vit_h * vit_w` ([`Prepared::patch_count`]).
/// * `patches` contains `vit_h * vit_w * 3 * patch_size * patch_size` bfloat16 bit patterns
///   in row-major `[n_vit_h, n_vit_w, channel, kh, kw]` order. For the default 14-pixel patch
///   that is `N * 588` little-endian-neutral `u16` values (the bits; not yet byte-swapped).
/// * `rgb` is the padded/resized RGB8 image, row-major, `width * height * 3` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    pub vit_h: u32,
    pub vit_w: u32,
    pub llm_h: u32,
    pub llm_w: u32,
    pub width: u32,
    pub height: u32,
    pub rows: u32,
    pub patches: Vec<u16>,
    pub rgb: Vec<u8>,
}

impl Prepared {
    /// Number of ViT patches (`vit_h * vit_w`), i.e. the first dimension of the patch tensor.
    #[inline]
    pub fn patch_count(&self) -> usize {
        self.vit_h as usize * self.vit_w as usize
    }
}

/// Preprocess one encoded image (PNG, JPEG, GIF, WebP or BMP) with the current checkpoint
/// configuration. Errors start with `cannot read image:` so the server can classify them as
/// request errors.
pub fn prepare_image(bytes: &[u8]) -> Result<Prepared, String> {
    prepare_image_with_config(bytes, &DEFAULT_CONFIG)
}

/// Same as [`prepare_image`], with explicit configuration (useful for tests and for a
/// future model config with another `vision_*` setting).
pub fn prepare_image_with_config(bytes: &[u8], cfg: &Config) -> Result<Prepared, String> {
    validate_config(cfg)?;
    let source = decode_rgb(bytes)?;
    prepare_source(source, cfg)
}

/// Preprocess RGB8 pixels that the caller already oriented and converted to Pillow's
/// `convert("RGB")` representation (row-major, in display order). This is the replacement
/// seam for the decoder: an embedder that needs byte-exact JPEG decoding can feed pixels from
/// libjpeg-turbo here while still using the exact Pillow sizing, BICUBIC and bf16 code.
pub fn prepare_rgb(rgb: &[u8], width: u32, height: u32) -> Result<Prepared, String> {
    prepare_rgb_with_config(rgb, width, height, &DEFAULT_CONFIG)
}

/// [`prepare_rgb`] with explicit configuration.
pub fn prepare_rgb_with_config(
    rgb: &[u8],
    width: u32,
    height: u32,
    cfg: &Config,
) -> Result<Prepared, String> {
    validate_config(cfg)?;
    if width == 0 || height == 0 {
        return Err("cannot read image: image has zero width or height".into());
    }
    let pixels = width as u64 * height as u64;
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "cannot read image: image has {pixels} pixels, more than the reference limit of {MAX_IMAGE_PIXELS}"
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| "cannot read image: RGB buffer size overflow".to_string())?;
    if rgb.len() != expected {
        return Err(format!(
            "cannot read image: RGB buffer has {} bytes, expected {expected}",
            rgb.len()
        ));
    }
    prepare_source(
        RgbBuf {
            width: width as usize,
            height: height as usize,
            pixels: rgb.to_vec(),
        },
        cfg,
    )
}

fn prepare_source(source: RgbBuf, cfg: &Config) -> Result<Prepared, String> {
    let plan = plan_image_grid(source.width as u32, source.height as u32, cfg)?;

    let direct_resize = match cfg.max_wh_ratio {
        Some(ratio) => source.width as f64 >= ratio * source.height as f64,
        None => false,
    };
    let rgb = if direct_resize {
        resize_bicubic(&source, plan.width as usize, plan.height as usize)?
    } else {
        pad_contain(
            &source,
            plan.width as usize,
            plan.height as usize,
            cfg.pad_color,
        )?
    };

    let p = cfg.patch_size as usize;
    debug_assert_eq!(rgb.width, plan.vit_w as usize * p);
    debug_assert_eq!(rgb.height, plan.vit_h as usize * p);
    let patches = make_patches(&rgb, p);
    debug_assert_eq!(
        patches.len(),
        plan.vit_h as usize * plan.vit_w as usize * 3 * p * p
    );

    Ok(Prepared {
        vit_h: plan.vit_h,
        vit_w: plan.vit_w,
        llm_h: plan.llm_h,
        llm_w: plan.llm_w,
        width: plan.width,
        height: plan.height,
        rows: num_image_tokens(plan.llm_h as u64, plan.llm_w as u64) as u32,
        patches,
        rgb: rgb.pixels,
    })
}

fn validate_config(cfg: &Config) -> Result<(), String> {
    if cfg.patch_size == 0 || cfg.downsample_ratio == 0 {
        return Err(
            "invalid vision config: patch_size and downsample_ratio must be positive".into(),
        );
    }
    if cfg.max_n_token < 3 {
        return Err("invalid vision config: max_n_token must be at least 3".into());
    }
    if let Some(r) = cfg.max_wh_ratio {
        if !r.is_finite() || r <= 0.0 {
            return Err(
                "invalid vision config: max_wh_ratio must be a positive finite number".into(),
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct RgbBuf {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

/// Check stored dimensions before decoding any pixels. Orientation preserves the pixel count.
fn checked_decoder(bytes: &[u8]) -> Result<(impl ImageDecoder + '_, Orientation), String> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("cannot read image: {e}"))?;
    if reader.format().is_none() {
        return Err("cannot read image: unrecognized image format".into());
    }
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| format!("cannot read image: {e}"))?;
    let (w, h) = decoder.dimensions();
    let pixels = w as u64 * h as u64;
    if w == 0 || h == 0 {
        return Err("cannot read image: image has zero width or height".into());
    }
    if pixels > MAX_IMAGE_PIXELS {
        return Err(format!(
            "cannot read image: image has {pixels} pixels, more than the reference limit of {MAX_IMAGE_PIXELS}"
        ));
    }
    // Like the reference's _normalize_exif, ignore unreadable or missing orientation metadata.
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    Ok((decoder, orientation))
}

/// Plan from metadata alone. Swap axes before sizing: row delimiters make the token budget
/// asymmetric, so swapping an already planned grid would be incorrect.
pub(crate) fn image_grid(bytes: &[u8]) -> Result<(u32, u32, u32), String> {
    let (decoder, orientation) = checked_decoder(bytes)?;
    let (w, h) = decoder.dimensions();
    let (w, h) = match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (h, w),
        _ => (w, h),
    };
    let p = plan_image_grid(w, h, &DEFAULT_CONFIG)?;
    Ok((
        p.vit_h,
        p.vit_w,
        num_image_tokens(p.llm_h as u64, p.llm_w as u64) as u32,
    ))
}

/// Transpose once in memory, without re-encoding or resampling the decoded pixels.
fn decode_rgb(bytes: &[u8]) -> Result<RgbBuf, String> {
    let (decoder, orientation) = checked_decoder(bytes)?;
    let (w, h) = decoder.dimensions();
    // Reuse the checked decoder. Unlike ImageReader::decode, from_decoder does not charge
    // the output against the 512 MiB reader cap (valid 16-bit RGBA can exceed it).
    let mut img =
        DynamicImage::from_decoder(decoder).map_err(|e| format!("cannot read image: {e}"))?;
    if img.width() != w || img.height() != h {
        return Err("cannot read image: decoded dimensions changed unexpectedly".into());
    }
    img.apply_orientation(orientation);
    Ok(RgbBuf {
        width: img.width() as usize,
        height: img.height() as usize,
        pixels: dynamic_to_rgb8(img),
    })
}

/// Convert the decoder's image to the bytes Pillow's `source.convert("RGB")` produces.
///
/// Pillow's PNG decoder reduces 16-bit truecolor/RGBA to 8 bits by taking the high byte, and
/// Pillow's `I;16 -> RGB` conversion clips 16-bit greyscale samples to 255 (it does not scale
/// them). Both are done explicitly here so `image`'s generic 16-to-8 conversion cannot choose a
/// different rounding. Alpha is dropped, never composited, as in Pillow's RGB conversion.
fn dynamic_to_rgb8(img: DynamicImage) -> Vec<u8> {
    fn drop_alpha8(raw: Vec<u8>) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() / 4 * 3);
        for p in raw.as_chunks::<4>().0 {
            out.extend_from_slice(&p[..3]);
        }
        out
    }
    fn drop_alpha16(raw: Vec<u16>) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() / 4 * 3);
        for p in raw.as_chunks::<4>().0 {
            out.push((p[0] >> 8) as u8);
            out.push((p[1] >> 8) as u8);
            out.push((p[2] >> 8) as u8);
        }
        out
    }
    match img {
        DynamicImage::ImageRgb8(buf) => buf.into_raw(),
        DynamicImage::ImageRgba8(buf) => drop_alpha8(buf.into_raw()),
        DynamicImage::ImageLuma8(buf) => {
            let mut out = Vec::with_capacity(buf.len() * 3);
            for v in buf.into_raw() {
                out.extend_from_slice(&[v, v, v]);
            }
            out
        }
        DynamicImage::ImageLumaA8(buf) => {
            let raw = buf.into_raw();
            let mut out = Vec::with_capacity(raw.len() / 2 * 3);
            for p in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[p[0], p[0], p[0]]);
            }
            out
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.into_raw().into_iter().map(|v| (v >> 8) as u8).collect()
        }
        DynamicImage::ImageRgba16(buf) => drop_alpha16(buf.into_raw()),
        DynamicImage::ImageLuma16(buf) => {
            // Pillow loads 16-bit grayscale PNG as I;16 and clips each sample to 0..255 in RGB.
            let mut out = Vec::with_capacity(buf.len() * 3);
            for v in buf.into_raw() {
                let v = v.min(255) as u8;
                out.extend_from_slice(&[v, v, v]);
            }
            out
        }
        DynamicImage::ImageLumaA16(buf) => {
            // Pillow's PNG LA16 path opens as RGBA internally, but its RGB result matches the
            // high-byte luminance with alpha dropped (checked against Pillow 10.4.0).
            let raw = buf.into_raw();
            let mut out = Vec::with_capacity(raw.len() / 2 * 3);
            for p in raw.as_chunks::<2>().0 {
                let v = (p[0] >> 8) as u8;
                out.extend_from_slice(&[v, v, v]);
            }
            out
        }
        other => other.to_rgb8().into_raw(),
    }
}

#[derive(Debug, Clone, Copy)]
struct Plan {
    vit_h: u32,
    vit_w: u32,
    llm_h: u32,
    llm_w: u32,
    width: u32,
    height: u32,
}

/// `image_processor.num_image_tokens`.
#[inline]
pub fn num_image_tokens(n_llm_h: u64, n_llm_w: u64) -> u64 {
    n_llm_h * (n_llm_w + 1) + 2
}

/// The token grid from a pixel size that is a whole number of patches:
/// `ceil((h // patch) / downsample)` for each axis. The reference computes this in floating
/// point, but for all sizes allowed by `MAX_IMAGE_PIXELS` the integer identity is exact.
fn llm_grid(best_height: u32, best_width: u32, cfg: &Config) -> (u32, u32) {
    let p = cfg.patch_size;
    let d = cfg.downsample_ratio;
    let n_vit_h = best_height / p;
    let n_vit_w = best_width / p;
    (n_vit_h.div_ceil(d), n_vit_w.div_ceil(d))
}

/// Port of `solve_resize_ratio`: the largest aspect-preserving, patch-aligned pixel size
/// whose LLM token grid fits `max_n_token`.
fn solve_resize_ratio(height: f64, width: f64, cfg: &Config) -> Result<(u32, u32), String> {
    let r = height / width;
    let max_n_token = cfg.max_n_token;
    let p = cfg.patch_size as f64;
    let cell_u64 = cfg.patch_size as u64 * cfg.downsample_ratio as u64;
    let cell = cell_u64 as f64;

    // Match Python's operation order and float64 arithmetic exactly.
    let max_w_float = ((max_n_token as f64 - 2.0) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;

    let (best_h, best_w) = if max_w_float < 1.0 {
        // very tall: collapse to a single column
        let h = ((max_n_token - 2) / 2)
            .checked_mul(cell_u64)
            .ok_or_else(|| "cannot read image: resize plan overflow".to_string())?;
        (h, cell_u64)
    } else if max_h_float < 1.0 {
        // very wide: collapse to a single row
        let w = (max_n_token - 3)
            .checked_mul(cell_u64)
            .ok_or_else(|| "cannot read image: resize plan overflow".to_string())?;
        (cell_u64, w)
    } else {
        let beta =
            ((max_w_float.floor() * cell) / width).min((max_h_float.floor() * cell) / height);
        let h = (height * beta / p).floor() * p;
        let w = (width * beta / p).floor() * p;
        if !h.is_finite() || !w.is_finite() || h < 1.0 || w < 1.0 {
            return Err("cannot read image: computed resize target is empty".into());
        }
        (h as u64, w as u64)
    };
    if best_h == 0 || best_w == 0 || best_h > u32::MAX as u64 || best_w > u32::MAX as u64 {
        return Err("cannot read image: resize plan is out of range".into());
    }
    Ok((best_h as u32, best_w as u32))
}

/// Port of `plan_image_grid` + `safe_resize`.
fn plan_image_grid(width: u32, height: u32, cfg: &Config) -> Result<Plan, String> {
    if width == 0 || height == 0 {
        return Err("cannot read image: image has zero width or height".into());
    }
    let p = cfg.patch_size as f64;
    let mut w = width as f64;
    let mut h = height as f64;

    if let Some(max_ratio) = cfg.max_wh_ratio {
        if w > h * max_ratio {
            w = h * max_ratio;
        }
    }

    let min_pixels = cfg.min_pixels as f64;
    if w * h > 0.0 && w * h < min_pixels {
        // Python: ratio = (vision_min_pixels / (width * height)) ** 0.5
        //         width = int(width * ratio); height = int(height * ratio)
        let ratio = (min_pixels / (w * h)).powf(0.5);
        w = (w * ratio).trunc();
        h = (h * ratio).trunc();
    }

    let bw_f = (w / p).ceil() * p;
    let bh_f = (h / p).ceil() * p;
    if !bw_f.is_finite()
        || !bh_f.is_finite()
        || bw_f < 1.0
        || bh_f < 1.0
        || bw_f > u32::MAX as f64
        || bh_f > u32::MAX as f64
    {
        return Err("cannot read image: planned image size is out of range".into());
    }
    let best_width = bw_f as u32;
    let best_height = bh_f as u32;
    let (mut llm_h, mut llm_w) = llm_grid(best_height, best_width, cfg);

    if num_image_tokens(llm_h as u64, llm_w as u64) > cfg.max_n_token {
        let (best_height, best_width) = solve_resize_ratio(h, w, cfg)?;
        (llm_h, llm_w) = llm_grid(best_height, best_width, cfg);
        if num_image_tokens(llm_h as u64, llm_w as u64) > cfg.max_n_token {
            return Err("cannot read image: resize plan exceeds the token limit".into());
        }
        let plan = Plan {
            vit_h: best_height / cfg.patch_size,
            vit_w: best_width / cfg.patch_size,
            llm_h,
            llm_w,
            width: best_width,
            height: best_height,
        };
        return validate_plan(plan);
    }

    validate_plan(Plan {
        vit_h: best_height / cfg.patch_size,
        vit_w: best_width / cfg.patch_size,
        llm_h,
        llm_w,
        width: best_width,
        height: best_height,
    })
}

fn validate_plan(plan: Plan) -> Result<Plan, String> {
    if plan.vit_h == 0 || plan.vit_w == 0 || plan.width == 0 || plan.height == 0 {
        return Err("cannot read image: planned image grid is empty".into());
    }
    Ok(plan)
}

/// Pillow `ImageOps.contain`'s target sizing (full box, default BICUBIC).
///
/// Python floats:
/// `im_ratio = width / height`, `dest_ratio = target_w / target_h`;
/// if they differ, the larger ratio branch sets the other axis with Python
/// `round(h / w * target_w)` or `round(w / h * target_h)`, which is round-to-nearest-even.
fn contain_size(
    w: usize,
    h: usize,
    target_w: usize,
    target_h: usize,
) -> Result<(usize, usize), String> {
    let im_ratio = w as f64 / h as f64;
    let dest_ratio = target_w as f64 / target_h as f64;
    let mut cw = target_w;
    let mut ch = target_h;
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_h = (h as f64 / w as f64 * target_w as f64).round_ties_even();
            if new_h < 1.0 || new_h > usize::MAX as f64 {
                return Err("cannot read image: computed resize target is empty".into());
            }
            let new_h = new_h as usize;
            if new_h != target_h {
                ch = new_h;
            }
        } else {
            let new_w = (w as f64 / h as f64 * target_h as f64).round_ties_even();
            if new_w < 1.0 || new_w > usize::MAX as f64 {
                return Err("cannot read image: computed resize target is empty".into());
            }
            let new_w = new_w as usize;
            if new_w != target_w {
                cw = new_w;
            }
        }
    }
    Ok((cw, ch))
}

/// Pillow `ImageOps.pad(image, (target_w, target_h), color=pad_color)` with default centering
/// `(0.5, 0.5)` and BICUBIC. `round()` of the pad offset is ties-to-even.
fn pad_contain(
    src: &RgbBuf,
    target_w: usize,
    target_h: usize,
    pad_color: [u8; 3],
) -> Result<RgbBuf, String> {
    let (rw, rh) = contain_size(src.width, src.height, target_w, target_h)?;
    let resized = resize_bicubic(src, rw, rh)?;
    if rw == target_w && rh == target_h {
        return Ok(resized);
    }
    if rw > target_w || rh > target_h {
        return Err("cannot read image: contained image exceeds the target".into());
    }
    let mut pixels = Vec::with_capacity(target_w * target_h * 3);
    for _ in 0..target_w * target_h {
        pixels.extend_from_slice(&pad_color);
    }
    if rw != target_w {
        let x = ((target_w - rw) as f64 * 0.5).round_ties_even() as usize;
        for y in 0..rh {
            let src_at = y * rw * 3;
            let dst_at = (y * target_w + x) * 3;
            pixels[dst_at..dst_at + rw * 3]
                .copy_from_slice(&resized.pixels[src_at..src_at + rw * 3]);
        }
    } else {
        let y = ((target_h - rh) as f64 * 0.5).round_ties_even() as usize;
        let at = y * target_w * 3;
        pixels[at..at + resized.pixels.len()].copy_from_slice(&resized.pixels);
    }
    Ok(RgbBuf {
        width: target_w,
        height: target_h,
        pixels,
    })
}

/// Pillow's BICUBIC filter (Resample.c, Pillow 10.4.0), with `a = -0.5`.
#[inline]
fn bicubic_filter(mut x: f64) -> f64 {
    const A: f64 = -0.5;
    if x < 0.0 {
        x = -x;
    }
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

const PRECISION_BITS: i32 = 22;
const COEFF_ONE: f64 = (1u32 << PRECISION_BITS) as f64;
const COEFF_ROUND: i32 = 1 << (PRECISION_BITS - 1);

/// Separable axis coefficients, mirroring `precompute_coeffs` + `normalize_coeffs_8bpc`.
struct Axis {
    out_size: usize,
    ksize: usize,
    /// `(first source index, count)` per output coordinate.
    bounds: Vec<(usize, usize)>,
    /// `out_size * ksize` quantized fixed-point coefficients.
    coeffs: Vec<i32>,
}

fn precompute_axis(in_size: usize, out_size: usize) -> Axis {
    // Pillow receives the box as float (0, 0, width, height) and computes:
    //   filterscale = scale = (double)(in1 - in0) / outSize;
    //   if (filterscale < 1.0) filterscale = 1.0;
    //   support = 2.0 * filterscale;
    let in0: f32 = 0.0;
    let in1: f32 = in_size as f32;
    let scale = ((in1 - in0) as f64) / out_size as f64;
    let mut filterscale = scale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = 2.0 * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut coeffs = vec![0i32; out_size * ksize];
    let mut weights = vec![0.0f64; ksize];

    for xx in 0..out_size {
        let center = in0 as f64 + (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5).trunc() as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5).trunc() as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let count = (xmax - xmin) as usize;
        let row = &mut coeffs[xx * ksize..xx * ksize + ksize];
        let mut ww = 0.0f64;
        for (x, slot) in weights.iter_mut().enumerate().take(count) {
            let w = bicubic_filter((x as f64 + xmin as f64 - center + 0.5) * ss);
            *slot = w;
            ww += w;
        }
        for w in weights.iter_mut().take(count) {
            if ww != 0.0 {
                *w /= ww;
            }
        }
        for x in 0..count {
            let w = weights[x] * COEFF_ONE;
            row[x] = if weights[x] < 0.0 {
                (-0.5 + w) as i32
            } else {
                (0.5 + w) as i32
            };
        }
        bounds.push((xmin as usize, count));
    }
    Axis {
        out_size,
        ksize,
        bounds,
        coeffs,
    }
}

/// Pillow `clip8`: `clip8_lookups[in >> 22]`, i.e. signed arithmetic shift and clamp to 0..255.
#[inline]
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

fn resample_horizontal(src: &RgbBuf, axis: &Axis, row_offset: usize, out_rows: usize) -> Vec<u8> {
    let out_w = axis.out_size;
    let stride = src.width * 3;
    let mut out = vec![0u8; out_rows * out_w * 3];
    for yy in 0..out_rows {
        let sy = yy + row_offset;
        let srow = &src.pixels[sy * stride..(sy + 1) * stride];
        let orow = &mut out[yy * out_w * 3..(yy + 1) * out_w * 3];
        for xx in 0..out_w {
            let (xmin, count) = axis.bounds[xx];
            let k = &axis.coeffs[xx * axis.ksize..xx * axis.ksize + axis.ksize];
            let mut r = COEFF_ROUND;
            let mut g = COEFF_ROUND;
            let mut b = COEFF_ROUND;
            let mut at = xmin * 3;
            for &kk in k.iter().take(count) {
                r += srow[at] as i32 * kk;
                g += srow[at + 1] as i32 * kk;
                b += srow[at + 2] as i32 * kk;
                at += 3;
            }
            let o = xx * 3;
            orow[o] = clip8(r);
            orow[o + 1] = clip8(g);
            orow[o + 2] = clip8(b);
        }
    }
    out
}

fn resample_vertical(temp: &[u8], temp_w: usize, out_w: usize, axis: &Axis) -> Vec<u8> {
    let out_h = axis.out_size;
    let stride = temp_w * 3;
    let mut out = vec![0u8; out_h * out_w * 3];
    for yy in 0..axis.bounds.len() {
        let (ymin, count) = axis.bounds[yy];
        let k = &axis.coeffs[yy * axis.ksize..yy * axis.ksize + axis.ksize];
        for xx in 0..out_w {
            let mut r = COEFF_ROUND;
            let mut g = COEFF_ROUND;
            let mut b = COEFF_ROUND;
            let mut at = ymin * stride + xx * 3;
            for &kk in k.iter().take(count) {
                r += temp[at] as i32 * kk;
                g += temp[at + 1] as i32 * kk;
                b += temp[at + 2] as i32 * kk;
                at += stride;
            }
            let o = (yy * out_w + xx) * 3;
            out[o] = clip8(r);
            out[o + 1] = clip8(g);
            out[o + 2] = clip8(b);
        }
    }
    out
}

/// Pillow `ImagingResampleInner` for full-box 8-bit RGB with the BICUBIC filter.
///
/// The two passes are deliberately separate 8-bit passes (the horizontal pass rounds before
/// the vertical pass), and an unchanged axis is not resampled. When the horizontal pass is
/// needed, only source rows referenced by the vertical filter are computed (`ybox_first` ..
/// `ybox_last`), and the vertical bounds are shifted relative to that temporary image.
fn resize_bicubic(src: &RgbBuf, out_w: usize, out_h: usize) -> Result<RgbBuf, String> {
    if out_w == 0 || out_h == 0 || src.width == 0 || src.height == 0 {
        return Err("cannot read image: computed resize target is empty".into());
    }
    if src.pixels.len() != src.width * src.height * 3 {
        return Err("internal image buffer size mismatch".into());
    }
    let need_horizontal = out_w != src.width;
    let need_vertical = out_h != src.height;
    if !need_horizontal && !need_vertical {
        return Ok(src.clone());
    }

    let horiz = precompute_axis(src.width, out_w);
    let mut vert = precompute_axis(src.height, out_h);
    let ybox_first = vert.bounds[0].0;
    let last = vert.bounds[out_h - 1];
    let ybox_last = last.0 + last.1;
    if ybox_last < ybox_first {
        return Err("internal resample bounds error".into());
    }
    let temp_rows = ybox_last - ybox_first;

    let temp_storage = if need_horizontal {
        let temp = resample_horizontal(src, &horiz, ybox_first, temp_rows);
        for b in vert.bounds.iter_mut() {
            b.0 -= ybox_first;
        }
        Some(temp)
    } else {
        None
    };
    let temp_pixels = temp_storage.as_deref().unwrap_or(&src.pixels);
    let temp_w = if need_horizontal { out_w } else { src.width };

    if need_vertical {
        let out_pixels = resample_vertical(temp_pixels, temp_w, out_w, &vert);
        Ok(RgbBuf {
            width: out_w,
            height: out_h,
            pixels: out_pixels,
        })
    } else {
        // No vertical pass: the horizontally resampled temporary is the result (its height is
        // out_h because the unchanged vertical axis covers the full source height).
        if temp_rows != out_h {
            return Err("internal resample height mismatch".into());
        }
        Ok(RgbBuf {
            width: out_w,
            height: out_h,
            pixels: temp_pixels.to_vec(),
        })
    }
}

/// Port of the normalization + bfloat16 conversion for one RGB byte:
/// `(f32(pixel) / 255.0f32 - 0.5f32) / 0.5f32` -> bfloat16 round-to-nearest-even bits.
#[inline]
pub fn pixel_to_bf16_bits(pixel: u8) -> u16 {
    let x = pixel as f32 / 255.0f32;
    let x = (x - 0.5f32) / 0.5f32;
    f32_to_bf16_bits_rne(x)
}

/// Round a finite f32 to bfloat16 with round-to-nearest-even and return the 16-bit pattern.
/// All normalized inputs are finite and in [-1, 1], so no NaN/inf special cases arise.
#[inline]
pub fn f32_to_bf16_bits_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Apply the normalization LUT and flatten `[H, W, 3]` into the reference's patch order:
/// patch row, patch column, channel, kh, kw.
fn make_patches(rgb: &RgbBuf, patch: usize) -> Vec<u16> {
    let vit_w = rgb.width / patch;
    let vit_h = rgb.height / patch;
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = pixel_to_bf16_bits(i as u8);
    }
    let mut out = Vec::with_capacity(vit_h * vit_w * 3 * patch * patch);
    let stride = rgb.width * 3;
    for ph in 0..vit_h {
        for pw in 0..vit_w {
            for ch in 0..3 {
                for kh in 0..patch {
                    let row = &rgb.pixels[(ph * patch + kh) * stride + pw * patch * 3..];
                    for kw in 0..patch {
                        out.push(lut[row[kw * 3 + ch] as usize]);
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;

    /// Deterministic RGB image, built as a PNG in memory (no external files).
    fn png_bytes(w: u32, h: u32, rgba: bool) -> Vec<u8> {
        let mut pixels = Vec::with_capacity((w * h * if rgba { 4 } else { 3 }) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 37 + y * 13 + 7) & 255) as u8;
                let g = ((x * 11 + y * 53 + 29) & 255) as u8;
                let b = ((x * 71 + y * 17 + 3) & 255) as u8;
                pixels.extend_from_slice(&[r, g, b]);
                if rgba {
                    pixels.push((x * 19 + y * 23) as u8);
                }
            }
        }
        let mut cursor = Cursor::new(Vec::new());
        if rgba {
            image::codecs::png::PngEncoder::new(&mut cursor)
                .write_image(&pixels, w, h, image::ExtendedColorType::Rgba8)
                .unwrap();
        } else {
            image::codecs::png::PngEncoder::new(&mut cursor)
                .write_image(&pixels, w, h, image::ExtendedColorType::Rgb8)
                .unwrap();
        }
        cursor.into_inner()
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    #[test]
    fn bf16_pixel_bits_match_torch_examples() {
        let expected: &[(u8, u16)] = &[
            (0, 0xbf80),
            (1, 0xbf7e),
            (2, 0xbf7c),
            (63, 0xbf02),
            (64, 0xbeff),
            (126, 0xbc41),
            (127, 0xbb81),
            (128, 0x3b81),
            (129, 0x3c41),
            (191, 0x3eff),
            (192, 0x3f02),
            (253, 0x3f7c),
            (254, 0x3f7e),
            (255, 0x3f80),
        ];
        for &(pixel, bits) in expected {
            assert_eq!(pixel_to_bf16_bits(pixel), bits, "pixel {pixel}");
        }
    }

    #[test]
    fn sixteen_bit_conversion_matches_pillow_rules() {
        // Pillow clips I;16 greyscale to 255 (rather than scaling 16 bits to 8).
        let luma = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_vec(
            5,
            1,
            vec![0, 1, 255, 256, 65535],
        )
        .unwrap();
        assert_eq!(
            dynamic_to_rgb8(DynamicImage::ImageLuma16(luma)),
            vec![0, 0, 0, 1, 1, 1, 255, 255, 255, 255, 255, 255, 255, 255, 255]
        );
        // Pillow's 16-bit RGB/RGBA PNG conversion keeps the high byte of each sample.
        let rgb = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::from_vec(
            3,
            1,
            vec![
                0x0001, 0x00ff, 0x0100, 0xff00, 0xffff, 0xfffe, 0x1234, 0xabcd, 0x8000,
            ],
        )
        .unwrap();
        assert_eq!(
            dynamic_to_rgb8(DynamicImage::ImageRgb16(rgb)),
            vec![0, 0, 1, 255, 255, 255, 0x12, 0xab, 0x80]
        );
    }

    #[test]
    fn planning_matches_reference_cases() {
        let cases: &[(u32, u32, u32, u32, u32, u32)] = &[
            // width, height, llm_h, llm_w, best_height, best_width
            (10, 10, 13, 13, 546, 546),
            (100, 30, 8, 24, 308, 994),
            (30, 100, 24, 8, 994, 308),
            (544, 544, 13, 13, 546, 546),
            (1000, 1000, 24, 24, 1008, 1008),
            (1920, 1080, 23, 41, 966, 1708),
            (1080, 1920, 41, 23, 1708, 966),
            (4000, 3000, 27, 36, 1134, 1512),
            (3000, 4000, 36, 27, 1512, 1134),
            (1, 10000, 511, 1, 21462, 42),
            (10000, 1, 1, 1021, 42, 42882),
            (100, 100000, 511, 1, 21462, 42),
            (100000, 100, 1, 1000, 42, 42000),
            (1000, 100000, 200, 2, 8400, 84),
        ];
        for &(w, h, lh, lw, bh, bw) in cases {
            let plan = plan_image_grid(w, h, &DEFAULT_CONFIG).unwrap();
            assert_eq!(
                (plan.llm_h, plan.llm_w, plan.height, plan.width),
                (lh, lw, bh, bw),
                "{w}x{h}"
            );
            assert_eq!(plan.vit_h, bh / 14);
            assert_eq!(plan.vit_w, bw / 14);
        }
    }

    #[test]
    fn contain_rounding_and_pad_center_are_ties_to_even() {
        // Pillow round(): 2.5 -> 2, 3.5 -> 4; the odd pad difference therefore puts the
        // extra padding pixel on the right/bottom (round(21 * 0.5) == 10, round(23*.5)==12).
        assert_eq!(contain_size(10, 10, 37, 37).unwrap(), (37, 37));
        assert_eq!(contain_size(100, 10, 50, 50).unwrap(), (50, 5));
        assert_eq!(contain_size(10, 100, 50, 50).unwrap(), (5, 50));
        let src = RgbBuf {
            width: 10,
            height: 8,
            pixels: vec![200; 10 * 8 * 3],
        };
        let out = pad_contain(&src, 12, 12, [7, 8, 9]).unwrap();
        // The contained size is 12x10; vertical difference 2 -> y=1 on both sides.
        assert_eq!(&out.pixels[0..3], &[7, 8, 9]);
        assert_eq!(&out.pixels[12 * 3..12 * 3 + 3], &[200, 200, 200]);
        assert_eq!(&out.pixels[11 * 12 * 3..11 * 12 * 3 + 3], &[7, 8, 9]);

        let src = RgbBuf {
            width: 10,
            height: 10,
            pixels: vec![200; 10 * 10 * 3],
        };
        // A 10x10 source padded into a 13x10 strip: horizontal diff 3 -> round(1.5)=2.
        let out = pad_contain(&src, 13, 10, [7, 8, 9]).unwrap();
        assert_eq!(&out.pixels[0..3], &[7, 8, 9]);
        assert_eq!(&out.pixels[3..6], &[7, 8, 9]);
        assert_eq!(&out.pixels[6..9], &[200, 200, 200]);
        assert_eq!(
            &out.pixels[(9 * 13 + 12) * 3..(9 * 13 + 12) * 3 + 3],
            &[7, 8, 9]
        );

        // Horizontal diff 21 -> round(10.5)=10 (ties to even), leaving 10 on the left and 11
        // on the right, unlike round-half-up which would put 11 on the left.
        let out = pad_contain(&src, 31, 10, [7, 8, 9]).unwrap();
        assert_eq!(&out.pixels[(9 * 3)..(9 * 3) + 3], &[7, 8, 9]);
        assert_eq!(&out.pixels[10 * 3..10 * 3 + 3], &[200, 200, 200]);
        assert_eq!(&out.pixels[20 * 3..20 * 3 + 3], &[7, 8, 9]);
    }

    #[test]
    fn bicubic_passes_and_golden_hashes() {
        // A small non-symmetric RGB source and two target shapes (upscale and downscale) hit
        // both resampling axes. Expected hashes were produced by Pillow 10.4.0 Image.resize
        // (Resampling.BICUBIC, full box) on the same raw RGB bytes.
        let mut pixels = Vec::new();
        for y in 0..7u32 {
            for x in 0..5u32 {
                pixels.extend_from_slice(&[
                    ((x * 47 + y * 13 + 3) & 255) as u8,
                    ((x * 19 + y * 61 + 9) & 255) as u8,
                    ((x * 83 + y * 29 + 5) & 255) as u8,
                ]);
            }
        }
        let src = RgbBuf {
            width: 5,
            height: 7,
            pixels,
        };
        let up = resize_bicubic(&src, 11, 8).unwrap();
        assert_eq!(up.width, 11);
        assert_eq!(up.height, 8);
        assert_eq!(
            (up.pixels.len(), fnv1a(&up.pixels)),
            (11 * 8 * 3, 16_942_642_300_104_282_414)
        );

        let down = resize_bicubic(&src, 3, 4).unwrap();
        assert_eq!(
            (down.pixels.len(), fnv1a(&down.pixels)),
            (3 * 4 * 3, 7_569_311_485_162_957_936)
        );

        // Horizontal-only and vertical-only paths must also work.
        let honly = resize_bicubic(&src, 11, 7).unwrap();
        assert_eq!(
            (honly.pixels.len(), fnv1a(&honly.pixels)),
            (11 * 7 * 3, 5_595_147_493_846_689_209)
        );
        let vonly = resize_bicubic(&src, 5, 8).unwrap();
        assert_eq!(
            (vonly.pixels.len(), fnv1a(&vonly.pixels)),
            (5 * 8 * 3, 698_801_126_685_876_142)
        );
    }

    #[test]
    fn patch_layout_is_channel_then_kh_then_kw() {
        // 28x14 => two patches; channel c, row kh, local column kw encoded as 60*c+3*kh+kw.
        let (w, h) = (28usize, 14usize);
        let mut pixels = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    pixels[(y * w + x) * 3 + c] = (60 * c + 3 * y + (x % 14)) as u8;
                }
            }
        }
        let rgb = RgbBuf {
            width: w,
            height: h,
            pixels,
        };
        let patches = make_patches(&rgb, 14);
        assert_eq!(patches.len(), 2 * 3 * 14 * 14);
        // second patch's first channel, row 3, col 5 comes from source (x=19, y=3).
        let expected = pixel_to_bf16_bits((3 * 3 + 5) as u8);
        let at = 3 * 196 + 3 * 14 + 5;
        assert_eq!(patches[at], expected);
        // channel 2 (index 2), kh=13, kw=13 of first patch.
        let at = 2 * 196 + 13 * 14 + 13;
        assert_eq!(patches[at], pixel_to_bf16_bits((120 + 39 + 13) as u8));
    }

    #[test]
    fn prepare_png_and_rgba_alpha_is_dropped() {
        // 4x4 opaque-RGB RGBA all-alpha-zero: Pillow convert("RGB") ignores alpha.
        let mut img = image::RgbaImage::new(4, 4);
        for p in img.pixels_mut() {
            *p = image::Rgba([12, 99, 201, 0]);
        }
        let mut cursor = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut cursor, image::ImageFormat::Png)
            .unwrap();
        let p = prepare_image(cursor.get_ref()).unwrap();
        assert_eq!(p.vit_h, 39);
        assert_eq!(p.vit_w, 39);
        assert_eq!(p.llm_h, 13);
        assert_eq!(p.llm_w, 13);
        assert_eq!(p.rows, 13 * 14 + 2);
        assert_eq!((p.width, p.height), (546, 546));
        assert_eq!(p.patches.len(), 39 * 39 * 588);
        // The center of the resized picture stays the solid RGB color (alpha dropped).
        let at = ((p.height / 2 * p.width + p.width / 2) * 3) as usize;
        assert_eq!(&p.rgb[at..at + 3], &[12, 99, 201]);
        // A square source needs no padding: every corner is still the source color.
        assert_eq!(&p.rgb[0..3], &[12, 99, 201]);
    }

    #[test]
    fn prepare_rgb_png_matches_reference_preprocessing() {
        // 37x23 synthetic PNG. Golden values are from Pillow 10.4.0 + the reference
        // image_processor.load_image; they cover min-pixel upscale, bicubic, pad, bf16, and
        // the patch order in one test.
        let bytes = png_bytes(37, 23, false);
        let p = prepare_image(&bytes).unwrap();
        assert_eq!((p.vit_h, p.vit_w, p.llm_h, p.llm_w), (31, 50, 11, 17));
        assert_eq!((p.width, p.height, p.rows), (700, 434, 200));
        assert_eq!(p.rgb.len(), 700 * 434 * 3);
        assert_eq!(p.patches.len(), 31 * 50 * 588);
        assert_eq!(fnv1a(&p.rgb), 18_017_536_972_411_491_716);
        let patch_bytes: Vec<u8> = p.patches.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(fnv1a(&patch_bytes), 9_832_271_839_857_565_145);
    }

    #[test]
    fn prepare_rgb_seam_matches_the_decoded_path() {
        let (w, h) = (37u32, 23u32);
        let mut raw = Vec::new();
        for y in 0..h {
            for x in 0..w {
                raw.extend_from_slice(&[
                    ((x * 37 + y * 13 + 7) & 255) as u8,
                    ((x * 11 + y * 53 + 29) & 255) as u8,
                    ((x * 71 + y * 17 + 3) & 255) as u8,
                ]);
            }
        }
        let from_png = prepare_image(&png_bytes(w, h, false)).unwrap();
        let from_rgb = prepare_rgb(&raw, w, h).unwrap();
        assert_eq!(from_png, from_rgb);
        let err = prepare_rgb(&raw[..raw.len() - 1], w, h).unwrap_err();
        assert!(err.starts_with("cannot read image:"), "{err}");
    }

    fn exif_orientation(tag: u8) -> Vec<u8> {
        vec![
            b'I', b'I', 42, 0, 8, 0, 0, 0, // Little-endian TIFF, IFD0 at byte 8.
            1, 0, 0x12, 1, 3, 0, 1, 0, 0, 0, // Orientation (0x0112), one SHORT.
            tag, 0, 0, 0, 0, 0, 0, 0, // Inline value, no next IFD.
        ]
    }

    fn labeled_png(tag: u8) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        encoder.set_exif_metadata(exif_orientation(tag)).unwrap();
        encoder
            .write_image(b"ABCDEF", 3, 2, image::ExtendedColorType::L8)
            .unwrap();
        bytes
    }

    #[test]
    fn all_exif_orientations_match_display_order_and_grid() {
        // Stored rows ABC / DEF. Check both reflections and the two diagonal transposes.
        for (tag, order) in [
            (1, b"ABCDEF"),
            (2, b"CBAFED"),
            (3, b"FEDCBA"),
            (4, b"DEFABC"),
            (5, b"ADBECF"),
            (6, b"DAEBFC"),
            (7, b"FCEBDA"),
            (8, b"CFBEAD"),
        ] {
            let bytes = labeled_png(tag);
            let decoded = decode_rgb(&bytes).unwrap();
            let expected: Vec<u8> = order.iter().flat_map(|&label| [label; 3]).collect();
            assert_eq!(decoded.pixels, expected, "EXIF {tag}");
            let (size, grid) = if tag < 5 {
                ((3, 2), (32, 48, 189))
            } else {
                ((2, 3), (48, 32, 194))
            };
            assert_eq!((decoded.width, decoded.height), size, "EXIF {tag}");
            assert_eq!(image_grid(&bytes).unwrap(), grid, "EXIF {tag}");
        }
    }

    fn jpeg_with_exif(exif: Vec<u8>) -> Vec<u8> {
        let img = image::RgbImage::from_fn(37, 23, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 11) as u8, (x + y * 3) as u8])
        });
        let mut bytes = Vec::new();
        let mut encoder = image::codecs::jpeg::JpegEncoder::new(&mut bytes);
        encoder.set_exif_metadata(exif).unwrap();
        encoder.encode_image(&img).unwrap();
        bytes
    }

    #[test]
    fn jpeg_exif_matches_physical_rotation_before_resize_and_patchify() {
        for tag in [6, 8] {
            let bytes = jpeg_with_exif(exif_orientation(tag));
            // Rotate the decoder's actual pixels, not the pre-compression source. Never
            // recompress the expected image: even a second JPEG pass would change it.
            let raw = image::load_from_memory(&bytes).unwrap().into_rgb8();
            assert_eq!(raw.dimensions(), (37, 23));
            let rotated = if tag == 6 {
                image::imageops::rotate90(&raw)
            } else {
                image::imageops::rotate270(&raw)
            };
            let expected = prepare_rgb(&rotated, 23, 37).unwrap();
            let actual = prepare_image(&bytes).unwrap();
            assert!(
                actual == expected,
                "EXIF {tag}: RGB, patches or grid differ"
            );
            assert_eq!(
                image_grid(&bytes).unwrap(),
                (actual.vit_h, actual.vit_w, actual.rows)
            );
        }
    }

    #[test]
    fn missing_or_malformed_exif_keeps_stored_pixels() {
        for exif in [Vec::new(), b"II*\0".to_vec(), exif_orientation(9)] {
            let bytes = jpeg_with_exif(exif);
            let raw = image::load_from_memory(&bytes).unwrap().into_rgb8();
            assert_eq!(decode_rgb(&bytes).unwrap().pixels, raw.into_raw());
            assert_eq!(image_grid(&bytes).unwrap(), (31, 50, 200));
        }
    }

    #[test]
    fn oriented_grid_does_not_decode_pixels_or_bypass_pixel_limit() {
        let mut png = labeled_png(6);
        let idat = png.windows(4).position(|s| s == b"IDAT").unwrap();
        png[idat + 4] = 0; // Invalid zlib header, but complete metadata.
        assert_eq!(image_grid(&png).unwrap(), (48, 32, 194));
        assert!(decode_rgb(&png).is_err());

        // Advertise oversized dimensions in SOF0 without allocating a large image.
        let mut jpeg = jpeg_with_exif(exif_orientation(8));
        let sof = jpeg.windows(2).position(|s| s == [0xff, 0xc0]).unwrap();
        jpeg[sof + 5..sof + 7].copy_from_slice(&8000u16.to_be_bytes());
        jpeg[sof + 7..sof + 9].copy_from_slice(&10001u16.to_be_bytes());
        let error = image_grid(&jpeg).unwrap_err();
        assert!(error.contains("80008000 pixels"), "{error}");
        assert_eq!(decode_rgb(&jpeg).unwrap_err(), error);
    }

    #[test]
    fn malformed_bytes_are_an_error() {
        let e = prepare_image(b"not an image").err().unwrap();
        assert!(e.starts_with("cannot read image:"), "{e}");
    }
}
