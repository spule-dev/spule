// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

//! Multimodal image decoding, Pixtral resizing and content hashing.

use std::fmt;
use std::io::Cursor;
use std::sync::Arc;

use base64::Engine as _;
use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, Rgb, RgbImage, RgbaImage};

/// Maximum number of images accepted in a single chat-completions request.
pub const MAX_IMAGES_PER_REQUEST: usize = 32;
/// Maximum compressed byte size of one decoded base64 image payload (20 MiB).
pub const MAX_DECODED_IMAGE_BYTES: usize = 20 << 20;
/// Maximum base64 character count for `MAX_DECODED_IMAGE_BYTES` (exact 4/3 expansion).
const MAX_BASE64_IMAGE_CHARS: usize = MAX_DECODED_IMAGE_BYTES.div_ceil(3) * 4;
/// Maximum source dimension on either axis before resizing (guards against image bombs).
const MAX_SOURCE_SIDE: u32 = 16_384;
/// Maximum source pixel count for a single image before resizing (64 MP).
const MAX_SOURCE_PIXELS: u64 = 64_000_000;
/// Maximum cumulative source pixel count across all images in one request (128 MP).
pub const MAX_TOTAL_SOURCE_PIXELS: u64 = 128_000_000;
/// Maximum allocator budget for decoding one image (256 MiB).
const MAX_DECODE_ALLOC_BYTES: u64 = 256 << 20;

/// Model-side Pixtral vision geometry and control token IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionConfig {
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub longest_edge: u32,
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

impl VisionConfig {
    pub fn effective_patch(&self) -> u32 {
        self.patch_size.saturating_mul(self.spatial_merge_size)
    }

    pub fn is_valid(&self) -> bool {
        let Some(eff) = self.patch_size.checked_mul(self.spatial_merge_size) else {
            return false;
        };
        self.patch_size > 0
            && self.spatial_merge_size > 0
            && eff > 0
            && self.longest_edge >= eff
            && self.longest_edge <= MAX_SOURCE_SIDE
    }

    /// Computes `(target_w, target_h, wm, hm)` matching `PixtralImageProcessor`
    /// (`longest_edge`, `effective_patch = patch_size * spatial_merge_size`).
    pub fn target_dims(&self, orig_w: u32, orig_h: u32) -> Result<(u32, u32, u32, u32), VisionError> {
        if !self.is_valid() {
            return Err(VisionError::Invalid("invalid model vision configuration".into()));
        }
        if orig_w == 0 || orig_h == 0 {
            return Err(VisionError::Invalid("image has zero width or height".into()));
        }
        let max_size = f64::from(self.longest_edge);
        let eff = self.effective_patch();
        let ratio = (f64::from(orig_h) / max_size).max(f64::from(orig_w) / max_size);
        let (h, w) = if ratio > 1.0 {
            (
                ((f64::from(orig_h) / ratio).floor() as u32).max(1),
                ((f64::from(orig_w) / ratio).floor() as u32).max(1),
            )
        } else {
            (orig_h, orig_w)
        };
        let max_side_tokens = (self.longest_edge / eff).max(1);
        let hm = ((h - 1) / eff + 1).clamp(1, max_side_tokens);
        let wm = ((w - 1) / eff + 1).clamp(1, max_side_tokens);
        Ok((wm * eff, hm * eff, wm, hm))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionError {
    Invalid(String),
    Unsupported(String),
}

impl fmt::Display for VisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VisionError::Invalid(m) | VisionError::Unsupported(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for VisionError {}

/// A decoded, Pixtral-resized RGB8 image ready for prompt token expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub rgb_bytes: Arc<[u8]>,
    pub width: u32,
    pub height: u32,
    pub wm: u32,
    pub hm: u32,
    pub content_hash: [u8; 32],
}

impl DecodedImage {
    /// Total tokens this image expands into: `hm * (wm + 1)` (`[IMG]` rows + break/end).
    pub fn token_span(&self) -> usize {
        (self.hm as usize) * (self.wm as usize + 1)
    }
}

/// Composites an RGBA8 image over an opaque white `(255, 255, 255)` background so
/// transparent artwork/screenshots (e.g. dark text on alpha=0) stay legible.
fn composite_rgba8_on_white(rgba: &RgbaImage) -> RgbImage {
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let a = u16::from(src[3]);
        let inv = 255u16 - a;
        let blend = |c: u8| -> u8 { ((u16::from(c) * a + 255u16 * inv + 127u16) / 255u16) as u8 };
        *dst = Rgb([blend(src[0]), blend(src[1]), blend(src[2])]);
    }
    out
}

fn to_rgb8_composited_on_white(dyn_img: DynamicImage) -> RgbImage {
    match dyn_img {
        DynamicImage::ImageRgb8(rgb) => rgb,
        DynamicImage::ImageRgba8(rgba) => composite_rgba8_on_white(&rgba),
        other if other.color().has_alpha() => composite_rgba8_on_white(&other.to_rgba8()),
        other => other.into_rgb8(),
    }
}

fn truncate_meta(meta: &str) -> String {
    let mut s: String = meta.chars().take(64).collect();
    if meta.chars().count() > 64 {
        s.push_str("...");
    }
    s
}

/// Decodes an OpenAI `image_url` data URI (`data:image/<fmt>;base64,...`) and
/// resizes it to Pixtral grid dimensions using Catmull-Rom bicubic filtering.
pub fn decode_data_url_image(url: &str, cfg: &VisionConfig) -> Result<DecodedImage, VisionError> {
    let mut total_pixels = 0u64;
    decode_data_url_image_with_budget(url, cfg, &mut total_pixels)
}

/// Like [`decode_data_url_image`], tracking cumulative source pixels across
/// multiple images in a single request against [`MAX_TOTAL_SOURCE_PIXELS`].
pub fn decode_data_url_image_with_budget(
    url: &str,
    cfg: &VisionConfig,
    total_pixels: &mut u64,
) -> Result<DecodedImage, VisionError> {
    let trimmed = url.trim();
    // `get`: byte 5 may lie inside a multi-byte character.
    let Some(rest) = trimmed
        .get(..5)
        .filter(|scheme| scheme.eq_ignore_ascii_case("data:"))
        .map(|_| &trimmed[5..])
    else {
        return Err(VisionError::Unsupported(
            "only base64 data:image/... URLs are supported (remote and file URLs are disabled)".into(),
        ));
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(VisionError::Invalid("malformed data: URL (missing comma)".into()));
    };
    let mut parts = meta.split(';');
    let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let valid_mime = mime
        .strip_prefix("image/")
        .is_some_and(|sub| !sub.is_empty());
    let is_base64_last = parts
        .next_back()
        .is_some_and(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !valid_mime || !is_base64_last {
        let shown = truncate_meta(meta);
        return Err(VisionError::Unsupported(format!(
            "unsupported image data URL media type '{shown}' (expected data:image/<type>;base64,...)"
        )));
    }

    // Zero-alloc fast path when payload contains no ASCII whitespace; otherwise strip
    // whitespace while bounding length before allocating/decoding.
    let owned_compact: Vec<u8>;
    let b64_bytes: &[u8] = if !payload.bytes().any(|b| b.is_ascii_whitespace()) {
        if payload.is_empty() {
            return Err(VisionError::Invalid("empty base64 image payload".into()));
        }
        if payload.len() > MAX_BASE64_IMAGE_CHARS {
            return Err(VisionError::Invalid(format!(
                "encoded image exceeds limit of {} MiB",
                MAX_DECODED_IMAGE_BYTES >> 20
            )));
        }
        payload.as_bytes()
    } else {
        let mut buf = Vec::with_capacity(payload.len().min(MAX_BASE64_IMAGE_CHARS));
        for b in payload.bytes() {
            if b.is_ascii_whitespace() {
                continue;
            }
            if buf.len() >= MAX_BASE64_IMAGE_CHARS {
                return Err(VisionError::Invalid(format!(
                    "encoded image exceeds limit of {} MiB",
                    MAX_DECODED_IMAGE_BYTES >> 20
                )));
            }
            buf.push(b);
        }
        if buf.is_empty() {
            return Err(VisionError::Invalid("empty base64 image payload".into()));
        }
        owned_compact = buf;
        &owned_compact
    };

    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64_bytes)
        .map_err(|e| VisionError::Invalid(format!("invalid base64 image data: {e}")))?;
    if raw.len() > MAX_DECODED_IMAGE_BYTES {
        return Err(VisionError::Invalid(format!(
            "decoded image exceeds limit of {} MiB",
            MAX_DECODED_IMAGE_BYTES >> 20
        )));
    }
    decode_image_bytes_with_budget(&raw, cfg, total_pixels)
}

/// Decodes raw PNG/JPEG/WebP/GIF/BMP bytes into a Pixtral-resized RGB8 buffer.
pub fn decode_image_bytes(bytes: &[u8], cfg: &VisionConfig) -> Result<DecodedImage, VisionError> {
    let mut total_pixels = 0u64;
    decode_image_bytes_with_budget(bytes, cfg, &mut total_pixels)
}

/// Like [`decode_image_bytes`], enforcing [`MAX_TOTAL_SOURCE_PIXELS`] cumulatively.
pub fn decode_image_bytes_with_budget(
    bytes: &[u8],
    cfg: &VisionConfig,
    total_pixels: &mut u64,
) -> Result<DecodedImage, VisionError> {
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| VisionError::Invalid(format!("could not identify image format: {e}")))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_SIDE);
    limits.max_image_height = Some(MAX_SOURCE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);

    let mut decoder = reader
        .into_decoder()
        .map_err(|e| VisionError::Invalid(format!("could not read image header: {e}")))?;
    let (orig_w, orig_h) = decoder.dimensions();
    if orig_w == 0 || orig_h == 0 {
        return Err(VisionError::Invalid("image has zero dimensions".into()));
    }
    let pixels = u64::from(orig_w).saturating_mul(u64::from(orig_h));
    if pixels > MAX_SOURCE_PIXELS {
        return Err(VisionError::Invalid(format!(
            "image dimensions {orig_w}x{orig_h} exceed limit of {MAX_SOURCE_PIXELS} pixels"
        )));
    }
    if total_pixels.saturating_add(pixels) > MAX_TOTAL_SOURCE_PIXELS {
        return Err(VisionError::Invalid(format!(
            "cumulative image source pixels exceed limit of {MAX_TOTAL_SOURCE_PIXELS} pixels"
        )));
    }
    *total_pixels = total_pixels.saturating_add(pixels);

    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| VisionError::Invalid(format!("could not decode image: {e}")))?;
    dyn_img.apply_orientation(orientation);

    let rgb = to_rgb8_composited_on_white(dyn_img);
    let (target_w, target_h, wm, hm) = cfg.target_dims(rgb.width(), rgb.height())?;
    let resized = if rgb.width() == target_w && rgb.height() == target_h {
        rgb
    } else {
        image::imageops::resize(&rgb, target_w, target_h, FilterType::CatmullRom)
    };
    let raw_rgb: Vec<u8> = resized.into_raw();
    debug_assert_eq!(raw_rgb.len(), (target_w as usize) * (target_h as usize) * 3);
    let content_hash = hash_rgb_image(target_w, target_h, &raw_rgb);
    Ok(DecodedImage {
        rgb_bytes: Arc::from(raw_rgb),
        width: target_w,
        height: target_h,
        wm,
        hm,
        content_hash,
    })
}

/// Computes SHA-256 over `(width_le, height_le, rgb_bytes)` for collision-free
/// prefix-cache identity.
pub fn hash_rgb_image(width: u32, height: u32, rgb: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(&width.to_le_bytes());
    h.update(&height.to_le_bytes());
    h.update(rgb);
    h.finalize()
}

/// Compact FIPS 180-4 SHA-256 (zero external dependencies).
pub(crate) struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    pub(crate) fn new() -> Self {
        Self {
            state: Self::H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let blk = self.buf;
            Self::compress(&mut self.state, &blk);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        Self::compress(&mut self.state, &blk);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgb, RgbImage};

    fn nemochonk_cfg() -> VisionConfig {
        VisionConfig {
            patch_size: 14,
            spatial_merge_size: 2,
            longest_edge: 1540,
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
        }
    }

    fn encode_png_data_url(w: u32, h: u32, rgb: [u8; 3]) -> String {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        let mut buf = Cursor::new(Vec::new());
        img.write_to(&mut buf, ImageFormat::Png).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(buf.into_inner());
        format!("data:image/png;base64,{b64}")
    }

    #[test]
    fn pixtral_target_dims_match_processor() {
        let cfg = nemochonk_cfg();
        assert_eq!(cfg.target_dims(1920, 1080).unwrap(), (1540, 868, 55, 31));
        assert_eq!(cfg.target_dims(56, 56).unwrap(), (56, 56, 2, 2));
        assert_eq!(cfg.target_dims(10, 10).unwrap(), (28, 28, 1, 1));
        assert_eq!(cfg.target_dims(1540, 1540).unwrap(), (1540, 1540, 55, 55));
        assert_eq!(cfg.target_dims(3000, 3000).unwrap(), (1540, 1540, 55, 55));
        assert_eq!(cfg.target_dims(30, 85).unwrap(), (56, 112, 2, 4));
        assert!(cfg.target_dims(0, 100).is_err());
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        let digest = |msg: &[u8]| {
            let mut h = Sha256::new();
            h.update(msg);
            h.finalize()
        };
        // Empty string
        assert_eq!(
            digest(b""),
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14,
                0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24,
                0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c,
                0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
            ]
        );
        // "abc"
        assert_eq!(
            digest(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
                0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
                0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
                0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
            ]
        );
        // 55 bytes (boundary right before extra padding block)
        assert_eq!(
            digest(&[b'a'; 55]),
            [
                0x9f, 0x43, 0x90, 0xf8, 0xd3, 0x0c, 0x2d, 0xd9,
                0x2e, 0xc9, 0xf0, 0x95, 0xb6, 0x5e, 0x2b, 0x9a,
                0xe9, 0xb0, 0xa9, 0x25, 0xa5, 0x25, 0x8e, 0x24,
                0x1c, 0x9f, 0x1e, 0x91, 0x0f, 0x73, 0x43, 0x18,
            ]
        );
        // 56 bytes (NIST multi-block vector forcing second padding block)
        assert_eq!(
            digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            [
                0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8,
                0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60, 0x39,
                0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67,
                0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1,
            ]
        );
        // 64 bytes (exact block multiple)
        assert_eq!(
            digest(&[b'a'; 64]),
            [
                0xff, 0xe0, 0x54, 0xfe, 0x7a, 0xe0, 0xcb, 0x6d,
                0xc6, 0x5c, 0x3a, 0xf9, 0xb6, 0x1d, 0x52, 0x09,
                0xf4, 0x39, 0x85, 0x1d, 0xb4, 0x3d, 0x0b, 0xa5,
                0x99, 0x73, 0x37, 0xdf, 0x15, 0x46, 0x68, 0xeb,
            ]
        );
    }

    #[test]
    fn composites_rgba_alpha_onto_white() {
        let cfg = nemochonk_cfg();
        // Transparent black [0, 0, 0, 0] must become white [255, 255, 255], not black.
        let mut rgba = RgbaImage::from_pixel(28, 28, image::Rgba([0, 0, 0, 0]));
        rgba.put_pixel(0, 0, image::Rgba([0, 0, 0, 255]));
        rgba.put_pixel(1, 0, image::Rgba([0, 0, 0, 128]));
        let mut buf = Cursor::new(Vec::new());
        rgba.write_to(&mut buf, ImageFormat::Png).unwrap();
        let dec = decode_image_bytes(&buf.into_inner(), &cfg).unwrap();
        assert_eq!((dec.width, dec.height), (28, 28));
        assert_eq!(&dec.rgb_bytes[0..3], &[0, 0, 0]);
        assert!((126..=128).contains(&dec.rgb_bytes[3]));
        assert_eq!(&dec.rgb_bytes[6..9], &[255, 255, 255]);
    }

    #[test]
    fn applies_exif_orientation_rotate_90_cw() {
        let cfg = nemochonk_cfg();
        // Encode a 56x28 JPEG and inject an APP1 EXIF Orientation=6 (Rotate 90 CW) segment
        // immediately after SOI (0xFF 0xD8); decoded image must become 28x56.
        let img = RgbImage::from_pixel(56, 28, Rgb([20, 40, 200]));
        let mut raw = Cursor::new(Vec::new());
        img.write_to(&mut raw, ImageFormat::Jpeg).unwrap();
        let jpeg = raw.into_inner();
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);

        // Minimal little-endian TIFF EXIF with 1 IFD0 entry: tag 0x0112 (Orientation), type SHORT(3), count 1, value 6.
        let exif_payload: &[u8] = &[
            b'E', b'x', b'i', b'f', 0x00, 0x00, // Exif header
            b'I', b'I', 0x2A, 0x00,             // Little-endian TIFF
            0x08, 0x00, 0x00, 0x00,             // IFD0 offset = 8
            0x01, 0x00,                         // 1 entry
            0x12, 0x01,                         // Tag 0x0112 (Orientation)
            0x03, 0x00,                         // Type SHORT
            0x01, 0x00, 0x00, 0x00,             // Count 1
            0x06, 0x00, 0x00, 0x00,             // Value 6 (Rotate 90 CW)
            0x00, 0x00, 0x00, 0x00,             // Next IFD = 0
        ];
        let seg_len = (exif_payload.len() + 2) as u16;
        let mut with_exif = Vec::with_capacity(jpeg.len() + exif_payload.len() + 4);
        with_exif.extend_from_slice(&jpeg[0..2]);
        with_exif.extend_from_slice(&[0xFF, 0xE1]);
        with_exif.extend_from_slice(&seg_len.to_be_bytes());
        with_exif.extend_from_slice(exif_payload);
        with_exif.extend_from_slice(&jpeg[2..]);

        let dec = decode_image_bytes(&with_exif, &cfg).unwrap();
        assert_eq!((dec.width, dec.height, dec.wm, dec.hm), (28, 56, 1, 2));
    }

    #[test]
    fn exact_20mib_base64_and_case_insensitive_scheme() {
        let cfg = nemochonk_cfg();
        // Upper-case DATA:IMAGE/PNG;BASE64,... must be accepted.
        let url = encode_png_data_url(28, 28, [10, 20, 30])
            .replacen("data:image/png;base64,", "DATA:IMAGE/PNG;BASE64,", 1);
        assert!(decode_data_url_image(&url, &cfg).is_ok());

        // Empty MIME subtype and non-final ;base64 must be rejected.
        assert!(matches!(
            decode_data_url_image("data:image/;base64,AAAA", &cfg),
            Err(VisionError::Unsupported(_))
        ));
        assert!(matches!(
            decode_data_url_image("data:image/png;base64;extra=1,AAAA", &cfg),
            Err(VisionError::Unsupported(_))
        ));

        // Exact 20 MiB raw payload passes the base64/decoded size guard (fails only on image format).
        let exact = vec![0u8; MAX_DECODED_IMAGE_BYTES];
        let b64_exact = base64::engine::general_purpose::STANDARD.encode(&exact);
        let err_exact = decode_data_url_image(&format!("data:image/png;base64,{b64_exact}"), &cfg)
            .unwrap_err()
            .to_string();
        assert!(!err_exact.contains("exceeds limit"), "unexpected size rejection: {err_exact}");

        // 20 MiB + 1 byte is rejected by the size guard.
        let over = vec![0u8; MAX_DECODED_IMAGE_BYTES + 1];
        let b64_over = base64::engine::general_purpose::STANDARD.encode(&over);
        let err_over = decode_data_url_image(&format!("data:image/png;base64,{b64_over}"), &cfg)
            .unwrap_err()
            .to_string();
        assert!(err_over.contains("exceeds limit"), "expected size rejection: {err_over}");
    }

    #[test]
    fn decodes_resizes_and_hashes_data_url() {
        let cfg = nemochonk_cfg();
        let red_url = encode_png_data_url(20, 40, [220, 10, 20]);
        let blue_url = encode_png_data_url(20, 40, [10, 20, 220]);

        let red = decode_data_url_image(&red_url, &cfg).unwrap();
        let blue = decode_data_url_image(&blue_url, &cfg).unwrap();
        assert_eq!((red.width, red.height, red.wm, red.hm), (28, 56, 1, 2));
        assert_eq!(red.token_span(), 4); // 2 * (1 + 1)
        assert_eq!(red.rgb_bytes.len(), 28 * 56 * 3);
        assert_ne!(red.content_hash, blue.content_hash);
        // Same image produces identical hash.
        let red2 = decode_data_url_image(&red_url, &cfg).unwrap();
        assert_eq!(red.content_hash, red2.content_hash);
    }

    #[test]
    fn rejects_remote_and_malformed_urls() {
        let cfg = nemochonk_cfg();
        assert!(matches!(
            decode_data_url_image("https://example.com/a.png", &cfg),
            Err(VisionError::Unsupported(_))
        ));
        assert!(matches!(
            decode_data_url_image("file:///etc/passwd", &cfg),
            Err(VisionError::Unsupported(_))
        ));
        // Byte 5 lies inside a character.
        for url in ["äöü.png", "data\u{e9},xx", "dat"] {
            assert!(matches!(decode_data_url_image(url, &cfg), Err(VisionError::Unsupported(_))), "{url}");
        }
        assert!(matches!(
            decode_data_url_image("data:text/plain;base64,AAAA", &cfg),
            Err(VisionError::Unsupported(_))
        ));
        assert!(matches!(
            decode_data_url_image("data:image/png;base64,!!!notbase64!!!", &cfg),
            Err(VisionError::Invalid(_))
        ));
        assert!(matches!(
            decode_data_url_image("data:image/png;base64,AAAA", &cfg),
            Err(VisionError::Invalid(_))
        ));
    }
}
