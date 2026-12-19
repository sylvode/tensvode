//! Pure-Rust zero-dependency image decoder & preprocessor for multimodal vision pipelines.
//!
//! Supports:
//! - PNG (8-bit RGB, RGBA, Grayscale, Grayscale+Alpha, Indexed `PLTE`, full RFC 1950/1951
//!   Zlib/DEFLATE decompression and all 5 PNG scanline filters)
//! - BMP (uncompressed 24-bit BGR and 32-bit BGRA, bottom-up or top-down)
//! - PPM / PGM (`P6` binary RGB, `P5` binary Grayscale, `P3` ASCII RGB)
//! - Base64 `data:image/...;base64,...` data URI decoding for OpenAI `image_url` requests
//! - Aspect-preserving bilinear resize aligned to `patch_size * spatial_merge_size`

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};

/// Decoded 8-bit sRGB image buffer (row-major `[height, width, 3]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedRgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl DecodedRgbImage {
    /// Loads and decodes a PNG, BMP, or PPM/PGM image from disk.
    pub fn from_file(path: &Path) -> CoreResult<Self> {
        let bytes = std::fs::read(path).map_err(|e| {
            CoreError::IoError(format!("failed to read image {}: {e}", path.display()))
        })?;
        Self::from_bytes(&bytes)
    }

    /// Decodes an image from raw file bytes (auto-detects PNG, BMP, PPM/PGM by magic header).
    pub fn from_bytes(bytes: &[u8]) -> CoreResult<Self> {
        if bytes.len() >= 8 && bytes[..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
            return decode_png(bytes);
        }
        if bytes.len() >= 54 && bytes[0] == b'B' && bytes[1] == b'M' {
            return decode_bmp(bytes);
        }
        if bytes.len() >= 3
            && bytes[0] == b'P'
            && matches!(bytes[1], b'3' | b'5' | b'6')
            && bytes[2].is_ascii_whitespace()
        {
            return decode_pnm(bytes);
        }
        Err(CoreError::Unsupported(
            "unsupported image format (supported pure-Rust formats: PNG, BMP, PPM/PGM)",
        ))
    }

    /// Decodes an OpenAI `image_url` value: either a `data:image/...;base64,<payload>` URI,
    /// a `file://` URI, or a local filesystem path.
    pub fn from_image_url_or_path(url_or_path: &str) -> CoreResult<Self> {
        let trimmed = url_or_path.trim();
        if let Some(rest) = trimmed.strip_prefix("data:") {
            let Some((_, b64_part)) = rest.split_once(";base64,") else {
                return Err(CoreError::InvalidLayout(
                    "data URI must use ;base64, encoding",
                ));
            };
            let raw = decode_base64(b64_part)?;
            return Self::from_bytes(&raw);
        }
        if let Some(local) = trimmed.strip_prefix("file://") {
            return Self::from_file(Path::new(local));
        }
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            return Err(CoreError::Unsupported(
                "remote HTTP(S) image URLs are disabled in offline mode; pass a local file path or base64 data URI",
            ));
        }
        Self::from_file(Path::new(trimmed))
    }

    /// Resizes the image using bilinear interpolation so both dimensions are positive multiples
    /// of `align` and do not exceed `max_side`, preserving aspect ratio.
    #[must_use]
    pub fn resize_aligned(&self, max_side: usize, align: usize) -> Self {
        let align = align.max(1);
        let max_side = max_side.max(align);
        let max_dim = self.width.max(self.height).max(1);
        let scale = if max_dim > max_side {
            (max_side as f64) / (max_dim as f64)
        } else {
            1.0
        };
        let target_w = round_to_multiple(
            (self.width as f64 * scale).round() as usize,
            align,
            max_side,
        );
        let target_h = round_to_multiple(
            (self.height as f64 * scale).round() as usize,
            align,
            max_side,
        );
        if target_w == self.width && target_h == self.height {
            return self.clone();
        }
        self.resize_bilinear(target_w, target_h)
    }

    /// Resizes the image to exact `(new_w, new_h)` via bilinear filtering.
    #[must_use]
    pub fn resize_bilinear(&self, new_w: usize, new_h: usize) -> Self {
        let new_w = new_w.max(1);
        let new_h = new_h.max(1);
        let mut out = vec![0_u8; new_w * new_h * 3];
        let sx = (self.width as f32) / (new_w as f32);
        let sy = (self.height as f32) / (new_h as f32);

        for dy in 0..new_h {
            let fy = ((dy as f32 + 0.5) * sy - 0.5).clamp(0.0, (self.height - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let wy = fy - (y0 as f32);
            for dx in 0..new_w {
                let fx = ((dx as f32 + 0.5) * sx - 0.5).clamp(0.0, (self.width - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let wx = fx - (x0 as f32);

                let i00 = (y0 * self.width + x0) * 3;
                let i01 = (y0 * self.width + x1) * 3;
                let i10 = (y1 * self.width + x0) * 3;
                let i11 = (y1 * self.width + x1) * 3;
                let dst = (dy * new_w + dx) * 3;
                for c in 0..3 {
                    let top = f32::from(self.rgb[i00 + c]) * (1.0 - wx)
                        + f32::from(self.rgb[i01 + c]) * wx;
                    let bot = f32::from(self.rgb[i10 + c]) * (1.0 - wx)
                        + f32::from(self.rgb[i11 + c]) * wx;
                    let val = top * (1.0 - wy) + bot * wy;
                    out[dst + c] = val.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self {
            width: new_w,
            height: new_h,
            rgb: out,
        }
    }

    /// Converts sRGB `[0..255]` bytes into normalized CHW `f32` (`(v / 255.0 - mean) / std`).
    #[must_use]
    pub fn to_normalized_chw(&self, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
        let hw = self.width * self.height;
        let mut chw = vec![0.0_f32; 3 * hw];
        for idx in 0..hw {
            let p = idx * 3;
            for c in 0..3 {
                let v = f32::from(self.rgb[p + c]) / 255.0_f32;
                chw[c * hw + idx] = (v - mean[c]) / std[c];
            }
        }
        chw
    }

    /// Checked bilinear resize validating positive non-overflowing output dimensions and exact
    /// source RGB buffer length (D24A).
    pub fn resize_bilinear_checked(&self, new_w: usize, new_h: usize) -> CoreResult<Self> {
        if self.width == 0 || self.height == 0 || new_w == 0 || new_h == 0 {
            return Err(CoreError::InvalidLayout(
                "vision bilinear resize requires positive source and target dimensions",
            ));
        }
        let expected_src = self
            .width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(3))
            .ok_or(CoreError::InvalidLayout("source image size overflow"))?;
        if self.rgb.len() != expected_src {
            return Err(CoreError::InvalidLayout(
                "source RGB buffer length does not match width * height * 3",
            ));
        }
        let _expected_dst = new_w
            .checked_mul(new_h)
            .and_then(|n| n.checked_mul(3))
            .ok_or(CoreError::InvalidLayout("target image size overflow"))?;
        Ok(self.resize_bilinear(new_w, new_h))
    }

    /// Checked CHW normalization rejecting non-finite mean/std or non-positive std (D24A).
    pub fn to_normalized_chw_checked(&self, mean: [f32; 3], std: [f32; 3]) -> CoreResult<Vec<f32>> {
        if !mean.iter().all(|v| v.is_finite()) || !std.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(CoreError::Config(
                "vision CHW normalization requires finite mean and finite positive std",
            ));
        }
        let expected = self
            .width
            .checked_mul(self.height)
            .and_then(|n| n.checked_mul(3))
            .ok_or(CoreError::InvalidLayout("vision CHW size overflow"))?;
        if self.rgb.len() != expected {
            return Err(CoreError::InvalidLayout(
                "vision RGB buffer length mismatch",
            ));
        }
        Ok(self.to_normalized_chw(mean, std))
    }
}

fn round_to_multiple(val: usize, align: usize, max_side: usize) -> usize {
    let rounded = ((val + align / 2) / align).max(1) * align;
    let capped = (max_side / align).max(1) * align;
    rounded.min(capped)
}

/// Decodes standard Base64 (ignoring ASCII whitespace).
pub fn decode_base64(input: &str) -> CoreResult<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = [0_u8; 4];
    let mut n = 0_usize;
    let mut pad = 0_usize;
    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => return Err(CoreError::InvalidLayout("invalid base64 character")),
        };
        buf[n] = val;
        n += 1;
        if n == 4 {
            let triple = (u32::from(buf[0]) << 18)
                | (u32::from(buf[1]) << 12)
                | (u32::from(buf[2]) << 6)
                | u32::from(buf[3]);
            out.push(((triple >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((triple >> 8) & 0xFF) as u8);
            }
            if pad < 1 {
                out.push((triple & 0xFF) as u8);
            }
            n = 0;
            pad = 0;
        }
    }
    if n != 0 {
        return Err(CoreError::InvalidLayout("truncated base64 input"));
    }
    Ok(out)
}

// --- PPM / PGM Decoder ---

fn decode_pnm(bytes: &[u8]) -> CoreResult<DecodedRgbImage> {
    let kind = bytes[1];
    let mut pos = 2_usize;
    let next_tok = |pos: &mut usize| -> CoreResult<String> {
        loop {
            while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < bytes.len() && bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
            *pos += 1;
        }
        if *pos == start {
            return Err(CoreError::ArtifactCorrupted("unexpected EOF in PNM header"));
        }
        std::str::from_utf8(&bytes[start..*pos])
            .map(str::to_string)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in PNM header"))
    };

    let width: usize = next_tok(&mut pos)?
        .parse()
        .map_err(|_| CoreError::ArtifactCorrupted("invalid PNM width"))?;
    let height: usize = next_tok(&mut pos)?
        .parse()
        .map_err(|_| CoreError::ArtifactCorrupted("invalid PNM height"))?;
    let maxval: usize = next_tok(&mut pos)?
        .parse()
        .map_err(|_| CoreError::ArtifactCorrupted("invalid PNM maxval"))?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 255 {
        return Err(CoreError::InvalidLayout(
            "unsupported PNM dimensions or maxval",
        ));
    }
    if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let npix = width
        .checked_mul(height)
        .ok_or(CoreError::InvalidLayout("PNM pixel count overflow"))?;
    let mut rgb = Vec::with_capacity(npix * 3);
    match kind {
        b'6' => {
            let need = npix * 3;
            if bytes.len().saturating_sub(pos) < need {
                return Err(CoreError::ArtifactCorrupted("truncated P6 pixel data"));
            }
            rgb.extend_from_slice(&bytes[pos..pos + need]);
        }
        b'5' => {
            if bytes.len().saturating_sub(pos) < npix {
                return Err(CoreError::ArtifactCorrupted("truncated P5 pixel data"));
            }
            for &g in &bytes[pos..pos + npix] {
                rgb.extend_from_slice(&[g, g, g]);
            }
        }
        b'3' => {
            for _ in 0..(npix * 3) {
                let v: u8 = next_tok(&mut pos)?
                    .parse()
                    .map_err(|_| CoreError::ArtifactCorrupted("invalid P3 sample"))?;
                rgb.push(v);
            }
        }
        _ => return Err(CoreError::Unsupported("unsupported PNM magic")),
    }
    Ok(DecodedRgbImage { width, height, rgb })
}

// --- BMP Decoder (24-bit BGR / 32-bit BGRA uncompressed) ---

fn decode_bmp(bytes: &[u8]) -> CoreResult<DecodedRgbImage> {
    let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    if dib_size < 40 {
        return Err(CoreError::Unsupported("unsupported BMP DIB header"));
    }
    let width_i = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
    let height_i = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
    let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
    let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
    if width_i <= 0 || height_i == 0 || compression != 0 || !matches!(bpp, 24 | 32) {
        return Err(CoreError::Unsupported(
            "BMP decoder supports uncompressed 24-bit and 32-bit images",
        ));
    }
    let width = width_i as usize;
    let top_down = height_i < 0;
    let height = height_i.unsigned_abs() as usize;
    let bytes_per_px = usize::from(bpp / 8);
    let row_stride = (width * bytes_per_px + 3) & !3;
    if data_off + row_stride * height > bytes.len() {
        return Err(CoreError::ArtifactCorrupted("truncated BMP pixel buffer"));
    }
    let mut rgb = vec![0_u8; width * height * 3];
    for y in 0..height {
        let src_row = if top_down { y } else { height - 1 - y };
        let row = &bytes[data_off + src_row * row_stride..data_off + (src_row + 1) * row_stride];
        for x in 0..width {
            let s = x * bytes_per_px;
            let d = (y * width + x) * 3;
            rgb[d] = row[s + 2];
            rgb[d + 1] = row[s + 1];
            rgb[d + 2] = row[s];
        }
    }
    Ok(DecodedRgbImage { width, height, rgb })
}

// --- Pure-Rust PNG + RFC 1950/1951 Zlib/DEFLATE Decoder ---

fn decode_png(bytes: &[u8]) -> CoreResult<DecodedRgbImage> {
    let mut pos = 8_usize;
    let mut width = 0_usize;
    let mut height = 0_usize;
    let mut bit_depth = 0_u8;
    let mut color_type = 0_u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or(CoreError::ArtifactCorrupted("PNG chunk length overflow"))?;
        if data_end + 4 > bytes.len() {
            return Err(CoreError::ArtifactCorrupted("truncated PNG chunk"));
        }
        let data = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err(CoreError::ArtifactCorrupted("invalid PNG IHDR"));
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
                bit_depth = data[8];
                color_type = data[9];
                if data[10] != 0 || data[11] != 0 || data[12] != 0 {
                    return Err(CoreError::Unsupported(
                        "interlaced or non-standard PNG compression is unsupported",
                    ));
                }
            }
            b"PLTE" => {
                for chunk in data.chunks_exact(3) {
                    palette.push([chunk[0], chunk[1], chunk[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }

    if width == 0 || height == 0 || bit_depth != 8 {
        return Err(CoreError::Unsupported(
            "PNG decoder supports 8-bit non-interlaced images",
        ));
    }
    let bpp = match color_type {
        0 | 3 => 1_usize,
        2 => 3_usize,
        4 => 2_usize,
        6 => 4_usize,
        _ => return Err(CoreError::Unsupported("unsupported PNG color type")),
    };
    let raw = inflate_zlib(&idat)?;
    let stride = width * bpp;
    let expected = height * (stride + 1);
    if raw.len() < expected {
        return Err(CoreError::ArtifactCorrupted("PNG IDAT decompressed short"));
    }

    let mut prev = vec![0_u8; stride];
    let mut cur = vec![0_u8; stride];
    let mut rgb = Vec::with_capacity(width * height * 3);

    for y in 0..height {
        let row_in = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filter = row_in[0];
        let src = &row_in[1..];
        for i in 0..stride {
            let a = if i >= bpp { cur[i - bpp] } else { 0 };
            let b = prev[i];
            let c = if i >= bpp { prev[i - bpp] } else { 0 };
            let recon = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(a),
                2 => src[i].wrapping_add(b),
                3 => src[i].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => src[i].wrapping_add(paeth_predictor(a, b, c)),
                _ => return Err(CoreError::ArtifactCorrupted("unknown PNG filter byte")),
            };
            cur[i] = recon;
        }
        match color_type {
            0 => {
                for &g in &cur {
                    rgb.extend_from_slice(&[g, g, g]);
                }
            }
            2 => rgb.extend_from_slice(&cur),
            3 => {
                for &idx in &cur {
                    let px = palette.get(usize::from(idx)).copied().unwrap_or([0, 0, 0]);
                    rgb.extend_from_slice(&px);
                }
            }
            4 => {
                for px in cur.chunks_exact(2) {
                    rgb.extend_from_slice(&[px[0], px[0], px[0]]);
                }
            }
            6 => {
                for px in cur.chunks_exact(4) {
                    rgb.extend_from_slice(&[px[0], px[1], px[2]]);
                }
            }
            _ => {}
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    Ok(DecodedRgbImage { width, height, rgb })
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure(&mut self, n: u8) -> CoreResult<()> {
        while self.bit_cnt < n {
            let b = *self
                .data
                .get(self.byte_pos)
                .ok_or(CoreError::ArtifactCorrupted(
                    "unexpected EOF in DEFLATE stream",
                ))?;
            self.byte_pos += 1;
            self.bit_buf |= u32::from(b) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u8) -> CoreResult<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = self.bit_buf & ((1_u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_u16_le_aligned(&mut self) -> CoreResult<u16> {
        self.align_byte();
        let lo = self.read_bits(8)?;
        let hi = self.read_bits(8)?;
        Ok((lo | (hi << 8)) as u16)
    }
}

struct HuffTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTree {
    fn build(lengths: &[u8]) -> CoreResult<Self> {
        let mut counts = [0_u16; 16];
        for &len in lengths {
            if len >= 16 {
                return Err(CoreError::ArtifactCorrupted("DEFLATE code length > 15"));
            }
            if len > 0 {
                counts[usize::from(len)] += 1;
            }
        }
        let mut offsets = [0_u16; 16];
        let mut sum = 0_u16;
        for bits in 1..16 {
            offsets[bits] = sum;
            sum = sum
                .checked_add(counts[bits])
                .ok_or(CoreError::ArtifactCorrupted(
                    "Huffman symbol count overflow",
                ))?;
        }
        let mut symbols = vec![0_u16; usize::from(sum)];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[usize::from(len)]);
                symbols[idx] = sym as u16;
                offsets[usize::from(len)] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> CoreResult<u16> {
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let cnt = i32::from(self.counts[len]);
            if code - cnt < first {
                return self
                    .symbols
                    .get((index + (code - first)) as usize)
                    .copied()
                    .ok_or(CoreError::ArtifactCorrupted("invalid Huffman code"));
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err(CoreError::ArtifactCorrupted("Huffman decode exhausted"))
    }
}

fn inflate_zlib(zlib: &[u8]) -> CoreResult<Vec<u8>> {
    if zlib.len() < 6 {
        return Err(CoreError::ArtifactCorrupted("zlib stream too short"));
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0 {
        return Err(CoreError::ArtifactCorrupted("invalid zlib header"));
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    let mut br = BitReader::new(&zlib[start..]);
    let mut out = Vec::new();

    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = usize::from(br.read_u16_le_aligned()?);
                let nlen = usize::from(br.read_u16_le_aligned()?);
                if (len ^ 0xFFFF) != nlen {
                    return Err(CoreError::ArtifactCorrupted("corrupt stored DEFLATE block"));
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit_tree, dist_tree) = if btype == 1 {
                    let mut lit_lens = vec![0_u8; 288];
                    for b in &mut lit_lens[0..144] {
                        *b = 8;
                    }
                    for b in &mut lit_lens[144..256] {
                        *b = 9;
                    }
                    for b in &mut lit_lens[256..280] {
                        *b = 7;
                    }
                    for b in &mut lit_lens[280..288] {
                        *b = 8;
                    }
                    (HuffTree::build(&lit_lens)?, HuffTree::build(&[5_u8; 32])?)
                } else {
                    let hlit = (br.read_bits(5)? as usize) + 257;
                    let hdist = (br.read_bits(5)? as usize) + 1;
                    let hclen = (br.read_bits(4)? as usize) + 4;
                    let mut cl_lens = [0_u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tree = HuffTree::build(&cl_lens)?;
                    let total = hlit + hdist;
                    let mut lens = Vec::with_capacity(total);
                    while lens.len() < total {
                        let sym = cl_tree.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens
                                    .last()
                                    .ok_or(CoreError::ArtifactCorrupted("repeat with no prev"))?;
                                let rep = (br.read_bits(2)? as usize) + 3;
                                for _ in 0..rep {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let rep = (br.read_bits(3)? as usize) + 3;
                                lens.resize(lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = (br.read_bits(7)? as usize) + 11;
                                lens.resize(lens.len() + rep, 0);
                            }
                            _ => return Err(CoreError::ArtifactCorrupted("invalid code len sym")),
                        }
                    }
                    if lens.len() < total {
                        return Err(CoreError::ArtifactCorrupted("DEFLATE tree lengths short"));
                    }
                    (
                        HuffTree::build(&lens[..hlit])?,
                        HuffTree::build(&lens[hlit..hlit + hdist])?,
                    )
                };

                loop {
                    let sym = lit_tree.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = usize::from(sym) - 257;
                        if li >= LEN_BASE.len() {
                            return Err(CoreError::ArtifactCorrupted("invalid DEFLATE length sym"));
                        }
                        let length =
                            usize::from(LEN_BASE[li]) + (br.read_bits(LEN_EXTRA[li])? as usize);
                        let di = usize::from(dist_tree.decode(&mut br)?);
                        if di >= DIST_BASE.len() {
                            return Err(CoreError::ArtifactCorrupted("invalid DEFLATE dist sym"));
                        }
                        let dist =
                            usize::from(DIST_BASE[di]) + (br.read_bits(DIST_EXTRA[di])? as usize);
                        if dist == 0 || dist > out.len() {
                            return Err(CoreError::ArtifactCorrupted(
                                "DEFLATE back-ref out of bounds",
                            ));
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err(CoreError::ArtifactCorrupted("reserved DEFLATE block type")),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFF_u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let mut a = 1_u32;
        let mut b = 0_u32;
        for &x in data {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn make_stored_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
        let mut png = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]| {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(tag);
            out.extend_from_slice(data);
            let c = crc32(&out[start..]);
            out.extend_from_slice(&c.to_be_bytes());
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        push_chunk(&mut png, b"IHDR", &ihdr);

        let mut raw = Vec::new();
        for y in 0..(h as usize) {
            raw.push(0); // filter None
            let off = y * (w as usize) * 3;
            raw.extend_from_slice(&rgb[off..off + (w as usize) * 3]);
        }
        let mut zlib = vec![0x78, 0x01, 0x01]; // stored final block
        let len = raw.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&raw);
        zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn decodes_ppm_png_base64_and_resizes_aligned() {
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        let px = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        ppm.extend_from_slice(&px);
        let img = DecodedRgbImage::from_bytes(&ppm).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.rgb, px);

        let png = make_stored_png_rgb(2, 2, &px);
        let png_img = DecodedRgbImage::from_bytes(&png).unwrap();
        assert_eq!(png_img, img);

        let resized = img.resize_aligned(120, 40);
        assert_eq!(resized.width, 40);
        assert_eq!(resized.height, 40);
        assert_eq!(resized.rgb.len(), 40 * 40 * 3);

        let chw = resized.to_normalized_chw([0.5; 3], [0.5; 3]);
        assert_eq!(chw.len(), 3 * 40 * 40);
        assert!(chw.iter().all(|v| (-1.01..=1.01).contains(v)));

        // Base64 roundtrip
        let raw = decode_base64("SGVsbG8=").unwrap();
        assert_eq!(raw, b"Hello");
    }
}
