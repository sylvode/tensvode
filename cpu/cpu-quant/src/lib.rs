//! `tensvode-cpu-quant` — Complete block quantization, dequantization, and fused quantized GEMV/GEMM
//! for `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, and `NF4`.

use tensvode_core_dtype::{QuantFormat, f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cpu_simd::dispatch_dot_i8;

/// Canonical 16-level NormalFloat4 (`NF4`) information-theoretically optimal quantile table for `N(0, 1)` weights.
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_04,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// Quantizes a multiple-of-32 `f32` slice into `Q80` blocks (4B `f32` scale + 32 `i8` values = 36B).
pub fn quantize_q8_0(src: &[f32]) -> CoreResult<Vec<u8>> {
    let blk = QuantFormat::Q80.elements_per_block();
    if src.len() % blk != 0 {
        return Err(CoreError::InvalidLayout(
            "Q80 source length must be a multiple of 32",
        ));
    }
    let mut out = Vec::with_capacity((src.len() / blk) * QuantFormat::Q80.bytes_per_block());
    for chunk in src.chunks_exact(blk) {
        let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        out.extend_from_slice(&scale.to_le_bytes());
        for &v in chunk {
            let q = if scale == 0.0 {
                0_i8
            } else {
                (v / scale).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

pub fn dequantize_q8_0(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if !QuantFormat::Q80.validate_block_storage(num_elements, 0, raw.len()) {
        return Err(CoreError::InvalidLayout("invalid Q80 block buffer size"));
    }
    let blk = QuantFormat::Q80.elements_per_block();
    let blk_bytes = QuantFormat::Q80.bytes_per_block();
    let mut out = Vec::with_capacity(num_elements);
    for b in 0..(num_elements / blk) {
        let off = b * blk_bytes;
        let scale = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        for i in 0..blk {
            out.push(f32::from(raw[off + 4 + i] as i8) * scale);
        }
    }
    Ok(out)
}

/// Quantizes a multiple-of-32 `f32` slice into `Q40` blocks (4B `f32` scale + 16B unsigned-4bit offset-8 nibbles = 20B).
pub fn quantize_q4_0(src: &[f32]) -> CoreResult<Vec<u8>> {
    let blk = QuantFormat::Q40.elements_per_block();
    if src.len() % blk != 0 {
        return Err(CoreError::InvalidLayout(
            "Q40 source length must be a multiple of 32",
        ));
    }
    let mut out = Vec::with_capacity((src.len() / blk) * QuantFormat::Q40.bytes_per_block());
    for chunk in src.chunks_exact(blk) {
        let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
        out.extend_from_slice(&scale.to_le_bytes());
        for i in 0..16 {
            let q0 = if scale == 0.0 {
                8_u8
            } else {
                ((chunk[i] / scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8
            };
            let q1 = if scale == 0.0 {
                8_u8
            } else {
                ((chunk[i + 16] / scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8
            };
            out.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
        }
    }
    Ok(out)
}

pub fn dequantize_q4_0(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if !QuantFormat::Q40.validate_block_storage(num_elements, 0, raw.len()) {
        return Err(CoreError::InvalidLayout("invalid Q40 block buffer size"));
    }
    let blk = QuantFormat::Q40.elements_per_block();
    let blk_bytes = QuantFormat::Q40.bytes_per_block();
    let mut out = vec![0.0_f32; num_elements];
    for b in 0..(num_elements / blk) {
        let off = b * blk_bytes;
        let scale = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let dst = &mut out[b * blk..(b + 1) * blk];
        for i in 0..16 {
            let byte = raw[off + 4 + i];
            let q0 = i32::from(byte & 0x0f) - 8;
            let q1 = i32::from((byte >> 4) & 0x0f) - 8;
            dst[i] = (q0 as f32) * scale;
            dst[i + 16] = (q1 as f32) * scale;
        }
    }
    Ok(out)
}

/// Quantizes a multiple-of-64 `f32` slice into `NF4` blocks (4B `f32` absmax + 32B 4-bit codebook indices = 36B).
pub fn quantize_nf4(src: &[f32]) -> CoreResult<Vec<u8>> {
    let blk = QuantFormat::Nf4.elements_per_block();
    if src.len() % blk != 0 {
        return Err(CoreError::InvalidLayout(
            "NF4 source length must be a multiple of 64",
        ));
    }
    let mut out = Vec::with_capacity((src.len() / blk) * QuantFormat::Nf4.bytes_per_block());
    for chunk in src.chunks_exact(blk) {
        let absmax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        out.extend_from_slice(&absmax.to_le_bytes());
        for pair in chunk.chunks_exact(2) {
            let idx0 = nearest_nf4_index(if absmax == 0.0 { 0.0 } else { pair[0] / absmax });
            let idx1 = nearest_nf4_index(if absmax == 0.0 { 0.0 } else { pair[1] / absmax });
            out.push((idx0 & 0x0f) | ((idx1 & 0x0f) << 4));
        }
    }
    Ok(out)
}

pub fn dequantize_nf4(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if !QuantFormat::Nf4.validate_block_storage(num_elements, 0, raw.len()) {
        return Err(CoreError::InvalidLayout("invalid NF4 block buffer size"));
    }
    let blk = QuantFormat::Nf4.elements_per_block();
    let blk_bytes = QuantFormat::Nf4.bytes_per_block();
    let mut out = Vec::with_capacity(num_elements);
    for b in 0..(num_elements / blk) {
        let off = b * blk_bytes;
        let absmax = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        for i in 0..32 {
            let byte = raw[off + 4 + i];
            out.push(NF4_CODEBOOK[(byte & 0x0f) as usize] * absmax);
            out.push(NF4_CODEBOOK[((byte >> 4) & 0x0f) as usize] * absmax);
        }
    }
    Ok(out)
}

fn nearest_nf4_index(norm_val: f32) -> u8 {
    let mut best_idx = 0_u8;
    let mut best_err = f32::INFINITY;
    for (idx, &code) in NF4_CODEBOOK.iter().enumerate() {
        let err = (norm_val - code).abs();
        if err < best_err {
            best_err = err;
            best_idx = idx as u8;
        }
    }
    best_idx
}

/// Quantizes a multiple-of-256 `f32` slice into GGUF `Q4_K` 144-byte superblocks:
/// `[d: f16 (2B), dmin: f16 (2B), packed_6bit_scales_mins: 12B, qs: 128B]`.
pub fn quantize_q4_k(src: &[f32]) -> CoreResult<Vec<u8>> {
    let blk = QuantFormat::Q4K.elements_per_block();
    if src.len() % blk != 0 {
        return Err(CoreError::InvalidLayout(
            "Q4_K source length must be a multiple of 256",
        ));
    }
    let mut out = Vec::with_capacity((src.len() / blk) * QuantFormat::Q4K.bytes_per_block());
    for super_chunk in src.chunks_exact(blk) {
        let mut sub_scales = [0.0_f32; 8];
        let mut sub_mins = [0.0_f32; 8];
        for (sb, sub) in super_chunk.chunks_exact(32).enumerate() {
            let min_v = sub.iter().copied().fold(0.0_f32, f32::min);
            let max_v = sub.iter().copied().fold(0.0_f32, f32::max);
            sub_mins[sb] = (-min_v).max(0.0);
            let span = (max_v - min_v.min(0.0)).max(0.0);
            sub_scales[sb] = span / 15.0;
        }
        let max_scale = sub_scales.iter().copied().fold(0.0_f32, f32::max);
        let max_min = sub_mins.iter().copied().fold(0.0_f32, f32::max);
        let d = if max_scale == 0.0 {
            0.0
        } else {
            max_scale / 63.0
        };
        let dmin = if max_min == 0.0 { 0.0 } else { max_min / 63.0 };
        let d_f16 = f32_to_f16(d);
        let dmin_f16 = f32_to_f16(dmin);
        let d_eff = f16_to_f32(d_f16);
        let dmin_eff = f16_to_f32(dmin_f16);

        let mut sc_q = [0_u8; 8];
        let mut mn_q = [0_u8; 8];
        for sb in 0..8 {
            sc_q[sb] = if d_eff == 0.0 {
                0
            } else {
                (sub_scales[sb] / d_eff).round().clamp(0.0, 63.0) as u8
            };
            mn_q[sb] = if dmin_eff == 0.0 {
                0
            } else {
                (sub_mins[sb] / dmin_eff).round().clamp(0.0, 63.0) as u8
            };
        }

        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dmin_f16.to_le_bytes());
        out.extend_from_slice(&pack_q4k_scales_mins(&sc_q, &mn_q));

        for sb_pair in 0..4 {
            let sb0 = sb_pair * 2;
            let sb1 = sb0 + 1;
            let s0 = d_eff * f32::from(sc_q[sb0]);
            let m0 = dmin_eff * f32::from(mn_q[sb0]);
            let s1 = d_eff * f32::from(sc_q[sb1]);
            let m1 = dmin_eff * f32::from(mn_q[sb1]);
            let sub0 = &super_chunk[sb0 * 32..(sb0 + 1) * 32];
            let sub1 = &super_chunk[sb1 * 32..(sb1 + 1) * 32];
            for i in 0..32 {
                let q0 = if s0 == 0.0 {
                    0_u8
                } else {
                    ((sub0[i] + m0) / s0).round().clamp(0.0, 15.0) as u8
                };
                let q1 = if s1 == 0.0 {
                    0_u8
                } else {
                    ((sub1[i] + m1) / s1).round().clamp(0.0, 15.0) as u8
                };
                out.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
            }
        }
    }
    Ok(out)
}

pub fn dequantize_q4_k(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if !QuantFormat::Q4K.validate_block_storage(num_elements, 0, raw.len()) {
        return Err(CoreError::InvalidLayout("invalid Q4_K block buffer size"));
    }
    let blk = QuantFormat::Q4K.elements_per_block();
    let blk_bytes = QuantFormat::Q4K.bytes_per_block();
    let mut out = vec![0.0_f32; num_elements];
    for b in 0..(num_elements / blk) {
        let off = b * blk_bytes;
        let d = f16_to_f32(u16::from_le_bytes([raw[off], raw[off + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([raw[off + 2], raw[off + 3]]));
        let (sc_q, mn_q) = unpack_q4k_scales_mins(&raw[off + 4..off + 16]);
        let qs = &raw[off + 16..off + 144];
        let dst = &mut out[b * blk..(b + 1) * blk];
        for sb_pair in 0..4 {
            let sb0 = sb_pair * 2;
            let sb1 = sb0 + 1;
            let s0 = d * f32::from(sc_q[sb0]);
            let m0 = dmin * f32::from(mn_q[sb0]);
            let s1 = d * f32::from(sc_q[sb1]);
            let m1 = dmin * f32::from(mn_q[sb1]);
            for i in 0..32 {
                let byte = qs[sb_pair * 32 + i];
                dst[sb0 * 32 + i] = f32::from(byte & 0x0f) * s0 - m0;
                dst[sb1 * 32 + i] = f32::from((byte >> 4) & 0x0f) * s1 - m1;
            }
        }
    }
    Ok(out)
}

fn pack_q4k_scales_mins(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut p = [0_u8; 12];
    for i in 0..4 {
        p[i] = (sc[i] & 0x3f) | ((sc[i + 4] & 0x30) << 2);
        p[i + 4] = (mn[i] & 0x3f) | ((mn[i + 4] & 0x30) << 2);
        p[i + 8] = (sc[i + 4] & 0x0f) | ((mn[i + 4] & 0x0f) << 4);
    }
    p
}

fn unpack_q4k_scales_mins(p: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0_u8; 8];
    let mut mn = [0_u8; 8];
    for i in 0..4 {
        sc[i] = p[i] & 0x3f;
        mn[i] = p[i + 4] & 0x3f;
        sc[i + 4] = (p[i + 8] & 0x0f) | ((p[i] >> 2) & 0x30);
        mn[i + 4] = ((p[i + 8] >> 4) & 0x0f) | ((p[i + 4] >> 2) & 0x30);
    }
    (sc, mn)
}

/// Quantizes a multiple-of-256 `f32` slice into GGUF `Q6_K` 210-byte superblocks:
/// `[ql: 128B, qh: 64B, scales: 16B (i8), d: f16 (2B)]`.
pub fn quantize_q6_k(src: &[f32]) -> CoreResult<Vec<u8>> {
    let blk = QuantFormat::Q6K.elements_per_block();
    if src.len() % blk != 0 {
        return Err(CoreError::InvalidLayout(
            "Q6_K source length must be a multiple of 256",
        ));
    }
    let mut out = Vec::with_capacity((src.len() / blk) * QuantFormat::Q6K.bytes_per_block());
    for super_chunk in src.chunks_exact(blk) {
        let mut sub_scales = [0.0_f32; 16];
        for (sb, sub) in super_chunk.chunks_exact(16).enumerate() {
            let max_abs = sub.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
            sub_scales[sb] = max_abs / 31.0;
        }
        let max_sub = sub_scales.iter().copied().fold(0.0_f32, f32::max);
        let d = if max_sub == 0.0 { 0.0 } else { max_sub / 127.0 };
        let d_f16 = f32_to_f16(d);
        let d_eff = f16_to_f32(d_f16);

        let mut sc_i8 = [0_i8; 16];
        for sb in 0..16 {
            sc_i8[sb] = if d_eff == 0.0 {
                0
            } else {
                (sub_scales[sb] / d_eff).round().clamp(-127.0, 127.0) as i8
            };
        }

        let mut q6 = [32_u8; 256];
        for (sb, &sc_val) in sc_i8.iter().enumerate() {
            let eff = d_eff * f32::from(sc_val);
            for i in 0..16 {
                let idx = sb * 16 + i;
                let q = if eff == 0.0 {
                    32_u8
                } else {
                    ((super_chunk[idx] / eff).round().clamp(-32.0, 31.0) as i8 + 32) as u8
                };
                q6[idx] = q & 0x3f;
            }
        }

        let mut ql = [0_u8; 128];
        let mut qh = [0_u8; 64];
        for i in 0..128 {
            ql[i] = (q6[i] & 0x0f) | ((q6[i + 128] & 0x0f) << 4);
        }
        for i in 0..64 {
            qh[i] = ((q6[i] >> 4) & 0x03)
                | (((q6[i + 64] >> 4) & 0x03) << 2)
                | (((q6[i + 128] >> 4) & 0x03) << 4)
                | (((q6[i + 192] >> 4) & 0x03) << 6);
        }

        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for &s in &sc_i8 {
            out.push(s as u8);
        }
        out.extend_from_slice(&d_f16.to_le_bytes());
    }
    Ok(out)
}

pub fn dequantize_q6_k(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if !QuantFormat::Q6K.validate_block_storage(num_elements, 0, raw.len()) {
        return Err(CoreError::InvalidLayout("invalid Q6_K block buffer size"));
    }
    let blk = QuantFormat::Q6K.elements_per_block();
    let blk_bytes = QuantFormat::Q6K.bytes_per_block();
    let mut out = vec![0.0_f32; num_elements];
    for b in 0..(num_elements / blk) {
        let off = b * blk_bytes;
        let ql = &raw[off..off + 128];
        let qh = &raw[off + 128..off + 192];
        let sc = &raw[off + 192..off + 208];
        let d = f16_to_f32(u16::from_le_bytes([raw[off + 208], raw[off + 209]]));

        let mut q6 = [0_u8; 256];
        for i in 0..128 {
            q6[i] = ql[i] & 0x0f;
            q6[i + 128] = (ql[i] >> 4) & 0x0f;
        }
        for i in 0..64 {
            q6[i] |= (qh[i] & 0x03) << 4;
            q6[i + 64] |= ((qh[i] >> 2) & 0x03) << 4;
            q6[i + 128] |= ((qh[i] >> 4) & 0x03) << 4;
            q6[i + 192] |= ((qh[i] >> 6) & 0x03) << 4;
        }

        let dst = &mut out[b * blk..(b + 1) * blk];
        for (sb, &sc_byte) in sc.iter().enumerate().take(16) {
            let eff = d * f32::from(sc_byte as i8);
            for i in 0..16 {
                let idx = sb * 16 + i;
                dst[idx] = (i32::from(q6[idx]) - 32) as f32 * eff;
            }
        }
    }
    Ok(out)
}

/// Unified block quantizer across all 5 `QuantFormat` variants.
pub fn quantize_blocks(format: QuantFormat, src: &[f32]) -> CoreResult<Vec<u8>> {
    match format {
        QuantFormat::Q40 => quantize_q4_0(src),
        QuantFormat::Q4K => quantize_q4_k(src),
        QuantFormat::Q6K => quantize_q6_k(src),
        QuantFormat::Q80 => quantize_q8_0(src),
        QuantFormat::Nf4 => quantize_nf4(src),
    }
}

/// Unified block dequantizer across all 5 `QuantFormat` variants.
pub fn dequantize_blocks(
    format: QuantFormat,
    raw: &[u8],
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    match format {
        QuantFormat::Q40 => dequantize_q4_0(raw, num_elements),
        QuantFormat::Q4K => dequantize_q4_k(raw, num_elements),
        QuantFormat::Q6K => dequantize_q6_k(raw, num_elements),
        QuantFormat::Q80 => dequantize_q8_0(raw, num_elements),
        QuantFormat::Nf4 => dequantize_nf4(raw, num_elements),
    }
}

/// Fused `Q80` matrix-vector dot product accelerating inner block dot-products by quantizing `x` on the fly
/// into `Q80` blocks and executing hardware SIMD `dot_i8` (`AVX-512` / `AVX2` / `NEON`).
pub fn gemv_q8_0_f32(w_q8: &[u8], x: &[f32], rows: usize, cols: usize) -> CoreResult<Vec<f32>> {
    let blk = QuantFormat::Q80.elements_per_block();
    let blk_bytes = QuantFormat::Q80.bytes_per_block();
    if cols % blk != 0 || x.len() != cols {
        return Err(CoreError::InvalidLayout("gemv_q8_0_f32 cols mismatch"));
    }
    let blocks_per_row = cols / blk;
    if w_q8.len() != rows * blocks_per_row * blk_bytes {
        return Err(CoreError::InvalidLayout(
            "gemv_q8_0_f32 quantized byte length mismatch",
        ));
    }

    let x_q8 = quantize_q8_0(x)?;
    let mut out = vec![0.0_f32; rows];
    for (r, out_val) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for b in 0..blocks_per_row {
            let w_off = (r * blocks_per_row + b) * blk_bytes;
            let x_off = b * blk_bytes;
            let w_scale = f32::from_le_bytes([
                w_q8[w_off],
                w_q8[w_off + 1],
                w_q8[w_off + 2],
                w_q8[w_off + 3],
            ]);
            let x_scale = f32::from_le_bytes([
                x_q8[x_off],
                x_q8[x_off + 1],
                x_q8[x_off + 2],
                x_q8[x_off + 3],
            ]);
            let mut w_i8 = [0_i8; 32];
            let mut x_i8 = [0_i8; 32];
            for i in 0..32 {
                w_i8[i] = w_q8[w_off + 4 + i] as i8;
                x_i8[i] = x_q8[x_off + 4 + i] as i8;
            }
            let isum = dispatch_dot_i8(&w_i8, &x_i8)?;
            acc += f64::from(w_scale) * f64::from(x_scale) * f64::from(isum);
        }
        *out_val = acc as f32;
    }
    Ok(out)
}

/// Fused quantized matrix-vector product `y[rows] = W_quant[rows, cols] * x[cols]` for any `QuantFormat`,
/// streaming row-by-row without materializing the full `[rows, cols]` FP32 weight matrix.
pub fn gemv_quant_f32(
    format: QuantFormat,
    w_quant: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    if format == QuantFormat::Q80 {
        return gemv_q8_0_f32(w_quant, x, rows, cols);
    }
    let blk = format.elements_per_block();
    let blk_bytes = format.bytes_per_block();
    if cols % blk != 0 || x.len() != cols {
        return Err(CoreError::InvalidLayout(
            "gemv_quant_f32 column alignment mismatch",
        ));
    }
    let row_bytes = (cols / blk) * blk_bytes;
    if w_quant.len() != rows.saturating_mul(row_bytes) {
        return Err(CoreError::InvalidLayout(
            "gemv_quant_f32 buffer size mismatch",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let row_raw = &w_quant[r * row_bytes..(r + 1) * row_bytes];
        let row_f32 = dequantize_blocks(format, row_raw, cols)?;
        *slot = tensvode_cpu_simd::dispatch_dot_f32(&row_f32, x)?;
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_fused_gemv_tracks_fp32_within_quant_tolerance() {
        let w: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.05).collect();
        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();
        let q = quantize_q8_0(&w).unwrap();
        let y_q = gemv_q8_0_f32(&q, &x, 2, 32).unwrap();
        let y_ref = tensvode_cpu_scalar::matmul_f32(&w, &x, 2, 32, 1).unwrap();
        for (a, b) in y_q.iter().zip(y_ref.iter()) {
            assert!((a - b).abs() < 0.08, "q={a} vs ref={b}");
        }
    }

    #[test]
    fn all_five_quant_formats_roundtrip_and_fused_gemv_align() {
        let cols = 256;
        let rows = 2;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.17).sin() * 0.8)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.11).cos() * 0.5).collect();
        let y_ref = tensvode_cpu_scalar::matmul_f32(&w, &x, rows, cols, 1).unwrap();

        for (fmt, max_err) in [
            (QuantFormat::Q80, 0.12_f32),
            (QuantFormat::Q6K, 0.25),
            (QuantFormat::Q4K, 0.55),
            (QuantFormat::Nf4, 0.65),
            (QuantFormat::Q40, 0.85),
        ] {
            let packed = quantize_blocks(fmt, &w).unwrap();
            assert_eq!(
                packed.len(),
                ((rows * cols) / fmt.elements_per_block()) * fmt.bytes_per_block()
            );
            let y_q = gemv_quant_f32(fmt, &packed, &x, rows, cols).unwrap();
            for (u, v) in y_q.iter().zip(y_ref.iter()) {
                assert!(
                    (u - v).abs() <= max_err,
                    "fmt={fmt:?} got={u} expected={v} diff={}",
                    (u - v).abs()
                );
            }
        }
    }
}
