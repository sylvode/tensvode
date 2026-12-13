//! `tensvode-metal-quant` — Register-level fused dequantization GEMV (`Q4_0`, `Q4_K`, `Q8_0`)
//! and low-bit compressed KV page read/write kernels for Apple GPUs.

use tensvode_core_dtype::{QuantFormat, f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_metal_kernels::builtin_msl_kernels;

#[must_use]
pub const fn supports_metal_fused_quant(fmt: QuantFormat) -> bool {
    matches!(fmt, QuantFormat::Q40 | QuantFormat::Q4K | QuantFormat::Q80)
}

#[must_use]
pub const fn metal_quant_gemv_entry() -> &'static str {
    builtin_msl_kernels()[3].entry_point
}

/// Simulates Apple GPU register-level `Q8_0` / `Q4_0` fused dequant-GEMV (`simd_sum` across 32-lane simdgroup).
pub fn metal_fused_quant_gemv_f32(
    format: QuantFormat,
    w_quant: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    if !supports_metal_fused_quant(format) {
        return Err(CoreError::Unsupported(
            "QuantFormat not supported by Metal register-fused simdgroup kernel",
        ));
    }
    let blk = format.elements_per_block();
    let blk_bytes = format.bytes_per_block();
    if cols == 0 || cols % blk != 0 || x.len() != cols {
        return Err(CoreError::InvalidLayout(
            "metal_fused_quant_gemv_f32 column alignment mismatch",
        ));
    }
    let blocks_per_row = cols / blk;
    if w_quant.len() != rows.saturating_mul(blocks_per_row * blk_bytes) {
        return Err(CoreError::InvalidLayout(
            "metal_fused_quant_gemv_f32 quantized buffer size mismatch",
        ));
    }
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * blk_bytes;
            match format {
                QuantFormat::Q80 => {
                    let scale = f32::from_le_bytes([
                        w_quant[off],
                        w_quant[off + 1],
                        w_quant[off + 2],
                        w_quant[off + 3],
                    ]);
                    let mut lane_sum = 0.0_f32;
                    for lane in 0..32 {
                        let q = w_quant[off + 4 + lane] as i8;
                        lane_sum += f32::from(q) * x[b * 32 + lane];
                    }
                    acc += scale * lane_sum;
                }
                QuantFormat::Q40 => {
                    let scale = f32::from_le_bytes([
                        w_quant[off],
                        w_quant[off + 1],
                        w_quant[off + 2],
                        w_quant[off + 3],
                    ]);
                    let mut lane_sum = 0.0_f32;
                    for i in 0..16 {
                        let byte = w_quant[off + 4 + i];
                        let q0 = (i32::from(byte & 0x0f) - 8) as f32;
                        let q1 = (i32::from((byte >> 4) & 0x0f) - 8) as f32;
                        lane_sum += q0 * x[b * 32 + i] + q1 * x[b * 32 + 16 + i];
                    }
                    acc += scale * lane_sum;
                }
                QuantFormat::Q4K => {
                    let d = f16_to_f32(u16::from_le_bytes([w_quant[off], w_quant[off + 1]]));
                    let dmin = f16_to_f32(u16::from_le_bytes([w_quant[off + 2], w_quant[off + 3]]));
                    let p = &w_quant[off + 4..off + 16];
                    let qs = &w_quant[off + 16..off + 144];
                    let mut sc = [0_u8; 8];
                    let mut mn = [0_u8; 8];
                    for i in 0..4 {
                        sc[i] = p[i] & 0x3f;
                        mn[i] = p[i + 4] & 0x3f;
                        sc[i + 4] = (p[i + 8] & 0x0f) | ((p[i] >> 2) & 0x30);
                        mn[i + 4] = ((p[i + 8] >> 4) & 0x0f) | ((p[i + 4] >> 2) & 0x30);
                    }
                    for sb_pair in 0..4 {
                        let sb0 = sb_pair * 2;
                        let sb1 = sb0 + 1;
                        let s0 = d * f32::from(sc[sb0]);
                        let m0 = dmin * f32::from(mn[sb0]);
                        let s1 = d * f32::from(sc[sb1]);
                        let m1 = dmin * f32::from(mn[sb1]);
                        for i in 0..32 {
                            let byte = qs[sb_pair * 32 + i];
                            let w0 = f32::from(byte & 0x0f) * s0 - m0;
                            let w1 = f32::from((byte >> 4) & 0x0f) * s1 - m1;
                            acc += w0 * x[b * 256 + sb0 * 32 + i] + w1 * x[b * 256 + sb1 * 32 + i];
                        }
                    }
                }
                _ => {}
            }
        }
        *slot = acc;
    }
    Ok(out)
}

/// Packs an FP32 KV page `[tokens, head_dim]` into Metal INT8 + FP16-scale compact storage (`2B scale + head_dim B`).
pub fn pack_metal_kv_page_q8_f16scale(
    src: &[f32],
    tokens: usize,
    head_dim: usize,
) -> CoreResult<Vec<u8>> {
    if head_dim == 0 || src.len() != tokens.saturating_mul(head_dim) {
        return Err(CoreError::InvalidLayout(
            "pack_metal_kv_page_q8_f16scale shape mismatch",
        ));
    }
    let mut out = Vec::with_capacity(tokens * (2 + head_dim));
    for row in src.chunks_exact(head_dim) {
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let sc = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        let sc_h = f32_to_f16(sc);
        let sc_eff = f16_to_f32(sc_h);
        out.extend_from_slice(&sc_h.to_le_bytes());
        for &v in row {
            let q = if sc_eff == 0.0 {
                0_i8
            } else {
                (v / sc_eff).round().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

pub fn unpack_metal_kv_page_q8_f16scale(
    raw: &[u8],
    tokens: usize,
    head_dim: usize,
) -> CoreResult<Vec<f32>> {
    let stride = 2 + head_dim;
    if head_dim == 0 || raw.len() != tokens.saturating_mul(stride) {
        return Err(CoreError::InvalidLayout(
            "unpack_metal_kv_page_q8_f16scale length mismatch",
        ));
    }
    let mut out = Vec::with_capacity(tokens * head_dim);
    for t in 0..tokens {
        let base = t * stride;
        let sc = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        for i in 0..head_dim {
            out.push(f32::from(raw[base + 2 + i] as i8) * sc);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn metal_fused_q80_gemv_and_kv_page_pack_unpack_roundtrip() {
        let mut q8 = vec![0_u8; 36];
        q8[0..4].copy_from_slice(&0.5_f32.to_le_bytes());
        q8[4..36].fill(2); // dequant weight = 1.0 everywhere
        let x = vec![1.5_f32; 32];
        let y = metal_fused_quant_gemv_f32(QuantFormat::Q80, &q8, &x, 1, 32).unwrap();
        assert!((y[0] - 48.0).abs() < 1e-4);

        let kv: Vec<f32> = (0..4 * 16).map(|i| ((i as f32) * 0.1).sin()).collect();
        let packed = pack_metal_kv_page_q8_f16scale(&kv, 4, 16).unwrap();
        let unpacked = unpack_metal_kv_page_q8_f16scale(&packed, 4, 16).unwrap();
        for (a, b) in kv.iter().zip(unpacked.iter()) {
            assert!((a - b).abs() < 0.015);
        }
    }
}
