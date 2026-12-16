//! Standard GGML `Q4_0` (18B), `Q8_0` (34B), `Q4_K` (144B), and interleaved `Q6_K` (210B)
//! reference encoders and decoders (`D01`, `D03`, `Q10`).

use crate::nf4_kquant::{
    check_block_layout, check_finite_slice, decode_finite_f16, decode_nested_kquant_scales_q4k,
    encode_nonzero_f16_scale,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Encodes `f32` values into standard GGML `Q4_0` (`18 B` per `32` elems, FP16 scale, split-half).
pub fn encode_q4_0_standard(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.is_empty() || !values.len().is_multiple_of(32) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_q4_0_standard",
            "Q4_0 requires positive element count divisible by 32",
        ));
    }
    check_finite_slice(values, "encode_q4_0_standard")?;
    let mut out = Vec::with_capacity((values.len() / 32) * 18);
    for blk in values.as_chunks::<32>().0 {
        let max_abs = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let (scale_f16, scale_eff) = if max_abs == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            encode_nonzero_f16_scale(max_abs / 7.0, "encode_q4_0_standard")?
        };
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for j in 0..16 {
            let q0 = if scale_eff == 0.0 {
                8_u8
            } else {
                ((blk[j] / scale_eff).round_ties_even().clamp(-8.0, 7.0) as i32 + 8) as u8
            };
            let q1 = if scale_eff == 0.0 {
                8_u8
            } else {
                ((blk[j + 16] / scale_eff).round_ties_even().clamp(-8.0, 7.0) as i32 + 8) as u8
            };
            out.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
        }
    }
    Ok(out)
}

/// Decodes standard GGML `Q4_0` (`18 B` per `32` elems; never guesses legacy `20 B` blocks).
pub fn decode_q4_0_standard(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 32, 18, "decode_q4_0_standard")?;
    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.as_chunks::<18>().0.iter().enumerate() {
        let d = decode_finite_f16(blk[0], blk[1], "decode_q4_0_standard")?;
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[2 + j];
            out[base + j] = (i32::from(byte & 0x0f) - 8) as f32 * d;
            out[base + j + 16] = (i32::from(byte >> 4) - 8) as f32 * d;
        }
    }
    Ok(out)
}

/// Encodes `f32` values into standard GGML `Q8_0` (`34 B` per `32` elems, FP16 scale).
pub fn encode_q8_0_standard(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.is_empty() || !values.len().is_multiple_of(32) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_q8_0_standard",
            "Q8_0 requires positive element count divisible by 32",
        ));
    }
    check_finite_slice(values, "encode_q8_0_standard")?;
    let mut out = Vec::with_capacity((values.len() / 32) * 34);
    for blk in values.as_chunks::<32>().0 {
        let max_abs = blk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let (scale_f16, scale_eff) = if max_abs == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            encode_nonzero_f16_scale(max_abs / 127.0, "encode_q8_0_standard")?
        };
        out.extend_from_slice(&scale_f16.to_le_bytes());
        for &v in blk {
            let q = if scale_eff == 0.0 {
                0_i8
            } else {
                (v / scale_eff).round_ties_even().clamp(-127.0, 127.0) as i8
            };
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Decodes standard GGML `Q8_0` (`34 B` per `32` elems; never guesses legacy `36 B` blocks).
pub fn decode_q8_0_standard(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 32, 34, "decode_q8_0_standard")?;
    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.as_chunks::<34>().0 {
        let d = decode_finite_f16(blk[0], blk[1], "decode_q8_0_standard")?;
        for &q in &blk[2..34] {
            out.push(f32::from(q as i8) * d);
        }
    }
    Ok(out)
}

/// Encodes `f32` values into standard GGML `Q4_K` (`144 B` per `256` elems).
pub fn encode_q4_k_standard(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.is_empty() || !values.len().is_multiple_of(256) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_q4_k_standard",
            "Q4_K requires positive element count divisible by 256",
        ));
    }
    check_finite_slice(values, "encode_q4_k_standard")?;
    let mut out = Vec::with_capacity((values.len() / 256) * 144);
    for sb_chunk in values.as_chunks::<256>().0 {
        let mut sub_scales = [0.0_f32; 8];
        let mut sub_mins = [0.0_f32; 8];
        for (sb, sub) in sb_chunk.as_chunks::<32>().0.iter().enumerate() {
            let min_v = sub.iter().copied().fold(0.0_f32, f32::min);
            let max_v = sub.iter().copied().fold(0.0_f32, f32::max);
            sub_mins[sb] = (-min_v).max(0.0);
            sub_scales[sb] = (max_v - min_v.min(0.0)).max(0.0) / 15.0;
        }
        let max_s = sub_scales.iter().copied().fold(0.0_f32, f32::max);
        let max_m = sub_mins.iter().copied().fold(0.0_f32, f32::max);
        let (d_f16, d_eff) = if max_s == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            encode_nonzero_f16_scale(max_s / 63.0, "encode_q4_k_standard")?
        };
        let (dm_f16, dm_eff) = if max_m == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            encode_nonzero_f16_scale(max_m / 63.0, "encode_q4_k_standard")?
        };

        let mut sc_q = [0_u8; 8];
        let mut mn_q = [0_u8; 8];
        for sb in 0..8 {
            sc_q[sb] = if d_eff == 0.0 {
                0
            } else {
                (sub_scales[sb] / d_eff).round_ties_even().clamp(0.0, 63.0) as u8
            };
            mn_q[sb] = if dm_eff == 0.0 {
                0
            } else {
                (sub_mins[sb] / dm_eff).round_ties_even().clamp(0.0, 63.0) as u8
            };
        }
        let mut packed_sm = [0_u8; 12];
        for j in 0..4 {
            packed_sm[j] = (sc_q[j] & 63) | ((sc_q[j + 4] >> 4) << 6);
            packed_sm[j + 4] = (mn_q[j] & 63) | ((mn_q[j + 4] >> 4) << 6);
            packed_sm[j + 8] = (sc_q[j + 4] & 0x0f) | ((mn_q[j + 4] & 0x0f) << 4);
        }
        out.extend_from_slice(&d_f16.to_le_bytes());
        out.extend_from_slice(&dm_f16.to_le_bytes());
        out.extend_from_slice(&packed_sm);

        for pair in 0..4 {
            let (sb0, sb1) = (pair * 2, pair * 2 + 1);
            let (s0, m0) = (d_eff * f32::from(sc_q[sb0]), dm_eff * f32::from(mn_q[sb0]));
            let (s1, m1) = (d_eff * f32::from(sc_q[sb1]), dm_eff * f32::from(mn_q[sb1]));
            let sub0 = &sb_chunk[sb0 * 32..(sb0 + 1) * 32];
            let sub1 = &sb_chunk[sb1 * 32..(sb1 + 1) * 32];
            for i in 0..32 {
                let q0 = if s0 == 0.0 {
                    0_u8
                } else {
                    ((sub0[i] + m0) / s0).round_ties_even().clamp(0.0, 15.0) as u8
                };
                let q1 = if s1 == 0.0 {
                    0_u8
                } else {
                    ((sub1[i] + m1) / s1).round_ties_even().clamp(0.0, 15.0) as u8
                };
                out.push((q0 & 0x0f) | ((q1 & 0x0f) << 4));
            }
        }
    }
    Ok(out)
}

/// Decodes standard GGML `Q4_K` (`144 B` per `256` elems) to `Vec<f32>`.
pub fn decode_q4_k_standard(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 256, 144, "decode_q4_k_standard")?;
    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.as_chunks::<144>().0 {
        let d = decode_finite_f16(blk[0], blk[1], "decode_q4_k_standard")?;
        let dmin = decode_finite_f16(blk[2], blk[3], "decode_q4_k_standard")?;
        let mut packed_sm = [0_u8; 12];
        packed_sm.copy_from_slice(&blk[4..16]);
        let (eff_sc, eff_mn) = decode_nested_kquant_scales_q4k(d, dmin, &packed_sm)?;
        let qs = &blk[16..144];
        for chunk_idx in 0..4 {
            let q = &qs[chunk_idx * 32..(chunk_idx + 1) * 32];
            let (d1, m1) = (eff_sc[chunk_idx * 2], eff_mn[chunk_idx * 2]);
            let (d2, m2) = (eff_sc[chunk_idx * 2 + 1], eff_mn[chunk_idx * 2 + 1]);
            for &byte in q {
                out.push(d1 * f32::from(byte & 0x0f) - m1);
            }
            for &byte in q {
                out.push(d2 * f32::from(byte >> 4) - m2);
            }
        }
    }
    Ok(out)
}

/// Encodes `f32` values into standard GGML interleaved `Q6_K` (`210 B` per `256` elems, D03 fix).
pub fn encode_q6_k_standard(values: &[f32]) -> CoreResult<Vec<u8>> {
    if values.is_empty() || !values.len().is_multiple_of(256) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_q6_k_standard",
            "Q6_K requires positive element count divisible by 256",
        ));
    }
    check_finite_slice(values, "encode_q6_k_standard")?;
    let mut out = Vec::with_capacity((values.len() / 256) * 210);
    for sb_chunk in values.as_chunks::<256>().0 {
        let mut sub_scales = [0.0_f32; 16];
        for (sb, sub) in sb_chunk.as_chunks::<16>().0.iter().enumerate() {
            sub_scales[sb] = sub.iter().map(|v| v.abs()).fold(0.0_f32, f32::max) / 31.0;
        }
        let max_sub = sub_scales.iter().copied().fold(0.0_f32, f32::max);
        let (d_f16, d_eff) = if max_sub == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            encode_nonzero_f16_scale(max_sub / 127.0, "encode_q6_k_standard")?
        };
        let mut sc_i8 = [0_i8; 16];
        for sb in 0..16 {
            sc_i8[sb] = if d_eff == 0.0 {
                0
            } else {
                (sub_scales[sb] / d_eff)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8
            };
        }
        let mut q6 = [32_u8; 256];
        for (sb, &sc_val) in sc_i8.iter().enumerate() {
            let eff = d_eff * f32::from(sc_val);
            for i in 0..16 {
                let idx = sb * 16 + i;
                q6[idx] = if eff == 0.0 {
                    32_u8
                } else {
                    ((sb_chunk[idx] / eff).round_ties_even().clamp(-32.0, 31.0) as i32 + 32) as u8
                } & 0x3f;
            }
        }

        let mut ql = [0_u8; 128];
        let mut qh = [0_u8; 64];
        for half in 0..2 {
            let base = half * 128;
            let ql_h = &mut ql[half * 64..(half + 1) * 64];
            let qh_h = &mut qh[half * 32..(half + 1) * 32];
            for l in 0..32 {
                let q1 = q6[base + l];
                let q2 = q6[base + l + 32];
                let q3 = q6[base + l + 64];
                let q4 = q6[base + l + 96];
                ql_h[l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
                ql_h[l + 32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
                qh_h[l] = ((q1 >> 4) & 0x03)
                    | (((q2 >> 4) & 0x03) << 2)
                    | (((q3 >> 4) & 0x03) << 4)
                    | (((q4 >> 4) & 0x03) << 6);
            }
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

/// Decodes standard GGML interleaved `Q6_K` (`210 B` per `256` elems, D03 fix).
pub fn decode_q6_k_standard(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let _blocks = check_block_layout(raw.len(), num_elements, 256, 210, "decode_q6_k_standard")?;
    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.as_chunks::<210>().0.iter().enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = decode_finite_f16(blk[208], blk[209], "decode_q6_k_standard")?;
        for half in 0..2 {
            let y_base = b * 256 + half * 128;
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) - 32;
                let q2 = i32::from((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) - 32;
                let q3 = i32::from((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) - 32;
                let q4 = i32::from((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) - 32;
                out[y_base + l] = d * f32::from(sc_h[is] as i8) * (q1 as f32);
                out[y_base + l + 32] = d * f32::from(sc_h[is + 2] as i8) * (q2 as f32);
                out[y_base + l + 64] = d * f32::from(sc_h[is + 4] as i8) * (q3 as f32);
                out[y_base + l + 96] = d * f32::from(sc_h[is + 6] as i8) * (q4 as f32);
            }
        }
    }
    Ok(out)
}
