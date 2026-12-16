//! DeepSeek-V4.1-Flash-1214 native source decoding (`ds.decode_source.v1`, DS.2 / DS.10 / Q66):
//!
//! - Native `MXFP4` (`I8` packed byte carrier + `F8_E8M0` `UE8M0` per-32 direct multiplier;
//!   low nibble `b & 0x0F` = even col `2j`, high nibble `(b >> 4) & 0x0F` = odd col `2j+1`).
//! - Native 2D `32x32` `FP8 E4M3FN` + `UE8M0` direct multiplier.
//! - Block-diagonal `attn.wo_a` BF16 unpacking `[groups, rank_per_group, cols]` (`[8, 1024, 4096]`).

use tensvode_core_dtype::{
    f32_to_bf16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, f32_to_ue8m0_ceil_pow2, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, ue8m0_to_f32,
};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Decodes one packed `MXFP4` byte (`low nibble = even col 2j`, `high nibble = odd col 2j+1`)
/// multiplied directly by `UE8M0` scale `2^(ue8m0 - 127)` (NEVER inverted).
///
/// Rejects `ue8m0 == 0xFF` (`NaN`) with [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
/// Satisfies the DS.10 self-check vector: `decode_mxfp4_pair(0xD5, 128) == Ok((6.0, -6.0))`.
pub fn decode_mxfp4_pair(byte_val: u8, ue8m0: u8) -> CoreResult<(f32, f32)> {
    if ue8m0 == 0xFF {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds.decode_source.v1",
            "UE8M0 scale byte 0xFF encodes NaN and is forbidden",
        ));
    }
    let scale = ue8m0_to_f32(ue8m0);
    let even = fp4_e2m1_to_f32(byte_val & 0x0f) * scale;
    let odd = fp4_e2m1_to_f32((byte_val >> 4) & 0x0f) * scale;
    if !even.is_finite() || !odd.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ds.decode_source.v1",
            "MXFP4 dequantized pair overflowed f32",
        ));
    }
    Ok((even, odd))
}

/// Decodes a DeepSeek-V4.1 native `MXFP4` weight tile (`I8 [rows, cols/2]` + `F8_E8M0 [rows, ceil(cols/32)]`).
///
/// Low nibble `b & 0x0F` maps to even column `2j`; high nibble `(b >> 4) & 0x0F` maps to odd
/// column `2j + 1`; each weight is multiplied directly by `ue8m0_to_f32(scales[n, (2j) / 32])`.
pub fn decode_ds_mxfp4_block(
    i8_packed: &[u8],
    ue8m0_scales: &[u8],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(2) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            format!("MXFP4 tile requires rows > 0 and positive even cols, got [{rows}, {cols}]"),
        ));
    }
    let packed_cols = cols / 2;
    let scale_cols = cols.div_ceil(32);
    let expected_packed = rows.checked_mul(packed_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            "MXFP4 packed byte count overflow",
        )
    })?;
    let expected_scales = rows.checked_mul(scale_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            "MXFP4 scale byte count overflow",
        )
    })?;
    let total_elems = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            "MXFP4 element count overflow",
        )
    })?;
    if i8_packed.len() != expected_packed || ue8m0_scales.len() != expected_scales {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            format!(
                "MXFP4 buffer mismatch: packed={} (exp {expected_packed}), scales={} (exp {expected_scales})",
                i8_packed.len(),
                ue8m0_scales.len()
            ),
        ));
    }

    let mut out = vec![0.0_f32; total_elems];
    for n in 0..rows {
        let p_row = &i8_packed[n * packed_cols..(n + 1) * packed_cols];
        let s_row = &ue8m0_scales[n * scale_cols..(n + 1) * scale_cols];
        let o_row = &mut out[n * cols..(n + 1) * cols];
        for (j, &packed_byte) in p_row.iter().enumerate() {
            let col_even = j * 2;
            let s_byte = s_row[col_even / 32];
            let (even, odd) = decode_mxfp4_pair(packed_byte, s_byte)?;
            o_row[col_even] = even;
            o_row[col_even + 1] = odd;
        }
    }
    Ok(out)
}

/// Reference encoder producing DeepSeek-V4.1 native `MXFP4` `(i8_packed, ue8m0_scales)` tiles.
pub fn encode_ds_mxfp4_block(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<(Vec<u8>, Vec<u8>)> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(2) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ds_mxfp4_block",
            format!("MXFP4 encode requires rows > 0 and positive even cols, got [{rows}, {cols}]"),
        ));
    }
    let total_elems = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ds_mxfp4_block",
            "MXFP4 element count overflow",
        )
    })?;
    if weights.len() != total_elems {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ds_mxfp4_block",
            format!("weights len {} != {total_elems}", weights.len()),
        ));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "encode_ds_mxfp4_block",
            "non-finite weight rejected during MXFP4 encode",
        ));
    }

    let packed_cols = cols / 2;
    let scale_cols = cols.div_ceil(32);
    let mut packed = vec![0_u8; rows * packed_cols];
    let mut scales = vec![0_u8; rows * scale_cols];

    for n in 0..rows {
        let w_row = &weights[n * cols..(n + 1) * cols];
        let p_row = &mut packed[n * packed_cols..(n + 1) * packed_cols];
        let s_row = &mut scales[n * scale_cols..(n + 1) * scale_cols];
        for (g, s_slot) in s_row.iter_mut().enumerate() {
            let c_start = g * 32;
            let c_end = (c_start + 32).min(cols);
            let amax = w_row[c_start..c_end]
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f32, f32::max);
            let s_byte = if amax == 0.0 {
                0_u8
            } else {
                f32_to_ue8m0_ceil_pow2(amax / 6.0_f32).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "encode_ds_mxfp4_block",
                        format!("MXFP4 scale ratio outside UE8M0 range for amax={amax:e}"),
                    )
                })?
            };
            *s_slot = s_byte;
            let scale = ue8m0_to_f32(s_byte);
            for c in (c_start..c_end).step_by(2) {
                let n0 = if amax == 0.0 {
                    0_u8
                } else {
                    f32_to_fp4_e2m1_rne(w_row[c] / scale).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "encode_ds_mxfp4_block",
                            "non-finite scaled value in MXFP4 encode",
                        )
                    })?
                };
                let n1 = if amax == 0.0 {
                    0_u8
                } else {
                    f32_to_fp4_e2m1_rne(w_row[c + 1] / scale).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ScaleUnderflowOrNan,
                            "encode_ds_mxfp4_block",
                            "non-finite scaled value in MXFP4 encode",
                        )
                    })?
                };
                p_row[c / 2] = (n0 & 0x0f) | ((n1 & 0x0f) << 4);
            }
        }
    }

    Ok((packed, scales))
}

/// Decodes a DeepSeek-V4.1 2D `32x32` block-scaled `FP8 E4M3FN` weight matrix using direct
/// `UE8M0` multiplication (`w_hat = fp8_e4m3_to_f32(w[r, c]) * ue8m0_to_f32(scale[r/32, c/32])`).
///
/// Rejects `UE8M0 0xFF` and `FP8 E4M3FN` `NaN` (`0x7F` / `0xFF`) with
/// [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
pub fn decode_ds_fp8_32x32(
    fp8_weights: &[u8],
    ue8m0_scales: &[u8],
    rows: usize,
    cols: usize,
) -> CoreResult<Vec<f32>> {
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            format!("FP8 32x32 tile requires positive rows and cols, got [{rows}, {cols}]"),
        ));
    }
    let total_elems = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            "FP8 element count overflow",
        )
    })?;
    let scale_rows = rows.div_ceil(32);
    let scale_cols = cols.div_ceil(32);
    let expected_scales = scale_rows.checked_mul(scale_cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            "FP8 scale count overflow",
        )
    })?;
    if fp8_weights.len() != total_elems || ue8m0_scales.len() != expected_scales {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.decode_source.v1",
            format!(
                "FP8 32x32 buffer mismatch: weights={} (exp {total_elems}), scales={} (exp {expected_scales})",
                fp8_weights.len(),
                ue8m0_scales.len()
            ),
        ));
    }

    let mut scale_f32 = Vec::with_capacity(expected_scales);
    for (idx, &sb) in ue8m0_scales.iter().enumerate() {
        if sb == 0xFF {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "ds.decode_source.v1",
                format!("UE8M0 NaN byte 0xFF at FP8 scale index {idx}"),
            ));
        }
        scale_f32.push(ue8m0_to_f32(sb));
    }

    let mut out = vec![0.0_f32; total_elems];
    for r in 0..rows {
        let sr = r / 32;
        let w_row = &fp8_weights[r * cols..(r + 1) * cols];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let q = w_row[c];
            let wf = fp8_e4m3_to_f32(q);
            if !wf.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "ds.decode_source.v1",
                    format!("non-finite FP8 E4M3FN byte 0x{q:02x} at ({r}, {c})"),
                ));
            }
            let s = scale_f32[sr * scale_cols + (c / 32)];
            let val = wf * s;
            if !val.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "ds.decode_source.v1",
                    format!("dequantized FP8 weight overflowed f32 at ({r}, {c})"),
                ));
            }
            o_row[c] = val;
        }
    }
    Ok(out)
}

/// Reference encoder producing DeepSeek-V4.1 2D `32x32` `FP8 E4M3FN` + `UE8M0` tiles.
pub fn encode_ds_fp8_32x32(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> CoreResult<(Vec<u8>, Vec<u8>)> {
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ds_fp8_32x32",
            "rows and cols must be positive",
        ));
    }
    let total_elems = rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ds_fp8_32x32",
            "element count overflow",
        )
    })?;
    if weights.len() != total_elems {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ds_fp8_32x32",
            format!("weights len {} != {total_elems}", weights.len()),
        ));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "encode_ds_fp8_32x32",
            "non-finite weight rejected",
        ));
    }

    let scale_rows = rows.div_ceil(32);
    let scale_cols = cols.div_ceil(32);
    let mut fp8 = vec![0_u8; total_elems];
    let mut scales = vec![0_u8; scale_rows * scale_cols];

    for sr in 0..scale_rows {
        let r_start = sr * 32;
        let r_end = (r_start + 32).min(rows);
        for sc in 0..scale_cols {
            let c_start = sc * 32;
            let c_end = (c_start + 32).min(cols);
            let mut amax = 0.0_f32;
            for r in r_start..r_end {
                for c in c_start..c_end {
                    amax = amax.max(weights[r * cols + c].abs());
                }
            }
            let s_byte = if amax == 0.0 {
                0_u8
            } else {
                f32_to_ue8m0_ceil_pow2(amax / 448.0_f32).ok_or_else(|| {
                    CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "encode_ds_fp8_32x32",
                        "FP8 32x32 scale outside UE8M0 range",
                    )
                })?
            };
            scales[sr * scale_cols + sc] = s_byte;
            let scale = ue8m0_to_f32(s_byte);
            for r in r_start..r_end {
                for c in c_start..c_end {
                    let q = if amax == 0.0 {
                        0_u8
                    } else {
                        f32_to_fp8_e4m3_rne(
                            (weights[r * cols + c] / scale).clamp(-448.0, 448.0),
                            true,
                        )
                    };
                    fp8[r * cols + c] = q;
                }
            }
        }
    }
    Ok((fp8, scales))
}

/// Unpacks DeepSeek-V4.1 `attn.wo_a` (`FP8 [groups * rank_per_group, cols]` + `UE8M0` `32x32` scales;
/// canonical `[8192, 4096]` + `[256, 128]`) into raw BF16 bits shaped `[groups, rank_per_group, cols]`
/// (canonical `[8, 1024, 4096]`, DS.2 `wo_a` contract).
pub fn unpack_ds_wo_a_block_diag(
    fp8_8192x4096: &[u8],
    scales_256x128: &[u8],
    groups: usize,
    rank_per_group: usize,
    cols: usize,
) -> CoreResult<Vec<u16>> {
    if groups == 0 || rank_per_group == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "unpack_ds_wo_a_block_diag",
            "groups, rank_per_group, and cols must all be positive",
        ));
    }
    let total_rows = groups.checked_mul(rank_per_group).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "unpack_ds_wo_a_block_diag",
            "groups * rank_per_group overflow",
        )
    })?;
    let f32_vals = decode_ds_fp8_32x32(fp8_8192x4096, scales_256x128, total_rows, cols)?;
    let mut bf16_out = Vec::with_capacity(f32_vals.len());
    for v in f32_vals {
        bf16_out.push(f32_to_bf16(v));
    }
    Ok(bf16_out)
}
