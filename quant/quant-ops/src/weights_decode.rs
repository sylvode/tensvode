//! On-demand row- and tile-level decoders for [`QuantWeightMatrix`].

use crate::weights::{QuantWeightMatrix, check_2d_dims};
use tensvode_core_dtype::{f16_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32};
use tensvode_quant_codec::{
    Ih4Rate, Ih4SwarTensor, bits_unpack_lsb0, decode_ds_mxfp4_block, decode_nf4_blocks,
    decode_q4_0_standard, decode_q4_k_standard, decode_q6_k_standard, decode_q8_0_standard,
    ih4_decode_quad_alu,
};
use tensvode_quant_core::{
    CoreError, CoreResult, QuantErrorCode, checked_group_code_bytes, checked_groups_per_row,
};
use tensvode_quant_vector::OutPairMatrix;

pub(crate) fn validate_non_neg_f16_scale(bits: u16, ctx: &'static str) -> CoreResult<f32> {
    if bits == 0x8000 || (bits & 0x8000) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            ctx,
            format!("negative or -0.0 FP16 scale 0x{bits:04x} rejected"),
        ));
    }
    let val = f16_to_f32(bits);
    if !val.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            ctx,
            format!("non-finite FP16 scale 0x{bits:04x} rejected"),
        ));
    }
    Ok(val)
}

impl QuantWeightMatrix {
    /// Decodes a single output row `row` (`0..self.rows()`) into `dst` (`len == self.cols()`)
    /// without allocating or materializing the full weight matrix.
    pub fn decode_row_into(&self, row: usize, dst: &mut [f32]) -> CoreResult<()> {
        let rows = self.rows();
        let cols = self.cols();
        if row >= rows || dst.len() != cols {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantWeightMatrix::decode_row_into",
                format!(
                    "row={row} (rows={rows}), dst.len={} (cols={cols})",
                    dst.len()
                ),
            ));
        }
        match self {
            Self::SymInt {
                bits,
                group_size,
                scales_f16_le,
                packed_codes,
                ..
            } => decode_sym_int_row(
                row,
                cols,
                *bits,
                *group_size,
                scales_f16_le,
                packed_codes,
                dst,
            ),
            Self::AffineZp {
                bits,
                group_size,
                scales_f16_le,
                zero_points,
                packed_codes,
                ..
            } => decode_affine_zp_row(
                row,
                cols,
                *bits,
                *group_size,
                scales_f16_le,
                zero_points,
                packed_codes,
                dst,
            ),
            Self::AffineBias {
                bits,
                group_size,
                scales_f16_le,
                biases_f16_le,
                packed_codes,
                ..
            } => decode_affine_bias_row(
                row,
                cols,
                *bits,
                *group_size,
                scales_f16_le,
                biases_f16_le,
                packed_codes,
                dst,
            ),
            Self::Bin1 {
                group_size,
                scales_f16_le,
                packed_bits,
                ..
            } => decode_bin1_row(row, cols, *group_size, scales_f16_le, packed_bits, dst),
            Self::Nf4 { raw_blocks, .. } => {
                let rb = (cols / 64) * 36;
                let vals = decode_nf4_blocks(&raw_blocks[row * rb..(row + 1) * rb], cols)?;
                dst.copy_from_slice(&vals);
                Ok(())
            }
            Self::GgmlQ40 { raw_blocks, .. } => {
                let rb = (cols / 32) * 18;
                let vals = decode_q4_0_standard(&raw_blocks[row * rb..(row + 1) * rb], cols)?;
                dst.copy_from_slice(&vals);
                Ok(())
            }
            Self::GgmlQ80 { raw_blocks, .. } => {
                let rb = (cols / 32) * 34;
                let vals = decode_q8_0_standard(&raw_blocks[row * rb..(row + 1) * rb], cols)?;
                dst.copy_from_slice(&vals);
                Ok(())
            }
            Self::GgmlQ4K { raw_blocks, .. } => {
                let rb = (cols / 256) * 144;
                let vals = decode_q4_k_standard(&raw_blocks[row * rb..(row + 1) * rb], cols)?;
                dst.copy_from_slice(&vals);
                Ok(())
            }
            Self::GgmlQ6K { raw_blocks, .. } => {
                let rb = (cols / 256) * 210;
                let vals = decode_q6_k_standard(&raw_blocks[row * rb..(row + 1) * rb], cols)?;
                dst.copy_from_slice(&vals);
                Ok(())
            }
            Self::DsMxfp4 {
                i8_packed,
                ue8m0_scales,
                ..
            } => {
                let pcols = cols / 2;
                let scols = cols.div_ceil(32);
                let vals = decode_ds_mxfp4_block(
                    &i8_packed[row * pcols..(row + 1) * pcols],
                    &ue8m0_scales[row * scols..(row + 1) * scols],
                    1,
                    cols,
                )?;
                dst.copy_from_slice(&vals);
                Ok(())
            }
            Self::DsFp8_32x32 {
                fp8_weights,
                ue8m0_scales,
                ..
            } => decode_ds_fp8_row(row, cols, fp8_weights, ue8m0_scales, dst),
            Self::Ih4Swar {
                rate,
                group_size,
                scales_f16_le,
                swar_words,
                ..
            } => decode_ih4_row(
                row,
                cols,
                *rate,
                *group_size,
                scales_f16_le,
                swar_words,
                dst,
            ),
            Self::OutPair(mat) => decode_out_pair_row(mat, row, dst),
            Self::DenseF32 { data, .. } => {
                let src = &data[row * cols..(row + 1) * cols];
                if src.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "DenseF32::decode_row_into",
                        "non-finite dense weight rejected",
                    ));
                }
                dst.copy_from_slice(src);
                Ok(())
            }
        }
    }

    /// Decodes a half-open column tile `[col_start, col_end)` of row `row` into `dst`.
    pub fn decode_tile_into(
        &self,
        row: usize,
        col_start: usize,
        col_end: usize,
        dst: &mut [f32],
    ) -> CoreResult<()> {
        if col_start >= col_end || col_end > self.cols() || dst.len() != col_end - col_start {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantWeightMatrix::decode_tile_into",
                format!(
                    "invalid tile [{col_start}, {col_end}) for cols={} dst.len={}",
                    self.cols(),
                    dst.len()
                ),
            ));
        }
        let mut row_buf = vec![0.0_f32; self.cols()];
        self.decode_row_into(row, &mut row_buf)?;
        dst.copy_from_slice(&row_buf[col_start..col_end]);
        Ok(())
    }
}

fn decode_sym_int_row(
    row: usize,
    cols: usize,
    bits: u8,
    group_size: usize,
    scales_f16_le: &[u8],
    packed_codes: &[u8],
    dst: &mut [f32],
) -> CoreResult<()> {
    let gpr = checked_groups_per_row(cols as u64, group_size as u64)? as usize;
    let gcb = checked_group_code_bytes(group_size as u64, u64::from(bits))? as usize;
    let sign_bit = 1_u32 << (bits - 1);
    let modulus = 1_i32 << bits;
    let base_g = row * gpr;
    for g in 0..gpr {
        let s_off = (base_g + g) * 2;
        let s_bits = u16::from_le_bytes([scales_f16_le[s_off], scales_f16_le[s_off + 1]]);
        let scale = validate_non_neg_f16_scale(s_bits, "QuantWeightMatrix::SymInt")?;
        let c_off = (base_g + g) * gcb;
        let codes = bits_unpack_lsb0(&packed_codes[c_off..c_off + gcb], group_size, bits)?;
        let col_base = g * group_size;
        let valid_len = (cols - col_base).min(group_size);
        for (pos, &code) in codes.iter().enumerate() {
            if code == sign_bit {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QuantWeightMatrix::SymInt",
                    format!("reserved symmetric min code 0x{code:x} at row {row} group {g}"),
                ));
            }
            if pos >= valid_len {
                if code != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::SymInt",
                        format!("dirty tail code 0x{code:x} at row {row} group {g}"),
                    ));
                }
                continue;
            }
            let signed = if (code & sign_bit) != 0 {
                (code as i32) - modulus
            } else {
                code as i32
            };
            dst[col_base + pos] = (signed as f32) * scale;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_affine_zp_row(
    row: usize,
    cols: usize,
    bits: u8,
    group_size: usize,
    scales_f16_le: &[u8],
    zero_points: &[u8],
    packed_codes: &[u8],
    dst: &mut [f32],
) -> CoreResult<()> {
    let gpr = checked_groups_per_row(cols as u64, group_size as u64)? as usize;
    let gcb = checked_group_code_bytes(group_size as u64, u64::from(bits))? as usize;
    let qmax = ((1_u32 << bits) - 1) as u8;
    let base_g = row * gpr;
    for g in 0..gpr {
        let s_off = (base_g + g) * 2;
        let s_bits = u16::from_le_bytes([scales_f16_le[s_off], scales_f16_le[s_off + 1]]);
        let scale = validate_non_neg_f16_scale(s_bits, "QuantWeightMatrix::AffineZp")?;
        let z = zero_points[base_g + g];
        if z > qmax {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantWeightMatrix::AffineZp",
                format!("zero_point {z} exceeds qmax {qmax}"),
            ));
        }
        let c_off = (base_g + g) * gcb;
        let codes = bits_unpack_lsb0(&packed_codes[c_off..c_off + gcb], group_size, bits)?;
        let col_base = g * group_size;
        let valid_len = (cols - col_base).min(group_size);
        let z_f32 = f32::from(z);
        for (pos, &u) in codes.iter().enumerate() {
            if pos >= valid_len {
                if u != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::AffineZp",
                        "dirty tail code in affine_zp",
                    ));
                }
                continue;
            }
            dst[col_base + pos] = scale * ((u as f32) - z_f32);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_affine_bias_row(
    row: usize,
    cols: usize,
    bits: u8,
    group_size: usize,
    scales_f16_le: &[u8],
    biases_f16_le: &[u8],
    packed_codes: &[u8],
    dst: &mut [f32],
) -> CoreResult<()> {
    let gpr = checked_groups_per_row(cols as u64, group_size as u64)? as usize;
    let gcb = checked_group_code_bytes(group_size as u64, u64::from(bits))? as usize;
    let base_g = row * gpr;
    for g in 0..gpr {
        let s_off = (base_g + g) * 2;
        let s_bits = u16::from_le_bytes([scales_f16_le[s_off], scales_f16_le[s_off + 1]]);
        let scale = validate_non_neg_f16_scale(s_bits, "QuantWeightMatrix::AffineBias")?;
        let b_bits = u16::from_le_bytes([biases_f16_le[s_off], biases_f16_le[s_off + 1]]);
        let bias = f16_to_f32(b_bits);
        if !bias.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantWeightMatrix::AffineBias",
                format!("non-finite FP16 bias 0x{b_bits:04x}"),
            ));
        }
        let c_off = (base_g + g) * gcb;
        let codes = bits_unpack_lsb0(&packed_codes[c_off..c_off + gcb], group_size, bits)?;
        let col_base = g * group_size;
        let valid_len = (cols - col_base).min(group_size);
        for (pos, &u) in codes.iter().enumerate() {
            if pos >= valid_len {
                if u != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::AffineBias",
                        "dirty tail code in affine_bias",
                    ));
                }
                continue;
            }
            dst[col_base + pos] = scale * (u as f32) + bias;
        }
    }
    Ok(())
}

fn decode_bin1_row(
    row: usize,
    cols: usize,
    group_size: usize,
    scales_f16_le: &[u8],
    packed_bits: &[u8],
    dst: &mut [f32],
) -> CoreResult<()> {
    let gpr = checked_groups_per_row(cols as u64, group_size as u64)? as usize;
    let gcb = checked_group_code_bytes(group_size as u64, 1)? as usize;
    let base_g = row * gpr;
    for g in 0..gpr {
        let s_off = (base_g + g) * 2;
        let s_bits = u16::from_le_bytes([scales_f16_le[s_off], scales_f16_le[s_off + 1]]);
        let scale = validate_non_neg_f16_scale(s_bits, "QuantWeightMatrix::Bin1")?;
        let c_off = (base_g + g) * gcb;
        let bits = bits_unpack_lsb0(&packed_bits[c_off..c_off + gcb], group_size, 1)?;
        let col_base = g * group_size;
        let valid_len = (cols - col_base).min(group_size);
        for (pos, &b) in bits.iter().enumerate() {
            if pos >= valid_len {
                if b != 0 {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::Bin1",
                        "dirty tail bit in bin1",
                    ));
                }
                continue;
            }
            dst[col_base + pos] = if b != 0 { -scale } else { scale };
        }
    }
    Ok(())
}

fn decode_ds_fp8_row(
    row: usize,
    cols: usize,
    fp8_weights: &[u8],
    ue8m0_scales: &[u8],
    dst: &mut [f32],
) -> CoreResult<()> {
    let scale_cols = cols.div_ceil(32);
    let sr = row / 32;
    let s_row = &ue8m0_scales[sr * scale_cols..(sr + 1) * scale_cols];
    let w_row = &fp8_weights[row * cols..(row + 1) * cols];
    for (c, &q) in w_row.iter().enumerate() {
        let sb = s_row[c / 32];
        if sb == 0xFF {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantWeightMatrix::DsFp8_32x32",
                "UE8M0 0xFF scale byte forbidden",
            ));
        }
        let wf = fp8_e4m3_to_f32(q);
        if !wf.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantWeightMatrix::DsFp8_32x32",
                format!("non-finite FP8 E4M3FN byte 0x{q:02x}"),
            ));
        }
        let val = wf * ue8m0_to_f32(sb);
        if !val.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "QuantWeightMatrix::DsFp8_32x32",
                "dequantized FP8 weight overflowed f32",
            ));
        }
        dst[c] = val;
    }
    Ok(())
}

fn decode_ih4_row(
    row: usize,
    cols: usize,
    rate: Ih4Rate,
    group_size: usize,
    scales_f16_le: &[u8],
    swar_words: &[u32],
    dst: &mut [f32],
) -> CoreResult<()> {
    let wpr = Ih4SwarTensor::expected_swar_words(cols, rate)?;
    let gpr = cols.div_ceil(group_size);
    let row_words = &swar_words[row * wpr..(row + 1) * wpr];
    let total_bits = (cols / 4) * usize::from(rate.bits_per_4());
    let rem_bits = total_bits % 32;
    if rem_bits != 0
        && let Some(&last_word) = row_words.last()
    {
        let tail_mask = !((1_u32 << rem_bits) - 1);
        if (last_word & tail_mask) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantWeightMatrix::Ih4Swar",
                "dirty tail bits in IH-4 SWAR row",
            ));
        }
    }
    let mut scales = Vec::with_capacity(gpr);
    let base_g = row * gpr;
    for g in 0..gpr {
        let off = (base_g + g) * 2;
        let bits = u16::from_le_bytes([scales_f16_le[off], scales_f16_le[off + 1]]);
        scales.push(validate_non_neg_f16_scale(
            bits,
            "QuantWeightMatrix::Ih4Swar",
        )?);
    }
    if group_size < 4 || !group_size.is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "QuantWeightMatrix::Ih4Swar",
            format!("IH-4 group_size {group_size} must be a positive multiple of 4"),
        ));
    }
    let b4 = u32::from(rate.bits_per_4());
    let mask = (1_u64 << b4) - 1;
    let qpg = group_size / 4;
    let mut word_idx = 0_usize;
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    for q_idx in 0..(cols / 4) {
        if acc_bits < b4 {
            acc |= u64::from(row_words[word_idx]) << acc_bits;
            word_idx += 1;
            acc_bits += 32;
        }
        let code = (acc & mask) as u32;
        acc >>= b4;
        acc_bits -= b4;
        let w = ih4_decode_quad_alu(code, rate, scales[q_idx / qpg]);
        dst[q_idx * 4..q_idx * 4 + 4].copy_from_slice(&w);
    }
    Ok(())
}

pub(crate) fn validate_out_pair_header(mat: &OutPairMatrix) -> CoreResult<()> {
    let _ = check_2d_dims(mat.rows, mat.cols, "QuantWeightMatrix::OutPair")?;
    if !(1..=9).contains(&mat.bits_per_pair) {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "QuantWeightMatrix::OutPair",
            format!("bits_per_pair {} outside 1..=9", mat.bits_per_pair),
        ));
    }
    let expected_cb = 1_usize << usize::from(mat.bits_per_pair);
    if mat.codebook_f16.len() != expected_cb {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "QuantWeightMatrix::OutPair",
            "OutPair codebook length mismatch",
        ));
    }
    if mat.row_scales_f16.len() != mat.rows {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "QuantWeightMatrix::OutPair",
            "OutPair row_scales_f16 length mismatch",
        ));
    }
    let pair_rows = mat.rows.div_ceil(2);
    let total_pairs = pair_rows.checked_mul(mat.cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "OutPair",
            "pair count overflow",
        )
    })?;
    let total_bits = total_pairs
        .checked_mul(usize::from(mat.bits_per_pair))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "OutPair",
                "bit count overflow",
            )
        })?;
    let expected_bytes = total_bits.div_ceil(8);
    if mat.bits_per_pair == 9
        && mat.packed_indices.len() == total_pairs
        && mat.packed_indices.len() != expected_bytes
    {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "QuantWeightMatrix::OutPair",
            "OutPair b=9 stream appears truncated to u8",
        ));
    }
    if mat.packed_indices.len() != expected_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "QuantWeightMatrix::OutPair",
            format!(
                "OutPair packed_indices len {} != expected {expected_bytes}",
                mat.packed_indices.len()
            ),
        ));
    }
    let rem = total_bits % 8;
    if rem != 0
        && let Some(&last) = mat.packed_indices.last()
    {
        let tail_mask = !((1_u8 << rem) - 1);
        if (last & tail_mask) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantWeightMatrix::OutPair",
                "dirty tail padding bits in OutPair packed_indices",
            ));
        }
    }
    Ok(())
}

fn decode_out_pair_row(mat: &OutPairMatrix, row: usize, dst: &mut [f32]) -> CoreResult<()> {
    validate_out_pair_header(mat)?;
    let row_scale = validate_non_neg_f16_scale(mat.row_scales_f16[row], "OutPair::decode_row")?;
    let b = usize::from(mat.bits_per_pair);
    let mask = (1_u32 << b) - 1;
    let pair_row = row / 2;
    let lane = row % 2;
    let start_bit = pair_row * mat.cols * b;
    for (k, slot) in dst.iter_mut().enumerate().take(mat.cols) {
        let bit_pos = start_bit + k * b;
        let byte_idx = bit_pos / 8;
        let bit_off = bit_pos % 8;
        let mut word = u32::from(mat.packed_indices[byte_idx]);
        if byte_idx + 1 < mat.packed_indices.len() {
            word |= u32::from(mat.packed_indices[byte_idx + 1]) << 8;
        }
        if byte_idx + 2 < mat.packed_indices.len() {
            word |= u32::from(mat.packed_indices[byte_idx + 2]) << 16;
        }
        let code_idx = ((word >> bit_off) & mask) as usize;
        let cb_bits = mat.codebook_f16[code_idx][lane];
        let c_val = f16_to_f32(cb_bits);
        if !c_val.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::CodebookInvalid,
                "OutPair::decode_row",
                format!("non-finite FP16 centroid 0x{cb_bits:04x}"),
            ));
        }
        let val = row_scale * c_val;
        if !val.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "OutPair::decode_row",
                "decoded OutPair weight overflowed f32",
            ));
        }
        *slot = val;
    }
    Ok(())
}
