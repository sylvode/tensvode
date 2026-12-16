//! Row- and tile-level quantized weight matrix container (`QuantWeightMatrix`).
//!
//! Decodes individual rows or tiles on demand without ever materializing an entire
//! `[rows, cols]` quantized matrix into dense FP32 RAM (`Q10`, `Q14`, `Q15`, `Q53`, `Q66`, `Q75`).

use crate::weights_decode::validate_out_pair_header;
use tensvode_quant_codec::{Ih4Rate, Ih4SwarTensor};
use tensvode_quant_core::{
    CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode, checked_group_code_bytes,
    checked_groups_per_row,
};
use tensvode_quant_vector::OutPairMatrix;

const WEIGHT_PAYLOAD_DOMAIN: &str = "weight_matrix_payload";

/// Unified row-strided quantized weight matrix supporting on-demand row/tile decoding.
#[derive(Clone, Debug, PartialEq)]
pub enum QuantWeightMatrix {
    /// Row-wise symmetric integer (`tv.sym_int{2,3,4,6,8}_v1`), reserving `-2^(b-1)`.
    SymInt {
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        packed_codes: Vec<u8>,
    },
    /// Row-wise affine integer zero-point (`tv.affine_zp_v1`): `s * (u - z)`.
    AffineZp {
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        zero_points: Vec<u8>,
        packed_codes: Vec<u8>,
    },
    /// Row-wise affine float-bias (`tv.affine_bias_v1`): `s * u + a`.
    AffineBias {
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        biases_f16_le: Vec<u8>,
        packed_codes: Vec<u8>,
    },
    /// Row-wise 1-bit sign weights (`tv.bin1_v1`).
    Bin1 {
        rows: usize,
        cols: usize,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        packed_bits: Vec<u8>,
    },
    /// Row-strided NF4 blocks (`tv.nf4_v1`, `36 B` per `64` elems).
    Nf4 {
        rows: usize,
        cols: usize,
        raw_blocks: Vec<u8>,
    },
    /// Row-strided standard GGML `Q4_0` (`18 B` per `32` elems).
    GgmlQ40 {
        rows: usize,
        cols: usize,
        raw_blocks: Vec<u8>,
    },
    /// Row-strided standard GGML `Q8_0` (`34 B` per `32` elems).
    GgmlQ80 {
        rows: usize,
        cols: usize,
        raw_blocks: Vec<u8>,
    },
    /// Row-strided standard GGML `Q4_K` (`144 B` per `256` elems).
    GgmlQ4K {
        rows: usize,
        cols: usize,
        raw_blocks: Vec<u8>,
    },
    /// Row-strided standard GGML interleaved `Q6_K` (`210 B` per `256` elems).
    GgmlQ6K {
        rows: usize,
        cols: usize,
        raw_blocks: Vec<u8>,
    },
    /// DeepSeek-V4.1 native `MXFP4` (`I8 [rows, cols/2]` + `UE8M0 [rows, ceil(cols/32)]`).
    DsMxfp4 {
        rows: usize,
        cols: usize,
        i8_packed: Vec<u8>,
        ue8m0_scales: Vec<u8>,
    },
    /// DeepSeek-V4.1 native 2D `32x32` `FP8 E4M3FN` + `UE8M0` direct multiplier.
    DsFp8_32x32 {
        rows: usize,
        cols: usize,
        fp8_weights: Vec<u8>,
        ue8m0_scales: Vec<u8>,
    },
    /// Row-strided pure-ALU 4D implicit lattice SWAR (`tv.ds_ih4_swar_v1`).
    Ih4Swar {
        rows: usize,
        cols: usize,
        rate: Ih4Rate,
        group_size: usize,
        scales_f16_le: Vec<u8>,
        swar_words: Vec<u32>,
    },
    /// 2D output-row paired codebook matrix (`tv.ds_pair_v1`).
    OutPair(OutPairMatrix),
    /// Unquantized row-major FP32 reference matrix (`ggml.f32_v1`).
    DenseF32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
}

pub(crate) fn check_2d_dims(rows: usize, cols: usize, ctx: &'static str) -> CoreResult<usize> {
    if rows == 0 || cols == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!("matrix dimensions must be positive, got [{rows}, {cols}]"),
        ));
    }
    rows.checked_mul(cols).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            "matrix element count overflow",
        )
    })
}

fn check_row_block_bytes(
    rows: usize,
    cols: usize,
    blk_elems: usize,
    blk_bytes: usize,
    raw_len: usize,
    ctx: &'static str,
) -> CoreResult<usize> {
    let _ = check_2d_dims(rows, cols, ctx)?;
    if !cols.is_multiple_of(blk_elems) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!("cols ({cols}) must be divisible by block_elems ({blk_elems})"),
        ));
    }
    let row_bytes = (cols / blk_elems).checked_mul(blk_bytes).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            "row byte count overflow",
        )
    })?;
    let total = rows.checked_mul(row_bytes).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            "total byte count overflow",
        )
    })?;
    if raw_len != total {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            ctx,
            format!("raw byte len {raw_len} != expected {total}"),
        ));
    }
    Ok(row_bytes)
}

impl QuantWeightMatrix {
    /// Returns output rows (`N`).
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::SymInt { rows, .. }
            | Self::AffineZp { rows, .. }
            | Self::AffineBias { rows, .. }
            | Self::Bin1 { rows, .. }
            | Self::Nf4 { rows, .. }
            | Self::GgmlQ40 { rows, .. }
            | Self::GgmlQ80 { rows, .. }
            | Self::GgmlQ4K { rows, .. }
            | Self::GgmlQ6K { rows, .. }
            | Self::DsMxfp4 { rows, .. }
            | Self::DsFp8_32x32 { rows, .. }
            | Self::Ih4Swar { rows, .. }
            | Self::DenseF32 { rows, .. } => *rows,
            Self::OutPair(mat) => mat.rows,
        }
    }

    /// Returns input columns (`K`).
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::SymInt { cols, .. }
            | Self::AffineZp { cols, .. }
            | Self::AffineBias { cols, .. }
            | Self::Bin1 { cols, .. }
            | Self::Nf4 { cols, .. }
            | Self::GgmlQ40 { cols, .. }
            | Self::GgmlQ80 { cols, .. }
            | Self::GgmlQ4K { cols, .. }
            | Self::GgmlQ6K { cols, .. }
            | Self::DsMxfp4 { cols, .. }
            | Self::DsFp8_32x32 { cols, .. }
            | Self::Ih4Swar { cols, .. }
            | Self::DenseF32 { cols, .. } => *cols,
            Self::OutPair(mat) => mat.cols,
        }
    }

    /// Returns the canonical registered `FormatKey.id` string for this matrix.
    #[must_use]
    pub fn format_id(&self) -> &'static str {
        match self {
            Self::SymInt { bits: 2, .. } => "tv.sym_int2_v1",
            Self::SymInt { bits: 3, .. } => "tv.sym_int3_v1",
            Self::SymInt { bits: 4, .. } => "tv.sym_int4_v1",
            Self::SymInt { bits: 6, .. } => "tv.sym_int6_v1",
            Self::SymInt { .. } => "tv.sym_int8_v1",
            Self::AffineZp { .. } => "tv.affine_zp_v1",
            Self::AffineBias { .. } => "tv.affine_bias_v1",
            Self::Bin1 { .. } => "tv.bin1_v1",
            Self::Nf4 { .. } => "tv.nf4_v1",
            Self::GgmlQ40 { .. } => "ggml.q4_0_v1",
            Self::GgmlQ80 { .. } => "ggml.q8_0_v1",
            Self::GgmlQ4K { .. } => "ggml.q4_k_v1",
            Self::GgmlQ6K { .. } => "ggml.q6_k_v1",
            Self::DsMxfp4 { .. } => "tv.ds_mxfp4_v1",
            Self::DsFp8_32x32 { .. } => "tv.ds_fp8_32x32_v1",
            Self::Ih4Swar { .. } => "tv.ds_ih4_swar_v1",
            Self::OutPair(_) => "tv.ds_pair_v1",
            Self::DenseF32 { .. } => "ggml.f32_v1",
        }
    }

    /// Returns the nominal `bits_x100` rate for `QuantSpec` metadata.
    #[must_use]
    pub fn bits_x100(&self) -> u32 {
        match self {
            Self::SymInt { bits, .. }
            | Self::AffineZp { bits, .. }
            | Self::AffineBias { bits, .. } => u32::from(*bits) * 100,
            Self::Bin1 { .. } => 100,
            Self::Nf4 { .. } | Self::GgmlQ40 { .. } | Self::GgmlQ4K { .. } => 450,
            Self::GgmlQ80 { .. } => 850,
            Self::GgmlQ6K { .. } => 656,
            Self::DsMxfp4 { .. } => 425,
            Self::DsFp8_32x32 { .. } => 801,
            Self::Ih4Swar { rate, .. } => rate.bpw_x100(),
            Self::OutPair(mat) => u32::from(mat.bits_per_pair) * 50,
            Self::DenseF32 { .. } => 3200,
        }
    }

    /// Returns the K-axis quantization group/block size governing column-slice alignment.
    #[must_use]
    pub fn col_group_size(&self) -> usize {
        match self {
            Self::SymInt { group_size, .. }
            | Self::AffineZp { group_size, .. }
            | Self::AffineBias { group_size, .. }
            | Self::Bin1 { group_size, .. }
            | Self::Ih4Swar { group_size, .. } => *group_size,
            Self::Nf4 { .. } => 64,
            Self::GgmlQ40 { .. }
            | Self::GgmlQ80 { .. }
            | Self::DsMxfp4 { .. }
            | Self::DsFp8_32x32 { .. } => 32,
            Self::GgmlQ4K { .. } | Self::GgmlQ6K { .. } => 256,
            Self::OutPair(_) | Self::DenseF32 { .. } => 1,
        }
    }

    /// Returns the N-axis row coupling block size (`1` independent, `2` `OutPair`, `32` `DsFp8_32x32`).
    #[must_use]
    pub fn row_block_size(&self) -> usize {
        match self {
            Self::DsFp8_32x32 { .. } => 32,
            Self::OutPair(_) => 2,
            _ => 1,
        }
    }

    /// Returns the exact encoded payload size in bytes.
    #[must_use]
    pub fn encoded_payload_bytes(&self) -> u64 {
        match self {
            Self::SymInt {
                scales_f16_le,
                packed_codes,
                ..
            } => (scales_f16_le.len() + packed_codes.len()) as u64,
            Self::AffineZp {
                scales_f16_le,
                zero_points,
                packed_codes,
                ..
            } => (scales_f16_le.len() + zero_points.len() + packed_codes.len()) as u64,
            Self::AffineBias {
                scales_f16_le,
                biases_f16_le,
                packed_codes,
                ..
            } => (scales_f16_le.len() + biases_f16_le.len() + packed_codes.len()) as u64,
            Self::Bin1 {
                scales_f16_le,
                packed_bits,
                ..
            } => (scales_f16_le.len() + packed_bits.len()) as u64,
            Self::Nf4 { raw_blocks, .. }
            | Self::GgmlQ40 { raw_blocks, .. }
            | Self::GgmlQ80 { raw_blocks, .. }
            | Self::GgmlQ4K { raw_blocks, .. }
            | Self::GgmlQ6K { raw_blocks, .. } => raw_blocks.len() as u64,
            Self::DsMxfp4 {
                i8_packed,
                ue8m0_scales,
                ..
            } => (i8_packed.len() + ue8m0_scales.len()) as u64,
            Self::DsFp8_32x32 {
                fp8_weights,
                ue8m0_scales,
                ..
            } => (fp8_weights.len() + ue8m0_scales.len()) as u64,
            Self::Ih4Swar {
                scales_f16_le,
                swar_words,
                ..
            } => (scales_f16_le.len() + swar_words.len() * 4) as u64,
            Self::OutPair(mat) => mat.payload_bytes().unwrap_or(0),
            Self::DenseF32 { data, .. } => (data.len() * 4) as u64,
        }
    }

    /// Computes a deterministic `TVQ1:weight_matrix_payload` digest over encoded bytes.
    #[must_use]
    pub fn payload_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_str(self.format_id());
        enc.write_u64(self.rows() as u64);
        enc.write_u64(self.cols() as u64);
        match self {
            Self::SymInt {
                bits,
                group_size,
                scales_f16_le,
                packed_codes,
                ..
            } => {
                enc.write_u8(*bits);
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_bytes(packed_codes);
            }
            Self::AffineZp {
                bits,
                group_size,
                scales_f16_le,
                zero_points,
                packed_codes,
                ..
            } => {
                enc.write_u8(*bits);
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_bytes(zero_points);
                enc.write_bytes(packed_codes);
            }
            Self::AffineBias {
                bits,
                group_size,
                scales_f16_le,
                biases_f16_le,
                packed_codes,
                ..
            } => {
                enc.write_u8(*bits);
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_bytes(biases_f16_le);
                enc.write_bytes(packed_codes);
            }
            Self::Bin1 {
                group_size,
                scales_f16_le,
                packed_bits,
                ..
            } => {
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_bytes(packed_bits);
            }
            Self::Nf4 { raw_blocks, .. }
            | Self::GgmlQ40 { raw_blocks, .. }
            | Self::GgmlQ80 { raw_blocks, .. }
            | Self::GgmlQ4K { raw_blocks, .. }
            | Self::GgmlQ6K { raw_blocks, .. } => enc.write_bytes(raw_blocks),
            Self::DsMxfp4 {
                i8_packed,
                ue8m0_scales,
                ..
            } => {
                enc.write_bytes(i8_packed);
                enc.write_bytes(ue8m0_scales);
            }
            Self::DsFp8_32x32 {
                fp8_weights,
                ue8m0_scales,
                ..
            } => {
                enc.write_bytes(fp8_weights);
                enc.write_bytes(ue8m0_scales);
            }
            Self::Ih4Swar {
                rate,
                group_size,
                scales_f16_le,
                swar_words,
                ..
            } => {
                enc.write_u8(rate.bits_per_4());
                enc.write_u64(*group_size as u64);
                enc.write_bytes(scales_f16_le);
                enc.write_u64(swar_words.len() as u64);
                for &w in swar_words {
                    enc.write_u32(w);
                }
            }
            Self::OutPair(mat) => enc.write_digest(&mat.digest()),
            Self::DenseF32 { data, .. } => {
                enc.write_u64(data.len() as u64);
                for &v in data {
                    let norm = if v == 0.0 { 0.0_f32 } else { v };
                    enc.write_u32(norm.to_bits());
                }
            }
        }
        enc.finish_domain(WEIGHT_PAYLOAD_DOMAIN)
    }

    /// Validates storage geometry and header invariants without expanding weights to dense RAM.
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::SymInt {
                rows,
                cols,
                bits,
                group_size,
                scales_f16_le,
                packed_codes,
            } => {
                let _ = check_2d_dims(*rows, *cols, "QuantWeightMatrix::SymInt")?;
                if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::SymInt",
                        format!("invalid sym_int bits {bits}"),
                    ));
                }
                let gpr = checked_groups_per_row(*cols as u64, *group_size as u64)? as usize;
                let gcb = checked_group_code_bytes(*group_size as u64, u64::from(*bits))? as usize;
                if scales_f16_le.len() != rows * gpr * 2 || packed_codes.len() != rows * gpr * gcb {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::SymInt",
                        "sym_int buffer length mismatch",
                    ));
                }
            }
            Self::AffineZp {
                rows,
                cols,
                bits,
                group_size,
                scales_f16_le,
                zero_points,
                packed_codes,
            } => {
                let _ = check_2d_dims(*rows, *cols, "QuantWeightMatrix::AffineZp")?;
                if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::AffineZp",
                        format!("invalid affine_zp bits {bits}"),
                    ));
                }
                let gpr = checked_groups_per_row(*cols as u64, *group_size as u64)? as usize;
                let gcb = checked_group_code_bytes(*group_size as u64, u64::from(*bits))? as usize;
                if scales_f16_le.len() != rows * gpr * 2
                    || zero_points.len() != rows * gpr
                    || packed_codes.len() != rows * gpr * gcb
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::AffineZp",
                        "affine_zp buffer length mismatch",
                    ));
                }
            }
            Self::AffineBias {
                rows,
                cols,
                bits,
                group_size,
                scales_f16_le,
                biases_f16_le,
                packed_codes,
            } => {
                let _ = check_2d_dims(*rows, *cols, "QuantWeightMatrix::AffineBias")?;
                if !matches!(bits, 2 | 3 | 4 | 6 | 8) {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::AffineBias",
                        format!("invalid affine_bias bits {bits}"),
                    ));
                }
                let gpr = checked_groups_per_row(*cols as u64, *group_size as u64)? as usize;
                let gcb = checked_group_code_bytes(*group_size as u64, u64::from(*bits))? as usize;
                if scales_f16_le.len() != rows * gpr * 2
                    || biases_f16_le.len() != rows * gpr * 2
                    || packed_codes.len() != rows * gpr * gcb
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::AffineBias",
                        "affine_bias buffer length mismatch",
                    ));
                }
            }
            Self::Bin1 {
                rows,
                cols,
                group_size,
                scales_f16_le,
                packed_bits,
            } => {
                let _ = check_2d_dims(*rows, *cols, "QuantWeightMatrix::Bin1")?;
                let gpr = checked_groups_per_row(*cols as u64, *group_size as u64)? as usize;
                let gcb = checked_group_code_bytes(*group_size as u64, 1)? as usize;
                if scales_f16_le.len() != rows * gpr * 2 || packed_bits.len() != rows * gpr * gcb {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "QuantWeightMatrix::Bin1",
                        "bin1 buffer length mismatch",
                    ));
                }
            }
            Self::Nf4 {
                rows,
                cols,
                raw_blocks,
            } => {
                let _ = check_row_block_bytes(*rows, *cols, 64, 36, raw_blocks.len(), "Nf4")?;
            }
            Self::GgmlQ40 {
                rows,
                cols,
                raw_blocks,
            } => {
                let _ = check_row_block_bytes(*rows, *cols, 32, 18, raw_blocks.len(), "GgmlQ40")?;
            }
            Self::GgmlQ80 {
                rows,
                cols,
                raw_blocks,
            } => {
                let _ = check_row_block_bytes(*rows, *cols, 32, 34, raw_blocks.len(), "GgmlQ80")?;
            }
            Self::GgmlQ4K {
                rows,
                cols,
                raw_blocks,
            } => {
                let _ = check_row_block_bytes(*rows, *cols, 256, 144, raw_blocks.len(), "GgmlQ4K")?;
            }
            Self::GgmlQ6K {
                rows,
                cols,
                raw_blocks,
            } => {
                let _ = check_row_block_bytes(*rows, *cols, 256, 210, raw_blocks.len(), "GgmlQ6K")?;
            }
            Self::DsMxfp4 {
                rows,
                cols,
                i8_packed,
                ue8m0_scales,
            } => {
                let _ = check_2d_dims(*rows, *cols, "DsMxfp4")?;
                if !cols.is_multiple_of(2)
                    || i8_packed.len() != rows * (cols / 2)
                    || ue8m0_scales.len() != rows * cols.div_ceil(32)
                {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "DsMxfp4",
                        "MXFP4 shape or buffer length mismatch",
                    ));
                }
            }
            Self::DsFp8_32x32 {
                rows,
                cols,
                fp8_weights,
                ue8m0_scales,
            } => {
                let total = check_2d_dims(*rows, *cols, "DsFp8_32x32")?;
                let exp_scales = rows.div_ceil(32) * cols.div_ceil(32);
                if fp8_weights.len() != total || ue8m0_scales.len() != exp_scales {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "DsFp8_32x32",
                        "FP8 32x32 buffer length mismatch",
                    ));
                }
            }
            Self::Ih4Swar {
                rows,
                cols,
                rate,
                group_size,
                scales_f16_le,
                swar_words,
            } => {
                let _ = check_2d_dims(*rows, *cols, "Ih4Swar")?;
                if *group_size == 0 || !group_size.is_multiple_of(4) {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "Ih4Swar",
                        "IH-4 group_size must be a positive multiple of 4",
                    ));
                }
                let wpr = Ih4SwarTensor::expected_swar_words(*cols, *rate)?;
                let gpr = cols.div_ceil(*group_size);
                if scales_f16_le.len() != rows * gpr * 2 || swar_words.len() != rows * wpr {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "Ih4Swar",
                        "IH-4 SWAR buffer length mismatch",
                    ));
                }
            }
            Self::OutPair(mat) => validate_out_pair_header(mat)?,
            Self::DenseF32 { rows, cols, data } => {
                let total = check_2d_dims(*rows, *cols, "DenseF32")?;
                if data.len() != total {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "DenseF32",
                        format!("dense data len {} != expected {total}", data.len()),
                    ));
                }
            }
        }
        Ok(())
    }
}
