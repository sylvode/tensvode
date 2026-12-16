//! Encoding constructors for [`QuantWeightMatrix`].

use crate::weights::{QuantWeightMatrix, check_2d_dims};
use tensvode_quant_codec::{
    Ih4Rate, encode_ds_fp8_32x32, encode_ds_mxfp4_block, encode_ih4_swar, encode_nf4_blocks,
    encode_q4_0_standard, encode_q4_k_standard, encode_q6_k_standard, encode_q8_0_standard,
    quantize_affine_bias, quantize_affine_zp, quantize_bin1, quantize_sym_int,
};
use tensvode_quant_core::{CancelToken, CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_vector::train_out_pair_matrix;

impl QuantWeightMatrix {
    /// Encodes dense FP32 `[rows, cols]` row-wise into `QuantWeightMatrix::SymInt`.
    pub fn encode_sym_int(
        weights: &[f32],
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
    ) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_sym_int")?;
        if weights.len() != total {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_sym_int",
                "weights length mismatch",
            ));
        }
        let mut scales_f16_le = Vec::new();
        let mut packed_codes = Vec::new();
        for r in 0..rows {
            let enc = quantize_sym_int(&weights[r * cols..(r + 1) * cols], bits, group_size)?;
            scales_f16_le.extend_from_slice(&enc.scales_f16_le);
            packed_codes.extend_from_slice(&enc.packed_codes);
        }
        Ok(Self::SymInt {
            rows,
            cols,
            bits,
            group_size,
            scales_f16_le,
            packed_codes,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` row-wise into `QuantWeightMatrix::AffineZp`.
    pub fn encode_affine_zp(
        weights: &[f32],
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
    ) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_affine_zp")?;
        if weights.len() != total {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_affine_zp",
                "weights length mismatch",
            ));
        }
        let mut scales_f16_le = Vec::new();
        let mut zero_points = Vec::new();
        let mut packed_codes = Vec::new();
        for r in 0..rows {
            let enc = quantize_affine_zp(&weights[r * cols..(r + 1) * cols], bits, group_size)?;
            scales_f16_le.extend_from_slice(&enc.scales_f16_le);
            zero_points.extend_from_slice(&enc.zero_points);
            packed_codes.extend_from_slice(&enc.packed_codes);
        }
        Ok(Self::AffineZp {
            rows,
            cols,
            bits,
            group_size,
            scales_f16_le,
            zero_points,
            packed_codes,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` row-wise into `QuantWeightMatrix::AffineBias`.
    pub fn encode_affine_bias(
        weights: &[f32],
        rows: usize,
        cols: usize,
        bits: u8,
        group_size: usize,
    ) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_affine_bias")?;
        if weights.len() != total {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_affine_bias",
                "weights length mismatch",
            ));
        }
        let mut scales_f16_le = Vec::new();
        let mut biases_f16_le = Vec::new();
        let mut packed_codes = Vec::new();
        for r in 0..rows {
            let enc = quantize_affine_bias(&weights[r * cols..(r + 1) * cols], bits, group_size)?;
            scales_f16_le.extend_from_slice(&enc.scales_f16_le);
            biases_f16_le.extend_from_slice(&enc.biases_f16_le);
            packed_codes.extend_from_slice(&enc.packed_codes);
        }
        Ok(Self::AffineBias {
            rows,
            cols,
            bits,
            group_size,
            scales_f16_le,
            biases_f16_le,
            packed_codes,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` row-wise into `QuantWeightMatrix::Bin1`.
    pub fn encode_bin1(
        weights: &[f32],
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_bin1")?;
        if weights.len() != total {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_bin1",
                "weights length mismatch",
            ));
        }
        let mut scales_f16_le = Vec::new();
        let mut packed_bits = Vec::new();
        for r in 0..rows {
            let enc = quantize_bin1(&weights[r * cols..(r + 1) * cols], group_size)?;
            scales_f16_le.extend_from_slice(&enc.scales_f16_le);
            packed_bits.extend_from_slice(&enc.packed_bits);
        }
        Ok(Self::Bin1 {
            rows,
            cols,
            group_size,
            scales_f16_le,
            packed_bits,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::Nf4`.
    pub fn encode_nf4(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_nf4")?;
        if weights.len() != total || !cols.is_multiple_of(64) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_nf4",
                "NF4 requires weights.len() == rows * cols and cols % 64 == 0",
            ));
        }
        Ok(Self::Nf4 {
            rows,
            cols,
            raw_blocks: encode_nf4_blocks(weights)?,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::GgmlQ40`.
    pub fn encode_q4_0(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_q4_0")?;
        if weights.len() != total || !cols.is_multiple_of(32) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_q4_0",
                "Q4_0 requires weights.len() == rows * cols and cols % 32 == 0",
            ));
        }
        Ok(Self::GgmlQ40 {
            rows,
            cols,
            raw_blocks: encode_q4_0_standard(weights)?,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::GgmlQ80`.
    pub fn encode_q8_0(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_q8_0")?;
        if weights.len() != total || !cols.is_multiple_of(32) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_q8_0",
                "Q8_0 requires weights.len() == rows * cols and cols % 32 == 0",
            ));
        }
        Ok(Self::GgmlQ80 {
            rows,
            cols,
            raw_blocks: encode_q8_0_standard(weights)?,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::GgmlQ4K`.
    pub fn encode_q4_k(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_q4_k")?;
        if weights.len() != total || !cols.is_multiple_of(256) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_q4_k",
                "Q4_K requires weights.len() == rows * cols and cols % 256 == 0",
            ));
        }
        Ok(Self::GgmlQ4K {
            rows,
            cols,
            raw_blocks: encode_q4_k_standard(weights)?,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::GgmlQ6K`.
    pub fn encode_q6_k(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_q6_k")?;
        if weights.len() != total || !cols.is_multiple_of(256) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_q6_k",
                "Q6_K requires weights.len() == rows * cols and cols % 256 == 0",
            ));
        }
        Ok(Self::GgmlQ6K {
            rows,
            cols,
            raw_blocks: encode_q6_k_standard(weights)?,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::DsMxfp4`.
    pub fn encode_ds_mxfp4(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let (i8_packed, ue8m0_scales) = encode_ds_mxfp4_block(weights, rows, cols)?;
        Ok(Self::DsMxfp4 {
            rows,
            cols,
            i8_packed,
            ue8m0_scales,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::DsFp8_32x32`.
    pub fn encode_ds_fp8_32x32(weights: &[f32], rows: usize, cols: usize) -> CoreResult<Self> {
        let (fp8_weights, ue8m0_scales) = encode_ds_fp8_32x32(weights, rows, cols)?;
        Ok(Self::DsFp8_32x32 {
            rows,
            cols,
            fp8_weights,
            ue8m0_scales,
        })
    }

    /// Encodes dense FP32 `[rows, cols]` row-wise into `QuantWeightMatrix::Ih4Swar`.
    pub fn encode_ih4_swar(
        weights: &[f32],
        rows: usize,
        cols: usize,
        rate: Ih4Rate,
        group_size: usize,
    ) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "encode_ih4_swar")?;
        if weights.len() != total {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_ih4_swar",
                "weights length mismatch",
            ));
        }
        let mut scales_f16_le = Vec::new();
        let mut swar_words = Vec::new();
        for r in 0..rows {
            let enc = encode_ih4_swar(&weights[r * cols..(r + 1) * cols], rate, group_size)?;
            scales_f16_le.extend_from_slice(&enc.scales_f16_le);
            swar_words.extend_from_slice(&enc.swar_words);
        }
        Ok(Self::Ih4Swar {
            rows,
            cols,
            rate,
            group_size,
            scales_f16_le,
            swar_words,
        })
    }

    /// Trains and encodes dense FP32 `[rows, cols]` into `QuantWeightMatrix::OutPair`.
    pub fn encode_out_pair(
        weights: &[f32],
        rows: usize,
        cols: usize,
        bits_per_pair: u8,
        seed: u64,
        max_iters: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Self> {
        let mat =
            train_out_pair_matrix(weights, rows, cols, bits_per_pair, seed, max_iters, cancel)?;
        Ok(Self::OutPair(mat))
    }

    /// Wraps a validated dense FP32 `[rows, cols]` matrix.
    pub fn dense_f32(rows: usize, cols: usize, data: Vec<f32>) -> CoreResult<Self> {
        let total = check_2d_dims(rows, cols, "dense_f32")?;
        if data.len() != total {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "dense_f32",
                format!("data len {} != expected {total}", data.len()),
            ));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "dense_f32",
                "non-finite dense weight rejected",
            ));
        }
        Ok(Self::DenseF32 { rows, cols, data })
    }
}
