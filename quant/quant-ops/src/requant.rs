//! Authorization-gated lossy weight requantization (`weight.requantize.v1`, `Q10`).

use crate::weights::QuantWeightMatrix;
use tensvode_quant_codec::Ih4Rate;
use tensvode_quant_core::{
    CancelToken, CoreError, CoreResult, Digest, QuantDomain, QuantErrorCode,
};
use tensvode_quant_ir::{ParamKey, QuantSpec, Variant};

/// Loss telemetry reported by `weight.requantize.v1` (`Q10`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LossReport {
    pub max_abs_err: f64,
    pub mse: f64,
    pub sqnr_db: f64,
}

/// Target format configuration for `weight.requantize.v1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequantTarget {
    SymInt {
        bits: u8,
        group_size: usize,
    },
    AffineZp {
        bits: u8,
        group_size: usize,
    },
    AffineBias {
        bits: u8,
        group_size: usize,
    },
    Bin1 {
        group_size: usize,
    },
    Nf4,
    GgmlQ40,
    GgmlQ80,
    GgmlQ4K,
    GgmlQ6K,
    DsMxfp4,
    DsFp8_32x32,
    Ih4Swar {
        rate: Ih4Rate,
        group_size: usize,
    },
    OutPair {
        bits_per_pair: u8,
        seed: u64,
        max_iters: usize,
    },
}

/// Result of an authorized lossy requantization (`weight.requantize.v1`).
#[derive(Clone, Debug)]
pub struct RequantizeOutput {
    pub matrix: QuantWeightMatrix,
    pub variant: Variant,
    pub loss: LossReport,
}

/// Lossy weight requantization (`weight.requantize.v1`, `Q10`).
///
/// Strictly enforces `allow_requantize == true`; otherwise returns
/// [`QuantErrorCode::LossyNotAuthorized`] (exit 59).
pub fn weight_requantize(
    source: &QuantWeightMatrix,
    source_variant_id: Option<Digest>,
    param_key: ParamKey,
    target: RequantTarget,
    allow_requantize: bool,
    cancel: &CancelToken,
) -> CoreResult<RequantizeOutput> {
    cancel.check("weight.requantize.v1")?;
    if !allow_requantize {
        return Err(CoreError::quant(
            QuantErrorCode::LossyNotAuthorized,
            "weight.requantize.v1",
            "secondary lossy requantization denied without allow_requantize=true",
        ));
    }
    source.validate()?;
    param_key.validate()?;

    let rows = source.rows();
    let cols = source.cols();
    let matrix = encode_from_source_streaming(source, target, cancel)?;

    let mut src_row = vec![0.0_f32; cols];
    let mut dst_row = vec![0.0_f32; cols];
    let mut max_abs_err = 0.0_f64;
    let mut sum_sq_err = 0.0_f64;
    let mut sum_sq_sig = 0.0_f64;
    for r in 0..rows {
        if r.is_multiple_of(32) {
            cancel.check("weight.requantize.v1")?;
        }
        source.decode_row_into(r, &mut src_row)?;
        matrix.decode_row_into(r, &mut dst_row)?;
        for (&s, &d) in src_row.iter().zip(dst_row.iter()) {
            let sf = f64::from(s);
            let err = (sf - f64::from(d)).abs();
            max_abs_err = max_abs_err.max(err);
            sum_sq_err += err * err;
            sum_sq_sig += sf * sf;
        }
    }
    let mse = sum_sq_err / ((rows * cols) as f64);
    let sqnr_db = if sum_sq_err == 0.0 {
        f64::INFINITY
    } else if sum_sq_sig == 0.0 {
        0.0
    } else {
        10.0 * (sum_sq_sig / sum_sq_err).log10()
    };

    let spec = QuantSpec {
        format_id: matrix.format_id().to_string(),
        domain: QuantDomain::Weight,
        group_size: matrix.col_group_size() as u32,
        bits_x100: matrix.bits_x100(),
        transform: None,
        correction: None,
        residual_stages: 0,
        codebook_digest: None,
    };
    let variant = Variant::new(
        param_key,
        spec,
        true,
        source_variant_id,
        matrix.payload_digest(),
        matrix.encoded_payload_bytes(),
    )?;

    Ok(RequantizeOutput {
        matrix,
        variant,
        loss: LossReport {
            max_abs_err,
            mse,
            sqnr_db,
        },
    })
}

fn encode_from_source_streaming(
    source: &QuantWeightMatrix,
    target: RequantTarget,
    cancel: &CancelToken,
) -> CoreResult<QuantWeightMatrix> {
    let rows = source.rows();
    let cols = source.cols();
    let mut row_buf = vec![0.0_f32; cols];
    match target {
        RequantTarget::SymInt { bits, group_size } => {
            let mut scales_f16_le = Vec::new();
            let mut packed_codes = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                let enc = tensvode_quant_codec::quantize_sym_int(&row_buf, bits, group_size)?;
                scales_f16_le.extend_from_slice(&enc.scales_f16_le);
                packed_codes.extend_from_slice(&enc.packed_codes);
            }
            Ok(QuantWeightMatrix::SymInt {
                rows,
                cols,
                bits,
                group_size,
                scales_f16_le,
                packed_codes,
            })
        }
        RequantTarget::AffineZp { bits, group_size } => {
            let mut scales_f16_le = Vec::new();
            let mut zero_points = Vec::new();
            let mut packed_codes = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                let enc = tensvode_quant_codec::quantize_affine_zp(&row_buf, bits, group_size)?;
                scales_f16_le.extend_from_slice(&enc.scales_f16_le);
                zero_points.extend_from_slice(&enc.zero_points);
                packed_codes.extend_from_slice(&enc.packed_codes);
            }
            Ok(QuantWeightMatrix::AffineZp {
                rows,
                cols,
                bits,
                group_size,
                scales_f16_le,
                zero_points,
                packed_codes,
            })
        }
        RequantTarget::AffineBias { bits, group_size } => {
            let mut scales_f16_le = Vec::new();
            let mut biases_f16_le = Vec::new();
            let mut packed_codes = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                let enc = tensvode_quant_codec::quantize_affine_bias(&row_buf, bits, group_size)?;
                scales_f16_le.extend_from_slice(&enc.scales_f16_le);
                biases_f16_le.extend_from_slice(&enc.biases_f16_le);
                packed_codes.extend_from_slice(&enc.packed_codes);
            }
            Ok(QuantWeightMatrix::AffineBias {
                rows,
                cols,
                bits,
                group_size,
                scales_f16_le,
                biases_f16_le,
                packed_codes,
            })
        }
        RequantTarget::Bin1 { group_size } => {
            let mut scales_f16_le = Vec::new();
            let mut packed_bits = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                let enc = tensvode_quant_codec::quantize_bin1(&row_buf, group_size)?;
                scales_f16_le.extend_from_slice(&enc.scales_f16_le);
                packed_bits.extend_from_slice(&enc.packed_bits);
            }
            Ok(QuantWeightMatrix::Bin1 {
                rows,
                cols,
                group_size,
                scales_f16_le,
                packed_bits,
            })
        }
        RequantTarget::Nf4 => {
            let mut raw_blocks = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                raw_blocks.extend_from_slice(&tensvode_quant_codec::encode_nf4_blocks(&row_buf)?);
            }
            Ok(QuantWeightMatrix::Nf4 {
                rows,
                cols,
                raw_blocks,
            })
        }
        RequantTarget::GgmlQ40 => {
            let mut raw_blocks = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                raw_blocks
                    .extend_from_slice(&tensvode_quant_codec::encode_q4_0_standard(&row_buf)?);
            }
            Ok(QuantWeightMatrix::GgmlQ40 {
                rows,
                cols,
                raw_blocks,
            })
        }
        RequantTarget::GgmlQ80 => {
            let mut raw_blocks = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                raw_blocks
                    .extend_from_slice(&tensvode_quant_codec::encode_q8_0_standard(&row_buf)?);
            }
            Ok(QuantWeightMatrix::GgmlQ80 {
                rows,
                cols,
                raw_blocks,
            })
        }
        RequantTarget::GgmlQ4K => {
            let mut raw_blocks = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                raw_blocks
                    .extend_from_slice(&tensvode_quant_codec::encode_q4_k_standard(&row_buf)?);
            }
            Ok(QuantWeightMatrix::GgmlQ4K {
                rows,
                cols,
                raw_blocks,
            })
        }
        RequantTarget::GgmlQ6K => {
            let mut raw_blocks = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                raw_blocks
                    .extend_from_slice(&tensvode_quant_codec::encode_q6_k_standard(&row_buf)?);
            }
            Ok(QuantWeightMatrix::GgmlQ6K {
                rows,
                cols,
                raw_blocks,
            })
        }
        RequantTarget::DsMxfp4 => {
            let mut i8_packed = Vec::new();
            let mut ue8m0_scales = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                let (p, s) = tensvode_quant_codec::encode_ds_mxfp4_block(&row_buf, 1, cols)?;
                i8_packed.extend_from_slice(&p);
                ue8m0_scales.extend_from_slice(&s);
            }
            Ok(QuantWeightMatrix::DsMxfp4 {
                rows,
                cols,
                i8_packed,
                ue8m0_scales,
            })
        }
        RequantTarget::DsFp8_32x32 => {
            let mut fp8_weights = Vec::with_capacity(rows * cols);
            let mut ue8m0_scales = Vec::with_capacity(rows.div_ceil(32) * cols.div_ceil(32));
            for r_tile in (0..rows).step_by(32) {
                cancel.check("weight.requantize.v1")?;
                let tile_rows = (rows - r_tile).min(32);
                let mut tile = vec![0.0_f32; tile_rows * cols];
                for tr in 0..tile_rows {
                    source.decode_row_into(r_tile + tr, &mut tile[tr * cols..(tr + 1) * cols])?;
                }
                let (fp8, sc) = tensvode_quant_codec::encode_ds_fp8_32x32(&tile, tile_rows, cols)?;
                fp8_weights.extend_from_slice(&fp8);
                ue8m0_scales.extend_from_slice(&sc);
            }
            Ok(QuantWeightMatrix::DsFp8_32x32 {
                rows,
                cols,
                fp8_weights,
                ue8m0_scales,
            })
        }
        RequantTarget::Ih4Swar { rate, group_size } => {
            let mut scales_f16_le = Vec::new();
            let mut swar_words = Vec::new();
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut row_buf)?;
                let enc = tensvode_quant_codec::encode_ih4_swar(&row_buf, rate, group_size)?;
                scales_f16_le.extend_from_slice(&enc.scales_f16_le);
                swar_words.extend_from_slice(&enc.swar_words);
            }
            Ok(QuantWeightMatrix::Ih4Swar {
                rows,
                cols,
                rate,
                group_size,
                scales_f16_le,
                swar_words,
            })
        }
        RequantTarget::OutPair {
            bits_per_pair,
            seed,
            max_iters,
        } => {
            let mut dense = vec![0.0_f32; rows * cols];
            for r in 0..rows {
                cancel.check("weight.requantize.v1")?;
                source.decode_row_into(r, &mut dense[r * cols..(r + 1) * cols])?;
            }
            QuantWeightMatrix::encode_out_pair(
                &dense,
                rows,
                cols,
                bits_per_pair,
                seed,
                max_iters,
                cancel,
            )
        }
    }
}
