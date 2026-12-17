//! `tensvode-export-quantize` — Post-Training Quantization (`Q8_0` & `Q4_0` block-32 RTN),
//! Activation-Aware Weight Quantization (`AWQ`-style salient channel grid-search scaling),
//! canonical `[N, K]` orientation enforcement, single-fold channel scale guards, and FP64
//! full-vocabulary perturbation scoring (`Q21`).

use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
pub use tensvode_quant_calibration::{
    ChannelFoldGuard, Digest, PerturbationScore, WeightOrientation, stats_score_layer_perturbation,
    stats_score_layer_perturbation_with_targets, validate_canonical_nk_shape,
};

#[must_use]
pub fn quantize_fp32_to_q8_0_block32(block: &[f32; 32]) -> (f32, [i8; 32]) {
    let max_abs = block.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if max_abs == 0.0 {
        return (0.0, [0_i8; 32]);
    }
    let scale = max_abs / 127.0;
    let mut q = [0_i8; 32];
    for (dst, &v) in q.iter_mut().zip(block.iter()) {
        *dst = (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    (scale, q)
}

#[must_use]
pub fn quantize_fp32_to_q4_0_block32(block: &[f32; 32]) -> (f32, [i8; 32]) {
    let max_abs = block.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if max_abs == 0.0 {
        return (0.0, [0_i8; 32]);
    }
    let scale = max_abs / 7.0;
    let mut q = [0_i8; 32];
    for (dst, &v) in q.iter_mut().zip(block.iter()) {
        *dst = (v / scale).round_ties_even().clamp(-7.0, 7.0) as i8;
    }
    (scale, q)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AwqCalibrationReport {
    pub optimal_alpha: f32,
    pub per_channel_scales: Vec<f32>,
    pub rtn_output_mse: f64,
    pub awq_output_mse: f64,
}

/// Searches $\alpha \in \{0.0, 0.1, \dots, 1.0\}$ for per-input-channel activation-aware scale
/// $s_i = (\bar{x}_i)^{\alpha}$ minimizing 4-bit quantized output reconstruction error
/// $\| X W - X \cdot \text{Dequant}_{Q4}(W \cdot \text{diag}(s)) \cdot \text{diag}(s)^{-1} \|_F^2$!
pub fn calibrate_awq_q4_channel_scales(
    calib_x: &[f32],
    weight: &[f32],
    calib_rows: usize,
    in_features: usize,
    out_features: usize,
) -> CoreResult<AwqCalibrationReport> {
    if calib_rows == 0
        || in_features == 0
        || out_features == 0
        || calib_x.len() != calib_rows * in_features
        || weight.len() != in_features * out_features
    {
        return Err(CoreError::InvalidLayout(
            "calibrate_awq_q4_channel_scales shape mismatch",
        ));
    }

    // 1. Compute reference FP32 output Y_ref = X * W
    let y_ref = matmul_f64(calib_x, weight, calib_rows, in_features, out_features);

    // 2. Mean absolute activation per input channel
    let mut mean_abs_x = vec![0.0_f64; in_features];
    for r in 0..calib_rows {
        for i in 0..in_features {
            mean_abs_x[i] += f64::from(calib_x[r * in_features + i].abs());
        }
    }
    for v in &mut mean_abs_x {
        *v = (*v / (calib_rows as f64)).max(1e-6);
    }

    let mut rtn_mse = 0.0_f64;
    let mut best_mse = f64::INFINITY;
    let mut best_alpha = 0.0_f32;
    let mut best_scales = vec![1.0_f32; in_features];

    for step in 0..=10_usize {
        let alpha = (step as f64) * 0.1;
        let scales: Vec<f32> = mean_abs_x.iter().map(|&mx| mx.powf(alpha) as f32).collect();

        // Scale rows of W (`W_scaled[i, j] = W[i, j] * s_i`), fake-quantize per output column in 4-bit
        // group-32 blocks, and unscale (`W_hat[i, j] = Q4(W_scaled)[i, j] / s_i`)!
        let mut w_hat = vec![0.0_f32; in_features * out_features];
        for col in 0..out_features {
            for blk_start in (0..in_features).step_by(32) {
                let blk_end = (blk_start + 32).min(in_features);
                let mut max_abs = 0.0_f32;
                for row in blk_start..blk_end {
                    let sv = (weight[row * out_features + col] * scales[row]).abs();
                    if sv > max_abs {
                        max_abs = sv;
                    }
                }
                let q_scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
                for row in blk_start..blk_end {
                    let sv = weight[row * out_features + col] * scales[row];
                    let dq = if q_scale > 0.0 {
                        (sv / q_scale).round_ties_even().clamp(-7.0, 7.0) * q_scale
                    } else {
                        0.0
                    };
                    w_hat[row * out_features + col] = dq / scales[row];
                }
            }
        }

        let y_hat = matmul_f64(calib_x, &w_hat, calib_rows, in_features, out_features);
        let mse: f64 = y_ref
            .iter()
            .zip(y_hat.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum::<f64>()
            / (y_ref.len() as f64);

        if step == 0 {
            rtn_mse = mse;
        }
        if mse < best_mse {
            best_mse = mse;
            best_alpha = alpha as f32;
            best_scales = scales;
        }
    }

    Ok(AwqCalibrationReport {
        optimal_alpha: best_alpha,
        per_channel_scales: best_scales,
        rtn_output_mse: rtn_mse,
        awq_output_mse: best_mse,
    })
}

fn matmul_f64(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
            }
            out[r * n + c] = acc;
        }
    }
    out
}

/// Verified canonical `[N, K]` quantization & perturbation audit report (`Q21`).
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalQuantExportReport {
    pub param_name: String,
    pub rows_n: usize,
    pub cols_k: usize,
    pub fold_digest: Digest,
    pub fp16_row_scales: Vec<u16>,
    pub perturbation: PerturbationScore,
}

/// Enforces canonical `[N, K]` orientation and applies paired channel scaling ONCE via
/// [`ChannelFoldGuard`], rejecting transposed `[K, N]` layouts or double channel folding with
/// [`QuantErrorCode::DomainMismatch`] (exit 54, `Q21`).
pub fn apply_guarded_channel_fold_nk(
    orientation: WeightOrientation,
    rows_n: usize,
    cols_k: usize,
    weights_nk: &mut [f32],
    channel_scales: &[f32],
    fold_guard: &mut ChannelFoldGuard,
) -> CoreResult<Digest> {
    validate_canonical_nk_shape(orientation, rows_n, cols_k, rows_n, cols_k)?;
    if fold_guard.cols_k != cols_k {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "export_quantize::apply_guarded_channel_fold_nk",
            format!(
                "ChannelFoldGuard cols_k={} disagrees with weight cols_k={cols_k}",
                fold_guard.cols_k
            ),
        ));
    }
    fold_guard.apply_channel_scale_once(weights_nk, rows_n, channel_scales)
}

/// Enforces canonical `[N, K]` orientation, folds paired channel scales ONCE via
/// [`ChannelFoldGuard`], applies FP16-scale 4-bit symmetric quantization, and scores exact FP64
/// full-vocabulary logit perturbation via [`stats_score_layer_perturbation`] (`Q21`).
#[allow(clippy::too_many_arguments)]
pub fn quantize_and_score_canonical_nk(
    orientation: WeightOrientation,
    rows_n: usize,
    cols_k: usize,
    calib_x: &[f32],
    calib_rows: usize,
    weights_nk: &mut [f32],
    channel_scales: &[f32],
    fold_guard: &mut ChannelFoldGuard,
) -> CoreResult<CanonicalQuantExportReport> {
    validate_canonical_nk_shape(orientation, rows_n, cols_k, rows_n, cols_k)?;
    if calib_rows == 0 || calib_x.len() != calib_rows.saturating_mul(cols_k) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "export_quantize::quantize_and_score_canonical_nk",
            "calib_x shape mismatch against [calib_rows, K]",
        ));
    }
    let baseline_logits = matmul_x_wt_f32(calib_x, calib_rows, cols_k, weights_nk, rows_n);
    let fold_digest = apply_guarded_channel_fold_nk(
        orientation,
        rows_n,
        cols_k,
        weights_nk,
        channel_scales,
        fold_guard,
    )?;

    let mut fp16_row_scales = Vec::with_capacity(rows_n);
    let mut reconstructed = vec![0.0_f32; rows_n * cols_k];
    for r in 0..rows_n {
        let row = &weights_nk[r * cols_k..(r + 1) * cols_k];
        let max_abs = row.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
        let s_f16 = if max_abs == 0.0 {
            0x0000_u16
        } else {
            f32_to_f16(max_abs / 7.0)
        };
        let s_eff = f16_to_f32(s_f16);
        fp16_row_scales.push(s_f16);
        for (c, &w_scaled) in row.iter().enumerate() {
            let dq_scaled = if s_eff > 0.0 {
                (w_scaled / s_eff).round_ties_even().clamp(-7.0, 7.0) * s_eff
            } else {
                0.0
            };
            reconstructed[r * cols_k + c] = dq_scaled / channel_scales[c];
        }
    }

    let candidate_logits = matmul_x_wt_f32(calib_x, calib_rows, cols_k, &reconstructed, rows_n);
    let perturbation = stats_score_layer_perturbation(&baseline_logits, &candidate_logits, rows_n)?;
    Ok(CanonicalQuantExportReport {
        param_name: fold_guard.param_name.clone(),
        rows_n,
        cols_k,
        fold_digest,
        fp16_row_scales,
        perturbation,
    })
}

fn matmul_x_wt_f32(x: &[f32], m: usize, k: usize, w_nk: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(x[r * k + p]) * f64::from(w_nk[c * k + p]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn awq_salient_channel_calibration_strictly_reduces_4bit_output_mse_vs_naive_rtn() {
        let (rows, in_f, out_f) = (4_usize, 16_usize, 4_usize);
        // Channel 0 is an outlier activation channel (`x = 40.0`), while channel 1 has a large weight (`w = 3.0`)
        // that causes naive RTN block scale to crush channel 0's smaller weight (`w = 0.18`)!
        let mut x = vec![0.25_f32; rows * in_f];
        for r in 0..rows {
            x[r * in_f] = 40.0;
        }
        let mut w = vec![0.05_f32; in_f * out_f];
        for c in 0..out_f {
            w[c] = 0.18; // Salient input channel 0 weight
            w[out_f + c] = 3.0; // Non-salient channel 1 large weight setting RTN block max_abs
        }

        let rep = calibrate_awq_q4_channel_scales(&x, &w, rows, in_f, out_f).unwrap();
        assert!(rep.optimal_alpha > 0.0);
        assert!(
            rep.awq_output_mse < rep.rtn_output_mse * 0.25,
            "awq={} vs rtn={}",
            rep.awq_output_mse,
            rep.rtn_output_mse
        );
    }

    #[test]
    fn t_q21_export_quantize_pos() {
        let (n, k, rows) = (4_usize, 8_usize, 3_usize);
        let x: Vec<f32> = (0..rows * k)
            .map(|i| {
                if i % k == 0 {
                    8.0
                } else {
                    ((i as f32) * 0.3).sin()
                }
            })
            .collect();
        let mut w_nk: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.21 - 0.5).cos())
            .collect();
        let scales = vec![2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let mut guard = ChannelFoldGuard::unfolded("blk.0.o_proj.weight", k).unwrap();

        let report = quantize_and_score_canonical_nk(
            WeightOrientation::CanonicalNK,
            n,
            k,
            &x,
            rows,
            &mut w_nk,
            &scales,
            &mut guard,
        )
        .unwrap();
        assert!(guard.is_folded);
        assert_eq!(report.fp16_row_scales.len(), n);
        assert!(report.perturbation.kl_div.is_finite() && report.perturbation.kl_div >= 0.0);
        assert!(report.perturbation.mse.is_finite());
        assert!((0.0..=1.0).contains(&report.perturbation.top1_agree));
    }

    #[test]
    fn t_q21_export_quantize_neg() {
        let (n, k) = (4_usize, 8_usize);
        let mut w = vec![0.25_f32; n * k];
        let scales = vec![1.5_f32; k];
        let mut guard = ChannelFoldGuard::unfolded("blk.0.q_proj.weight", k).unwrap();

        // 1. Transposed [K, N] rejected with DomainMismatch (exit 54).
        let trans_err = apply_guarded_channel_fold_nk(
            WeightOrientation::TransposedKN,
            n,
            k,
            &mut w,
            &scales,
            &mut guard,
        )
        .unwrap_err();
        assert_eq!(trans_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(trans_err.cli_exit_code(), 54);
        assert!(!guard.is_folded);

        // 2. First canonical fold succeeds, second fold rejected with DomainMismatch (exit 54).
        apply_guarded_channel_fold_nk(
            WeightOrientation::CanonicalNK,
            n,
            k,
            &mut w,
            &scales,
            &mut guard,
        )
        .unwrap();
        let dbl_err = apply_guarded_channel_fold_nk(
            WeightOrientation::CanonicalNK,
            n,
            k,
            &mut w,
            &scales,
            &mut guard,
        )
        .unwrap_err();
        assert_eq!(dbl_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(dbl_err.cli_exit_code(), 54);
    }
}
