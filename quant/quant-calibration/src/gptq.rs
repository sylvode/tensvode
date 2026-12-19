//! Deterministic column-order Cholesky GPTQ block error feedback (`gptq.fit_block.v1`, `Q54`).
//!
//! Strictly rejects `n == 0`, zero/singular un-damped Hessians, and `NaN`/`±Inf` with
//! [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53) — never silently degrading to RTN.

use crate::fp16::{bits_pack_lsb0, store_then_read_positive_f16_scale};
use serde::{Deserialize, Serialize};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, OpId, QuantErrorCode,
    checked_group_code_bytes, checked_groups_per_row,
};
use tensvode_quant_ops::QuantWeightMatrix;

/// Canonical `TVQ1:` domain tag for GPTQ fit recipe digests.
pub const GPTQ_FIT_RECIPE_DOMAIN: &str = "gptq_fit_block";

/// Configuration for deterministic column-order Cholesky GPTQ (`gptq.fit_block.v1`, `Q54`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GptqConfig {
    /// Symmetric integer bit width in `{2, 3, 4, 6, 8}`.
    pub bits: u8,
    /// K-axis quantization group size (`>= 1`).
    pub group_size: usize,
    /// Forward column block size for lazy Cholesky error updates (`>= 1`).
    pub block_size: usize,
    /// Relative Hessian diagonal damping ratio `alpha >= 0.0` (`lambda = alpha * mean(diag(H))`).
    pub damp_ratio: f64,
}

impl GptqConfig {
    /// Validates bit width, group/block sizes, and damping ratio.
    pub fn validate(&self) -> CoreResult<i32> {
        if !matches!(self.bits, 2 | 3 | 4 | 6 | 8) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gptq.fit_block.v1",
                format!(
                    "GPTQ symmetric integer bits must be in {{2, 3, 4, 6, 8}}, got {}",
                    self.bits
                ),
            ));
        }
        if self.group_size == 0 || self.block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "gptq.fit_block.v1",
                "GPTQ group_size and block_size must be >= 1",
            ));
        }
        if !self.damp_ratio.is_finite() || self.damp_ratio < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "gptq.fit_block.v1",
                format!(
                    "GPTQ damp_ratio must be finite and >= 0.0, got {}",
                    self.damp_ratio
                ),
            ));
        }
        Ok((1_i32 << (self.bits - 1)) - 1)
    }
}

/// Normalization and PSD provenance metadata for pre-aggregated Hessians (`D05A`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HessianProvenance {
    pub normalization_mode: String,
    pub sample_count: usize,
    pub psd_basis: String,
    pub source_tag: String,
}

/// Decomposed GPTQ loss and encoding diagnostics separating pre-damping activation error,
/// damping penalty `lambda * ||W - Q||_F^2`, saturation rate, and actual encoded byte count (`D05A`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GptqFitDiagnostics {
    pub pre_damping_activation_loss: f64,
    pub damping_penalty: f64,
    pub total_damped_loss: f64,
    pub saturation_rate: f64,
    pub encoded_bytes: usize,
    pub provenance: HessianProvenance,
}

/// Verified result of deterministic Cholesky GPTQ block quantization (`gptq.fit_block.v1`, `Q54`).
#[derive(Clone, Debug, PartialEq)]
pub struct GptqFitResult {
    pub rows: usize,
    pub cols: usize,
    /// Reconstructed row-major `[rows, cols]` quantized weights matching `encoded_matrix` bit-for-bit.
    pub quantized_w: Vec<f32>,
    /// Packed `tv.sym_int{2,3,4,6,8}_v1` [`QuantWeightMatrix`] carrying FP16 scales and LSB0 codes.
    pub encoded_matrix: QuantWeightMatrix,
    /// Quadratic Hessian loss computed from the Cholesky feedback recursion `sum_{r,j} err_{r,j}^2`.
    pub quadratic_loss_tr: f64,
    /// Independently verified explicit trace `tr((W - Q) H (W - Q)^T)`.
    pub explicit_loss_tr: f64,
    /// Actual diagonal damping scalar `lambda = damp_ratio * mean(diag(H_raw))`.
    pub damping_lambda: f64,
    /// Canonical `TVQ1:gptq_fit_block` digest binding recipe hyperparameters and encoded payload.
    pub fit_recipe_digest: Digest,
}

/// Builds the damped FP64 Hessian `H = (1/n) X^T X + lambda * I` from `[num_samples, cols_k]`
/// activations, rejecting `n == 0`, non-finite inputs, and zero-energy activations (`exit 53`).
pub fn compute_damped_hessian(
    activations: &[f32],
    num_samples: usize,
    cols_k: usize,
    damp_ratio: f64,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f64>, f64)> {
    cancel.check("compute_damped_hessian")?;
    if num_samples == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "compute_damped_hessian",
            "num_samples == 0; refusing to silently degrade Hessian fit to RTN",
        ));
    }
    if cols_k == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "compute_damped_hessian",
            "cols_k must be >= 1",
        ));
    }
    if !damp_ratio.is_finite() || damp_ratio < 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "compute_damped_hessian",
            format!("invalid damp_ratio {damp_ratio}"),
        ));
    }
    let expected = num_samples.checked_mul(cols_k).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "compute_damped_hessian",
            "num_samples * cols_k overflow",
        )
    })?;
    if activations.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "compute_damped_hessian",
            format!(
                "activations len {} != num_samples({num_samples}) * cols_k({cols_k})",
                activations.len()
            ),
        ));
    }
    for (idx, &v) in activations.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "compute_damped_hessian",
                format!("non-finite activation at index {idx}"),
            ));
        }
    }

    let kk = cols_k.checked_mul(cols_k).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "compute_damped_hessian",
            "cols_k^2 overflow",
        )
    })?;
    let mut h = vec![0.0_f64; kk];
    let inv_n = 1.0_f64 / (num_samples as f64);

    for s in 0..num_samples {
        if s.is_multiple_of(64) {
            cancel.check("compute_damped_hessian")?;
        }
        let row = &activations[s * cols_k..(s + 1) * cols_k];
        for i in 0..cols_k {
            let xi = f64::from(row[i]);
            let base = i * cols_k;
            for j in i..cols_k {
                h[base + j] += xi * f64::from(row[j]);
            }
        }
    }

    for i in 0..cols_k {
        for j in i..cols_k {
            let v = h[i * cols_k + j] * inv_n;
            if !v.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "compute_damped_hessian",
                    "non-finite Hessian accumulation overflow",
                ));
            }
            h[i * cols_k + j] = v;
            h[j * cols_k + i] = v;
        }
    }
    apply_hessian_damping(&h, cols_k, damp_ratio)
}

/// Validates symmetry/finiteness of `raw_hessian[cols_k, cols_k]` and adds `lambda * I` where
/// `lambda = damp_ratio * mean(diag(raw_hessian))`.
pub fn apply_hessian_damping(
    raw_hessian: &[f64],
    cols_k: usize,
    damp_ratio: f64,
) -> CoreResult<(Vec<f64>, f64)> {
    if cols_k == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_hessian_damping",
            "cols_k must be >= 1",
        ));
    }
    let kk = cols_k.checked_mul(cols_k).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_hessian_damping",
            "cols_k^2 overflow",
        )
    })?;
    if raw_hessian.len() != kk {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_hessian_damping",
            format!("raw_hessian len {} != {kk}", raw_hessian.len()),
        ));
    }
    if !damp_ratio.is_finite() || damp_ratio < 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "apply_hessian_damping",
            format!("invalid damp_ratio {damp_ratio}"),
        ));
    }

    let mut h = vec![0.0_f64; kk];
    let mut diag_sum = 0.0_f64;
    for i in 0..cols_k {
        let d = raw_hessian[i * cols_k + i];
        if !d.is_finite() || d < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "apply_hessian_damping",
                format!("invalid Hessian diagonal H[{i},{i}]={d}"),
            ));
        }
        diag_sum += d;
        h[i * cols_k + i] = d;
        for j in (i + 1)..cols_k {
            let hij = raw_hessian[i * cols_k + j];
            let hji = raw_hessian[j * cols_k + i];
            if !hij.is_finite() || !hji.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "apply_hessian_damping",
                    format!("non-finite Hessian entry at ({i}, {j})"),
                ));
            }
            let tol = 1e-9 * (1.0 + hij.abs().max(hji.abs()));
            if (hij - hji).abs() > tol {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "apply_hessian_damping",
                    format!("asymmetric Hessian at ({i}, {j}): {hij} != {hji}"),
                ));
            }
            let sym = 0.5 * (hij + hji);
            h[i * cols_k + j] = sym;
            h[j * cols_k + i] = sym;
        }
    }

    let mean_diag = diag_sum / (cols_k as f64);
    if !mean_diag.is_finite() || mean_diag <= 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "apply_hessian_damping",
            "zero or non-positive Hessian diagonal mean; refusing to degrade to RTN",
        ));
    }
    let lambda = damp_ratio * mean_diag;
    if !lambda.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "apply_hessian_damping",
            "damping lambda overflowed f64",
        ));
    }
    for i in 0..cols_k {
        h[i * cols_k + i] += lambda;
    }
    Ok((h, lambda))
}

/// Computes exact FP64 lower Cholesky factor `L` (`L * L^T = mat`), rejecting singular or
/// non-SPD matrices with [`QuantErrorCode::ScaleUnderflowOrNan`] (exit 53).
pub fn cholesky_lower_f64(mat: &[f64], dim: usize, context: &'static str) -> CoreResult<Vec<f64>> {
    if dim == 0 || mat.len() != dim * dim {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!("invalid matrix dimensions {dim}x{dim} (len {})", mat.len()),
        ));
    }
    let mut diag_sum = 0.0_f64;
    for i in 0..dim {
        let d = mat[i * dim + i];
        if !d.is_finite() || d <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                context,
                format!("non-positive or non-finite diagonal [{i},{i}]={d} in Cholesky"),
            ));
        }
        diag_sum += d;
    }
    let mean_diag = diag_sum / (dim as f64);
    let pivot_tol = 1e-12 * mean_diag.max(1e-30);

    let mut l = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = mat[i * dim + j];
            if !sum.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    context,
                    format!("non-finite entry at ({i}, {j}) in Cholesky"),
                ));
            }
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= pivot_tol {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        context,
                        format!(
                            "singular or non-SPD Hessian at pivot {i} (residual={sum:e} <= {pivot_tol:e}); refusing RTN fallback"
                        ),
                    ));
                }
                l[i * dim + i] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    Ok(l)
}

/// Inverts SPD matrix `H` via FP64 Cholesky, returning `(H_inv, U)` where `H_inv = U^T * U`
/// and `U` is the upper-triangular Cholesky factor driving forward-order GPTQ updates.
pub fn invert_spd_via_cholesky_f64(
    h: &[f64],
    dim: usize,
    context: &'static str,
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    let l = cholesky_lower_f64(h, dim, context)?;
    // Forward substitution: solve L * L_inv = I (lower triangular).
    let mut l_inv = vec![0.0_f64; dim * dim];
    for j in 0..dim {
        let diag = l[j * dim + j];
        l_inv[j * dim + j] = 1.0 / diag;
        for i in (j + 1)..dim {
            let mut sum = 0.0_f64;
            for k in j..i {
                sum += l[i * dim + k] * l_inv[k * dim + j];
            }
            l_inv[i * dim + j] = -sum / l[i * dim + i];
        }
    }

    // H_inv = L_inv^T * L_inv (symmetric positive definite).
    let mut h_inv = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut sum = 0.0_f64;
            for k in j..dim {
                sum += l_inv[k * dim + i] * l_inv[k * dim + j];
            }
            if !sum.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    context,
                    "non-finite entry in Cholesky inverse H^{-1}",
                ));
            }
            h_inv[i * dim + j] = sum;
            h_inv[j * dim + i] = sum;
        }
    }

    // Upper Cholesky U of H_inv such that H_inv = U^T * U (so U = cholesky_lower(H_inv)^T).
    let l_hinv = cholesky_lower_f64(&h_inv, dim, context)?;
    let mut u = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            u[i * dim + j] = l_hinv[j * dim + i];
        }
    }
    Ok((h_inv, u))
}

/// Independently computes `tr((W - Q) H (W - Q)^T)` in FP64 for dual loss verification.
pub fn explicit_quadratic_loss_tr(
    w_orig: &[f32],
    w_quant: &[f32],
    hessian: &[f64],
    rows_n: usize,
    cols_k: usize,
) -> CoreResult<f64> {
    if rows_n == 0
        || cols_k == 0
        || w_orig.len() != rows_n * cols_k
        || w_quant.len() != rows_n * cols_k
        || hessian.len() != cols_k * cols_k
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "explicit_quadratic_loss_tr",
            "matrix shape mismatch in quadratic loss computation",
        ));
    }
    let mut total = 0.0_f64;
    let mut diff = vec![0.0_f64; cols_k];
    for r in 0..rows_n {
        let base = r * cols_k;
        for j in 0..cols_k {
            diff[j] = f64::from(w_orig[base + j]) - f64::from(w_quant[base + j]);
        }
        for i in 0..cols_k {
            let ei = diff[i];
            if ei == 0.0 {
                continue;
            }
            let h_row = &hessian[i * cols_k..(i + 1) * cols_k];
            let mut inner = 0.0_f64;
            for j in 0..cols_k {
                inner += h_row[j] * diff[j];
            }
            total += ei * inner;
        }
    }
    if !total.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "explicit_quadratic_loss_tr",
            "non-finite quadratic trace loss",
        ));
    }
    Ok(if total < 0.0 && total > -1e-12 {
        0.0
    } else {
        total
    })
}

/// Runs deterministic column-order Cholesky GPTQ block error feedback directly from `[num_samples, cols_k]`
/// calibration activations (`gptq.fit_block.v1`, `Q54`).
pub fn gptq_fit_block(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    activations: &[f32],
    num_samples: usize,
    cfg: &GptqConfig,
    cancel: &CancelToken,
) -> CoreResult<GptqFitResult> {
    cancel.check("gptq.fit_block.v1")?;
    let _ = cfg.validate()?;
    let (h_damped, damping_lambda) =
        compute_damped_hessian(activations, num_samples, cols_k, cfg.damp_ratio, cancel)?;
    gptq_fit_with_damped_hessian(
        weights,
        rows_n,
        cols_k,
        &h_damped,
        damping_lambda,
        num_samples,
        cfg,
        cancel,
    )
}

/// Runs deterministic column-order Cholesky GPTQ from a pre-accumulated raw Hessian `H_raw`
/// (with `num_samples >= 1` strictly enforced, applying `damp_ratio * mean(diag(H_raw))`).
pub fn gptq_fit_from_hessian(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    raw_hessian: &[f64],
    num_samples: usize,
    cfg: &GptqConfig,
    cancel: &CancelToken,
) -> CoreResult<GptqFitResult> {
    cancel.check("gptq.fit_block.v1")?;
    let _ = cfg.validate()?;
    if num_samples == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "gptq.fit_block.v1",
            "num_samples == 0; refusing to silently degrade GPTQ to RTN",
        ));
    }
    let (h_damped, damping_lambda) = apply_hessian_damping(raw_hessian, cols_k, cfg.damp_ratio)?;
    gptq_fit_with_damped_hessian(
        weights,
        rows_n,
        cols_k,
        &h_damped,
        damping_lambda,
        num_samples,
        cfg,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn gptq_fit_with_damped_hessian(
    weights: &[f32],
    rows_n: usize,
    cols_k: usize,
    h_damped: &[f64],
    damping_lambda: f64,
    num_samples: usize,
    cfg: &GptqConfig,
    cancel: &CancelToken,
) -> CoreResult<GptqFitResult> {
    let max_q = cfg.validate()?;
    if rows_n == 0 || cols_k == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gptq.fit_block.v1",
            "rows_n and cols_k must be >= 1",
        ));
    }
    let total = rows_n.checked_mul(cols_k).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gptq.fit_block.v1",
            "rows_n * cols_k overflow",
        )
    })?;
    if weights.len() != total {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "gptq.fit_block.v1",
            format!("weights len {} != expected {total}", weights.len()),
        ));
    }
    for (idx, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "gptq.fit_block.v1",
                format!("non-finite weight at index {idx}"),
            ));
        }
    }

    let (_h_inv, u_chol) = invert_spd_via_cholesky_f64(h_damped, cols_k, "gptq.fit_block.v1")?;

    let groups_per_row = checked_groups_per_row(cols_k as u64, cfg.group_size as u64)? as usize;
    let group_code_bytes =
        checked_group_code_bytes(cfg.group_size as u64, u64::from(cfg.bits))? as usize;
    let m_f32 = max_q as f32;
    let m_f64 = f64::from(max_q);

    // Precompute deterministic FP16 store-then-read per-group scales from original W.
    let mut scales_f16_le = Vec::with_capacity(rows_n * groups_per_row * 2);
    let mut scales_eff = Vec::with_capacity(rows_n * groups_per_row);
    for r in 0..rows_n {
        let row = &weights[r * cols_k..(r + 1) * cols_k];
        for g in 0..groups_per_row {
            let start = g * cfg.group_size;
            let end = (start + cfg.group_size).min(cols_k);
            let mut max_abs = 0.0_f32;
            for &v in &row[start..end] {
                max_abs = max_abs.max(v.abs());
            }
            let (s_bits, s_eff) = if max_abs == 0.0 {
                (0x0000_u16, 0.0_f32)
            } else {
                store_then_read_positive_f16_scale(max_abs / m_f32, false, "gptq.fit_block.v1")?
            };
            scales_f16_le.extend_from_slice(&s_bits.to_le_bytes());
            scales_eff.push(s_eff);
        }
    }

    // Forward-order blocked Cholesky GPTQ error feedback.
    let mut work: Vec<f64> = weights.iter().map(|&v| f64::from(v)).collect();
    let mut quantized_w = vec![0.0_f32; total];
    let mut q_ints = vec![0_i32; total];
    let mut quadratic_loss_tr = 0.0_f64;

    let mut j1 = 0_usize;
    while j1 < cols_k {
        cancel.check("gptq.fit_block.v1")?;
        let j2 = (j1 + cfg.block_size).min(cols_k);
        let b_len = j2 - j1;
        let mut block_err = vec![0.0_f64; rows_n * b_len];

        for j in j1..j2 {
            let u_jj = u_chol[j * cols_k + j];
            let g = j / cfg.group_size;
            let local_j = j - j1;
            for r in 0..rows_n {
                let w_cur = work[r * cols_k + j];
                let s_eff = scales_eff[r * groups_per_row + g];
                let (q_int, q_val_f32) = if s_eff == 0.0 {
                    (0_i32, 0.0_f32)
                } else {
                    let q_i = (w_cur / f64::from(s_eff))
                        .round_ties_even()
                        .clamp(-m_f64, m_f64) as i32;
                    (q_i, (q_i as f32) * s_eff)
                };
                q_ints[r * cols_k + j] = q_int;
                quantized_w[r * cols_k + j] = q_val_f32;

                let err = (w_cur - f64::from(q_val_f32)) / u_jj;
                block_err[r * b_len + local_j] = err;
                quadratic_loss_tr += err * err;

                // Intra-block forward column update.
                let u_row = &u_chol[j * cols_k..j * cols_k + j2];
                let w_row = &mut work[r * cols_k..r * cols_k + j2];
                for k in (j + 1)..j2 {
                    w_row[k] -= err * u_row[k];
                }
            }
        }

        // Lazy block update on remaining trailing columns j2..cols_k.
        if j2 < cols_k {
            for r in 0..rows_n {
                let e_row = &block_err[r * b_len..(r + 1) * b_len];
                let w_row = &mut work[r * cols_k..(r + 1) * cols_k];
                for local_j in 0..b_len {
                    let e = e_row[local_j];
                    if e == 0.0 {
                        continue;
                    }
                    let u_row = &u_chol[(j1 + local_j) * cols_k..(j1 + local_j + 1) * cols_k];
                    for k in j2..cols_k {
                        w_row[k] -= e * u_row[k];
                    }
                }
            }
        }
        j1 = j2;
    }

    // Pack LSB0 two's-complement codes into QuantWeightMatrix::SymInt.
    let mask = (1_u32 << cfg.bits) - 1;
    let mut packed_codes = Vec::with_capacity(rows_n * groups_per_row * group_code_bytes);
    let mut group_codes = vec![0_u32; cfg.group_size];
    for r in 0..rows_n {
        for g in 0..groups_per_row {
            group_codes.fill(0);
            let start = g * cfg.group_size;
            let end = (start + cfg.group_size).min(cols_k);
            for (pos, col) in (start..end).enumerate() {
                group_codes[pos] = (q_ints[r * cols_k + col] as u32) & mask;
            }
            let packed = bits_pack_lsb0(&group_codes, cfg.bits, "gptq.fit_block.v1")?;
            packed_codes.extend_from_slice(&packed);
        }
    }

    let encoded_matrix = QuantWeightMatrix::SymInt {
        rows: rows_n,
        cols: cols_k,
        bits: cfg.bits,
        group_size: cfg.group_size,
        scales_f16_le,
        packed_codes,
    };
    encoded_matrix.validate()?;

    let explicit_loss_tr =
        explicit_quadratic_loss_tr(weights, &quantized_w, h_damped, rows_n, cols_k)?;
    let verify_tol = 1e-6 * (1.0 + explicit_loss_tr);
    if (quadratic_loss_tr - explicit_loss_tr).abs() > verify_tol {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "gptq.fit_block.v1",
            format!(
                "GPTQ quadratic loss cross-check failed: recursion={quadratic_loss_tr:e} vs explicit_tr={explicit_loss_tr:e}"
            ),
        ));
    }

    let mut enc = CanonicalEncoder::new();
    enc.write_str(OpId::GptqFitBlockV1.as_str());
    enc.write_u64(rows_n as u64);
    enc.write_u64(cols_k as u64);
    enc.write_u64(num_samples as u64);
    enc.write_u8(cfg.bits);
    enc.write_u64(cfg.group_size as u64);
    enc.write_u64(cfg.block_size as u64);
    enc.write_finite_f64(cfg.damp_ratio)?;
    enc.write_finite_f64(damping_lambda)?;
    enc.write_digest(&encoded_matrix.payload_digest());
    let fit_recipe_digest = enc.finish_domain(GPTQ_FIT_RECIPE_DOMAIN);

    Ok(GptqFitResult {
        rows: rows_n,
        cols: cols_k,
        quantized_w,
        encoded_matrix,
        quadratic_loss_tr,
        explicit_loss_tr,
        damping_lambda,
        fit_recipe_digest,
    })
}

impl GptqFitResult {
    /// Computes separated pre-damping activation loss, damping penalty `lambda * ||W - Q||_F^2`,
    /// quantization saturation rate, and exact encoded payload bytes (`D05A`).
    pub fn compute_diagnostics(
        &self,
        original_weights: &[f32],
        raw_hessian: &[f64],
        num_samples: usize,
        cfg: &GptqConfig,
        source_tag: &str,
    ) -> CoreResult<GptqFitDiagnostics> {
        let max_q = cfg.validate()? as f64;
        let pre_damping = explicit_quadratic_loss_tr(
            original_weights,
            &self.quantized_w,
            raw_hessian,
            self.rows,
            self.cols,
        )?;
        let mut frob_sq = 0.0_f64;
        for (&w, &q) in original_weights.iter().zip(self.quantized_w.iter()) {
            let d = f64::from(w) - f64::from(q);
            frob_sq += d * d;
        }
        let damping_penalty = self.damping_lambda * frob_sq;
        let encoded_bytes = match &self.encoded_matrix {
            QuantWeightMatrix::SymInt {
                scales_f16_le,
                packed_codes,
                ..
            } => scales_f16_le.len() + packed_codes.len(),
            _ => 0,
        };
        let mut saturated = 0_usize;
        let groups_per_row =
            checked_groups_per_row(self.cols as u64, cfg.group_size as u64)? as usize;
        if let QuantWeightMatrix::SymInt { scales_f16_le, .. } = &self.encoded_matrix {
            for r in 0..self.rows {
                for c in 0..self.cols {
                    let g = c / cfg.group_size;
                    let s_off = (r * groups_per_row + g) * 2;
                    let s_bits =
                        u16::from_le_bytes([scales_f16_le[s_off], scales_f16_le[s_off + 1]]);
                    let s = f64::from(crate::fp16::f16_to_f32(s_bits));
                    if s > 0.0
                        && (f64::from(self.quantized_w[r * self.cols + c]).abs() / s)
                            >= max_q - 1e-3
                    {
                        saturated += 1;
                    }
                }
            }
        }
        let total = (self.rows * self.cols).max(1) as f64;
        Ok(GptqFitDiagnostics {
            pre_damping_activation_loss: pre_damping,
            damping_penalty,
            total_damped_loss: pre_damping + damping_penalty,
            saturation_rate: (saturated as f64) / total,
            encoded_bytes,
            provenance: HessianProvenance {
                normalization_mode: "mean_1_over_n".to_string(),
                sample_count: num_samples,
                psd_basis: "gram_xtx_plus_lambda_i_cholesky".to_string(),
                source_tag: source_tag.to_string(),
            },
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod d05_tests {
    use super::*;

    #[test]
    fn d05_gptq_separates_pre_damping_loss_and_damping_penalty_and_rejects_undamped_singular() {
        let cancel = CancelToken::new();
        // Repeated-column activation matrix X -> singular raw Hessian H_raw (rank 1).
        let x = [1.0_f32, 1.0, 2.0, 2.0, -1.5, -1.5];
        let w = [0.7_f32, -0.4, 0.25, 0.9];
        let cfg_undamped = GptqConfig {
            bits: 4,
            group_size: 2,
            block_size: 2,
            damp_ratio: 0.0,
        };
        assert!(
            gptq_fit_block(&w, 2, 2, &x, 3, &cfg_undamped, &cancel).is_err(),
            "undamped singular Hessian must be rejected (no silent RTN fallback)"
        );

        let cfg_damped = GptqConfig {
            bits: 4,
            group_size: 2,
            block_size: 2,
            damp_ratio: 0.05,
        };
        let fit = gptq_fit_block(&w, 2, 2, &x, 3, &cfg_damped, &cancel).unwrap();
        let (h_raw, _) = compute_damped_hessian(&x, 3, 2, 0.0, &cancel).unwrap();
        let diag = fit
            .compute_diagnostics(&w, &h_raw, 3, &cfg_damped, "unit_calib")
            .unwrap();
        assert!(
            (diag.total_damped_loss - fit.explicit_loss_tr).abs() < 1e-9,
            "pre_damping + damping_penalty must equal explicit_loss_tr"
        );
        assert!(diag.damping_penalty >= 0.0);
        assert!(diag.encoded_bytes > 0);
        // Zero samples MUST fail closed.
        assert!(gptq_fit_block(&w, 2, 2, &[], 0, &cfg_damped, &cancel).is_err());
    }
}
