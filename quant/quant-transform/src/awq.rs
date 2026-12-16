//! AWQ paired channel scaling (`channel.scale_pair.v1`, `Q11`).

use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Default group size along input dimension `K` used during AWQ INT4 scale search.
pub const DEFAULT_AWQ_GROUP_SIZE: usize = 32;

const AWQ_SYM_INT4_QMAX: f64 = 7.0;
const OP_SCALE_PAIR: &str = "channel.scale_pair.v1";

fn qerr(code: QuantErrorCode, detail: impl Into<String>) -> CoreError {
    CoreError::quant(code, OP_SCALE_PAIR, detail)
}

/// Specification for paired AWQ channel scaling (`W' = W * diag(d)`, `X' = X * diag(1/d)`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelScalePairSpec {
    pub scales: Vec<f32>,
    pub already_folded: bool,
}

impl ChannelScalePairSpec {
    /// Creates an unfolded paired channel scaling spec after validating every scale is finite and positive.
    pub fn new(scales: Vec<f32>) -> CoreResult<Self> {
        if scales.is_empty() {
            return Err(qerr(
                QuantErrorCode::BlockGeometry,
                "channel scale vector must be non-empty",
            ));
        }
        validate_positive_scales(&scales)?;
        Ok(Self {
            scales,
            already_folded: false,
        })
    }

    /// Validates that this spec has not already been folded and matches `expected_cols_k`.
    pub fn validate_unfolded(&self, expected_cols_k: usize) -> CoreResult<()> {
        if self.already_folded {
            return Err(qerr(
                QuantErrorCode::DomainMismatch,
                "channel scale pair is already folded; refusing double folding",
            ));
        }
        if expected_cols_k == 0 || self.scales.len() != expected_cols_k {
            return Err(qerr(
                QuantErrorCode::BlockGeometry,
                format!(
                    "scale length {} does not match cols_k {}",
                    self.scales.len(),
                    expected_cols_k
                ),
            ));
        }
        validate_positive_scales(&self.scales)
    }

    /// Returns a copy of this spec marked as already folded to guard against double application.
    #[must_use]
    pub fn into_folded(mut self) -> Self {
        self.already_folded = true;
        self
    }

    /// Computes a deterministic domain-tagged `TVQ1:` SHA-256 digest of this scale specification.
    pub fn digest(&self) -> CoreResult<Digest> {
        let mut enc = CanonicalEncoder::new();
        enc.write_bool(self.already_folded);
        enc.write_u64(self.scales.len() as u64);
        for &s in &self.scales {
            enc.write_finite_f64(f64::from(s))?;
        }
        Ok(enc.finish_domain(OP_SCALE_PAIR))
    }
}

fn validate_positive_scales(scales: &[f32]) -> CoreResult<()> {
    for (k, &d) in scales.iter().enumerate() {
        if !d.is_finite() || d <= 0.0 {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                format!("channel {k} has invalid scale {d} (must be finite and > 0)"),
            ));
        }
        let inv = (1.0_f64 / f64::from(d)) as f32;
        if !inv.is_finite() || inv <= 0.0 {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                format!("channel {k} scale {d} has non-finite or underflowed reciprocal"),
            ));
        }
    }
    Ok(())
}

fn checked_matrix_len(rows: usize, cols: usize, actual: usize, label: &str) -> CoreResult<usize> {
    if rows == 0 || cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            format!("{label} dimensions ({rows}x{cols}) must be >= 1"),
        ));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            format!("{label} element count overflow"),
        )
    })?;
    if actual != expected {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            format!("{label} length {actual} does not match expected {expected}"),
        ));
    }
    Ok(expected)
}

/// Applies paired AWQ channel scaling (`W' = W * diag(d)`, `X' = X * diag(1/d)`) so `X' * W'^T == X * W^T`.
pub fn apply_channel_scale_pair(
    weights: &[f32],
    acts: &[f32],
    rows_n: usize,
    rows_m: usize,
    cols_k: usize,
    spec: &ChannelScalePairSpec,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    apply_channel_scale_pair_cancellable(
        weights,
        acts,
        rows_n,
        rows_m,
        cols_k,
        spec,
        &CancelToken::new(),
    )
}

/// Cancellable variant of [`apply_channel_scale_pair`].
pub fn apply_channel_scale_pair_cancellable(
    weights: &[f32],
    acts: &[f32],
    rows_n: usize,
    rows_m: usize,
    cols_k: usize,
    spec: &ChannelScalePairSpec,
    cancel: &CancelToken,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    cancel.check(OP_SCALE_PAIR)?;
    spec.validate_unfolded(cols_k)?;
    let expected_w = checked_matrix_len(rows_n, cols_k, weights.len(), "weights")?;
    let expected_x = checked_matrix_len(rows_m, cols_k, acts.len(), "acts")?;

    let mut scaled_w = Vec::with_capacity(expected_w);
    for (r, row) in weights.chunks_exact(cols_k).enumerate() {
        cancel.check(OP_SCALE_PAIR)?;
        for (k, (&w, &d)) in row.iter().zip(spec.scales.iter()).enumerate() {
            if !w.is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    format!("non-finite weight at [{r}, {k}]"),
                ));
            }
            let val = (f64::from(w) * f64::from(d)) as f32;
            if !val.is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    format!("overflow scaling weight at [{r}, {k}]"),
                ));
            }
            scaled_w.push(val);
        }
    }

    let mut scaled_x = Vec::with_capacity(expected_x);
    for (r, row) in acts.chunks_exact(cols_k).enumerate() {
        cancel.check(OP_SCALE_PAIR)?;
        for (k, (&x, &d)) in row.iter().zip(spec.scales.iter()).enumerate() {
            if !x.is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    format!("non-finite activation at [{r}, {k}]"),
                ));
            }
            let val = (f64::from(x) / f64::from(d)) as f32;
            if !val.is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    format!("overflow inverse-scaling activation at [{r}, {k}]"),
                ));
            }
            scaled_x.push(val);
        }
    }

    Ok((scaled_w, scaled_x))
}

/// Deterministic AWQ grid search over `alpha in [0, 1]` minimizing simulated INT4 group reconstruction error.
pub fn search_awq_scales(
    weights: &[f32],
    act_abs_mean: &[f32],
    rows_n: usize,
    cols_k: usize,
    grid_steps: usize,
) -> CoreResult<Vec<f32>> {
    search_awq_scales_cancellable(
        weights,
        act_abs_mean,
        rows_n,
        cols_k,
        grid_steps,
        &CancelToken::new(),
    )
}

/// Cancellable variant of [`search_awq_scales`].
pub fn search_awq_scales_cancellable(
    weights: &[f32],
    act_abs_mean: &[f32],
    rows_n: usize,
    cols_k: usize,
    grid_steps: usize,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    cancel.check(OP_SCALE_PAIR)?;
    if grid_steps == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            "grid_steps must be >= 1",
        ));
    }
    checked_matrix_len(rows_n, cols_k, weights.len(), "weights")?;
    if act_abs_mean.len() != cols_k {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            format!(
                "act_abs_mean length {} != cols_k {cols_k}",
                act_abs_mean.len()
            ),
        ));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            "non-finite weight in search_awq_scales",
        ));
    }

    let mut max_act = 0.0_f64;
    for (k, &a) in act_abs_mean.iter().enumerate() {
        if !a.is_finite() || a < 0.0 {
            return Err(qerr(
                QuantErrorCode::ScaleUnderflowOrNan,
                format!("act_abs_mean[{k}] = {a} must be finite and >= 0"),
            ));
        }
        max_act = max_act.max(f64::from(a));
    }
    if max_act == 0.0 {
        return Ok(vec![1.0_f32; cols_k]);
    }

    let act_floor = (max_act * 1e-4_f64).max(f64::from(f32::MIN_POSITIVE));
    let clamped_act: Vec<f64> = act_abs_mean
        .iter()
        .map(|&a| f64::from(a).max(act_floor))
        .collect();

    let mut best_scales = vec![1.0_f32; cols_k];
    let mut best_loss = f64::INFINITY;
    let mut cand = vec![1.0_f32; cols_k];
    let mut raw = vec![1.0_f64; cols_k];

    for step in 0..=grid_steps {
        cancel.check(OP_SCALE_PAIR)?;
        if step == 0 {
            cand.fill(1.0_f32);
        } else {
            let alpha = (step as f64) / (grid_steps as f64);
            let (mut min_r, mut max_r) = (f64::INFINITY, 0.0_f64);
            for (dst, &s) in raw.iter_mut().zip(clamped_act.iter()) {
                let r = s.powf(alpha);
                *dst = r;
                min_r = min_r.min(r);
                max_r = max_r.max(r);
            }
            let norm = (min_r * max_r).sqrt();
            for (dst, &r) in cand.iter_mut().zip(raw.iter()) {
                *dst = (r / norm) as f32;
            }
        }
        let loss =
            sim_int4_group_error(weights, act_abs_mean, cols_k, &cand, DEFAULT_AWQ_GROUP_SIZE);
        if loss.is_finite() && loss < best_loss {
            best_loss = loss;
            best_scales.copy_from_slice(&cand);
        }
    }

    validate_positive_scales(&best_scales)?;
    Ok(best_scales)
}

pub(crate) fn sim_int4_group_error(
    weights: &[f32],
    act_abs_mean: &[f32],
    cols_k: usize,
    scales: &[f32],
    group_size: usize,
) -> f64 {
    let mut total_sq_err = 0.0_f64;
    for row in weights.chunks_exact(cols_k) {
        for (g_idx, w_group) in row.chunks(group_size).enumerate() {
            let k0 = g_idx * group_size;
            let amax = w_group.iter().enumerate().fold(0.0_f64, |m, (off, &w)| {
                m.max((f64::from(w) * f64::from(scales[k0 + off])).abs())
            });
            if amax == 0.0 {
                continue;
            }
            let q_scale = amax / AWQ_SYM_INT4_QMAX;
            let inv_q_scale = 1.0_f64 / q_scale;
            for (off, &w) in w_group.iter().enumerate() {
                let k = k0 + off;
                let (d, w_f64) = (f64::from(scales[k]), f64::from(w));
                let q = (w_f64 * d * inv_q_scale)
                    .round_ties_even()
                    .clamp(-AWQ_SYM_INT4_QMAX, AWQ_SYM_INT4_QMAX);
                let err = ((q * q_scale) / d - w_f64) * f64::from(act_abs_mean[k]);
                total_sq_err += err * err;
            }
        }
    }
    total_sq_err
}
