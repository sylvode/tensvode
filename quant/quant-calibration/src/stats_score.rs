//! FP64 full-vocabulary perturbation scoring (`stats.score.v1`, `Q21`), earliest-layer
//! attribution, canonical `[N, K]` axis validation, and single-fold channel scale guards.

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Canonical `TVQ1:` domain tag for [`ChannelFoldGuard`] fold provenance.
pub const CHANNEL_FOLD_DOMAIN: &str = "channel_fold";

/// Exact FP64 full-vocabulary perturbation score produced by `stats.score.v1` (`Q21`).
///
/// - `kl_div`: mean forward KL divergence `sum_v p(v) * ln(p(v) / q(v))`
/// - `rev_kl`: mean reverse KL divergence `sum_v q(v) * ln(q(v) / p(v))`
/// - `delta_nll`: mean cross-entropy / NLL increase (`H(p, q) - H(p)` when no target IDs are
///   provided, or exact target-token `mean(-ln q(y_t) + ln p(y_t))` when target IDs are given)
/// - `top1_agree`: fraction of positions with identical min-index argmax token
/// - `top5_agree`: fraction of positions where baseline top-1 falls within candidate top-5
/// - `mse`: mean squared logit error across all `num_positions * vocab_size` entries
/// - `first_exceeded_layer`: attributed earliest layer exceeding configured tolerance thresholds
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerturbationScore {
    pub num_positions: usize,
    pub vocab_size: usize,
    pub kl_div: f64,
    pub rev_kl: f64,
    pub delta_nll: f64,
    pub top1_agree: f64,
    pub top5_agree: f64,
    pub mse: f64,
    pub first_exceeded_layer: Option<u32>,
}

/// Computes exact FP64 full-vocabulary perturbation metrics (`stats.score.v1`, `Q21`).
pub fn stats_score_layer_perturbation(
    baseline_logits: &[f32],
    candidate_logits: &[f32],
    vocab_size: usize,
) -> CoreResult<PerturbationScore> {
    stats_score_layer_perturbation_with_targets(baseline_logits, candidate_logits, vocab_size, None)
}

/// Computes exact FP64 full-vocabulary perturbation metrics with optional explicit target token IDs.
pub fn stats_score_layer_perturbation_with_targets(
    baseline_logits: &[f32],
    candidate_logits: &[f32],
    vocab_size: usize,
    target_token_ids: Option<&[usize]>,
) -> CoreResult<PerturbationScore> {
    if vocab_size == 0 || baseline_logits.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "stats.score.v1",
            "vocab_size and logits must be non-empty",
        ));
    }
    if baseline_logits.len() != candidate_logits.len()
        || !baseline_logits.len().is_multiple_of(vocab_size)
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "stats.score.v1",
            format!(
                "logit lengths ({}, {}) incompatible with vocab_size={vocab_size}",
                baseline_logits.len(),
                candidate_logits.len()
            ),
        ));
    }
    let num_positions = baseline_logits.len() / vocab_size;
    if let Some(targets) = target_token_ids {
        if targets.len() != num_positions {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "stats.score.v1",
                format!(
                    "target_token_ids len {} != num_positions {num_positions}",
                    targets.len()
                ),
            ));
        }
        for (pos, &tok) in targets.iter().enumerate() {
            if tok >= vocab_size {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "stats.score.v1",
                    format!("target_token_ids[{pos}]={tok} >= vocab_size={vocab_size}"),
                ));
            }
        }
    }

    let mut sum_kl = 0.0_f64;
    let mut sum_rev_kl = 0.0_f64;
    let mut sum_delta_nll = 0.0_f64;
    let mut top1_hits = 0_usize;
    let mut top5_hits = 0_usize;
    let mut sum_sq_err = 0.0_f64;

    let mut log_p = vec![0.0_f64; vocab_size];
    let mut log_q = vec![0.0_f64; vocab_size];
    let mut cand_ranked: Vec<(usize, f64)> = Vec::with_capacity(vocab_size);
    let top_k = vocab_size.min(5);

    for pos in 0..num_positions {
        let base_row = &baseline_logits[pos * vocab_size..(pos + 1) * vocab_size];
        let cand_row = &candidate_logits[pos * vocab_size..(pos + 1) * vocab_size];

        let base_top1 = log_softmax_f64(base_row, &mut log_p)?;
        let cand_top1 = log_softmax_f64(cand_row, &mut log_q)?;
        if base_top1 == cand_top1 {
            top1_hits += 1;
        }

        cand_ranked.clear();
        for (idx, &v) in cand_row.iter().enumerate() {
            cand_ranked.push((idx, f64::from(v)));
        }
        cand_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if cand_ranked
            .iter()
            .take(top_k)
            .any(|&(idx, _)| idx == base_top1)
        {
            top5_hits += 1;
        }

        let mut kl_pos = 0.0_f64;
        let mut rev_kl_pos = 0.0_f64;
        for v in 0..vocab_size {
            let lp = log_p[v];
            let lq = log_q[v];
            let p = lp.exp();
            let q = lq.exp();
            kl_pos += p * (lp - lq);
            rev_kl_pos += q * (lq - lp);
            let diff = f64::from(base_row[v]) - f64::from(cand_row[v]);
            sum_sq_err += diff * diff;
        }
        if kl_pos < 0.0 && kl_pos > -1e-14 {
            kl_pos = 0.0;
        }
        if rev_kl_pos < 0.0 && rev_kl_pos > -1e-14 {
            rev_kl_pos = 0.0;
        }
        sum_kl += kl_pos;
        sum_rev_kl += rev_kl_pos;
        if let Some(targets) = target_token_ids {
            let y = targets[pos];
            sum_delta_nll += log_p[y] - log_q[y];
        } else {
            sum_delta_nll += kl_pos;
        }
    }

    let n_pos_f64 = num_positions as f64;
    let total_elems = (num_positions * vocab_size) as f64;
    Ok(PerturbationScore {
        num_positions,
        vocab_size,
        kl_div: sum_kl / n_pos_f64,
        rev_kl: sum_rev_kl / n_pos_f64,
        delta_nll: sum_delta_nll / n_pos_f64,
        top1_agree: (top1_hits as f64) / n_pos_f64,
        top5_agree: (top5_hits as f64) / n_pos_f64,
        mse: sum_sq_err / total_elems,
        first_exceeded_layer: None,
    })
}

fn log_softmax_f64(logits: &[f32], dst_log_probs: &mut [f64]) -> CoreResult<usize> {
    let mut max_val = f64::NEG_INFINITY;
    let mut argmax = 0_usize;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "stats.score.v1",
                format!("non-finite logit at vocab index {idx}"),
            ));
        }
        let fv = f64::from(v);
        if fv > max_val {
            max_val = fv;
            argmax = idx;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += (f64::from(v) - max_val).exp();
    }
    let log_sum_shifted = sum_exp.ln();
    for (dst, &v) in dst_log_probs.iter_mut().zip(logits.iter()) {
        *dst = (f64::from(v) - max_val) - log_sum_shifted;
    }
    Ok(argmax)
}

/// Layer-by-layer perturbation attribution report locating the earliest exceeded layer (`Q21`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerAttributionReport {
    pub layer_scores: Vec<(u32, PerturbationScore)>,
    pub first_exceeded_layer: Option<u32>,
}

/// Identifies the smallest `layer_idx` whose `kl_div > kl_threshold || mse > mse_threshold`.
pub fn attribute_first_exceeded_layer(
    layer_scores: &[(u32, PerturbationScore)],
    kl_threshold: f64,
    mse_threshold: f64,
) -> CoreResult<Option<u32>> {
    if !kl_threshold.is_finite()
        || kl_threshold < 0.0
        || !mse_threshold.is_finite()
        || mse_threshold < 0.0
    {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "attribute_first_exceeded_layer",
            "thresholds must be non-negative finite f64",
        ));
    }
    let mut sorted: Vec<(u32, &PerturbationScore)> =
        layer_scores.iter().map(|(l, s)| (*l, s)).collect();
    sorted.sort_by_key(|&(l, _)| l);
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "attribute_first_exceeded_layer",
                format!("duplicate layer_idx {} in attribution trace", pair[0].0),
            ));
        }
    }
    for (layer_idx, score) in sorted {
        if score.kl_div > kl_threshold || score.mse > mse_threshold {
            return Ok(Some(layer_idx));
        }
    }
    Ok(None)
}

/// Scores per-layer baseline vs candidate logit traces and uniquely locates `first_exceeded_layer`.
pub fn score_layer_trace_attribution(
    layer_traces: &[(u32, &[f32], &[f32])],
    vocab_size: usize,
    kl_threshold: f64,
    mse_threshold: f64,
    cancel: &CancelToken,
) -> CoreResult<LayerAttributionReport> {
    cancel.check("stats.score.v1")?;
    if layer_traces.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "stats.score.v1",
            "layer_traces must be non-empty",
        ));
    }
    let mut ordered: Vec<(u32, &[f32], &[f32])> = layer_traces.to_vec();
    ordered.sort_by_key(|&(l, _, _)| l);
    let mut scored = Vec::with_capacity(ordered.len());
    for (layer_idx, base, cand) in ordered {
        cancel.check("stats.score.v1")?;
        let s = stats_score_layer_perturbation(base, cand, vocab_size)?;
        scored.push((layer_idx, s));
    }
    let first_exceeded = attribute_first_exceeded_layer(&scored, kl_threshold, mse_threshold)?;
    for (_, score) in &mut scored {
        score.first_exceeded_layer = first_exceeded;
    }
    Ok(LayerAttributionReport {
        layer_scores: scored,
        first_exceeded_layer: first_exceeded,
    })
}

/// Explicit weight matrix axis orientation guard enforcing canonical `[N, K]` layout (`Q21`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightOrientation {
    /// Canonical Tensvode row-major `[out_features = N, in_features = K]`.
    CanonicalNK,
    /// Transposed `[in_features = K, out_features = N]` (forbidden for direct calibration scoring).
    TransposedKN,
}

/// Enforces canonical `[N, K]` weight layout, rejecting transposed `[K, N]` or mismatched axes (`Q21`).
pub fn validate_canonical_nk_shape(
    orientation: WeightOrientation,
    actual_rows: usize,
    actual_cols: usize,
    expected_n: usize,
    expected_k: usize,
) -> CoreResult<()> {
    if orientation != WeightOrientation::CanonicalNK {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_canonical_nk_shape",
            format!(
                "transposed [K, N] orientation forbidden; expected canonical [N={expected_n}, K={expected_k}]"
            ),
        ));
    }
    if expected_n == 0 || expected_k == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_canonical_nk_shape",
            "expected [N, K] dimensions must be positive",
        ));
    }
    if actual_rows != expected_n || actual_cols != expected_k {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "validate_canonical_nk_shape",
            format!(
                "weight shape [{actual_rows}, {actual_cols}] does not match canonical [N={expected_n}, K={expected_k}]"
            ),
        ));
    }
    Ok(())
}

/// Single-fold channel scaling guard preventing double-scaling of already-folded weights (`Q21`, exit 54).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelFoldGuard {
    pub param_name: String,
    pub cols_k: usize,
    pub is_folded: bool,
    pub fold_digest: Option<Digest>,
}

impl ChannelFoldGuard {
    /// Creates an unfolded guard for parameter `param_name` with input dimension `cols_k`.
    pub fn unfolded(param_name: impl Into<String>, cols_k: usize) -> CoreResult<Self> {
        if cols_k == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ChannelFoldGuard::unfolded",
                "cols_k must be >= 1",
            ));
        }
        Ok(Self {
            param_name: param_name.into(),
            cols_k,
            is_folded: false,
            fold_digest: None,
        })
    }

    /// Applies paired channel scaling `W[:, k] *= d[k]` ONCE, rejecting any second fold on
    /// already-folded weights with [`QuantErrorCode::DomainMismatch`] (exit 54).
    pub fn apply_channel_scale_once(
        &mut self,
        weights: &mut [f32],
        rows_n: usize,
        channel_scales: &[f32],
    ) -> CoreResult<Digest> {
        if self.is_folded {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "ChannelFoldGuard::apply_channel_scale_once",
                format!(
                    "double-scaling already-folded weight `{}` is forbidden",
                    self.param_name
                ),
            ));
        }
        validate_canonical_nk_shape(
            WeightOrientation::CanonicalNK,
            rows_n,
            channel_scales.len(),
            rows_n,
            self.cols_k,
        )?;
        let expected = rows_n.checked_mul(self.cols_k).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ChannelFoldGuard::apply_channel_scale_once",
                "matrix element count overflow",
            )
        })?;
        if weights.len() != expected {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ChannelFoldGuard::apply_channel_scale_once",
                format!("weights len {} != expected {expected}", weights.len()),
            ));
        }
        let mut enc = CanonicalEncoder::new();
        enc.write_str(&self.param_name);
        enc.write_u64(self.cols_k as u64);
        for (k, &s) in channel_scales.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "ChannelFoldGuard::apply_channel_scale_once",
                    format!("channel scale[{k}]={s:e} must be positive finite"),
                ));
            }
            enc.write_finite_f64(f64::from(s))?;
        }
        for r in 0..rows_n {
            let row = &mut weights[r * self.cols_k..(r + 1) * self.cols_k];
            for (dst, &s) in row.iter_mut().zip(channel_scales.iter()) {
                if !dst.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "ChannelFoldGuard::apply_channel_scale_once",
                        "non-finite weight rejected during channel fold",
                    ));
                }
                let scaled = (f64::from(*dst) * f64::from(s)) as f32;
                if !scaled.is_finite() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        "ChannelFoldGuard::apply_channel_scale_once",
                        "channel-folded weight overflowed f32",
                    ));
                }
                *dst = scaled;
            }
        }
        let digest = enc.finish_domain(CHANNEL_FOLD_DOMAIN);
        self.is_folded = true;
        self.fold_digest = Some(digest);
        Ok(digest)
    }
}
