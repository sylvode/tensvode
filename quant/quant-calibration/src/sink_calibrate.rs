//! Attention Sink & Per-Head Sharpness Calibration (`attn.sink_calibrate.v1`).
//!
//! Computes per-head attention sink concentration and entropy on pinned Zone A prefix tokens
//! (anchored to the `1M` / `1,048,576` token YaRN baseline) and fits per-head logit temperature
//! scales `s_h` that can be folded offline into `W_Q` / `W_K` for zero runtime overhead.

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};

use crate::BASELINE_CONTEXT_TOKENS_1M;

/// Canonical `TVQ1:` domain tag for `attn.sink_calibrate.v1` receipts.
pub const ATTN_SINK_CALIBRATE_DOMAIN: &str = "attn_sink_calibrate_v1";

/// Configuration for `attn.sink_calibrate.v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SinkCalibrationConfig {
    pub num_heads: usize,
    pub head_dim: usize,
    /// Number of initial pinned Zone A sink prefix tokens (typically `1..=4`).
    pub sink_prefix_tokens: usize,
    /// Target normalized entropy ratio in `(0.0, 1.0)` relative to `ln(seq_len)`.
    pub target_entropy_ratio: f32,
    /// Lower bound on fitted per-head logit sharpness scale `s_h > 0`.
    pub min_scale: f32,
    /// Upper bound on fitted per-head logit sharpness scale `s_h`.
    pub max_scale: f32,
    /// Baseline context length anchored to the global `1M` (`1,048,576`) token YaRN baseline.
    pub baseline_context_tokens: u64,
}

impl SinkCalibrationConfig {
    #[must_use]
    pub const fn new_1m_baseline(
        num_heads: usize,
        head_dim: usize,
        sink_prefix_tokens: usize,
    ) -> Self {
        Self {
            num_heads,
            head_dim,
            sink_prefix_tokens,
            target_entropy_ratio: 0.45,
            min_scale: 0.50,
            max_scale: 2.00,
            baseline_context_tokens: BASELINE_CONTEXT_TOKENS_1M,
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.num_heads == 0 || self.head_dim == 0 || self.sink_prefix_tokens == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "attn.sink_calibrate.v1",
                "num_heads, head_dim, and sink_prefix_tokens must all be >= 1",
            ));
        }
        if !self.target_entropy_ratio.is_finite()
            || self.target_entropy_ratio <= 0.0
            || self.target_entropy_ratio >= 1.0
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "attn.sink_calibrate.v1",
                "target_entropy_ratio must be in (0.0, 1.0)",
            ));
        }
        if !self.min_scale.is_finite()
            || !self.max_scale.is_finite()
            || self.min_scale <= 0.0
            || self.max_scale < self.min_scale
        {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "attn.sink_calibrate.v1",
                "min_scale and max_scale must be finite with 0 < min_scale <= max_scale",
            ));
        }
        if self.baseline_context_tokens < BASELINE_CONTEXT_TOKENS_1M {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "attn.sink_calibrate.v1",
                "baseline_context_tokens must be >= 1,048,576 (1M context baseline)",
            ));
        }
        Ok(())
    }
}

/// Measured sink concentration and calibrated sharpness scale for one attention head.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SinkHeadStats {
    pub head_idx: usize,
    /// Mean probability mass placed on the pinned Zone A sink prefix `[0..sink_prefix_tokens)`.
    pub sink_mass: f32,
    /// Mean causal attention entropy in nats over observed query positions.
    pub mean_entropy_nats: f32,
    /// Calibrated per-head logit sharpness scale `s_h` to fold into `W_Q` / `W_K`.
    pub recommended_scale: f32,
}

/// Output of [`calibrate_attention_sinks`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SinkCalibrationResult {
    pub head_stats: Vec<SinkHeadStats>,
    pub head_scales: Vec<f32>,
    pub baseline_context_tokens: u64,
    pub calibration_digest: Digest,
}

fn causal_row_probs_and_entropy(logits: &[f32], scale: f64, sink_k: usize) -> (f64, f64) {
    let max_l = logits
        .iter()
        .map(|&v| f64::from(v) * scale)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_e = 0.0_f64;
    let mut exps = Vec::with_capacity(logits.len());
    for &v in logits {
        let e = (f64::from(v) * scale - max_l).exp();
        exps.push(e);
        sum_e += e;
    }
    let inv = 1.0 / sum_e.max(1e-30);
    let mut sink = 0.0_f64;
    let mut ent = 0.0_f64;
    for (idx, &e) in exps.iter().enumerate() {
        let p = e * inv;
        if idx < sink_k {
            sink += p;
        }
        if p > 1e-30 {
            ent -= p * p.ln();
        }
    }
    (sink, ent)
}

/// Evaluates per-head sink mass & entropy on causal pre-softmax attention logits
/// `head_attn_logits[head]` of flattened causal rows `[seq_len * seq_len]` (row `t` attends
/// to keys `0..=t`) and fits per-head temperature sharpness scales `s_h`.
pub fn calibrate_attention_sinks(
    head_attn_logits: &[Vec<f32>],
    seq_len: usize,
    cfg: &SinkCalibrationConfig,
) -> CoreResult<SinkCalibrationResult> {
    cfg.validate()?;
    if head_attn_logits.len() != cfg.num_heads || seq_len < 2 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "attn.sink_calibrate.v1",
            format!(
                "expected {} head logit matrices with seq_len >= 2, got {} heads, seq_len={seq_len}",
                cfg.num_heads,
                head_attn_logits.len()
            ),
        ));
    }
    let expected = seq_len.saturating_mul(seq_len);
    let mut head_stats = Vec::with_capacity(cfg.num_heads);
    let mut head_scales = Vec::with_capacity(cfg.num_heads);
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(cfg.num_heads as u64);
    enc.write_u64(cfg.head_dim as u64);
    enc.write_u64(cfg.baseline_context_tokens);

    for (h, mat) in head_attn_logits.iter().enumerate() {
        if mat.len() != expected || !mat.iter().all(|v| v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "attn.sink_calibrate.v1",
                format!("head {h} attention logit matrix has invalid length or non-finite values"),
            ));
        }
        let mut sink_sum = 0.0_f64;
        let mut ent_sum = 0.0_f64;
        let mut max_ent_sum = 0.0_f64;
        let query_start = cfg.sink_prefix_tokens.min(seq_len - 1);
        let mut count = 0_usize;
        for t in query_start..seq_len {
            let row = &mat[t * seq_len..t * seq_len + t + 1];
            let (sink, ent) = causal_row_probs_and_entropy(row, 1.0, cfg.sink_prefix_tokens);
            sink_sum += sink;
            ent_sum += ent;
            max_ent_sum += ((t + 1) as f64).ln();
            count += 1;
        }
        let denom = count.max(1) as f64;
        let sink_mass = sink_sum / denom;
        let mean_ent = ent_sum / denom;
        let target_ent = f64::from(cfg.target_entropy_ratio) * (max_ent_sum / denom);

        // Deterministic bisection on `s in [min_scale, max_scale]` matching target entropy
        // (higher scale sharpens diffuse heads; lower scale relaxes over-collapsed sink heads).
        let mut lo = f64::from(cfg.min_scale);
        let mut hi = f64::from(cfg.max_scale);
        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            let mut mid_ent = 0.0_f64;
            for t in query_start..seq_len {
                let row = &mat[t * seq_len..t * seq_len + t + 1];
                let (_, e) = causal_row_probs_and_entropy(row, mid, cfg.sink_prefix_tokens);
                mid_ent += e;
            }
            mid_ent /= denom;
            if mid_ent > target_ent {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let fitted =
            (0.5 * (lo + hi)).clamp(f64::from(cfg.min_scale), f64::from(cfg.max_scale)) as f32;
        head_stats.push(SinkHeadStats {
            head_idx: h,
            sink_mass: sink_mass as f32,
            mean_entropy_nats: mean_ent as f32,
            recommended_scale: fitted,
        });
        head_scales.push(fitted);
        enc.write_u32(fitted.to_bits());
    }

    let calibration_digest = Digest::hash_domain(ATTN_SINK_CALIBRATE_DOMAIN, enc.as_bytes());
    Ok(SinkCalibrationResult {
        head_stats,
        head_scales,
        baseline_context_tokens: cfg.baseline_context_tokens,
        calibration_digest,
    })
}

/// Folds per-head logit sharpness scales `head_scales[h]` offline into `W_Q` (and optionally
/// symmetrically `sqrt(s_h)` into both `W_Q` and `W_K` when `num_kv_heads == num_q_heads`),
/// yielding zero runtime inference overhead!
///
/// `wq` has row-major shape `[num_heads * head_dim, in_dim]`.
pub fn fold_head_scales_into_wq_wk(
    wq: &mut [f32],
    mut wk: Option<&mut [f32]>,
    head_scales: &[f32],
    head_dim: usize,
    in_dim: usize,
) -> CoreResult<()> {
    let num_heads = head_scales.len();
    let expected = num_heads
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(in_dim))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "fold_head_scales_into_wq_wk",
                "dimension overflow",
            )
        })?;
    if num_heads == 0 || head_dim == 0 || in_dim == 0 || wq.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "fold_head_scales_into_wq_wk",
            "wq length does not match [num_heads * head_dim, in_dim]",
        ));
    }
    if let Some(ref k_buf) = wk
        && k_buf.len() != expected
    {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "fold_head_scales_into_wq_wk",
            "when wk is supplied for symmetric sqrt folding, wk must match wq shape (MHA); for GQA pass wk = None to fold directly into wq",
        ));
    }

    let head_elems = head_dim * in_dim;
    for (h, &s) in head_scales.iter().enumerate() {
        if !s.is_finite() || s <= 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "fold_head_scales_into_wq_wk",
                format!("head {h} scale must be finite > 0, got {s}"),
            ));
        }
        let off = h * head_elems;
        if let Some(ref mut k_buf) = wk {
            let root_s = (f64::from(s)).sqrt() as f32;
            for v in &mut wq[off..off + head_elems] {
                *v *= root_s;
            }
            for v in &mut k_buf[off..off + head_elems] {
                *v *= root_s;
            }
        } else {
            for v in &mut wq[off..off + head_elems] {
                *v *= s;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn t3_sink_calibrate_entropy_and_exact_wq_wk_offline_folding() {
        let num_heads = 2_usize;
        let head_dim = 4_usize;
        let in_dim = 4_usize;
        let seq_len = 6_usize;

        // Head 0: heavy sink collapse on token 0 (low entropy -> scale < 1.0 to relax)
        // Head 1: near-uniform diffuse logits (high entropy -> scale > 1.0 to sharpen)
        let mut h0 = vec![0.0_f32; seq_len * seq_len];
        let mut h1 = vec![0.0_f32; seq_len * seq_len];
        for t in 0..seq_len {
            for k in 0..=t {
                h0[t * seq_len + k] = if k == 0 { 8.0 } else { 0.0 };
                h1[t * seq_len + k] = if k == t { 0.4 } else { 0.1 };
            }
        }
        let cfg = SinkCalibrationConfig::new_1m_baseline(num_heads, head_dim, 1);
        let res = calibrate_attention_sinks(&[h0, h1], seq_len, &cfg).unwrap();
        assert_eq!(res.baseline_context_tokens, BASELINE_CONTEXT_TOKENS_1M);
        assert!(res.head_stats[0].sink_mass > 0.90);
        assert!(res.head_stats[1].mean_entropy_nats > res.head_stats[0].mean_entropy_nats);
        assert!(res.head_scales[0] < res.head_scales[1]);

        // Verify exact offline folding into W_Q & W_K: (x W_q') . (x W_k') == s_h * (x W_q) . (x W_k)
        let mut wq: Vec<f32> = (0..num_heads * head_dim * in_dim)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let mut wk: Vec<f32> = (0..num_heads * head_dim * in_dim)
            .map(|i| ((i as f32) * 0.19).cos())
            .collect();
        let x = [0.7_f32, -0.4, 0.9, 0.2];
        let eval_dot = |q_mat: &[f32], k_mat: &[f32], h: usize| -> f64 {
            let mut acc = 0.0_f64;
            for d in 0..head_dim {
                let row = (h * head_dim + d) * in_dim;
                let mut qv = 0.0_f64;
                let mut kv = 0.0_f64;
                for j in 0..in_dim {
                    qv += f64::from(q_mat[row + j]) * f64::from(x[j]);
                    kv += f64::from(k_mat[row + j]) * f64::from(x[j]);
                }
                acc += qv * kv;
            }
            acc
        };
        let before: Vec<f64> = (0..num_heads).map(|h| eval_dot(&wq, &wk, h)).collect();
        fold_head_scales_into_wq_wk(&mut wq, Some(&mut wk), &res.head_scales, head_dim, in_dim)
            .unwrap();
        for h in 0..num_heads {
            let after = eval_dot(&wq, &wk, h);
            let expected = before[h] * f64::from(res.head_scales[h]);
            assert!(
                (after - expected).abs() < 1e-5,
                "head {h} folded dot mismatch: {after} vs {expected}"
            );
        }
    }
}
