//! `tensvode-decode-logits` — Repetition penalty, temperature scaling, and Top-K / Top-P / Min-P
//! filtering with FP64 log-sum-exp normalization.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::VocabularyMask;
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;

/// Computes normalized FP64 target/draft distribution `p` from raw FP32 logits:
/// 1. Validates no NaNs (`NumericalFault`).
/// 2. Applies `mask` FIRST (`GrammarDeadlock` if zero finite legal tokens remain!).
/// 3. Applies repetition penalty on `history`.
/// 4. If `temperature <= 0.0`, returns exact one-hot greedy distribution on lowest-index legal argmax.
/// 5. Otherwise applies temperature, FP64 softmax, Top-K -> Top-P -> Min-P, and renormalizes in FP64.
pub fn compute_filtered_distribution_f64(
    raw_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
) -> CoreResult<Vec<f64>> {
    if raw_logits.is_empty() {
        return Err(CoreError::InvalidLayout("empty logits vector"));
    }
    let vocab_size = raw_logits.len();
    let mut work = Vec::with_capacity(vocab_size);
    for &x in raw_logits {
        if x.is_nan() {
            return Err(CoreError::NumericalFault("NaN in raw_logits"));
        }
        work.push(f64::from(x));
    }

    // Step 1: Mandatory Grammar Mask FIRST!
    let mut legal_finite = 0_usize;
    for (idx, val) in work.iter_mut().enumerate() {
        let allowed = mask.is_none_or(|m| m.is_allowed(TokenId(idx as u32)));
        if !allowed {
            *val = f64::NEG_INFINITY;
        } else if val.is_finite() {
            legal_finite += 1;
        }
    }
    if legal_finite == 0 {
        return Err(CoreError::GrammarDeadlock(
            "zero legal finite tokens remain after grammar mask",
        ));
    }

    // Step 2: Repetition penalty on finite legal tokens
    if (params.repetition_penalty - 1.0).abs() > f64::EPSILON && params.repetition_penalty > 0.0 {
        for &tok in history {
            let idx = tok.0 as usize;
            if idx < vocab_size && work[idx].is_finite() {
                if work[idx] > 0.0 {
                    work[idx] /= params.repetition_penalty;
                } else {
                    work[idx] *= params.repetition_penalty;
                }
            }
        }
    }

    // Step 3: Greedy (`temperature <= 0.0`)
    if params.temperature <= 0.0 {
        let mut best_idx = 0_usize;
        let mut best_val = f64::NEG_INFINITY;
        for (idx, &val) in work.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        let mut probs = vec![0.0_f64; vocab_size];
        probs[best_idx] = 1.0;
        return Ok(probs);
    }

    // Step 4: Temperature scaling + stable FP64 Log-Sum-Exp Softmax
    let inv_t = 1.0 / params.temperature;
    let mut max_scaled = f64::NEG_INFINITY;
    for val in &mut work {
        if val.is_finite() {
            *val *= inv_t;
            if *val > max_scaled {
                max_scaled = *val;
            }
        }
    }
    if !max_scaled.is_finite() {
        return Err(CoreError::GrammarDeadlock(
            "all scaled logits are -infinity",
        ));
    }

    let sum_exp: f64 = work
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (v - max_scaled).exp()
            } else {
                0.0
            }
        })
        .sum();
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-finite softmax partition function",
        ));
    }
    let lse = max_scaled + sum_exp.ln();
    let mut probs: Vec<f64> = work
        .iter()
        .map(|&v| if v.is_finite() { (v - lse).exp() } else { 0.0 })
        .collect();

    // Sort active legal indices descending by probability (tie-break ascending index for determinism)
    let mut order: Vec<usize> = (0..vocab_size).filter(|&i| probs[i] > 0.0).collect();
    if order.is_empty() {
        // Underflow recovery: put mass 1.0 on max_scaled token
        let mut best_idx = 0_usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &v) in work.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        probs.fill(0.0);
        probs[best_idx] = 1.0;
        return Ok(probs);
    }
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));

    // Top-K truncation (preserving >= 1 legal token)
    if let Some(k) = params.top_k {
        let keep_k = k.max(1);
        if order.len() > keep_k {
            for &drop_idx in &order[keep_k..] {
                probs[drop_idx] = 0.0;
            }
            order.truncate(keep_k);
        }
    }

    // Top-P (nucleus) truncation (preserving >= 1 legal token)
    if let Some(top_p) = params.top_p {
        if (0.0..1.0).contains(&top_p) {
            let mut cum = 0.0_f64;
            let mut cut_at = order.len();
            for (pos, &idx) in order.iter().enumerate() {
                cum += probs[idx];
                if cum >= top_p {
                    cut_at = (pos + 1).max(1);
                    break;
                }
            }
            if cut_at < order.len() {
                for &drop_idx in &order[cut_at..] {
                    probs[drop_idx] = 0.0;
                }
                order.truncate(cut_at);
            }
        }
    }

    // Min-P truncation relative to p_max (preserving >= 1 legal token)
    if let Some(min_p) = params.min_p {
        if min_p > 0.0 {
            let p_max = probs[order[0]];
            let thresh = min_p * p_max;
            let mut cut_at = order.len();
            for (pos, &idx) in order.iter().enumerate().skip(1) {
                if probs[idx] < thresh {
                    cut_at = pos;
                    break;
                }
            }
            if cut_at < order.len() {
                for &drop_idx in &order[cut_at..] {
                    probs[drop_idx] = 0.0;
                }
            }
        }
    }

    // Final FP64 renormalization
    let rem_sum: f64 = probs.iter().sum();
    if !rem_sum.is_finite() || rem_sum <= 0.0 {
        return Err(CoreError::NumericalFault(
            "zero probability mass after filtering",
        ));
    }
    let inv_sum = 1.0 / rem_sum;
    for p in &mut probs {
        *p *= inv_sum;
    }
    Ok(probs)
}
