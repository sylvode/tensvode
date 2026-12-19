//! `tensvode-decode-logits` — Repetition penalty, temperature scaling, and Top-K / Top-P / Min-P
//! filtering with FP64 log-sum-exp normalization.

use std::collections::BTreeSet;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::VocabularyMask;
use tensvode_core_types::TokenId;
use tensvode_decode_core::SamplingParams;

/// Repetition-penalty application rule (`D08A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RepetitionPenaltyMode {
    /// Apply penalty once per occurrence in the active history window (legacy default).
    PerOccurrence,
    /// Apply penalty at most once per unique token ID in the active history window.
    UniqueToken,
}

/// Deterministic tie-breaking policy (`D08A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieBreakOrder {
    LowestTokenId,
}

/// Versioned sampling policy explicitly declaring history window, repetition-penalty mode,
/// tie-breaking, truncation order, and optional candidate cap (`D08A`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SamplingPolicyV1 {
    pub policy_id: &'static str,
    pub history_window: Option<usize>,
    pub repetition_mode: RepetitionPenaltyMode,
    pub tie_break_order: TieBreakOrder,
    pub candidate_cap: Option<usize>,
}

impl SamplingPolicyV1 {
    /// Legacy-compatible policy: full history, per-occurrence penalty, lowest-ID tie break, uncapped.
    #[must_use]
    pub const fn legacy_compat() -> Self {
        Self {
            policy_id: "tv.sampling.legacy_per_occurrence.v1",
            history_window: None,
            repetition_mode: RepetitionPenaltyMode::PerOccurrence,
            tie_break_order: TieBreakOrder::LowestTokenId,
            candidate_cap: None,
        }
    }

    /// Deduplicated repetition-penalty policy with explicit optional candidate cap.
    #[must_use]
    pub const fn unique_penalty(candidate_cap: Option<usize>) -> Self {
        Self {
            policy_id: if candidate_cap.is_some() {
                "tv.sampling.unique_capped.v1"
            } else {
                "tv.sampling.unique_uncapped.v1"
            },
            history_window: None,
            repetition_mode: RepetitionPenaltyMode::UniqueToken,
            tie_break_order: TieBreakOrder::LowestTokenId,
            candidate_cap,
        }
    }
}

/// Output of [`compute_filtered_distribution_with_policy_f64`] carrying explicit policy identity
/// and active support cardinality (`D08A`).
#[derive(Clone, Debug, PartialEq)]
pub struct FilteredDistributionResult {
    pub policy_id: &'static str,
    pub active_candidates: usize,
    pub probs: Vec<f64>,
}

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
    let res = compute_filtered_distribution_with_policy_f64(
        raw_logits,
        history,
        mask,
        params,
        &SamplingPolicyV1::legacy_compat(),
    )?;
    Ok(res.probs)
}

/// Computes normalized FP64 distribution under an explicit versioned [`SamplingPolicyV1`] (`D08A`).
pub fn compute_filtered_distribution_with_policy_f64(
    raw_logits: &[f32],
    history: &[TokenId],
    mask: Option<&VocabularyMask>,
    params: &SamplingParams,
    policy: &SamplingPolicyV1,
) -> CoreResult<FilteredDistributionResult> {
    if raw_logits.is_empty() {
        return Err(CoreError::InvalidLayout("empty logits vector"));
    }
    if !params.temperature.is_finite() || !params.repetition_penalty.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite temperature or repetition_penalty in SamplingParams",
        ));
    }
    if let Some(cap) = policy.candidate_cap
        && cap == 0
    {
        return Err(CoreError::Config(
            "SamplingPolicyV1::candidate_cap must be >= 1 when specified",
        ));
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

    // Step 2: Repetition penalty on active history window (`PerOccurrence` vs `UniqueToken`).
    let active_history = match policy.history_window {
        Some(win) if history.len() > win => &history[history.len() - win..],
        _ => history,
    };
    if (params.repetition_penalty - 1.0).abs() > f64::EPSILON && params.repetition_penalty > 0.0 {
        match policy.repetition_mode {
            RepetitionPenaltyMode::PerOccurrence => {
                for &tok in active_history {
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
            RepetitionPenaltyMode::UniqueToken => {
                let mut seen = BTreeSet::new();
                for &tok in active_history {
                    if !seen.insert(tok.0) {
                        continue;
                    }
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
        }
    }

    // Step 3: Greedy (`temperature <= 0.0`, lowest token ID tie-break).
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
        return Ok(FilteredDistributionResult {
            policy_id: policy.policy_id,
            active_candidates: 1,
            probs,
        });
    }

    // Step 4: Shifted FP64 Log-Sum-Exp Softmax (subtract max BEFORE temperature division, D04/D08).
    let max_raw = work
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_raw.is_finite() {
        return Err(CoreError::GrammarDeadlock("all legal logits are -infinity"));
    }
    let mut shifted = vec![f64::NEG_INFINITY; vocab_size];
    let mut sum_exp = 0.0_f64;
    for (idx, &v) in work.iter().enumerate() {
        if v.is_finite() {
            let s = (v - max_raw) / params.temperature;
            if !s.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite temperature-scaled shifted logit",
                ));
            }
            shifted[idx] = s;
            sum_exp += s.exp();
        }
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-finite softmax partition function",
        ));
    }
    let log_z = sum_exp.ln();
    let mut probs: Vec<f64> = shifted
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s - log_z).exp()
            } else {
                0.0
            }
        })
        .collect();

    // Sort active legal indices descending by probability (tie-break ascending index for determinism)
    let mut order: Vec<usize> = (0..vocab_size).filter(|&i| probs[i] > 0.0).collect();
    if order.is_empty() {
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
        return Ok(FilteredDistributionResult {
            policy_id: policy.policy_id,
            active_candidates: 1,
            probs,
        });
    }
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));

    // Explicit policy candidate cap (when declared in SamplingPolicyV1).
    if let Some(cap) = policy.candidate_cap {
        let keep = cap.max(1);
        if order.len() > keep {
            for &drop_idx in &order[keep..] {
                probs[drop_idx] = 0.0;
            }
            order.truncate(keep);
        }
    }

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
    let mut active_candidates = 0_usize;
    for p in &mut probs {
        *p *= inv_sum;
        if *p > 0.0 {
            active_candidates += 1;
        }
    }
    Ok(FilteredDistributionResult {
        policy_id: policy.policy_id,
        active_candidates,
        probs,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn d08_separates_per_occurrence_vs_unique_penalty_candidate_cap_and_empty_mask() {
        let logits = [4.0_f32, 1.5_f32];
        let history = [TokenId(0), TokenId(0)];
        let greedy_params = SamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..SamplingParams::default()
        };

        // Per-occurrence penalty: 4.0 / 2.0 / 2.0 = 1.0 < 1.5 -> chooses token 1.
        let per_occ = compute_filtered_distribution_with_policy_f64(
            &logits,
            &history,
            None,
            &greedy_params,
            &SamplingPolicyV1::legacy_compat(),
        )
        .unwrap();
        assert_eq!(per_occ.probs[1], 1.0);
        assert_eq!(per_occ.probs[0], 0.0);

        // Unique-token penalty: 4.0 / 2.0 = 2.0 > 1.5 -> chooses token 0.
        let unique = compute_filtered_distribution_with_policy_f64(
            &logits,
            &history,
            None,
            &greedy_params,
            &SamplingPolicyV1::unique_penalty(None),
        )
        .unwrap();
        assert_eq!(unique.probs[0], 1.0);
        assert_eq!(unique.probs[1], 0.0);

        // 256 equal candidates: uncapped -> support 256; capped at 128 -> support 128.
        let equal_256 = vec![1.0_f32; 256];
        let sample_params = SamplingParams {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: 1.0,
            ..SamplingParams::default()
        };
        let uncapped = compute_filtered_distribution_with_policy_f64(
            &equal_256,
            &[],
            None,
            &sample_params,
            &SamplingPolicyV1::unique_penalty(None),
        )
        .unwrap();
        assert_eq!(uncapped.active_candidates, 256);

        let capped = compute_filtered_distribution_with_policy_f64(
            &equal_256,
            &[],
            None,
            &sample_params,
            &SamplingPolicyV1::unique_penalty(Some(128)),
        )
        .unwrap();
        assert_eq!(capped.active_candidates, 128);

        // Empty legal mask MUST fail with GrammarDeadlock.
        let deny = VocabularyMask::deny_all(2);
        let err = compute_filtered_distribution_with_policy_f64(
            &logits,
            &[],
            Some(&deny),
            &sample_params,
            &SamplingPolicyV1::legacy_compat(),
        )
        .unwrap_err();
        assert!(matches!(err, CoreError::GrammarDeadlock(_)));
    }
}
