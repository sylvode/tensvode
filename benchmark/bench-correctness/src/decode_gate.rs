//! Same-round decode accuracy and quality verification gate (`U09`, §7.2).
//!
//! Captures real `logits`, `token_id`, `top_k_routes`, `scale_digest`, and `new_kv_rows` from
//! the exact same forward pass, strictly separating `BlockFp32Reference`, `FixedInputTrace`,
//! and `FreeGeneration` verification modes.

use serde::{Deserialize, Serialize};
use tensvode_bench_core::trial::TuningMode;
use tensvode_core_error::{CoreError, CoreResult};

pub use crate::math_verdict::{
    MathGateVerdict, MathVerdictKind, TV_MATH_VERDICT_SCHEMA_V1, TV_MATH_VERIFIER_VERSION_V1,
    VerdictEvaluationInput,
};

/// Verification scope separating block-level reference, fixed-token trace, and free generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodeVerificationScope {
    BlockFp32Reference,
    FixedInputTrace,
    FreeGeneration,
}

/// Real per-step decode probe captured from the same forward pass that generated `sampled_token_id`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodeRoundProbe {
    pub scope: DecodeVerificationScope,
    pub step_idx: usize,
    /// Raw token ID produced by the forward pass (NEVER re-tokenized from decoded text!).
    pub sampled_token_id: u32,
    /// Flag recording whether `sampled_token_id` was produced via re-tokenization (must be `false`).
    pub from_retokenized_text: bool,
    pub logits: Vec<f32>,
    /// Active Top-K routed `(expert_id, weight)` pairs observed during this step.
    pub top_k_routes: Vec<(usize, f32)>,
    pub expected_top_k: usize,
    /// Canonical digest of active weight/quant scales used during this step.
    pub scale_digest: String,
    /// Newly written KV values for this step.
    pub new_kv_rows: Vec<f32>,
}

/// Calibrated numeric error budget for `TuningMode::Numeric` (§7.2).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumericToleranceBudget {
    pub abs_median_floor: f64,
    pub abs_p99_floor: f64,
    pub baseline_median_err: f64,
    pub baseline_p99_err: f64,
    pub max_kv_abs_err: f64,
    pub max_kl_divergence: f64,
}

impl Default for NumericToleranceBudget {
    fn default() -> Self {
        Self {
            abs_median_floor: 1e-4,
            abs_p99_floor: 1e-3,
            baseline_median_err: 0.0,
            baseline_p99_err: 0.0,
            max_kv_abs_err: 1e-3,
            max_kl_divergence: 1e-3,
        }
    }
}

impl NumericToleranceBudget {
    /// Validates that every numeric budget threshold is finite and non-negative (`B04`).
    pub fn validate(&self) -> CoreResult<()> {
        let fields = [
            ("abs_median_floor", self.abs_median_floor),
            ("abs_p99_floor", self.abs_p99_floor),
            ("baseline_median_err", self.baseline_median_err),
            ("baseline_p99_err", self.baseline_p99_err),
            ("max_kv_abs_err", self.max_kv_abs_err),
            ("max_kl_divergence", self.max_kl_divergence),
        ];
        for (name, val) in fields {
            if !val.is_finite() || val < 0.0 {
                return Err(CoreError::Config(match name {
                    "abs_median_floor" => "abs_median_floor must be finite and non-negative",
                    "abs_p99_floor" => "abs_p99_floor must be finite and non-negative",
                    "baseline_median_err" => "baseline_median_err must be finite and non-negative",
                    "baseline_p99_err" => "baseline_p99_err must be finite and non-negative",
                    "max_kv_abs_err" => "max_kv_abs_err must be finite and non-negative",
                    _ => "max_kl_divergence must be finite and non-negative",
                }));
            }
        }
        Ok(())
    }
}

/// Output of comparing a candidate [`DecodeRoundProbe`] against its reference probe (`U09` / `B04`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodeQualityOutcome {
    /// Legacy boolean strictly derived from `verdict == MathVerdictKind::Pass`.
    pub passed: bool,
    #[serde(default)]
    pub verdict: MathVerdictKind,
    #[serde(default)]
    pub verifier_version: String,
    pub scope: DecodeVerificationScope,
    pub bitwise_exact_logits: bool,
    pub top1_match: bool,
    pub median_abs_logit_err: f64,
    pub p99_abs_logit_err: f64,
    pub max_kv_abs_err: f64,
    pub kl_divergence: f64,
    #[serde(default)]
    pub missing_evidence_reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incompatible_version_reason: Option<String>,
    pub failure_reasons: Vec<String>,
}

fn softmax_probs(logits: &[f32]) -> Vec<f64> {
    let max_v = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits
        .iter()
        .map(|&v| (f64::from(v) - max_v).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    exps.into_iter().map(|e| e / sum).collect()
}

fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

/// Verifies one candidate [`DecodeRoundProbe`] against its reference probe under `mode` (`U09`).
///
/// Explicitly catches and rejects:
/// - Re-tokenized token IDs (`from_retokenized_text == true`)
/// - Missing/dropped MoE experts (`top_k_routes.len() != expected_top_k` or route set mismatch in `Exact`)
/// - Scale corruption (`scale_digest` mismatch)
/// - Corrupted / mismatched KV rows (`new_kv_rows` length or numerical drift)
/// - Non-finite logits or KV values
pub fn verify_decode_round_probe(
    reference: &DecodeRoundProbe,
    candidate: &DecodeRoundProbe,
    mode: TuningMode,
    budget: &NumericToleranceBudget,
) -> CoreResult<DecodeQualityOutcome> {
    if reference.scope != candidate.scope {
        return Err(CoreError::Config(
            "cannot compare DecodeRoundProbes from different verification scopes",
        ));
    }
    if reference.logits.is_empty() || reference.logits.len() != candidate.logits.len() {
        return Err(CoreError::InvalidLayout(
            "reference and candidate logits must be non-empty and identical length",
        ));
    }

    let mut failures = Vec::new();
    let mut ref_invalid = Vec::new();
    let mut missing_evidence = Vec::new();

    // 0. Budget and reference integrity checks (`B04` fail-closed InvalidReference).
    if let Err(err) = budget.validate() {
        ref_invalid.push(format!("invalid NumericToleranceBudget: {err}"));
    }
    if !reference.logits.iter().all(|v| v.is_finite()) {
        ref_invalid.push("reference logits contain NaN or Inf".to_string());
    }
    if !reference.new_kv_rows.iter().all(|v| v.is_finite()) {
        ref_invalid.push("reference new_kv_rows contain NaN or Inf".to_string());
    }
    if !reference.top_k_routes.iter().all(|(_, w)| w.is_finite()) {
        ref_invalid.push("reference top_k_routes contain non-finite weight".to_string());
    }
    if reference.from_retokenized_text {
        ref_invalid
            .push("reference probe used re-tokenized text token ID; reference invalid".to_string());
    }
    if reference.scale_digest.trim().is_empty() {
        missing_evidence.push("reference probe missing scale_digest".to_string());
    }
    if candidate.scale_digest.trim().is_empty() {
        missing_evidence.push("candidate probe missing scale_digest".to_string());
    }
    if reference.step_idx != candidate.step_idx {
        missing_evidence.push(format!(
            "step_idx mismatch: ref={} cand={}",
            reference.step_idx, candidate.step_idx
        ));
    }

    // 1. Re-tokenization forgery check.
    if candidate.from_retokenized_text {
        failures.push(
            "re-tokenized text token ID forbidden; must capture same-pass token ID".to_string(),
        );
    }

    // 2. Non-finite check on candidate logits, KV, and route weights.
    if !candidate.logits.iter().all(|v| v.is_finite()) {
        failures.push("candidate logits contain NaN or Inf".to_string());
    }
    if !candidate.new_kv_rows.iter().all(|v| v.is_finite()) {
        failures.push("candidate new_kv_rows contain NaN or Inf".to_string());
    }
    if !candidate.top_k_routes.iter().all(|(_, w)| w.is_finite()) {
        failures.push("candidate top_k_routes contain non-finite weight".to_string());
    }

    // 3. Dropped expert / Top-K route count check.
    if candidate.top_k_routes.len() != candidate.expected_top_k
        || candidate.top_k_routes.len() != reference.top_k_routes.len()
    {
        failures.push(format!(
            "MoE Top-K expert drop detected: observed {} routes vs expected {}",
            candidate.top_k_routes.len(),
            candidate.expected_top_k
        ));
    }

    // 4. Scale integrity check (non-quality-tradeoff modes must preserve exact weight scale digest).
    if mode != TuningMode::QualityTradeoff && candidate.scale_digest != reference.scale_digest {
        failures.push(format!(
            "weight scale corruption/mismatch: ref={} cand={}",
            reference.scale_digest, candidate.scale_digest
        ));
    }

    // 5. Logit error distribution & bitwise parity.
    let bitwise_exact_logits = reference
        .logits
        .iter()
        .zip(candidate.logits.iter())
        .all(|(r, c)| r.to_bits() == c.to_bits());
    let mut errs: Vec<f64> = reference
        .logits
        .iter()
        .zip(candidate.logits.iter())
        .map(|(&r, &c)| (f64::from(r) - f64::from(c)).abs())
        .collect();
    errs.sort_by(f64::total_cmp);
    let n = errs.len();
    let median_err = errs[n / 2];
    let p99_idx = (((n - 1) as f64) * 0.99).round() as usize;
    let p99_err = errs[p99_idx.min(n - 1)];

    let p_ref = softmax_probs(&reference.logits);
    let p_cand = softmax_probs(&candidate.logits);
    let mut kl = 0.0_f64;
    for (&pr, &pc) in p_ref.iter().zip(p_cand.iter()) {
        if pr > 1e-12 {
            kl += pr * (pr / pc.max(1e-12)).ln();
        }
    }

    let top1_match = argmax_idx(&reference.logits) == argmax_idx(&candidate.logits)
        && reference.sampled_token_id == candidate.sampled_token_id;

    // 6. KV new-row verification.
    let max_kv_abs_err = if reference.new_kv_rows.len() != candidate.new_kv_rows.len() {
        failures.push(format!(
            "new_kv_rows length mismatch: ref={} cand={}",
            reference.new_kv_rows.len(),
            candidate.new_kv_rows.len()
        ));
        f64::INFINITY
    } else {
        reference
            .new_kv_rows
            .iter()
            .zip(candidate.new_kv_rows.iter())
            .map(|(&r, &c)| (f64::from(r) - f64::from(c)).abs())
            .fold(0.0_f64, f64::max)
    };

    match mode {
        TuningMode::Exact => {
            if !bitwise_exact_logits {
                failures.push(format!(
                    "Exact mode requires bitwise-identical logits (median_err={median_err:.3e}, p99={p99_err:.3e})"
                ));
            }
            if !top1_match {
                failures.push("Exact mode sampled_token_id / top-1 mismatch".to_string());
            }
            if max_kv_abs_err > 0.0 {
                failures.push(format!(
                    "Exact mode requires bitwise-identical new_kv_rows (max_kv_err={max_kv_abs_err:.3e})"
                ));
            }
            if candidate.top_k_routes != reference.top_k_routes {
                failures.push("Exact mode Top-K routing table mismatch".to_string());
            }
        }
        TuningMode::Numeric => {
            let med_lim = budget
                .abs_median_floor
                .max(std::f64::consts::SQRT_2 * budget.baseline_median_err);
            let p99_lim = budget.abs_p99_floor.max(2.0 * budget.baseline_p99_err);
            if median_err > med_lim {
                failures.push(format!(
                    "Numeric mode median logit error {median_err:.3e} > {med_lim:.3e}"
                ));
            }
            if p99_err > p99_lim {
                failures.push(format!(
                    "Numeric mode P99 logit error {p99_err:.3e} > {p99_lim:.3e}"
                ));
            }
            if kl > budget.max_kl_divergence {
                failures.push(format!(
                    "Numeric mode KL divergence {kl:.3e} > {:.3e}",
                    budget.max_kl_divergence
                ));
            }
            if max_kv_abs_err > budget.max_kv_abs_err {
                failures.push(format!(
                    "Numeric mode KV error {max_kv_abs_err:.3e} > {:.3e}",
                    budget.max_kv_abs_err
                ));
            }
        }
        TuningMode::QualityTradeoff => {
            if !max_kv_abs_err.is_finite() {
                failures.push("QualityTradeoff KV rows length mismatch or non-finite".to_string());
            }
        }
    }

    let verdict = if !ref_invalid.is_empty() {
        failures.splice(0..0, ref_invalid);
        MathVerdictKind::InvalidReference
    } else if !missing_evidence.is_empty() {
        MathVerdictKind::Inconclusive
    } else if !failures.is_empty() {
        MathVerdictKind::Fail
    } else {
        MathVerdictKind::Pass
    };

    Ok(DecodeQualityOutcome {
        passed: verdict.is_pass(),
        verdict,
        verifier_version: TV_MATH_VERIFIER_VERSION_V1.to_string(),
        scope: reference.scope,
        bitwise_exact_logits,
        top1_match,
        median_abs_logit_err: median_err,
        p99_abs_logit_err: p99_err,
        max_kv_abs_err,
        kl_divergence: kl,
        missing_evidence_reasons: missing_evidence,
        incompatible_version_reason: None,
        failure_reasons: failures,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn base_probe() -> DecodeRoundProbe {
        DecodeRoundProbe {
            scope: DecodeVerificationScope::FixedInputTrace,
            step_idx: 4,
            sampled_token_id: 2,
            from_retokenized_text: false,
            logits: vec![0.1, 0.4, 2.7, -0.5],
            top_k_routes: vec![(3, 0.6), (7, 0.4)],
            expected_top_k: 2,
            scale_digest: "scale_sha_v1".to_string(),
            new_kv_rows: vec![0.25, -0.5, 1.0, 0.75],
        }
    }

    #[test]
    fn u09_catches_dropped_expert_corrupted_scale_retokenization_and_wrong_kv() {
        let r = base_probe();
        let budget = NumericToleranceBudget::default();

        // Identical candidate passes Exact & Numeric.
        let ok = verify_decode_round_probe(&r, &r, TuningMode::Exact, &budget).unwrap();
        assert!(ok.passed && ok.bitwise_exact_logits && ok.top1_match);

        // 1. Deliberately dropped MoE expert -> intercepted!
        let mut dropped = r.clone();
        dropped.top_k_routes.pop();
        let out_drop =
            verify_decode_round_probe(&r, &dropped, TuningMode::Numeric, &budget).unwrap();
        assert!(!out_drop.passed);

        // 2. Deliberately corrupted scale digest -> intercepted!
        let mut bad_scale = r.clone();
        bad_scale.scale_digest = "corrupted_scale".to_string();
        let out_scale =
            verify_decode_round_probe(&r, &bad_scale, TuningMode::Numeric, &budget).unwrap();
        assert!(!out_scale.passed);

        // 3. Re-tokenized text token ID -> intercepted!
        let mut retok = r.clone();
        retok.from_retokenized_text = true;
        let out_retok =
            verify_decode_round_probe(&r, &retok, TuningMode::Numeric, &budget).unwrap();
        assert!(!out_retok.passed);

        // 4. Wrong KV row write -> intercepted!
        let mut bad_kv = r.clone();
        bad_kv.new_kv_rows[2] += 0.25;
        let out_kv = verify_decode_round_probe(&r, &bad_kv, TuningMode::Numeric, &budget).unwrap();
        assert!(!out_kv.passed);
        assert_eq!(out_kv.verdict, MathVerdictKind::Fail);
    }

    #[test]
    fn b04_rejects_invalid_reference_negative_budget_step_mismatch_and_missing_scale() {
        let r = base_probe();
        let budget = NumericToleranceBudget::default();

        // 1. Reference KV NaN -> InvalidReference, passed == false.
        let mut bad_ref = r.clone();
        bad_ref.new_kv_rows[0] = f32::NAN;
        let out = verify_decode_round_probe(&bad_ref, &r, TuningMode::Numeric, &budget).unwrap();
        assert_eq!(out.verdict, MathVerdictKind::InvalidReference);
        assert!(!out.passed);

        // 2. Negative tolerance budget -> InvalidReference, passed == false.
        let bad_budget = NumericToleranceBudget {
            max_kv_abs_err: -1e-4,
            ..budget
        };
        let out_b = verify_decode_round_probe(&r, &r, TuningMode::Numeric, &bad_budget).unwrap();
        assert_eq!(out_b.verdict, MathVerdictKind::InvalidReference);
        assert!(!out_b.passed);

        // 3. Step mismatch (step 2 vs 9) -> Inconclusive, passed == false.
        let mut wrong_step = r.clone();
        wrong_step.step_idx = 9;
        let out_s = verify_decode_round_probe(&r, &wrong_step, TuningMode::Exact, &budget).unwrap();
        assert_eq!(out_s.verdict, MathVerdictKind::Inconclusive);
        assert!(!out_s.passed);

        // 4. Missing scale digest -> Inconclusive, passed == false.
        let mut no_scale = r.clone();
        no_scale.scale_digest.clear();
        let out_m = verify_decode_round_probe(&r, &no_scale, TuningMode::Numeric, &budget).unwrap();
        assert_eq!(out_m.verdict, MathVerdictKind::Inconclusive);
        assert!(!out_m.passed);
    }
}
