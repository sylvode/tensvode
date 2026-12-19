//! Same-round decode accuracy and quality verification gate (`U09`, §7.2).
//!
//! Captures real `logits`, `token_id`, `top_k_routes`, `scale_digest`, and `new_kv_rows` from
//! the exact same forward pass, strictly separating `BlockFp32Reference`, `FixedInputTrace`,
//! and `FreeGeneration` verification modes.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use tensvode_bench_core::trial::TuningMode;
use tensvode_core_error::{CoreError, CoreResult};

pub use crate::math_verdict::{
    MathGateVerdict, MathVerdictKind, TV_MATH_VERDICT_SCHEMA_V1, TV_MATH_VERIFIER_VERSION_V1,
    VerdictEvaluationInput,
};

/// Current schema version for `D23` decode round probes.
pub const DECODE_ROUND_PROBE_SCHEMA_V2: &str = "tv.decode.round_probe.v2";

/// Optional same-round request/prefix/routing identity bound to a [`DecodeRoundProbe`] (`D23A`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeProbeIdentity {
    #[serde(default)]
    pub schema_version: String,
    #[serde(default)]
    pub request_id: String,
    #[serde(default)]
    pub prefix_digest: String,
    #[serde(default)]
    pub routing_policy: String,
}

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
    /// Optional v2 probe identity (`D23A`); legacy probes leave this `None` and cannot fabricate defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity: Option<DecodeProbeIdentity>,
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
    #[serde(default)]
    pub bitwise_exact_kv: bool,
    pub top1_match: bool,
    pub median_abs_logit_err: f64,
    pub p99_abs_logit_err: f64,
    pub max_kv_abs_err: f64,
    pub kl_divergence: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_divergence: Option<String>,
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
    let mut first_divergence: Option<String> = None;
    let mut set_div = |msg: String| {
        if first_divergence.is_none() {
            first_divergence = Some(msg);
        }
    };

    // 0. Budget and double-sided reference/identity integrity checks (`B04` / `D23A`).
    if let Err(err) = budget.validate() {
        let msg = format!("invalid NumericToleranceBudget: {err}");
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if let Some((idx, v)) = reference
        .logits
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        let msg = format!(
            "reference.logits[{idx}] non-finite (bits=0x{:08x})",
            v.to_bits()
        );
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if let Some((idx, v)) = reference
        .new_kv_rows
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        let msg = format!(
            "reference.new_kv_rows[{idx}] non-finite (bits=0x{:08x})",
            v.to_bits()
        );
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if let Some((idx, (eid, w))) = reference
        .top_k_routes
        .iter()
        .enumerate()
        .find(|(_, (_, w))| !w.is_finite())
    {
        let msg = format!(
            "reference.top_k_routes[{idx}] (expert={eid}) non-finite weight (bits=0x{:08x})",
            w.to_bits()
        );
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if has_duplicate_experts(&reference.top_k_routes) {
        let msg = "reference.top_k_routes contains duplicate expert ID".to_string();
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if reference.top_k_routes.len() != reference.expected_top_k {
        let msg = format!(
            "reference.top_k_routes count {} != expected_top_k {}",
            reference.top_k_routes.len(),
            reference.expected_top_k
        );
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if reference.from_retokenized_text {
        let msg = "reference probe used re-tokenized text token ID; reference invalid".to_string();
        set_div(msg.clone());
        ref_invalid.push(msg);
    }
    if reference.scale_digest.trim().is_empty() {
        let msg = "reference probe missing scale_digest".to_string();
        set_div(msg.clone());
        missing_evidence.push(msg);
    }
    if candidate.scale_digest.trim().is_empty() {
        let msg = "candidate probe missing scale_digest".to_string();
        set_div(msg.clone());
        missing_evidence.push(msg);
    }
    if reference.step_idx != candidate.step_idx {
        let msg = format!(
            "step_idx mismatch: ref={} cand={}",
            reference.step_idx, candidate.step_idx
        );
        set_div(msg.clone());
        missing_evidence.push(msg);
    }
    if reference.expected_top_k != candidate.expected_top_k {
        let msg = format!(
            "expected_top_k mismatch: ref={} cand={}",
            reference.expected_top_k, candidate.expected_top_k
        );
        set_div(msg.clone());
        missing_evidence.push(msg);
    }
    let mut incompatible_version_reason: Option<String> = None;
    match (&reference.identity, &candidate.identity) {
        (Some(ri), Some(ci)) => {
            if !ri.schema_version.is_empty() && ri.schema_version != DECODE_ROUND_PROBE_SCHEMA_V2 {
                incompatible_version_reason = Some(format!(
                    "reference probe schema '{}' incompatible with '{}'",
                    ri.schema_version, DECODE_ROUND_PROBE_SCHEMA_V2
                ));
            }
            if !ci.schema_version.is_empty() && ci.schema_version != DECODE_ROUND_PROBE_SCHEMA_V2 {
                incompatible_version_reason = Some(format!(
                    "candidate probe schema '{}' incompatible with '{}'",
                    ci.schema_version, DECODE_ROUND_PROBE_SCHEMA_V2
                ));
            }
            if ri.request_id != ci.request_id {
                let msg = format!(
                    "request_id mismatch: ref={} cand={}",
                    ri.request_id, ci.request_id
                );
                set_div(msg.clone());
                missing_evidence.push(msg);
            }
            if ri.prefix_digest != ci.prefix_digest {
                let msg = format!(
                    "prefix_digest mismatch: ref={} cand={}",
                    ri.prefix_digest, ci.prefix_digest
                );
                set_div(msg.clone());
                missing_evidence.push(msg);
            }
            if ri.routing_policy != ci.routing_policy {
                let msg = format!(
                    "routing_policy mismatch: ref={} cand={}",
                    ri.routing_policy, ci.routing_policy
                );
                set_div(msg.clone());
                missing_evidence.push(msg);
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            let msg =
                "asymmetric probe identity: one side carries v2 identity while the other is legacy"
                    .to_string();
            set_div(msg.clone());
            missing_evidence.push(msg);
        }
        (None, None) => {}
    }

    // 1. Re-tokenization forgery check.
    if candidate.from_retokenized_text {
        let msg = "candidate re-tokenized text token ID forbidden; must capture same-pass token ID"
            .to_string();
        set_div(msg.clone());
        failures.push(msg);
    }

    // 2. Non-finite and duplicate-expert checks on candidate logits, KV, and route weights.
    if let Some((idx, v)) = candidate
        .logits
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        let msg = format!(
            "candidate.logits[{idx}] non-finite (bits=0x{:08x})",
            v.to_bits()
        );
        set_div(msg.clone());
        failures.push(msg);
    }
    if let Some((idx, v)) = candidate
        .new_kv_rows
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        let msg = format!(
            "candidate.new_kv_rows[{idx}] non-finite (bits=0x{:08x})",
            v.to_bits()
        );
        set_div(msg.clone());
        failures.push(msg);
    }
    if let Some((idx, (eid, w))) = candidate
        .top_k_routes
        .iter()
        .enumerate()
        .find(|(_, (_, w))| !w.is_finite())
    {
        let msg = format!(
            "candidate.top_k_routes[{idx}] (expert={eid}) non-finite weight (bits=0x{:08x})",
            w.to_bits()
        );
        set_div(msg.clone());
        failures.push(msg);
    }
    if has_duplicate_experts(&candidate.top_k_routes) {
        let msg = "candidate.top_k_routes contains duplicate expert ID".to_string();
        set_div(msg.clone());
        failures.push(msg);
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

    // 6. KV new-row verification (bitwise check catches +0.0 vs -0.0 in Exact mode, `D23A`).
    let bitwise_exact_kv = reference.new_kv_rows.len() == candidate.new_kv_rows.len()
        && reference
            .new_kv_rows
            .iter()
            .zip(candidate.new_kv_rows.iter())
            .all(|(r, c)| r.to_bits() == c.to_bits());
    let max_kv_abs_err = if reference.new_kv_rows.len() != candidate.new_kv_rows.len() {
        let msg = format!(
            "new_kv_rows length mismatch: ref={} cand={}",
            reference.new_kv_rows.len(),
            candidate.new_kv_rows.len()
        );
        set_div(msg.clone());
        failures.push(msg);
        f64::INFINITY
    } else {
        reference
            .new_kv_rows
            .iter()
            .zip(candidate.new_kv_rows.iter())
            .map(|(&r, &c)| (f64::from(r) - f64::from(c)).abs())
            .fold(0.0_f64, f64::max)
    };

    let bitwise_exact_routes = reference.top_k_routes.len() == candidate.top_k_routes.len()
        && reference
            .top_k_routes
            .iter()
            .zip(candidate.top_k_routes.iter())
            .all(|((re, rw), (ce, cw))| re == ce && rw.to_bits() == cw.to_bits());

    match mode {
        TuningMode::Exact => {
            if !bitwise_exact_logits {
                let msg = format!(
                    "Exact mode requires bitwise-identical logits (median_err={median_err:.3e}, p99={p99_err:.3e})"
                );
                set_div(msg.clone());
                failures.push(msg);
            }
            if !top1_match {
                let msg = "Exact mode sampled_token_id / top-1 mismatch".to_string();
                set_div(msg.clone());
                failures.push(msg);
            }
            if !bitwise_exact_kv {
                let first_kv_diff = reference
                    .new_kv_rows
                    .iter()
                    .zip(candidate.new_kv_rows.iter())
                    .enumerate()
                    .find(|(_, (r, c))| r.to_bits() != c.to_bits())
                    .map(|(i, (r, c))| {
                        format!(
                            "new_kv_rows[{i}] bits ref=0x{:08x} cand=0x{:08x}",
                            r.to_bits(),
                            c.to_bits()
                        )
                    })
                    .unwrap_or_else(|| "new_kv_rows bitwise mismatch".to_string());
                let msg = format!(
                    "Exact mode requires bitwise-identical new_kv_rows ({first_kv_diff}, max_kv_err={max_kv_abs_err:.3e})"
                );
                set_div(msg.clone());
                failures.push(msg);
            }
            if !bitwise_exact_routes {
                let msg = "Exact mode Top-K routing table bitwise mismatch".to_string();
                set_div(msg.clone());
                failures.push(msg);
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

    let verdict = if incompatible_version_reason.is_some() || !ref_invalid.is_empty() {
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
        bitwise_exact_kv,
        top1_match,
        median_abs_logit_err: median_err,
        p99_abs_logit_err: p99_err,
        max_kv_abs_err,
        kl_divergence: kl,
        first_divergence,
        missing_evidence_reasons: missing_evidence,
        incompatible_version_reason,
        failure_reasons: failures,
    })
}

fn has_duplicate_experts(routes: &[(usize, f32)]) -> bool {
    let mut seen = BTreeSet::new();
    for &(eid, _) in routes {
        if !seen.insert(eid) {
            return true;
        }
    }
    false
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
            identity: Some(DecodeProbeIdentity {
                schema_version: DECODE_ROUND_PROBE_SCHEMA_V2.to_string(),
                request_id: "req-d23-001".to_string(),
                prefix_digest: "pref_sha_v1".to_string(),
                routing_policy: "ds41_shrink_v1".to_string(),
            }),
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

    #[test]
    fn d23_single_mutation_matrix_catches_kv_zero_sign_dup_expert_route_nan_and_quality_bypass() {
        let mut r = base_probe();
        r.step_idx = 2;
        r.new_kv_rows[0] = 0.0_f32;
        let budget = NumericToleranceBudget::default();

        let ok = verify_decode_round_probe(&r, &r, TuningMode::Exact, &budget).unwrap();
        assert_eq!(ok.verdict, MathVerdictKind::Pass);
        assert!(ok.passed && ok.bitwise_exact_kv);

        // 1. Exact mode detects KV +0.0 vs -0.0 sign bit flip.
        let mut neg_zero_kv = r.clone();
        neg_zero_kv.new_kv_rows[0] = -0.0_f32;
        let out_z =
            verify_decode_round_probe(&r, &neg_zero_kv, TuningMode::Exact, &budget).unwrap();
        assert_eq!(out_z.verdict, MathVerdictKind::Fail);
        assert!(!out_z.passed && !out_z.bitwise_exact_kv);

        // 2. Candidate route weight NaN -> Fail with localization.
        let mut route_nan = r.clone();
        route_nan.top_k_routes[1].1 = f32::NAN;
        let out_rn =
            verify_decode_round_probe(&r, &route_nan, TuningMode::Numeric, &budget).unwrap();
        assert_eq!(out_rn.verdict, MathVerdictKind::Fail);
        assert!(!out_rn.passed);
        assert!(
            out_rn
                .first_divergence
                .as_deref()
                .unwrap()
                .contains("top_k_routes")
        );

        // 3. Duplicate expert ID -> Fail.
        let mut dup_exp = r.clone();
        dup_exp.top_k_routes = vec![(3, 0.5), (3, 0.5)];
        let out_dup =
            verify_decode_round_probe(&r, &dup_exp, TuningMode::Numeric, &budget).unwrap();
        assert_eq!(out_dup.verdict, MathVerdictKind::Fail);
        assert!(!out_dup.passed);

        // 4. QualityTradeoff NEVER bypasses reference NaN or step 2 vs 9 identity mismatch.
        let mut ref_nan = r.clone();
        ref_nan.new_kv_rows[1] = f32::NAN;
        let out_qt_ref =
            verify_decode_round_probe(&ref_nan, &r, TuningMode::QualityTradeoff, &budget).unwrap();
        assert_eq!(out_qt_ref.verdict, MathVerdictKind::InvalidReference);
        assert!(!out_qt_ref.passed);

        let mut step9 = r.clone();
        step9.step_idx = 9;
        let out_qt_step =
            verify_decode_round_probe(&r, &step9, TuningMode::QualityTradeoff, &budget).unwrap();
        assert_eq!(out_qt_step.verdict, MathVerdictKind::Inconclusive);
        assert!(!out_qt_step.passed);

        // 5. Numeric boundary check: inside budget passes, just outside budget fails.
        let mut inside = r.clone();
        inside.new_kv_rows[1] += 5e-4;
        assert_eq!(
            verify_decode_round_probe(&r, &inside, TuningMode::Numeric, &budget)
                .unwrap()
                .verdict,
            MathVerdictKind::Pass
        );
        let mut outside = r.clone();
        outside.new_kv_rows[1] += 2e-3;
        assert_eq!(
            verify_decode_round_probe(&r, &outside, TuningMode::Numeric, &budget)
                .unwrap()
                .verdict,
            MathVerdictKind::Fail
        );
    }
}
