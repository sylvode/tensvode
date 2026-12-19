//! Interpretable 7-state verification verdict taxonomy and budget/evidence gate (`B04`).
//!
//! Strictly separates `PASS`, `FAIL`, `INVALID_REFERENCE`, `INCONCLUSIVE`, `BLOCKED`,
//! `NOT_RUN`, and `NOT_APPLICABLE`. Any legacy boolean `passed` flag MUST be derived solely
//! from `verdict == MathVerdictKind::Pass` so invalid references, candidate failures, unrun
//! checks, blocked nodes, or insufficient samples can never appear as passed.

use serde::{Deserialize, Serialize};

/// Canonical major schema identifier for v1 mathematical gate verdicts.
pub const TV_MATH_VERDICT_SCHEMA_V1: &str = "tv.math.verdict.v1";

/// Current verifier rule version recorded on every emitted verdict.
pub const TV_MATH_VERIFIER_VERSION_V1: &str = "1.0.0";

/// Authoritative 7-state verification outcome enum (`B04`, §3.2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MathVerdictKind {
    Pass,
    Fail,
    InvalidReference,
    Inconclusive,
    Blocked,
    #[default]
    NotRun,
    NotApplicable,
}

impl MathVerdictKind {
    /// Returns `true` ONLY for [`Self::Pass`]. All other 6 states return `false`.
    #[must_use]
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }

    /// Suggested CLI exit code per §5.2 (`0`=Pass, `1`=Fail, `3`=Blocked/Inconclusive/NotRun,
    /// `4`=InvalidReference, `0` never returned for non-applicable unless explicitly handled).
    #[must_use]
    pub const fn suggested_exit_code(self) -> u8 {
        match self {
            Self::Pass => 0,
            Self::Fail => 1,
            Self::Blocked | Self::Inconclusive | Self::NotRun | Self::NotApplicable => 3,
            Self::InvalidReference => 4,
        }
    }
}

/// Structured input to [`MathGateVerdict::evaluate`] separating evidence completeness from pass/fail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerdictEvaluationInput {
    pub schema_version: String,
    pub spec_id: String,
    pub executed: bool,
    pub applicable: bool,
    pub not_applicable_reason: Option<String>,
    pub blocked_reason: Option<String>,
    pub reference_valid: bool,
    pub reference_invalid_reasons: Vec<String>,
    pub sample_count: usize,
    pub min_required_samples: usize,
    pub missing_evidence_reasons: Vec<String>,
    pub failure_reasons: Vec<String>,
    pub first_divergence: Option<String>,
}

/// Complete, explainable mathematical verification verdict (`B04`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MathGateVerdict {
    pub schema: String,
    pub verifier_version: String,
    pub spec_id: String,
    pub verdict: MathVerdictKind,
    /// Legacy compatibility flag strictly derived from `verdict == MathVerdictKind::Pass`.
    pub passed: bool,
    pub sample_count: usize,
    pub min_required_samples: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incompatible_version_reason: Option<String>,
    #[serde(default)]
    pub missing_evidence_reasons: Vec<String>,
    #[serde(default)]
    pub failure_reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_divergence: Option<String>,
}

impl MathGateVerdict {
    /// Evaluates a complete verdict strictly fail-closed in precedence order:
    /// 1. Incompatible schema major version -> `InvalidReference`
    /// 2. Not applicable (only if explicitly documented) -> `NotApplicable`
    /// 3. Blocked upstream dependency/hardware -> `Blocked`
    /// 4. Not executed -> `NotRun`
    /// 5. Invalid reference or budget -> `InvalidReference`
    /// 6. Missing required evidence or insufficient samples -> `Inconclusive`
    /// 7. Candidate failures -> `Fail`
    /// 8. Complete, valid, zero failures -> `Pass`
    #[must_use]
    pub fn evaluate(input: VerdictEvaluationInput) -> Self {
        let mut missing = input.missing_evidence_reasons;
        let mut failures = input.failure_reasons;

        if input.schema_version != TV_MATH_VERDICT_SCHEMA_V1 {
            return Self::build(
                input.spec_id,
                MathVerdictKind::InvalidReference,
                input.sample_count,
                input.min_required_samples,
                Some(format!(
                    "incompatible schema version '{}' (expected '{}')",
                    input.schema_version, TV_MATH_VERDICT_SCHEMA_V1
                )),
                missing,
                failures,
                input.first_divergence,
            );
        }

        if !input.applicable {
            if let Some(reason) = input.not_applicable_reason.filter(|r| !r.trim().is_empty()) {
                missing.push(format!("not_applicable: {reason}"));
                return Self::build(
                    input.spec_id,
                    MathVerdictKind::NotApplicable,
                    input.sample_count,
                    input.min_required_samples,
                    None,
                    missing,
                    failures,
                    None,
                );
            }
            // Marking not_applicable without a registered boundary reason is disallowed.
            missing
                .push("not_applicable declared without explicit capability boundary".to_string());
            return Self::build(
                input.spec_id,
                MathVerdictKind::Blocked,
                input.sample_count,
                input.min_required_samples,
                None,
                missing,
                failures,
                None,
            );
        }

        if let Some(reason) = input.blocked_reason.filter(|r| !r.trim().is_empty()) {
            missing.push(format!("blocked: {reason}"));
            return Self::build(
                input.spec_id,
                MathVerdictKind::Blocked,
                input.sample_count,
                input.min_required_samples,
                None,
                missing,
                failures,
                input.first_divergence,
            );
        }

        if !input.executed {
            missing.push("verification target has not been executed".to_string());
            return Self::build(
                input.spec_id,
                MathVerdictKind::NotRun,
                input.sample_count,
                input.min_required_samples,
                None,
                missing,
                failures,
                None,
            );
        }

        if !input.reference_valid || !input.reference_invalid_reasons.is_empty() {
            let mut ref_reasons = input.reference_invalid_reasons;
            if ref_reasons.is_empty() {
                ref_reasons.push("reference artifact or budget failed validation".to_string());
            }
            failures.extend(ref_reasons);
            return Self::build(
                input.spec_id,
                MathVerdictKind::InvalidReference,
                input.sample_count,
                input.min_required_samples,
                None,
                missing,
                failures,
                input.first_divergence,
            );
        }

        if input.sample_count < input.min_required_samples {
            missing.push(format!(
                "insufficient samples: observed {} < required {}",
                input.sample_count, input.min_required_samples
            ));
        }
        if !missing.is_empty() {
            return Self::build(
                input.spec_id,
                MathVerdictKind::Inconclusive,
                input.sample_count,
                input.min_required_samples,
                None,
                missing,
                failures,
                input.first_divergence,
            );
        }

        if !failures.is_empty() {
            return Self::build(
                input.spec_id,
                MathVerdictKind::Fail,
                input.sample_count,
                input.min_required_samples,
                None,
                missing,
                failures,
                input.first_divergence,
            );
        }

        Self::build(
            input.spec_id,
            MathVerdictKind::Pass,
            input.sample_count,
            input.min_required_samples,
            None,
            missing,
            failures,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        spec_id: String,
        verdict: MathVerdictKind,
        sample_count: usize,
        min_required_samples: usize,
        incompatible_version_reason: Option<String>,
        missing_evidence_reasons: Vec<String>,
        failure_reasons: Vec<String>,
        first_divergence: Option<String>,
    ) -> Self {
        Self {
            schema: TV_MATH_VERDICT_SCHEMA_V1.to_string(),
            verifier_version: TV_MATH_VERIFIER_VERSION_V1.to_string(),
            spec_id,
            verdict,
            passed: verdict.is_pass(),
            sample_count,
            min_required_samples,
            incompatible_version_reason,
            missing_evidence_reasons,
            failure_reasons,
            first_divergence,
        }
    }

    /// Re-derives the legacy `passed` boolean strictly from `verdict == Pass`.
    #[must_use]
    pub const fn derived_passed(&self) -> bool {
        self.verdict.is_pass()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_base_input() -> VerdictEvaluationInput {
        VerdictEvaluationInput {
            schema_version: TV_MATH_VERDICT_SCHEMA_V1.to_string(),
            spec_id: "D23.decode_round_probe_gate.v1".to_string(),
            executed: true,
            applicable: true,
            not_applicable_reason: None,
            blocked_reason: None,
            reference_valid: true,
            reference_invalid_reasons: Vec::new(),
            sample_count: 16,
            min_required_samples: 8,
            missing_evidence_reasons: Vec::new(),
            failure_reasons: Vec::new(),
            first_divergence: None,
        }
    }

    #[test]
    fn b04_all_seven_verdict_states_and_strict_passed_derivation() {
        // 1. Pass
        let pass = MathGateVerdict::evaluate(valid_base_input());
        assert_eq!(pass.verdict, MathVerdictKind::Pass);
        assert!(pass.passed && pass.derived_passed());

        // 2. Candidate fail -> Fail, never passed
        let mut fail_in = valid_base_input();
        fail_in
            .failure_reasons
            .push("logit drift > budget".to_string());
        fail_in.first_divergence = Some("step=4 logit[2]".to_string());
        let fail = MathGateVerdict::evaluate(fail_in);
        assert_eq!(fail.verdict, MathVerdictKind::Fail);
        assert!(!fail.passed && !fail.derived_passed());

        // 3. Invalid reference -> InvalidReference, never passed
        let mut inv_ref_in = valid_base_input();
        inv_ref_in.reference_valid = false;
        inv_ref_in
            .reference_invalid_reasons
            .push("reference KV contains NaN".to_string());
        let inv_ref = MathGateVerdict::evaluate(inv_ref_in);
        assert_eq!(inv_ref.verdict, MathVerdictKind::InvalidReference);
        assert!(!inv_ref.passed);

        // 4. Insufficient samples -> Inconclusive, never passed
        let mut ins_in = valid_base_input();
        ins_in.sample_count = 3;
        ins_in.min_required_samples = 8;
        let incon = MathGateVerdict::evaluate(ins_in);
        assert_eq!(incon.verdict, MathVerdictKind::Inconclusive);
        assert!(!incon.passed);

        // 5. Blocked upstream -> Blocked, never passed
        let mut blk_in = valid_base_input();
        blk_in.blocked_reason = Some("pre-F01 freeze incomplete".to_string());
        let blk = MathGateVerdict::evaluate(blk_in);
        assert_eq!(blk.verdict, MathVerdictKind::Blocked);
        assert!(!blk.passed);

        // 6. Not run -> NotRun, never passed
        let mut nr_in = valid_base_input();
        nr_in.executed = false;
        let nr = MathGateVerdict::evaluate(nr_in);
        assert_eq!(nr.verdict, MathVerdictKind::NotRun);
        assert!(!nr.passed);

        // 7. Not applicable with boundary -> NotApplicable, never passed
        let mut na_in = valid_base_input();
        na_in.applicable = false;
        na_in.not_applicable_reason = Some("CUDA-only kernel on CPU-only host".to_string());
        let na = MathGateVerdict::evaluate(na_in);
        assert_eq!(na.verdict, MathVerdictKind::NotApplicable);
        assert!(!na.passed);

        // 8. Incompatible major schema version -> InvalidReference with reason preserved
        let mut bad_ver = valid_base_input();
        bad_ver.schema_version = "tv.math.verdict.v2".to_string();
        let bad = MathGateVerdict::evaluate(bad_ver);
        assert_eq!(bad.verdict, MathVerdictKind::InvalidReference);
        assert!(bad.incompatible_version_reason.is_some());
        assert!(!bad.passed);
    }
}
