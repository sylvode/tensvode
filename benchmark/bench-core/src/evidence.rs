//! Strict evidence domain isolation (`U04`) preventing replay/estimated/static/skipped/partial
//! measurements from ever masquerading as verified hardware winners.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// Non-ordered evidence domain classification (`U04`, §10).
///
/// Deliberately does NOT derive `Ord`/`PartialOrd` so callers must match `EvidenceDomain`
/// explicitly rather than comparing enum discriminants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceDomain {
    TraceReplay,
    EstimatedExtrapolation,
    UnitSynthetic,
    HardwareMeasured,
    ProductionAccepted,
}

/// Execution outcome status separating real completion from skipped/blocked hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceExecutionStatus {
    Completed,
    StaticGateOnly,
    DeviceSkipped,
    Blocked,
    Failed,
}

/// Formal result fields separated per spec §9 (`code_complete` != `perf_recommended` != `production_authorized`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopeVerdictFlags {
    pub code_complete: bool,
    pub scope_verified: bool,
    pub quality_passed: bool,
    pub perf_recommended: bool,
    pub production_authorized: bool,
    pub blocked_reason: Option<String>,
}

/// Single candidate evidence envelope audited before any ranking or winner promotion (`U04`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialEvidenceRecord {
    pub candidate_id: String,
    pub domain: EvidenceDomain,
    pub status: EvidenceExecutionStatus,
    pub device_name: String,
    pub is_software_rasterizer: bool,
    pub queue_completions: u64,
    pub executed_layers: usize,
    pub total_model_layers: usize,
    pub extrapolated_from_partial: bool,
    pub quant_receipt_verified: bool,
    pub auto_activate_requested: bool,
    pub explicit_release_authorization: bool,
}

/// Verdict returned by [`validate_evidence_for_winner`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceAuditOutcome {
    pub eligible_as_measured_winner: bool,
    pub normalized_status: EvidenceExecutionStatus,
    pub rejection_reasons: Vec<String>,
}

fn looks_like_simulated_device(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.is_empty()
        || lower.contains("mock")
        || lower.contains("sim")
        || lower.contains("stub")
        || lower.contains("llvmpipe")
        || lower.contains("lavapipe")
        || lower.contains("swiftshader")
        || lower.contains("software")
}

/// Audits whether `record` is legally admissible as a real hardware-measured winner (`U04`).
///
/// Rejects:
/// - `TraceReplay`, `EstimatedExtrapolation`, or `UnitSynthetic` domains
/// - `StaticGateOnly`, `DeviceSkipped` (normalizes to `Blocked`), `Blocked`, or `Failed`
/// - `queue_completions == 0`
/// - partial-layer extrapolation (`extrapolated_from_partial || executed_layers < total_model_layers`)
/// - software/simulated adapter strings or `is_software_rasterizer == true`
/// - `auto_activate_requested && !explicit_release_authorization`
#[must_use]
pub fn validate_evidence_for_winner(record: &TrialEvidenceRecord) -> EvidenceAuditOutcome {
    let mut reasons = Vec::new();
    let normalized_status = match record.status {
        EvidenceExecutionStatus::DeviceSkipped => {
            reasons.push("device skipped (SKIP converted to BLOCKED; never a winner)".to_string());
            EvidenceExecutionStatus::Blocked
        }
        EvidenceExecutionStatus::StaticGateOnly => {
            reasons.push("static gate PASS cannot serve as a measured winner".to_string());
            EvidenceExecutionStatus::StaticGateOnly
        }
        EvidenceExecutionStatus::Blocked => {
            reasons.push("blocked run cannot serve as a measured winner".to_string());
            EvidenceExecutionStatus::Blocked
        }
        EvidenceExecutionStatus::Failed => {
            reasons.push("failed run cannot serve as a measured winner".to_string());
            EvidenceExecutionStatus::Failed
        }
        EvidenceExecutionStatus::Completed => EvidenceExecutionStatus::Completed,
    };

    match record.domain {
        EvidenceDomain::HardwareMeasured | EvidenceDomain::ProductionAccepted => {}
        EvidenceDomain::TraceReplay => {
            reasons.push("trace replay evidence cannot promote a measured winner".to_string());
        }
        EvidenceDomain::EstimatedExtrapolation => {
            reasons.push(
                "estimated/extrapolated evidence cannot promote a measured winner".to_string(),
            );
        }
        EvidenceDomain::UnitSynthetic => {
            reasons.push("unit/synthetic evidence cannot promote a measured winner".to_string());
        }
    }

    if record.queue_completions == 0 {
        reasons.push("queue_completions == 0 (no real execution observed)".to_string());
    }
    if record.total_model_layers == 0 || record.executed_layers < record.total_model_layers {
        reasons.push(format!(
            "partial-layer execution ({}/{}) cannot claim full-model win",
            record.executed_layers, record.total_model_layers
        ));
    }
    if record.extrapolated_from_partial {
        reasons.push("layer-count extrapolation is forbidden for measured winners".to_string());
    }
    if record.is_software_rasterizer || looks_like_simulated_device(&record.device_name) {
        reasons.push(format!(
            "simulated or software device `{}` cannot claim HardwareMeasured",
            record.device_name
        ));
    }
    if record.auto_activate_requested && !record.explicit_release_authorization {
        reasons.push(
            "auto_activate=true forbidden without explicit release authorization".to_string(),
        );
    }

    EvidenceAuditOutcome {
        eligible_as_measured_winner: reasons.is_empty(),
        normalized_status,
        rejection_reasons: reasons,
    }
}

/// Fail-closed gate requiring `record` to be admissible as a measured winner (`U04`).
pub fn require_measured_winner_evidence(record: &TrialEvidenceRecord) -> CoreResult<()> {
    let audit = validate_evidence_for_winner(record);
    if !audit.eligible_as_measured_winner {
        return Err(CoreError::ArtifactVerify(
            "trial evidence rejected by U04 evidence domain isolation gate",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn valid_hw_record() -> TrialEvidenceRecord {
        TrialEvidenceRecord {
            candidate_id: "io8".to_string(),
            domain: EvidenceDomain::HardwareMeasured,
            status: EvidenceExecutionStatus::Completed,
            device_name: "Apple M5 Max".to_string(),
            is_software_rasterizer: false,
            queue_completions: 64,
            executed_layers: 40,
            total_model_layers: 40,
            extrapolated_from_partial: false,
            quant_receipt_verified: true,
            auto_activate_requested: false,
            explicit_release_authorization: false,
        }
    }

    #[test]
    fn u04_rejects_static_pass_skipped_device_partial_extrapolation_and_zero_completions() {
        let ok = valid_hw_record();
        require_measured_winner_evidence(&ok).unwrap();

        // 1. Static gate PASS -> rejected
        let mut static_pass = ok.clone();
        static_pass.status = EvidenceExecutionStatus::StaticGateOnly;
        assert!(require_measured_winner_evidence(&static_pass).is_err());

        // 2. Device skipped -> normalized to Blocked & rejected
        let mut skipped = ok.clone();
        skipped.status = EvidenceExecutionStatus::DeviceSkipped;
        let out_skip = validate_evidence_for_winner(&skipped);
        assert!(!out_skip.eligible_as_measured_winner);
        assert_eq!(out_skip.normalized_status, EvidenceExecutionStatus::Blocked);

        // 3. 8-layer extrapolation of 40-layer model -> rejected
        let mut partial = ok.clone();
        partial.executed_layers = 8;
        partial.extrapolated_from_partial = true;
        assert!(require_measured_winner_evidence(&partial).is_err());

        // 4. Zero queue completions -> rejected
        let mut zero_q = ok.clone();
        zero_q.queue_completions = 0;
        assert!(require_measured_winner_evidence(&zero_q).is_err());

        // 5. TraceReplay / EstimatedExtrapolation / UnitSynthetic -> rejected
        for dom in [
            EvidenceDomain::TraceReplay,
            EvidenceDomain::EstimatedExtrapolation,
            EvidenceDomain::UnitSynthetic,
        ] {
            let mut r = ok.clone();
            r.domain = dom;
            assert!(require_measured_winner_evidence(&r).is_err());
        }

        // 6. Auto-activate without explicit release authorization -> rejected
        let mut auto_act = ok;
        auto_act.auto_activate_requested = true;
        assert!(require_measured_winner_evidence(&auto_act).is_err());
    }
}
