//! `quant/v1` verification receipt model and anti-simulation / privacy / quality validation
//! (`Q46`, `Q64`, `Q80`).

pub use crate::release_index::{
    EVIDENCE_AUDIT_BUNDLE_DOMAIN, EvidenceAuditBundle, EvidenceOrigin, F12_RELEASE_INDEX_DOMAIN,
    F12_RELEASE_INDEX_SCHEMA, F12IndexEntry, F12MatrixKey, F12ReleaseIndex, LicenseAttribution,
    RollbackAnchor,
};

use crate::bootstrap::{PROD_GATE_MAX_CODE_EXEC_DROP_PP, PROD_GATE_MAX_DELTA_NLL_CI95_UB};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};
use tensvode_quant_lowering::is_simulated_adapter_string;

/// Canonical schema version string for `quant/v1` verification receipts.
pub const QUANT_VERIFY_RECEIPT_SCHEMA: &str = "quant/v1";

/// Strict separation of production release candidates vs research-only artifacts (`DS.6`, `Q79`, `Q80`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseScope {
    Production,
    Research,
    StaticGate,
}

impl ReleaseScope {
    /// Canonical lowercase wire string (`"production"`, `"research"`, `"static_gate"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::Research => "research",
            Self::StaticGate => "static_gate",
        }
    }

    /// Canonical 1-byte discriminant for `TVQ1:` digest computation.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Production => 0,
            Self::Research => 1,
            Self::StaticGate => 2,
        }
    }
}

/// The eight `quant/v1` verification DAG nodes (`V01`–`V08`, §12.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VerifyNode {
    V01,
    V02,
    V03,
    V04,
    V05,
    V06,
    V07,
    V08,
}

impl VerifyNode {
    /// Canonical 1-byte discriminant.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::V01 => 1,
            Self::V02 => 2,
            Self::V03 => 3,
            Self::V04 => 4,
            Self::V05 => 5,
            Self::V06 => 6,
            Self::V07 => 7,
            Self::V08 => 8,
        }
    }

    /// Returns `true` for nodes that strictly mandate `hardware_measured` execution to `PASS`.
    #[must_use]
    pub const fn requires_hardware_measured_for_pass(self) -> bool {
        matches!(self, Self::V04 | Self::V08)
    }
}

/// Execution verdict recorded in a `quant/v1` receipt (`PASS`, `FAIL`, `BLOCKED`, `NOT_RUN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ReceiptStatus {
    Pass,
    Fail,
    Blocked,
    NotRun,
}

impl ReceiptStatus {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Pass => 0,
            Self::Fail => 1,
            Self::Blocked => 2,
            Self::NotRun => 3,
        }
    }
}

/// Measurement fidelity class matching `quant-verify-receipt.v1.schema.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EvidenceLevel {
    #[serde(rename = "hardware_measured")]
    HardwareMeasured,
    #[serde(rename = "SIMULATED")]
    Simulated,
    #[serde(rename = "static_only")]
    StaticOnly,
}

impl EvidenceLevel {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::HardwareMeasured => 0,
            Self::Simulated => 1,
            Self::StaticOnly => 2,
        }
    }
}

/// Four DeepSeek-V4.1 residency modes (`DS.5`, `DS06`, `Q80`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ResidencyMode {
    A,
    B,
    C,
    D,
}

impl ResidencyMode {
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::A => 0,
            Self::B => 1,
            Self::C => 2,
            Self::D => 3,
        }
    }
}

/// Target hardware metadata embedded in a [`QuantVerifyReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptHardware {
    pub target_id: String,
    pub backend: String,
    pub arch_tag: String,
    pub device_name: String,
    pub queue_completions: u64,
    pub is_software_rasterizer: bool,
    pub memory_ceiling_bytes: u64,
}

/// Test discovery integrity summary (`Q46`, `unique_match_all_eq_1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptDiscovery {
    pub profile: String,
    pub expected_cases: u64,
    pub discovered_cases: u64,
    pub unique_match_all_eq_1: bool,
    pub ignored_count: u64,
}

/// Individual test-case outcome recorded inside a [`QuantVerifyReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseOutcome {
    pub case_id: String,
    pub work_order: String,
    pub ds_case: Option<String>,
    pub acceptance_kind: String,
    pub status: ReceiptStatus,
    pub expected_exit_code: Option<u8>,
    pub observed_exit_code: Option<u8>,
    pub elapsed_ms: u64,
    pub failure_reason: Option<String>,
}

/// Per-domain quality snapshot stored inside [`ReceiptQualityMetrics`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainReceiptMetric {
    pub kl_fp64: f64,
    pub top1_acc: f64,
    pub ppl: f64,
}

/// Quality & statistical summary attached to a [`QuantVerifyReceipt`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptQualityMetrics {
    pub kl_fp64: Option<f64>,
    pub rev_kl_fp64: Option<f64>,
    pub top1_acc: Option<f64>,
    pub top5_acc: Option<f64>,
    pub delta_nll: Option<f64>,
    pub delta_nll_ci95_ub: Option<f64>,
    pub ppl_total: Option<f64>,
    pub code_exec_pass_rate: Option<f64>,
    pub code_exec_drop_pp: Option<f64>,
    pub bootstrap_resamples: Option<u64>,
    pub domain_breakdown: BTreeMap<String, DomainReceiptMetric>,
}

/// Memory prediction vs measured peak ledger inside a [`QuantVerifyReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptMemoryLedger {
    pub predicted_peak_bytes: u64,
    pub measured_peak_bytes: u64,
    pub reserve_bytes: u64,
    pub ceiling_bytes: u64,
    pub within_tolerance: bool,
}

/// Closed I/O & bad-page-blocking ledger inside a [`QuantVerifyReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptIoLedger {
    pub residency_mode: ResidencyMode,
    pub engram_page_bytes: u64,
    pub prefetched: u64,
    pub consumed: u64,
    pub wasted: u64,
    pub outstanding: u64,
    pub bad_pages_blocked: u64,
    pub bad_data_entered_kernel: u64,
}

/// Read-only `quant/v1` verification receipt matching `quant-verify-receipt.v1.schema.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantVerifyReceipt {
    pub schema: String,
    pub receipt_id: String,
    pub candidate_sha256: Digest,
    pub candidate_git_sha: Option<String>,
    pub node: VerifyNode,
    pub ds_cases: Vec<String>,
    pub ablation_cases: Vec<String>,
    pub status: ReceiptStatus,
    pub evidence_level: EvidenceLevel,
    pub model_family: String,
    pub profile: Option<String>,
    pub release_scope: Option<ReleaseScope>,
    pub package_root_digest: Option<Digest>,
    pub binding_id: Option<Digest>,
    pub plan_id: Option<Digest>,
    pub hardware: ReceiptHardware,
    pub discovery: Option<ReceiptDiscovery>,
    pub cases: Vec<CaseOutcome>,
    pub quality_metrics: Option<ReceiptQualityMetrics>,
    pub memory_ledger: Option<ReceiptMemoryLedger>,
    pub io_ledger: Option<ReceiptIoLedger>,
    pub blocked_reason: Option<String>,
    pub generated_at_unix: u64,
}

impl QuantVerifyReceipt {
    /// Validates anti-simulation rules, host-path hygiene, closed accounting, and production gates.
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != QUANT_VERIFY_RECEIPT_SCHEMA {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "QuantVerifyReceipt::validate",
                format!(
                    "expected receipt schema `{QUANT_VERIFY_RECEIPT_SCHEMA}`, got `{}`",
                    self.schema
                ),
            ));
        }
        if self.candidate_sha256 == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantVerifyReceipt::validate",
                "candidate_sha256 must be non-zero",
            ));
        }

        validate_non_empty_id("receipt_id", &self.receipt_id)?;
        validate_no_host_path("receipt_id", &self.receipt_id)?;
        validate_non_empty_id("model_family", &self.model_family)?;
        validate_no_host_path("model_family", &self.model_family)?;
        validate_non_empty_id("hardware.target_id", &self.hardware.target_id)?;
        validate_no_host_path("hardware.target_id", &self.hardware.target_id)?;
        validate_non_empty_id("hardware.backend", &self.hardware.backend)?;
        validate_no_host_path("hardware.backend", &self.hardware.backend)?;
        validate_non_empty_id("hardware.arch_tag", &self.hardware.arch_tag)?;
        validate_no_host_path("hardware.arch_tag", &self.hardware.arch_tag)?;
        validate_non_empty_id("hardware.device_name", &self.hardware.device_name)?;
        validate_no_host_path("hardware.device_name", &self.hardware.device_name)?;

        if let Some(ref reason) = self.blocked_reason {
            validate_no_host_path("blocked_reason", reason)?;
        }
        if let Some(ref prof) = self.profile {
            validate_non_empty_id("profile", prof)?;
            validate_no_host_path("profile", prof)?;
        }
        if let Some(ref git_sha) = self.candidate_git_sha {
            validate_no_host_path("candidate_git_sha", git_sha)?;
            if git_sha.len() != 40
                || !git_sha
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QuantVerifyReceipt::validate",
                    format!("candidate_git_sha `{git_sha}` must be 40 lowercase hex chars"),
                ));
            }
        }
        for c in &self.cases {
            validate_non_empty_id("case.case_id", &c.case_id)?;
            validate_no_host_path("case.case_id", &c.case_id)?;
            validate_non_empty_id("case.work_order", &c.work_order)?;
            validate_no_host_path("case.work_order", &c.work_order)?;
            if let Some(ref reason) = c.failure_reason {
                validate_no_host_path("case.failure_reason", reason)?;
            }
        }

        // Anti-simulation rules (Q46, Q64 -> KernelUnsupported exit 60).
        if self.evidence_level == EvidenceLevel::Simulated && self.status == ReceiptStatus::Pass {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantVerifyReceipt::validate",
                format!(
                    "receipt `{}` has evidence_level=SIMULATED and cannot be marked PASS",
                    self.receipt_id
                ),
            ));
        }
        let simulated_hw = self.hardware.is_software_rasterizer
            || is_simulated_adapter_string(&self.hardware.device_name)
            || is_simulated_adapter_string(&self.hardware.arch_tag)
            || is_simulated_adapter_string(&self.hardware.target_id);
        if simulated_hw
            && (self.evidence_level == EvidenceLevel::HardwareMeasured
                || self.status == ReceiptStatus::Pass)
        {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantVerifyReceipt::validate",
                format!(
                    "receipt `{}` uses simulated/software rasterizer `{}` and cannot claim hardware_measured or PASS",
                    self.receipt_id, self.hardware.device_name
                ),
            ));
        }
        if self.node.requires_hardware_measured_for_pass()
            && self.status == ReceiptStatus::Pass
            && (self.evidence_level != EvidenceLevel::HardwareMeasured
                || self.hardware.is_software_rasterizer
                || self.hardware.queue_completions == 0)
        {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantVerifyReceipt::validate",
                format!(
                    "node {:?} PASS requires evidence_level=hardware_measured, !is_software_rasterizer, and queue_completions >= 1",
                    self.node
                ),
            ));
        }

        if self.status == ReceiptStatus::Blocked {
            match self.blocked_reason.as_deref() {
                Some(r) if !r.trim().is_empty() => {}
                _ => {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "QuantVerifyReceipt::validate",
                        format!(
                            "BLOCKED receipt `{}` requires non-empty blocked_reason",
                            self.receipt_id
                        ),
                    ));
                }
            }
        }

        if let Some(ref disc) = self.discovery
            && self.status == ReceiptStatus::Pass
            && (disc.profile != QUANT_VERIFY_RECEIPT_SCHEMA
                || !disc.unique_match_all_eq_1
                || disc.discovered_cases != disc.expected_cases
                || disc.ignored_count > 0)
        {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "QuantVerifyReceipt::validate",
                format!(
                    "receipt `{}` failed discovery integrity gate (expected={}, discovered={}, unique={}, ignored={})",
                    self.receipt_id,
                    disc.expected_cases,
                    disc.discovered_cases,
                    disc.unique_match_all_eq_1,
                    disc.ignored_count
                ),
            ));
        }

        if let Some(ref io) = self.io_ledger {
            let sum = io
                .consumed
                .saturating_add(io.wasted)
                .saturating_add(io.outstanding);
            if io.prefetched != sum {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "QuantVerifyReceipt::validate",
                    format!(
                        "receipt `{}` has open io_ledger: prefetched ({}) != consumed+wasted+outstanding ({sum})",
                        self.receipt_id, io.prefetched
                    ),
                ));
            }
            if io.bad_data_entered_kernel != 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "QuantVerifyReceipt::validate",
                    format!(
                        "receipt `{}` reported bad_data_entered_kernel = {} (must be 0)",
                        self.receipt_id, io.bad_data_entered_kernel
                    ),
                ));
            }
        }

        if self.release_scope == Some(ReleaseScope::Production)
            && self.status == ReceiptStatus::Pass
            && let Some(ref qm) = self.quality_metrics
        {
            let nll_bad = qm
                .delta_nll_ci95_ub
                .is_some_and(|v| v > PROD_GATE_MAX_DELTA_NLL_CI95_UB)
                || qm
                    .delta_nll
                    .is_some_and(|v| v > PROD_GATE_MAX_DELTA_NLL_CI95_UB);
            let code_bad = qm
                .code_exec_drop_pp
                .is_some_and(|v| v > PROD_GATE_MAX_CODE_EXEC_DROP_PP);
            if nll_bad || code_bad {
                return Err(CoreError::quant(
                    QuantErrorCode::LossyNotAuthorized,
                    "QuantVerifyReceipt::validate",
                    format!(
                        "receipt `{}` cannot authorize production release when quality gate is violated",
                        self.receipt_id
                    ),
                ));
            }
        }

        Ok(())
    }

    pub(crate) fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.schema);
        enc.write_str(&self.receipt_id);
        enc.write_digest(&self.candidate_sha256);
        enc.write_u8(self.node.tag());
        enc.write_u8(self.status.tag());
        enc.write_u8(self.evidence_level.tag());
        enc.write_str(&self.model_family);
        enc.write_str(&self.hardware.target_id);
        enc.write_u64(self.hardware.queue_completions);
        enc.write_u64(self.cases.len() as u64);
    }
}
