//! Unified Typed DIY Action Layer (`A3.10`, Spec §6.3, §11.1, §11.2).
//!
//! SDK, CLI (`tv component` / `tv compose`), and HTTP (`/v1/components/plans`, `/v1/jobs`)
//! share these exact types, preflight planner, semantic digest computation, cost/size preview,
//! rollback scope, `ArtifactReadiness` execution gating, and structured error locators.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_engine_builder::{
    ArtifactInspectionReport, ArtifactReadiness, StrictArtifactBinder, inspect_artifact_strict,
};
use tensvode_model_ir::{BackendTarget, sha256_hex};

/// Schema identifier for canonical DIY action plans and receipts.
pub const TV_DIY_ACTION_SCHEMA_V1: &str = "tv-diy-action/v1";

/// Research-layer domain error codes defined in Spec §11.2 (distinct from TV exit codes 10..=23).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResearchErrorCode {
    MapNotBijective,
    ParentDependency,
    HoldoutExposed,
    ReceiptIncomplete,
    LeaseExpired,
    ProviderUnknown,
    SelfReview,
    PowerRevoked,
    ArtifactRevoked,
}

impl ResearchErrorCode {
    #[must_use]
    pub const fn code_str(self) -> &'static str {
        match self {
            Self::MapNotBijective => "MAP_NOT_BIJECTIVE",
            Self::ParentDependency => "PARENT_DEPENDENCY",
            Self::HoldoutExposed => "HOLDOUT_EXPOSED",
            Self::ReceiptIncomplete => "RECEIPT_INCOMPLETE",
            Self::LeaseExpired => "LEASE_EXPIRED",
            Self::ProviderUnknown => "PROVIDER_UNKNOWN",
            Self::SelfReview => "SELF_REVIEW",
            Self::PowerRevoked => "POWER_REVOKED",
            Self::ArtifactRevoked => "ARTIFACT_REVOKED",
        }
    }

    /// Stable CLI exit codes `30..=38`, never colliding with `ComposeErrorCode` (`10..=23`).
    #[must_use]
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::MapNotBijective => 30,
            Self::ParentDependency => 31,
            Self::HoldoutExposed => 32,
            Self::ReceiptIncomplete => 33,
            Self::LeaseExpired => 34,
            Self::ProviderUnknown => 35,
            Self::SelfReview => 36,
            Self::PowerRevoked => 37,
            Self::ArtifactRevoked => 38,
        }
    }

    #[must_use]
    pub const fn http_status(self) -> u16 {
        match self {
            Self::MapNotBijective | Self::ParentDependency | Self::ReceiptIncomplete => 422,
            Self::HoldoutExposed | Self::SelfReview | Self::PowerRevoked => 403,
            Self::LeaseExpired | Self::ArtifactRevoked => 409,
            Self::ProviderUnknown => 503,
        }
    }

    #[must_use]
    pub const fn retryable(self) -> bool {
        matches!(self, Self::ProviderUnknown)
    }
}

/// Unified typed error code across TV core (`10..=23`), research layer (`30..=38`),
/// readiness gating (`40`), and invalid request parameters (`2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiyErrorCode {
    Compose(ComposeErrorCode),
    Research(ResearchErrorCode),
    ReadinessBlocked,
    InvalidRequest,
}

impl DiyErrorCode {
    #[must_use]
    pub const fn code_str(self) -> &'static str {
        match self {
            Self::Compose(c) => c.code_str(),
            Self::Research(r) => r.code_str(),
            Self::ReadinessBlocked => "E_ARTIFACT_READINESS_BLOCKED",
            Self::InvalidRequest => "E_INVALID_REQUEST",
        }
    }

    #[must_use]
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::Compose(c) => c.exit_code(),
            Self::Research(r) => r.exit_code(),
            Self::ReadinessBlocked => 40,
            Self::InvalidRequest => 2,
        }
    }

    #[must_use]
    pub const fn http_status(self) -> u16 {
        match self {
            Self::Compose(ComposeErrorCode::StaleSnapshot | ComposeErrorCode::EnvUnpinned) => 409,
            Self::Compose(ComposeErrorCode::BudgetExceeded) => 429,
            Self::Compose(_) => 422,
            Self::Research(r) => r.http_status(),
            Self::ReadinessBlocked => 422,
            Self::InvalidRequest => 400,
        }
    }

    #[must_use]
    pub const fn retryable(self) -> bool {
        match self {
            Self::Compose(ComposeErrorCode::BudgetExceeded) => true,
            Self::Compose(_) | Self::ReadinessBlocked | Self::InvalidRequest => false,
            Self::Research(r) => r.retryable(),
        }
    }
}

/// Spec §11.2 structured error body shared by SDK, CLI, and HTTP responses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiyActionError {
    pub code: DiyErrorCode,
    pub reason: String,
    pub field_path: String,
    pub expected: String,
    pub actual: String,
    pub retryable: bool,
    pub request_id: String,
    pub evidence_ref: Option<String>,
}

impl DiyActionError {
    #[must_use]
    pub fn new(
        code: DiyErrorCode,
        reason: impl Into<String>,
        field_path: impl Into<String>,
        expected: impl Into<String>,
        actual: impl Into<String>,
        request_id: impl Into<String>,
        evidence_ref: Option<String>,
    ) -> Self {
        Self {
            code,
            reason: reason.into(),
            field_path: field_path.into(),
            expected: expected.into(),
            actual: actual.into(),
            retryable: code.retryable(),
            request_id: request_id.into(),
            evidence_ref,
        }
    }

    /// Maps any lower-level [`CoreError`] into a canonical [`DiyActionError`].
    #[must_use]
    pub fn from_core_error(err: &CoreError, request_id: impl Into<String>) -> Self {
        let req_id = request_id.into();
        match err {
            CoreError::Compose(diag) => {
                let mut field = String::new();
                if let Some(ref nr) = diag.node_or_region {
                    field.push_str(nr);
                }
                if let Some(ref ps) = diag.port_or_state {
                    if !field.is_empty() {
                        field.push('.');
                    }
                    field.push_str(ps);
                }
                if field.is_empty() {
                    field.push_str("graph");
                }
                Self::new(
                    DiyErrorCode::Compose(diag.code),
                    diag.fix_hint,
                    field,
                    diag.expected.clone(),
                    diag.actual.clone(),
                    req_id,
                    if diag.graph_digest.is_empty() {
                        None
                    } else {
                        Some(diag.graph_digest.clone())
                    },
                )
            }
            CoreError::ResourceExhausted(msg) => Self::new(
                DiyErrorCode::Compose(ComposeErrorCode::BudgetExceeded),
                *msg,
                "budget",
                "within configured memory/time limits",
                *msg,
                req_id,
                None,
            ),
            CoreError::ArtifactVerify(msg) | CoreError::ArtifactCorrupted(msg) => Self::new(
                DiyErrorCode::Compose(ComposeErrorCode::WeightDigest),
                *msg,
                "artifact",
                "verified intact artifact",
                *msg,
                req_id,
                None,
            ),
            CoreError::Unsupported(msg) => Self::new(
                DiyErrorCode::Compose(ComposeErrorCode::BackendCap),
                *msg,
                "capability",
                "supported backend/family capability",
                *msg,
                req_id,
                None,
            ),
            other => Self::new(
                DiyErrorCode::InvalidRequest,
                other.to_string(),
                "request",
                "valid action input",
                other.to_string(),
                req_id,
                None,
            ),
        }
    }

    /// Converts this error into a [`CoreError`] preserving TV `ComposeErrorCode` exit codes `10..=23`.
    #[must_use]
    pub fn to_core_error(&self) -> CoreError {
        match self.code {
            DiyErrorCode::Compose(code) => CoreError::compose(ComposeDiagnostic::new(
                code,
                self.evidence_ref.as_deref().unwrap_or(""),
                Some(self.field_path.clone()),
                None,
                self.expected.clone(),
                self.actual.clone(),
                "resolve DIY action diagnostic before retrying",
            )),
            DiyErrorCode::Research(ResearchErrorCode::MapNotBijective) => {
                CoreError::InvalidLayout("MAP_NOT_BIJECTIVE: expert retain map is not bijective")
            }
            DiyErrorCode::Research(ResearchErrorCode::ParentDependency) => {
                CoreError::ArtifactVerify(
                    "PARENT_DEPENDENCY: standalone component depends on parent",
                )
            }
            DiyErrorCode::Research(ResearchErrorCode::HoldoutExposed) => {
                CoreError::ArtifactVerify("HOLDOUT_EXPOSED: sealed/holdout data domain blocked")
            }
            DiyErrorCode::Research(ResearchErrorCode::ReceiptIncomplete) => {
                CoreError::ArtifactVerify("RECEIPT_INCOMPLETE: missing required receipt fields")
            }
            DiyErrorCode::Research(ResearchErrorCode::LeaseExpired) => {
                CoreError::Config("LEASE_EXPIRED: worker lease expired")
            }
            DiyErrorCode::Research(ResearchErrorCode::ProviderUnknown) => {
                CoreError::Unsupported("PROVIDER_UNKNOWN: execution provider state unknown")
            }
            DiyErrorCode::Research(ResearchErrorCode::SelfReview) => CoreError::ArtifactVerify(
                "SELF_REVIEW: reviewer must differ from runner and proposer",
            ),
            DiyErrorCode::Research(ResearchErrorCode::PowerRevoked) => {
                CoreError::ArtifactVerify("POWER_REVOKED: authorization grant revoked")
            }
            DiyErrorCode::Research(ResearchErrorCode::ArtifactRevoked) => {
                CoreError::ArtifactVerify("ARTIFACT_REVOKED: artifact digest has been revoked")
            }
            DiyErrorCode::ReadinessBlocked => CoreError::Config(
                "E_ARTIFACT_READINESS_BLOCKED: MetadataOnly or unbound ops cannot execute",
            ),
            DiyErrorCode::InvalidRequest => {
                CoreError::Config("E_INVALID_REQUEST: invalid DIY request")
            }
        }
    }

    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        self.code.exit_code()
    }

    #[must_use]
    pub const fn http_status(&self) -> u16 {
        self.code.http_status()
    }

    /// Canonical sorted-key JSON matching Spec §11.2 (`code, reason, field_path, expected, actual,
    /// retryable, request_id, evidence_ref`).
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(256);
        out.push('{');
        out.push_str("\"actual\":");
        push_json_str(&mut out, &self.actual);
        out.push_str(",\"code\":");
        push_json_str(&mut out, self.code.code_str());
        out.push_str(",\"evidence_ref\":");
        match &self.evidence_ref {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"exit_code\":{}", self.exit_code());
        out.push_str(",\"expected\":");
        push_json_str(&mut out, &self.expected);
        out.push_str(",\"field_path\":");
        push_json_str(&mut out, &self.field_path);
        let _ = write!(out, ",\"http_status\":{}", self.http_status());
        out.push_str(",\"reason\":");
        push_json_str(&mut out, &self.reason);
        out.push_str(",\"request_id\":");
        push_json_str(&mut out, &self.request_id);
        let _ = write!(out, ",\"retryable\":{}", self.retryable);
        out.push('}');
        out
    }
}

/// Typed operation discriminator shared across SDK, CLI (`tv component` / `tv compose`), and HTTP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiyActionKind {
    Inspect,
    Profile {
        split_path: String,
        domains: Vec<String>,
    },
    Select {
        e_original: usize,
        target_experts: usize,
        top_k: usize,
        protected_ids: Vec<usize>,
        seed: u64,
    },
    Extract {
        cut_id: String,
        target_layers: Vec<usize>,
        standalone: bool,
    },
    Materialize {
        output_format: String,
        include_inverse: bool,
    },
    ApplyEdits {
        edit_ops: Vec<String>,
    },
    UndoEdits {
        inverse_digest: String,
    },
    VerifyBundle {
        isolate_parent: bool,
    },
    Compare {
        reference_path: String,
        candidate_path: String,
        fixture_mode: bool,
    },
}

impl DiyActionKind {
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Inspect => "inspect",
            Self::Profile { .. } => "component.profile",
            Self::Select { .. } => "component.select",
            Self::Extract { .. } => "component.extract",
            Self::Materialize { .. } => "component.materialize",
            Self::ApplyEdits { .. } => "compose.apply",
            Self::UndoEdits { .. } => "compose.undo",
            Self::VerifyBundle { .. } => "compose.verify",
            Self::Compare { .. } => "compose.compare",
        }
    }

    #[must_use]
    pub const fn requires_executable_artifact(&self) -> bool {
        !matches!(self, Self::Inspect | Self::Select { .. })
    }

    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(192);
        out.push('{');
        match self {
            Self::Inspect => {
                out.push_str("\"kind\":\"inspect\"");
            }
            Self::Profile {
                split_path,
                domains,
            } => {
                let mut sorted_domains = domains.clone();
                sorted_domains.sort();
                out.push_str("\"domains\":");
                push_str_array(&mut out, &sorted_domains);
                out.push_str(",\"kind\":\"component.profile\",\"split_path\":");
                push_json_str(&mut out, split_path);
            }
            Self::Select {
                e_original,
                target_experts,
                top_k,
                protected_ids,
                seed,
            } => {
                let mut sorted_prot = protected_ids.clone();
                sorted_prot.sort_unstable();
                let _ = write!(
                    out,
                    "\"e_original\":{e_original},\"kind\":\"component.select\",\"protected_ids\":"
                );
                push_usize_array(&mut out, &sorted_prot);
                let _ = write!(
                    out,
                    ",\"seed\":{seed},\"target_experts\":{target_experts},\"top_k\":{top_k}"
                );
            }
            Self::Extract {
                cut_id,
                target_layers,
                standalone,
            } => {
                let mut sorted_layers = target_layers.clone();
                sorted_layers.sort_unstable();
                out.push_str("\"cut_id\":");
                push_json_str(&mut out, cut_id);
                let _ = write!(
                    out,
                    ",\"kind\":\"component.extract\",\"standalone\":{standalone},\"target_layers\":"
                );
                push_usize_array(&mut out, &sorted_layers);
            }
            Self::Materialize {
                output_format,
                include_inverse,
            } => {
                let _ = write!(
                    out,
                    "\"include_inverse\":{include_inverse},\"kind\":\"component.materialize\",\"output_format\":"
                );
                push_json_str(&mut out, output_format);
            }
            Self::ApplyEdits { edit_ops } => {
                out.push_str("\"edit_ops\":");
                push_str_array(&mut out, edit_ops);
                out.push_str(",\"kind\":\"compose.apply\"");
            }
            Self::UndoEdits { inverse_digest } => {
                out.push_str("\"inverse_digest\":");
                push_json_str(&mut out, inverse_digest);
                out.push_str(",\"kind\":\"compose.undo\"");
            }
            Self::VerifyBundle { isolate_parent } => {
                let _ = write!(
                    out,
                    "\"isolate_parent\":{isolate_parent},\"kind\":\"compose.verify\""
                );
            }
            Self::Compare {
                reference_path,
                candidate_path,
                fixture_mode,
            } => {
                out.push_str("\"candidate_path\":");
                push_json_str(&mut out, candidate_path);
                let _ = write!(
                    out,
                    ",\"fixture_mode\":{fixture_mode},\"kind\":\"compose.compare\",\"reference_path\":"
                );
                push_json_str(&mut out, reference_path);
            }
        }
        out.push('}');
        out
    }
}

/// Canonical typed request shared by SDK, CLI, and HTTP `/v1/components/plans`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiyActionRequest {
    pub request_id: String,
    pub actor: String,
    pub tenant: String,
    pub parent_path: String,
    pub parent_digest: String,
    pub readiness: ArtifactReadiness,
    pub unbound_ops: Vec<String>,
    pub missing_artifacts: Vec<String>,
    pub parent_bytes: u64,
    pub device_target: BackendTarget,
    pub data_domain: String,
    pub cost_cap_millis: u64,
    pub expected_generation: Option<u64>,
    pub kind: DiyActionKind,
}

impl DiyActionRequest {
    /// Builds a [`DiyActionRequest`] directly from a strict [`ArtifactInspectionReport`].
    #[must_use]
    pub fn from_inspection(
        report: &ArtifactInspectionReport,
        request_id: impl Into<String>,
        actor: impl Into<String>,
        tenant: impl Into<String>,
        device_target: BackendTarget,
        data_domain: impl Into<String>,
        kind: DiyActionKind,
    ) -> Self {
        let total_bytes: u64 = report.shards.iter().map(|s| s.byte_len).sum();
        Self {
            request_id: request_id.into(),
            actor: actor.into(),
            tenant: tenant.into(),
            parent_path: report.root_path.to_string_lossy().into_owned(),
            parent_digest: report.aggregate_content_sha256.clone(),
            readiness: report.readiness,
            unbound_ops: Vec::new(),
            missing_artifacts: report.missing_reasons.clone(),
            parent_bytes: total_bytes,
            device_target,
            data_domain: data_domain.into(),
            cost_cap_millis: 0,
            expected_generation: None,
            kind,
        }
    }

    /// Canonical entry-point-independent semantic JSON payload hashed into `semantic_digest`.
    /// Deliberately excludes transport metadata (`request_id`, `actor`) so SDK, CLI, and HTTP
    /// invocations with identical semantic configuration produce the EXACT same `semantic_digest`.
    #[must_use]
    pub fn canonical_semantic_payload(&self) -> String {
        let mut unbound = self.unbound_ops.clone();
        unbound.sort();
        let mut missing = self.missing_artifacts.clone();
        missing.sort();
        let mut out = String::with_capacity(384);
        out.push('{');
        out.push_str("\"action\":");
        out.push_str(&self.kind.to_canonical_json());
        let _ = write!(out, ",\"cost_cap_millis\":{}", self.cost_cap_millis);
        out.push_str(",\"data_domain\":");
        push_json_str(&mut out, &self.data_domain);
        out.push_str(",\"device_target\":");
        push_json_str(&mut out, &self.device_target.label());
        out.push_str(",\"expected_generation\":");
        match self.expected_generation {
            Some(g) => {
                let _ = write!(out, "{g}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"missing_artifacts\":");
        push_str_array(&mut out, &missing);
        let _ = write!(out, ",\"parent_bytes\":{}", self.parent_bytes);
        out.push_str(",\"parent_digest\":");
        push_json_str(&mut out, &self.parent_digest);
        out.push_str(",\"readiness\":");
        push_json_str(&mut out, self.readiness.as_str());
        out.push_str(",\"schema\":");
        push_json_str(&mut out, TV_DIY_ACTION_SCHEMA_V1);
        out.push_str(",\"tenant\":");
        push_json_str(&mut out, &self.tenant);
        out.push_str(",\"unbound_ops\":");
        push_str_array(&mut out, &unbound);
        out.push('}');
        out
    }

    /// Deterministic SHA-256 semantic digest shared identically across SDK, CLI, and HTTP.
    #[must_use]
    pub fn semantic_digest(&self) -> String {
        sha256_hex(self.canonical_semantic_payload().as_bytes())
    }
}

/// Read-only preview returned BEFORE execution (`Spec §11.1`, `A3.10`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiyActionPreview {
    pub can_execute: bool,
    pub readiness: ArtifactReadiness,
    pub semantic_digest: String,
    pub data_domain: String,
    pub affected_nodes: Vec<String>,
    pub estimated_peak_bytes: u64,
    pub estimated_output_bytes: u64,
    pub inverse_patch_bytes: u64,
    pub possible_distortion: String,
    pub rollback_scope: String,
    pub cost_cap_millis: u64,
    pub missing_artifacts: Vec<String>,
    pub unbound_ops: Vec<String>,
    pub blocking_diagnostics: Vec<DiyActionError>,
}

impl DiyActionPreview {
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push('{');
        out.push_str("\"affected_nodes\":");
        push_str_array(&mut out, &self.affected_nodes);
        out.push_str(",\"blocking_diagnostics\":[");
        for (i, d) in self.blocking_diagnostics.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&d.to_canonical_json());
        }
        let _ = write!(
            out,
            "],\"can_execute\":{},\"cost_cap_millis\":{},\"data_domain\":",
            self.can_execute, self.cost_cap_millis
        );
        push_json_str(&mut out, &self.data_domain);
        let _ = write!(
            out,
            ",\"estimated_output_bytes\":{},\"estimated_peak_bytes\":{},\"inverse_patch_bytes\":{},\"missing_artifacts\":",
            self.estimated_output_bytes, self.estimated_peak_bytes, self.inverse_patch_bytes
        );
        push_str_array(&mut out, &self.missing_artifacts);
        out.push_str(",\"possible_distortion\":");
        push_json_str(&mut out, &self.possible_distortion);
        out.push_str(",\"readiness\":");
        push_json_str(&mut out, self.readiness.as_str());
        out.push_str(",\"rollback_scope\":");
        push_json_str(&mut out, &self.rollback_scope);
        out.push_str(",\"semantic_digest\":");
        push_json_str(&mut out, &self.semantic_digest);
        out.push_str(",\"unbound_ops\":");
        push_str_array(&mut out, &self.unbound_ops);
        out.push('}');
        out
    }
}

/// Compiled, previewed, immutable DIY action plan (`inspect -> plan -> validate -> submit`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiyActionPlan {
    pub schema: String,
    pub plan_id: String,
    pub plan_revision: u64,
    pub semantic_digest: String,
    pub request: DiyActionRequest,
    pub preview: DiyActionPreview,
}

impl DiyActionPlan {
    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(768);
        out.push('{');
        out.push_str("\"action\":");
        push_json_str(&mut out, self.request.kind.name());
        out.push_str(",\"plan_id\":");
        push_json_str(&mut out, &self.plan_id);
        let _ = write!(
            out,
            ",\"plan_revision\":{},\"preview\":",
            self.plan_revision
        );
        out.push_str(&self.preview.to_canonical_json());
        out.push_str(",\"schema\":");
        push_json_str(&mut out, &self.schema);
        out.push_str(",\"semantic_digest\":");
        push_json_str(&mut out, &self.semantic_digest);
        out.push('}');
        out
    }
}

/// Execution receipt emitted after validating and executing a [`DiyActionPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiyActionReceipt {
    pub schema: String,
    pub receipt_id: String,
    pub plan_id: String,
    pub semantic_digest: String,
    pub status: String,
    pub output_digest: Option<String>,
    pub rollback_digest: Option<String>,
    pub error: Option<DiyActionError>,
}

impl DiyActionReceipt {
    /// Returns `true` when this receipt is in an immutable terminal state
    /// (`completed`, `failed`, or `cancelled`).
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(self.status.as_str(), "completed" | "failed" | "cancelled")
    }

    /// Transitions a non-terminal receipt to `cancelled`. Terminal states (`completed`,
    /// `failed`, `cancelled`) are strictly immutable and return HTTP `409 Conflict`.
    pub fn try_cancel(&mut self, request_id: impl Into<String>) -> Result<(), Box<DiyActionError>> {
        if self.is_terminal() {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Compose(ComposeErrorCode::StaleSnapshot),
                format!(
                    "cannot cancel receipt `{}` in terminal state `{}`",
                    self.receipt_id, self.status
                ),
                "receipt.status",
                "planned | queued | running",
                self.status.clone(),
                request_id,
                Some(self.receipt_id.clone()),
            )));
        }
        self.status = "cancelled".to_string();
        Ok(())
    }

    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(384);
        out.push('{');
        out.push_str("\"error\":");
        match &self.error {
            Some(e) => out.push_str(&e.to_canonical_json()),
            None => out.push_str("null"),
        }
        out.push_str(",\"output_digest\":");
        match &self.output_digest {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"plan_id\":");
        push_json_str(&mut out, &self.plan_id);
        out.push_str(",\"receipt_id\":");
        push_json_str(&mut out, &self.receipt_id);
        out.push_str(",\"rollback_digest\":");
        match &self.rollback_digest {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"schema\":");
        push_json_str(&mut out, &self.schema);
        out.push_str(",\"semantic_digest\":");
        push_json_str(&mut out, &self.semantic_digest);
        out.push_str(",\"status\":");
        push_json_str(&mut out, &self.status);
        out.push('}');
        out
    }
}

/// Unified preflight planner & readiness-gated executor shared across SDK, CLI, and HTTP (`A3.10`).
#[derive(Clone, Copy, Debug, Default)]
pub struct DiyActionEngine;

impl DiyActionEngine {
    /// Runs strict metadata/shard inspection on an artifact path.
    pub fn inspect(path: &Path) -> CoreResult<ArtifactInspectionReport> {
        inspect_artifact_strict(path)
    }

    /// Strictly binds an artifact path for execution, rejecting `MetadataOnly` or corrupted shards.
    pub fn bind_strict(path: &Path) -> CoreResult<tensvode_engine_builder::BoundArtifact> {
        StrictArtifactBinder::new().bind_artifact_strict(path)
    }

    /// Generates a deterministic, read-only [`DiyActionPlan`] with preview costs, rollback scope,
    /// and fail-closed `ArtifactReadiness` / constraint blocking diagnostics.
    #[must_use]
    pub fn plan(req: DiyActionRequest) -> DiyActionPlan {
        let semantic_digest = req.semantic_digest();
        let plan_id = format!("plan-{}", &semantic_digest[..16]);
        let mut blocking = Vec::new();

        if req.tenant.trim().is_empty() {
            blocking.push(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "tenant must be non-empty",
                "tenant",
                "non-empty tenant identifier",
                "<empty>",
                &req.request_id,
                Some(semantic_digest.clone()),
            ));
        }

        // Strict data-domain holdout isolation gate (Spec §7.1 / §11.2).
        let dom_lc = req.data_domain.trim().to_ascii_lowercase();
        if matches!(dom_lc.as_str(), "sealed" | "sealed_test" | "blind") {
            blocking.push(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::HoldoutExposed),
                "sealed/blind data domain is forbidden for interactive DIY planning or execution",
                "data_domain",
                "train | calibration | dev",
                req.data_domain.clone(),
                &req.request_id,
                Some(semantic_digest.clone()),
            ));
        }

        // Strict ArtifactReadiness + unbound-op execution gating (A3.10).
        if req.kind.requires_executable_artifact() {
            if !req.readiness.is_executable() {
                let missing_summary = if req.missing_artifacts.is_empty() {
                    format!("readiness={}", req.readiness.as_str())
                } else {
                    req.missing_artifacts.join("; ")
                };
                blocking.push(DiyActionError::new(
                    DiyErrorCode::ReadinessBlocked,
                    format!(
                        "action `{}` disabled: artifact is {} and cannot execute",
                        req.kind.name(),
                        req.readiness.as_str()
                    ),
                    "artifact.readiness",
                    "Executable | Validated",
                    missing_summary,
                    &req.request_id,
                    Some(semantic_digest.clone()),
                ));
            }
            if !req.unbound_ops.is_empty() {
                blocking.push(DiyActionError::new(
                    DiyErrorCode::ReadinessBlocked,
                    format!(
                        "action `{}` disabled: {} unbound operator(s) present",
                        req.kind.name(),
                        req.unbound_ops.len()
                    ),
                    "graph.unbound_ops",
                    "0 unbound operators",
                    req.unbound_ops.join(", "),
                    &req.request_id,
                    Some(semantic_digest.clone()),
                ));
            }
            if !req.missing_artifacts.is_empty() && req.readiness.is_executable() {
                blocking.push(DiyActionError::new(
                    DiyErrorCode::ReadinessBlocked,
                    "required artifact components are missing",
                    "artifact.missing_artifacts",
                    "0 missing artifacts",
                    req.missing_artifacts.join("; "),
                    &req.request_id,
                    Some(semantic_digest.clone()),
                ));
            }
        }

        // Action-specific static constraint checks.
        match &req.kind {
            DiyActionKind::Select {
                e_original,
                target_experts,
                top_k,
                protected_ids,
                ..
            } => {
                if *e_original == 0 || *target_experts == 0 || *target_experts > *e_original {
                    blocking.push(DiyActionError::new(
                        DiyErrorCode::Research(ResearchErrorCode::MapNotBijective),
                        "target_experts must satisfy 1 <= target_experts <= e_original",
                        "action.target_experts",
                        format!("1..={e_original}"),
                        target_experts.to_string(),
                        &req.request_id,
                        Some(semantic_digest.clone()),
                    ));
                }
                if *top_k == 0 || *top_k > *target_experts {
                    blocking.push(DiyActionError::new(
                        DiyErrorCode::Research(ResearchErrorCode::MapNotBijective),
                        "top_k must satisfy 1 <= top_k <= target_experts",
                        "action.top_k",
                        format!("1..={target_experts}"),
                        top_k.to_string(),
                        &req.request_id,
                        Some(semantic_digest.clone()),
                    ));
                }
                let mut uniq = BTreeSet::new();
                for &pid in protected_ids {
                    if pid >= *e_original || !uniq.insert(pid) {
                        blocking.push(DiyActionError::new(
                            DiyErrorCode::Research(ResearchErrorCode::MapNotBijective),
                            "protected expert ID out of bounds or duplicated",
                            "action.protected_ids",
                            format!("unique IDs in 0..{e_original}"),
                            pid.to_string(),
                            &req.request_id,
                            Some(semantic_digest.clone()),
                        ));
                        break;
                    }
                }
                if protected_ids.len() > *target_experts {
                    blocking.push(DiyActionError::new(
                        DiyErrorCode::Research(ResearchErrorCode::MapNotBijective),
                        "protected expert count exceeds target_experts budget",
                        "action.protected_ids",
                        format!("<= {target_experts}"),
                        protected_ids.len().to_string(),
                        &req.request_id,
                        Some(semantic_digest.clone()),
                    ));
                }
            }
            DiyActionKind::Extract {
                cut_id,
                target_layers,
                ..
            } => {
                if cut_id.trim().is_empty() {
                    blocking.push(DiyActionError::new(
                        DiyErrorCode::InvalidRequest,
                        "cut_id must be non-empty",
                        "action.cut_id",
                        "non-empty cut_id",
                        "<empty>",
                        &req.request_id,
                        Some(semantic_digest.clone()),
                    ));
                }
                if target_layers.is_empty() {
                    blocking.push(DiyActionError::new(
                        DiyErrorCode::Compose(ComposeErrorCode::ValueUnknown),
                        "extract requires at least one target layer",
                        "action.target_layers",
                        "non-empty layer list",
                        "[]",
                        &req.request_id,
                        Some(semantic_digest.clone()),
                    ));
                }
            }
            DiyActionKind::UndoEdits { inverse_digest } => {
                if inverse_digest.trim().is_empty() {
                    blocking.push(DiyActionError::new(
                        DiyErrorCode::Research(ResearchErrorCode::ReceiptIncomplete),
                        "undo requires explicit inverse_digest",
                        "action.inverse_digest",
                        "non-empty inverse digest",
                        "<empty>",
                        &req.request_id,
                        Some(semantic_digest.clone()),
                    ));
                }
            }
            DiyActionKind::Compare {
                reference_path,
                candidate_path,
                ..
            } if reference_path.trim().is_empty() || candidate_path.trim().is_empty() => {
                blocking.push(DiyActionError::new(
                    DiyErrorCode::InvalidRequest,
                    "compare requires non-empty reference_path and candidate_path",
                    "action.compare",
                    "both reference_path and candidate_path",
                    format!("ref={reference_path:?} cand={candidate_path:?}"),
                    &req.request_id,
                    Some(semantic_digest.clone()),
                ));
            }
            _ => {}
        }

        let (affected_nodes, est_output, est_peak, inverse_bytes, distortion, rollback_scope) =
            estimate_preview_envelope(&req);
        let can_execute = blocking.is_empty();
        let preview = DiyActionPreview {
            can_execute,
            readiness: req.readiness,
            semantic_digest: semantic_digest.clone(),
            data_domain: req.data_domain.clone(),
            affected_nodes,
            estimated_peak_bytes: est_peak,
            estimated_output_bytes: est_output,
            inverse_patch_bytes: inverse_bytes,
            possible_distortion: distortion,
            rollback_scope,
            cost_cap_millis: req.cost_cap_millis,
            missing_artifacts: req.missing_artifacts.clone(),
            unbound_ops: req.unbound_ops.clone(),
            blocking_diagnostics: blocking,
        };

        DiyActionPlan {
            schema: TV_DIY_ACTION_SCHEMA_V1.to_string(),
            plan_id,
            plan_revision: 1,
            semantic_digest,
            request: req,
            preview,
        }
    }

    /// Validates that a compiled [`DiyActionPlan`] is executable (zero blocking diagnostics).
    pub fn validate(plan: &DiyActionPlan) -> Result<(), Box<DiyActionError>> {
        let recomputed = plan.request.semantic_digest();
        if recomputed != plan.semantic_digest {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Compose(ComposeErrorCode::WeightDigest),
                "plan semantic_digest does not match request payload",
                "plan.semantic_digest",
                recomputed,
                plan.semantic_digest.clone(),
                &plan.request.request_id,
                Some(plan.plan_id.clone()),
            )));
        }
        if !plan.preview.can_execute {
            if let Some(first) = plan.preview.blocking_diagnostics.first() {
                return Err(Box::new(first.clone()));
            }
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::ReadinessBlocked,
                "plan is marked non-executable",
                "preview.can_execute",
                "true",
                "false",
                &plan.request.request_id,
                Some(plan.plan_id.clone()),
            )));
        }
        Ok(())
    }

    /// Validates that `plan.request.parent_path` exists and is readable on disk when required
    /// by an executable action or explicitly supplied by the caller.
    pub fn validate_parent_path_readable(plan: &DiyActionPlan) -> Result<(), Box<DiyActionError>> {
        let raw = plan.request.parent_path.trim();
        if raw.is_empty() {
            if plan.request.kind.requires_executable_artifact() {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::ReadinessBlocked,
                    format!(
                        "action `{}` requires an existing readable parent_path on disk",
                        plan.request.kind.name()
                    ),
                    "parent_path",
                    "existing readable file or directory",
                    "<empty>",
                    &plan.request.request_id,
                    Some(plan.plan_id.clone()),
                )));
            }
            return Ok(());
        }
        let path = Path::new(raw);
        let meta = std::fs::metadata(path).map_err(|e| {
            Box::new(DiyActionError::new(
                DiyErrorCode::ReadinessBlocked,
                format!("parent_path `{raw}` does not exist or is unreadable: {e}"),
                "parent_path",
                "existing readable file or directory",
                raw,
                &plan.request.request_id,
                Some(plan.plan_id.clone()),
            ))
        })?;
        let readable = if meta.is_dir() {
            std::fs::read_dir(path).is_ok()
        } else if meta.is_file() {
            std::fs::File::open(path).is_ok()
        } else {
            false
        };
        if !readable {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::ReadinessBlocked,
                format!("parent_path `{raw}` is not readable"),
                "parent_path",
                "readable file or directory",
                raw,
                &plan.request.request_id,
                Some(plan.plan_id.clone()),
            )));
        }
        Ok(())
    }

    /// Computes a verified SHA-256 digest from actual bytes on disk at `path`.
    /// For a regular file, returns the exact SHA-256 of its non-empty bytes.
    /// For a directory, walks all regular files in deterministic sorted relative-path order,
    /// rejecting empty directories and hashing real file bytes.
    pub fn compute_artifact_sha256(path: &Path) -> CoreResult<String> {
        let meta = std::fs::metadata(path).map_err(|_| {
            CoreError::ArtifactVerify("output artifact path does not exist or is unreadable")
        })?;
        if meta.is_file() {
            let bytes = std::fs::read(path).map_err(|e| {
                CoreError::IoError(format!("read artifact {}: {e}", path.display()))
            })?;
            if bytes.is_empty() {
                return Err(CoreError::ArtifactVerify(
                    "output artifact file is empty (0 bytes)",
                ));
            }
            return Ok(sha256_hex(&bytes));
        }
        if meta.is_dir() {
            let mut rel_files: Vec<(String, PathBuf)> = Vec::new();
            collect_dir_files_recursive(path, path, &mut rel_files)?;
            if rel_files.is_empty() {
                return Err(CoreError::ArtifactVerify(
                    "output artifact directory is empty (no files written)",
                ));
            }
            rel_files.sort_by(|a, b| a.0.cmp(&b.0));
            let mut manifest = Vec::with_capacity(rel_files.len().saturating_mul(96));
            manifest.extend_from_slice(b"tv-artifact-dir-sha256/v1\n");
            for (rel, full) in rel_files {
                let bytes = std::fs::read(&full).map_err(|e| {
                    CoreError::IoError(format!("read artifact {}: {e}", full.display()))
                })?;
                let file_sha = sha256_hex(&bytes);
                let line = format!("{rel}\t{}\t{file_sha}\n", bytes.len());
                manifest.extend_from_slice(line.as_bytes());
            }
            return Ok(sha256_hex(&manifest));
        }
        Err(CoreError::ArtifactVerify(
            "output artifact path is neither a regular file nor a directory",
        ))
    }

    /// Creates a non-terminal `"planned"` receipt for read-only / preview plans without
    /// fabricating `"completed"` status or synthetic output digests.
    pub fn planned_receipt(plan: &DiyActionPlan) -> Result<DiyActionReceipt, Box<DiyActionError>> {
        Self::validate(plan)?;
        let receipt_seed = format!("{}|{}|planned", plan.plan_id, plan.semantic_digest);
        let receipt_id = format!("rcpt-{}", &sha256_hex(receipt_seed.as_bytes())[..16]);
        Ok(DiyActionReceipt {
            schema: TV_DIY_ACTION_SCHEMA_V1.to_string(),
            receipt_id,
            plan_id: plan.plan_id.clone(),
            semantic_digest: plan.semantic_digest.clone(),
            status: "planned".to_string(),
            output_digest: None,
            rollback_digest: None,
            error: None,
        })
    }

    /// Creates a terminal immutable `"failed"` receipt preserving the structured diagnostic.
    #[must_use]
    pub fn failed_receipt(plan: &DiyActionPlan, err: DiyActionError) -> DiyActionReceipt {
        let receipt_seed = format!(
            "{}|{}|failed|{}",
            plan.plan_id,
            plan.semantic_digest,
            err.code.code_str()
        );
        let receipt_id = format!("rcpt-{}", &sha256_hex(receipt_seed.as_bytes())[..16]);
        DiyActionReceipt {
            schema: TV_DIY_ACTION_SCHEMA_V1.to_string(),
            receipt_id,
            plan_id: plan.plan_id.clone(),
            semantic_digest: plan.semantic_digest.clone(),
            status: "failed".to_string(),
            output_digest: None,
            rollback_digest: None,
            error: Some(err),
        }
    }

    /// Executes a preflight-validated plan whose runner writes a real artifact to disk,
    /// verifies that `parent_path` exists and is readable before running, verifies the written
    /// output artifact exists on disk, computes its real content SHA-256 from written bytes,
    /// and ONLY transitions to `"completed"` after verification succeeds.
    pub fn execute_with_verified_artifact<F>(
        plan: &DiyActionPlan,
        runner: F,
    ) -> Result<DiyActionReceipt, Box<DiyActionError>>
    where
        F: FnOnce(&DiyActionPlan) -> CoreResult<(PathBuf, Option<String>)>,
    {
        Self::validate(plan)?;
        Self::validate_parent_path_readable(plan)?;
        let (artifact_path, rollback_digest) = runner(plan).map_err(|err| {
            Box::new(DiyActionError::from_core_error(
                &err,
                &plan.request.request_id,
            ))
        })?;
        let output_digest = Self::compute_artifact_sha256(&artifact_path).map_err(|err| {
            Box::new(DiyActionError::from_core_error(
                &err,
                &plan.request.request_id,
            ))
        })?;
        let receipt_seed = format!(
            "{}|{}|{}",
            plan.plan_id, plan.semantic_digest, output_digest
        );
        let receipt_id = format!("rcpt-{}", &sha256_hex(receipt_seed.as_bytes())[..16]);
        Ok(DiyActionReceipt {
            schema: TV_DIY_ACTION_SCHEMA_V1.to_string(),
            receipt_id,
            plan_id: plan.plan_id.clone(),
            semantic_digest: plan.semantic_digest.clone(),
            status: "completed".to_string(),
            output_digest: Some(output_digest),
            rollback_digest,
            error: None,
        })
    }

    /// Executes a preflight-validated plan, producing a signed deterministic [`DiyActionReceipt`].
    /// Strictly rejects `MetadataOnly` artifacts, unbound operators, any blocking diagnostic,
    /// or non-SHA-256 output digests. Callers producing disk artifacts should prefer
    /// [`Self::execute_with_verified_artifact`] to verify written bytes on disk.
    pub fn execute_with<F>(
        plan: &DiyActionPlan,
        runner: F,
    ) -> Result<DiyActionReceipt, Box<DiyActionError>>
    where
        F: FnOnce(&DiyActionPlan) -> CoreResult<(String, Option<String>)>,
    {
        Self::validate(plan)?;
        match runner(plan) {
            Ok((output_digest, rollback_digest)) => {
                if !is_valid_sha256_hex(&output_digest) {
                    return Err(Box::new(DiyActionError::new(
                        DiyErrorCode::Research(ResearchErrorCode::ReceiptIncomplete),
                        "runner returned invalid or empty output_digest (expected 64-hex SHA-256)",
                        "receipt.output_digest",
                        "64 lowercase hex characters",
                        output_digest,
                        &plan.request.request_id,
                        Some(plan.plan_id.clone()),
                    )));
                }
                let receipt_seed = format!(
                    "{}|{}|{}",
                    plan.plan_id, plan.semantic_digest, output_digest
                );
                let receipt_id = format!("rcpt-{}", &sha256_hex(receipt_seed.as_bytes())[..16]);
                Ok(DiyActionReceipt {
                    schema: TV_DIY_ACTION_SCHEMA_V1.to_string(),
                    receipt_id,
                    plan_id: plan.plan_id.clone(),
                    semantic_digest: plan.semantic_digest.clone(),
                    status: "completed".to_string(),
                    output_digest: Some(output_digest),
                    rollback_digest,
                    error: None,
                })
            }
            Err(err) => Err(Box::new(DiyActionError::from_core_error(
                &err,
                &plan.request.request_id,
            ))),
        }
    }
}

fn is_valid_sha256_hex(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}

fn collect_dir_files_recursive(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> CoreResult<()> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| CoreError::IoError(format!("read dir {}: {e}", dir.display())))?;
    for entry_res in entries {
        let entry = entry_res
            .map_err(|e| CoreError::IoError(format!("read entry {}: {e}", dir.display())))?;
        let path = entry.path();
        let meta = std::fs::metadata(&path)
            .map_err(|e| CoreError::IoError(format!("stat {}: {e}", path.display())))?;
        if meta.is_dir() {
            collect_dir_files_recursive(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn estimate_preview_envelope(
    req: &DiyActionRequest,
) -> (Vec<String>, u64, u64, u64, String, String) {
    let base = req.parent_bytes;
    match &req.kind {
        DiyActionKind::Inspect => (
            vec!["metadata".to_string()],
            0,
            64 * 1024,
            0,
            "none (read-only metadata inspection)".to_string(),
            "read_only".to_string(),
        ),
        DiyActionKind::Profile { domains, .. } => (
            domains.iter().map(|d| format!("domain.{d}")).collect(),
            64 * 1024,
            base.saturating_add(4 * 1024 * 1024),
            0,
            "none (read-only routing statistics)".to_string(),
            "read_only".to_string(),
        ),
        DiyActionKind::Select {
            e_original,
            target_experts,
            ..
        } => {
            let ratio_num = (*target_experts as u64).min(*e_original as u64);
            let ratio_den = (*e_original as u64).max(1);
            let out_bytes = base.saturating_mul(ratio_num) / ratio_den;
            let inv_bytes = base.saturating_sub(out_bytes);
            (
                vec![format!("experts.{e_original}_to_{target_experts}")],
                out_bytes,
                base.saturating_add(1024 * 1024),
                inv_bytes,
                "routing_mask_change_requires_parity_check".to_string(),
                "reversible_via_inverse_surgery_map".to_string(),
            )
        }
        DiyActionKind::Extract { target_layers, .. } => (
            target_layers.iter().map(|l| format!("blk.{l}")).collect(),
            base / 2,
            base.saturating_add(2 * 1024 * 1024),
            base / 2,
            "boundary_cut_exact_if_closure_verified".to_string(),
            "reversible_via_component_manifest".to_string(),
        ),
        DiyActionKind::Materialize {
            include_inverse, ..
        } => {
            let inv = if *include_inverse { base / 2 } else { 0 };
            (
                vec!["gguf.shards".to_string(), "moe.router".to_string()],
                base / 2,
                base.saturating_add(base / 2),
                inv,
                "bit_exact_to_masked_parent_same_quant_layout".to_string(),
                if *include_inverse {
                    "full_parent_restore_via_inverse_patch".to_string()
                } else {
                    "forward_only_requires_parent_archive".to_string()
                },
            )
        }
        DiyActionKind::ApplyEdits { edit_ops } => (
            edit_ops.clone(),
            64 * 1024,
            base.saturating_add(1024 * 1024),
            64 * 1024,
            "graph_topology_modified_verify_parity".to_string(),
            "atomic_inverse_edit_batch".to_string(),
        ),
        DiyActionKind::UndoEdits { .. } => (
            vec!["graph.restore".to_string()],
            64 * 1024,
            base.saturating_add(1024 * 1024),
            0,
            "exact_digest_restoration".to_string(),
            "restores_pre_edit_digest".to_string(),
        ),
        DiyActionKind::VerifyBundle { isolate_parent } => (
            vec![if *isolate_parent {
                "isolated_reload".to_string()
            } else {
                "bundle_verify".to_string()
            }],
            0,
            base.saturating_add(1024 * 1024),
            0,
            "none (read-only verification)".to_string(),
            "read_only".to_string(),
        ),
        DiyActionKind::Compare { fixture_mode, .. } => (
            vec![if *fixture_mode {
                "compare.fixture_only".to_string()
            } else {
                "compare.independent_real".to_string()
            }],
            0,
            base.saturating_mul(2).saturating_add(1024 * 1024),
            0,
            "none (read-only paired comparison)".to_string(),
            "read_only".to_string(),
        ),
    }
}

pub(crate) fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let code = c as u32;
                let _ = write!(out, "\\u{code:04x}");
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(crate) fn push_str_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, s);
    }
    out.push(']');
}

fn push_usize_array(out: &mut String, items: &[usize]) {
    out.push('[');
    for (i, &v) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_exec_req(req_id: &str, actor: &str) -> DiyActionRequest {
        DiyActionRequest {
            request_id: req_id.to_string(),
            actor: actor.to_string(),
            tenant: "tenant-alpha".to_string(),
            parent_path: "models/qwen4-mini".to_string(),
            parent_digest: "a".repeat(64),
            readiness: ArtifactReadiness::Executable,
            unbound_ops: Vec::new(),
            missing_artifacts: Vec::new(),
            parent_bytes: 16 * 1024 * 1024,
            device_target: BackendTarget::Cpu,
            data_domain: "calibration".to_string(),
            cost_cap_millis: 5_000,
            expected_generation: Some(1),
            kind: DiyActionKind::Select {
                e_original: 8,
                target_experts: 4,
                top_k: 2,
                protected_ids: vec![2, 0],
                seed: 42,
            },
        }
    }

    #[test]
    fn t_a3_10_pos() {
        // SDK, CLI, and HTTP entrypoints construct the same semantic request with different
        // transport metadata (`request_id`, `actor`, permutation of `protected_ids`).
        let sdk_req = sample_exec_req("sdk-req-1", "rust-sdk");
        let mut cli_req = sample_exec_req("cli-req-9", "tv-cli");
        if let DiyActionKind::Select {
            ref mut protected_ids,
            ..
        } = cli_req.kind
        {
            *protected_ids = vec![0, 2]; // Reversed order must yield identical semantic digest.
        }
        let http_req = sample_exec_req("http-req-42", "http-plan-api");

        let p_sdk = DiyActionEngine::plan(sdk_req);
        let p_cli = DiyActionEngine::plan(cli_req);
        let p_http = DiyActionEngine::plan(http_req);

        assert!(p_sdk.preview.can_execute);
        assert_eq!(p_sdk.semantic_digest, p_cli.semantic_digest);
        assert_eq!(p_sdk.semantic_digest, p_http.semantic_digest);
        assert_eq!(p_sdk.plan_id, p_cli.plan_id);
        assert_eq!(
            p_sdk.preview.estimated_output_bytes,
            p_http.preview.estimated_output_bytes
        );
        assert_eq!(
            p_sdk.preview.inverse_patch_bytes,
            p_cli.preview.inverse_patch_bytes
        );
        assert_eq!(p_sdk.preview.rollback_scope, p_http.preview.rollback_scope);

        let receipt =
            DiyActionEngine::execute_with(&p_sdk, |_| Ok(("b".repeat(64), Some("c".repeat(64)))))
                .unwrap();
        assert_eq!(receipt.status, "completed");
        assert_eq!(receipt.semantic_digest, p_sdk.semantic_digest);
        assert!(
            receipt
                .to_canonical_json()
                .contains("\"status\":\"completed\"")
        );

        // Invalid selection produces identical error code & field_path across all 3 surfaces.
        let mut bad_sdk = sample_exec_req("sdk-bad", "rust-sdk");
        let mut bad_http = sample_exec_req("http-bad", "http-api");
        for r in [&mut bad_sdk, &mut bad_http] {
            r.kind = DiyActionKind::Select {
                e_original: 8,
                target_experts: 2,
                top_k: 4,
                protected_ids: vec![0, 1, 2],
                seed: 42,
            };
        }
        let e_sdk = DiyActionEngine::validate(&DiyActionEngine::plan(bad_sdk)).unwrap_err();
        let e_http = DiyActionEngine::validate(&DiyActionEngine::plan(bad_http)).unwrap_err();
        assert_eq!(
            e_sdk.code,
            DiyErrorCode::Research(ResearchErrorCode::MapNotBijective)
        );
        assert_eq!(e_sdk.code, e_http.code);
        assert_eq!(e_sdk.field_path, e_http.field_path);
        assert_eq!(e_sdk.exit_code(), 30);
    }

    #[test]
    fn t_a3_10_neg() {
        // 1. MetadataOnly artifact (config-only dir) MUST return can_execute=false and reject execution!
        let mut meta_only = sample_exec_req("req-meta", "ui");
        meta_only.readiness = ArtifactReadiness::MetadataOnly;
        meta_only.missing_artifacts =
            vec!["missing weight shards (.safetensors / .gguf)".to_string()];
        meta_only.kind = DiyActionKind::Materialize {
            output_format: "gguf_v3".to_string(),
            include_inverse: true,
        };
        let plan_meta = DiyActionEngine::plan(meta_only);
        assert!(!plan_meta.preview.can_execute);
        assert!(!plan_meta.preview.missing_artifacts.is_empty());
        assert_eq!(
            plan_meta.preview.blocking_diagnostics[0].code,
            DiyErrorCode::ReadinessBlocked
        );
        let exec_err =
            DiyActionEngine::execute_with(&plan_meta, |_| Ok(("d".repeat(64), None))).unwrap_err();
        assert_eq!(exec_err.code, DiyErrorCode::ReadinessBlocked);
        assert_eq!(exec_err.http_status(), 422);

        // 2. Unbound op on an otherwise Executable artifact MUST disable execution!
        let mut unbound = sample_exec_req("req-unbound", "ui");
        unbound.unbound_ops = vec!["blk.3.custom_moe_op".to_string()];
        unbound.kind = DiyActionKind::ApplyEdits {
            edit_ops: vec!["replace:blk.3".to_string()],
        };
        let plan_unbound = DiyActionEngine::plan(unbound);
        assert!(!plan_unbound.preview.can_execute);
        assert_eq!(
            plan_unbound.preview.blocking_diagnostics[0].field_path,
            "graph.unbound_ops"
        );
        assert!(DiyActionEngine::validate(&plan_unbound).is_err());

        // 3. Sealed data domain MUST be rejected with HOLDOUT_EXPOSED!
        let mut sealed = sample_exec_req("req-sealed", "cli");
        sealed.data_domain = "sealed_test".to_string();
        let plan_sealed = DiyActionEngine::plan(sealed);
        assert!(!plan_sealed.preview.can_execute);
        assert_eq!(
            plan_sealed.preview.blocking_diagnostics[0].code,
            DiyErrorCode::Research(ResearchErrorCode::HoldoutExposed)
        );
        assert_eq!(
            plan_sealed.preview.blocking_diagnostics[0].http_status(),
            403
        );
    }

    #[test]
    fn tv12_verified_artifact_execution_rejects_missing_paths_and_locks_terminal_receipts() {
        let base = std::env::temp_dir().join(format!("tv12_diy_sdk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let parent_file = base.join("parent.gguf");
        std::fs::write(&parent_file, b"GGUF_PARENT_PAYLOAD_V1").unwrap();

        // 1. Nonexistent parent_path MUST be rejected before runner executes.
        let mut missing_parent = sample_exec_req("tv12-missing", "http");
        missing_parent.parent_path = base
            .join("does_not_exist.gguf")
            .to_string_lossy()
            .into_owned();
        missing_parent.kind = DiyActionKind::Materialize {
            output_format: "gguf_v3".to_string(),
            include_inverse: true,
        };
        let plan_missing = DiyActionEngine::plan(missing_parent);
        let mut ran = false;
        let err = DiyActionEngine::execute_with_verified_artifact(&plan_missing, |_| {
            ran = true;
            Ok((base.join("out.gguf"), None))
        })
        .unwrap_err();
        assert!(!ran, "runner must not execute when parent_path is missing");
        assert_eq!(err.code, DiyErrorCode::ReadinessBlocked);
        assert_eq!(err.http_status(), 422);

        // 2. Runner claiming an output path that does not exist (or empty dir) MUST fail.
        let mut valid_req = sample_exec_req("tv12-valid", "http");
        valid_req.parent_path = parent_file.to_string_lossy().into_owned();
        valid_req.kind = DiyActionKind::Materialize {
            output_format: "gguf_v3".to_string(),
            include_inverse: false,
        };
        let plan_valid = DiyActionEngine::plan(valid_req);
        let empty_dir = base.join("empty_out_dir");
        std::fs::create_dir_all(&empty_dir).unwrap();
        let empty_err = DiyActionEngine::execute_with_verified_artifact(&plan_valid, |_| {
            Ok((empty_dir.clone(), None))
        })
        .unwrap_err();
        assert_eq!(empty_err.http_status(), 422);

        // 3. Real runner writing concrete bytes -> completed with REAL file SHA-256!
        let out_file = base.join("materialized.gguf");
        let payload = b"TV12_REAL_MATERIALIZED_GGUF_BYTES_0123456789";
        let expected_sha = sha256_hex(payload);
        let mut completed = DiyActionEngine::execute_with_verified_artifact(&plan_valid, |p| {
            std::fs::write(&out_file, payload).unwrap();
            Ok((out_file.clone(), Some(p.request.parent_digest.clone())))
        })
        .unwrap();
        assert_eq!(completed.status, "completed");
        assert_eq!(
            completed.output_digest.as_deref(),
            Some(expected_sha.as_str())
        );
        assert!(completed.is_terminal());

        // 4. Terminal states (`completed`, `failed`, `cancelled`) are strictly immutable!
        let cancel_err = completed.try_cancel("tv12-cancel-completed").unwrap_err();
        assert_eq!(cancel_err.http_status(), 409);
        assert_eq!(completed.status, "completed");

        let mut planned = DiyActionEngine::planned_receipt(&plan_valid).unwrap();
        assert_eq!(planned.status, "planned");
        assert_eq!(planned.output_digest, None);
        assert!(!planned.is_terminal());
        planned.try_cancel("tv12-cancel-planned").unwrap();
        assert_eq!(planned.status, "cancelled");
        assert!(planned.is_terminal());
        assert_eq!(
            planned
                .try_cancel("tv12-cancel-again")
                .unwrap_err()
                .http_status(),
            409
        );

        let mut failed = DiyActionEngine::failed_receipt(&plan_valid, *empty_err);
        assert_eq!(failed.status, "failed");
        assert!(failed.is_terminal());
        assert_eq!(
            failed
                .try_cancel("tv12-cancel-failed")
                .unwrap_err()
                .http_status(),
            409
        );
        assert_eq!(failed.status, "failed");

        let _ = std::fs::remove_dir_all(&base);
    }
}
