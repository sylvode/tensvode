//! Shared public data types, orthogonal authorization flags, and deterministic CLI-parity
//! digest helpers for [`crate::quant_sdk::QuantSdkService`] (`Q42`, `Q78`).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{CanonicalEncoder, Digest, validate_no_host_path, validate_non_empty_id};
use tensvode_runtime_lifecycle::{CircuitBreakerTripReport, QuantStageToken};

/// Schema version tag emitted in canonical `QuantSdkService` receipts.
pub const QUANT_SDK_SCHEMA_V1: &str = "tv-quant-sdk/v1";

/// Explicit fallback policy matching `tensvode-quant-lowering::FallbackPolicy` wire strings.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum FallbackPolicy {
    /// Require native fused kernels on the target hardware provider (fail closed otherwise).
    #[default]
    Deny,
    /// Permit bounded device-tile staging kernels in addition to native fused kernels.
    AllowDeviceTile,
    /// Permit explicit host reference fallback (and simulated/CPU fallback).
    AllowHost,
}

impl FallbackPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Deny => "deny",
            Self::AllowDeviceTile => "allow_device_tile",
            Self::AllowHost => "allow_host",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "deny" => Ok(Self::Deny),
            "allow_device_tile" => Ok(Self::AllowDeviceTile),
            "allow_host" => Ok(Self::AllowHost),
            other => Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "FallbackPolicy::parse",
                format!("unknown fallback policy `{other}`"),
            )),
        }
    }
}

impl fmt::Display for FallbackPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Selected execution tier for a compiled hardware plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CompiledExecutionTier {
    Fused,
    DeviceTile,
    HostReference,
}

impl CompiledExecutionTier {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fused => "fused",
            Self::DeviceTile => "device_tile",
            Self::HostReference => "host_reference",
        }
    }
}

/// Orthogonal SDK authorization and execution flags (`Q42`, `Q78`).
///
/// Every flag is strictly independent: enabling `allow_requantize` never authorizes lossy export
/// or non-native fallback, and `dry_run == true` guarantees zero persistent side effects and
/// never emits activatable stage tickets/tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantSdkFlags {
    pub allow_requantize: bool,
    pub allow_lossy_export: bool,
    pub fallback: FallbackPolicy,
    pub offline: bool,
    pub dry_run: bool,
}

impl Default for QuantSdkFlags {
    fn default() -> Self {
        Self {
            allow_requantize: false,
            allow_lossy_export: false,
            fallback: FallbackPolicy::Deny,
            offline: true,
            dry_run: false,
        }
    }
}

impl QuantSdkFlags {
    /// Checks orthogonal lossy-operation authorization gates (`QuantErrorCode::LossyNotAuthorized`, exit 59).
    pub fn check_lossy_gates(
        self,
        requires_requantize: bool,
        requires_lossy_export: bool,
    ) -> CoreResult<()> {
        if requires_requantize && !self.allow_requantize {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "QuantSdkFlags::check_lossy_gates",
                "secondary lossy requantization denied without explicit allow_requantize=true",
            ));
        }
        if requires_lossy_export && !self.allow_lossy_export {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "QuantSdkFlags::check_lossy_gates",
                "lossy export denied without explicit allow_lossy_export=true",
            ));
        }
        Ok(())
    }
}

/// Package import mode (`Q78`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ImportMode {
    /// Copies standalone independent files into `out_dir` and re-verifies the copy.
    Copy,
    /// Locks the read-only source path + root digest in place and refuses execution on drift.
    Reference,
}

impl ImportMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Copy => "copy",
            Self::Reference => "reference",
        }
    }
}

/// Deterministic shard digest summary (host-path free).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantShardSummary {
    pub shard_id: u64,
    pub relative_path: String,
    pub byte_len: u64,
    pub merkle_root_4m: Digest,
    pub alignment: u64,
}

/// Deterministic Engram small-page summary (host-path free).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantEngramSummary {
    pub layer_id: u32,
    pub shard_id: u64,
    pub row_count: u64,
    pub page_bytes: u64,
    pub page_count: u64,
    pub small_page_root: Digest,
}

/// Deterministic inspection result for a `TVQPACK` (or legacy strict artifact) package.
///
/// Canonical digests commit ONLY to semantic package fields (never host filesystem paths).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantPackageInspection {
    pub schema: String,
    pub format: String,
    pub model_family: String,
    pub source_model_rev: String,
    pub readiness: String,
    pub root_digest: Digest,
    pub graph_ref: Digest,
    pub binding_id: Digest,
    pub index_root_sha256: Digest,
    pub required_capabilities: Vec<String>,
    pub excluded_branches: Vec<String>,
    pub shards: Vec<QuantShardSummary>,
    pub engram_tables: Vec<QuantEngramSummary>,
    pub segment_count: u64,
    pub total_shard_bytes: u64,
    pub signed: bool,
    pub signature_key_id: Option<String>,
    pub has_parent_dependency: bool,
    pub canonical_digest: Digest,
}

impl QuantPackageInspection {
    /// Serializes this inspection into deterministic canonical JSON (matching `tv quant inspect`).
    pub fn to_canonical_json(&self) -> CoreResult<String> {
        canonical_json_string(self)
    }
}

/// Registered package artifact record returned by `QuantSdkService::import_package`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedArtifactRecord {
    pub schema: String,
    pub artifact_id: String,
    pub mode: ImportMode,
    pub offline: bool,
    pub dry_run: bool,
    pub persisted: bool,
    pub locked_root_digest: Digest,
    pub graph_ref: Digest,
    pub binding_id: Digest,
    pub index_root_sha256: Digest,
    pub model_family: String,
    pub source_model_rev: String,
    pub required_capabilities: Vec<String>,
    pub shard_count: usize,
    pub engram_table_count: usize,
    pub total_shard_bytes: u64,
    pub signed: bool,
    pub canonical_digest: Digest,
}

impl ImportedArtifactRecord {
    pub fn to_canonical_json(&self) -> CoreResult<String> {
        canonical_json_string(self)
    }
}

/// Hardware target descriptor anchoring `compile_for_device` receipts (`Q42`, `Q78`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceTargetProfile {
    pub device_fingerprint: String,
    pub provider: String,
    pub arch_tag: String,
    pub driver_version: String,
    pub alignment_bytes: u64,
    pub native_fused_formats: Vec<String>,
    pub device_tile_formats: Vec<String>,
    pub is_simulated: bool,
}

impl DeviceTargetProfile {
    pub fn validate(&self) -> CoreResult<()> {
        for (field, val) in [
            ("device_fingerprint", &self.device_fingerprint),
            ("provider", &self.provider),
            ("arch_tag", &self.arch_tag),
            ("driver_version", &self.driver_version),
        ] {
            validate_non_empty_id(field, val)?;
            validate_no_host_path(field, val)?;
        }
        if !matches!(self.alignment_bytes, 64 | 4096 | 16384) {
            return Err(CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "DeviceTargetProfile::validate",
                format!(
                    "device alignment_bytes {} must be 64, 4096, or 16384",
                    self.alignment_bytes
                ),
            ));
        }
        for fmt in self
            .native_fused_formats
            .iter()
            .chain(self.device_tile_formats.iter())
        {
            validate_non_empty_id("DeviceTargetProfile.format", fmt)?;
            validate_no_host_path("DeviceTargetProfile.format", fmt)?;
        }
        Ok(())
    }

    /// Computes the deterministic `TVQ1:quant_device_binding` fingerprint for this hardware target.
    #[must_use]
    pub fn device_binding_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_str(&self.device_fingerprint);
        enc.write_str(&self.provider);
        enc.write_str(&self.arch_tag);
        enc.write_str(&self.driver_version);
        enc.write_u64(self.alignment_bytes);
        enc.write_bool(self.is_simulated);
        enc.finish_domain("quant_device_binding")
    }
}

/// Hardware-bound compilation receipt emitted by `QuantSdkService::compile_for_device`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledDevicePlan {
    pub schema: String,
    pub artifact_id: String,
    pub root_digest: Digest,
    pub graph_ref: Digest,
    pub binding_id: Digest,
    pub plan_id: Digest,
    pub device_binding_digest: Digest,
    pub device_fingerprint: String,
    pub provider: String,
    pub arch_tag: String,
    pub driver_version: String,
    pub alignment_bytes: u64,
    pub selected_tier: CompiledExecutionTier,
    pub fallback_policy: FallbackPolicy,
    pub dry_run: bool,
    pub canonical_digest: Digest,
}

impl CompiledDevicePlan {
    /// Recomputes the canonical `TVQ1:quant_device_plan` digest from semantic fields.
    #[must_use]
    pub fn recompute_plan_id(&self) -> Digest {
        compute_device_plan_id(
            &self.artifact_id,
            self.root_digest,
            self.graph_ref,
            self.binding_id,
            self.device_binding_digest,
            self.selected_tier,
            self.fallback_policy,
        )
    }

    pub fn to_canonical_json(&self) -> CoreResult<String> {
        canonical_json_string(self)
    }
}

/// Structural and cryptographic diff between two quantization packages (`diff_packages`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantPackageDiff {
    pub schema: String,
    pub lhs_root_digest: Digest,
    pub rhs_root_digest: Digest,
    pub identical: bool,
    pub model_family_changed: bool,
    pub binding_changed: bool,
    pub graph_changed: bool,
    pub added_capabilities: Vec<String>,
    pub removed_capabilities: Vec<String>,
    pub added_shards: Vec<String>,
    pub removed_shards: Vec<String>,
    pub modified_shards: Vec<String>,
    pub added_engram_layers: Vec<u32>,
    pub removed_engram_layers: Vec<u32>,
    pub modified_engram_layers: Vec<u32>,
    pub byte_delta: i64,
    pub canonical_digest: Digest,
}

impl QuantPackageDiff {
    pub fn to_canonical_json(&self) -> CoreResult<String> {
        canonical_json_string(self)
    }
}

/// Request to stage a registered artifact & compiled device plan on a tenant's hot-swap manager.
#[derive(Clone, Debug)]
pub struct StageArtifactRequest {
    pub isolation_domain: String,
    pub artifact_id: String,
    pub compiled_plan: CompiledDevicePlan,
    pub current_device: DeviceTargetProfile,
    pub active_bytes: u64,
    pub staged_bytes: u64,
    pub shared_bytes: u64,
    pub scratch_bytes: u64,
    pub reserve_bytes: u64,
    pub ceiling_bytes: u64,
    pub warmup_probe_ok: bool,
    pub requires_requantize: bool,
    pub requires_lossy_export: bool,
    pub flags: QuantSdkFlags,
}

/// Result of `QuantSdkService::stage_artifact`.
///
/// When `dry_run == true`, `activatable == false` and `stage_token == None`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageArtifactOutcome {
    pub isolation_domain: String,
    pub artifact_id: String,
    pub plan_id: Digest,
    pub dry_run: bool,
    pub activatable: bool,
    pub required_peak_bytes: u64,
    pub ceiling_bytes: u64,
    pub stage_token: Option<QuantStageToken>,
    pub canonical_digest: Digest,
}

/// Request to atomically activate a previously staged artifact via CAS generation check.
#[derive(Clone, Debug)]
pub struct ActivateArtifactRequest {
    pub isolation_domain: String,
    pub expected_generation: u64,
    pub stage_token: Option<QuantStageToken>,
    pub flags: QuantSdkFlags,
}

/// Result of `QuantSdkService::activate_artifact`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivateArtifactOutcome {
    pub isolation_domain: String,
    pub previous_generation: u64,
    pub active_generation: u64,
    pub committed: bool,
    pub dry_run: bool,
    pub canonical_digest: Digest,
}

/// Request to roll back a tenant's hot-swap manager via CAS generation check or bad-page trip.
#[derive(Clone, Debug)]
pub struct RollbackArtifactRequest {
    pub isolation_domain: String,
    pub expected_generation: u64,
    pub emergency_bad_page: Option<(u64, String)>,
    pub flags: QuantSdkFlags,
}

/// Result of `QuantSdkService::rollback_artifact`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RollbackArtifactOutcome {
    pub isolation_domain: String,
    pub previous_generation: u64,
    pub active_generation: u64,
    pub committed: bool,
    pub dry_run: bool,
    pub circuit_breaker: Option<CircuitBreakerTripReport>,
    pub canonical_digest: Digest,
}

/// OpenPRX cross-repo routing request (`Q42`).
///
/// Permits routing ONLY by published `(isolation_domain, published_alias, binding_id)`.
/// Supplying `raw_kernel_override` is rejected with `QuantErrorCode::DomainMismatch` (exit 54);
/// supplying `bypass_budget_gate` or `force_lossy_bypass` is rejected with
/// `QuantErrorCode::LossyNotAuthorized` (exit 59).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrxQuantRouteRequest {
    pub isolation_domain: String,
    pub published_alias: String,
    pub binding_id: Digest,
    pub raw_kernel_override: Option<String>,
    pub bypass_budget_gate: bool,
    pub force_lossy_bypass: bool,
}

/// Published alias binding stored inside `QuantSdkService` for OpenPRX cross-repo routing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishedPrxRoute {
    pub isolation_domain: String,
    pub published_alias: String,
    pub artifact_id: String,
    pub binding_id: Digest,
    pub plan_id: Digest,
    pub canonical_digest: Digest,
}

/// Resolved OpenPRX routing decision (contains zero raw kernel names or host paths).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrxQuantRouteDecision {
    pub schema: String,
    pub isolation_domain: String,
    pub published_alias: String,
    pub artifact_id: String,
    pub binding_id: Digest,
    pub plan_id: Digest,
    pub canonical_digest: Digest,
}

/// Computes a deterministic `TVQ1:` digest matching CLI `tv quant ...` digest conventions.
#[must_use]
pub fn canonical_cli_parity_digest(domain_tag: &str, kv_pairs: &[(&str, &str)]) -> Digest {
    let mut sorted: Vec<(&str, &str)> = kv_pairs.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(b.1)));
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(sorted.len() as u64);
    for (k, v) in sorted {
        enc.write_str(k);
        enc.write_str(v);
    }
    enc.finish_domain(domain_tag)
}

pub(crate) fn compute_device_plan_id(
    artifact_id: &str,
    root_digest: Digest,
    graph_ref: Digest,
    binding_id: Digest,
    device_binding_digest: Digest,
    selected_tier: CompiledExecutionTier,
    fallback_policy: FallbackPolicy,
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(artifact_id);
    enc.write_digest(&root_digest);
    enc.write_digest(&graph_ref);
    enc.write_digest(&binding_id);
    enc.write_digest(&device_binding_digest);
    enc.write_str(selected_tier.as_str());
    enc.write_str(fallback_policy.as_str());
    enc.finish_domain("quant_device_plan")
}

pub(crate) fn canonical_json_string<T: Serialize>(value: &T) -> CoreResult<String> {
    let raw = serde_json::to_value(value).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::canonical_json_string",
            format!("failed serializing canonical JSON: {err}"),
        )
    })?;
    let sorted = sort_json_value(raw);
    serde_json::to_string(&sorted).map_err(|err| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "quant_sdk::canonical_json_string",
            format!("failed encoding canonical JSON string: {err}"),
        )
    })
}

fn sort_json_value(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => {
            let mut ordered: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (k, val) in map {
                ordered.insert(k, sort_json_value(val));
            }
            let mut out = serde_json::Map::new();
            for (k, val) in ordered {
                out.insert(k, val);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(sort_json_value).collect())
        }
        other => other,
    }
}

pub(crate) fn reject_remote_source_if_offline(src: &Path, offline: bool) -> CoreResult<()> {
    if !offline {
        return Ok(());
    }
    let raw = src.to_string_lossy();
    let lower = raw.trim().to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("hf://")
        || lower.starts_with("s3://")
        || lower.starts_with("gs://")
        || lower.starts_with("ftp://")
    {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "QuantSdkService::import_package",
            "remote URI source rejected while offline=true",
        ));
    }
    Ok(())
}
