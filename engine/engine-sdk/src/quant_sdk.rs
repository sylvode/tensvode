//! Unified Quantization SDK Service (`QuantSdkService`, `Q42`, `Q78`) backed by
//! `tensvode-engine-builder` (`inspect_artifact_strict`, `bind_artifact_strict`,
//! `Ds41EditWorkspace`, `TwoPhaseBatchCoordinator`, `ds41_prompt`) and
//! `tensvode-runtime-lifecycle` (`QuantHotSwapManager`).
//!
//! Enforces:
//! - Strict offline `TVQPACK` v1.0 inspection & import (`ImportMode::Copy` standalone copy vs
//!   `ImportMode::Reference` locked read-only root digest with path/digest drift refusal).
//! - Hardware-matched device compilation (`compile_for_device`) with strict cross-device receipt
//!   rejection (`QuantErrorCode::DomainMismatch`, exit 54).
//! - Orthogonal authorization flags (`allow_requantize`, `allow_lossy_export`, `fallback`,
//!   `offline`, `dry_run`), where `dry_run == true` has zero persistent side effects and NEVER
//!   emits activatable tickets/tokens.
//! - Deterministic `TVQ1:` canonical digest output matching CLI (`tv quant ...`) with zero host
//!   path leakage.
//! - OpenPRX cross-repo routing contract (`PrxQuantRouteRequest`) allowing routing ONLY by
//!   published alias & `binding_id` and refusing raw kernel overrides (`DomainMismatch`, exit 54)
//!   or budget/lossy bypass flags (`LossyNotAuthorized`, exit 59).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
pub use tensvode_engine_builder::ds41_prompt;
pub use tensvode_engine_builder::{
    ArtifactInspectionReport, ArtifactReadiness, BatchCoalesceKey, BatchPhase, BoundArtifact,
    DEFAULT_TVQPACK_CAPABILITIES, Ds41CheckedPatch, Ds41CommitReceipt, Ds41EditDraft, Ds41EditOp,
    Ds41EditPatch, Ds41EditWorkspace, Ds41Inventory, TwoPhaseBatchCoordinator,
    TwoPhaseBatchExecutor, TwoPhaseBatchRequest, TwoPhaseBatchResult, TwoPhasePreparedLeases,
    bind_artifact_strict, default_tvqpack_capabilities, inspect_artifact_strict,
};
use tensvode_quant_ir::{CanonicalEncoder, Digest, validate_no_host_path, validate_non_empty_id};
pub use tensvode_runtime_lifecycle::{
    ActiveSnapshotLease, BadPageCircuitBreakerConfig, CircuitBreakerTripReport,
    QuantHotSwapManager, QuantHotSwapStatus, QuantRollbackAuditRecord, QuantStageToken,
};

pub use crate::quant_sdk_types::{
    ActivateArtifactOutcome, ActivateArtifactRequest, CompiledDevicePlan, CompiledExecutionTier,
    DeviceTargetProfile, FallbackPolicy, ImportMode, ImportedArtifactRecord, PrxQuantRouteDecision,
    PrxQuantRouteRequest, PublishedPrxRoute, QUANT_SDK_SCHEMA_V1, QuantEngramSummary,
    QuantPackageDiff, QuantPackageInspection, QuantSdkFlags, QuantShardSummary,
    RollbackArtifactOutcome, RollbackArtifactRequest, StageArtifactOutcome, StageArtifactRequest,
    canonical_cli_parity_digest,
};
use crate::quant_sdk_types::{compute_device_plan_id, reject_remote_source_if_offline};
use crate::quant_sdk_verify::{
    MANIFEST_REL_PATH, TvqManifestDoc, open_safe_path_under, verify_tvqpack_dir,
};

/// Alias for `Ds41EditWorkspace` matching the `Q42` SDK surface naming.
pub type Ds41EditorWorkspace = Ds41EditWorkspace;

type VerifyPolicySnapshot = (BTreeSet<String>, BTreeMap<String, [u8; 32]>, bool);

static IMPORT_STAGE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
struct RegisteredArtifactEntry {
    record: ImportedArtifactRecord,
    package_root: PathBuf,
    locked_shard_roots: BTreeMap<u64, Digest>,
    locked_engram_roots: BTreeMap<u32, Digest>,
}

/// Unified Rust SDK facade for quantized packages, hardware-matched compilation,
/// DeepSeek-V4.1 editing/prompting, hot-swap lifecycle, and OpenPRX routing (`Q42`, `Q78`).
pub struct QuantSdkService {
    supported_capabilities: RwLock<BTreeSet<String>>,
    trusted_package_pubkeys: RwLock<BTreeMap<String, [u8; 32]>>,
    require_signed_packages: RwLock<bool>,
    registry: RwLock<BTreeMap<String, RegisteredArtifactEntry>>,
    compiled_plans: RwLock<BTreeMap<Digest, CompiledDevicePlan>>,
    pub(crate) hotswap_managers: RwLock<BTreeMap<String, Arc<QuantHotSwapManager>>>,
    pub(crate) prx_routes: RwLock<BTreeMap<(String, String), PublishedPrxRoute>>,
}

impl Default for QuantSdkService {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantSdkService {
    /// Creates a new `QuantSdkService` initialized with `DEFAULT_TVQPACK_CAPABILITIES`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            supported_capabilities: RwLock::new(default_tvqpack_capabilities()),
            trusted_package_pubkeys: RwLock::new(BTreeMap::new()),
            require_signed_packages: RwLock::new(false),
            registry: RwLock::new(BTreeMap::new()),
            compiled_plans: RwLock::new(BTreeMap::new()),
            hotswap_managers: RwLock::new(BTreeMap::new()),
            prx_routes: RwLock::new(BTreeMap::new()),
        }
    }

    /// Registers a trusted Ed25519 package-manifest verification public key.
    pub fn register_trusted_package_pubkey(
        &self,
        key_id: impl Into<String>,
        pubkey: [u8; 32],
    ) -> CoreResult<()> {
        let key_id = key_id.into();
        validate_non_empty_id("trusted_package_pubkey.key_id", &key_id)?;
        validate_no_host_path("trusted_package_pubkey.key_id", &key_id)?;
        let vk = ed25519_dalek::VerifyingKey::from_bytes(&pubkey).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantSdkService::register_trusted_package_pubkey",
                format!("invalid Ed25519 public key bytes for `{key_id}`"),
            )
        })?;
        if vk.is_weak() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantSdkService::register_trusted_package_pubkey",
                format!("weak Ed25519 public key rejected for `{key_id}`"),
            ));
        }
        let mut guard = self.trusted_package_pubkeys.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::register_trusted_package_pubkey",
                "trusted_package_pubkeys lock poisoned",
            )
        })?;
        guard.insert(key_id, pubkey);
        Ok(())
    }

    /// Requires all inspected/imported `TVQPACK` manifests to carry a valid Ed25519 signature.
    pub fn set_require_signed_packages(&self, required: bool) -> CoreResult<()> {
        let mut guard = self.require_signed_packages.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::set_require_signed_packages",
                "require_signed_packages lock poisoned",
            )
        })?;
        *guard = required;
        Ok(())
    }

    /// Adds an additional runtime capability token supported by this SDK instance.
    pub fn add_supported_capability(&self, cap: impl Into<String>) -> CoreResult<()> {
        let cap = cap.into();
        validate_non_empty_id("supported_capability", &cap)?;
        validate_no_host_path("supported_capability", &cap)?;
        let mut guard = self.supported_capabilities.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::add_supported_capability",
                "supported_capabilities lock poisoned",
            )
        })?;
        guard.insert(cap);
        Ok(())
    }

    fn snapshot_verify_policy(&self) -> CoreResult<VerifyPolicySnapshot> {
        let caps = self
            .supported_capabilities
            .read()
            .map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantSdkService::snapshot_verify_policy",
                    "supported_capabilities lock poisoned",
                )
            })?
            .clone();
        let keys = self
            .trusted_package_pubkeys
            .read()
            .map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantSdkService::snapshot_verify_policy",
                    "trusted_package_pubkeys lock poisoned",
                )
            })?
            .clone();
        let req_sig = *self.require_signed_packages.read().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::snapshot_verify_policy",
                "require_signed_packages lock poisoned",
            )
        })?;
        Ok((caps, keys, req_sig))
    }

    /// Strictly inspects a `TVQPACK` v1.0 (or GGUF/HF) package, validating root manifest,
    /// Ed25519 signature, `.qidx` root, shard `.mrkl` roots, Engram small-page `.pmrk` roots,
    /// and required capabilities without copying or mutating state.
    pub fn inspect_package(&self, src: &Path) -> CoreResult<QuantPackageInspection> {
        if src.is_dir() && src.join(MANIFEST_REL_PATH).is_file() {
            let (caps, keys, req_sig) = self.snapshot_verify_policy()?;
            let verified = verify_tvqpack_dir(src, &caps, &keys, req_sig, false)?;
            let readiness = if !verified.manifest.is_signed() {
                // Cross-check unsigned packages through engine-builder's strict TVQPACK inspector.
                let report = inspect_artifact_strict(src)?;
                if report.aggregate_content_sha256 != verified.root_digest.to_hex() {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "QuantSdkService::inspect_package",
                        "engine-builder inspect_tvqpack_strict root_digest disagreed with SDK verifier",
                    ));
                }
                report.readiness.as_str().to_string()
            } else {
                classify_readiness_label(&verified.manifest)
            };
            return Ok(build_inspection_report(
                &verified.manifest,
                verified.root_digest,
                verified.qidx_record_count,
                verified.total_shard_bytes,
                readiness,
            ));
        }

        let report = inspect_artifact_strict(src)?;
        let root_digest = Digest::from_hex(&report.aggregate_content_sha256).unwrap_or_else(|_| {
            Digest::hash_domain(
                "legacy_artifact_root",
                report.aggregate_content_sha256.as_bytes(),
            )
        });
        let binding_id = report
            .tokenizer_sha256
            .as_deref()
            .and_then(|h| Digest::from_hex(h).ok())
            .unwrap_or(root_digest);
        let graph_ref = Digest::hash_domain("legacy_graph_ref", report.model_name.as_bytes());
        let shards: Vec<QuantShardSummary> = report
            .shards
            .iter()
            .map(|s| QuantShardSummary {
                shard_id: s.shard_idx as u64,
                relative_path: s.relative_name.clone(),
                byte_len: s.byte_len,
                merkle_root_4m: Digest::from_hex(&s.sha256_hex)
                    .unwrap_or_else(|_| Digest::hash_raw(s.sha256_hex.as_bytes())),
                alignment: 64,
            })
            .collect();
        let total_shard_bytes: u64 = shards.iter().map(|s| s.byte_len).sum();
        let canonical_digest = canonical_cli_parity_digest(
            "quant_inspect",
            &[
                ("binding_id", &binding_id.to_hex()),
                ("format", &report.format),
                ("graph_ref", &graph_ref.to_hex()),
                ("model_family", &report.model_name),
                ("readiness", report.readiness.as_str()),
                ("root_digest", &root_digest.to_hex()),
            ],
        );
        Ok(QuantPackageInspection {
            schema: QUANT_SDK_SCHEMA_V1.to_string(),
            format: report.format,
            model_family: report.model_name,
            source_model_rev: "legacy".to_string(),
            readiness: report.readiness.as_str().to_string(),
            root_digest,
            graph_ref,
            binding_id,
            index_root_sha256: root_digest,
            required_capabilities: Vec::new(),
            excluded_branches: Vec::new(),
            shards,
            engram_tables: Vec::new(),
            segment_count: report.declared_tensor_count as u64,
            total_shard_bytes,
            signed: false,
            signature_key_id: None,
            has_parent_dependency: false,
            canonical_digest,
        })
    }

    /// Imports a verified `TVQPACK` v1.0 package into the local artifact registry (`Q78`).
    ///
    /// - `ImportMode::Copy`: performs full offline verification (root manifest, Ed25519 signature,
    ///   `.qidx`, every 4 MiB shard root, every Engram small-page root, required capabilities),
    ///   copies all standalone independent files atomically into `out_dir`, re-verifies `out_dir`,
    ///   and registers `artifact_id -> out_dir`.
    /// - `ImportMode::Reference`: verifies in place without copying and locks the canonical source
    ///   path + root digest; subsequent use refuses to proceed on any path or digest drift.
    pub fn import_package(
        &self,
        src: &Path,
        mode: ImportMode,
        out_dir: &Path,
        offline: bool,
    ) -> CoreResult<ImportedArtifactRecord> {
        let flags = QuantSdkFlags {
            offline,
            ..QuantSdkFlags::default()
        };
        self.import_package_with_flags(src, mode, out_dir, offline, flags)
    }

    /// Same as [`Self::import_package`] with explicit orthogonal [`QuantSdkFlags`] (including `dry_run`).
    pub fn import_package_with_flags(
        &self,
        src: &Path,
        mode: ImportMode,
        out_dir: &Path,
        offline: bool,
        flags: QuantSdkFlags,
    ) -> CoreResult<ImportedArtifactRecord> {
        let effective_offline = offline || flags.offline;
        reject_remote_source_if_offline(src, effective_offline)?;
        let (caps, keys, req_sig) = self.snapshot_verify_policy()?;

        // Full streaming verification over manifest, Ed25519 sig, .qidx, 4 MiB shards, and Engram small pages.
        let verified = verify_tvqpack_dir(src, &caps, &keys, req_sig, true)?;
        if !verified.manifest.is_signed() {
            // Also cross-check unsigned packages via engine-builder's strict TVQPACK binder.
            let bound = bind_artifact_strict(src)?;
            if bound.aggregate_content_sha256 != verified.root_digest.to_hex() {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "QuantSdkService::import_package",
                    "engine-builder bind_tvqpack_strict digest disagreed with SDK verifier",
                ));
            }
        }
        if mode == ImportMode::Copy && verified.manifest.parent_dependency.is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "QuantSdkService::import_package",
                "delta package with parent_dependency cannot be imported in standalone Copy mode before materialization",
            ));
        }

        let artifact_id = derive_artifact_id(
            verified.root_digest,
            verified.manifest.binding_id,
            &verified.manifest.model_family,
        );
        let canonical_digest = canonical_cli_parity_digest(
            "quant_import",
            &[
                ("artifact_id", &artifact_id),
                ("binding_id", &verified.manifest.binding_id.to_hex()),
                ("graph_ref", &verified.manifest.graph_ref.to_hex()),
                ("index_root", &verified.manifest.index_root_sha256.to_hex()),
                ("mode", mode.as_str()),
                ("model_family", &verified.manifest.model_family),
                ("root_digest", &verified.root_digest.to_hex()),
            ],
        );

        let record = ImportedArtifactRecord {
            schema: QUANT_SDK_SCHEMA_V1.to_string(),
            artifact_id: artifact_id.clone(),
            mode,
            offline: effective_offline,
            dry_run: flags.dry_run,
            persisted: !flags.dry_run,
            locked_root_digest: verified.root_digest,
            graph_ref: verified.manifest.graph_ref,
            binding_id: verified.manifest.binding_id,
            index_root_sha256: verified.manifest.index_root_sha256,
            model_family: verified.manifest.model_family.clone(),
            source_model_rev: verified.manifest.source_model_rev.clone(),
            required_capabilities: verified.manifest.required_capabilities.clone(),
            shard_count: verified.manifest.shards.len(),
            engram_table_count: verified.manifest.engram_page_tables.len(),
            total_shard_bytes: verified.total_shard_bytes,
            signed: verified.manifest.is_signed(),
            canonical_digest,
        };

        if flags.dry_run {
            return Ok(record);
        }

        let final_root = match mode {
            ImportMode::Copy => {
                copy_tvqpack_standalone_atomic(src, out_dir, &verified.relative_files)?;
                // Independently re-verify the copied standalone destination!
                let copied_verified = verify_tvqpack_dir(out_dir, &caps, &keys, req_sig, true)?;
                if copied_verified.root_digest != verified.root_digest {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "QuantSdkService::import_package",
                        "copied standalone package root_digest mismatch after copy",
                    ));
                }
                fs::canonicalize(out_dir).map_err(|err| {
                    CoreError::IoError(format!("failed canonicalizing copied package root: {err}"))
                })?
            }
            ImportMode::Reference => fs::canonicalize(src).map_err(|err| {
                CoreError::IoError(format!(
                    "failed canonicalizing reference package root: {err}"
                ))
            })?,
        };

        let locked_shard_roots = verified
            .manifest
            .shards
            .iter()
            .map(|s| (s.shard_id, s.merkle_root_4m))
            .collect();
        let locked_engram_roots = verified
            .manifest
            .engram_page_tables
            .iter()
            .map(|e| (e.layer_id, e.small_page_root))
            .collect();

        let mut reg = self.registry.write().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::import_package",
                "artifact registry lock poisoned",
            )
        })?;
        reg.insert(
            artifact_id,
            RegisteredArtifactEntry {
                record: record.clone(),
                package_root: final_root,
                locked_shard_roots,
                locked_engram_roots,
            },
        );
        Ok(record)
    }

    /// Re-verifies a registered artifact at its locked root path, refusing any path removal,
    /// path drift, or root/index/shard/small-page digest drift (`Q78`).
    pub fn verify_registered_artifact(
        &self,
        artifact_id: &str,
    ) -> CoreResult<QuantPackageInspection> {
        validate_non_empty_id("artifact_id", artifact_id)?;
        validate_no_host_path("artifact_id", artifact_id)?;
        let entry = self.lookup_registered_entry(artifact_id)?;
        let canon_now = fs::canonicalize(&entry.package_root).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "QuantSdkService::verify_registered_artifact",
                format!(
                    "registered artifact `{artifact_id}` ({}) missing or moved from locked path",
                    entry.record.mode.as_str()
                ),
            )
        })?;
        if canon_now != entry.package_root {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantSdkService::verify_registered_artifact",
                format!("registered artifact `{artifact_id}` canonical path drifted"),
            ));
        }
        let (caps, keys, req_sig) = self.snapshot_verify_policy()?;
        let verified = verify_tvqpack_dir(&canon_now, &caps, &keys, req_sig, true)?;
        if verified.root_digest != entry.record.locked_root_digest
            || verified.manifest.index_root_sha256 != entry.record.index_root_sha256
            || verified.manifest.binding_id != entry.record.binding_id
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantSdkService::verify_registered_artifact",
                format!(
                    "registered artifact `{artifact_id}` root/index/binding digest drifted from locked import"
                ),
            ));
        }
        for shard in &verified.manifest.shards {
            if entry.locked_shard_roots.get(&shard.shard_id) != Some(&shard.merkle_root_4m) {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "QuantSdkService::verify_registered_artifact",
                    format!(
                        "shard {} root drifted for artifact `{artifact_id}`",
                        shard.shard_id
                    ),
                ));
            }
        }
        for tbl in &verified.manifest.engram_page_tables {
            if entry.locked_engram_roots.get(&tbl.layer_id) != Some(&tbl.small_page_root) {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "QuantSdkService::verify_registered_artifact",
                    format!(
                        "Engram layer {} small-page root drifted for artifact `{artifact_id}`",
                        tbl.layer_id
                    ),
                ));
            }
        }
        let readiness = classify_readiness_label(&verified.manifest);
        Ok(build_inspection_report(
            &verified.manifest,
            verified.root_digest,
            verified.qidx_record_count,
            verified.total_shard_bytes,
            readiness,
        ))
    }

    /// Returns the registered metadata record for `artifact_id` (without leaking host paths).
    pub fn get_registered_artifact(&self, artifact_id: &str) -> CoreResult<ImportedArtifactRecord> {
        validate_non_empty_id("artifact_id", artifact_id)?;
        validate_no_host_path("artifact_id", artifact_id)?;
        Ok(self.lookup_registered_entry(artifact_id)?.record)
    }

    /// Lists all registered artifacts in deterministic `artifact_id` order.
    pub fn list_registered_artifacts(&self) -> CoreResult<Vec<ImportedArtifactRecord>> {
        let reg = self.registry.read().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::list_registered_artifacts",
                "artifact registry lock poisoned",
            )
        })?;
        Ok(reg.values().map(|e| e.record.clone()).collect())
    }

    /// Compiles a registered artifact for a specific target hardware profile, producing a
    /// hardware-matched `plan_id` receipt (`Q42`, `Q78`).
    pub fn compile_for_device(
        &self,
        artifact_id: &str,
        device: &DeviceTargetProfile,
        fallback_policy: FallbackPolicy,
    ) -> CoreResult<CompiledDevicePlan> {
        let flags = QuantSdkFlags {
            fallback: fallback_policy,
            ..QuantSdkFlags::default()
        };
        self.compile_for_device_with_flags(artifact_id, device, flags)
    }

    /// Compiles a registered artifact with explicit [`QuantSdkFlags`].
    pub fn compile_for_device_with_flags(
        &self,
        artifact_id: &str,
        device: &DeviceTargetProfile,
        flags: QuantSdkFlags,
    ) -> CoreResult<CompiledDevicePlan> {
        device.validate()?;
        let inspected = self.verify_registered_artifact(artifact_id)?;

        if device.is_simulated && flags.fallback != FallbackPolicy::AllowHost {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantSdkService::compile_for_device",
                format!(
                    "simulated device `{}` rejected under fallback={}",
                    device.device_fingerprint, flags.fallback
                ),
            ));
        }

        let format_caps: Vec<&str> = inspected
            .required_capabilities
            .iter()
            .map(String::as_str)
            .filter(|c| *c != "tv.engram.pages.v1")
            .collect();

        let all_fused = format_caps
            .iter()
            .all(|c| device.native_fused_formats.iter().any(|f| f == c));
        let all_tile = format_caps.iter().all(|c| {
            device.native_fused_formats.iter().any(|f| f == c)
                || device.device_tile_formats.iter().any(|f| f == c)
        });

        let selected_tier = if all_fused && !device.is_simulated {
            CompiledExecutionTier::Fused
        } else if all_tile && !device.is_simulated {
            match flags.fallback {
                FallbackPolicy::Deny => {
                    return Err(CoreError::quant(
                        QuantErrorCode::KernelUnsupported,
                        "QuantSdkService::compile_for_device",
                        "native fused kernel unavailable and fallback=deny",
                    ));
                }
                FallbackPolicy::AllowDeviceTile | FallbackPolicy::AllowHost => {
                    CompiledExecutionTier::DeviceTile
                }
            }
        } else if device.provider.eq_ignore_ascii_case("cpu")
            || flags.fallback == FallbackPolicy::AllowHost
        {
            CompiledExecutionTier::HostReference
        } else {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantSdkService::compile_for_device",
                format!(
                    "no supported kernel for device `{}` ({}) under fallback={}",
                    device.device_fingerprint, device.provider, flags.fallback
                ),
            ));
        };

        let device_binding_digest = device.device_binding_digest();
        let plan_id = compute_device_plan_id(
            artifact_id,
            inspected.root_digest,
            inspected.graph_ref,
            inspected.binding_id,
            device_binding_digest,
            selected_tier,
            flags.fallback,
        );
        let canonical_digest = canonical_cli_parity_digest(
            "quant_compile",
            &[
                ("arch_tag", &device.arch_tag),
                ("artifact_id", artifact_id),
                ("binding_id", &inspected.binding_id.to_hex()),
                ("device_binding", &device_binding_digest.to_hex()),
                ("fallback", flags.fallback.as_str()),
                ("plan_id", &plan_id.to_hex()),
                ("provider", &device.provider),
                ("root_digest", &inspected.root_digest.to_hex()),
                ("tier", selected_tier.as_str()),
            ],
        );

        let plan = CompiledDevicePlan {
            schema: QUANT_SDK_SCHEMA_V1.to_string(),
            artifact_id: artifact_id.to_string(),
            root_digest: inspected.root_digest,
            graph_ref: inspected.graph_ref,
            binding_id: inspected.binding_id,
            plan_id,
            device_binding_digest,
            device_fingerprint: device.device_fingerprint.clone(),
            provider: device.provider.clone(),
            arch_tag: device.arch_tag.clone(),
            driver_version: device.driver_version.clone(),
            alignment_bytes: device.alignment_bytes,
            selected_tier,
            fallback_policy: flags.fallback,
            dry_run: flags.dry_run,
            canonical_digest,
        };

        if !flags.dry_run {
            let mut plans = self.compiled_plans.write().map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantSdkService::compile_for_device",
                    "compiled_plans lock poisoned",
                )
            })?;
            plans.insert(plan.plan_id, plan.clone());
        }
        Ok(plan)
    }

    /// Refuses cross-device receipt reuse when `plan` was compiled for a different hardware
    /// fingerprint, provider, architecture, driver, or alignment (`DomainMismatch`, exit 54).
    pub fn verify_plan_for_device(
        &self,
        plan: &CompiledDevicePlan,
        current_device: &DeviceTargetProfile,
    ) -> CoreResult<()> {
        current_device.validate()?;
        let cur_binding = current_device.device_binding_digest();
        if plan.device_binding_digest != cur_binding
            || plan.device_fingerprint != current_device.device_fingerprint
            || plan.provider != current_device.provider
            || plan.arch_tag != current_device.arch_tag
            || plan.driver_version != current_device.driver_version
            || plan.alignment_bytes != current_device.alignment_bytes
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantSdkService::verify_plan_for_device",
                format!(
                    "cross-device receipt reuse denied: plan compiled for `{}` ({}/{}) cannot execute on `{}` ({}/{})",
                    plan.device_fingerprint,
                    plan.provider,
                    plan.arch_tag,
                    current_device.device_fingerprint,
                    current_device.provider,
                    current_device.arch_tag
                ),
            ));
        }
        let expected_plan_id = plan.recompute_plan_id();
        if plan.plan_id != expected_plan_id {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantSdkService::verify_plan_for_device",
                format!(
                    "plan_id integrity mismatch: recorded {}, expected {}",
                    plan.plan_id, expected_plan_id
                ),
            ));
        }
        Ok(())
    }

    /// Computes a deterministic, host-path-free structural and cryptographic diff between two packages.
    pub fn diff_packages(&self, lhs: &Path, rhs: &Path) -> CoreResult<QuantPackageDiff> {
        let a = self.inspect_package(lhs)?;
        let b = self.inspect_package(rhs)?;

        let a_caps: BTreeSet<&str> = a.required_capabilities.iter().map(String::as_str).collect();
        let b_caps: BTreeSet<&str> = b.required_capabilities.iter().map(String::as_str).collect();
        let added_capabilities: Vec<String> = b_caps
            .difference(&a_caps)
            .map(|s| (*s).to_string())
            .collect();
        let removed_capabilities: Vec<String> = a_caps
            .difference(&b_caps)
            .map(|s| (*s).to_string())
            .collect();

        let a_shards: BTreeMap<&str, Digest> = a
            .shards
            .iter()
            .map(|s| (s.relative_path.as_str(), s.merkle_root_4m))
            .collect();
        let b_shards: BTreeMap<&str, Digest> = b
            .shards
            .iter()
            .map(|s| (s.relative_path.as_str(), s.merkle_root_4m))
            .collect();
        let mut added_shards = Vec::new();
        let mut removed_shards = Vec::new();
        let mut modified_shards = Vec::new();
        for (path, root) in &b_shards {
            match a_shards.get(path) {
                None => added_shards.push((*path).to_string()),
                Some(prev) if prev != root => modified_shards.push((*path).to_string()),
                Some(_) => {}
            }
        }
        for path in a_shards.keys() {
            if !b_shards.contains_key(path) {
                removed_shards.push((*path).to_string());
            }
        }

        let a_eng: BTreeMap<u32, Digest> = a
            .engram_tables
            .iter()
            .map(|e| (e.layer_id, e.small_page_root))
            .collect();
        let b_eng: BTreeMap<u32, Digest> = b
            .engram_tables
            .iter()
            .map(|e| (e.layer_id, e.small_page_root))
            .collect();
        let mut added_engram_layers = Vec::new();
        let mut removed_engram_layers = Vec::new();
        let mut modified_engram_layers = Vec::new();
        for (layer, root) in &b_eng {
            match a_eng.get(layer) {
                None => added_engram_layers.push(*layer),
                Some(prev) if prev != root => modified_engram_layers.push(*layer),
                Some(_) => {}
            }
        }
        for layer in a_eng.keys() {
            if !b_eng.contains_key(layer) {
                removed_engram_layers.push(*layer);
            }
        }

        let identical = a.root_digest == b.root_digest;
        let byte_delta = i64::try_from(b.total_shard_bytes).unwrap_or(i64::MAX)
            - i64::try_from(a.total_shard_bytes).unwrap_or(i64::MAX);
        let canonical_digest = canonical_cli_parity_digest(
            "quant_diff",
            &[
                ("byte_delta", &byte_delta.to_string()),
                ("identical", if identical { "true" } else { "false" }),
                ("lhs_root_digest", &a.root_digest.to_hex()),
                ("rhs_root_digest", &b.root_digest.to_hex()),
            ],
        );
        Ok(QuantPackageDiff {
            schema: QUANT_SDK_SCHEMA_V1.to_string(),
            lhs_root_digest: a.root_digest,
            rhs_root_digest: b.root_digest,
            identical,
            model_family_changed: a.model_family != b.model_family,
            binding_changed: a.binding_id != b.binding_id,
            graph_changed: a.graph_ref != b.graph_ref,
            added_capabilities,
            removed_capabilities,
            added_shards,
            removed_shards,
            modified_shards,
            added_engram_layers,
            removed_engram_layers,
            modified_engram_layers,
            byte_delta,
            canonical_digest,
        })
    }

    fn lookup_registered_entry(&self, artifact_id: &str) -> CoreResult<RegisteredArtifactEntry> {
        let reg = self.registry.read().map_err(|_| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantSdkService::lookup_registered_entry",
                "artifact registry lock poisoned",
            )
        })?;
        reg.get(artifact_id).cloned().ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "QuantSdkService::lookup_registered_entry",
                format!("unregistered artifact_id `{artifact_id}`"),
            )
        })
    }
}

fn derive_artifact_id(root_digest: Digest, binding_id: Digest, model_family: &str) -> String {
    let mut enc = CanonicalEncoder::new();
    enc.write_digest(&root_digest);
    enc.write_digest(&binding_id);
    enc.write_str(model_family);
    let d = enc.finish_domain("quant_artifact_id");
    format!("tvq-{}", &d.to_hex()[..24])
}

fn classify_readiness_label(manifest: &TvqManifestDoc) -> String {
    let lower = manifest.model_family.trim().to_ascii_lowercase();
    let is_exec = lower.contains("deepseek-v4.1")
        || lower.contains("deepseek_v41")
        || lower.contains("deepseekv41")
        || lower.contains("qwen4")
        || lower.contains("inkling2")
        || lower.contains("gemma3")
        || lower.contains("translategemma")
        || lower.contains("mistral")
        || lower.contains("qwen3_moe")
        || lower.contains("qwen3moe")
        || lower.contains("llama")
        || lower.contains("qwen2")
        || lower.contains("qwen3");
    if is_exec {
        ArtifactReadiness::Executable.as_str().to_string()
    } else {
        ArtifactReadiness::TensorsBound.as_str().to_string()
    }
}

fn build_inspection_report(
    manifest: &TvqManifestDoc,
    root_digest: Digest,
    segment_count: u64,
    total_shard_bytes: u64,
    readiness: String,
) -> QuantPackageInspection {
    let shards: Vec<QuantShardSummary> = manifest
        .shards
        .iter()
        .map(|s| QuantShardSummary {
            shard_id: s.shard_id,
            relative_path: s.relative_path.clone(),
            byte_len: s.byte_len,
            merkle_root_4m: s.merkle_root_4m,
            alignment: s.alignment,
        })
        .collect();
    let engram_tables: Vec<QuantEngramSummary> = manifest
        .engram_page_tables
        .iter()
        .map(|e| QuantEngramSummary {
            layer_id: e.layer_id,
            shard_id: e.shard_id,
            row_count: e.row_count,
            page_bytes: e.page_bytes,
            page_count: e.page_count,
            small_page_root: e.small_page_root,
        })
        .collect();
    let canonical_digest = canonical_cli_parity_digest(
        "quant_inspect",
        &[
            ("binding_id", &manifest.binding_id.to_hex()),
            ("format", "tvqpack"),
            ("graph_ref", &manifest.graph_ref.to_hex()),
            ("index_root", &manifest.index_root_sha256.to_hex()),
            ("model_family", &manifest.model_family),
            ("readiness", &readiness),
            ("root_digest", &root_digest.to_hex()),
        ],
    );
    QuantPackageInspection {
        schema: QUANT_SDK_SCHEMA_V1.to_string(),
        format: "tvqpack".to_string(),
        model_family: manifest.model_family.clone(),
        source_model_rev: manifest.source_model_rev.clone(),
        readiness,
        root_digest,
        graph_ref: manifest.graph_ref,
        binding_id: manifest.binding_id,
        index_root_sha256: manifest.index_root_sha256,
        required_capabilities: manifest.required_capabilities.clone(),
        excluded_branches: manifest.excluded_branches.clone(),
        shards,
        engram_tables,
        segment_count,
        total_shard_bytes,
        signed: manifest.is_signed(),
        signature_key_id: manifest.signature_key_id.clone(),
        has_parent_dependency: manifest.parent_dependency.is_some(),
        canonical_digest,
    }
}

fn copy_tvqpack_standalone_atomic(
    src_dir: &Path,
    out_dir: &Path,
    rel_files: &[String],
) -> CoreResult<()> {
    if out_dir.exists() {
        let mut iter = fs::read_dir(out_dir).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "copy_tvqpack_standalone_atomic",
                format!("destination already exists and is unreadable: {err}"),
            )
        })?;
        if iter.next().is_some() {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "copy_tvqpack_standalone_atomic",
                "destination directory already exists and is non-empty; refusing overwrite",
            ));
        }
        fs::remove_dir(out_dir).map_err(|err| {
            CoreError::IoError(format!(
                "failed removing empty destination placeholder: {err}"
            ))
        })?;
    }

    let parent = match out_dir.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) => Path::new("."),
        None => {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "copy_tvqpack_standalone_atomic",
                "out_dir must have a valid parent directory",
            ));
        }
    };
    fs::create_dir_all(parent)
        .map_err(|err| CoreError::IoError(format!("failed creating import parent dir: {err}")))?;

    let seq = IMPORT_STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stage_dir = parent.join(format!(
        ".tv-quant-import-stage-{}-{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&stage_dir)
        .map_err(|err| CoreError::IoError(format!("failed creating import staging dir: {err}")))?;

    let copy_res = (|| -> CoreResult<()> {
        for rel in rel_files {
            let src_file = open_safe_path_under(src_dir, rel)?;
            let dst_file = stage_dir.join(rel);
            if let Some(p) = dst_file.parent() {
                fs::create_dir_all(p).map_err(|err| {
                    CoreError::IoError(format!("failed creating staged subdir for `{rel}`: {err}"))
                })?;
            }
            fs::copy(&src_file, &dst_file).map_err(|err| {
                CoreError::IoError(format!("failed copying package file `{rel}`: {err}"))
            })?;
        }
        fs::rename(&stage_dir, out_dir).map_err(|err| {
            CoreError::IoError(format!(
                "failed publishing standalone package directory: {err}"
            ))
        })?;
        Ok(())
    })();

    if copy_res.is_err() {
        let _ = fs::remove_dir_all(&stage_dir);
    }
    copy_res
}

#[cfg(test)]
#[path = "quant_sdk_tests.rs"]
mod tests;
