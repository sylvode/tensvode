//! Read-only legacy artifact migration and `migrate_ledger.json` audit ledger (§7.3, Q47).
//!
//! Guarantees source file SHA-256 immutability, rejects unproven ambiguous legacy blobs
//! (`AmbiguousLegacy`, exit 51), requires explicit `allow_lossy_export` for lossy FP32->FP16
//! scale narrowing (`LossyNotAuthorized`, exit 59), records exact shadow diff metrics
//! (`first_diff_idx`, `max_abs_err`), and refuses corrupted or unverified rollback targets.

use ed25519_dalek::SigningKey;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use tensvode_core_dtype::f16_to_f32;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_codec::{
    FloatFormat, LegacyProvenanceProof, cast_f32_to_bits_strict, decode_legacy_q6k_linear_v0,
    decode_legacy_q40_f32s_v0, decode_legacy_q80_f32s_v0, decode_q4_0_standard,
    decode_q6_k_standard, decode_q8_0_standard, repack_q6k_linear_to_interleaved,
};
use tensvode_quant_core::{CancelToken, CanonicalEncoder, Digest};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

use crate::container::{PackageBuilder, SealedPackageSummary, VerifiedPackageHandle};
use crate::manifest::{AlignmentTier, SegmentRole};
use crate::qidx::SegmentKey;

/// Schema tag persisted in `migrate_ledger.json`.
pub const MIGRATE_LEDGER_SCHEMA: &str = "tv-migrate-ledger/v1";

/// Supported legacy artifact categories for read-only migration (§7.3, Q47).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LegacyFormatKind {
    /// Proven `legacy.tv_q40_f32s_v0` (`20 B` / `32` elems -> standard `18 B` GGML `Q4_0`).
    TvLegacyQ40F32sV0,
    /// Proven `legacy.tv_q80_f32s_v0` (`36 B` / `32` elems -> standard `34 B` GGML `Q8_0`).
    TvLegacyQ80F32sV0,
    /// Proven `legacy.tv_q6k_linear_v0` (`210 B` / `256` elems -> standard interleaved `Q6_K`).
    TvLegacyQ6kLinearV0,
    /// Unproven or ambiguous historical artifact — always refused with exit `51`.
    AmbiguousUnknown,
}

/// Classification of the executed migration transform recorded in `migrate_ledger.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MigrateAction {
    /// Bit-exact lossless layout repack or exact FP32->FP16 scale roundtrip.
    LosslessRepack,
    /// Authorized lossy FP32->FP16 scale narrowing (`allow_lossy_export = true`).
    AuthorizedLossyScaleNarrowing,
}

/// Verified rollback anchor recorded in `migrate_ledger.json` (Q47).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RollbackTarget {
    pub target_id: String,
    pub artifact_kind: String,
    pub artifact_sha256: Digest,
    pub provenance_digest: Digest,
    pub verified: bool,
}

impl RollbackTarget {
    /// Validates that this rollback target is explicitly verified and free of host-path leaks.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("RollbackTarget.target_id", &self.target_id)?;
        validate_no_host_path("RollbackTarget.target_id", &self.target_id)?;
        validate_non_empty_id("RollbackTarget.artifact_kind", &self.artifact_kind)?;
        if !self.verified {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "RollbackTarget::validate",
                "unverified artifact cannot be registered as a rollback target",
            ));
        }
        if self.artifact_sha256 == Digest::zero() || self.provenance_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "RollbackTarget::validate",
                "rollback target digests must be non-zero",
            ));
        }
        Ok(())
    }
}

/// Verifies a legacy artifact before allowing it to be registered as an emergency rollback target.
///
/// Refuses unproven blobs (`AmbiguousLegacy`, exit 51) and any corrupted Q40/Q80/Q6K payload
/// (`BlockGeometry` 52 / `ScaleUnderflowOrNan` 53, Q47).
pub fn verify_legacy_rollback_target(
    raw: &[u8],
    target_id: impl Into<String>,
    format: LegacyFormatKind,
    num_elements: usize,
    proof: Option<&LegacyProvenanceProof>,
) -> CoreResult<RollbackTarget> {
    let target_id = target_id.into();
    validate_non_empty_id("verify_legacy_rollback_target.target_id", &target_id)?;
    validate_no_host_path("verify_legacy_rollback_target.target_id", &target_id)?;
    let proof_ref = require_valid_legacy_proof(format, proof, "verify_legacy_rollback_target")?;

    let decoded = decode_legacy_values(raw, format, num_elements, proof_ref)?;
    if decoded.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "verify_legacy_rollback_target",
            "corrupted legacy rollback target decoded non-finite weights",
        ));
    }

    let artifact_kind = match format {
        LegacyFormatKind::TvLegacyQ40F32sV0 => "legacy.tv_q40_f32s_v0",
        LegacyFormatKind::TvLegacyQ80F32sV0 => "legacy.tv_q80_f32s_v0",
        LegacyFormatKind::TvLegacyQ6kLinearV0 => "legacy.tv_q6k_linear_v0",
        LegacyFormatKind::AmbiguousUnknown => unreachable!(),
    };
    let target = RollbackTarget {
        target_id,
        artifact_kind: artifact_kind.to_owned(),
        artifact_sha256: Digest::hash_raw(raw),
        provenance_digest: provenance_digest(proof_ref),
        verified: true,
    };
    target.validate()?;
    Ok(target)
}

/// Verifies an existing `TVQPACK` directory (including full shard Merkle checks) as a rollback target.
pub fn verify_package_rollback_target(
    package_dir: &Path,
    target_id: impl Into<String>,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
) -> CoreResult<RollbackTarget> {
    let target_id = target_id.into();
    validate_non_empty_id("verify_package_rollback_target.target_id", &target_id)?;
    validate_no_host_path("verify_package_rollback_target.target_id", &target_id)?;
    let require_sig = !trusted_pubkeys.is_empty();
    let handle = VerifiedPackageHandle::open_and_verify(
        package_dir,
        supported_caps,
        trusted_pubkeys,
        require_sig,
    )?;
    handle.verify_all_shards_full(None)?;
    let target = RollbackTarget {
        target_id,
        artifact_kind: "tvqpack.v1".to_owned(),
        artifact_sha256: handle.root_digest(),
        provenance_digest: handle.manifest().binding_id,
        verified: true,
    };
    target.validate()?;
    Ok(target)
}

/// Single auditable migration record inside `migrate_ledger.json` (§7.3, Q47).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MigrateLedgerEntry {
    pub source_id: String,
    pub source_format: LegacyFormatKind,
    pub source_sha256: Digest,
    pub provenance_digest: Digest,
    pub action: MigrateAction,
    pub allow_lossy_export: bool,
    pub first_diff_idx: Option<u64>,
    pub max_abs_err: f64,
    pub output_package_root_digest: Digest,
    pub output_binding_id: Digest,
    pub rollback_target: RollbackTarget,
}

impl MigrateLedgerEntry {
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("MigrateLedgerEntry.source_id", &self.source_id)?;
        validate_no_host_path("MigrateLedgerEntry.source_id", &self.source_id)?;
        if self.source_format == LegacyFormatKind::AmbiguousUnknown {
            return Err(CoreError::quant(
                QuantErrorCode::AmbiguousLegacy,
                "MigrateLedgerEntry::validate",
                "ledger cannot contain AmbiguousUnknown migration entry",
            ));
        }
        if !self.max_abs_err.is_finite() || self.max_abs_err < 0.0 {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "MigrateLedgerEntry::validate",
                "max_abs_err must be finite and non-negative",
            ));
        }
        if self.action == MigrateAction::AuthorizedLossyScaleNarrowing && !self.allow_lossy_export {
            return Err(CoreError::quant(
                QuantErrorCode::LossyNotAuthorized,
                "MigrateLedgerEntry::validate",
                "lossy migration entry missing allow_lossy_export=true",
            ));
        }
        if self.source_sha256 == Digest::zero()
            || self.provenance_digest == Digest::zero()
            || self.output_package_root_digest == Digest::zero()
        {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "MigrateLedgerEntry::validate",
                "ledger digests must be non-zero",
            ));
        }
        self.rollback_target.validate()
    }
}

/// Persistent `migrate_ledger.json` audit ledger (§7.3, Q47).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MigrateLedger {
    pub schema: String,
    pub entries: Vec<MigrateLedgerEntry>,
}

impl Default for MigrateLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl MigrateLedger {
    #[must_use]
    pub fn new() -> Self {
        Self {
            schema: MIGRATE_LEDGER_SCHEMA.to_owned(),
            entries: Vec::new(),
        }
    }

    pub fn push_verified(&mut self, entry: MigrateLedgerEntry) -> CoreResult<()> {
        entry.validate()?;
        self.entries.push(entry);
        Ok(())
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != MIGRATE_LEDGER_SCHEMA {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "MigrateLedger::validate",
                format!(
                    "unsupported migrate ledger schema `{}` (expected `{MIGRATE_LEDGER_SCHEMA}`)",
                    self.schema
                ),
            ));
        }
        for entry in &self.entries {
            entry.validate()?;
        }
        Ok(())
    }

    /// Validates and atomically writes `migrate_ledger.json` with `fsync`.
    pub fn write_json(&self, path: &Path) -> CoreResult<()> {
        self.validate()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| CoreError::IoError(format!("failed creating ledger dir: {err}")))?;
        }
        let bytes = serde_json::to_vec_pretty(self).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "MigrateLedger::write_json",
                format!("ledger serialization failed: {err}"),
            )
        })?;
        static LEDGER_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = LEDGER_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = path.with_extension(format!("tmp.{}.{seq}", std::process::id()));
        {
            let mut f = File::create(&tmp)
                .map_err(|err| CoreError::IoError(format!("failed creating ledger tmp: {err}")))?;
            f.write_all(&bytes)
                .map_err(|err| CoreError::IoError(format!("failed writing ledger tmp: {err}")))?;
            f.sync_all()
                .map_err(|err| CoreError::IoError(format!("failed fsyncing ledger tmp: {err}")))?;
        }
        fs::rename(&tmp, path)
            .map_err(|err| CoreError::IoError(format!("failed renaming ledger file: {err}")))?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::fs_publish::sync_directory(parent)?;
        }
        Ok(())
    }

    /// Reads and validates an existing `migrate_ledger.json`.
    pub fn read_and_validate(path: &Path) -> CoreResult<Self> {
        let bytes = fs::read(path)
            .map_err(|err| CoreError::IoError(format!("failed reading migrate ledger: {err}")))?;
        let ledger: Self = serde_json::from_slice(&bytes).map_err(|err| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "MigrateLedger::read_and_validate",
                format!("invalid migrate_ledger.json: {err}"),
            )
        })?;
        ledger.validate()?;
        Ok(ledger)
    }
}

/// Request specification for read-only migration of a legacy quantized artifact to `TVQPACK`.
#[derive(Clone, Debug)]
pub struct MigrateRequest {
    pub source_path: PathBuf,
    pub source_id: String,
    pub format: LegacyFormatKind,
    pub num_elements: usize,
    pub provenance: Option<LegacyProvenanceProof>,
    pub allow_lossy_export: bool,
    pub model_family: String,
    pub source_model_rev: String,
    pub param_key_id: String,
    pub rollback_target: RollbackTarget,
}

/// Migrates a legacy artifact strictly read-only into a fresh `TVQPACK` directory, verifying
/// source SHA-256 invariance, provenance proof, lossless/authorized-lossy scale narrowing,
/// shadow diff metrics, and verified rollback anchor (§7.3, Q47).
pub fn migrate_legacy_file_to_package(
    req: &MigrateRequest,
    out_package_dir: &Path,
    signing: Option<(String, SigningKey)>,
    cancel: Option<&CancelToken>,
) -> CoreResult<(SealedPackageSummary, MigrateLedgerEntry)> {
    validate_non_empty_id("MigrateRequest.source_id", &req.source_id)?;
    validate_no_host_path("MigrateRequest.source_id", &req.source_id)?;
    validate_non_empty_id("MigrateRequest.param_key_id", &req.param_key_id)?;
    validate_no_host_path("MigrateRequest.param_key_id", &req.param_key_id)?;
    req.rollback_target.validate()?;

    let proof = require_valid_legacy_proof(
        req.format,
        req.provenance.as_ref(),
        "migrate_legacy_file_to_package",
    )?;

    let source_bytes = fs::read(&req.source_path)
        .map_err(|err| CoreError::IoError(format!("failed reading legacy source file: {err}")))?;
    let source_sha256_before = Digest::hash_raw(&source_bytes);

    let legacy_values = decode_legacy_values(&source_bytes, req.format, req.num_elements, proof)?;
    let (migrated_bytes, migrated_values, action) = convert_legacy_payload(
        &source_bytes,
        req.format,
        req.num_elements,
        req.allow_lossy_export,
    )?;

    let (first_diff_idx, max_abs_err) = shadow_diff_metrics(&legacy_values, &migrated_values)?;

    let payload_sha = Digest::hash_raw(&migrated_bytes);
    let graph_ref = Digest::hash_domain("migrate_graph", req.model_family.as_bytes());
    let binding_id = Digest::hash_domain("migrate_binding", payload_sha.as_bytes());
    let variant_id = Digest::hash_domain("migrate_variant", payload_sha.as_bytes());

    let mut builder = PackageBuilder::new(
        req.model_family.clone(),
        req.source_model_rev.clone(),
        graph_ref,
        binding_id,
    );
    if let Some((kid, key)) = signing {
        builder.with_signing_key(kid, key);
    }
    builder.add_segment(
        SegmentKey::new(
            req.param_key_id.clone(),
            variant_id,
            SegmentRole::Codes,
            0,
            0,
        ),
        AlignmentTier::Regular64,
        migrated_bytes,
    );
    let sealed = builder.seal(out_package_dir, cancel)?;

    // Re-read source file to prove 100% read-only SHA-256 invariance.
    let source_after = fs::read(&req.source_path).map_err(|err| {
        CoreError::IoError(format!("failed re-reading legacy source file: {err}"))
    })?;
    if Digest::hash_raw(&source_after) != source_sha256_before {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "migrate_legacy_file_to_package",
            "legacy source file SHA-256 mutated during read-only migration",
        ));
    }

    let entry = MigrateLedgerEntry {
        source_id: req.source_id.clone(),
        source_format: req.format,
        source_sha256: source_sha256_before,
        provenance_digest: provenance_digest(proof),
        action,
        allow_lossy_export: req.allow_lossy_export,
        first_diff_idx,
        max_abs_err,
        output_package_root_digest: sealed.root_digest,
        output_binding_id: binding_id,
        rollback_target: req.rollback_target.clone(),
    };
    entry.validate()?;
    Ok((sealed, entry))
}

fn require_valid_legacy_proof<'a>(
    format: LegacyFormatKind,
    proof: Option<&'a LegacyProvenanceProof>,
    context: &'static str,
) -> CoreResult<&'a LegacyProvenanceProof> {
    if format == LegacyFormatKind::AmbiguousUnknown {
        return Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            context,
            "refusing unproven AmbiguousUnknown legacy artifact without guessing",
        ));
    }
    let p = proof.ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            context,
            "missing LegacyProvenanceProof for legacy artifact",
        )
    })?;
    p.validate(context)?;
    Ok(p)
}

fn decode_legacy_values(
    raw: &[u8],
    format: LegacyFormatKind,
    num_elements: usize,
    proof: &LegacyProvenanceProof,
) -> CoreResult<Vec<f32>> {
    match format {
        LegacyFormatKind::TvLegacyQ40F32sV0 => {
            decode_legacy_q40_f32s_v0(raw, num_elements, Some(proof))
        }
        LegacyFormatKind::TvLegacyQ80F32sV0 => {
            decode_legacy_q80_f32s_v0(raw, num_elements, Some(proof))
        }
        LegacyFormatKind::TvLegacyQ6kLinearV0 => {
            decode_legacy_q6k_linear_v0(raw, num_elements, Some(proof))
        }
        LegacyFormatKind::AmbiguousUnknown => Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "decode_legacy_values",
            "ambiguous legacy format cannot be decoded",
        )),
    }
}

fn convert_legacy_payload(
    raw: &[u8],
    format: LegacyFormatKind,
    num_elements: usize,
    allow_lossy_export: bool,
) -> CoreResult<(Vec<u8>, Vec<f32>, MigrateAction)> {
    match format {
        LegacyFormatKind::TvLegacyQ40F32sV0 => {
            let mut out = Vec::with_capacity((num_elements / 32) * 18);
            let mut any_lossy = false;
            for blk in raw.as_chunks::<20>().0 {
                let scale_f32 = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let (scale_f16, lossy) = narrow_f32_scale_to_f16(scale_f32, allow_lossy_export)?;
                any_lossy |= lossy;
                out.extend_from_slice(&scale_f16.to_le_bytes());
                out.extend_from_slice(&blk[4..20]);
            }
            let decoded = decode_q4_0_standard(&out, num_elements)?;
            let action = if any_lossy {
                MigrateAction::AuthorizedLossyScaleNarrowing
            } else {
                MigrateAction::LosslessRepack
            };
            Ok((out, decoded, action))
        }
        LegacyFormatKind::TvLegacyQ80F32sV0 => {
            let mut out = Vec::with_capacity((num_elements / 32) * 34);
            let mut any_lossy = false;
            for blk in raw.as_chunks::<36>().0 {
                let scale_f32 = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
                let (scale_f16, lossy) = narrow_f32_scale_to_f16(scale_f32, allow_lossy_export)?;
                any_lossy |= lossy;
                out.extend_from_slice(&scale_f16.to_le_bytes());
                out.extend_from_slice(&blk[4..36]);
            }
            let decoded = decode_q8_0_standard(&out, num_elements)?;
            let action = if any_lossy {
                MigrateAction::AuthorizedLossyScaleNarrowing
            } else {
                MigrateAction::LosslessRepack
            };
            Ok((out, decoded, action))
        }
        LegacyFormatKind::TvLegacyQ6kLinearV0 => {
            let out = repack_q6k_linear_to_interleaved(raw)?;
            let decoded = decode_q6_k_standard(&out, num_elements)?;
            Ok((out, decoded, MigrateAction::LosslessRepack))
        }
        LegacyFormatKind::AmbiguousUnknown => Err(CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            "convert_legacy_payload",
            "ambiguous legacy format rejected",
        )),
    }
}

fn narrow_f32_scale_to_f16(scale_f32: f32, allow_lossy_export: bool) -> CoreResult<(u16, bool)> {
    let bits_u32 = cast_f32_to_bits_strict(scale_f32, FloatFormat::Fp16)?;
    let f16_bits = bits_u32 as u16;
    let roundtrip = f16_to_f32(f16_bits);
    if scale_f32 != 0.0 && roundtrip == 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "narrow_f32_scale_to_f16",
            format!("non-zero FP32 scale {scale_f32} underflows to 0.0 in FP16"),
        ));
    }
    let lossy = roundtrip.to_bits() != scale_f32.to_bits();
    if lossy && !allow_lossy_export {
        return Err(CoreError::quant(
            QuantErrorCode::LossyNotAuthorized,
            "narrow_f32_scale_to_f16",
            format!(
                "FP32 scale {scale_f32} narrows lossily to FP16 {roundtrip}; pass allow_lossy_export=true to authorize"
            ),
        ));
    }
    Ok((f16_bits, lossy))
}

fn shadow_diff_metrics(lhs: &[f32], rhs: &[f32]) -> CoreResult<(Option<u64>, f64)> {
    if lhs.len() != rhs.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "shadow_diff_metrics",
            format!(
                "shadow decode length mismatch: {} vs {}",
                lhs.len(),
                rhs.len()
            ),
        ));
    }
    let mut first_diff_idx: Option<u64> = None;
    let mut max_abs_err = 0.0_f64;
    for (idx, (&a, &b)) in lhs.iter().zip(rhs.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "shadow_diff_metrics",
                format!("non-finite value at shadow index {idx}"),
            ));
        }
        let err = (f64::from(a) - f64::from(b)).abs();
        if a.to_bits() != b.to_bits() && first_diff_idx.is_none() {
            first_diff_idx = Some(idx as u64);
        }
        if err > max_abs_err {
            max_abs_err = err;
        }
    }
    Ok((first_diff_idx, max_abs_err))
}

fn provenance_digest(proof: &LegacyProvenanceProof) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_str(&proof.generator_tag);
    enc.write_digest(&proof.manifest_sha256);
    enc.finish_domain("legacy_provenance")
}
