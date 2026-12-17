//! Out-of-tree `F12ReleaseIndex` (`f12_index.json`, `Q80`) and `EvidenceAuditBundle` (`Q64`).
//!
//! - Rejects cross-SHA receipt splicing (`MerkleVerifyFailed`, exit 62).
//! - Rejects citing external model-card numbers instead of verified local receipts
//!   (`DomainMismatch`, exit 54).
//! - Strictly separates production (`R1/R3`) vs research (`R4/R5`), rejecting production release
//!   of candidates exceeding `delta_nll_ci95_ub > 0.03` or `code_exec_drop_pp > 2.0`
//!   (`LossyNotAuthorized`, exit 59).
//! - Audits complete `E01`–`E07` archives, third-party SPDX license attribution, host-path hygiene,
//!   and keyless rollback drills (`ClosureIncomplete`, exit 58).

use crate::ablation::{AblationId, ParetoPoint};
use crate::bootstrap::{
    PROD_GATE_MAX_ACC_DROP_CI95_UB_PP, PROD_GATE_MAX_CODE_EXEC_DROP_PP,
    PROD_GATE_MAX_DELTA_NLL_CI95_UB,
};
use crate::receipt_audit::{
    EvidenceLevel, QuantVerifyReceipt, ReceiptStatus, ReleaseScope, ResidencyMode,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Canonical schema version string for out-of-tree `f12_index.json` (`Q80`).
pub const F12_RELEASE_INDEX_SCHEMA: &str = "f12_index/v1";

/// Canonical `TVQ1:` domain tag for [`F12ReleaseIndex`] digests.
pub const F12_RELEASE_INDEX_DOMAIN: &str = "f12_release_index_v1";

/// Canonical `TVQ1:` domain tag for [`EvidenceAuditBundle`] digests.
pub const EVIDENCE_AUDIT_BUNDLE_DOMAIN: &str = "evidence_audit_bundle_v1";

/// Provenance tag distinguishing verified local receipts from forbidden external model-card claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceOrigin {
    /// Backed by a validated local `quant/v1` receipt sharing the exact candidate SHA.
    LocalVerifiedReceipt,
    /// Unverified external model-card or third-party blog claim (strictly rejected by `Q80`).
    ExternalModelCard,
}

/// Nine-dimensional key for `f12_index.json` (`Q80`):
/// `(model_rev × edit_rev × package_root × codec × residency A-D × device × context × concurrency × branch_caps)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct F12MatrixKey {
    pub model_rev: String,
    pub edit_rev: u64,
    pub package_root_digest: Digest,
    pub codec_id: String,
    pub residency_mode: ResidencyMode,
    pub device_target: String,
    pub context_tokens: u64,
    pub concurrency_slots: u32,
    pub branch_capabilities: Vec<String>,
}

impl F12MatrixKey {
    fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("F12MatrixKey.model_rev", &self.model_rev)?;
        validate_no_host_path("F12MatrixKey.model_rev", &self.model_rev)?;
        validate_non_empty_id("F12MatrixKey.codec_id", &self.codec_id)?;
        validate_no_host_path("F12MatrixKey.codec_id", &self.codec_id)?;
        validate_non_empty_id("F12MatrixKey.device_target", &self.device_target)?;
        validate_no_host_path("F12MatrixKey.device_target", &self.device_target)?;
        if self.package_root_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "F12MatrixKey::validate",
                "package_root_digest must be non-zero",
            ));
        }
        if self.context_tokens == 0 || self.concurrency_slots == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "F12MatrixKey::validate",
                "context_tokens and concurrency_slots must be >= 1",
            ));
        }
        for cap in &self.branch_capabilities {
            validate_non_empty_id("F12MatrixKey.branch_capabilities", cap)?;
            validate_no_host_path("F12MatrixKey.branch_capabilities", cap)?;
        }
        Ok(())
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.model_rev);
        enc.write_u64(self.edit_rev);
        enc.write_digest(&self.package_root_digest);
        enc.write_str(&self.codec_id);
        enc.write_u8(self.residency_mode.tag());
        enc.write_str(&self.device_target);
        enc.write_u64(self.context_tokens);
        enc.write_u32(self.concurrency_slots);
        enc.write_u64(self.branch_capabilities.len() as u64);
        for cap in &self.branch_capabilities {
            enc.write_str(cap);
        }
    }
}

/// Verified rollback anchor linked to canary & emergency rollback governance (`Q80`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackAnchor {
    pub anchor_id: String,
    pub package_root_digest: Digest,
    pub verified_cold_start: bool,
}

/// Single indexed release or research row inside [`F12ReleaseIndex`] (`Q80`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct F12IndexEntry {
    pub key: F12MatrixKey,
    pub profile: String,
    pub release_scope: ReleaseScope,
    pub receipt_id: String,
    pub candidate_sha256: Digest,
    pub evidence_origin: EvidenceOrigin,
    pub delta_nll_ci95_ub: f64,
    pub code_exec_drop_pp: f64,
    pub rollback_target_digest: Option<Digest>,
}

/// Out-of-tree `f12_index.json` release index strictly separating production (`R1/R3`) and
/// research (`R4/R5`) artifacts (`Q80`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct F12ReleaseIndex {
    pub schema: String,
    pub candidate_sha256: Digest,
    pub production_entries: Vec<F12IndexEntry>,
    pub research_entries: Vec<F12IndexEntry>,
    pub rollback_anchors: Vec<RollbackAnchor>,
    pub index_digest: Digest,
}

impl F12ReleaseIndex {
    /// Builds and strictly validates `f12_index.json` against local `quant/v1` receipts (`Q80`).
    pub fn build_and_verify(
        candidate_sha256: Digest,
        entries: &[F12IndexEntry],
        local_receipts: &[QuantVerifyReceipt],
        rollback_anchors: Vec<RollbackAnchor>,
    ) -> CoreResult<Self> {
        if candidate_sha256 == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "F12ReleaseIndex::build_and_verify",
                "candidate_sha256 must be non-zero",
            ));
        }
        if entries.is_empty() || local_receipts.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "F12ReleaseIndex::build_and_verify",
                "entries and local_receipts must be non-empty",
            ));
        }

        let mut receipt_map: BTreeMap<&str, &QuantVerifyReceipt> = BTreeMap::new();
        for r in local_receipts {
            r.validate()?;
            if r.candidate_sha256 != candidate_sha256 {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "cross-SHA receipt splicing rejected: receipt `{}` has {} != index {}",
                        r.receipt_id, r.candidate_sha256, candidate_sha256
                    ),
                ));
            }
            if receipt_map.insert(r.receipt_id.as_str(), r).is_some() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "F12ReleaseIndex::build_and_verify",
                    format!("duplicate receipt_id `{}` in local_receipts", r.receipt_id),
                ));
            }
        }

        let mut valid_anchors: BTreeSet<Digest> = BTreeSet::new();
        for anchor in &rollback_anchors {
            validate_non_empty_id("RollbackAnchor.anchor_id", &anchor.anchor_id)?;
            validate_no_host_path("RollbackAnchor.anchor_id", &anchor.anchor_id)?;
            if anchor.package_root_digest == Digest::zero() || !anchor.verified_cold_start {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "rollback anchor `{}` must have non-zero digest and verified_cold_start=true",
                        anchor.anchor_id
                    ),
                ));
            }
            valid_anchors.insert(anchor.package_root_digest);
        }

        let mut seen_keys: BTreeSet<F12MatrixKey> = BTreeSet::new();
        let mut production_entries = Vec::new();
        let mut research_entries = Vec::new();

        for entry in entries {
            entry.key.validate()?;
            validate_non_empty_id("F12IndexEntry.profile", &entry.profile)?;
            validate_no_host_path("F12IndexEntry.profile", &entry.profile)?;
            validate_non_empty_id("F12IndexEntry.receipt_id", &entry.receipt_id)?;
            validate_no_host_path("F12IndexEntry.receipt_id", &entry.receipt_id)?;

            if !entry.delta_nll_ci95_ub.is_finite() || !entry.code_exec_drop_pp.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` contains non-finite quality metrics",
                        entry.profile
                    ),
                ));
            }
            if entry.evidence_origin == EvidenceOrigin::ExternalModelCard {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` cites ExternalModelCard numbers instead of a local verified receipt",
                        entry.profile
                    ),
                ));
            }
            if entry.candidate_sha256 != candidate_sha256 {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "cross-SHA entry splicing rejected: entry `{}` has {} != {}",
                        entry.profile, entry.candidate_sha256, candidate_sha256
                    ),
                ));
            }
            let Some(linked_receipt) = receipt_map.get(entry.receipt_id.as_str()) else {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` references missing local receipt `{}`",
                        entry.profile, entry.receipt_id
                    ),
                ));
            };
            if linked_receipt.status != ReceiptStatus::Pass {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` links to non-PASS receipt `{}` ({:?})",
                        entry.profile, entry.receipt_id, linked_receipt.status
                    ),
                ));
            }
            if linked_receipt.evidence_level != EvidenceLevel::HardwareMeasured
                || linked_receipt.hardware.is_software_rasterizer
                || linked_receipt.hardware.queue_completions == 0
            {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` links to receipt `{}` with evidence_level={:?} (F12ReleaseIndex requires hardware_measured with queue_completions >= 1)",
                        entry.profile, entry.receipt_id, linked_receipt.evidence_level
                    ),
                ));
            }
            if linked_receipt.profile.as_deref() != Some(entry.profile.as_str()) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry profile `{}` does not match linked receipt `{}` profile `{:?}`",
                        entry.profile, entry.receipt_id, linked_receipt.profile
                    ),
                ));
            }
            if linked_receipt.package_root_digest != Some(entry.key.package_root_digest) {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` package_root_digest {} does not match linked receipt `{}` ({:?})",
                        entry.profile,
                        entry.key.package_root_digest,
                        entry.receipt_id,
                        linked_receipt.package_root_digest
                    ),
                ));
            }
            if linked_receipt.hardware.target_id != entry.key.device_target
                && linked_receipt.hardware.device_name != entry.key.device_target
            {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` device_target `{}` does not match linked receipt `{}` hardware (`{}` / `{}`)",
                        entry.profile,
                        entry.key.device_target,
                        entry.receipt_id,
                        linked_receipt.hardware.target_id,
                        linked_receipt.hardware.device_name
                    ),
                ));
            }
            let Some(ref qm) = linked_receipt.quality_metrics else {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` links to receipt `{}` without quality_metrics",
                        entry.profile, entry.receipt_id
                    ),
                ));
            };
            let Some(r_nll_ub) = qm.delta_nll_ci95_ub else {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` linked receipt `{}` missing delta_nll_ci95_ub",
                        entry.profile, entry.receipt_id
                    ),
                ));
            };
            let Some(r_code_drop) = qm.code_exec_drop_pp else {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` linked receipt `{}` missing code_exec_drop_pp",
                        entry.profile, entry.receipt_id
                    ),
                ));
            };
            if (r_nll_ub - entry.delta_nll_ci95_ub).abs() > 1e-9
                || (r_code_drop - entry.code_exec_drop_pp).abs() > 1e-9
            {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "F12ReleaseIndex::build_and_verify",
                    format!(
                        "entry `{}` metrics (nll_ub={}, code_drop={}) disagree with linked receipt `{}` (nll_ub={}, code_drop={})",
                        entry.profile,
                        entry.delta_nll_ci95_ub,
                        entry.code_exec_drop_pp,
                        entry.receipt_id,
                        r_nll_ub,
                        r_code_drop
                    ),
                ));
            }
            if !seen_keys.insert(entry.key.clone()) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "F12ReleaseIndex::build_and_verify",
                    "duplicate F12MatrixKey in release index",
                ));
            }

            let acc_drop_exceeds = qm
                .acc_drop_ci95_ub_pp
                .is_some_and(|v| !v.is_finite() || v > PROD_GATE_MAX_ACC_DROP_CI95_UB_PP);
            let exceeds_prod_gate = entry.delta_nll_ci95_ub > PROD_GATE_MAX_DELTA_NLL_CI95_UB
                || entry.code_exec_drop_pp > PROD_GATE_MAX_CODE_EXEC_DROP_PP
                || acc_drop_exceeds;

            match entry.release_scope {
                ReleaseScope::Production => {
                    if exceeds_prod_gate {
                        return Err(CoreError::quant(
                            QuantErrorCode::LossyNotAuthorized,
                            "F12ReleaseIndex::build_and_verify",
                            format!(
                                "profile `{}` exceeds production gate (delta_nll_ci95_ub={:.4}, code_exec_drop_pp={:.2}) and cannot be placed in production_entries",
                                entry.profile, entry.delta_nll_ci95_ub, entry.code_exec_drop_pp
                            ),
                        ));
                    }
                    if linked_receipt.release_scope != Some(ReleaseScope::Production) {
                        return Err(CoreError::quant(
                            QuantErrorCode::DomainMismatch,
                            "F12ReleaseIndex::build_and_verify",
                            format!(
                                "production entry `{}` cannot link to non-production receipt `{}` ({:?})",
                                entry.profile, entry.receipt_id, linked_receipt.release_scope
                            ),
                        ));
                    }
                    let rollback_dig = entry.rollback_target_digest.ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "F12ReleaseIndex::build_and_verify",
                            format!(
                                "production entry `{}` missing mandatory rollback_target_digest",
                                entry.profile
                            ),
                        )
                    })?;
                    if !valid_anchors.contains(&rollback_dig) {
                        return Err(CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "F12ReleaseIndex::build_and_verify",
                            format!(
                                "production entry `{}` rollback_target_digest {} not found in verified rollback_anchors",
                                entry.profile, rollback_dig
                            ),
                        ));
                    }
                    production_entries.push(entry.clone());
                }
                ReleaseScope::Research => {
                    research_entries.push(entry.clone());
                }
                ReleaseScope::StaticGate => {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "F12ReleaseIndex::build_and_verify",
                        "static_gate entries do not belong in F12ReleaseIndex runtime table",
                    ));
                }
            }
        }

        production_entries.sort_by(|a, b| a.key.cmp(&b.key));
        research_entries.sort_by(|a, b| a.key.cmp(&b.key));

        let mut enc = CanonicalEncoder::new();
        enc.write_str(F12_RELEASE_INDEX_SCHEMA);
        enc.write_digest(&candidate_sha256);
        enc.write_u64(production_entries.len() as u64);
        for e in &production_entries {
            e.key.canonical_encode(&mut enc);
            enc.write_str(&e.profile);
            enc.write_str(&e.receipt_id);
            enc.write_finite_f64(e.delta_nll_ci95_ub)?;
            enc.write_finite_f64(e.code_exec_drop_pp)?;
        }
        enc.write_u64(research_entries.len() as u64);
        for e in &research_entries {
            e.key.canonical_encode(&mut enc);
            enc.write_str(&e.profile);
            enc.write_str(&e.receipt_id);
            enc.write_finite_f64(e.delta_nll_ci95_ub)?;
            enc.write_finite_f64(e.code_exec_drop_pp)?;
        }
        let index_digest = enc.finish_domain(F12_RELEASE_INDEX_DOMAIN);

        Ok(Self {
            schema: F12_RELEASE_INDEX_SCHEMA.to_string(),
            candidate_sha256,
            production_entries,
            research_entries,
            rollback_anchors,
            index_digest,
        })
    }
}

/// Third-party open-source license attribution record audited by [`EvidenceAuditBundle`] (`Q64`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseAttribution {
    pub component_name: String,
    pub spdx_license: String,
    pub copyright_holder: String,
    pub notice_included: bool,
}

impl LicenseAttribution {
    fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("LicenseAttribution.component_name", &self.component_name)?;
        validate_no_host_path("LicenseAttribution.component_name", &self.component_name)?;
        validate_non_empty_id("LicenseAttribution.spdx_license", &self.spdx_license)?;
        validate_no_host_path("LicenseAttribution.spdx_license", &self.spdx_license)?;
        validate_non_empty_id(
            "LicenseAttribution.copyright_holder",
            &self.copyright_holder,
        )?;
        validate_no_host_path(
            "LicenseAttribution.copyright_holder",
            &self.copyright_holder,
        )?;
        if !self.notice_included {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "LicenseAttribution::validate",
                format!(
                    "third-party component `{}` ({}) is missing required license notice attribution",
                    self.component_name, self.spdx_license
                ),
            ));
        }
        Ok(())
    }
}

/// Complete out-of-tree evidence & release audit bundle (`Q64`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EvidenceAuditBundle {
    pub candidate_sha256: Digest,
    pub out_of_tree_release_ref: String,
    pub receipts: Vec<QuantVerifyReceipt>,
    pub ablation_archives: BTreeMap<AblationId, Vec<ParetoPoint>>,
    pub third_party_licenses: Vec<LicenseAttribution>,
    pub f12_index: Option<F12ReleaseIndex>,
    pub rollback_drill_verified_without_private_key: bool,
    pub bundle_digest: Digest,
}

impl EvidenceAuditBundle {
    /// Audits cross-SHA integrity, anti-simulation rules, host-path hygiene, full `E01`–`E07`
    /// ablation archival, third-party SPDX license attribution, and keyless rollback drills (`Q64`).
    pub fn audit_and_seal(
        candidate_sha256: Digest,
        out_of_tree_release_ref: impl Into<String>,
        receipts: Vec<QuantVerifyReceipt>,
        ablation_archives: BTreeMap<AblationId, Vec<ParetoPoint>>,
        third_party_licenses: Vec<LicenseAttribution>,
        f12_index: Option<F12ReleaseIndex>,
        rollback_drill_verified_without_private_key: bool,
    ) -> CoreResult<Self> {
        let out_of_tree_release_ref = out_of_tree_release_ref.into();
        if candidate_sha256 == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "EvidenceAuditBundle::audit_and_seal",
                "candidate_sha256 must be non-zero",
            ));
        }
        validate_non_empty_id("out_of_tree_release_ref", &out_of_tree_release_ref)?;
        validate_no_host_path("out_of_tree_release_ref", &out_of_tree_release_ref)?;

        if receipts.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "EvidenceAuditBundle::audit_and_seal",
                "evidence bundle must contain at least one verified receipt",
            ));
        }
        let mut seen_receipt_ids = BTreeSet::new();
        for receipt in &receipts {
            if receipt.candidate_sha256 != candidate_sha256 {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "EvidenceAuditBundle::audit_and_seal",
                    format!(
                        "cross-SHA receipt splicing detected: receipt `{}` has {} != bundle {}",
                        receipt.receipt_id, receipt.candidate_sha256, candidate_sha256
                    ),
                ));
            }
            receipt.validate()?;
            if !seen_receipt_ids.insert(receipt.receipt_id.clone()) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "EvidenceAuditBundle::audit_and_seal",
                    format!("duplicate receipt_id `{}` in bundle", receipt.receipt_id),
                ));
            }
        }

        for ablation in AblationId::ALL {
            let Some(points) = ablation_archives.get(&ablation) else {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "EvidenceAuditBundle::audit_and_seal",
                    format!("missing required ablation archive {}", ablation.as_str()),
                ));
            };
            if points.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "EvidenceAuditBundle::audit_and_seal",
                    format!("ablation archive {} must be non-empty", ablation.as_str()),
                ));
            }
            for p in points {
                p.validate()?;
            }
        }

        if third_party_licenses.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "EvidenceAuditBundle::audit_and_seal",
                "third_party_licenses attribution table must be non-empty",
            ));
        }
        for lic in &third_party_licenses {
            lic.validate()?;
        }

        if !rollback_drill_verified_without_private_key {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "EvidenceAuditBundle::audit_and_seal",
                "keyless rollback drill must be verified before sealing evidence bundle",
            ));
        }

        if let Some(ref idx) = f12_index {
            if idx.candidate_sha256 != candidate_sha256 {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "EvidenceAuditBundle::audit_and_seal",
                    format!(
                        "cross-SHA F12ReleaseIndex mismatch: {} != {}",
                        idx.candidate_sha256, candidate_sha256
                    ),
                ));
            }
            let mut combined =
                Vec::with_capacity(idx.production_entries.len() + idx.research_entries.len());
            combined.extend(idx.production_entries.iter().cloned());
            combined.extend(idx.research_entries.iter().cloned());
            let rebuilt = F12ReleaseIndex::build_and_verify(
                candidate_sha256,
                &combined,
                &receipts,
                idx.rollback_anchors.clone(),
            )?;
            if rebuilt.index_digest != idx.index_digest {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "EvidenceAuditBundle::audit_and_seal",
                    format!(
                        "tampered F12ReleaseIndex index_digest: claimed {} != recomputed {}",
                        idx.index_digest, rebuilt.index_digest
                    ),
                ));
            }
        }

        let mut enc = CanonicalEncoder::new();
        enc.write_digest(&candidate_sha256);
        enc.write_str(&out_of_tree_release_ref);
        enc.write_u64(receipts.len() as u64);
        for r in &receipts {
            r.canonical_encode(&mut enc)?;
        }
        for (ablation, points) in &ablation_archives {
            enc.write_u8(ablation.tag());
            enc.write_u64(points.len() as u64);
            for p in points {
                enc.write_str(&p.label);
                enc.write_finite_f64(p.bpw_package)?;
                enc.write_finite_f64(p.delta_nll_ci95_ub)?;
            }
        }
        enc.write_u64(third_party_licenses.len() as u64);
        for lic in &third_party_licenses {
            enc.write_str(&lic.component_name);
            enc.write_str(&lic.spdx_license);
        }
        if let Some(ref idx) = f12_index {
            enc.write_u8(1);
            enc.write_digest(&idx.index_digest);
        } else {
            enc.write_u8(0);
        }
        enc.write_bool(rollback_drill_verified_without_private_key);
        let bundle_digest = enc.finish_domain(EVIDENCE_AUDIT_BUNDLE_DOMAIN);

        Ok(Self {
            candidate_sha256,
            out_of_tree_release_ref,
            receipts,
            ablation_archives,
            third_party_licenses,
            f12_index,
            rollback_drill_verified_without_private_key,
            bundle_digest,
        })
    }
}
