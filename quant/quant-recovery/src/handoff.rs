//! A → B modular supernet handoff (`AHandoffManifest`, `tv-handoff/v1`, `Q41`, §10).
//!
//! Validates approved multi-precision variant pools, blocks unapproved variant sampling and unseen
//! combination leakage during B-side supernet training, blocks `sealed`/`holdout`/`test`/`blind`
//! splits in `data_roles` (`HOLDOUT_EXPOSED`, exit 32), and materializes & verifies parent-free
//! Standalone `TVQPACK` subnets that operate with the parent supernet deleted.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tensvode_quant_calibration::{SplitRole, guard_calibration_split};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};
use tensvode_quant_ir::{
    UNIFIED_HANDOFF_SCHEMA_V1, UnifiedApprovedVariant, UnifiedHandoffManifest,
    validate_no_host_path, validate_non_empty_id,
};
use tensvode_quant_pack::{
    AlignmentTier, ENGRAM_PAGES_CAPABILITY, EngramShardSource, PackageBuilder,
    SealedPackageSummary, VerifiedPackageHandle,
};

/// Required schema string for [`AHandoffManifest`] (`Q41`).
pub const HANDOFF_SCHEMA_V1: &str = UNIFIED_HANDOFF_SCHEMA_V1;
/// Canonical `TVQ1:` domain tag for [`AHandoffManifest`] digests (`Q41`).
pub const HANDOFF_MANIFEST_DOMAIN: &str = "a_handoff_manifest";
/// Canonical `TVQ1:` domain tag for extracted standalone subnet binding IDs (`Q41`).
pub const SUBNET_BINDING_DOMAIN: &str = "subnet_binding";

/// Single A-side approved precision variant with real measured device cost (`Q41`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApprovedVariantEntry {
    pub param_key_id: String,
    pub variant_id: Digest,
    pub format_id: String,
    pub bpw_x100: u32,
    pub measured_latency_us: u64,
    pub measured_bytes: u64,
    pub device_fingerprint: String,
}

impl ApprovedVariantEntry {
    /// Validates identifier hygiene, non-zero digest, and positive storage/rate fields.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("ApprovedVariantEntry.param_key_id", &self.param_key_id)?;
        validate_no_host_path("ApprovedVariantEntry.param_key_id", &self.param_key_id)?;
        validate_non_empty_id("ApprovedVariantEntry.format_id", &self.format_id)?;
        validate_no_host_path("ApprovedVariantEntry.format_id", &self.format_id)?;
        validate_non_empty_id(
            "ApprovedVariantEntry.device_fingerprint",
            &self.device_fingerprint,
        )?;
        validate_no_host_path(
            "ApprovedVariantEntry.device_fingerprint",
            &self.device_fingerprint,
        )?;
        if self.variant_id == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "ApprovedVariantEntry::validate",
                format!("variant for `{}` has zero variant_id", self.param_key_id),
            ));
        }
        if self.bpw_x100 == 0 || self.measured_bytes == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ApprovedVariantEntry::validate",
                format!(
                    "variant `{}` must have positive bpw_x100 and measured_bytes",
                    self.param_key_id
                ),
            ));
        }
        Ok(())
    }

    /// Canonical selector string `"<param_key_id>@<variant_id_hex>"`.
    #[must_use]
    pub fn selector(&self) -> String {
        AHandoffManifest::variant_selector(&self.param_key_id, self.variant_id)
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.param_key_id);
        enc.write_digest(&self.variant_id);
        enc.write_str(&self.format_id);
        enc.write_u32(self.bpw_x100);
        enc.write_u64(self.measured_latency_us);
        enc.write_u64(self.measured_bytes);
        enc.write_str(&self.device_fingerprint);
    }
}

/// A → B modular supernet handoff contract (`tv-handoff/v1`, `Q41`, §10).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AHandoffManifest {
    pub schema: String,
    pub base_package_digest: Digest,
    pub approved_variants: Vec<ApprovedVariantEntry>,
    pub allowed_subnet_combinations: Vec<Vec<String>>,
    pub unseen_combination_ids: BTreeSet<String>,
    pub data_roles: BTreeMap<String, String>,
    /// Optional per-layer bidirectional `SurgeryMap` expert `new_to_old` mappings (`A2-H8`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub surgery_map: BTreeMap<String, Vec<u32>>,
}

impl AHandoffManifest {
    /// Formats a canonical variant selector string `"<param_key_id>@<variant_id_hex>"`.
    #[must_use]
    pub fn variant_selector(param_key_id: &str, variant_id: Digest) -> String {
        format!("{param_key_id}@{}", variant_id.to_hex())
    }

    /// Computes a canonical deterministic combination ID from a slice of variant selectors.
    #[must_use]
    pub fn canonical_combination_id(selectors: &[String]) -> String {
        selectors.join("|")
    }

    /// Computes the canonical `TVQ1:a_handoff_manifest` digest.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_str(&self.schema);
        enc.write_digest(&self.base_package_digest);
        enc.write_u64(self.approved_variants.len() as u64);
        for v in &self.approved_variants {
            v.canonical_encode(&mut enc);
        }
        enc.write_u64(self.allowed_subnet_combinations.len() as u64);
        for combo in &self.allowed_subnet_combinations {
            enc.write_u64(combo.len() as u64);
            for sel in combo {
                enc.write_str(sel);
            }
        }
        enc.write_u64(self.unseen_combination_ids.len() as u64);
        for id in &self.unseen_combination_ids {
            enc.write_str(id);
        }
        enc.write_u64(self.data_roles.len() as u64);
        for (k, v) in &self.data_roles {
            enc.write_str(k);
            enc.write_str(v);
        }
        if !self.surgery_map.is_empty() {
            enc.write_u64(self.surgery_map.len() as u64);
            for (layer_key, new_to_old) in &self.surgery_map {
                enc.write_str(layer_key);
                enc.write_u64(new_to_old.len() as u64);
                for &orig in new_to_old {
                    enc.write_u32(orig);
                }
            }
        }
        enc.finish_domain(HANDOFF_MANIFEST_DOMAIN)
    }

    /// Validates schema version, approved variant uniqueness, forbidden `sealed`/`holdout`/`test`/`blind`
    /// data-role isolation (`HOLDOUT_EXPOSED`, exit 32), approved membership of every allowed subnet
    /// combination, and strict disjointness from `unseen_combination_ids`.
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != HANDOFF_SCHEMA_V1 {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "AHandoffManifest::validate",
                format!(
                    "unsupported handoff schema `{}`; expected `{HANDOFF_SCHEMA_V1}`",
                    self.schema
                ),
            ));
        }
        if self.base_package_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "AHandoffManifest::validate",
                "base_package_digest must be non-zero",
            ));
        }
        for (role_key, split_val) in &self.data_roles {
            guard_calibration_split(role_key, SplitRole::Train)?;
            guard_calibration_split(split_val, SplitRole::Train)?;
        }
        if self.approved_variants.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "AHandoffManifest::validate",
                "approved_variants must be non-empty",
            ));
        }

        let mut approved_index: BTreeMap<Digest, BTreeSet<&str>> = BTreeMap::new();
        for entry in &self.approved_variants {
            entry.validate()?;
            let set = approved_index.entry(entry.variant_id).or_default();
            if !set.insert(entry.param_key_id.as_str()) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "AHandoffManifest::validate",
                    format!(
                        "duplicate approved variant ({}, {})",
                        entry.param_key_id, entry.variant_id
                    ),
                ));
            }
        }

        if self.allowed_subnet_combinations.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "AHandoffManifest::validate",
                "allowed_subnet_combinations must be non-empty",
            ));
        }
        for unseen in &self.unseen_combination_ids {
            validate_non_empty_id("AHandoffManifest.unseen_combination_ids", unseen)?;
            validate_no_host_path("AHandoffManifest.unseen_combination_ids", unseen)?;
        }

        for combo in &self.allowed_subnet_combinations {
            if combo.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "AHandoffManifest::validate",
                    "allowed_subnet_combinations entry must be non-empty",
                ));
            }
            let mut normalized = Vec::with_capacity(combo.len());
            for sel in combo {
                let (pk, vid) = resolve_selector(sel, &approved_index)?;
                normalized.push(Self::variant_selector(pk, vid));
            }
            let raw_id = Self::canonical_combination_id(combo);
            let norm_id = Self::canonical_combination_id(&normalized);
            normalized.sort();
            let sorted_id = Self::canonical_combination_id(&normalized);
            if self.unseen_combination_ids.contains(&raw_id)
                || self.unseen_combination_ids.contains(&norm_id)
                || self.unseen_combination_ids.contains(&sorted_id)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "AHandoffManifest::validate",
                    format!(
                        "allowed subnet combination `{norm_id}` collides with unseen_combination_ids"
                    ),
                ));
            }
        }
        for (layer_key, new_to_old) in &self.surgery_map {
            validate_non_empty_id("AHandoffManifest.surgery_map", layer_key)?;
            validate_no_host_path("AHandoffManifest.surgery_map", layer_key)?;
            if new_to_old.is_empty() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "AHandoffManifest::validate",
                    format!("surgery_map entry `{layer_key}` must be non-empty"),
                ));
            }
            let mut seen_orig = BTreeSet::new();
            for &orig in new_to_old {
                if !seen_orig.insert(orig) {
                    return Err(CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "AHandoffManifest::validate",
                        format!(
                            "surgery_map entry `{layer_key}` has non-bijective duplicate expert id {orig}"
                        ),
                    ));
                }
            }
        }
        self.to_unified_handoff_unchecked().validate()?;
        Ok(())
    }

    /// Projects this quantization supernet [`AHandoffManifest`] into the single authoritative
    /// [`UnifiedHandoffManifest`] (`"tv-handoff/v1"`) shared across `tv-train handoff`,
    /// `tv-train quant-handoff`, and PRX joint regression.
    #[must_use]
    pub fn to_unified_handoff_unchecked(&self) -> UnifiedHandoffManifest {
        let approved_variants = self
            .approved_variants
            .iter()
            .map(|v| UnifiedApprovedVariant {
                param_key_id: v.param_key_id.clone(),
                variant_id_hex: v.variant_id.to_hex(),
                format_id: v.format_id.clone(),
                bpw_x100: v.bpw_x100,
                measured_latency_us: v.measured_latency_us,
                measured_bytes: v.measured_bytes,
                device_fingerprint: v.device_fingerprint.clone(),
            })
            .collect();
        UnifiedHandoffManifest {
            schema: self.schema.clone(),
            base_digest_hex: self.base_package_digest.to_hex(),
            family: "quant_supernet".to_string(),
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            status: "research_ready".to_string(),
            data_roles: self.data_roles.clone(),
            approved_variants,
            allowed_subnet_combinations: self.allowed_subnet_combinations.clone(),
            unseen_combination_ids: self.unseen_combination_ids.clone(),
            surgery_map: self.surgery_map.clone(),
            compose_graph_sha256: None,
            jev_head_sha256: None,
            abliteration_patch_sha256: None,
        }
    }

    /// Validates and projects this manifest to [`UnifiedHandoffManifest`] (`"tv-handoff/v1"`).
    pub fn to_unified_handoff(&self) -> CoreResult<UnifiedHandoffManifest> {
        self.validate()?;
        Ok(self.to_unified_handoff_unchecked())
    }

    /// Reconstructs a validated quantization [`AHandoffManifest`] from a [`UnifiedHandoffManifest`].
    pub fn from_unified_handoff(unified: &UnifiedHandoffManifest) -> CoreResult<Self> {
        unified.validate()?;
        let base_package_digest = Digest::from_hex(&unified.base_digest_hex)?;
        let mut approved_variants = Vec::with_capacity(unified.approved_variants.len());
        for v in &unified.approved_variants {
            approved_variants.push(ApprovedVariantEntry {
                param_key_id: v.param_key_id.clone(),
                variant_id: Digest::from_hex(&v.variant_id_hex)?,
                format_id: v.format_id.clone(),
                bpw_x100: v.bpw_x100,
                measured_latency_us: v.measured_latency_us,
                measured_bytes: v.measured_bytes,
                device_fingerprint: v.device_fingerprint.clone(),
            });
        }
        let manifest = Self {
            schema: unified.schema.clone(),
            base_package_digest,
            approved_variants,
            allowed_subnet_combinations: unified.allowed_subnet_combinations.clone(),
            unseen_combination_ids: unified.unseen_combination_ids.clone(),
            data_roles: unified.data_roles.clone(),
            surgery_map: unified.surgery_map.clone(),
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Checks that `(param_key_id, variant_id)` is present in `approved_variants`.
    pub fn validate_variant_approved(
        &self,
        param_key_id: &str,
        variant_id: Digest,
    ) -> CoreResult<&ApprovedVariantEntry> {
        self.approved_variants
            .iter()
            .find(|e| e.param_key_id == param_key_id && e.variant_id == variant_id)
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "AHandoffManifest::validate_variant_approved",
                    format!("unapproved variant ({param_key_id}, {variant_id}) rejected"),
                )
            })
    }

    /// Enforces B-side supernet training isolation (`Q41`).
    pub fn validate_supernet_training_sample(
        &self,
        combination_id: &str,
        selected_variants: &[(String, Digest)],
    ) -> CoreResult<()> {
        self.validate()?;
        validate_non_empty_id("combination_id", combination_id)?;
        validate_no_host_path("combination_id", combination_id)?;
        if selected_variants.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "AHandoffManifest::validate_supernet_training_sample",
                "selected_variants must be non-empty",
            ));
        }
        if self.unseen_combination_ids.contains(combination_id) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "AHandoffManifest::validate_supernet_training_sample",
                format!("training on unseen combination `{combination_id}` is strictly forbidden"),
            ));
        }

        let mut sample_selectors = Vec::with_capacity(selected_variants.len());
        let mut sample_set: BTreeSet<(String, Digest)> = BTreeSet::new();
        for (param_key_id, variant_id) in selected_variants {
            let _ = self.validate_variant_approved(param_key_id, *variant_id)?;
            sample_selectors.push(Self::variant_selector(param_key_id, *variant_id));
            if !sample_set.insert((param_key_id.clone(), *variant_id)) {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "AHandoffManifest::validate_supernet_training_sample",
                    format!("duplicate variant ({param_key_id}, {variant_id}) in training sample"),
                ));
            }
        }

        let direct_id = Self::canonical_combination_id(&sample_selectors);
        sample_selectors.sort();
        let sorted_id = Self::canonical_combination_id(&sample_selectors);
        if self.unseen_combination_ids.contains(&direct_id)
            || self.unseen_combination_ids.contains(&sorted_id)
        {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "AHandoffManifest::validate_supernet_training_sample",
                format!("training sample `{direct_id}` matches unseen_combination_ids"),
            ));
        }

        let mut approved_index: BTreeMap<Digest, BTreeSet<&str>> = BTreeMap::new();
        for e in &self.approved_variants {
            approved_index
                .entry(e.variant_id)
                .or_default()
                .insert(e.param_key_id.as_str());
        }

        let matched = self.allowed_subnet_combinations.iter().any(|combo| {
            let mut combo_set: BTreeSet<(String, Digest)> = BTreeSet::new();
            for sel in combo {
                let Ok((pk, vid)) = resolve_selector(sel, &approved_index) else {
                    return false;
                };
                combo_set.insert((pk.to_owned(), vid));
            }
            combo_set == sample_set
        });
        if !matched {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "AHandoffManifest::validate_supernet_training_sample",
                format!(
                    "combination `{combination_id}` ({direct_id}) is not in allowed_subnet_combinations"
                ),
            ));
        }
        Ok(())
    }

    /// Extracts a parent-free Standalone `TVQPACK` subnet package from a verified supernet
    /// package directory (`Q41`, `Q17`, `Q74`).
    #[allow(clippy::too_many_arguments)]
    pub fn extract_standalone_subnet_package(
        &self,
        supernet_package_dir: &Path,
        selected_variants: &[(String, Digest)],
        out_subnet_dir: &Path,
        supported_caps: &BTreeSet<String>,
        trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
        cancel: Option<&CancelToken>,
    ) -> CoreResult<SealedPackageSummary> {
        extract_standalone_subnet_package(
            self,
            supernet_package_dir,
            selected_variants,
            out_subnet_dir,
            supported_caps,
            trusted_pubkeys,
            cancel,
        )
    }
}

fn resolve_selector<'a>(
    selector: &str,
    approved_index: &BTreeMap<Digest, BTreeSet<&'a str>>,
) -> CoreResult<(&'a str, Digest)> {
    validate_non_empty_id("AHandoffManifest.selector", selector)?;
    validate_no_host_path("AHandoffManifest.selector", selector)?;
    if let Some((pk, hex)) = selector.split_once('@') {
        let vid = Digest::from_hex(hex).map_err(|_| {
            CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "AHandoffManifest::resolve_selector",
                format!("invalid variant digest hex in selector `{selector}`"),
            )
        })?;
        if let Some(params) = approved_index.get(&vid)
            && let Some(&matched_pk) = params.get(pk)
        {
            return Ok((matched_pk, vid));
        }
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "AHandoffManifest::resolve_selector",
            format!("selector `{selector}` references unapproved variant"),
        ));
    }
    let vid = Digest::from_hex(selector).map_err(|_| {
        CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "AHandoffManifest::resolve_selector",
            format!("unapproved or malformed variant selector `{selector}`"),
        )
    })?;
    let Some(params) = approved_index.get(&vid) else {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "AHandoffManifest::resolve_selector",
            format!("variant digest `{vid}` is not in approved_variants"),
        ));
    };
    if params.len() != 1 {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "AHandoffManifest::resolve_selector",
            format!("bare variant digest `{vid}` is ambiguous across multiple param_key_ids"),
        ));
    }
    let Some(&pk) = params.iter().next() else {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "AHandoffManifest::resolve_selector",
            format!("variant digest `{vid}` has no bound param_key_id"),
        ));
    };
    Ok((pk, vid))
}

/// Extracts a parent-free Standalone `TVQPACK` subnet package from a verified supernet `TVQPACK`
/// containing only the selected approved variants (`Q41`, `Q17`, `Q74`).
#[allow(clippy::too_many_arguments)]
pub fn extract_standalone_subnet_package(
    manifest: &AHandoffManifest,
    supernet_package_dir: &Path,
    selected_variants: &[(String, Digest)],
    out_subnet_dir: &Path,
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    cancel: Option<&CancelToken>,
) -> CoreResult<SealedPackageSummary> {
    if let Some(tok) = cancel {
        tok.check("extract_standalone_subnet_package")?;
    }
    manifest.validate()?;
    if selected_variants.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "extract_standalone_subnet_package",
            "selected_variants must be non-empty",
        ));
    }

    let required_params: BTreeSet<&str> = manifest
        .approved_variants
        .iter()
        .map(|e| e.param_key_id.as_str())
        .collect();
    let mut target_set: BTreeSet<(String, Digest)> = BTreeSet::new();
    let mut selected_params: BTreeSet<&str> = BTreeSet::new();
    for (param_key_id, variant_id) in selected_variants {
        let _ = manifest.validate_variant_approved(param_key_id, *variant_id)?;
        if !selected_params.insert(param_key_id.as_str()) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "extract_standalone_subnet_package",
                format!("duplicate variant selection for param_key_id `{param_key_id}`"),
            ));
        }
        target_set.insert((param_key_id.clone(), *variant_id));
    }
    if selected_params != required_params {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "extract_standalone_subnet_package",
            format!(
                "subnet binding closure incomplete: selected {} of {} required parameters",
                selected_params.len(),
                required_params.len()
            ),
        ));
    }

    let require_sig = !trusted_pubkeys.is_empty();
    let mut supernet = VerifiedPackageHandle::open_and_verify(
        supernet_package_dir,
        supported_caps,
        trusted_pubkeys,
        require_sig,
    )?;
    if supernet.root_digest() != manifest.base_package_digest {
        return Err(CoreError::quant(
            QuantErrorCode::MerkleVerifyFailed,
            "extract_standalone_subnet_package",
            format!(
                "supernet package root_digest {} != manifest base_package_digest {}",
                supernet.root_digest(),
                manifest.base_package_digest
            ),
        ));
    }

    let shard_alignments: BTreeMap<u64, AlignmentTier> = supernet
        .manifest()
        .shards
        .iter()
        .map(|s| Ok((s.shard_id, AlignmentTier::from_u64(s.alignment)?)))
        .collect::<CoreResult<BTreeMap<_, _>>>()?;

    let matching_records: Vec<_> = supernet
        .qidx()
        .records()
        .iter()
        .filter(|rec| target_set.contains(&(rec.param_key_id.clone(), rec.variant_id)))
        .cloned()
        .collect();

    let mut found_variants: BTreeSet<(String, Digest)> = BTreeSet::new();
    let mut enc = CanonicalEncoder::new();
    enc.write_digest(&manifest.base_package_digest);
    enc.write_u64(target_set.len() as u64);
    for (pk, vid) in &target_set {
        enc.write_str(pk);
        enc.write_digest(vid);
    }
    let subnet_binding_id = enc.finish_domain(SUBNET_BINDING_DOMAIN);

    let sm = supernet.manifest().clone();
    let has_engram = !sm.engram_page_tables.is_empty();
    let mut builder = PackageBuilder::new(
        sm.model_family,
        sm.source_model_rev,
        sm.graph_ref,
        subnet_binding_id,
    );
    for cap in sm.required_capabilities {
        if cap == ENGRAM_PAGES_CAPABILITY && !has_engram {
            continue;
        }
        builder.with_capability(cap);
    }
    for branch in sm.excluded_branches {
        builder.with_excluded_branch(branch);
    }
    // Stream-preserve Engram tables from supernet without materializing tables in RAM (A2-H8, A2-C4).
    for tbl in &sm.engram_page_tables {
        builder.add_engram_source(EngramShardSource::PagedTvpFile {
            layer_id: tbl.layer_id,
            row_count: tbl.row_count,
            page_bytes: tbl.page_bytes,
            source_package_dir: supernet.package_dir().to_path_buf(),
            source_rel_path: tbl.relative_path.clone(),
            source_shard_id: tbl.shard_id,
            expected_small_page_root: tbl.small_page_root,
        });
    }

    for rec in matching_records {
        let tier = shard_alignments
            .get(&rec.shard_id)
            .copied()
            .unwrap_or(AlignmentTier::Regular64);
        let payload = supernet.read_verified_record(&rec, cancel)?;
        found_variants.insert((rec.param_key_id.clone(), rec.variant_id));
        builder.add_segment(rec.key(), tier, payload);
    }

    if found_variants != target_set {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "extract_standalone_subnet_package",
            "one or more selected approved variants had no segments in the supernet package",
        ));
    }

    builder.seal(out_subnet_dir, cancel)
}

/// Verifies that an extracted subnet `TVQPACK` is 100% standalone (`parent_dependency == None`),
/// passes full 4 MiB Merkle verification, and serves every expected variant segment with the
/// parent supernet completely absent (`Q41`).
pub fn verify_standalone_subnet_without_parent(
    subnet_dir: &Path,
    expected_variants: &[(String, Digest)],
    supported_caps: &BTreeSet<String>,
    trusted_pubkeys: &BTreeMap<String, [u8; 32]>,
    cancel: Option<&CancelToken>,
) -> CoreResult<Digest> {
    if expected_variants.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "verify_standalone_subnet_without_parent",
            "expected_variants must be non-empty",
        ));
    }
    let require_sig = !trusted_pubkeys.is_empty();
    let mut handle = VerifiedPackageHandle::open_and_verify(
        subnet_dir,
        supported_caps,
        trusted_pubkeys,
        require_sig,
    )?;
    if handle.manifest().parent_dependency.is_some() {
        return Err(CoreError::quant(
            QuantErrorCode::ClosureIncomplete,
            "verify_standalone_subnet_without_parent",
            "extracted subnet package must be parent-free Standalone (parent_dependency must be None)",
        ));
    }
    handle.verify_all_shards_full(cancel)?;

    let records = handle.qidx().records().to_vec();
    let mut present: BTreeSet<(String, Digest)> = BTreeSet::new();
    for rec in &records {
        let _payload = handle.read_verified_record(rec, cancel)?;
        present.insert((rec.param_key_id.clone(), rec.variant_id));
    }
    for (pk, vid) in expected_variants {
        if !present.contains(&(pk.clone(), *vid)) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "verify_standalone_subnet_without_parent",
                format!("expected standalone subnet variant ({pk}, {vid}) missing"),
            ));
        }
    }
    Ok(handle.root_digest())
}
