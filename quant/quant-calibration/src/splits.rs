//! Four-split source-clustered leakage guard (`Q20`, §8.1).
//!
//! Enforces physical source-cluster isolation across `train`, `calib`, `dev_select`, and
//! `sealed_holdout`, and hard-fails with `HOLDOUT_EXPOSED (exit 32)` whenever calibration,
//! codebook training, or solver selection attempts to touch `SealedHoldout` or any split
//! whose name references `sealed`, `holdout`, `test`, or `blind`.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Stable CLI exit code for `ResearchErrorCode::HoldoutExposed` (§8.1, `Q20`).
pub const HOLDOUT_EXPOSED_EXIT_CODE: u8 = 32;

/// Canonical `TVQ1:` domain tag for frozen 4-split manifest digests.
pub const SPLIT_MANIFEST_DOMAIN: &str = "split_manifest";

const ERR_HOLDOUT_EXPOSED_SPLIT: &str = "HOLDOUT_EXPOSED (exit 32): calibration, codebook training, or solver selection attempted to access sealed/holdout/test/blind split";
const ERR_HOLDOUT_EXPOSED_CLUSTER: &str =
    "HOLDOUT_EXPOSED (exit 32): source_cluster_id leaked across sealed_holdout split boundary";

/// The four mutually disjoint data split roles required by §8.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SplitRole {
    /// Codebook training, recovery training, and QAT.
    Train,
    /// PTQ activation moments, AWQ, GPTQ, and reverse-LDLQ Hessian collection.
    Calib,
    /// MCKP budget selection and early stopping.
    DevSelect,
    /// One-shot pre-release blind evaluation; strictly forbidden during calibration/selection.
    SealedHoldout,
}

impl SplitRole {
    /// Canonical lowercase role string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Calib => "calib",
            Self::DevSelect => "dev_select",
            Self::SealedHoldout => "sealed_holdout",
        }
    }

    /// Canonical 1-byte discriminant for `TVQ1:` hashing.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Train => 0,
            Self::Calib => 1,
            Self::DevSelect => 2,
            Self::SealedHoldout => 3,
        }
    }

    /// Returns `true` if this role must never be accessed by calibration, training, or selection.
    #[must_use]
    pub const fn is_forbidden_for_calibration(self) -> bool {
        matches!(self, Self::SealedHoldout)
    }
}

/// Single corpus sample annotated with its deduplication source cluster ID and domain.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SplitSample {
    pub sample_id: String,
    pub source_cluster_id: String,
    pub domain: String,
    pub token_count: usize,
}

impl SplitSample {
    /// Validates non-empty clean identifiers and positive token count.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id("SplitSample.sample_id", &self.sample_id)?;
        validate_no_host_path("SplitSample.sample_id", &self.sample_id)?;
        validate_non_empty_id("SplitSample.source_cluster_id", &self.source_cluster_id)?;
        validate_no_host_path("SplitSample.source_cluster_id", &self.source_cluster_id)?;
        validate_non_empty_id("SplitSample.domain", &self.domain)?;
        validate_no_host_path("SplitSample.domain", &self.domain)?;
        if self.token_count == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SplitSample::validate",
                format!("sample `{}` must have token_count >= 1", self.sample_id),
            ));
        }
        Ok(())
    }

    fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.sample_id);
        enc.write_str(&self.source_cluster_id);
        enc.write_str(&self.domain);
        enc.write_u64(self.token_count as u64);
    }
}

/// Frozen 4-split source-cluster-disjoint calibration manifest (`Q20`, §8.1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitManifest {
    pub splits: BTreeMap<SplitRole, Vec<SplitSample>>,
    pub manifest_sha256: Digest,
}

impl SplitManifest {
    /// Constructs, canonicalizes, validates zero cross-split `source_cluster_id` overlap,
    /// and seals a [`SplitManifest`] with a deterministic `TVQ1:split_manifest` SHA-256 digest.
    pub fn build(mut splits: BTreeMap<SplitRole, Vec<SplitSample>>) -> CoreResult<Self> {
        for samples in splits.values_mut() {
            samples.sort_by(|a, b| {
                a.source_cluster_id
                    .cmp(&b.source_cluster_id)
                    .then_with(|| a.sample_id.cmp(&b.sample_id))
            });
        }
        validate_splits_disjoint(&splits)?;
        let manifest_sha256 = compute_splits_digest(&splits);
        Ok(Self {
            splits,
            manifest_sha256,
        })
    }

    /// Re-validates every sample, cross-split cluster disjointness, and manifest digest integrity.
    pub fn validate(&self) -> CoreResult<()> {
        validate_splits_disjoint(&self.splits)?;
        let expected = compute_splits_digest(&self.splits);
        if self.manifest_sha256 != expected {
            return Err(CoreError::ArtifactVerify(
                "SplitManifest SHA-256 digest mismatch",
            ));
        }
        Ok(())
    }

    /// Safely retrieves a calibration/selection split after passing [`guard_calibration_split`]
    /// and full manifest integrity validation.
    pub fn select_for_calibration(
        &self,
        split_name: &str,
        role: SplitRole,
    ) -> CoreResult<&[SplitSample]> {
        guard_calibration_split(split_name, role)?;
        self.validate()?;
        self.splits.get(&role).map(Vec::as_slice).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "SplitManifest::select_for_calibration",
                format!("split role `{}` absent from manifest", role.as_str()),
            )
        })
    }

    /// Total token count across a given role.
    #[must_use]
    pub fn role_token_count(&self, role: SplitRole) -> usize {
        self.splits
            .get(&role)
            .map_or(0, |v| v.iter().map(|s| s.token_count).sum())
    }
}

fn validate_splits_disjoint(splits: &BTreeMap<SplitRole, Vec<SplitSample>>) -> CoreResult<()> {
    let mut seen_sample_ids: BTreeMap<&str, SplitRole> = BTreeMap::new();
    let mut cluster_owners: BTreeMap<&str, SplitRole> = BTreeMap::new();

    for (&role, samples) in splits {
        let mut role_clusters: BTreeSet<&str> = BTreeSet::new();
        for sample in samples {
            sample.validate()?;
            if let Some(&prev_role) = seen_sample_ids.get(sample.sample_id.as_str()) {
                if role == SplitRole::SealedHoldout || prev_role == SplitRole::SealedHoldout {
                    return Err(CoreError::ArtifactVerify(ERR_HOLDOUT_EXPOSED_CLUSTER));
                }
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "SplitManifest::validate",
                    format!(
                        "duplicate sample_id `{}` across `{}` and `{}`",
                        sample.sample_id,
                        prev_role.as_str(),
                        role.as_str()
                    ),
                ));
            }
            seen_sample_ids.insert(sample.sample_id.as_str(), role);
            role_clusters.insert(sample.source_cluster_id.as_str());
        }
        for cluster in role_clusters {
            if let Some(&prev_role) = cluster_owners.get(cluster) {
                if role == SplitRole::SealedHoldout || prev_role == SplitRole::SealedHoldout {
                    return Err(CoreError::ArtifactVerify(ERR_HOLDOUT_EXPOSED_CLUSTER));
                }
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "SplitManifest::validate",
                    format!(
                        "source_cluster_id `{cluster}` overlaps between `{}` and `{}`",
                        prev_role.as_str(),
                        role.as_str()
                    ),
                ));
            }
            cluster_owners.insert(cluster, role);
        }
    }
    Ok(())
}

fn compute_splits_digest(splits: &BTreeMap<SplitRole, Vec<SplitSample>>) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(splits.len() as u64);
    for (&role, samples) in splits {
        enc.write_u8(role.tag());
        enc.write_u64(samples.len() as u64);
        for sample in samples {
            sample.canonical_encode(&mut enc);
        }
    }
    enc.finish_domain(SPLIT_MANIFEST_DOMAIN)
}

/// Returns `true` if the lowercased split name contains `"sealed"`, `"holdout"`, `"test"`,
/// or `"blind"`, making it strictly forbidden for calibration, training, or budget selection (`Q20`).
#[must_use]
pub fn is_forbidden_selection_split(split_name: &str) -> bool {
    let lower = split_name.trim().to_ascii_lowercase();
    lower.contains("sealed")
        || lower.contains("holdout")
        || lower.contains("test")
        || lower.contains("blind")
}

/// Hard leakage guard preventing calibration, codebook training, or solver selection from
/// touching [`SplitRole::SealedHoldout`] or any forbidden split name (`HOLDOUT_EXPOSED`, exit 32).
pub fn guard_calibration_split(split_name: &str, role: SplitRole) -> CoreResult<()> {
    validate_non_empty_id("split_name", split_name)?;
    validate_no_host_path("split_name", split_name)?;
    if role.is_forbidden_for_calibration() || is_forbidden_selection_split(split_name) {
        return Err(CoreError::ArtifactVerify(ERR_HOLDOUT_EXPOSED_SPLIT));
    }
    Ok(())
}

/// Returns `Some(32)` ([`HOLDOUT_EXPOSED_EXIT_CODE`]) if `err` is a `HOLDOUT_EXPOSED` guard fault.
#[must_use]
pub fn holdout_exposed_exit_code(err: &CoreError) -> Option<u8> {
    match err {
        CoreError::ArtifactVerify(msg) if msg.contains("HOLDOUT_EXPOSED") => {
            Some(HOLDOUT_EXPOSED_EXIT_CODE)
        }
        _ => None,
    }
}
