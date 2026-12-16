//! Immutable quantized variants (`Variant`), residency-tagged bindings (`Binding`),
//! logical binding tables (`QuantBindingTable`), and generation-pinned snapshots
//! (`PinnedQuantSnapshot`), with re-exports of mathematical descriptors from [`crate::descriptor`].

pub use crate::descriptor::{
    CORRECTION_DESC_DOMAIN, CorrectionDescriptor, DRAFT_DESC_DOMAIN, DraftDescriptor,
    QUANT_SPEC_DOMAIN, QuantSpec, RotationOrder, TRANSFORM_DESC_DOMAIN, TransformDescriptor,
};

use serde::de::{Deserializer, MapAccess, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tensvode_quant_core::{
    CanonicalEncoder, CoreError, CoreResult, Digest, QuantDomain, QuantErrorCode,
};

use crate::param::{ExpertOrigin, ParamKey, ParamRole};
use crate::{validate_no_host_path, validate_non_empty_id};

/// Domain tag for `Variant` canonical digests.
pub const VARIANT_DOMAIN: &str = "variant";
/// Domain tag for `QuantBindingTable` canonical digests (§4, Q07).
pub const BINDING_TABLE_DOMAIN: &str = "binding_table";
/// Domain tag for `QuantBindingTable` physical residency placement digests.
pub const BINDING_PLACEMENT_DOMAIN: &str = "binding_placement";
/// Domain tag for `PinnedQuantSnapshot` canonical digests.
pub const PINNED_SNAPSHOT_DOMAIN: &str = "pinned_snapshot";

/// Immutable quantized materialization derived from a master parameter or parent variant.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Variant {
    pub variant_id: Digest,
    pub param_key: ParamKey,
    pub spec: QuantSpec,
    pub lossy_reencoded: bool,
    pub parent_variant_id: Option<Digest>,
    pub payload_digest: Digest,
    pub byte_len: u64,
}

impl Variant {
    /// Builds a validated `Variant` with its canonical `variant_id` computed.
    pub fn new(
        param_key: ParamKey,
        spec: QuantSpec,
        lossy_reencoded: bool,
        parent_variant_id: Option<Digest>,
        payload_digest: Digest,
        byte_len: u64,
    ) -> CoreResult<Self> {
        let mut variant = Self {
            variant_id: Digest::zero(),
            param_key,
            spec,
            lossy_reencoded,
            parent_variant_id,
            payload_digest,
            byte_len,
        };
        variant.variant_id = variant.compute_variant_id();
        variant.validate()?;
        Ok(variant)
    }

    /// Encodes all semantic fields excluding `variant_id`.
    pub fn canonical_encode_body(&self, enc: &mut CanonicalEncoder) {
        self.param_key.canonical_encode(enc);
        self.spec.canonical_encode(enc);
        enc.write_bool(self.lossy_reencoded);
        match &self.parent_variant_id {
            None => enc.write_u8(0),
            Some(parent) => {
                enc.write_u8(1);
                enc.write_digest(parent);
            }
        }
        enc.write_digest(&self.payload_digest);
        enc.write_u64(self.byte_len);
    }

    /// Computes the canonical `TVQ1:variant` digest.
    #[must_use]
    pub fn compute_variant_id(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode_body(&mut enc);
        enc.finish_domain(VARIANT_DOMAIN)
    }

    /// Encodes the full variant including `variant_id`.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_digest(&self.variant_id);
        self.canonical_encode_body(enc);
    }

    /// Returns the canonical digest (`compute_variant_id`).
    #[must_use]
    pub fn digest(&self) -> Digest {
        self.compute_variant_id()
    }

    /// Validates parameter key, quant spec, payload metadata, and `variant_id`.
    pub fn validate(&self) -> CoreResult<()> {
        self.param_key.validate()?;
        self.spec.validate()?;
        if self.byte_len == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Variant::validate",
                "Variant.byte_len must be >= 1",
            ));
        }
        if self.payload_digest == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Variant::validate",
                "Variant.payload_digest must be non-zero",
            ));
        }
        let expected = self.compute_variant_id();
        if self.variant_id != expected {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Variant::validate",
                format!(
                    "variant_id mismatch: recorded {}, computed {}",
                    self.variant_id, expected
                ),
            ));
        }
        Ok(())
    }
}

/// Physical residency tier of a bound parameter (decoupled from logical `binding_id`, DS.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ResidencyKind {
    Resident,
    SsdPaged,
    SsdExpertStream,
    HostPinned,
    DeviceTile,
}

impl ResidencyKind {
    /// Encodes the residency tier tag deterministically.
    pub fn canonical_encode(self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Resident => enc.write_u8(0),
            Self::SsdPaged => enc.write_u8(1),
            Self::SsdExpertStream => enc.write_u8(2),
            Self::HostPinned => enc.write_u8(3),
            Self::DeviceTile => enc.write_u8(4),
        }
    }
}

/// Logical parameter-to-variant binding paired with its physical residency tier.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub param_key: ParamKey,
    pub variant_id: Digest,
    pub spec: QuantSpec,
    pub residency: ResidencyKind,
}

impl Binding {
    /// Encodes logical mathematical binding identity (excluding physical `residency`, DS.4).
    pub fn canonical_encode_logical(&self, enc: &mut CanonicalEncoder) {
        self.param_key.canonical_encode(enc);
        enc.write_digest(&self.variant_id);
        self.spec.canonical_encode(enc);
    }

    /// Encodes logical binding identity together with physical `residency`.
    pub fn canonical_encode_with_residency(&self, enc: &mut CanonicalEncoder) {
        self.canonical_encode_logical(enc);
        self.residency.canonical_encode(enc);
    }

    /// Validates parameter key, quant spec, non-zero variant ID, and role-to-domain hygiene.
    pub fn validate(&self) -> CoreResult<()> {
        self.param_key.validate()?;
        self.spec.validate()?;
        if self.variant_id == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Binding::validate",
                "Binding.variant_id must be non-zero",
            ));
        }
        validate_binding_domain_hygiene(&self.param_key.role, self.spec.domain)
    }
}

fn validate_binding_domain_hygiene(role: &ParamRole, domain: QuantDomain) -> CoreResult<()> {
    match domain {
        QuantDomain::Activation | QuantDomain::OptimizerState => Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "Binding::validate",
            format!("parameter binding cannot use runtime/training domain {domain:?}"),
        )),
        QuantDomain::Table => match role {
            ParamRole::EngramTable | ParamRole::Embed | ParamRole::Other(_) => Ok(()),
            _ => Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Binding::validate",
                format!("QuantDomain::Table is incompatible with weight role {role:?}"),
            )),
        },
        QuantDomain::KvCache => match role {
            ParamRole::Other(_) => Ok(()),
            _ => Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Binding::validate",
                format!("QuantDomain::KvCache is incompatible with parameter role {role:?}"),
            )),
        },
        QuantDomain::Weight => match role {
            ParamRole::EngramTable => Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "Binding::validate",
                "ParamRole::EngramTable must bind under QuantDomain::Table (not Weight)",
            )),
            _ => Ok(()),
        },
    }
}

/// Deserializes `BTreeMap<String, Binding>` while rejecting duplicate JSON keys (§7.1).
fn deserialize_unique_bindings<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, Binding>, D::Error>
where
    D: Deserializer<'de>,
{
    struct UniqueBindingsVisitor;

    impl<'de> Visitor<'de> for UniqueBindingsVisitor {
        type Value = BTreeMap<String, Binding>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a map of unique binding keys to Binding objects")
        }

        fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
        where
            M: MapAccess<'de>,
        {
            let mut map = BTreeMap::new();
            while let Some((key, value)) = access.next_entry::<String, Binding>()? {
                if map.insert(key.clone(), value).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate binding key `{key}` in QuantBindingTable"
                    )));
                }
            }
            Ok(map)
        }
    }

    deserializer.deserialize_map(UniqueBindingsVisitor)
}

/// Complete logical quantization binding table decoupled from `GraphSpec` and `QuantExecutionPlan` (§4).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuantBindingTable {
    pub graph_id: Digest,
    #[serde(deserialize_with = "deserialize_unique_bindings")]
    pub bindings: BTreeMap<String, Binding>,
    pub draft: Option<DraftDescriptor>,
    pub excluded_branches: Vec<String>,
    pub required_capabilities: Vec<String>,
}

impl QuantBindingTable {
    /// Creates an empty `QuantBindingTable` anchored to `graph_id`.
    #[must_use]
    pub fn new(graph_id: Digest) -> Self {
        Self {
            graph_id,
            bindings: BTreeMap::new(),
            draft: None,
            excluded_branches: Vec::new(),
            required_capabilities: Vec::new(),
        }
    }

    /// Inserts a validated binding, refusing to overwrite an existing key or conflicting span.
    pub fn insert_binding(&mut self, key: String, binding: Binding) -> CoreResult<()> {
        validate_non_empty_id("QuantBindingTable.key", &key)?;
        validate_no_host_path("QuantBindingTable.key", &key)?;
        binding.validate()?;
        if self.bindings.contains_key(&key) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantBindingTable::insert_binding",
                format!("duplicate binding key `{key}`"),
            ));
        }
        for (existing_key, existing) in &self.bindings {
            if existing.param_key.conflicts_with(&binding.param_key) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "QuantBindingTable::insert_binding",
                    format!(
                        "binding `{key}` conflicts with existing binding `{existing_key}` on `{}`",
                        binding.param_key.logical_node_id
                    ),
                ));
            }
        }
        self.bindings.insert(key, binding);
        Ok(())
    }

    /// Encodes the logical binding table deterministically into a `TVQ1:` byte stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_digest(&self.graph_id);
        enc.write_u64(self.bindings.len() as u64);
        for (key, binding) in &self.bindings {
            enc.write_str(key);
            binding.canonical_encode_logical(enc);
        }
        match &self.draft {
            None => enc.write_u8(0),
            Some(draft) => {
                enc.write_u8(1);
                draft.canonical_encode(enc);
            }
        }
        let mut excluded: Vec<&str> = self.excluded_branches.iter().map(String::as_str).collect();
        excluded.sort_unstable();
        enc.write_u64(excluded.len() as u64);
        for branch in excluded {
            enc.write_str(branch);
        }
        let mut caps: Vec<&str> = self
            .required_capabilities
            .iter()
            .map(String::as_str)
            .collect();
        caps.sort_unstable();
        enc.write_u64(caps.len() as u64);
        for cap in caps {
            enc.write_str(cap);
        }
    }

    /// Computes the canonical `TVQ1:binding_table` SHA-256 digest (§4).
    ///
    /// Changing physical `ResidencyKind` alone leaves `binding_id` unchanged (DS.4).
    #[must_use]
    pub fn binding_id(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(BINDING_TABLE_DOMAIN)
    }

    /// Computes a placement digest incorporating both `binding_id` and per-binding residency tiers.
    #[must_use]
    pub fn placement_digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_digest(&self.binding_id());
        enc.write_u64(self.bindings.len() as u64);
        for (key, binding) in &self.bindings {
            enc.write_str(key);
            binding.residency.canonical_encode(&mut enc);
        }
        enc.finish_domain(BINDING_PLACEMENT_DOMAIN)
    }

    /// Validates all bindings, rejects duplicate or overlapping parameter bindings,
    /// checks domain and host-path hygiene, and enforces `excluded_branches` consistency.
    pub fn validate(&self) -> CoreResult<()> {
        let mut excluded_set = BTreeSet::new();
        for branch in &self.excluded_branches {
            validate_non_empty_id("QuantBindingTable.excluded_branches", branch)?;
            validate_no_host_path("QuantBindingTable.excluded_branches", branch)?;
            excluded_set.insert(branch.as_str());
        }
        for cap in &self.required_capabilities {
            validate_non_empty_id("QuantBindingTable.required_capabilities", cap)?;
            validate_no_host_path("QuantBindingTable.required_capabilities", cap)?;
        }
        if let Some(ref draft) = self.draft {
            draft.validate()?;
            if excluded_set.contains("mtp") {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "QuantBindingTable::validate",
                    "excluded_branches contains `mtp` while DraftDescriptor is attached",
                ));
            }
        }

        type BaseKey<'a> = (
            &'a str,
            Digest,
            &'a str,
            Option<u32>,
            &'a ParamRole,
            ExpertOrigin,
        );
        let mut by_base: BTreeMap<BaseKey<'_>, Vec<(&str, &ParamKey)>> = BTreeMap::new();

        for (key, binding) in &self.bindings {
            validate_non_empty_id("QuantBindingTable.key", key)?;
            validate_no_host_path("QuantBindingTable.key", key)?;
            binding.validate()?;

            if excluded_set.contains("vision") && binding.param_key.role.is_vision_branch() {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "QuantBindingTable::validate",
                    format!(
                        "binding `{key}` belongs to excluded `vision` branch ({:?})",
                        binding.param_key.role
                    ),
                ));
            }
            if excluded_set.contains("mtp")
                && (binding.param_key.role.is_mtp_branch()
                    || matches!(binding.param_key.expert_origin, ExpertOrigin::MtpRouted(_)))
            {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "QuantBindingTable::validate",
                    format!("binding `{key}` belongs to excluded `mtp` branch"),
                ));
            }

            let pk = &binding.param_key;
            let base: BaseKey<'_> = (
                pk.source_model_rev.as_str(),
                pk.source_content_sha256,
                pk.logical_node_id.as_str(),
                pk.layer_idx,
                &pk.role,
                pk.expert_origin,
            );
            let group = by_base.entry(base).or_default();
            for &(prev_key, prev_pk) in group.iter() {
                if prev_pk.conflicts_with(pk) {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "QuantBindingTable::validate",
                        format!(
                            "duplicate or overlapping parameter binding between `{prev_key}` and `{key}` for `{}`",
                            pk.logical_node_id
                        ),
                    ));
                }
            }
            group.push((key.as_str(), pk));
        }

        Ok(())
    }

    /// Collects all content digests required to materialize a self-contained `Standalone` package (Q17).
    #[must_use]
    pub fn required_artifact_digests(&self) -> BTreeSet<Digest> {
        let mut required = BTreeSet::new();
        for binding in self.bindings.values() {
            required.insert(binding.variant_id);
            if let Some(ref transform) = binding.spec.transform {
                required.insert(transform.sign_digest);
                if let Some(scale_digest) = transform.paired_scale_digest {
                    required.insert(scale_digest);
                }
            }
            if let Some(ref correction) = binding.spec.correction {
                required.insert(correction.parent_prefix_digest);
                required.insert(correction.a_digest);
                required.insert(correction.b_digest);
            }
            if let Some(codebook) = binding.spec.codebook_digest {
                required.insert(codebook);
            }
        }
        required
    }

    /// Verifies that every variant, rotation sign table, paired scale, codebook, and correction
    /// factor referenced by this table is present in `available` (Q17, exit 58 on missing artifact).
    pub fn verify_closure(&self, available: &BTreeSet<Digest>) -> CoreResult<()> {
        for digest in self.required_artifact_digests() {
            if !available.contains(&digest) {
                return Err(CoreError::quant(
                    QuantErrorCode::ClosureIncomplete,
                    "QuantBindingTable::verify_closure",
                    format!("standalone closure missing required artifact digest {digest}"),
                ));
            }
        }
        Ok(())
    }
}

/// Generation-pinned runtime snapshot anchored by a single request or training step (§4, §9.4).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedQuantSnapshot {
    pub generation: u64,
    pub isolation_domain: String,
    pub graph_id: Digest,
    pub binding_id: Digest,
    pub plan_id: Digest,
    pub snapshot_id: Digest,
}

impl PinnedQuantSnapshot {
    /// Creates a validated `PinnedQuantSnapshot` with its canonical `snapshot_id` computed.
    pub fn new(
        generation: u64,
        isolation_domain: impl Into<String>,
        graph_id: Digest,
        binding_id: Digest,
        plan_id: Digest,
    ) -> CoreResult<Self> {
        let mut snap = Self {
            generation,
            isolation_domain: isolation_domain.into(),
            graph_id,
            binding_id,
            plan_id,
            snapshot_id: Digest::zero(),
        };
        snap.snapshot_id = snap.compute_snapshot_id();
        snap.validate()?;
        Ok(snap)
    }

    /// Encodes all semantic fields excluding `snapshot_id`.
    pub fn canonical_encode_body(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.generation);
        enc.write_str(&self.isolation_domain);
        enc.write_digest(&self.graph_id);
        enc.write_digest(&self.binding_id);
        enc.write_digest(&self.plan_id);
    }

    /// Computes the canonical `TVQ1:pinned_snapshot` SHA-256 digest.
    #[must_use]
    pub fn compute_snapshot_id(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode_body(&mut enc);
        enc.finish_domain(PINNED_SNAPSHOT_DOMAIN)
    }

    /// Encodes the full snapshot including `snapshot_id`.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_digest(&self.snapshot_id);
        self.canonical_encode_body(enc);
    }

    /// Returns the canonical digest (`compute_snapshot_id`).
    #[must_use]
    pub fn digest(&self) -> Digest {
        self.compute_snapshot_id()
    }

    /// Validates isolation domain hygiene and verifies `snapshot_id` integrity.
    pub fn validate(&self) -> CoreResult<()> {
        validate_non_empty_id(
            "PinnedQuantSnapshot.isolation_domain",
            &self.isolation_domain,
        )?;
        validate_no_host_path(
            "PinnedQuantSnapshot.isolation_domain",
            &self.isolation_domain,
        )?;
        let expected = self.compute_snapshot_id();
        if self.snapshot_id != expected {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "PinnedQuantSnapshot::validate",
                format!(
                    "snapshot_id mismatch: recorded {}, computed {}",
                    self.snapshot_id, expected
                ),
            ));
        }
        Ok(())
    }
}
