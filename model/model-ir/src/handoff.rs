//! Formal A->B handoff manifest contract, validation gate, canonical JSON digest chain,
//! and isolated target resolution (`A4.10`, Spec §8).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
pub use tensvode_quant_ir::{
    UNIFIED_HANDOFF_DOMAIN, UNIFIED_HANDOFF_SCHEMA_V1, UnifiedApprovedVariant,
    UnifiedHandoffManifest,
};

pub use crate::handoff_codec::reject_duplicate_json_keys;

/// Production schema identifier for formal A->B handoff manifests.
pub const TV_HANDOFF_SCHEMA_V1: &str = UNIFIED_HANDOFF_SCHEMA_V1;

/// Fixture-only schema identifier compatible with `contracts/handoff.schema.json`.
pub const TV_HANDOFF_FIXTURE_SCHEMA_V1: &str = "tv-prx-example/handoff/v1";

/// Formal A->B handoff admission status (`Spec §8.1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HandoffStatus {
    Rejected,
    Blocked,
    SimulationOnly,
    ResearchReady,
}

impl HandoffStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rejected => "rejected",
            Self::Blocked => "blocked",
            Self::SimulationOnly => "simulation_only",
            Self::ResearchReady => "research_ready",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "rejected" => Ok(Self::Rejected),
            "blocked" => Ok(Self::Blocked),
            "simulation_only" => Ok(Self::SimulationOnly),
            "research_ready" => Ok(Self::ResearchReady),
            _ => Err(CoreError::Config("unknown HandoffStatus value")),
        }
    }
}

/// Evidence provenance class distinguishing design fixtures from real measurements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EvidenceKind {
    Fixture,
    RealMeasured,
}

impl EvidenceKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fixture => "fixture",
            Self::RealMeasured => "real_measured",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fixture" => Ok(Self::Fixture),
            "real_measured" => Ok(Self::RealMeasured),
            _ => Err(CoreError::Config("unknown EvidenceKind value")),
        }
    }
}

/// Authorized dataset split role (`Spec §7.1`). `Sealed` is strictly forbidden in handoff data_roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DataRole {
    Train,
    Calibration,
    Dev,
    Sealed,
    Replication,
}

impl DataRole {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Calibration => "calibration",
            Self::Dev => "dev",
            Self::Sealed => "sealed",
            Self::Replication => "replication",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "train" => Ok(Self::Train),
            "calibration" => Ok(Self::Calibration),
            "dev" => Ok(Self::Dev),
            "sealed" => Ok(Self::Sealed),
            "replication" => Ok(Self::Replication),
            _ => Err(CoreError::Config("unknown DataRole value")),
        }
    }
}

/// B1 training initialization entry mode (`Spec §8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntryMode {
    WarmStart,
    NativeInit,
}

impl EntryMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WarmStart => "warm_start",
            Self::NativeInit => "native_init",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "warm_start" => Ok(Self::WarmStart),
            "native_init" => Ok(Self::NativeInit),
            _ => Err(CoreError::Config("unknown EntryMode value")),
        }
    }
}

/// Identity, provenance, and licensing metadata (`identity/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffIdentity {
    pub parent_digest: String,
    pub graph_semantic_digest: String,
    pub family: String,
    pub engine_version: String,
    pub template_digest: String,
    pub tokenizer_sha256: String,
    pub license_training: bool,
    pub license_redistribution: bool,
    pub tenant: String,
    pub producer: String,
    pub created_at_unix: u64,
}

/// Extracted component payload reference (`components/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffComponentRef {
    pub component_id: String,
    pub mode: String,
    pub payload_sha256: String,
    pub layout_id: String,
    pub trainable_whitelist: Vec<String>,
    pub alias_groups: BTreeMap<String, Vec<String>>,
    pub source_provenance: String,
}

/// Per-layer bidirectional original-ID & channel surgery map (`maps/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffSurgeryMapRef {
    pub map_id: String,
    pub layer_index: usize,
    pub schema_version: u32,
    pub e_original: usize,
    pub k: usize,
    pub new_to_old: Vec<usize>,
    pub old_to_new: Vec<Option<usize>>,
    pub protected: Vec<usize>,
    pub shared_preserved: bool,
    pub width_parent: usize,
    pub width_child: usize,
    pub channel_indices: Vec<Vec<usize>>,
    pub state_protocol: String,
    pub quant_version: String,
    pub digest_sha256: String,
}

/// Development-domain empirical evidence and baselines (`evidence/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffEvidence {
    pub negative_case_sha256: String,
    pub ablation_sha256: String,
    pub split_policy_sha256: String,
    pub recovered_baseline_sha256: Option<String>,
    pub has_causal_intervention: bool,
    pub has_random_control: bool,
    pub dev_metrics: BTreeMap<String, String>,
}

/// Legal subnet and hardware envelope constraints (`constraints/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffConstraints {
    pub max_experts_per_layer: usize,
    pub min_k: usize,
    pub mutex_pairs: Vec<(usize, usize)>,
    pub coupled_groups: Vec<Vec<usize>>,
    pub state_protocol: String,
    pub hardware_memory_cap_bytes: u64,
}

/// Training whitelist, loss version, and initialization metadata (`training/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffTrainingSpec {
    pub entry_mode: EntryMode,
    pub trainable_params: Vec<String>,
    pub frozen_params: Vec<String>,
    pub loss_version: String,
    pub has_fp_master_weights: bool,
    pub init_seed: Option<u64>,
}

/// Verification quality gate measurements (`quality/`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffQualityGate {
    pub nonzero_hits: u64,
    pub mask_match: bool,
    pub revert_match: bool,
    pub isolated_reload_match: bool,
    pub reinsertion_match: bool,
}

/// Complete formal A->B handoff manifest (`A4.10`, Spec §8 + `contracts/handoff.schema.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AHandoffManifest {
    pub schema: String,
    pub version: u32,
    pub purpose: String,
    pub status: HandoffStatus,
    pub evidence_kind: EvidenceKind,
    pub entry_mode: EntryMode,
    pub previous_sha256: String,
    pub parent_digest: String,
    pub teacher_digest: String,
    pub teacher_tokenizer_sha256: String,
    pub unrecovered_digest: String,
    pub nonzero_hits: u64,
    pub mask_match: bool,
    pub revert_match: bool,
    pub access_granted: bool,
    pub revoked_artifacts: Vec<String>,
    pub data_roles: Vec<DataRole>,
    pub identity: HandoffIdentity,
    pub components: Vec<HandoffComponentRef>,
    pub maps: Vec<HandoffSurgeryMapRef>,
    pub evidence: HandoffEvidence,
    pub constraints: HandoffConstraints,
    pub training: HandoffTrainingSpec,
    pub quality: HandoffQualityGate,
}

impl AHandoffManifest {
    /// Projects this component/recovery `AHandoffManifest` into the single authoritative
    /// [`UnifiedHandoffManifest`] (`"tv-handoff/v1"`) shared with `tensvode-quant-recovery`
    /// and PRX joint regression, validating against the shared contract.
    pub fn to_unified_handoff(&self) -> CoreResult<UnifiedHandoffManifest> {
        let mut data_roles = BTreeMap::new();
        for role in &self.data_roles {
            let k = role.as_str().to_string();
            data_roles.insert(k.clone(), format!("{k}_split"));
        }
        let mut surgery_map = BTreeMap::new();
        for m in &self.maps {
            surgery_map.insert(
                format!("layer.{}", m.layer_index),
                m.new_to_old.iter().map(|&id| id as u32).collect(),
            );
        }
        let unified = UnifiedHandoffManifest {
            schema: UNIFIED_HANDOFF_SCHEMA_V1.to_string(),
            base_digest_hex: self.parent_digest.clone(),
            family: self.identity.family.clone(),
            engine_version: self.identity.engine_version.clone(),
            status: self.status.as_str().to_string(),
            data_roles,
            approved_variants: Vec::new(),
            allowed_subnet_combinations: Vec::new(),
            unseen_combination_ids: BTreeSet::new(),
            surgery_map,
            compose_graph_sha256: Some(self.identity.graph_semantic_digest.clone()),
            jev_head_sha256: None,
            abliteration_patch_sha256: None,
        };
        unified.validate()?;
        Ok(unified)
    }
}

/// Validation report returned by [`validate_handoff`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandoffValidationReport {
    pub status: HandoffStatus,
    pub evidence_kind: EvidenceKind,
    pub entry_mode: EntryMode,
    pub canonical_sha256: String,
    pub parent_digest: String,
    pub teacher_digest: String,
    pub unrecovered_digest: String,
    pub component_count: usize,
    pub map_count: usize,
}

/// Resolved training graph metadata and baselines extracted purely from a validated handoff manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedHandoffTargets {
    pub handoff_sha256: String,
    pub parent_digest: String,
    pub graph_semantic_digest: String,
    pub teacher_digest: String,
    pub teacher_tokenizer_sha256: String,
    pub unrecovered_digest: String,
    pub entry_mode: EntryMode,
    pub components: Vec<HandoffComponentRef>,
    pub maps: Vec<HandoffSurgeryMapRef>,
    pub trainable_params: Vec<String>,
    pub frozen_params: Vec<String>,
    pub data_roles: Vec<DataRole>,
}

/// Checks whether `s` is a valid 64-character lowercase hex SHA-256 string.
#[must_use]
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn validate_handoff(
    manifest: &AHandoffManifest,
    production_mode: bool,
) -> CoreResult<HandoffValidationReport> {
    let diag = |code: ComposeErrorCode,
                field: &str,
                expected: &str,
                actual: String,
                hint: &'static str| {
        CoreError::compose(ComposeDiagnostic::new(
            code,
            &manifest.parent_digest,
            Some("handoff".to_string()),
            Some(field.to_string()),
            expected,
            actual,
            hint,
        ))
    };

    // 1. Schema, version, and production-vs-fixture boundary.
    if manifest.version != 1 {
        return Err(diag(
            ComposeErrorCode::PortSemantics,
            "version",
            "1",
            manifest.version.to_string(),
            "use supported handoff contract version 1",
        ));
    }
    if production_mode {
        if manifest.schema != TV_HANDOFF_SCHEMA_V1 {
            return Err(diag(
                ComposeErrorCode::PortSemantics,
                "schema",
                TV_HANDOFF_SCHEMA_V1,
                manifest.schema.clone(),
                "production training requires `tv-handoff/v1` and rejects fixture schemas",
            ));
        }
        if manifest.purpose.eq_ignore_ascii_case("fixture_only") {
            return Err(diag(
                ComposeErrorCode::StaleSnapshot,
                "purpose",
                "production",
                manifest.purpose.clone(),
                "fixture_only manifests can never enter production training or release",
            ));
        }
        if manifest.status != HandoffStatus::ResearchReady
            || manifest.evidence_kind != EvidenceKind::RealMeasured
        {
            return Err(diag(
                ComposeErrorCode::StaleSnapshot,
                "status/evidence_kind",
                "research_ready + real_measured",
                format!(
                    "{} + {}",
                    manifest.status.as_str(),
                    manifest.evidence_kind.as_str()
                ),
                "SimulationOnly or Fixture evidence can never grant formal training or release",
            ));
        }
    } else if manifest.schema != TV_HANDOFF_SCHEMA_V1
        && manifest.schema != TV_HANDOFF_FIXTURE_SCHEMA_V1
    {
        return Err(diag(
            ComposeErrorCode::PortSemantics,
            "schema",
            "tv-handoff/v1 or tv-prx-example/handoff/v1",
            manifest.schema.clone(),
            "provide a valid handoff schema identifier",
        ));
    }

    if matches!(
        manifest.status,
        HandoffStatus::Rejected | HandoffStatus::Blocked
    ) {
        return Err(diag(
            ComposeErrorCode::StaleSnapshot,
            "status",
            "research_ready or simulation_only (non-production)",
            manifest.status.as_str().to_string(),
            "resolve rejected/blocked handoff status before admitting to B1",
        ));
    }

    // 2. Cryptographic digest & evidence completeness.
    for (field, val) in [
        ("previous_sha256", &manifest.previous_sha256),
        ("parent_digest", &manifest.parent_digest),
        ("teacher_digest", &manifest.teacher_digest),
        (
            "teacher_tokenizer_sha256",
            &manifest.teacher_tokenizer_sha256,
        ),
        ("unrecovered_digest", &manifest.unrecovered_digest),
        (
            "evidence.negative_case_sha256",
            &manifest.evidence.negative_case_sha256,
        ),
        (
            "evidence.ablation_sha256",
            &manifest.evidence.ablation_sha256,
        ),
        (
            "evidence.split_policy_sha256",
            &manifest.evidence.split_policy_sha256,
        ),
    ] {
        if !is_valid_sha256_hex(val) {
            return Err(diag(
                ComposeErrorCode::WeightDigest,
                field,
                "64-char lowercase hex SHA-256",
                val.clone(),
                "attach verified SHA-256 digests for all required evidence and lineage artifacts",
            ));
        }
    }

    // 3. Baseline separation (`unrecovered != teacher`).
    if manifest.unrecovered_digest == manifest.teacher_digest {
        return Err(diag(
            ComposeErrorCode::WeightDigest,
            "unrecovered_digest",
            "distinct from teacher_digest",
            manifest.unrecovered_digest.clone(),
            "unrecovered candidate baseline cannot alias the full teacher model",
        ));
    }

    // 4. Quality & authorization gates.
    if manifest.nonzero_hits == 0 || manifest.quality.nonzero_hits == 0 {
        return Err(diag(
            ComposeErrorCode::PortSemantics,
            "nonzero_hits",
            "> 0",
            "0".to_string(),
            "zero-hit interventions are invalid experiments and cannot hand off to B1",
        ));
    }
    if !manifest.mask_match || !manifest.quality.mask_match {
        return Err(diag(
            ComposeErrorCode::WeightDigest,
            "mask_match",
            "true",
            "false".to_string(),
            "logical mask reference and physical rewritten component must align before handoff",
        ));
    }
    if !manifest.revert_match || !manifest.quality.revert_match {
        return Err(diag(
            ComposeErrorCode::WeightDigest,
            "revert_match",
            "true",
            "false".to_string(),
            "inverse/revert verification must pass before formal A->B handoff",
        ));
    }
    if !manifest.access_granted {
        return Err(diag(
            ComposeErrorCode::StaleSnapshot,
            "access_granted",
            "true",
            "false".to_string(),
            "unauthorized or unlicensed components cannot enter B1 training",
        ));
    }

    // 5. Revoked artifacts rejection (ANY revoked artifact reference rejects handoff).
    if !manifest.revoked_artifacts.is_empty() {
        return Err(diag(
            ComposeErrorCode::StaleSnapshot,
            "revoked_artifacts",
            "empty revoked_artifacts list",
            format!("{:?}", manifest.revoked_artifacts),
            "remove or replace revoked upstream artifacts and re-run A4 verification",
        ));
    }

    // 6. Data role isolation: strictly forbid `Sealed` anywhere in `data_roles`.
    if manifest.data_roles.is_empty() {
        return Err(diag(
            ComposeErrorCode::PortSemantics,
            "data_roles",
            "non-empty authorized data roles",
            "[]".to_string(),
            "declare authorized train/calibration/dev data roles",
        ));
    }
    let mut seen_roles = BTreeSet::new();
    for &role in &manifest.data_roles {
        if role == DataRole::Sealed {
            return Err(diag(
                ComposeErrorCode::StaleSnapshot,
                "data_roles",
                "authorized non-sealed splits only",
                "sealed".to_string(),
                "NEVER reference sealed blind-evaluation data in A->B training handoff",
            ));
        }
        if !seen_roles.insert(role) {
            return Err(diag(
                ComposeErrorCode::PortSemantics,
                "data_roles",
                "unique data_roles entries",
                role.as_str().to_string(),
                "deduplicate data_roles in handoff manifest",
            ));
        }
    }

    // 7. Trainable / frozen disjointness & entry mode consistency.
    if manifest.entry_mode != manifest.training.entry_mode {
        return Err(diag(
            ComposeErrorCode::PortSemantics,
            "entry_mode",
            manifest.entry_mode.as_str(),
            manifest.training.entry_mode.as_str().to_string(),
            "align top-level entry_mode with training.entry_mode",
        ));
    }
    let trainable_set: BTreeSet<&str> = manifest
        .training
        .trainable_params
        .iter()
        .map(String::as_str)
        .collect();
    for fp in &manifest.training.frozen_params {
        if trainable_set.contains(fp.as_str()) {
            return Err(diag(
                ComposeErrorCode::WeightAlias,
                "training.trainable_params",
                "disjoint from frozen_params",
                format!("parameter `{fp}` appears in both trainable and frozen lists"),
                "separate trainable and frozen parameter sets strictly",
            ));
        }
    }

    // 8. Production-mode deep section completeness & surgery map verification.
    if production_mode {
        if !manifest.identity.license_training {
            return Err(diag(
                ComposeErrorCode::StaleSnapshot,
                "identity.license_training",
                "true",
                "false".to_string(),
                "training license authorization is required for production A->B handoff",
            ));
        }
        if manifest.identity.tokenizer_sha256 != manifest.teacher_tokenizer_sha256 {
            return Err(diag(
                ComposeErrorCode::WeightDigest,
                "identity.tokenizer_sha256",
                &manifest.teacher_tokenizer_sha256,
                manifest.identity.tokenizer_sha256.clone(),
                "align student/component tokenizer digest with teacher tokenizer digest",
            ));
        }
        if manifest.components.is_empty() || manifest.maps.is_empty() {
            return Err(diag(
                ComposeErrorCode::ValueUnknown,
                "components/maps",
                "non-empty components and surgery maps",
                format!(
                    "components={} maps={}",
                    manifest.components.len(),
                    manifest.maps.len()
                ),
                "include component manifests and bidirectional surgery maps in production handoff",
            ));
        }
        if !manifest.quality.isolated_reload_match
            || !manifest.evidence.has_causal_intervention
            || !manifest.evidence.has_random_control
        {
            return Err(diag(
                ComposeErrorCode::StaleSnapshot,
                "evidence/quality",
                "isolated_reload_match && has_causal_intervention && has_random_control",
                format!(
                    "reload={} causal={} rand_ctrl={}",
                    manifest.quality.isolated_reload_match,
                    manifest.evidence.has_causal_intervention,
                    manifest.evidence.has_random_control
                ),
                "complete isolated reload, causal intervention, and random control evidence",
            ));
        }
    }

    for mp in &manifest.maps {
        validate_surgery_map_ref(mp, manifest.version, &manifest.parent_digest)?;
    }

    Ok(HandoffValidationReport {
        status: manifest.status,
        evidence_kind: manifest.evidence_kind,
        entry_mode: manifest.entry_mode,
        canonical_sha256: manifest.canonical_sha256(),
        parent_digest: manifest.parent_digest.clone(),
        teacher_digest: manifest.teacher_digest.clone(),
        unrecovered_digest: manifest.unrecovered_digest.clone(),
        component_count: manifest.components.len(),
        map_count: manifest.maps.len(),
    })
}

/// Validates a single bidirectional original-ID surgery map inside a handoff manifest.
pub fn validate_surgery_map_ref(
    mp: &HandoffSurgeryMapRef,
    expected_version: u32,
    graph_digest: &str,
) -> CoreResult<()> {
    if mp.schema_version != expected_version {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            graph_digest,
            Some(mp.map_id.clone()),
            Some("schema_version".to_string()),
            expected_version.to_string(),
            mp.schema_version.to_string(),
            "reject cross-version surgery maps; re-export maps matching handoff schema version",
        )));
    }
    if mp.e_original == 0
        || mp.k == 0
        || mp.k > mp.new_to_old.len()
        || mp.new_to_old.len() > mp.e_original
        || mp.old_to_new.len() != mp.e_original
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            graph_digest,
            Some(mp.map_id.clone()),
            Some("routing_bounds".to_string()),
            "1 <= k <= new_to_old.len() <= e_original and old_to_new.len() == e_original",
            format!(
                "k={} keep={} e_orig={} inv={}",
                mp.k,
                mp.new_to_old.len(),
                mp.e_original,
                mp.old_to_new.len()
            ),
            "repair expert routing map dimensions",
        )));
    }
    let mut seen = BTreeSet::new();
    for (new_slot, &orig_id) in mp.new_to_old.iter().enumerate() {
        if orig_id >= mp.e_original || !seen.insert(orig_id) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                Some(mp.map_id.clone()),
                Some("new_to_old".to_string()),
                format!("unique original expert IDs in 0..{}", mp.e_original),
                orig_id.to_string(),
                "deduplicate and bound original expert IDs in new_to_old",
            )));
        }
        if mp.old_to_new[orig_id] != Some(new_slot) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                Some(mp.map_id.clone()),
                Some("old_to_new".to_string()),
                format!("Some({new_slot}) at index {orig_id}"),
                format!("{:?}", mp.old_to_new[orig_id]),
                "ensure old_to_new is the exact inverse of new_to_old",
            )));
        }
    }
    for (orig_id, &mapped) in mp.old_to_new.iter().enumerate() {
        if !seen.contains(&orig_id) && mapped.is_some() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                Some(mp.map_id.clone()),
                Some("old_to_new".to_string()),
                format!("None for pruned original expert {orig_id}"),
                format!("{mapped:?}"),
                "mark dropped original experts as None in old_to_new",
            )));
        }
    }
    for &prot in &mp.protected {
        if !seen.contains(&prot) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                Some(mp.map_id.clone()),
                Some("protected".to_string()),
                "protected expert present in new_to_old",
                prot.to_string(),
                "protected experts must remain in the retained expert set",
            )));
        }
    }
    if !is_valid_sha256_hex(&mp.digest_sha256) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightDigest,
            graph_digest,
            Some(mp.map_id.clone()),
            Some("digest_sha256".to_string()),
            "64-char lowercase hex SHA-256",
            &mp.digest_sha256,
            "compute SHA-256 digest for each surgery map",
        )));
    }
    Ok(())
}

/// Validates and resolves training graph components, maps, and baselines from a handoff manifest alone.
pub fn resolve_handoff_targets(
    manifest: &AHandoffManifest,
    production_mode: bool,
) -> CoreResult<ResolvedHandoffTargets> {
    let report = validate_handoff(manifest, production_mode)?;
    Ok(ResolvedHandoffTargets {
        handoff_sha256: report.canonical_sha256,
        parent_digest: manifest.parent_digest.clone(),
        graph_semantic_digest: manifest.identity.graph_semantic_digest.clone(),
        teacher_digest: manifest.teacher_digest.clone(),
        teacher_tokenizer_sha256: manifest.teacher_tokenizer_sha256.clone(),
        unrecovered_digest: manifest.unrecovered_digest.clone(),
        entry_mode: manifest.entry_mode,
        components: manifest.components.clone(),
        maps: manifest.maps.clone(),
        trainable_params: manifest.training.trainable_params.clone(),
        frozen_params: manifest.training.frozen_params.clone(),
        data_roles: manifest.data_roles.clone(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests {
    use super::*;
    use crate::canonical::sha256_hex;

    pub(crate) fn sample_production_handoff() -> AHandoffManifest {
        let parent = sha256_hex(b"parent-model-v1");
        let graph_sem = sha256_hex(b"graph-semantic-v2");
        let tok = sha256_hex(b"qwen4-tokenizer-v1");
        let teacher = sha256_hex(b"teacher-full-v1");
        let unrec = sha256_hex(b"unrecovered-child-v1");
        let prev = sha256_hex(b"component-manifest-v1");

        AHandoffManifest {
            schema: TV_HANDOFF_SCHEMA_V1.to_string(),
            version: 1,
            purpose: "production".to_string(),
            status: HandoffStatus::ResearchReady,
            evidence_kind: EvidenceKind::RealMeasured,
            entry_mode: EntryMode::WarmStart,
            previous_sha256: prev,
            parent_digest: parent.clone(),
            teacher_digest: teacher,
            teacher_tokenizer_sha256: tok.clone(),
            unrecovered_digest: unrec,
            nonzero_hits: 14,
            mask_match: true,
            revert_match: true,
            access_granted: true,
            revoked_artifacts: Vec::new(),
            data_roles: vec![DataRole::Train, DataRole::Calibration, DataRole::Dev],
            identity: HandoffIdentity {
                parent_digest: parent,
                graph_semantic_digest: graph_sem,
                family: "qwen4_production".to_string(),
                engine_version: "0.5.0".to_string(),
                template_digest: sha256_hex(b"chat-template-v1"),
                tokenizer_sha256: tok,
                license_training: true,
                license_redistribution: true,
                tenant: "research-lab".to_string(),
                producer: "a4-handoff-builder".to_string(),
                created_at_unix: 1_765_000_000,
            },
            components: vec![HandoffComponentRef {
                component_id: "comp.l0".to_string(),
                mode: "standalone_model".to_string(),
                payload_sha256: sha256_hex(b"comp-l0-payload"),
                layout_id: "f32_row".to_string(),
                trainable_whitelist: vec!["router".to_string(), "experts.down".to_string()],
                alias_groups: BTreeMap::from([(
                    "shared.backbone".to_string(),
                    vec!["backbone.norm".to_string()],
                )]),
                source_provenance: "extracted_and_verified".to_string(),
            }],
            maps: vec![HandoffSurgeryMapRef {
                map_id: "map.l0".to_string(),
                layer_index: 0,
                schema_version: 1,
                e_original: 8,
                k: 2,
                new_to_old: vec![0, 2, 4, 7],
                old_to_new: vec![Some(0), None, Some(1), None, Some(2), None, None, Some(3)],
                protected: vec![2],
                shared_preserved: true,
                width_parent: 4,
                width_child: 3,
                channel_indices: vec![vec![0, 1, 3], vec![0, 1, 3], vec![1, 2, 3], vec![0, 2, 3]],
                state_protocol: "deltanet_kv:v1".to_string(),
                quant_version: "f32_row".to_string(),
                digest_sha256: sha256_hex(b"map-l0-v1"),
            }],
            evidence: HandoffEvidence {
                negative_case_sha256: sha256_hex(b"neg-case-v1"),
                ablation_sha256: sha256_hex(b"ablation-v1"),
                split_policy_sha256: sha256_hex(b"split-policy-v1"),
                recovered_baseline_sha256: Some(sha256_hex(b"recovered-v1")),
                has_causal_intervention: true,
                has_random_control: true,
                dev_metrics: BTreeMap::from([("dev_kl".to_string(), "0.3418".to_string())]),
            },
            constraints: HandoffConstraints {
                max_experts_per_layer: 4,
                min_k: 2,
                mutex_pairs: Vec::new(),
                coupled_groups: Vec::new(),
                state_protocol: "deltanet_kv:v1".to_string(),
                hardware_memory_cap_bytes: 16 * 1024 * 1024,
            },
            training: HandoffTrainingSpec {
                entry_mode: EntryMode::WarmStart,
                trainable_params: vec!["router".to_string(), "experts.down".to_string()],
                frozen_params: vec!["backbone".to_string(), "shared".to_string()],
                loss_version: "tv-loss/v1".to_string(),
                has_fp_master_weights: true,
                init_seed: Some(42),
            },
            quality: HandoffQualityGate {
                nonzero_hits: 14,
                mask_match: true,
                revert_match: true,
                isolated_reload_match: true,
                reinsertion_match: true,
            },
        }
    }

    #[test]
    fn t_a4_10_pos_fresh_parser_resolves_targets_and_matches_golden_contract_chain_sha256() {
        // 1. Golden cross-language canonical SHA-256 verification against examples/handoff.json -> examples/recipe.json.
        let fixture_json = r#"{
  "schema": "tv-prx-example/handoff/v1",
  "purpose": "fixture_only",
  "evidence_kind": "fixture",
  "status": "simulation_only",
  "nonzero_hits": 3,
  "mask_match": true,
  "revert_match": true,
  "access_granted": true,
  "data_roles": ["train", "calibration", "dev"],
  "teacher_sha256": "f235241ec87873aed86eb48128f5acc5dfd904b82f7a2a0312a5c0ddeaa9a451",
  "teacher_tokenizer_sha256": "654a969c62ed645c366fd8f16e4f7be8721ec0a28a534519c49330cb19b03ab1",
  "unrecovered_sha256": "bc1c38d947cdf2b3e4a401196e4cf637756fdfcecd102c7fcd3ace288d726950",
  "negative_case_sha256": "4a564fd0dbdae3802edb008809132609ec391bf2a1c648e08b2ee398a0e593e8",
  "ablation_sha256": "3ade053180fa8f6f17f0227449f401d8cc4f47528440c0dd4323c2605f0b6b0e",
  "split_policy_sha256": "7df5caa4d361dbb029b05151fa25504e26cd89291fdbc1a27f58efabc86113d8",
  "previous_sha256": "57fe3e1f209c010dfa4f101f1f3bb2b1c58f956b4d8f086eebbdc56f8ebabdf7"
}"#;
        let parsed_fixture = AHandoffManifest::from_json_str(fixture_json).unwrap();
        assert_eq!(
            parsed_fixture.fixture_canonical_sha256(),
            "c5feb78d1aef400ea0c4ce4933f6641f83783d7c26022d7152dc73694260bad9"
        );
        let rep_sim = validate_handoff(&parsed_fixture, false).unwrap();
        assert_eq!(rep_sim.status, HandoffStatus::SimulationOnly);
        // Same fixture MUST be rejected in production_mode!
        assert!(validate_handoff(&parsed_fixture, true).is_err());

        // 2. Full production handoff roundtrip: fresh parser resolves training graph & baselines alone.
        let prod = sample_production_handoff();
        let prod_json = prod.to_canonical_json();
        let reloaded = AHandoffManifest::from_json_str(&prod_json).unwrap();
        assert_eq!(reloaded.canonical_sha256(), prod.canonical_sha256());

        let targets = resolve_handoff_targets(&reloaded, true).unwrap();
        assert_eq!(targets.parent_digest, prod.parent_digest);
        assert_eq!(targets.teacher_digest, prod.teacher_digest);
        assert_eq!(targets.unrecovered_digest, prod.unrecovered_digest);
        assert_ne!(targets.unrecovered_digest, targets.teacher_digest);
        assert_eq!(targets.components.len(), 1);
        assert_eq!(targets.maps.len(), 1);
        assert_eq!(targets.maps[0].new_to_old, vec![0, 2, 4, 7]);
        assert_eq!(targets.entry_mode, EntryMode::WarmStart);
    }

    #[test]
    fn t_a4_10_neg_rejects_missing_evidence_revoked_wrong_version_sealed_role_and_zero_hits() {
        let base = sample_production_handoff();

        // 1. Missing evidence digest.
        let mut m_ev = base.clone();
        m_ev.evidence.ablation_sha256.clear();
        assert!(validate_handoff(&m_ev, true).is_err());

        // 2. Revoked artifact.
        let mut m_rev = base.clone();
        m_rev.revoked_artifacts.push(sha256_hex(b"revoked-shard"));
        assert!(validate_handoff(&m_rev, true).is_err());

        // 3. Wrong version and wrong schema.
        let mut m_ver = base.clone();
        m_ver.version = 2;
        assert!(validate_handoff(&m_ver, true).is_err());
        let mut m_sch = base.clone();
        m_sch.schema = "tv-handoff/v99".to_string();
        assert!(validate_handoff(&m_sch, true).is_err());

        // 4. `Sealed` data role forbidden in BOTH fixture and production modes!
        let mut m_sealed = base.clone();
        m_sealed.data_roles.push(DataRole::Sealed);
        assert!(validate_handoff(&m_sealed, true).is_err());
        assert!(validate_handoff(&m_sealed, false).is_err());

        // 5. `nonzero_hits == 0` rejected.
        let mut m_hits = base.clone();
        m_hits.nonzero_hits = 0;
        m_hits.quality.nonzero_hits = 0;
        assert!(validate_handoff(&m_hits, true).is_err());

        // 6. `!mask_match`, `!revert_match`, `!access_granted` rejected.
        let mut m_mask = base.clone();
        m_mask.mask_match = false;
        assert!(validate_handoff(&m_mask, true).is_err());

        let mut m_rev_m = base.clone();
        m_rev_m.revert_match = false;
        assert!(validate_handoff(&m_rev_m, true).is_err());

        let mut m_acc = base.clone();
        m_acc.access_granted = false;
        assert!(validate_handoff(&m_acc, true).is_err());

        // 7. `unrecovered == teacher` self-comparison rejected.
        let mut m_self = base.clone();
        m_self.unrecovered_digest = m_self.teacher_digest.clone();
        assert!(validate_handoff(&m_self, true).is_err());

        // 8. `SimulationOnly` / `Fixture` rejected in production mode.
        let mut m_sim = base;
        m_sim.status = HandoffStatus::SimulationOnly;
        m_sim.evidence_kind = EvidenceKind::Fixture;
        assert!(validate_handoff(&m_sim, true).is_err());

        // 9. Duplicate JSON key rejected at parse boundary.
        let dup_json = r#"{"schema":"tv-handoff/v1","schema":"tv-handoff/v1"}"#;
        assert!(AHandoffManifest::from_json_str(dup_json).is_err());
    }
}
