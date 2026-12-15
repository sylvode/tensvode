//! B1 Supernet registry, canonical heldout-safe subnet keys, constraint compilation,
//! bounded legal subnet sampling, and canonical serialization roundtrip (`B1.01`, Spec §9.1).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use tensvode_core_config::DocValue;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::canonical::canonical_doc_sha256;
use crate::handoff::{
    AHandoffManifest, DataRole, EntryMode, is_valid_sha256_hex, validate_handoff,
};

/// Schema identifier for canonical B1 supernet specifications.
pub const TV_SUPERNET_SCHEMA_V1: &str = "tv-supernet/v1";

/// Evidence-backed capability label attached to an expert or module (`Spec §5.2`, `T-B1.01-neg`).
///
/// Frequency-only or unverified labels without a causal ablation digest are strictly rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCapabilityLabel {
    pub label: String,
    pub evidence_sha256: String,
    pub has_causal_ablation: bool,
}

/// Single candidate expert preserved with its original parent source ID and tensor closure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSlotSpec {
    pub original_expert_id: usize,
    pub local_slot: usize,
    pub source_layer: usize,
    pub source_group: Option<String>,
    pub tensor_keys: Vec<String>,
    pub channels: Vec<usize>,
    pub param_bytes: u64,
    pub capability_labels: Vec<VerifiedCapabilityLabel>,
}

/// Shared backbone or residual edge connecting supernet topology nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedEdgeSpec {
    pub edge_id: String,
    pub from_node: String,
    pub to_node: String,
    pub shared_param_id: String,
    pub shared_bytes: u64,
    pub required: bool,
}

/// Per-layer pool of selectable experts retaining bidirectional original-ID mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerExpertPool {
    pub layer_index: usize,
    pub e_original: usize,
    pub k: usize,
    pub experts: Vec<ExpertSlotSpec>,
    pub shared_expert_preserved: bool,
    pub shared_expert_bytes: u64,
    pub width_child: usize,
    pub new_to_old: Vec<usize>,
    pub old_to_new: Vec<Option<usize>>,
}

/// Declarative legal-subnet constraint system (`B1.01`, Spec §9.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubnetConstraintSet {
    pub required: BTreeMap<usize, Vec<usize>>,
    pub protected: BTreeMap<usize, Vec<usize>>,
    pub mutex_pairs: BTreeMap<usize, Vec<(usize, usize)>>,
    pub coupled_groups: BTreeMap<usize, Vec<Vec<usize>>>,
    pub min_k: usize,
    pub max_experts: usize,
    pub width_block_align: usize,
    pub memory_cap_bytes: u64,
    pub state_protocol: String,
}

/// Canonical order-invariant subnet identifier storing strictly sorted original source IDs per layer.
///
/// Reversed order (e.g. `[7, 2]` vs `[2, 7]`) normalizes to the EXACT same `CanonicalSubnetKey`,
/// preventing permutation bypass of heldout evaluation sets (`check_contracts.py` `HELDOUT`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalSubnetKey {
    pub per_layer_sorted_original_ids: BTreeMap<usize, Vec<usize>>,
    pub per_layer_width: BTreeMap<usize, usize>,
}

impl CanonicalSubnetKey {
    /// Constructs a canonical key by rejecting duplicates within any layer and sorting original IDs.
    pub fn new(
        per_layer_ids: BTreeMap<usize, Vec<usize>>,
        per_layer_width: BTreeMap<usize, usize>,
    ) -> CoreResult<Self> {
        let mut normalized = BTreeMap::new();
        for (layer, mut ids) in per_layer_ids {
            ids.sort_unstable();
            let orig_len = ids.len();
            ids.dedup();
            if ids.len() != orig_len {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    "",
                    Some(format!("layer.{layer}")),
                    Some("subnet_ids".to_string()),
                    "unique original expert IDs per layer",
                    format!("{ids:?}"),
                    "deduplicate expert IDs before constructing a CanonicalSubnetKey",
                )));
            }
            normalized.insert(layer, ids);
        }
        Ok(Self {
            per_layer_sorted_original_ids: normalized,
            per_layer_width,
        })
    }

    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        let mut ids_tbl = BTreeMap::new();
        for (l, ids) in &self.per_layer_sorted_original_ids {
            ids_tbl.insert(
                l.to_string(),
                DocValue::Array(ids.iter().map(|&id| DocValue::Int(id as i64)).collect()),
            );
        }
        let mut w_tbl = BTreeMap::new();
        for (l, &w) in &self.per_layer_width {
            w_tbl.insert(l.to_string(), DocValue::Int(w as i64));
        }
        m.insert("ids".to_string(), DocValue::Table(ids_tbl));
        m.insert("widths".to_string(), DocValue::Table(w_tbl));
        DocValue::Table(m)
    }

    /// Canonical SHA-256 digest of this order-invariant subnet key.
    #[must_use]
    pub fn canonical_digest(&self) -> String {
        canonical_doc_sha256(&self.to_doc())
    }
}

/// Verified legal subnet configuration derived from a [`SupernetSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubnetConfig {
    pub subnet_id: String,
    pub key: CanonicalSubnetKey,
    pub active_shared_edges: Vec<String>,
    pub estimated_memory_bytes: u64,
    pub state_protocol: String,
}

/// Explicit unsatisfiable-constraint diagnostic returned when no legal subnet exists (`Spec §9.1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictSet {
    pub layer_index: Option<usize>,
    pub reasons: Vec<String>,
    pub conflicting_expert_ids: Vec<usize>,
}

/// Legal subnet drawn via bounded construction / replayable rejection sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledSubnet {
    pub config: SubnetConfig,
    pub proposal_prob: f64,
    pub rejected_before_accept: usize,
}

/// Compiled legal-subnet index guarding heldout sets and providing bounded legal sampling (`B1.01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegalSubnetIndex {
    pub max_subnet: SubnetConfig,
    pub heldout_keys: BTreeSet<CanonicalSubnetKey>,
}

impl LegalSubnetIndex {
    /// Checks whether a candidate per-layer selection matches any heldout subnet (order-invariant).
    pub fn is_heldout(
        &self,
        per_layer_ids: &BTreeMap<usize, Vec<usize>>,
        per_layer_width: &BTreeMap<usize, usize>,
    ) -> CoreResult<bool> {
        let key = CanonicalSubnetKey::new(per_layer_ids.clone(), per_layer_width.clone())?;
        Ok(self.heldout_keys.contains(&key))
    }

    /// Validates whether `per_layer_ids` forms a legal subnet under `supernet.constraints`,
    /// returning either the compiled [`SubnetConfig`] or a structured [`ConflictSet`].
    pub fn is_legal_subnet(
        &self,
        supernet: &SupernetSpec,
        per_layer_ids: &BTreeMap<usize, Vec<usize>>,
    ) -> Result<SubnetConfig, ConflictSet> {
        validate_candidate_subnet(supernet, per_layer_ids)
    }

    /// Deterministically draws up to `max_count` distinct non-heldout legal subnets using
    /// bounded construction + replayable rejection sampling (never enumerating exponentially).
    pub fn enumerate_or_sample_legal(
        &self,
        supernet: &SupernetSpec,
        max_count: usize,
        max_attempts: usize,
        seed: u64,
    ) -> Result<Vec<SampledSubnet>, ConflictSet> {
        if max_count == 0 {
            return Ok(Vec::new());
        }
        // Check baseline satisfiability first (mandatory set + min_k + memory + mutex conflicts).
        let base_mandatory = build_minimal_mandatory_selection(supernet)?;
        let mut results: Vec<SampledSubnet> = Vec::new();
        let mut seen_keys: BTreeSet<CanonicalSubnetKey> = BTreeSet::new();

        // Always include max_subnet first if it is legal and not heldout.
        if !self.heldout_keys.contains(&self.max_subnet.key)
            && validate_candidate_subnet(
                supernet,
                &self.max_subnet.key.per_layer_sorted_original_ids,
            )
            .is_ok()
        {
            seen_keys.insert(self.max_subnet.key.clone());
            results.push(SampledSubnet {
                config: self.max_subnet.clone(),
                proposal_prob: 1.0,
                rejected_before_accept: 0,
            });
            if results.len() >= max_count {
                return Ok(results);
            }
        }

        // Try the minimal mandatory legal completion deterministically.
        if let Ok(min_cfg) = validate_candidate_subnet(supernet, &base_mandatory) {
            if !self.heldout_keys.contains(&min_cfg.key) && seen_keys.insert(min_cfg.key.clone()) {
                results.push(SampledSubnet {
                    config: min_cfg,
                    proposal_prob: 1.0,
                    rejected_before_accept: 0,
                });
                if results.len() >= max_count {
                    return Ok(results);
                }
            }
        }

        // Bounded deterministic xorshift64* rejection sampling.
        let mut rng = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        let mut rejected = 0_usize;
        let mut last_conflict: Option<ConflictSet> = None;

        for attempt in 0..max_attempts {
            let mut proposal: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            let mut log_prob = 0.0_f64;

            for pool in &supernet.layer_pools {
                let l = pool.layer_index;
                let mut selected: BTreeSet<usize> = base_mandatory
                    .get(&l)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .collect();

                let remaining: Vec<usize> = pool
                    .new_to_old
                    .iter()
                    .copied()
                    .filter(|id| !selected.contains(id))
                    .collect();
                let min_need = supernet.constraints.min_k.max(pool.k);
                let max_allow = supernet.constraints.max_experts.min(pool.new_to_old.len());
                let lo = min_need.max(selected.len());
                if lo > max_allow {
                    return Err(ConflictSet {
                        layer_index: Some(l),
                        reasons: vec![format!(
                            "required/min_k count {lo} exceeds max_experts {max_allow}"
                        )],
                        conflicting_expert_ids: selected.into_iter().collect(),
                    });
                }
                let span = max_allow - lo + 1;
                let target_size = lo + (xorshift64(&mut rng) as usize % span);
                log_prob -= (span as f64).ln();

                // Fisher-Yates deterministic partial shuffle on remaining candidates.
                let mut avail = remaining;
                while selected.len() < target_size && !avail.is_empty() {
                    let pick_idx = (xorshift64(&mut rng) as usize) % avail.len();
                    let picked = avail.swap_remove(pick_idx);
                    log_prob -= ((avail.len() + 1) as f64).ln();
                    selected.insert(picked);
                    // Close over any coupled group containing `picked`.
                    if let Some(groups) = supernet.constraints.coupled_groups.get(&l) {
                        for grp in groups {
                            if grp.contains(&picked) {
                                for &m in grp {
                                    selected.insert(m);
                                }
                            }
                        }
                    }
                }
                proposal.insert(l, selected.into_iter().collect());
            }

            match validate_candidate_subnet(supernet, &proposal) {
                Ok(cfg) => {
                    if self.heldout_keys.contains(&cfg.key) || !seen_keys.insert(cfg.key.clone()) {
                        rejected += 1;
                        continue;
                    }
                    let proposal_prob = log_prob.exp().clamp(f64::MIN_POSITIVE, 1.0);
                    results.push(SampledSubnet {
                        config: cfg,
                        proposal_prob,
                        rejected_before_accept: rejected,
                    });
                    rejected = 0;
                    if results.len() >= max_count {
                        break;
                    }
                }
                Err(conflict) => {
                    rejected += 1;
                    last_conflict = Some(conflict);
                }
            }
            if attempt + 1 == max_attempts && results.is_empty() {
                return Err(last_conflict.unwrap_or(ConflictSet {
                    layer_index: None,
                    reasons: vec![
                        "no legal non-heldout subnet found within sampling budget".to_string(),
                    ],
                    conflicting_expert_ids: Vec::new(),
                }));
            }
        }

        if results.is_empty() {
            return Err(last_conflict.unwrap_or(ConflictSet {
                layer_index: None,
                reasons: vec!["unsatisfiable supernet constraint set".to_string()],
                conflicting_expert_ids: Vec::new(),
            }));
        }
        Ok(results)
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Versioned B1 supernet specification preserving original source IDs, shared edges,
/// capability boundaries, and legal subnet constraints (`B1.01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupernetSpec {
    pub schema: String,
    pub version: u32,
    pub supernet_id: String,
    pub handoff_sha256: String,
    pub parent_digest: String,
    pub tokenizer_sha256: String,
    pub entry_mode: EntryMode,
    pub data_roles: Vec<DataRole>,
    pub layer_pools: Vec<LayerExpertPool>,
    pub shared_edges: Vec<SharedEdgeSpec>,
    pub topology_nodes: Vec<String>,
    pub topology_edges: Vec<(String, String)>,
    pub constraints: SubnetConstraintSet,
    pub heldout_subnets: Vec<CanonicalSubnetKey>,
    pub state_protocol: String,
}

impl SupernetSpec {
    /// Constructs and verifies a [`SupernetSpec`] + [`LegalSubnetIndex`] from a validated
    /// [`AHandoffManifest`], rejecting cross-version maps, topology cycles, unverified capability
    /// labels, non-compliant data roles, or unsatisfiable constraints.
    #[allow(clippy::too_many_arguments)]
    pub fn from_handoff(
        manifest: &AHandoffManifest,
        supernet_id: impl Into<String>,
        shared_edges: Vec<SharedEdgeSpec>,
        topology_nodes: Vec<String>,
        topology_edges: Vec<(String, String)>,
        capability_labels: &BTreeMap<(usize, usize), Vec<VerifiedCapabilityLabel>>,
        constraints: SubnetConstraintSet,
        heldout_subnets: Vec<CanonicalSubnetKey>,
        production_mode: bool,
    ) -> CoreResult<(Self, LegalSubnetIndex)> {
        let report = validate_handoff(manifest, production_mode)?;
        if manifest.maps.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &manifest.parent_digest,
                Some("supernet".to_string()),
                Some("maps".to_string()),
                "at least one layer surgery map",
                "0 maps",
                "include per-layer bidirectional surgery maps in AHandoffManifest",
            )));
        }

        let mut layer_pools = Vec::with_capacity(manifest.maps.len());
        for mp in &manifest.maps {
            if mp.schema_version != manifest.version {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &manifest.parent_digest,
                    Some(mp.map_id.clone()),
                    Some("schema_version".to_string()),
                    manifest.version.to_string(),
                    mp.schema_version.to_string(),
                    "reject cross-version surgery maps when importing supernet",
                )));
            }
            let mut experts = Vec::with_capacity(mp.new_to_old.len());
            for (local_slot, &orig_id) in mp.new_to_old.iter().enumerate() {
                let channels = mp
                    .channel_indices
                    .get(local_slot)
                    .cloned()
                    .unwrap_or_else(|| (0..mp.width_child).collect());
                let labels = capability_labels
                    .get(&(mp.layer_index, orig_id))
                    .cloned()
                    .unwrap_or_default();
                let param_bytes = (channels.len().max(1) as u64) * 3 * 4;
                experts.push(ExpertSlotSpec {
                    original_expert_id: orig_id,
                    local_slot,
                    source_layer: mp.layer_index,
                    source_group: Some(mp.map_id.clone()),
                    tensor_keys: vec![
                        format!("blk.{}.ffn_gate.{}", mp.layer_index, orig_id),
                        format!("blk.{}.ffn_up.{}", mp.layer_index, orig_id),
                        format!("blk.{}.ffn_down.{}", mp.layer_index, orig_id),
                    ],
                    channels,
                    param_bytes,
                    capability_labels: labels,
                });
            }
            layer_pools.push(LayerExpertPool {
                layer_index: mp.layer_index,
                e_original: mp.e_original,
                k: mp.k,
                experts,
                shared_expert_preserved: mp.shared_preserved,
                shared_expert_bytes: if mp.shared_preserved { 4096 } else { 0 },
                width_child: mp.width_child,
                new_to_old: mp.new_to_old.clone(),
                old_to_new: mp.old_to_new.clone(),
            });
        }

        // Fold map-level protected IDs into constraints.protected so protection can never be dropped.
        let mut merged_constraints = constraints;
        for mp in &manifest.maps {
            let entry = merged_constraints
                .protected
                .entry(mp.layer_index)
                .or_default();
            for &p in &mp.protected {
                if !entry.contains(&p) {
                    entry.push(p);
                }
            }
            entry.sort_unstable();
        }

        let spec = Self {
            schema: TV_SUPERNET_SCHEMA_V1.to_string(),
            version: manifest.version,
            supernet_id: supernet_id.into(),
            handoff_sha256: report.canonical_sha256,
            parent_digest: manifest.parent_digest.clone(),
            tokenizer_sha256: manifest.teacher_tokenizer_sha256.clone(),
            entry_mode: manifest.entry_mode,
            data_roles: manifest.data_roles.clone(),
            layer_pools,
            shared_edges,
            topology_nodes,
            topology_edges,
            constraints: merged_constraints,
            heldout_subnets,
            state_protocol: manifest.constraints.state_protocol.clone(),
        };
        let index = spec.verify()?;
        Ok((spec, index))
    }

    /// Verifies all supernet invariants: schema/version, data roles, topology acyclicity,
    /// shared edges, original-ID bijections, verified capability labels, and constraint satisfiability.
    pub fn verify(&self) -> CoreResult<LegalSubnetIndex> {
        if self.schema != TV_SUPERNET_SCHEMA_V1 || self.version != 1 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &self.parent_digest,
                Some(self.supernet_id.clone()),
                Some("schema/version".to_string()),
                format!("{TV_SUPERNET_SCHEMA_V1}@v1"),
                format!("{}@v{}", self.schema, self.version),
                "use tv-supernet/v1 version 1",
            )));
        }
        if self.data_roles.is_empty() || self.data_roles.contains(&DataRole::Sealed) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.parent_digest,
                Some(self.supernet_id.clone()),
                Some("data_roles".to_string()),
                "non-empty non-sealed data roles",
                format!("{:?}", self.data_roles),
                "forbid sealed splits inside B1 supernet training registry",
            )));
        }
        if self.layer_pools.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &self.parent_digest,
                Some(self.supernet_id.clone()),
                Some("layer_pools".to_string()),
                ">= 1 layer expert pool",
                "0 pools",
                "populate at least one layer pool in SupernetSpec",
            )));
        }
        if self.state_protocol != self.constraints.state_protocol {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.parent_digest,
                Some(self.supernet_id.clone()),
                Some("state_protocol".to_string()),
                &self.state_protocol,
                &self.constraints.state_protocol,
                "align supernet and constraint state protocols",
            )));
        }

        // 1. Validate topology nodes, shared edges, and acyclic topology (Kahn's algorithm).
        let node_set: BTreeSet<&str> = self.topology_nodes.iter().map(String::as_str).collect();
        if node_set.len() != self.topology_nodes.len() || self.topology_nodes.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::GraphCycle,
                &self.parent_digest,
                Some(self.supernet_id.clone()),
                Some("topology_nodes".to_string()),
                "non-empty unique topology nodes",
                format!("len={}", self.topology_nodes.len()),
                "declare unique topology node IDs",
            )));
        }
        let mut all_edges: Vec<(&str, &str)> = Vec::new();
        for (src, dst) in &self.topology_edges {
            if !node_set.contains(src.as_str()) || !node_set.contains(dst.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &self.parent_digest,
                    Some(self.supernet_id.clone()),
                    Some(format!("{src}->{dst}")),
                    "topology edge endpoints in topology_nodes",
                    format!("{src}->{dst}"),
                    "reference only declared topology nodes",
                )));
            }
            all_edges.push((src.as_str(), dst.as_str()));
        }
        for se in &self.shared_edges {
            if !node_set.contains(se.from_node.as_str()) || !node_set.contains(se.to_node.as_str())
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &self.parent_digest,
                    Some(se.edge_id.clone()),
                    Some(format!("{}->{}", se.from_node, se.to_node)),
                    "shared edge endpoints in topology_nodes",
                    format!("{}->{}", se.from_node, se.to_node),
                    "attach shared edges only to declared topology nodes",
                )));
            }
            all_edges.push((se.from_node.as_str(), se.to_node.as_str()));
        }
        verify_acyclic_topology(&self.topology_nodes, &all_edges, &self.parent_digest)?;

        // 2. Validate per-layer pools, original IDs, tensor closures, and capability label evidence.
        let mut seen_layers = BTreeSet::new();
        let mut max_ids: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for pool in &self.layer_pools {
            if !seen_layers.insert(pool.layer_index) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &self.parent_digest,
                    Some(format!("layer.{}", pool.layer_index)),
                    Some("layer_index".to_string()),
                    "unique layer_index",
                    pool.layer_index.to_string(),
                    "deduplicate layer pools",
                )));
            }
            if pool.experts.len() != pool.new_to_old.len()
                || pool.old_to_new.len() != pool.e_original
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &self.parent_digest,
                    Some(format!("layer.{}", pool.layer_index)),
                    Some("new_to_old".to_string()),
                    "consistent experts, new_to_old, and old_to_new lengths",
                    format!(
                        "experts={} keep={} inv={}",
                        pool.experts.len(),
                        pool.new_to_old.len(),
                        pool.old_to_new.len()
                    ),
                    "keep expert pool tables synchronized with bidirectional original-ID maps",
                )));
            }
            if self.constraints.width_block_align == 0
                || pool.width_child == 0
                || pool.width_child % self.constraints.width_block_align != 0
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightAlias,
                    &self.parent_digest,
                    Some(format!("layer.{}", pool.layer_index)),
                    Some("width_child".to_string()),
                    format!(
                        "positive multiple of width_block_align={}",
                        self.constraints.width_block_align
                    ),
                    pool.width_child.to_string(),
                    "align child channel width to width_block_align",
                )));
            }
            for (slot, exp) in pool.experts.iter().enumerate() {
                if exp.local_slot != slot || exp.original_expert_id != pool.new_to_old[slot] {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        &self.parent_digest,
                        Some(format!("layer.{}", pool.layer_index)),
                        Some(format!("slot.{slot}")),
                        format!("original_id={}", pool.new_to_old[slot]),
                        format!("slot={} orig={}", exp.local_slot, exp.original_expert_id),
                        "preserve exact original source IDs per local slot",
                    )));
                }
                if exp.tensor_keys.is_empty() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &self.parent_digest,
                        Some(format!(
                            "layer.{}.e{}",
                            pool.layer_index, exp.original_expert_id
                        )),
                        Some("tensor_keys".to_string()),
                        "complete expert tensor closure",
                        "[]",
                        "attach full gate/up/down tensor keys to every expert slot",
                    )));
                }
                for lbl in &exp.capability_labels {
                    if lbl.label.trim().is_empty()
                        || !is_valid_sha256_hex(&lbl.evidence_sha256)
                        || !lbl.has_causal_ablation
                    {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::StaleSnapshot,
                            &self.parent_digest,
                            Some(format!(
                                "layer.{}.e{}",
                                pool.layer_index, exp.original_expert_id
                            )),
                            Some(format!("capability_label:{}", lbl.label)),
                            "verified capability label with causal ablation and SHA-256 evidence",
                            format!(
                                "causal={} sha={}",
                                lbl.has_causal_ablation, lbl.evidence_sha256
                            ),
                            "reject frequency-only or unverified capability labels",
                        )));
                    }
                }
            }
            max_ids.insert(pool.layer_index, pool.new_to_old.clone());
        }

        // 3. Verify baseline constraint satisfiability & compile LegalSubnetIndex.
        let mandatory = build_minimal_mandatory_selection(self)
            .map_err(|c| conflict_to_err(&self.parent_digest, c))?;
        let _ = validate_candidate_subnet(self, &mandatory)
            .map_err(|c| conflict_to_err(&self.parent_digest, c))?;

        let max_subnet = validate_candidate_subnet(self, &max_ids)
            .map_err(|c| conflict_to_err(&self.parent_digest, c))?;

        let mut heldout_keys = BTreeSet::new();
        for hk in &self.heldout_subnets {
            let norm = CanonicalSubnetKey::new(
                hk.per_layer_sorted_original_ids.clone(),
                hk.per_layer_width.clone(),
            )?;
            if norm == max_subnet.key {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &self.parent_digest,
                    Some(self.supernet_id.clone()),
                    Some("heldout_subnets".to_string()),
                    "heldout subnets strictly distinct from max_subnet",
                    "heldout overlaps full max_subnet",
                    "keep full max_subnet in training set and hold out a strict legal sub-configuration",
                )));
            }
            heldout_keys.insert(norm);
        }

        Ok(LegalSubnetIndex {
            max_subnet,
            heldout_keys,
        })
    }
}

fn verify_acyclic_topology(
    nodes: &[String],
    edges: &[(&str, &str)],
    graph_digest: &str,
) -> CoreResult<()> {
    let idx_of: BTreeMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let n = nodes.len();
    let mut indegree = vec![0_usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(u, v) in edges {
        let ui = idx_of[u];
        let vi = idx_of[v];
        if ui == vi {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::GraphCycle,
                graph_digest,
                Some(u.to_string()),
                None,
                "acyclic supernet topology",
                format!("self-loop on `{u}`"),
                "remove self-loops from supernet topology",
            )));
        }
        adj[ui].push(vi);
        indegree[vi] += 1;
    }
    let mut q = VecDeque::new();
    for (i, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            q.push_back(i);
        }
    }
    let mut visited = 0_usize;
    while let Some(u) = q.pop_front() {
        visited += 1;
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                q.push_back(v);
            }
        }
    }
    if visited != n {
        let first = indegree
            .iter()
            .position(|&d| d > 0)
            .map(|i| nodes[i].clone());
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::GraphCycle,
            graph_digest,
            first,
            None,
            format!("{n} acyclic topology nodes"),
            format!("cycle across {} supernet topology nodes", n - visited),
            "break cycles in supernet topology_edges or shared_edges",
        )));
    }
    Ok(())
}

fn build_minimal_mandatory_selection(
    supernet: &SupernetSpec,
) -> Result<BTreeMap<usize, Vec<usize>>, ConflictSet> {
    let mut out = BTreeMap::new();
    for pool in &supernet.layer_pools {
        let l = pool.layer_index;
        let pool_set: BTreeSet<usize> = pool.new_to_old.iter().copied().collect();
        let mut selected: BTreeSet<usize> = BTreeSet::new();

        for id in supernet
            .constraints
            .required
            .get(&l)
            .into_iter()
            .flatten()
            .chain(supernet.constraints.protected.get(&l).into_iter().flatten())
        {
            if !pool_set.contains(id) {
                return Err(ConflictSet {
                    layer_index: Some(l),
                    reasons: vec![format!(
                        "required/protected expert {id} missing from layer {l} pool"
                    )],
                    conflicting_expert_ids: vec![*id],
                });
            }
            selected.insert(*id);
        }

        // Fixed-point closure over coupled_groups.
        let mut changed = true;
        while changed {
            changed = false;
            if let Some(groups) = supernet.constraints.coupled_groups.get(&l) {
                for grp in groups {
                    if grp.iter().any(|m| selected.contains(m)) {
                        for &m in grp {
                            if !pool_set.contains(&m) {
                                return Err(ConflictSet {
                                    layer_index: Some(l),
                                    reasons: vec![format!(
                                        "coupled group member {m} missing from layer {l} pool"
                                    )],
                                    conflicting_expert_ids: grp.clone(),
                                });
                            }
                            if selected.insert(m) {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        // Check mutex conflicts among mandatory experts immediately.
        if let Some(pairs) = supernet.constraints.mutex_pairs.get(&l) {
            for &(a, b) in pairs {
                if selected.contains(&a) && selected.contains(&b) {
                    return Err(ConflictSet {
                        layer_index: Some(l),
                        reasons: vec![format!(
                            "unsatisfiable conflict: experts ({a}, {b}) are both mandatory and mutually exclusive"
                        )],
                        conflicting_expert_ids: vec![a, b],
                    });
                }
            }
        }

        // Fill up to min_k using lowest original IDs not conflicting with mutex constraints.
        let min_need = supernet.constraints.min_k.max(pool.k);
        if selected.len() < min_need {
            for &cand in &pool.new_to_old {
                if selected.contains(&cand) {
                    continue;
                }
                let mut tentative = selected.clone();
                tentative.insert(cand);
                if let Some(groups) = supernet.constraints.coupled_groups.get(&l) {
                    for grp in groups {
                        if grp.contains(&cand) {
                            for &m in grp {
                                tentative.insert(m);
                            }
                        }
                    }
                }
                let mutex_clash = supernet
                    .constraints
                    .mutex_pairs
                    .get(&l)
                    .is_some_and(|pairs| {
                        pairs
                            .iter()
                            .any(|&(a, b)| tentative.contains(&a) && tentative.contains(&b))
                    });
                if !mutex_clash && tentative.len() <= supernet.constraints.max_experts {
                    selected = tentative;
                }
                if selected.len() >= min_need {
                    break;
                }
            }
        }
        out.insert(l, selected.into_iter().collect());
    }
    Ok(out)
}

fn validate_candidate_subnet(
    supernet: &SupernetSpec,
    per_layer_ids: &BTreeMap<usize, Vec<usize>>,
) -> Result<SubnetConfig, ConflictSet> {
    let mut reasons = Vec::new();
    let mut conflicting = Vec::new();
    let mut widths = BTreeMap::new();
    let mut total_bytes = 0_u64;

    // Count required shared edges once (never double-counting shared parameters).
    let mut active_shared_edges = Vec::new();
    let mut seen_shared_params = BTreeSet::new();
    for se in &supernet.shared_edges {
        if se.required {
            active_shared_edges.push(se.edge_id.clone());
            if seen_shared_params.insert(se.shared_param_id.as_str()) {
                total_bytes = total_bytes.saturating_add(se.shared_bytes);
            }
        }
    }

    for pool in &supernet.layer_pools {
        let l = pool.layer_index;
        widths.insert(l, pool.width_child);
        let Some(chosen_raw) = per_layer_ids.get(&l) else {
            return Err(ConflictSet {
                layer_index: Some(l),
                reasons: vec![format!("missing expert selection for layer {l}")],
                conflicting_expert_ids: Vec::new(),
            });
        };
        let pool_by_orig: BTreeMap<usize, &ExpertSlotSpec> = pool
            .experts
            .iter()
            .map(|e| (e.original_expert_id, e))
            .collect();
        let mut chosen = BTreeSet::new();
        for &id in chosen_raw {
            if !chosen.insert(id) {
                reasons.push(format!("layer {l}: duplicate expert ID {id}"));
                conflicting.push(id);
            }
            if !pool_by_orig.contains_key(&id) {
                reasons.push(format!("layer {l}: expert ID {id} not in supernet pool"));
                conflicting.push(id);
            }
        }

        let min_need = supernet.constraints.min_k.max(pool.k);
        if chosen.len() < min_need {
            reasons.push(format!(
                "layer {l}: selected {} experts < min_k {min_need}",
                chosen.len()
            ));
        }
        if chosen.len() > supernet.constraints.max_experts {
            reasons.push(format!(
                "layer {l}: selected {} experts > max_experts {}",
                chosen.len(),
                supernet.constraints.max_experts
            ));
        }
        if let Some(reqs) = supernet.constraints.required.get(&l) {
            for &r in reqs {
                if !chosen.contains(&r) {
                    reasons.push(format!("layer {l}: missing required expert {r}"));
                    conflicting.push(r);
                }
            }
        }
        if let Some(prots) = supernet.constraints.protected.get(&l) {
            for &p in prots {
                if !chosen.contains(&p) {
                    reasons.push(format!("layer {l}: missing protected expert {p}"));
                    conflicting.push(p);
                }
            }
        }
        if let Some(pairs) = supernet.constraints.mutex_pairs.get(&l) {
            for &(a, b) in pairs {
                if chosen.contains(&a) && chosen.contains(&b) {
                    reasons.push(format!("layer {l}: mutex pair ({a}, {b}) both selected"));
                    conflicting.push(a);
                    conflicting.push(b);
                }
            }
        }
        if let Some(groups) = supernet.constraints.coupled_groups.get(&l) {
            for grp in groups {
                let present = grp.iter().filter(|m| chosen.contains(m)).count();
                if present > 0 && present != grp.len() {
                    reasons.push(format!(
                        "layer {l}: coupled group {grp:?} partially selected ({present}/{})",
                        grp.len()
                    ));
                    conflicting.extend_from_slice(grp);
                }
            }
        }

        if pool.shared_expert_preserved {
            total_bytes = total_bytes.saturating_add(pool.shared_expert_bytes);
        }
        for id in &chosen {
            if let Some(exp) = pool_by_orig.get(id) {
                total_bytes = total_bytes.saturating_add(exp.param_bytes);
            }
        }
    }

    if supernet.constraints.memory_cap_bytes > 0
        && total_bytes > supernet.constraints.memory_cap_bytes
    {
        reasons.push(format!(
            "estimated memory {total_bytes} bytes exceeds memory_cap_bytes {}",
            supernet.constraints.memory_cap_bytes
        ));
    }

    if !reasons.is_empty() {
        conflicting.sort_unstable();
        conflicting.dedup();
        return Err(ConflictSet {
            layer_index: None,
            reasons,
            conflicting_expert_ids: conflicting,
        });
    }

    let key = CanonicalSubnetKey::new(per_layer_ids.clone(), widths).map_err(|_| ConflictSet {
        layer_index: None,
        reasons: vec!["invalid canonical subnet key".to_string()],
        conflicting_expert_ids: Vec::new(),
    })?;
    let subnet_id = format!("subnet-{}", &key.canonical_digest()[..16]);
    Ok(SubnetConfig {
        subnet_id,
        key,
        active_shared_edges,
        estimated_memory_bytes: total_bytes,
        state_protocol: supernet.state_protocol.clone(),
    })
}

fn conflict_to_err(graph_digest: &str, c: ConflictSet) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::PortSemantics,
        graph_digest,
        c.layer_index
            .map(|l| format!("layer.{l}"))
            .or_else(|| Some("supernet.constraints".to_string())),
        Some(format!("conflicts:{:?}", c.conflicting_expert_ids)),
        "satisfiable legal subnet constraint set",
        c.reasons.join("; "),
        "resolve conflicting required/protected/mutex/memory constraints",
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::canonical::sha256_hex;
    use crate::handoff::tests::sample_production_handoff;

    fn sample_shared_edges() -> Vec<SharedEdgeSpec> {
        vec![SharedEdgeSpec {
            edge_id: "se.backbone".to_string(),
            from_node: "embed".to_string(),
            to_node: "layer.0".to_string(),
            shared_param_id: "backbone.norm".to_string(),
            shared_bytes: 2048,
            required: true,
        }]
    }

    fn sample_constraints() -> SubnetConstraintSet {
        SubnetConstraintSet {
            required: BTreeMap::from([(0, vec![2])]),
            protected: BTreeMap::from([(0, vec![2])]),
            mutex_pairs: BTreeMap::new(),
            coupled_groups: BTreeMap::new(),
            min_k: 2,
            max_experts: 4,
            width_block_align: 1,
            memory_cap_bytes: 16 * 1024 * 1024,
            state_protocol: "deltanet_kv:v1".to_string(),
        }
    }

    #[test]
    fn t_b1_01_pos_import_export_reload_preserves_topology_source_ids_shared_edges_and_heldout() {
        let handoff = sample_production_handoff();
        let cap_labels = BTreeMap::from([(
            (0_usize, 2_usize),
            vec![VerifiedCapabilityLabel {
                label: "security_reasoning_verified".to_string(),
                evidence_sha256: sha256_hex(b"causal-ablation-l0-e2"),
                has_causal_ablation: true,
            }],
        )]);
        let heldout = vec![
            CanonicalSubnetKey::new(BTreeMap::from([(0, vec![2, 7])]), BTreeMap::from([(0, 3)]))
                .unwrap(),
        ];

        let (supernet, index) = SupernetSpec::from_handoff(
            &handoff,
            "supernet-qwen4-v1",
            sample_shared_edges(),
            vec!["embed".into(), "layer.0".into(), "lm_head".into()],
            vec![
                ("embed".into(), "layer.0".into()),
                ("layer.0".into(), "lm_head".into()),
            ],
            &cap_labels,
            sample_constraints(),
            heldout,
            true,
        )
        .unwrap();

        // Export -> reload -> verify preserves exact topology, original source IDs, shared edges, and digest!
        let json = supernet.to_canonical_json();
        let (reloaded, reloaded_idx) = SupernetSpec::from_json_str(&json).unwrap();
        assert_eq!(reloaded, supernet);
        assert_eq!(reloaded.canonical_sha256(), supernet.canonical_sha256());
        assert_eq!(reloaded.layer_pools[0].new_to_old, vec![0, 2, 4, 7]);
        assert_eq!(reloaded.shared_edges, sample_shared_edges());
        assert_eq!(reloaded.topology_edges, supernet.topology_edges);

        // Reversed-order candidate `[7, 2]` MUST match heldout `[2, 7]` via CanonicalSubnetKey!
        let reversed = BTreeMap::from([(0, vec![7, 2])]);
        let widths = BTreeMap::from([(0, 3)]);
        assert!(reloaded_idx.is_heldout(&reversed, &widths).unwrap());
        assert!(index.is_heldout(&reversed, &widths).unwrap());

        // Legal check passes for `[0, 2]` and rejects dropping protected `2` (`[0, 7]`).
        assert!(
            reloaded_idx
                .is_legal_subnet(&reloaded, &BTreeMap::from([(0, vec![0, 2])]))
                .is_ok()
        );
        assert!(
            reloaded_idx
                .is_legal_subnet(&reloaded, &BTreeMap::from([(0, vec![0, 7])]))
                .is_err()
        );

        // Bounded deterministic sampling yields non-heldout legal subnets and excludes `[2, 7]`.
        let sampled = reloaded_idx
            .enumerate_or_sample_legal(&reloaded, 3, 64, 42)
            .unwrap();
        assert!(!sampled.is_empty());
        for s in &sampled {
            assert!(!reloaded_idx.heldout_keys.contains(&s.config.key));
            assert!(
                reloaded_idx
                    .is_legal_subnet(&reloaded, &s.config.key.per_layer_sorted_original_ids)
                    .is_ok()
            );
        }
    }

    #[test]
    fn t_b1_01_neg_rejects_cross_version_map_cycle_unverified_label_sealed_role_and_conflicts() {
        let base_handoff = sample_production_handoff();
        let nodes = vec![
            "embed".to_string(),
            "layer.0".to_string(),
            "lm_head".to_string(),
        ];
        let edges = vec![
            ("embed".to_string(), "layer.0".to_string()),
            ("layer.0".to_string(), "lm_head".to_string()),
        ];

        // 1. Cross-version map rejected.
        let mut cross_ver = base_handoff.clone();
        cross_ver.maps[0].schema_version = 2;
        assert!(
            SupernetSpec::from_handoff(
                &cross_ver,
                "sn-xver",
                sample_shared_edges(),
                nodes.clone(),
                edges.clone(),
                &BTreeMap::new(),
                sample_constraints(),
                Vec::new(),
                true,
            )
            .is_err()
        );

        // 2. Cyclic topology rejected with GraphCycle.
        let cyclic_edges = vec![
            ("embed".to_string(), "layer.0".to_string()),
            ("layer.0".to_string(), "lm_head".to_string()),
            ("lm_head".to_string(), "embed".to_string()),
        ];
        assert_eq!(
            SupernetSpec::from_handoff(
                &base_handoff,
                "sn-cyc",
                sample_shared_edges(),
                nodes.clone(),
                cyclic_edges,
                &BTreeMap::new(),
                sample_constraints(),
                Vec::new(),
                true,
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::GraphCycle)
        );

        // 3. Unverified / frequency-only capability label rejected!
        let bad_labels = BTreeMap::from([(
            (0_usize, 2_usize),
            vec![VerifiedCapabilityLabel {
                label: "frequency_only_guess".to_string(),
                evidence_sha256: sha256_hex(b"freq"),
                has_causal_ablation: false,
            }],
        )]);
        assert!(
            SupernetSpec::from_handoff(
                &base_handoff,
                "sn-unver",
                sample_shared_edges(),
                nodes.clone(),
                edges.clone(),
                &bad_labels,
                sample_constraints(),
                Vec::new(),
                true,
            )
            .is_err()
        );

        // 4. Non-compliant `Sealed` data role rejected!
        let mut sealed_handoff = base_handoff.clone();
        sealed_handoff.data_roles.push(DataRole::Sealed);
        assert!(
            SupernetSpec::from_handoff(
                &sealed_handoff,
                "sn-sealed",
                sample_shared_edges(),
                nodes.clone(),
                edges.clone(),
                &BTreeMap::new(),
                sample_constraints(),
                Vec::new(),
                true,
            )
            .is_err()
        );

        // 5. Unsatisfiable constraint conflict: required experts (0, 2) are ALSO mutex!
        let mut unsat = sample_constraints();
        unsat.required = BTreeMap::from([(0, vec![0, 2])]);
        unsat.mutex_pairs = BTreeMap::from([(0, vec![(0, 2)])]);
        let err_unsat = SupernetSpec::from_handoff(
            &base_handoff,
            "sn-unsat",
            sample_shared_edges(),
            nodes,
            edges,
            &BTreeMap::new(),
            unsat,
            Vec::new(),
            true,
        )
        .unwrap_err();
        assert!(
            err_unsat.to_string().contains("mutually exclusive"),
            "err={err_unsat}"
        );
    }
}
