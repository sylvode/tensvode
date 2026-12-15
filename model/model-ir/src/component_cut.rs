//! Component cut boundary extraction, transitive weight/alias closure, state protocol
//! isolation, and standalone/overlay validation (`A2.01`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_config::DocValue;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};

use crate::canonical::canonical_doc_sha256;
use crate::graph::{
    ComposeFamilyId, PortSpec, RollbackStrategy, StateKind, VerifiedGraph, WeightRef,
};

/// Schema identifier for canonical Tensvode component cut manifests.
pub const TV_COMPONENT_MANIFEST_SCHEMA_V1: &str = "tv-component-manifest/v1";

/// Delivery and isolation class for an extracted component (`A2.01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentMode {
    StandaloneModel,
    StandaloneLayer,
    Overlay,
    AnalysisOnly,
}

impl ComponentMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StandaloneModel => "standalone_model",
            Self::StandaloneLayer => "standalone_layer",
            Self::Overlay => "overlay",
            Self::AnalysisOnly => "analysis_only",
        }
    }

    #[must_use]
    pub const fn is_standalone(self) -> bool {
        matches!(self, Self::StandaloneModel | Self::StandaloneLayer)
    }
}

/// Reversibility storage policy for deleted or transformed weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InverseMode {
    SelfContained,
    ParentRequired,
}

impl InverseMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SelfContained => "self_contained",
            Self::ParentRequired => "parent_required",
        }
    }
}

/// Provenance, licensing, and usage rights carried across component cuts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RightsChain {
    pub license_id: String,
    pub parent_artifact_sha256: String,
    pub allow_training: bool,
    pub allow_redistribution: bool,
    pub attribution_chain: Vec<String>,
}

impl RightsChain {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert(
            "allow_redistribution".to_string(),
            DocValue::Bool(self.allow_redistribution),
        );
        m.insert(
            "allow_training".to_string(),
            DocValue::Bool(self.allow_training),
        );
        m.insert(
            "attribution_chain".to_string(),
            DocValue::Array(
                self.attribution_chain
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        m.insert(
            "license_id".to_string(),
            DocValue::Str(self.license_id.clone()),
        );
        m.insert(
            "parent_artifact_sha256".to_string(),
            DocValue::Str(self.parent_artifact_sha256.clone()),
        );
        DocValue::Table(m)
    }
}

/// Declarative specification selecting nodes, layers, or regions to extract from a [`VerifiedGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CutSpec {
    pub cut_id: String,
    pub mode: ComponentMode,
    pub target_node_ids: Vec<String>,
    pub target_layers: Vec<usize>,
    pub target_region_ids: Vec<String>,
    pub inverse_mode: InverseMode,
    pub rights: RightsChain,
    /// Observed parent directory reads during isolation check (MUST be `0` for standalone modes).
    pub parent_reads_observed: usize,
    /// Explicit parent graph digest required when `mode == ComponentMode::Overlay`.
    pub declared_parent_digest: Option<String>,
    /// Explicitly acknowledged external state protocols crossing the cut boundary.
    pub declared_external_state_protocols: Vec<String>,
}

/// Typed boundary tensor entering or leaving an extracted component cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundaryPort {
    pub value_name: String,
    pub port: Option<PortSpec>,
    pub external_node_id: Option<String>,
}

impl BoundaryPort {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        if let Some(ref ext) = self.external_node_id {
            m.insert("external_node_id".to_string(), DocValue::Str(ext.clone()));
        }
        if let Some(ref p) = self.port {
            m.insert("port".to_string(), p.to_doc());
        }
        m.insert(
            "value_name".to_string(),
            DocValue::Str(self.value_name.clone()),
        );
        DocValue::Table(m)
    }
}

/// Explicit state slot contract crossing or owned by an extracted component cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateProtocolBoundary {
    pub state_id: String,
    pub kind: StateKind,
    pub slot_index: usize,
    pub rollback_strategy: RollbackStrategy,
    pub cut_reads: bool,
    pub cut_writes: bool,
    pub external_reads: bool,
    pub external_writes: bool,
}

impl StateProtocolBoundary {
    #[must_use]
    pub fn to_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        m.insert("cut_reads".to_string(), DocValue::Bool(self.cut_reads));
        m.insert("cut_writes".to_string(), DocValue::Bool(self.cut_writes));
        m.insert(
            "external_reads".to_string(),
            DocValue::Bool(self.external_reads),
        );
        m.insert(
            "external_writes".to_string(),
            DocValue::Bool(self.external_writes),
        );
        m.insert(
            "kind".to_string(),
            DocValue::Str(format!("{:?}", self.kind)),
        );
        m.insert(
            "rollback_strategy".to_string(),
            DocValue::Str(format!("{:?}", self.rollback_strategy)),
        );
        m.insert(
            "slot_index".to_string(),
            DocValue::Int(self.slot_index as i64),
        );
        m.insert("state_id".to_string(), DocValue::Str(self.state_id.clone()));
        DocValue::Table(m)
    }
}

/// Verified component cut manifest capturing full boundary, closure, state protocol, and rights (`A2.01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComponentManifest {
    pub schema: String,
    pub cut_id: String,
    pub mode: ComponentMode,
    pub inverse_mode: InverseMode,
    pub parent_graph_digest: String,
    pub parent_dependency_digest: Option<String>,
    pub family: ComposeFamilyId,
    pub included_node_ids: Vec<String>,
    pub boundary_inputs: Vec<BoundaryPort>,
    pub boundary_outputs: Vec<BoundaryPort>,
    pub weight_closure: Vec<WeightRef>,
    pub alias_groups: BTreeMap<String, Vec<String>>,
    pub state_boundaries: Vec<StateProtocolBoundary>,
    pub rights: RightsChain,
    pub parent_reads: usize,
    pub standalone: bool,
    pub payload_sha256: String,
}

impl ComponentManifest {
    /// Deterministic canonical JSON representation of this component manifest.
    #[must_use]
    pub fn to_canonical_doc(&self) -> DocValue {
        let mut m = BTreeMap::new();
        let mut ag_map = BTreeMap::new();
        for (ag, ids) in &self.alias_groups {
            ag_map.insert(
                ag.clone(),
                DocValue::Array(ids.iter().cloned().map(DocValue::Str).collect()),
            );
        }
        m.insert("alias_groups".to_string(), DocValue::Table(ag_map));
        m.insert(
            "boundary_inputs".to_string(),
            DocValue::Array(
                self.boundary_inputs
                    .iter()
                    .map(BoundaryPort::to_doc)
                    .collect(),
            ),
        );
        m.insert(
            "boundary_outputs".to_string(),
            DocValue::Array(
                self.boundary_outputs
                    .iter()
                    .map(BoundaryPort::to_doc)
                    .collect(),
            ),
        );
        m.insert("cut_id".to_string(), DocValue::Str(self.cut_id.clone()));
        m.insert("family".to_string(), DocValue::Str(self.family.as_str()));
        m.insert(
            "included_node_ids".to_string(),
            DocValue::Array(
                self.included_node_ids
                    .iter()
                    .cloned()
                    .map(DocValue::Str)
                    .collect(),
            ),
        );
        m.insert(
            "inverse_mode".to_string(),
            DocValue::Str(self.inverse_mode.as_str().to_string()),
        );
        m.insert(
            "mode".to_string(),
            DocValue::Str(self.mode.as_str().to_string()),
        );
        if let Some(ref dep) = self.parent_dependency_digest {
            m.insert(
                "parent_dependency_digest".to_string(),
                DocValue::Str(dep.clone()),
            );
        }
        m.insert(
            "parent_graph_digest".to_string(),
            DocValue::Str(self.parent_graph_digest.clone()),
        );
        m.insert(
            "parent_reads".to_string(),
            DocValue::Int(self.parent_reads as i64),
        );
        m.insert("rights".to_string(), self.rights.to_doc());
        m.insert("schema".to_string(), DocValue::Str(self.schema.clone()));
        m.insert("standalone".to_string(), DocValue::Bool(self.standalone));
        m.insert(
            "state_boundaries".to_string(),
            DocValue::Array(
                self.state_boundaries
                    .iter()
                    .map(StateProtocolBoundary::to_doc)
                    .collect(),
            ),
        );
        m.insert(
            "weight_closure".to_string(),
            DocValue::Array(self.weight_closure.iter().map(WeightRef::to_doc).collect()),
        );
        DocValue::Table(m)
    }

    /// Computes canonical SHA-256 over the manifest structure and closure.
    #[must_use]
    pub fn compute_payload_sha256(&self) -> String {
        canonical_doc_sha256(&self.to_canonical_doc())
    }
}

/// Authoritative component cut extractor and closure validator (`A2.01`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ComponentCutValidator;

fn is_stateful_effect(eff: &str) -> bool {
    eff.starts_with("state_write:")
        || eff.starts_with("state_read:")
        || eff.starts_with("state_ref:")
        || matches!(
            eff,
            "kv_write"
                | "shortconv_write"
                | "deltanet_state"
                | "mamba_state"
                | "global_state"
                | "implicit_global_state"
        )
}

impl ComponentCutValidator {
    /// Extracts the cut subgraph from `graph`, computes boundary inputs/outputs, transitive
    /// weight/alias closure, state protocol boundary, and enforces mode/isolation invariants.
    pub fn extract_and_validate(
        graph: &VerifiedGraph,
        cut: &CutSpec,
    ) -> CoreResult<ComponentManifest> {
        let spec = graph.spec();
        let digest = graph.semantic_digest();

        if cut.cut_id.trim().is_empty() {
            return Err(CoreError::Config("CutSpec.cut_id cannot be empty"));
        }
        if cut.rights.license_id.trim().is_empty()
            || cut.rights.parent_artifact_sha256.trim().is_empty()
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                digest,
                Some(cut.cut_id.clone()),
                Some("rights".to_string()),
                "non-empty license_id and parent_artifact_sha256",
                "missing rights chain metadata",
                "populate RightsChain before cutting or exporting a component",
            )));
        }

        // 1. Resolve cut node membership from target_node_ids, target_layers, target_region_ids.
        let node_by_id: BTreeMap<&str, usize> = spec
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.stable_id.as_str(), i))
            .collect();
        let region_by_id: BTreeMap<&str, &crate::graph::RegionSpec> = spec
            .regions
            .iter()
            .map(|r| (r.region_id.as_str(), r))
            .collect();

        let mut selected_set: BTreeSet<String> = BTreeSet::new();
        for nid in &cut.target_node_ids {
            if !node_by_id.contains_key(nid.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    Some(cut.cut_id.clone()),
                    Some(nid.clone()),
                    "existing node stable_id in VerifiedGraph",
                    format!("unknown cut target node `{nid}`"),
                    "target only verified node IDs present in the graph",
                )));
            }
            selected_set.insert(nid.clone());
        }
        for rid in &cut.target_region_ids {
            let Some(reg) = region_by_id.get(rid.as_str()) else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    Some(cut.cut_id.clone()),
                    Some(rid.clone()),
                    "existing region_id in VerifiedGraph",
                    format!("unknown cut target region `{rid}`"),
                    "target only verified region IDs present in the graph",
                )));
            };
            for nid in &reg.node_ids {
                selected_set.insert(nid.clone());
            }
        }
        if !cut.target_layers.is_empty() {
            let layer_set: BTreeSet<usize> = cut.target_layers.iter().copied().collect();
            for node in &spec.nodes {
                if let Some(l) = node.physical_layer {
                    if layer_set.contains(&l) {
                        selected_set.insert(node.stable_id.clone());
                    }
                }
            }
        }
        if selected_set.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                digest,
                Some(cut.cut_id.clone()),
                None,
                "at least one selected node in component cut",
                "empty cut selection",
                "specify valid target_node_ids, target_layers, or target_region_ids",
            )));
        }

        // Preserve verified topological order for included nodes.
        let included_node_ids: Vec<String> = graph
            .topological_order()
            .iter()
            .filter(|id| selected_set.contains(*id))
            .cloned()
            .collect();

        // 2. Compute producer lookup and value ports across the full graph.
        let mut value_producer: BTreeMap<&str, &str> = BTreeMap::new();
        let mut value_port: BTreeMap<&str, &PortSpec> = BTreeMap::new();
        for (k, p) in &spec.inputs {
            value_port.insert(k.as_str(), p);
        }
        for node in &spec.nodes {
            for out in &node.outputs {
                value_producer.insert(out.as_str(), node.stable_id.as_str());
                if let Some(p) = node.output_ports.get(out) {
                    value_port.insert(out.as_str(), p);
                }
            }
        }

        // 3. Compute boundary inputs and boundary outputs.
        let mut cut_produced: BTreeSet<&str> = BTreeSet::new();
        let mut cut_consumed: BTreeSet<&str> = BTreeSet::new();
        for nid in &included_node_ids {
            let node = &spec.nodes[node_by_id[nid.as_str()]];
            for out in &node.outputs {
                cut_produced.insert(out.as_str());
            }
            for inp in &node.inputs {
                cut_consumed.insert(inp.as_str());
            }
        }

        let mut seen_b_in = BTreeSet::new();
        let mut boundary_inputs = Vec::new();
        for nid in &included_node_ids {
            let node = &spec.nodes[node_by_id[nid.as_str()]];
            for inp in &node.inputs {
                if !cut_produced.contains(inp.as_str()) && seen_b_in.insert(inp.as_str()) {
                    let port = node
                        .input_ports
                        .get(inp)
                        .or_else(|| value_port.get(inp.as_str()).copied())
                        .cloned();
                    boundary_inputs.push(BoundaryPort {
                        value_name: inp.clone(),
                        port,
                        external_node_id: value_producer
                            .get(inp.as_str())
                            .map(|s| (*s).to_string()),
                    });
                }
            }
        }

        // Values produced inside the cut that are consumed outside the cut or declared as graph outputs.
        let mut external_consumers: BTreeMap<&str, &str> = BTreeMap::new();
        for node in &spec.nodes {
            if selected_set.contains(&node.stable_id) {
                continue;
            }
            for inp in &node.inputs {
                if cut_produced.contains(inp.as_str()) {
                    external_consumers
                        .entry(inp.as_str())
                        .or_insert(node.stable_id.as_str());
                }
            }
        }
        let mut seen_b_out = BTreeSet::new();
        let mut boundary_outputs = Vec::new();
        for nid in &included_node_ids {
            let node = &spec.nodes[node_by_id[nid.as_str()]];
            for out in &node.outputs {
                let is_ext = external_consumers.contains_key(out.as_str())
                    || spec.outputs.contains_key(out)
                    || !cut_consumed.contains(out.as_str());
                if is_ext && seen_b_out.insert(out.as_str()) {
                    let port = node
                        .output_ports
                        .get(out)
                        .or_else(|| spec.outputs.get(out))
                        .cloned();
                    boundary_outputs.push(BoundaryPort {
                        value_name: out.clone(),
                        port,
                        external_node_id: external_consumers
                            .get(out.as_str())
                            .map(|s| (*s).to_string()),
                    });
                }
            }
        }

        // 4. Compute transitive weight & alias closure and detect shared-write alias conflicts.
        let weights_by_param: BTreeMap<&str, &WeightRef> = spec
            .weights
            .iter()
            .map(|w| (w.param_id.as_str(), w))
            .collect();
        let mut weights_by_alias: BTreeMap<&str, Vec<&WeightRef>> = BTreeMap::new();
        for w in &spec.weights {
            if let Some(ref ag) = w.alias_group {
                weights_by_alias.entry(ag.as_str()).or_default().push(w);
            }
        }

        let mut external_param_ids: BTreeSet<&str> = BTreeSet::new();
        for node in &spec.nodes {
            if !selected_set.contains(&node.stable_id) {
                for p in &node.params {
                    external_param_ids.insert(p.as_str());
                }
            }
        }

        let mut closure_param_ids: BTreeSet<String> = BTreeSet::new();
        let mut alias_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for nid in &included_node_ids {
            let node = &spec.nodes[node_by_id[nid.as_str()]];
            for param_id in &node.params {
                let Some(wref) = weights_by_param.get(param_id.as_str()).copied() else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        digest,
                        Some(node.stable_id.clone()),
                        Some(param_id.clone()),
                        "resolved WeightRef in graph weights table",
                        format!("unresolved external weight ref `{param_id}`"),
                        "bind every cut parameter in GraphSpec.weights before extraction",
                    )));
                };
                if wref.artifact_sha256.trim().is_empty() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        digest,
                        Some(node.stable_id.clone()),
                        Some(param_id.clone()),
                        "non-empty artifact_sha256",
                        "<empty>",
                        "bind weight closure entries to verified artifact SHA-256 digests",
                    )));
                }
                closure_param_ids.insert(wref.param_id.clone());

                if let Some(ref ag) = wref.alias_group {
                    let members = weights_by_alias
                        .get(ag.as_str())
                        .cloned()
                        .unwrap_or_default();
                    let mut member_ids = Vec::with_capacity(members.len());
                    for peer in members {
                        // Reject shared-write alias conflict across the cut boundary!
                        let peer_used_externally =
                            external_param_ids.contains(peer.param_id.as_str());
                        if (wref.trainable || peer.trainable)
                            && peer_used_externally
                            && cut.mode.is_standalone()
                        {
                            return Err(CoreError::compose(ComposeDiagnostic::new(
                                ComposeErrorCode::WeightAlias,
                                digest,
                                Some(node.stable_id.clone()),
                                Some(ag.clone()),
                                "isolated writable weight or cloned copy across cut boundary",
                                format!(
                                    "shared writable alias_group `{ag}` links `{}` with external param `{}`",
                                    wref.param_id, peer.param_id
                                ),
                                "clone aliased writable weights before cutting a standalone component",
                            )));
                        }
                        closure_param_ids.insert(peer.param_id.clone());
                        member_ids.push(peer.param_id.clone());
                    }
                    member_ids.sort();
                    member_ids.dedup();
                    alias_groups.insert(ag.clone(), member_ids);
                }
            }
        }

        let mut weight_closure = Vec::with_capacity(closure_param_ids.len());
        for pid in &closure_param_ids {
            if let Some(wref) = weights_by_param.get(pid.as_str()) {
                wref.validate_slice_alignment(digest)?;
                weight_closure.push((*wref).clone());
            }
        }

        // 5. State protocol boundary & implicit global state / shared-write conflict checks.
        let mut backed_nodes_for_state: BTreeSet<&str> = BTreeSet::new();
        let mut state_boundaries = Vec::new();
        for st in &spec.states {
            let cut_reads = st.readers.iter().any(|r| selected_set.contains(r));
            let cut_writes = st.writers.iter().any(|w| selected_set.contains(w));
            let external_reads = st.readers.iter().any(|r| !selected_set.contains(r));
            let external_writes = st.writers.iter().any(|w| !selected_set.contains(w));
            if !cut_reads && !cut_writes {
                continue;
            }
            for r in &st.readers {
                if selected_set.contains(r) {
                    backed_nodes_for_state.insert(r.as_str());
                }
            }
            for w in &st.writers {
                if selected_set.contains(w) {
                    backed_nodes_for_state.insert(w.as_str());
                }
            }

            // Shared-write conflict across cut boundary: both cut and external write same state!
            if cut_writes && external_writes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    digest,
                    Some(cut.cut_id.clone()),
                    Some(st.state_id.clone()),
                    "exclusive state write ownership across cut boundary",
                    format!(
                        "state `{}` written both inside and outside cut",
                        st.state_id
                    ),
                    "split or isolate state slots before extracting component",
                )));
            }
            if cut.mode.is_standalone() && (external_writes || (cut_writes && external_reads)) {
                let explicitly_declared = cut
                    .declared_external_state_protocols
                    .iter()
                    .any(|s| s == &st.state_id);
                if external_writes || !explicitly_declared {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::StateIncompatible,
                        digest,
                        Some(cut.cut_id.clone()),
                        Some(st.state_id.clone()),
                        "self-contained state ownership or declared external state protocol",
                        format!(
                            "state `{}` leaks across standalone boundary (ext_r={external_reads}, ext_w={external_writes})",
                            st.state_id
                        ),
                        "declare external state protocol explicitly or cut along state-isolated boundaries",
                    )));
                }
            }

            state_boundaries.push(StateProtocolBoundary {
                state_id: st.state_id.clone(),
                kind: st.kind.clone(),
                slot_index: st.slot_index,
                rollback_strategy: st.rollback_strategy,
                cut_reads,
                cut_writes,
                external_reads,
                external_writes,
            });
        }

        // Detect implicit global state: stateful effects on cut nodes not backed by an explicit StateSpec!
        for nid in &included_node_ids {
            let node = &spec.nodes[node_by_id[nid.as_str()]];
            let has_stateful_effect = node.effects.iter().any(|e| is_stateful_effect(e));
            if has_stateful_effect && !backed_nodes_for_state.contains(node.stable_id.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    digest,
                    Some(node.stable_id.clone()),
                    Some("effects".to_string()),
                    "explicit StateSpec entry backing every stateful node effect",
                    format!(
                        "implicit global state on node `{}` via effects {:?}",
                        node.stable_id, node.effects
                    ),
                    "bind every stateful effect to an explicit StateSpec before cutting a component",
                )));
            }
        }

        // 6. Mode-specific isolation & parent dependency validation.
        let parent_dependency_digest = match cut.mode {
            ComponentMode::StandaloneModel | ComponentMode::StandaloneLayer => {
                if cut.parent_reads_observed > 0 {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        digest,
                        Some(cut.cut_id.clone()),
                        Some("parent_reads".to_string()),
                        "0 parent directory reads for standalone component",
                        format!(
                            "{} hidden parent directory reads observed",
                            cut.parent_reads_observed
                        ),
                        "materialize all closure weights into the standalone package so parent_reads == 0",
                    )));
                }
                if boundary_inputs.is_empty() {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        digest,
                        Some(cut.cut_id.clone()),
                        Some("boundary_inputs".to_string()),
                        "explicit boundary input protocol",
                        "0 boundary inputs",
                        "standalone cut must declare at least one explicit input port",
                    )));
                }
                None
            }
            ComponentMode::Overlay => {
                let Some(ref declared_parent) = cut.declared_parent_digest else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        digest,
                        Some(cut.cut_id.clone()),
                        Some("declared_parent_digest".to_string()),
                        digest,
                        "<missing>",
                        "Overlay components MUST explicitly declare their parent graph digest",
                    )));
                };
                if declared_parent != digest {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::WeightDigest,
                        digest,
                        Some(cut.cut_id.clone()),
                        Some("declared_parent_digest".to_string()),
                        digest,
                        declared_parent,
                        "rebind Overlay component to the exact active parent graph digest",
                    )));
                }
                Some(declared_parent.clone())
            }
            ComponentMode::AnalysisOnly => cut.declared_parent_digest.clone(),
        };

        let mut manifest = ComponentManifest {
            schema: TV_COMPONENT_MANIFEST_SCHEMA_V1.to_string(),
            cut_id: cut.cut_id.clone(),
            mode: cut.mode,
            inverse_mode: cut.inverse_mode,
            parent_graph_digest: digest.to_string(),
            parent_dependency_digest,
            family: spec.family.clone(),
            included_node_ids,
            boundary_inputs,
            boundary_outputs,
            weight_closure,
            alias_groups,
            state_boundaries,
            rights: cut.rights.clone(),
            parent_reads: cut.parent_reads_observed,
            standalone: cut.mode.is_standalone(),
            payload_sha256: String::new(),
        };
        manifest.payload_sha256 = manifest.compute_payload_sha256();
        Ok(manifest)
    }

    /// Verifies that a standalone manifest has every weight in its transitive closure materialized
    /// locally, zero parent directory reads, and an untampered `payload_sha256`.
    pub fn validate_materialized_closure(
        manifest: &ComponentManifest,
        materialized_param_ids: &BTreeSet<String>,
    ) -> CoreResult<()> {
        let expected_sha = manifest.compute_payload_sha256();
        if manifest.payload_sha256 != expected_sha {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &manifest.parent_graph_digest,
                Some(manifest.cut_id.clone()),
                Some("payload_sha256".to_string()),
                expected_sha,
                &manifest.payload_sha256,
                "recompute or verify component manifest digest before loading",
            )));
        }
        if manifest.mode.is_standalone() && manifest.parent_reads != 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                &manifest.parent_graph_digest,
                Some(manifest.cut_id.clone()),
                Some("parent_reads".to_string()),
                "0",
                manifest.parent_reads.to_string(),
                "standalone component must not perform parent directory reads",
            )));
        }
        for w in &manifest.weight_closure {
            if !materialized_param_ids.contains(&w.param_id) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &manifest.parent_graph_digest,
                    Some(manifest.cut_id.clone()),
                    Some(w.param_id.clone()),
                    "materialized closure weight inside component bundle",
                    format!("missing closure weight `{}`", w.param_id),
                    "copy every weight in weight_closure into the extracted component artifact",
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::TV_COMPOSE_SCHEMA_V1;
    use crate::canonical::sha256_hex;
    use crate::graph::{
        DimExpr, GraphSpec, NodeSpec, NormStage, PosEncodingSpec, RegionKind, RegionSpec,
        SemanticTag, StateSpec, WeightProvenance,
    };
    use tensvode_core_dtype::DType;

    fn port(dim: usize, tag: SemanticTag, norm: NormStage) -> PortSpec {
        PortSpec {
            dtype: DType::FP32,
            shape: vec![DimExpr::Static(dim)],
            layout: "row_major".to_string(),
            device: "cpu".to_string(),
            semantic_tag: tag,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: norm,
            quant_scale: None,
        }
    }

    fn two_layer_graph() -> GraphSpec {
        let h_port = port(16, SemanticTag::Hidden, NormStage::PostNorm);
        GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family: ComposeFamilyId::MicroSecHybrid,
            model_name: "cut-test".to_string(),
            hidden_dim: 16,
            vocab_size: 32,
            max_context_len: 1_048_576,
            inputs: BTreeMap::from([(
                "token_ids".to_string(),
                port(16, SemanticTag::TokenIds, NormStage::Unnormalized),
            )]),
            outputs: BTreeMap::from([(
                "lm_logits".to_string(),
                port(32, SemanticTag::Logits, NormStage::Unnormalized),
            )]),
            nodes: vec![
                NodeSpec {
                    stable_id: "embed".to_string(),
                    op: "Embedding".to_string(),
                    op_version: 1,
                    region_id: "backbone".to_string(),
                    physical_layer: Some(0),
                    attrs: BTreeMap::new(),
                    inputs: vec!["token_ids".to_string()],
                    outputs: vec!["h0".to_string()],
                    output_ports: BTreeMap::from([("h0".to_string(), h_port.clone())]),
                    input_ports: BTreeMap::new(),
                    params: vec!["embed.w".to_string()],
                    effects: Vec::new(),
                },
                NodeSpec {
                    stable_id: "layer.1".to_string(),
                    op: "TransformerLayer".to_string(),
                    op_version: 1,
                    region_id: "backbone".to_string(),
                    physical_layer: Some(1),
                    attrs: BTreeMap::new(),
                    inputs: vec!["h0".to_string()],
                    outputs: vec!["h1".to_string()],
                    output_ports: BTreeMap::from([("h1".to_string(), h_port.clone())]),
                    input_ports: BTreeMap::from([("h0".to_string(), h_port.clone())]),
                    params: vec!["layer.1.w".to_string()],
                    effects: vec![
                        "state_read:kv.1".to_string(),
                        "state_write:kv.1".to_string(),
                    ],
                },
                NodeSpec {
                    stable_id: "head".to_string(),
                    op: "LmHead".to_string(),
                    op_version: 1,
                    region_id: "epilogue".to_string(),
                    physical_layer: None,
                    attrs: BTreeMap::new(),
                    inputs: vec!["h1".to_string()],
                    outputs: vec!["lm_logits".to_string()],
                    output_ports: BTreeMap::from([(
                        "lm_logits".to_string(),
                        port(32, SemanticTag::Logits, NormStage::Unnormalized),
                    )]),
                    input_ports: BTreeMap::from([("h1".to_string(), h_port)]),
                    params: vec!["head.w".to_string()],
                    effects: vec!["read_only".to_string()],
                },
            ],
            regions: vec![
                RegionSpec {
                    region_id: "backbone".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["embed".to_string(), "layer.1".to_string()],
                    state_ids: vec!["kv.1".to_string()],
                },
                RegionSpec {
                    region_id: "epilogue".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["head".to_string()],
                    state_ids: Vec::new(),
                },
            ],
            states: vec![StateSpec {
                state_id: "kv.1".to_string(),
                kind: StateKind::FullKv,
                slot_index: 1,
                readers: vec!["layer.1".to_string()],
                writers: vec!["layer.1".to_string()],
                rollback_strategy: RollbackStrategy::SnapshotRestore,
            }],
            weights: vec![
                WeightRef {
                    param_id: "embed.w".to_string(),
                    artifact_sha256: sha256_hex(b"base"),
                    tensor_key: "embed.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: false,
                },
                WeightRef {
                    param_id: "layer.1.w".to_string(),
                    artifact_sha256: sha256_hex(b"base"),
                    tensor_key: "layers.1.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: Some("ag.l1".to_string()),
                    provenance: WeightProvenance::Artifact,
                    trainable: true,
                },
                WeightRef {
                    param_id: "layer.1.w_aux".to_string(),
                    artifact_sha256: sha256_hex(b"base"),
                    tensor_key: "layers.1.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: Some("ag.l1".to_string()),
                    provenance: WeightProvenance::TiedAlias,
                    trainable: true,
                },
                WeightRef {
                    param_id: "head.w".to_string(),
                    artifact_sha256: sha256_hex(b"base"),
                    tensor_key: "lm_head.weight".to_string(),
                    slice_bounds: None,
                    shard_axis: None,
                    transpose: false,
                    ggml_or_nf4_layout: "F32".to_string(),
                    block_elems: 1,
                    alias_group: None,
                    provenance: WeightProvenance::Artifact,
                    trainable: false,
                },
            ],
            observers: Vec::new(),
            source_digests: BTreeMap::from([(
                "base_content_sha256".to_string(),
                sha256_hex(b"base"),
            )]),
        }
    }

    fn base_rights() -> RightsChain {
        RightsChain {
            license_id: "Apache-2.0".to_string(),
            parent_artifact_sha256: sha256_hex(b"base"),
            allow_training: true,
            allow_redistribution: true,
            attribution_chain: vec!["tensvode-base".to_string()],
        }
    }

    #[test]
    fn t_a2_01_pos_extracted_layer_closure_carries_ports_weights_aliases_and_state_boundary() {
        let verified = VerifiedGraph::verify_and_seal(two_layer_graph()).unwrap();
        let cut = CutSpec {
            cut_id: "cut.layer1".to_string(),
            mode: ComponentMode::StandaloneLayer,
            target_node_ids: Vec::new(),
            target_layers: vec![1],
            target_region_ids: Vec::new(),
            inverse_mode: InverseMode::SelfContained,
            rights: base_rights(),
            parent_reads_observed: 0,
            declared_parent_digest: None,
            declared_external_state_protocols: Vec::new(),
        };

        let manifest = ComponentCutValidator::extract_and_validate(&verified, &cut).unwrap();
        assert!(manifest.standalone);
        assert_eq!(manifest.parent_reads, 0);
        assert_eq!(manifest.included_node_ids, vec!["layer.1".to_string()]);
        assert_eq!(manifest.boundary_inputs.len(), 1);
        assert_eq!(manifest.boundary_inputs[0].value_name, "h0");
        assert_eq!(manifest.boundary_outputs.len(), 1);
        assert_eq!(manifest.boundary_outputs[0].value_name, "h1");
        // Transitive alias closure includes both layer.1.w and layer.1.w_aux in ag.l1!
        let closure_ids: BTreeSet<String> = manifest
            .weight_closure
            .iter()
            .map(|w| w.param_id.clone())
            .collect();
        assert!(closure_ids.contains("layer.1.w"));
        assert!(closure_ids.contains("layer.1.w_aux"));
        assert_eq!(manifest.state_boundaries.len(), 1);
        assert_eq!(manifest.state_boundaries[0].state_id, "kv.1");
        assert!(manifest.state_boundaries[0].cut_reads);
        assert!(manifest.state_boundaries[0].cut_writes);
        assert!(!manifest.state_boundaries[0].external_writes);

        // Standalone closure materialization check passes when all closure params exist locally.
        ComponentCutValidator::validate_materialized_closure(&manifest, &closure_ids).unwrap();

        // Overlay mode explicitly binds parent_dependency_digest.
        let overlay_cut = CutSpec {
            mode: ComponentMode::Overlay,
            declared_parent_digest: Some(verified.semantic_digest().to_string()),
            ..cut
        };
        let overlay = ComponentCutValidator::extract_and_validate(&verified, &overlay_cut).unwrap();
        assert!(!overlay.standalone);
        assert_eq!(
            overlay.parent_dependency_digest.as_deref(),
            Some(verified.semantic_digest())
        );
    }

    #[test]
    fn t_a2_01_neg_rejects_parent_read_leak_implicit_state_shared_write_and_missing_closure() {
        let verified = VerifiedGraph::verify_and_seal(two_layer_graph()).unwrap();

        // 1. Hidden parent-directory read in standalone cut rejected!
        let leak_cut = CutSpec {
            cut_id: "cut.leak".to_string(),
            mode: ComponentMode::StandaloneLayer,
            target_node_ids: vec!["layer.1".to_string()],
            target_layers: Vec::new(),
            target_region_ids: Vec::new(),
            inverse_mode: InverseMode::SelfContained,
            rights: base_rights(),
            parent_reads_observed: 1,
            declared_parent_digest: None,
            declared_external_state_protocols: Vec::new(),
        };
        assert_eq!(
            ComponentCutValidator::extract_and_validate(&verified, &leak_cut)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );

        // 2. Implicit global state (stateful effect without StateSpec) rejected!
        let mut g_implicit = two_layer_graph();
        g_implicit.states.clear();
        g_implicit.regions[0].state_ids.clear();
        g_implicit.nodes[1].effects = vec!["implicit_global_state".to_string()];
        let v_implicit = VerifiedGraph::verify_and_seal(g_implicit).unwrap();
        let implicit_cut = CutSpec {
            parent_reads_observed: 0,
            ..leak_cut.clone()
        };
        assert_eq!(
            ComponentCutValidator::extract_and_validate(&v_implicit, &implicit_cut)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );

        // 3. Shared-write alias conflict across cut boundary rejected!
        let mut g_alias_conflict = two_layer_graph();
        // Make external `head` node share trainable alias_group `ag.l1` via `layer.1.w_aux`!
        g_alias_conflict.nodes[2]
            .params
            .push("layer.1.w_aux".to_string());
        let v_alias = VerifiedGraph::verify_and_seal(g_alias_conflict).unwrap();
        assert_eq!(
            ComponentCutValidator::extract_and_validate(&v_alias, &implicit_cut)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightAlias)
        );

        // 4. Overlay without explicit parent digest rejected!
        let bad_overlay = CutSpec {
            mode: ComponentMode::Overlay,
            declared_parent_digest: None,
            parent_reads_observed: 0,
            ..leak_cut.clone()
        };
        assert_eq!(
            ComponentCutValidator::extract_and_validate(&verified, &bad_overlay)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::WeightDigest)
        );

        // 5. Missing closure weight in materialized standalone package rejected!
        let valid_manifest =
            ComponentCutValidator::extract_and_validate(&verified, &implicit_cut).unwrap();
        let incomplete = BTreeSet::from(["layer.1.w".to_string()]); // missing layer.1.w_aux!
        assert_eq!(
            ComponentCutValidator::validate_materialized_closure(&valid_manifest, &incomplete)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );
    }
}
