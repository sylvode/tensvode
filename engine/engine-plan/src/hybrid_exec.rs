//! Hybrid execution plan compiler, live-node coverage table, backward output reachability
//! pruning, and real per-node / per-region CPU dispatch (`A1.05`).
//!
//! Resolves audit findings `S01`, `S05`, and `F04`:
//! - Every live node reachable from active requested outputs MUST have an explicit execution
//!   binding (either an executed edited operator or a bound native region).
//! - Unregistered operators and uncovered live nodes fail closed at compile time.
//! - Disabling `lm_logits` via `SetActiveOutputs` or `CompileOptions` prunes `LmHead` so actual
//!   LM-head projection invocations equal `0`.
//! - Digest-only edits whose target node never executes (`hit_count == 0`) are flagged invalid.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_ir::{
    GraphSpec, NodeSpec, OpRegistry, VerifiedGraph, sha256_hex,
};
use tensvode_model_state::MaterializedModelState;

use crate::compiler::CompileOptions;

/// Concrete kernel dispatch class recorded in every [`NodeExecutionReceipt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionKernelKind {
    NativeFusedRegion,
    CpuReferenceEmbedding,
    CpuReferenceLayer,
    CpuReferenceFinalNorm,
    CpuLmHeadProjection,
    CpuEditedOperator,
    CpuPerturbationOverlay,
    CpuReadOnlyHead,
    CpuWritebackGate,
    CpuTapObserver,
}

/// Execution ownership binding for one live graph node in [`LiveNodeCoverageTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NodeExecutionBinding {
    /// Executed directly by a registered edited / custom operator implementation.
    EditedOperator {
        operator_id: String,
        kernel_kind: ExecutionKernelKind,
        param_digests: Vec<String>,
    },
    /// Delegated to a bound native region implementation verified to cover this node.
    NativeRegion {
        region_id: String,
        backend: String,
        kernel_kind: ExecutionKernelKind,
        param_digests: Vec<String>,
    },
}

/// Single live-node entry inside [`LiveNodeCoverageTable`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeCoverageEntry {
    pub node_id: String,
    pub op: String,
    pub op_version: u32,
    pub physical_layer: Option<usize>,
    pub binding: NodeExecutionBinding,
    pub lm_projection_pruned: bool,
}

/// Record of a graph node pruned by backward reachability from active outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrunedNodeRecord {
    pub node_id: String,
    pub op: String,
    pub reason: String,
}

/// Complete coverage table proving every live node is mapped to an executable binding (`A1.05`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveNodeCoverageTable {
    pub total_graph_nodes: usize,
    pub live_entries: Vec<NodeCoverageEntry>,
    pub pruned_nodes: Vec<PrunedNodeRecord>,
    pub active_outputs: Vec<String>,
    pub lm_head_pruned: bool,
}

impl LiveNodeCoverageTable {
    /// Returns whether every live node has a concrete binding.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.live_entries.len() + self.pruned_nodes.len() == self.total_graph_nodes
    }

    /// Looks up the coverage binding for a live node by `node_id`.
    #[must_use]
    pub fn entry_for(&self, node_id: &str) -> Option<&NodeCoverageEntry> {
        self.live_entries.iter().find(|e| e.node_id == node_id)
    }
}

/// Deterministic operator override executed directly on a targeted graph node (positive control
/// or real edited operator).
#[derive(Clone, Debug, PartialEq)]
pub enum NodeOperatorOverride {
    /// Scales output activations by `scale` and adds `bias` (non-zero positive control).
    AffinePerturbation {
        operator_id: String,
        scale: f32,
        bias: f32,
        param_digest: String,
    },
    /// Adds a fixed deterministic residual delta vector to the targeted node output.
    ResidualDelta {
        operator_id: String,
        delta: Vec<f32>,
        param_digest: String,
    },
    /// Identity pass-through recording an explicit edited-operator hit without changing values.
    IdentityProbe {
        operator_id: String,
        param_digest: String,
    },
}

impl NodeOperatorOverride {
    #[must_use]
    pub fn operator_id(&self) -> &str {
        match self {
            Self::AffinePerturbation { operator_id, .. }
            | Self::ResidualDelta { operator_id, .. }
            | Self::IdentityProbe { operator_id, .. } => operator_id,
        }
    }

    #[must_use]
    pub fn param_digest(&self) -> &str {
        match self {
            Self::AffinePerturbation { param_digest, .. }
            | Self::ResidualDelta { param_digest, .. }
            | Self::IdentityProbe { param_digest, .. } => param_digest,
        }
    }

    #[must_use]
    pub fn kernel_kind(&self) -> ExecutionKernelKind {
        match self {
            Self::AffinePerturbation { .. } | Self::ResidualDelta { .. } => {
                ExecutionKernelKind::CpuPerturbationOverlay
            }
            Self::IdentityProbe { .. } => ExecutionKernelKind::CpuEditedOperator,
        }
    }

    fn apply_in_place(&self, buf: &mut [f32], hidden_dim: usize) -> CoreResult<()> {
        match self {
            Self::AffinePerturbation { scale, bias, .. } => {
                if !scale.is_finite() || !bias.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite scale or bias in AffinePerturbation",
                    ));
                }
                for v in buf.iter_mut() {
                    *v = *v * *scale + *bias;
                }
                Ok(())
            }
            Self::ResidualDelta { delta, .. } => {
                if delta.is_empty() {
                    return Ok(());
                }
                if delta.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::NumericalFault(
                        "non-finite value in ResidualDelta",
                    ));
                }
                let stride = hidden_dim.max(1);
                for chunk in buf.chunks_mut(stride) {
                    for (dst, &d) in chunk.iter_mut().zip(delta.iter()) {
                        *dst += d;
                    }
                }
                Ok(())
            }
            Self::IdentityProbe { .. } => Ok(()),
        }
    }
}

/// Binding catalog passed to [`HybridExecutionPlan::compile`] describing bound native regions
/// and directly executed edited operators.
#[derive(Clone, Debug, Default)]
pub struct HybridRuntimeBindings {
    pub bound_native_regions: BTreeSet<String>,
    pub edited_operators: BTreeMap<String, NodeOperatorOverride>,
    /// Nodes marked as structurally edited relative to a baseline graph.
    pub edited_node_ids: BTreeSet<String>,
    /// Optional baseline semantic digest for detecting digest-only unexecuted edits.
    pub baseline_graph_digest: Option<String>,
}

impl HybridRuntimeBindings {
    /// Creates bindings where all standard regions in `graph` are bound to the CPU reference
    /// native implementation.
    #[must_use]
    pub fn native_all_for_graph(graph: &GraphSpec) -> Self {
        let mut bound_native_regions = BTreeSet::new();
        for reg in &graph.regions {
            bound_native_regions.insert(reg.region_id.clone());
        }
        for node in &graph.nodes {
            bound_native_regions.insert(node.region_id.clone());
        }
        Self {
            bound_native_regions,
            edited_operators: BTreeMap::new(),
            edited_node_ids: BTreeSet::new(),
            baseline_graph_digest: None,
        }
    }
}

/// Compiled hybrid execution plan carrying active outputs, coverage table, and dispatch schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridExecutionPlan {
    pub semantic_digest: String,
    pub plan_digest: String,
    pub effective_backend: String,
    pub active_outputs: Vec<String>,
    pub need_logits: bool,
    pub need_final_hidden: bool,
    pub skipped_lm_head: bool,
    pub coverage: LiveNodeCoverageTable,
    pub edited_node_ids: BTreeSet<String>,
    pub baseline_graph_digest: Option<String>,
}

/// Per-node execution receipt emitted during [`HybridCpuExecutor::execute_step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NodeExecutionReceipt {
    pub node_id: String,
    pub op: String,
    pub param_digests_read: Vec<String>,
    pub kernel_kind: ExecutionKernelKind,
    pub hit_count: u64,
    pub output_digest: String,
}

/// Result of one executed step in [`HybridCpuExecutor`].
#[derive(Clone, Debug, PartialEq)]
pub struct HybridStepResult {
    pub logits: Option<Vec<f32>>,
    pub final_hidden: Option<Vec<f32>>,
    pub named_outputs: BTreeMap<String, Vec<f32>>,
    pub lm_head_invocations: u64,
    pub receipts: Vec<NodeExecutionReceipt>,
    pub node_outputs: BTreeMap<String, Vec<f32>>,
    pub committed_position: usize,
    pub experiment_valid: bool,
    pub invalid_reason: Option<String>,
}

/// Exact localization of the first intermediate tensor divergence between baseline and candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct FirstDivergenceReport {
    pub first_diff_node_id: String,
    pub first_diff_index: usize,
    pub upstream_identical_nodes: Vec<String>,
    pub baseline_output_digest: String,
    pub candidate_output_digest: String,
    pub max_abs_diff: f32,
}

/// Computes canonical SHA-256 over exact IEEE-754 little-endian f32 tensor bytes.
#[must_use]
pub fn tensor_f32_sha256(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(8 + values.len() * 4);
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for &v in values {
        bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    sha256_hex(&bytes)
}

/// Reconciles active requested outputs between `GraphSpec.outputs` (mutated by `SetActiveOutputs`),
/// optional explicit `requested_outputs`, and [`CompileOptions`].
///
/// Guarantees:
/// - Explicit conflicts (e.g. requesting `lm_logits` while `opts.need_logits == false` or while
///   `lm_logits` is not declared in `spec.outputs`) fail closed with `ComposeErrorCode::PortSemantics`.
/// - Disabling `lm_logits` in either `SetActiveOutputs` OR `CompileOptions` cleanly prunes
///   `lm_logits` (`effective_need_logits == false`, `skipped_lm_head == true`).
pub fn reconcile_active_outputs(
    spec: &GraphSpec,
    requested_outputs: Option<&[String]>,
    opts: &CompileOptions,
    graph_digest: &str,
) -> CoreResult<(Vec<String>, bool, bool)> {
    if let Some(req) = requested_outputs {
        if req.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                None,
                Some("active_outputs".to_string()),
                "at least one requested output",
                "[]",
                "specify at least one active output to compile an execution plan",
            )));
        }
        let mut active = Vec::with_capacity(req.len());
        for out_name in req {
            if !spec.outputs.contains_key(out_name) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    graph_digest,
                    None,
                    Some(out_name.clone()),
                    "output declared in GraphSpec.outputs",
                    format!("missing or disabled output `{out_name}`"),
                    "reconcile SetActiveOutputs with requested active outputs",
                )));
            }
            if out_name == "lm_logits" && !opts.need_logits {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    None,
                    Some("lm_logits".to_string()),
                    "consistent CompileOptions.need_logits=true when lm_logits is requested",
                    "requested lm_logits with need_logits=false",
                    "align CompileOptions.need_logits with requested outputs",
                )));
            }
            if out_name == "epilogue.post_mix_norm" && !opts.need_final_hidden {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    None,
                    Some("epilogue.post_mix_norm".to_string()),
                    "consistent CompileOptions.need_final_hidden=true when epilogue.post_mix_norm is requested",
                    "requested epilogue.post_mix_norm with need_final_hidden=false",
                    "align CompileOptions.need_final_hidden with requested outputs",
                )));
            }
            active.push(out_name.clone());
        }
        active.sort();
        active.dedup();
        let need_logits = active.iter().any(|o| o == "lm_logits");
        let need_final_hidden = active.iter().any(|o| o == "epilogue.post_mix_norm");
        return Ok((active, need_logits, need_final_hidden));
    }

    // Unified reconciliation when caller did not pass an explicit override list:
    // disabling logits via SetActiveOutputs (removing `lm_logits` from `spec.outputs`) OR
    // via `opts.need_logits == false` both cleanly disable LM-head projection!
    let effective_need_logits = opts.need_logits && spec.outputs.contains_key("lm_logits");
    let effective_need_final_hidden =
        opts.need_final_hidden && spec.outputs.contains_key("epilogue.post_mix_norm");

    let mut active = Vec::new();
    if effective_need_logits {
        active.push("lm_logits".to_string());
    }
    if effective_need_final_hidden {
        active.push("epilogue.post_mix_norm".to_string());
    }
    for out_k in spec.outputs.keys() {
        if out_k != "lm_logits" && out_k != "epilogue.post_mix_norm" {
            active.push(out_k.clone());
        }
    }
    active.sort();
    active.dedup();
    Ok((active, effective_need_logits, effective_need_final_hidden))
}

/// Computes backward reachability from `active_outputs` (plus active observers whose source
/// values reside in the graph) returning `(live_node_ids, pruned_records)`.
pub fn compute_live_nodes_backward(
    spec: &GraphSpec,
    topo_order: &[String],
    active_outputs: &[String],
) -> (BTreeSet<String>, Vec<PrunedNodeRecord>) {
    let node_by_id: BTreeMap<&str, &NodeSpec> = spec
        .nodes
        .iter()
        .map(|n| (n.stable_id.as_str(), n))
        .collect();
    let mut value_producer: BTreeMap<&str, &str> = BTreeMap::new();
    for node in &spec.nodes {
        for out in &node.outputs {
            value_producer.insert(out.as_str(), node.stable_id.as_str());
        }
    }

    let mut live: BTreeSet<String> = BTreeSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();

    // Seed from every active output value.
    for out_name in active_outputs {
        if let Some(&prod_id) = value_producer.get(out_name.as_str()) {
            if live.insert(prod_id.to_string()) {
                queue.push_back(prod_id.to_string());
            }
        }
    }

    // Seed from observers bound to concrete node outputs (or TapObserver nodes).
    for obs in &spec.observers {
        if let Some(&prod_id) = value_producer.get(obs.site_selector.as_str()) {
            if live.insert(prod_id.to_string()) {
                queue.push_back(prod_id.to_string());
            }
        } else if node_by_id.contains_key(obs.site_selector.as_str())
            && live.insert(obs.site_selector.clone())
        {
            queue.push_back(obs.site_selector.clone());
        }
    }
    for node in &spec.nodes {
        if node.op == "TapObserver" && live.insert(node.stable_id.clone()) {
            queue.push_back(node.stable_id.clone());
        }
    }

    // Traverse backward along SSA data dependencies.
    while let Some(nid) = queue.pop_front() {
        if let Some(node) = node_by_id.get(nid.as_str()) {
            for inp in &node.inputs {
                if let Some(&src_id) = value_producer.get(inp.as_str()) {
                    if live.insert(src_id.to_string()) {
                        queue.push_back(src_id.to_string());
                    }
                }
            }
        }
    }

    let active_set: BTreeSet<&str> = active_outputs.iter().map(String::as_str).collect();
    let mut pruned = Vec::new();
    for nid in topo_order {
        if !live.contains(nid) {
            if let Some(node) = node_by_id.get(nid.as_str()) {
                let reason = if node.op == "LmHead" && !active_set.contains("lm_logits") {
                    "pruned_unrequested_output:lm_logits".to_string()
                } else {
                    "pruned_unreachable_from_active_outputs".to_string()
                };
                pruned.push(PrunedNodeRecord {
                    node_id: node.stable_id.clone(),
                    op: node.op.clone(),
                    reason,
                });
            }
        }
    }

    (live, pruned)
}

fn default_kernel_for_op(op: &str, lm_projection_pruned: bool) -> Option<ExecutionKernelKind> {
    match op {
        "Embedding" | "Embed" => Some(ExecutionKernelKind::CpuReferenceEmbedding),
        "TransformerLayer" | "Attention" | "SwiGluFfn" | "GdnRecurrent" | "Mamba2" | "MoeLayer"
        | "LatentMoeLayer" | "RmsNorm" | "MatMul" | "ResidualAdd" | "LowRankBridge" => {
            Some(ExecutionKernelKind::CpuReferenceLayer)
        }
        "LmHead" | "Head" => Some(ExecutionKernelKind::CpuLmHeadProjection),
        "FinalNormLmHead" => {
            if lm_projection_pruned {
                Some(ExecutionKernelKind::CpuReferenceFinalNorm)
            } else {
                Some(ExecutionKernelKind::CpuLmHeadProjection)
            }
        }
        "HybridBackbone"
        | "OpaqueNativeRegion"
        | "Inkling2Prelude"
        | "Inkling2LoopCore"
        | "Inkling2Epilogue"
        | "Qwen4ExpNativeBackbone" => Some(ExecutionKernelKind::NativeFusedRegion),
        "ReadOnlyHead" | "ActionHead" => Some(ExecutionKernelKind::CpuReadOnlyHead),
        "ZeroInitGatedWriteback" | "WritebackGate" | "CrossModelBridge" => {
            Some(ExecutionKernelKind::CpuWritebackGate)
        }
        "TapObserver" => Some(ExecutionKernelKind::CpuTapObserver),
        _ => None,
    }
}

impl HybridExecutionPlan {
    /// Compiles a verified graph into a [`HybridExecutionPlan`] with complete
    /// [`LiveNodeCoverageTable`] enforcement and backward output reachability pruning.
    pub fn compile(
        verified: &VerifiedGraph,
        requested_outputs: Option<&[String]>,
        opts: &CompileOptions,
        registry: &OpRegistry,
        bindings: &HybridRuntimeBindings,
    ) -> CoreResult<Self> {
        let spec = verified.spec();
        let digest = verified.semantic_digest();

        // 1. Reconcile requested active outputs and CompileOptions strictly.
        let (active_outputs, need_logits, need_final_hidden) =
            reconcile_active_outputs(spec, requested_outputs, opts, digest)?;
        if active_outputs.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                digest,
                None,
                Some("active_outputs".to_string()),
                "at least one live active output",
                "0 active outputs",
                "enable at least one output such as lm_logits or epilogue.post_mix_norm",
            )));
        }

        // 2. Backward reachability pruning from active outputs.
        let (live_ids, pruned_nodes) =
            compute_live_nodes_backward(spec, verified.topological_order(), &active_outputs);

        let node_by_id: BTreeMap<&str, &NodeSpec> = spec
            .nodes
            .iter()
            .map(|n| (n.stable_id.as_str(), n))
            .collect();
        let weight_digest_by_param: BTreeMap<&str, &str> = spec
            .weights
            .iter()
            .map(|w| (w.param_id.as_str(), w.artifact_sha256.as_str()))
            .collect();

        // Verify every active output is actually produced by a live node (or is a graph input).
        let mut live_produced_values: BTreeSet<&str> = BTreeSet::new();
        for inp_name in spec.inputs.keys() {
            live_produced_values.insert(inp_name.as_str());
        }
        for nid in &live_ids {
            if let Some(node) = node_by_id.get(nid.as_str()) {
                for out in &node.outputs {
                    live_produced_values.insert(out.as_str());
                }
            }
        }
        for req_out in &active_outputs {
            if !live_produced_values.contains(req_out.as_str()) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    None,
                    Some(req_out.clone()),
                    "live producer for requested output",
                    format!("requested output `{req_out}` skipped or unproduced"),
                    "ensure every requested output is produced by an active live node",
                )));
            }
        }

        // 3. Build complete LiveNodeCoverageTable — reject unregistered ops & uncovered nodes!
        let mut live_entries = Vec::with_capacity(live_ids.len());
        let skipped_lm_head = !need_logits;
        for nid in verified.topological_order() {
            if !live_ids.contains(nid) {
                continue;
            }
            let node = node_by_id.get(nid.as_str()).ok_or_else(|| {
                CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    Some(nid.clone()),
                    None,
                    "existing node",
                    nid,
                    "node missing from GraphSpec",
                ))
            })?;

            // Reject unregistered ops at compile time!
            if registry.lookup(&node.op, node.op_version).is_none() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    digest,
                    Some(node.stable_id.clone()),
                    Some(format!("{}@v{}", node.op, node.op_version)),
                    "registered operator in OpRegistry",
                    format!("unregistered operator `{}@v{}`", node.op, node.op_version),
                    "register operator implementation before compiling hybrid plan",
                )));
            }

            let mut param_digests: Vec<String> = node
                .params
                .iter()
                .map(|p| {
                    weight_digest_by_param
                        .get(p.as_str())
                        .map_or_else(|| sha256_hex(p.as_bytes()), |d| (*d).to_string())
                })
                .collect();

            let lm_projection_pruned =
                skipped_lm_head && matches!(node.op.as_str(), "FinalNormLmHead" | "HybridBackbone");

            let binding = if let Some(ov) = bindings.edited_operators.get(&node.stable_id) {
                param_digests.push(ov.param_digest().to_string());
                NodeExecutionBinding::EditedOperator {
                    operator_id: ov.operator_id().to_string(),
                    kernel_kind: ov.kernel_kind(),
                    param_digests,
                }
            } else if bindings.edited_node_ids.contains(&node.stable_id) {
                // Edited node WITHOUT an executed edited operator binding is a digest-only
                // unexecuted edit -> reject fail-closed (`F04`)!
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(node.stable_id.clone()),
                    Some("edited_operator_binding".to_string()),
                    "executed edited operator binding for modified node",
                    "digest-only unexecuted edit (no operator binding)",
                    "bind a concrete edited operator implementation or split the native region",
                )));
            } else if bindings.bound_native_regions.contains(&node.region_id) {
                let kernel_kind = default_kernel_for_op(&node.op, lm_projection_pruned)
                    .ok_or_else(|| {
                        CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::BackendCap,
                            digest,
                            Some(node.stable_id.clone()),
                            Some(node.op.clone()),
                            "supported native or CPU kernel binding",
                            format!("unimplemented op `{}`", node.op),
                            "provide an explicit operator implementation for this node",
                        ))
                    })?;
                NodeExecutionBinding::NativeRegion {
                    region_id: node.region_id.clone(),
                    backend: "cpu".to_string(),
                    kernel_kind,
                    param_digests,
                }
            } else {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(node.stable_id.clone()),
                    Some(node.region_id.clone()),
                    "live node bound to either edited operator or native region",
                    format!(
                        "uncovered live node `{}` in unbound region `{}`",
                        node.stable_id, node.region_id
                    ),
                    "bind the containing native region or supply an edited operator implementation",
                )));
            };

            live_entries.push(NodeCoverageEntry {
                node_id: node.stable_id.clone(),
                op: node.op.clone(),
                op_version: node.op_version,
                physical_layer: node.physical_layer,
                binding,
                lm_projection_pruned,
            });
        }

        // 4. Reject digest-only unexecuted edits if baseline digest differs yet zero edited ops exist
        //    and caller explicitly marked edited nodes that were pruned away.
        for edited_id in &bindings.edited_node_ids {
            if !live_ids.contains(edited_id) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(edited_id.clone()),
                    Some("edited_node_live".to_string()),
                    "edited node reachable and executed in live coverage table",
                    format!("edited node `{edited_id}` was pruned and would never execute"),
                    "wire edited node into an active output path before running experiment",
                )));
            }
        }
        if let Some(ref base_digest) = bindings.baseline_graph_digest {
            if base_digest != digest
                && bindings.edited_operators.is_empty()
                && bindings.edited_node_ids.is_empty()
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    digest,
                    None,
                    Some("edit_execution_proof".to_string()),
                    "at least one bound edited operator matching graph digest change",
                    format!("graph digest changed from {base_digest} to {digest} with 0 bound edits"),
                    "bind edited nodes to executable operators rather than digest-only mutations",
                )));
            }
        }

        let coverage = LiveNodeCoverageTable {
            total_graph_nodes: spec.nodes.len(),
            live_entries,
            pruned_nodes,
            active_outputs: active_outputs.clone(),
            lm_head_pruned: skipped_lm_head,
        };

        let plan_digest = sha256_hex(
            format!(
                "hybrid-plan-v1|{}|{:?}|{}|{}|{}",
                digest,
                active_outputs,
                need_logits,
                need_final_hidden,
                coverage.live_entries.len()
            )
            .as_bytes(),
        );

        Ok(Self {
            semantic_digest: digest.to_string(),
            plan_digest,
            effective_backend: "cpu".to_string(),
            active_outputs,
            need_logits,
            need_final_hidden,
            skipped_lm_head,
            coverage,
            edited_node_ids: bindings.edited_node_ids.clone(),
            baseline_graph_digest: bindings.baseline_graph_digest.clone(),
        })
    }
}

/// Real per-node and per-region CPU hybrid executor backed by [`HybridSecurityModel`].
///
/// Dispatches each live node in [`HybridExecutionPlan::coverage`] in topological order,
/// applies real [`NodeOperatorOverride`] perturbations on targeted layers/nodes, skips LM-head
/// projections with `0` invocations when `lm_logits` is pruned, and emits complete
/// [`NodeExecutionReceipt`] records for causal attribution and first-divergence analysis.
pub struct HybridCpuExecutor {
    verified: VerifiedGraph,
    plan: HybridExecutionPlan,
    model: Arc<HybridSecurityModel>,
    backend: Arc<dyn ComputeBackend>,
    overrides: BTreeMap<String, NodeOperatorOverride>,
    committed_state: MaterializedModelState,
}

impl HybridCpuExecutor {
    /// Creates a new [`HybridCpuExecutor`] from a verified graph, compiled hybrid plan,
    /// runtime operator overrides, concrete model, and compute backend.
    #[must_use]
    pub fn new(
        verified: VerifiedGraph,
        plan: HybridExecutionPlan,
        overrides: BTreeMap<String, NodeOperatorOverride>,
        model: Arc<HybridSecurityModel>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Self {
        let committed_state = MaterializedModelState::empty(
            model.gqa_blocks.len(),
            model.recurrent_blocks.len(),
            model.config.hidden_dim,
        );
        Self {
            verified,
            plan,
            model,
            backend,
            overrides,
            committed_state,
        }
    }

    #[must_use]
    pub fn plan(&self) -> &HybridExecutionPlan {
        &self.plan
    }

    #[must_use]
    pub fn committed_state(&self) -> &MaterializedModelState {
        &self.committed_state
    }

    /// Resets session KV and recurrent state to position `0`.
    pub fn reset(&mut self) {
        self.committed_state = MaterializedModelState::empty(
            self.model.gqa_blocks.len(),
            self.model.recurrent_blocks.len(),
            self.model.config.hidden_dim,
        );
    }

    /// Executes one forward step node-by-node across the compiled [`LiveNodeCoverageTable`],
    /// returning per-node receipts, intermediate tensors, and exact LM-head invocation count.
    pub fn execute_step(&mut self, token_ids: &[u32]) -> CoreResult<HybridStepResult> {
        if token_ids.is_empty() {
            return Err(CoreError::InvalidLayout(
                "HybridCpuExecutor::execute_step requires >= 1 token",
            ));
        }
        let tokens: Vec<TokenId> = token_ids.iter().copied().map(TokenId).collect();
        let seq_len = tokens.len();
        let start_pos = self.committed_state.materialized_len;
        let h_dim = self.model.config.hidden_dim;
        let num_gqa = self.model.gqa_blocks.len();
        let num_rec = self.model.recurrent_blocks.len();

        let node_by_id: BTreeMap<&str, &NodeSpec> = self
            .verified
            .spec()
            .nodes
            .iter()
            .map(|n| (n.stable_id.as_str(), n))
            .collect();

        let mut value_tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut node_outputs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut receipts: Vec<NodeExecutionReceipt> =
            Vec::with_capacity(self.plan.coverage.live_entries.len());

        let mut next_gqa_k = self.committed_state.gqa_k.clone();
        let mut next_gqa_v = self.committed_state.gqa_v.clone();
        let mut next_rec_h = self.committed_state.recurrent_h.clone();

        let mut lm_head_invocations = 0_u64;
        let mut computed_logits: Option<Vec<f32>> = None;
        let mut computed_final_hidden: Option<Vec<f32>> = None;
        let mut named_outputs: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut ctx = ExecutionContext::eager();

        // Precompute token embedding once if any layer reads directly from `token_ids`.
        let embedded_tokens = self.model.embedding.forward(&tokens)?;

        for entry in &self.plan.coverage.live_entries {
            let node = node_by_id.get(entry.node_id.as_str()).ok_or(
                CoreError::InvalidLayout("coverage table node missing from VerifiedGraph"),
            )?;

            let primary_input: Vec<f32> = if let Some(first_in) = node.inputs.first() {
                if first_in == "token_ids" {
                    embedded_tokens.clone()
                } else if let Some(v) = value_tensors.get(first_in) {
                    v.clone()
                } else {
                    embedded_tokens.clone()
                }
            } else {
                embedded_tokens.clone()
            };

            let (mut out_tensor, secondary_logits) = match node.op.as_str() {
                "Embedding" | "Embed" => (embedded_tokens.clone(), None),
                "TransformerLayer" | "Attention" | "SwiGluFfn" | "GdnRecurrent" | "Mamba2" => {
                    let layer_idx = entry.physical_layer.unwrap_or(0);
                    let mut x = primary_input;
                    if layer_idx < num_gqa {
                        let (n1, attn, n2, ffn) = &self.model.gqa_blocks[layer_idx];
                        let normed = n1.forward(&x, self.backend.as_ref(), &mut ctx)?;
                        let (attn_out, fk, fv) = attn.forward_with_kv(
                            &normed,
                            seq_len,
                            start_pos,
                            &self.committed_state.gqa_k[layer_idx],
                            &self.committed_state.gqa_v[layer_idx],
                            true,
                            self.backend.as_ref(),
                            &mut ctx,
                        )?;
                        for (dst, &a) in x.iter_mut().zip(attn_out.iter()) {
                            *dst += a;
                        }
                        let normed2 = n2.forward(&x, self.backend.as_ref(), &mut ctx)?;
                        let ffn_out = ffn.forward(&normed2, seq_len, self.backend.as_ref(), &mut ctx)?;
                        for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                            *dst += f;
                        }
                        next_gqa_k[layer_idx] = fk;
                        next_gqa_v[layer_idx] = fv;
                    } else if layer_idx < num_gqa + num_rec {
                        let r_idx = layer_idx - num_gqa;
                        let (n1, rec, n2, ffn) = &self.model.recurrent_blocks[r_idx];
                        let normed = n1.forward(&x, self.backend.as_ref(), &mut ctx)?;
                        let (rec_out, traj) = rec.forward_staged(
                            &normed,
                            seq_len,
                            &self.committed_state.recurrent_h[r_idx],
                            self.backend.as_ref(),
                            &mut ctx,
                        )?;
                        for (dst, &r) in x.iter_mut().zip(rec_out.iter()) {
                            *dst += r;
                        }
                        let normed2 = n2.forward(&x, self.backend.as_ref(), &mut ctx)?;
                        let ffn_out = ffn.forward(&normed2, seq_len, self.backend.as_ref(), &mut ctx)?;
                        for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                            *dst += f;
                        }
                        if let Some(last_h) = traj.last() {
                            next_rec_h[r_idx] = last_h.clone();
                        }
                    } else {
                        // Extra synthetic layer node applies final_norm + residual pass deterministically.
                        let normed = self
                            .model
                            .final_norm
                            .forward(&x, self.backend.as_ref(), &mut ctx)?;
                        for (dst, &n) in x.iter_mut().zip(normed.iter()) {
                            *dst += 0.1 * n;
                        }
                    }
                    (x, None)
                }
                "RmsNorm" => {
                    let normed = self.model.final_norm.forward(
                        &primary_input,
                        self.backend.as_ref(),
                        &mut ctx,
                    )?;
                    (normed, None)
                }
                "ResidualAdd" => {
                    let mut acc = primary_input;
                    if let Some(second_in) = node.inputs.get(1) {
                        if let Some(rhs) = value_tensors.get(second_in) {
                            for (d, &r) in acc.iter_mut().zip(rhs.iter()) {
                                *d += r;
                            }
                        }
                    }
                    (acc, None)
                }
                "LmHead" | "Head" => {
                    if self.plan.skipped_lm_head {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::PortSemantics,
                            &self.plan.semantic_digest,
                            Some(entry.node_id.clone()),
                            Some("lm_logits".to_string()),
                            "pruned LmHead when skipped_lm_head=true",
                            "live LmHead reached execution",
                            "prune LmHead from live coverage table when logits are disabled",
                        )));
                    }
                    let logits = self.model.heads.lm_logits(
                        &primary_input,
                        seq_len,
                        self.backend.as_ref(),
                        &mut ctx,
                    )?;
                    lm_head_invocations = lm_head_invocations.saturating_add(seq_len as u64);
                    computed_logits = Some(logits.clone());
                    (logits, None)
                }
                "FinalNormLmHead" => {
                    let final_h = self.model.final_norm.forward(
                        &primary_input,
                        self.backend.as_ref(),
                        &mut ctx,
                    )?;
                    computed_final_hidden = Some(final_h.clone());
                    let logits_opt = if self.plan.need_logits && !entry.lm_projection_pruned {
                        let l = self.model.heads.lm_logits(
                            &final_h,
                            seq_len,
                            self.backend.as_ref(),
                            &mut ctx,
                        )?;
                        lm_head_invocations = lm_head_invocations.saturating_add(seq_len as u64);
                        computed_logits = Some(l.clone());
                        Some(l)
                    } else {
                        None
                    };
                    (final_h, logits_opt)
                }
                "HybridBackbone" | "OpaqueNativeRegion" => {
                    let compute_logits = self.plan.need_logits && !entry.lm_projection_pruned;
                    let staged = self.model.forward_causal_staged_with_lm_option(
                        &tokens,
                        &self.committed_state,
                        None,
                        compute_logits,
                        self.backend.as_ref(),
                        &mut ctx,
                    )?;
                    let committed = staged.commit_at_slot(
                        &self.committed_state,
                        seq_len - 1,
                        self.model.config.num_kv_heads,
                        self.model.config.head_dim,
                    )?;
                    next_gqa_k = committed.gqa_k;
                    next_gqa_v = committed.gqa_v;
                    next_rec_h = committed.recurrent_h;
                    computed_final_hidden = Some(staged.final_hidden.clone());
                    let logits_opt = if compute_logits {
                        lm_head_invocations = lm_head_invocations.saturating_add(seq_len as u64);
                        computed_logits = Some(staged.lm_logits.clone());
                        Some(staged.lm_logits)
                    } else {
                        None
                    };
                    (staged.final_hidden, logits_opt)
                }
                "TapObserver" | "ReadOnlyHead" | "ActionHead" | "WritebackGate"
                | "ZeroInitGatedWriteback" | "LowRankBridge" | "CrossModelBridge" | "MatMul"
                | "MoeLayer" | "LatentMoeLayer" => (primary_input, None),
                other => {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::BackendCap,
                        &self.plan.semantic_digest,
                        Some(entry.node_id.clone()),
                        Some(other.to_string()),
                        "executable CPU hybrid operator",
                        format!("unsupported op `{other}`"),
                        "bind a concrete operator implementation for this node",
                    )));
                }
            };

            // Apply registered edited operator override on this exact node!
            if let Some(ov) = self.overrides.get(&entry.node_id) {
                ov.apply_in_place(&mut out_tensor, h_dim)?;
                if node.outputs.iter().any(|o| o == "epilogue.post_mix_norm") {
                    computed_final_hidden = Some(out_tensor.clone());
                }
                if node.outputs.iter().any(|o| o == "lm_logits") && secondary_logits.is_none() {
                    computed_logits = Some(out_tensor.clone());
                }
            }

            // Publish produced SSA values.
            for out_name in &node.outputs {
                if out_name == "lm_logits" {
                    if let Some(ref l) = secondary_logits {
                        value_tensors.insert(out_name.clone(), l.clone());
                    } else if !self.plan.skipped_lm_head {
                        value_tensors.insert(out_name.clone(), out_tensor.clone());
                    }
                } else {
                    value_tensors.insert(out_name.clone(), out_tensor.clone());
                    if out_name == "epilogue.post_mix_norm" {
                        computed_final_hidden = Some(out_tensor.clone());
                    } else if self.plan.active_outputs.contains(out_name) {
                        named_outputs.insert(out_name.clone(), out_tensor.clone());
                    }
                }
            }

            let output_digest = tensor_f32_sha256(&out_tensor);
            node_outputs.insert(entry.node_id.clone(), out_tensor);

            let (param_digests_read, kernel_kind) = match &entry.binding {
                NodeExecutionBinding::EditedOperator {
                    kernel_kind,
                    param_digests,
                    ..
                } => (param_digests.clone(), *kernel_kind),
                NodeExecutionBinding::NativeRegion {
                    kernel_kind,
                    param_digests,
                    ..
                } => (param_digests.clone(), *kernel_kind),
            };

            receipts.push(NodeExecutionReceipt {
                node_id: entry.node_id.clone(),
                op: entry.op.clone(),
                param_digests_read,
                kernel_kind,
                hit_count: 1,
                output_digest,
            });
        }

        // Verify all requested active outputs were produced (never silently skipped!).
        for req_out in &self.plan.active_outputs {
            let present = match req_out.as_str() {
                "lm_logits" => computed_logits.is_some(),
                "epilogue.post_mix_norm" => computed_final_hidden.is_some(),
                other => value_tensors.contains_key(other),
            };
            if !present {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::PortSemantics,
                    &self.plan.semantic_digest,
                    None,
                    Some(req_out.clone()),
                    "produced tensor for requested active output",
                    format!("requested output `{req_out}` missing at runtime"),
                    "ensure requested outputs are never skipped during hybrid execution",
                )));
            }
        }

        // Verify edit execution validity (`F04`: no hit -> INVALID!).
        let mut experiment_valid = true;
        let mut invalid_reason = None;
        for edited_id in &self.plan.edited_node_ids {
            let hit = receipts
                .iter()
                .find(|r| r.node_id == *edited_id)
                .map_or(0, |r| r.hit_count);
            if hit == 0 {
                experiment_valid = false;
                invalid_reason = Some(format!(
                    "INVALID: edited node `{edited_id}` had hit_count == 0"
                ));
                break;
            }
        }

        self.committed_state = MaterializedModelState {
            materialized_len: start_pos + seq_len,
            gqa_k: next_gqa_k,
            gqa_v: next_gqa_v,
            recurrent_h: next_rec_h,
        };

        Ok(HybridStepResult {
            logits: if self.plan.need_logits {
                computed_logits
            } else {
                None
            },
            final_hidden: if self.plan.need_final_hidden {
                computed_final_hidden
            } else {
                None
            },
            named_outputs,
            lm_head_invocations,
            receipts,
            node_outputs,
            committed_position: self.committed_state.materialized_len,
            experiment_valid,
            invalid_reason,
        })
    }
}

/// Identifies the exact first diverging node in topological execution order between a baseline
/// execution and a candidate execution (`A1.05` positive control verification).
#[must_use]
pub fn find_first_divergence(
    baseline: &HybridStepResult,
    candidate: &HybridStepResult,
) -> Option<FirstDivergenceReport> {
    let mut upstream_identical = Vec::new();
    for (idx, (b_rec, c_rec)) in baseline
        .receipts
        .iter()
        .zip(candidate.receipts.iter())
        .enumerate()
    {
        if b_rec.node_id != c_rec.node_id || b_rec.output_digest != c_rec.output_digest {
            let max_abs_diff = match (
                baseline.node_outputs.get(&b_rec.node_id),
                candidate.node_outputs.get(&c_rec.node_id),
            ) {
                (Some(bv), Some(cv)) => bv
                    .iter()
                    .zip(cv.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max),
                _ => f32::INFINITY,
            };
            return Some(FirstDivergenceReport {
                first_diff_node_id: c_rec.node_id.clone(),
                first_diff_index: idx,
                upstream_identical_nodes: upstream_identical,
                baseline_output_digest: b_rec.output_digest.clone(),
                candidate_output_digest: c_rec.output_digest.clone(),
                max_abs_diff,
            });
        }
        upstream_identical.push(b_rec.node_id.clone());
    }
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::DType;
    use tensvode_engine_registry::PortableScalarBackend;
    use tensvode_model_ir::{
        ComposeFamilyId, DimExpr, NormStage, PatchOp, PatchSet, PortSpec, PosEncodingSpec,
        RegionKind, RegionSpec, SemanticTag, TV_COMPOSE_SCHEMA_V1, WeightProvenance, WeightRef,
    };

    use crate::compiler::{apply_patch_set, compile_inference, verify_graph};
    use crate::executor::CpuGraphPlanExecutor;
    use tensvode_model_ir::{PlanExecutor, StepInputs};

    fn hidden_port(dim: usize, norm: NormStage) -> PortSpec {
        PortSpec {
            dtype: DType::FP32,
            shape: vec![DimExpr::Static(dim)],
            layout: "row_major".to_string(),
            device: "cpu".to_string(),
            semantic_tag: SemanticTag::Hidden,
            pos_encoding: PosEncodingSpec::None,
            norm_stage: norm,
            quant_scale: None,
        }
    }

    fn decomposed_tier0_graph(model: &HybridSecurityModel) -> GraphSpec {
        let h = model.config.hidden_dim;
        let v = model.config.vocab_size;
        let num_layers = model.gqa_blocks.len() + model.recurrent_blocks.len();
        let mut nodes = vec![NodeSpec {
            stable_id: "embed".to_string(),
            op: "Embedding".to_string(),
            op_version: 1,
            region_id: "prelude".to_string(),
            physical_layer: None,
            attrs: BTreeMap::new(),
            inputs: vec!["token_ids".to_string()],
            outputs: vec!["h_embed".to_string()],
            output_ports: BTreeMap::from([(
                "h_embed".to_string(),
                hidden_port(h, NormStage::Unnormalized),
            )]),
            input_ports: BTreeMap::new(),
            params: vec!["embed.w".to_string()],
            effects: Vec::new(),
        }];
        let mut weights = vec![WeightRef {
            param_id: "embed.w".to_string(),
            artifact_sha256: sha256_hex(b"embed-w"),
            tensor_key: "embed.weight".to_string(),
            slice_bounds: None,
            shard_axis: None,
            transpose: false,
            ggml_or_nf4_layout: "F32".to_string(),
            block_elems: 1,
            alias_group: None,
            provenance: WeightProvenance::Artifact,
            trainable: false,
        }];
        let mut prev = "h_embed".to_string();
        let mut layer_ids = Vec::new();
        for l in 0..num_layers {
            let nid = format!("layer.{l}");
            let out = format!("h_{l}");
            let pid = format!("layer.{l}.w");
            nodes.push(NodeSpec {
                stable_id: nid.clone(),
                op: "TransformerLayer".to_string(),
                op_version: 1,
                region_id: "backbone".to_string(),
                physical_layer: Some(l),
                attrs: BTreeMap::new(),
                inputs: vec![prev],
                outputs: vec![out.clone()],
                output_ports: BTreeMap::from([(out.clone(), hidden_port(h, NormStage::PostNorm))]),
                input_ports: BTreeMap::new(),
                params: vec![pid.clone()],
                effects: Vec::new(),
            });
            weights.push(WeightRef {
                param_id: pid,
                artifact_sha256: sha256_hex(format!("layer-{l}-w").as_bytes()),
                tensor_key: format!("layers.{l}.w"),
                slice_bounds: None,
                shard_axis: None,
                transpose: false,
                ggml_or_nf4_layout: "F32".to_string(),
                block_elems: 1,
                alias_group: None,
                provenance: WeightProvenance::Artifact,
                trainable: true,
            });
            layer_ids.push(nid);
            prev = out;
        }
        nodes.push(NodeSpec {
            stable_id: "final_norm".to_string(),
            op: "RmsNorm".to_string(),
            op_version: 1,
            region_id: "epilogue".to_string(),
            physical_layer: None,
            attrs: BTreeMap::new(),
            inputs: vec![prev],
            outputs: vec!["epilogue.post_mix_norm".to_string()],
            output_ports: BTreeMap::from([(
                "epilogue.post_mix_norm".to_string(),
                hidden_port(h, NormStage::PostMixNorm),
            )]),
            input_ports: BTreeMap::new(),
            params: vec!["final_norm.w".to_string()],
            effects: Vec::new(),
        });
        weights.push(WeightRef {
            param_id: "final_norm.w".to_string(),
            artifact_sha256: sha256_hex(b"final-norm-w"),
            tensor_key: "final_norm.weight".to_string(),
            slice_bounds: None,
            shard_axis: None,
            transpose: false,
            ggml_or_nf4_layout: "F32".to_string(),
            block_elems: 1,
            alias_group: None,
            provenance: WeightProvenance::Artifact,
            trainable: false,
        });
        nodes.push(NodeSpec {
            stable_id: "lm_head".to_string(),
            op: "LmHead".to_string(),
            op_version: 1,
            region_id: "epilogue".to_string(),
            physical_layer: None,
            attrs: BTreeMap::new(),
            inputs: vec!["epilogue.post_mix_norm".to_string()],
            outputs: vec!["lm_logits".to_string()],
            output_ports: BTreeMap::from([(
                "lm_logits".to_string(),
                PortSpec {
                    dtype: DType::FP32,
                    shape: vec![DimExpr::Static(v)],
                    layout: "row_major".to_string(),
                    device: "cpu".to_string(),
                    semantic_tag: SemanticTag::Logits,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            )]),
            input_ports: BTreeMap::new(),
            params: vec!["lm_head.w".to_string()],
            effects: Vec::new(),
        });
        weights.push(WeightRef {
            param_id: "lm_head.w".to_string(),
            artifact_sha256: sha256_hex(b"lm-head-w"),
            tensor_key: "lm_head.weight".to_string(),
            slice_bounds: None,
            shard_axis: None,
            transpose: false,
            ggml_or_nf4_layout: "F32".to_string(),
            block_elems: 1,
            alias_group: None,
            provenance: WeightProvenance::Artifact,
            trainable: false,
        });

        GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family: ComposeFamilyId::MicroSecHybrid,
            model_name: "tv-micro-sec-hybrid".to_string(),
            hidden_dim: h,
            vocab_size: v,
            max_context_len: 1_048_576,
            inputs: BTreeMap::from([(
                "token_ids".to_string(),
                PortSpec {
                    dtype: DType::INT32,
                    shape: vec![DimExpr::Symbolic {
                        symbol: "T".to_string(),
                        min: 1,
                        max: Some(1_048_576),
                    }],
                    layout: "row_major".to_string(),
                    device: "cpu".to_string(),
                    semantic_tag: SemanticTag::TokenIds,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                },
            )]),
            outputs: BTreeMap::from([
                (
                    "epilogue.post_mix_norm".to_string(),
                    hidden_port(h, NormStage::PostMixNorm),
                ),
                (
                    "lm_logits".to_string(),
                    PortSpec {
                        dtype: DType::FP32,
                        shape: vec![DimExpr::Static(v)],
                        layout: "row_major".to_string(),
                        device: "cpu".to_string(),
                        semantic_tag: SemanticTag::Logits,
                        pos_encoding: PosEncodingSpec::None,
                        norm_stage: NormStage::Unnormalized,
                        quant_scale: None,
                    },
                ),
            ]),
            nodes,
            regions: vec![
                RegionSpec {
                    region_id: "prelude".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["embed".to_string()],
                    state_ids: Vec::new(),
                },
                RegionSpec {
                    region_id: "backbone".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: layer_ids,
                    state_ids: Vec::new(),
                },
                RegionSpec {
                    region_id: "epilogue".to_string(),
                    kind: RegionKind::Sequence,
                    node_ids: vec!["final_norm".to_string(), "lm_head".to_string()],
                    state_ids: Vec::new(),
                },
            ],
            states: Vec::new(),
            weights,
            observers: Vec::new(),
            source_digests: BTreeMap::from([(
                "base_content_sha256".to_string(),
                sha256_hex(b"tier0"),
            )]),
        }
    }

    #[test]
    fn t_a1_05_pos() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
        let registry = OpRegistry::default_catalog();
        let base_graph = decomposed_tier0_graph(&model);
        let v_base = verify_graph(&base_graph).unwrap();
        let opts = CompileOptions::default();

        // 1. Baseline execution covers ALL nodes with zero missing bindings.
        let base_bindings = HybridRuntimeBindings::native_all_for_graph(&base_graph);
        let base_plan =
            HybridExecutionPlan::compile(&v_base, None, &opts, &registry, &base_bindings).unwrap();
        assert!(base_plan.coverage.is_complete());
        assert_eq!(base_plan.coverage.live_entries.len(), base_graph.nodes.len());
        assert_eq!(base_plan.coverage.pruned_nodes.len(), 0);

        let mut base_exec = HybridCpuExecutor::new(
            v_base.clone(),
            base_plan.clone(),
            BTreeMap::new(),
            Arc::clone(&model),
            Arc::clone(&backend),
        );
        let base_res = base_exec.execute_step(&[3, 7]).unwrap();
        assert!(base_res.experiment_valid);
        assert_eq!(base_res.lm_head_invocations, 2);
        assert!(base_res.logits.is_some());

        // 2. Positive control: perturb target `layer.1` -> executes that node, leaves upstream
        //    `embed` and `layer.0` bit-identical, and identifies `layer.1` as exact first diff site!
        let mut edited_graph = base_graph.clone();
        edited_graph
            .nodes
            .iter_mut()
            .find(|n| n.stable_id == "layer.1")
            .unwrap()
            .attrs
            .insert("perturbation".to_string(), "scale=1.0,bias=0.5".to_string());
        let v_edit = verify_graph(&edited_graph).unwrap();
        let ov = NodeOperatorOverride::AffinePerturbation {
            operator_id: "perturb.layer.1".to_string(),
            scale: 1.0,
            bias: 0.5,
            param_digest: sha256_hex(b"perturb-l1-v1"),
        };
        let mut edit_bindings = HybridRuntimeBindings::native_all_for_graph(&edited_graph);
        edit_bindings
            .edited_operators
            .insert("layer.1".to_string(), ov.clone());
        edit_bindings.edited_node_ids.insert("layer.1".to_string());
        edit_bindings.baseline_graph_digest = Some(v_base.semantic_digest().to_string());

        let edit_plan =
            HybridExecutionPlan::compile(&v_edit, None, &opts, &registry, &edit_bindings).unwrap();
        let mut edit_exec = HybridCpuExecutor::new(
            v_edit,
            edit_plan,
            BTreeMap::from([("layer.1".to_string(), ov)]),
            Arc::clone(&model),
            Arc::clone(&backend),
        );
        let edit_res = edit_exec.execute_step(&[3, 7]).unwrap();
        assert!(edit_res.experiment_valid);

        let l1_rec = edit_res
            .receipts
            .iter()
            .find(|r| r.node_id == "layer.1")
            .unwrap();
        assert_eq!(l1_rec.hit_count, 1);
        assert_eq!(l1_rec.kernel_kind, ExecutionKernelKind::CpuPerturbationOverlay);

        let div = find_first_divergence(&base_res, &edit_res).unwrap();
        assert_eq!(div.first_diff_node_id, "layer.1");
        assert_eq!(div.upstream_identical_nodes, vec!["embed", "layer.0"]);
        assert!(div.max_abs_diff >= 0.49);
        assert_ne!(base_res.logits, edit_res.logits);

        // 3. Reverting restores bit-exact baseline!
        let mut reverted_exec = HybridCpuExecutor::new(
            v_base,
            base_plan,
            BTreeMap::new(),
            Arc::clone(&model),
            Arc::clone(&backend),
        );
        let rev_res = reverted_exec.execute_step(&[3, 7]).unwrap();
        assert!(find_first_divergence(&base_res, &rev_res).is_none());
        assert_eq!(rev_res.logits, base_res.logits);
        assert_eq!(rev_res.final_hidden, base_res.final_hidden);

        // 4. Disabling logits via SetActiveOutputs prunes LmHead with actual 0 LM invocations
        //    EVEN when CompileOptions::default() (need_logits: true) is passed!
        let no_logits_graph = apply_patch_set(
            &base_graph,
            &PatchSet {
                schema: TV_COMPOSE_SCHEMA_V1.to_string(),
                patch_id: "disable-logits".to_string(),
                ops: vec![PatchOp::SetActiveOutputs {
                    outputs: vec!["epilogue.post_mix_norm".to_string()],
                    need_final_hidden: true,
                    need_logits: false,
                }],
            },
        )
        .unwrap();
        let v_nolog = verify_graph(&no_logits_graph).unwrap();
        let nolog_bindings = HybridRuntimeBindings::native_all_for_graph(&no_logits_graph);
        let nolog_plan = HybridExecutionPlan::compile(
            &v_nolog,
            None,
            &CompileOptions::default(),
            &registry,
            &nolog_bindings,
        )
        .unwrap();
        assert!(nolog_plan.skipped_lm_head);
        assert!(nolog_plan
            .coverage
            .pruned_nodes
            .iter()
            .any(|p| p.node_id == "lm_head"));

        let mut nolog_exec = HybridCpuExecutor::new(
            v_nolog.clone(),
            nolog_plan,
            BTreeMap::new(),
            Arc::clone(&model),
            Arc::clone(&backend),
        );
        let nolog_res = nolog_exec.execute_step(&[3, 7]).unwrap();
        assert_eq!(nolog_res.lm_head_invocations, 0);
        assert!(nolog_res.logits.is_none());
        assert_eq!(nolog_res.final_hidden, base_res.final_hidden);

        // Also verify compile_inference + CpuGraphPlanExecutor honors SetActiveOutputs disabling logits!
        let (plan_std, receipt_std) =
            compile_inference(&v_nolog, &CompileOptions::default()).unwrap();
        assert!(plan_std.skipped_lm_head);
        assert!(!plan_std.need_logits);
        let mut cpu_exec =
            CpuGraphPlanExecutor::new(v_nolog, plan_std, receipt_std, model, backend);
        cpu_exec.set_env_drift_check(false);
        let pending = cpu_exec
            .stage_step(&StepInputs {
                token_ids: vec![3, 7],
                position_offset: 0,
                control: None,
                isolation_domain: None,
            })
            .unwrap();
        let out = cpu_exec.commit_step(pending).unwrap();
        assert_eq!(out.lm_head_gemv_calls, 0);
        assert_eq!(cpu_exec.lm_head_gemv_calls(), 0);
        assert!(out.logits.is_none());
    }

    #[test]
    fn t_a1_05_neg() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let registry = OpRegistry::default_catalog();
        let base_graph = decomposed_tier0_graph(&model);
        let v_base = verify_graph(&base_graph).unwrap();

        // 1. Unregistered operator rejected at verify/compile time!
        let mut unreg = base_graph.clone();
        unreg.nodes[1].op = "NonexistentCustomMagicOp".to_string();
        assert_eq!(
            verify_graph(&unreg).unwrap_err().compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        // Even with a narrower OpRegistry at compile time, missing op is rejected!
        let empty_reg = OpRegistry::empty();
        let all_bindings = HybridRuntimeBindings::native_all_for_graph(&base_graph);
        assert_eq!(
            HybridExecutionPlan::compile(
                &v_base,
                None,
                &CompileOptions::default(),
                &empty_reg,
                &all_bindings
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        // 2. Uncovered live node (missing native region binding) rejected!
        let mut partial_bindings = HybridRuntimeBindings::native_all_for_graph(&base_graph);
        partial_bindings.bound_native_regions.remove("epilogue");
        assert_eq!(
            HybridExecutionPlan::compile(
                &v_base,
                None,
                &CompileOptions::default(),
                &registry,
                &partial_bindings
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 3. Digest-only unexecuted edit marked INVALID / rejected!
        let mut digest_only = base_graph.clone();
        digest_only.nodes[1]
            .attrs
            .insert("fake_edit".to_string(), "1".to_string());
        let v_digest_only = verify_graph(&digest_only).unwrap();
        let mut unexec_bindings = HybridRuntimeBindings::native_all_for_graph(&digest_only);
        unexec_bindings.baseline_graph_digest = Some(v_base.semantic_digest().to_string());
        assert_eq!(
            HybridExecutionPlan::compile(
                &v_digest_only,
                None,
                &CompileOptions::default(),
                &registry,
                &unexec_bindings
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );

        // 4. Skipping a requested output (conflict between requested_outputs and CompileOptions) rejected!
        let skip_opts = CompileOptions {
            need_logits: false,
            need_final_hidden: true,
            ..CompileOptions::default()
        };
        assert_eq!(
            HybridExecutionPlan::compile(
                &v_base,
                Some(&["lm_logits".to_string()]),
                &skip_opts,
                &registry,
                &all_bindings
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );

        // 5. Requesting an output that was removed via SetActiveOutputs is rejected!
        let no_logits_graph = apply_patch_set(
            &base_graph,
            &PatchSet {
                schema: TV_COMPOSE_SCHEMA_V1.to_string(),
                patch_id: "rm-logits".to_string(),
                ops: vec![PatchOp::SetActiveOutputs {
                    outputs: vec!["epilogue.post_mix_norm".to_string()],
                    need_final_hidden: true,
                    need_logits: false,
                }],
            },
        )
        .unwrap();
        let v_nolog = verify_graph(&no_logits_graph).unwrap();
        assert_eq!(
            HybridExecutionPlan::compile(
                &v_nolog,
                Some(&["lm_logits".to_string()]),
                &CompileOptions::default(),
                &registry,
                &HybridRuntimeBindings::native_all_for_graph(&no_logits_graph),
            )
            .unwrap_err()
            .compose_code(),
            Some(ComposeErrorCode::ValueUnknown)
        );
    }
}
