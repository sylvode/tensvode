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
use tensvode_core_config::DocValue;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_head::{
    BoundedDecisionRequest, CandidateBinding, ForecastHeadV3, GatedLowRankBridgeKernel,
    JevMoRDecisionHead, LoopPassAwareWriteback, SpanAlignmentSpec, TV_COMPOSE_JEV_SCHEMA_V2,
    WritebackPassTracker, WritebackSiteId,
};
use tensvode_model_ir::{
    BackendTarget, GraphSpec, HeadBundle, NodeSpec, ObservationSiteContract, OpRegistry,
    TV_JEV_FORECAST_SCHEMA_V3, VerifiedGraph, canonical_doc_sha256, sha256_hex,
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
    CpuCrossBridge,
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
        payload_digest: String,
    },
    /// Delegated to a bound native region implementation verified to cover this node.
    NativeRegion {
        region_id: String,
        backend: String,
        kernel_kind: ExecutionKernelKind,
        param_digests: Vec<String>,
    },
}

/// Immutable compiled operator binding captured inside [`HybridExecutionPlan`] so runtime
/// execution verifies exact parity before running any operator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledOperatorBinding {
    pub node_id: String,
    pub operator_id: String,
    pub kernel_kind: ExecutionKernelKind,
    pub param_digest: String,
    pub payload_digest: String,
    pub param_bytes: u64,
}

impl CompiledOperatorBinding {
    fn to_doc(&self) -> DocValue {
        doc_table([
            (
                "kernel_kind",
                DocValue::Str(format!("{:?}", self.kernel_kind)),
            ),
            ("node_id", DocValue::Str(self.node_id.clone())),
            ("operator_id", DocValue::Str(self.operator_id.clone())),
            ("param_bytes", DocValue::Int(self.param_bytes as i64)),
            ("param_digest", DocValue::Str(self.param_digest.clone())),
            ("payload_digest", DocValue::Str(self.payload_digest.clone())),
        ])
    }
}

fn doc_table<const N: usize>(entries: [(&str, DocValue); N]) -> DocValue {
    let mut m = BTreeMap::new();
    for (k, v) in entries {
        m.insert(k.to_string(), v);
    }
    DocValue::Table(m)
}

fn compose_err(
    code: ComposeErrorCode,
    digest: &str,
    node: Option<&str>,
    port: Option<&str>,
    expected: impl Into<String>,
    actual: impl Into<String>,
    hint: &'static str,
) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        code,
        digest,
        node.map(ToOwned::to_owned),
        port.map(ToOwned::to_owned),
        expected,
        actual,
        hint,
    ))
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
#[allow(clippy::large_enum_variant)]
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
    /// Bound executable `ReadOnlyHead` / `ActionHead` (`tv-compose-head-v1` or `tv-compose-jev-v2`).
    BoundReadOnlyHead {
        operator_id: String,
        head: Box<HeadBundle>,
        candidate_embeddings: Vec<Vec<f32>>,
        param_digest: String,
    },
    /// Bound executable `ZeroInitGatedWriteback` routed through `apply_validated_gated_writeback`.
    BoundGatedWriteback {
        operator_id: String,
        writeback: LoopPassAwareWriteback,
        param_digest: String,
    },
    /// Bound executable two-input `CrossModelBridge` / `LowRankBridge` (`[target_site, source_site]`) (`D06`, `F09`).
    BoundCrossBridge {
        operator_id: String,
        bridge: GatedLowRankBridgeKernel,
        alignment: SpanAlignmentSpec,
        source_contract: ObservationSiteContract,
        target_contract: ObservationSiteContract,
        external_source_activation: Option<Vec<f32>>,
        param_digest: String,
    },
}

impl NodeOperatorOverride {
    #[must_use]
    pub fn operator_id(&self) -> &str {
        match self {
            Self::AffinePerturbation { operator_id, .. }
            | Self::ResidualDelta { operator_id, .. }
            | Self::IdentityProbe { operator_id, .. }
            | Self::BoundReadOnlyHead { operator_id, .. }
            | Self::BoundGatedWriteback { operator_id, .. }
            | Self::BoundCrossBridge { operator_id, .. } => operator_id,
        }
    }

    #[must_use]
    pub fn param_digest(&self) -> &str {
        match self {
            Self::AffinePerturbation { param_digest, .. }
            | Self::ResidualDelta { param_digest, .. }
            | Self::IdentityProbe { param_digest, .. }
            | Self::BoundReadOnlyHead { param_digest, .. }
            | Self::BoundGatedWriteback { param_digest, .. }
            | Self::BoundCrossBridge { param_digest, .. } => param_digest,
        }
    }

    #[must_use]
    pub fn kernel_kind(&self) -> ExecutionKernelKind {
        match self {
            Self::AffinePerturbation { .. } | Self::ResidualDelta { .. } => {
                ExecutionKernelKind::CpuPerturbationOverlay
            }
            Self::IdentityProbe { .. } => ExecutionKernelKind::CpuTapObserver,
            Self::BoundReadOnlyHead { .. } => ExecutionKernelKind::CpuReadOnlyHead,
            Self::BoundGatedWriteback { .. } => ExecutionKernelKind::CpuWritebackGate,
            Self::BoundCrossBridge { .. } => ExecutionKernelKind::CpuCrossBridge,
        }
    }

    /// Returns whether this override supplies a concrete compute kernel for a compose op
    /// (`ReadOnlyHead`, `ActionHead`, `ZeroInitGatedWriteback`, `CrossModelBridge`, `LowRankBridge`)
    /// whose default native op is unbound.
    #[must_use]
    pub fn implements_compose_op(&self, op: &str) -> bool {
        match self {
            Self::BoundReadOnlyHead { .. } => matches!(op, "ReadOnlyHead" | "ActionHead"),
            Self::BoundGatedWriteback { .. } => {
                matches!(op, "ZeroInitGatedWriteback" | "WritebackGate")
            }
            Self::BoundCrossBridge { .. } => matches!(op, "CrossModelBridge" | "LowRankBridge"),
            _ => false,
        }
    }

    /// Returns whether this override mutates tensor activations rather than acting as a probe.
    #[must_use]
    pub const fn is_mutating(&self) -> bool {
        matches!(
            self,
            Self::AffinePerturbation { .. }
                | Self::ResidualDelta { .. }
                | Self::BoundGatedWriteback { .. }
                | Self::BoundCrossBridge { .. }
        )
    }

    /// Exact parameter payload byte count read when this override executes.
    #[must_use]
    pub fn param_bytes(&self) -> u64 {
        match self {
            Self::AffinePerturbation { .. } => (2 * std::mem::size_of::<f32>()) as u64,
            Self::ResidualDelta { delta, .. } => (delta.len() * std::mem::size_of::<f32>()) as u64,
            Self::IdentityProbe { .. } => 0,
            Self::BoundReadOnlyHead { head, .. } => head
                .tensors
                .iter()
                .map(|t| (t.values.len() * std::mem::size_of::<f32>()) as u64)
                .sum(),
            Self::BoundGatedWriteback { writeback, .. } => {
                ((writeback.delta.len() + 1) * std::mem::size_of::<f32>()) as u64
            }
            Self::BoundCrossBridge { bridge, .. } => {
                ((bridge.v_mat.len() + bridge.u_mat.len() + bridge.bias.len() + 1)
                    * std::mem::size_of::<f32>()) as u64
            }
        }
    }

    /// Validates that override parameters are finite and well-formed.
    pub fn validate(&self) -> CoreResult<()> {
        if self.operator_id().trim().is_empty() {
            return Err(CoreError::Config(
                "NodeOperatorOverride.operator_id cannot be empty",
            ));
        }
        match self {
            Self::AffinePerturbation { scale, bias, .. } => {
                if !scale.is_finite() || !bias.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite scale or bias in AffinePerturbation",
                    ));
                }
            }
            Self::ResidualDelta { delta, .. } => {
                if delta.iter().any(|v| !v.is_finite()) {
                    return Err(CoreError::NumericalFault(
                        "non-finite value in ResidualDelta",
                    ));
                }
            }
            Self::IdentityProbe { .. } => {}
            Self::BoundReadOnlyHead { head, .. } => {
                if head.schema == TV_COMPOSE_JEV_SCHEMA_V2 {
                    let _ = JevMoRDecisionHead::from_head_bundle(head)?;
                } else if head.schema == TV_JEV_FORECAST_SCHEMA_V3 {
                    let v3 = ForecastHeadV3::from_head_bundle(head)?;
                    v3.validate()?;
                } else {
                    if head.tensors.is_empty() {
                        return Err(CoreError::InvalidLayout(
                            "BoundReadOnlyHead requires at least one tensor",
                        ));
                    }
                    if head
                        .tensors
                        .iter()
                        .any(|t| t.values.iter().any(|v| !v.is_finite()))
                    {
                        return Err(CoreError::NumericalFault(
                            "non-finite weight in BoundReadOnlyHead",
                        ));
                    }
                }
            }
            Self::BoundGatedWriteback { writeback, .. } => {
                if !writeback.gate_scalar.is_finite()
                    || writeback.delta.is_empty()
                    || writeback.delta.iter().any(|v| !v.is_finite())
                {
                    return Err(CoreError::NumericalFault(
                        "invalid or non-finite parameters in BoundGatedWriteback",
                    ));
                }
            }
            Self::BoundCrossBridge {
                bridge,
                alignment,
                source_contract,
                target_contract,
                external_source_activation,
                ..
            } => {
                bridge.validate()?;
                alignment.validate_causal()?;
                source_contract.validate()?;
                target_contract.validate()?;
                if source_contract.hidden_dim != bridge.src_dim
                    || target_contract.hidden_dim != bridge.dst_dim
                {
                    return Err(CoreError::InvalidLayout(
                        "BoundCrossBridge source/target ObservationSiteContract hidden_dim mismatch",
                    ));
                }
                if !alignment.device.eq_ignore_ascii_case("cpu")
                    || !target_contract.device.eq_ignore_ascii_case("cpu")
                    || !source_contract.precision.eq_ignore_ascii_case("fp32")
                    || !target_contract.precision.eq_ignore_ascii_case("fp32")
                {
                    return Err(CoreError::Unsupported(
                        "BoundCrossBridge v1 requires CPU device and FP32 precision on both endpoints",
                    ));
                }
                if let Some(ext) = external_source_activation {
                    if ext.is_empty()
                        || !ext.len().is_multiple_of(bridge.src_dim)
                        || ext.iter().any(|v| !v.is_finite())
                    {
                        return Err(CoreError::InvalidLayout(
                            "BoundCrossBridge external_source_activation must be finite and divisible by src_dim",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes canonical SHA-256 over the full override variant, metadata, and exact IEEE-754
    /// little-endian parameter bytes so any perturbation change alters the compiled plan digest.
    #[must_use]
    pub fn canonical_payload_digest(&self) -> String {
        let mut m = BTreeMap::from([
            (
                "codec".to_string(),
                DocValue::Str("tv-node-override/v1".to_string()),
            ),
            (
                "kernel_kind".to_string(),
                DocValue::Str(format!("{:?}", self.kernel_kind())),
            ),
            (
                "operator_id".to_string(),
                DocValue::Str(self.operator_id().to_string()),
            ),
            (
                "param_bytes".to_string(),
                DocValue::Int(self.param_bytes() as i64),
            ),
            (
                "param_digest".to_string(),
                DocValue::Str(self.param_digest().to_string()),
            ),
        ]);
        match self {
            Self::AffinePerturbation { scale, bias, .. } => {
                m.insert(
                    "variant".to_string(),
                    DocValue::Str("AffinePerturbation".to_string()),
                );
                m.insert(
                    "scale_bits".to_string(),
                    DocValue::Str(format!("{:08x}", scale.to_bits())),
                );
                m.insert(
                    "bias_bits".to_string(),
                    DocValue::Str(format!("{:08x}", bias.to_bits())),
                );
            }
            Self::ResidualDelta { delta, .. } => {
                m.insert(
                    "variant".to_string(),
                    DocValue::Str("ResidualDelta".to_string()),
                );
                m.insert("delta_len".to_string(), DocValue::Int(delta.len() as i64));
                m.insert(
                    "delta_sha256".to_string(),
                    DocValue::Str(tensor_f32_sha256(delta)),
                );
            }
            Self::IdentityProbe { .. } => {
                m.insert(
                    "variant".to_string(),
                    DocValue::Str("IdentityProbe".to_string()),
                );
            }
            Self::BoundReadOnlyHead { head, .. } => {
                m.insert(
                    "variant".to_string(),
                    DocValue::Str("BoundReadOnlyHead".to_string()),
                );
                m.insert(
                    "head_sha256".to_string(),
                    DocValue::Str(head.content_sha256()),
                );
            }
            Self::BoundGatedWriteback { writeback, .. } => {
                m.insert(
                    "variant".to_string(),
                    DocValue::Str("BoundGatedWriteback".to_string()),
                );
                m.insert(
                    "site_name".to_string(),
                    DocValue::Str(writeback.site_id.site_name.clone()),
                );
                m.insert(
                    "site_layer".to_string(),
                    DocValue::Int(writeback.site_id.layer as i64),
                );
                m.insert(
                    "site_pass".to_string(),
                    DocValue::Int(writeback.site_id.pass as i64),
                );
                m.insert(
                    "gate_bits".to_string(),
                    DocValue::Str(format!("{:08x}", writeback.gate_scalar.to_bits())),
                );
                m.insert(
                    "delta_sha256".to_string(),
                    DocValue::Str(tensor_f32_sha256(&writeback.delta)),
                );
            }
            Self::BoundCrossBridge {
                bridge,
                alignment,
                source_contract,
                target_contract,
                ..
            } => {
                m.insert(
                    "variant".to_string(),
                    DocValue::Str("BoundCrossBridge".to_string()),
                );
                m.insert(
                    "gate_bits".to_string(),
                    DocValue::Str(format!("{:08x}", bridge.gate.to_bits())),
                );
                m.insert(
                    "u_sha256".to_string(),
                    DocValue::Str(tensor_f32_sha256(&bridge.u_mat)),
                );
                m.insert(
                    "v_sha256".to_string(),
                    DocValue::Str(tensor_f32_sha256(&bridge.v_mat)),
                );
                m.insert(
                    "bias_sha256".to_string(),
                    DocValue::Str(tensor_f32_sha256(&bridge.bias)),
                );
                m.insert(
                    "source_contract".to_string(),
                    DocValue::Str(source_contract.feature_contract_digest()),
                );
                m.insert(
                    "target_contract".to_string(),
                    DocValue::Str(target_contract.feature_contract_digest()),
                );
                m.insert(
                    "source_span_end".to_string(),
                    DocValue::Int(alignment.source_span.1 as i64),
                );
                m.insert(
                    "target_span_end".to_string(),
                    DocValue::Int(alignment.target_span.1 as i64),
                );
            }
        }
        canonical_doc_sha256(&DocValue::Table(m))
    }

    /// Materializes the immutable [`CompiledOperatorBinding`] snapshot for `node_id`.
    #[must_use]
    pub fn to_compiled_binding(&self, node_id: &str) -> CompiledOperatorBinding {
        CompiledOperatorBinding {
            node_id: node_id.to_string(),
            operator_id: self.operator_id().to_string(),
            kernel_kind: self.kernel_kind(),
            param_digest: self.param_digest().to_string(),
            payload_digest: self.canonical_payload_digest(),
            param_bytes: self.param_bytes(),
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
            Self::IdentityProbe { .. }
            | Self::BoundReadOnlyHead { .. }
            | Self::BoundGatedWriteback { .. }
            | Self::BoundCrossBridge { .. } => Ok(()),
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

/// Compiled hybrid execution plan carrying active outputs, coverage table, immutable operator
/// bindings, and dispatch schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridExecutionPlan {
    pub semantic_digest: String,
    pub plan_digest: String,
    pub binding_digest: String,
    pub effective_backend: String,
    pub active_outputs: Vec<String>,
    pub need_logits: bool,
    pub need_final_hidden: bool,
    pub skipped_lm_head: bool,
    pub coverage: LiveNodeCoverageTable,
    pub compiled_operator_bindings: BTreeMap<String, CompiledOperatorBinding>,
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
    pub param_bytes_read: u64,
    pub output_digest: String,
}

/// Result of one executed step in [`HybridCpuExecutor`].
#[derive(Clone, Debug, PartialEq)]
pub struct HybridStepResult {
    pub logits: Option<Vec<f32>>,
    pub final_hidden: Option<Vec<f32>>,
    pub named_outputs: BTreeMap<String, Vec<f32>>,
    pub lm_head_invocations: u64,
    pub total_param_bytes_read: u64,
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
            return Err(compose_err(
                ComposeErrorCode::PortSemantics,
                graph_digest,
                None,
                Some("active_outputs"),
                "at least one requested output",
                "[]",
                "specify at least one active output to compile an execution plan",
            ));
        }
        let mut active = Vec::with_capacity(req.len());
        for out_name in req {
            if !spec.outputs.contains_key(out_name) {
                return Err(compose_err(
                    ComposeErrorCode::ValueUnknown,
                    graph_digest,
                    None,
                    Some(out_name),
                    "output declared in GraphSpec.outputs",
                    format!("missing or disabled output `{out_name}`"),
                    "reconcile SetActiveOutputs with requested active outputs",
                ));
            }
            if out_name == "lm_logits" && !opts.need_logits {
                return Err(compose_err(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    None,
                    Some("lm_logits"),
                    "consistent CompileOptions.need_logits=true when lm_logits is requested",
                    "requested lm_logits with need_logits=false",
                    "align CompileOptions.need_logits with requested outputs",
                ));
            }
            if out_name == "epilogue.post_mix_norm" && !opts.need_final_hidden {
                return Err(compose_err(
                    ComposeErrorCode::PortSemantics,
                    graph_digest,
                    None,
                    Some("epilogue.post_mix_norm"),
                    "consistent CompileOptions.need_final_hidden=true when epilogue.post_mix_norm is requested",
                    "requested epilogue.post_mix_norm with need_final_hidden=false",
                    "align CompileOptions.need_final_hidden with requested outputs",
                ));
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

/// Returns whether `op` is a pure observer node allowed to pass activations through unchanged
/// while recording observation metadata without mutating the main stream.
#[must_use]
pub fn is_pure_observer_op(op: &str) -> bool {
    matches!(op, "TapObserver")
}

fn default_kernel_for_op(op: &str, lm_projection_pruned: bool) -> Option<ExecutionKernelKind> {
    match op {
        "Embedding" | "Embed" => Some(ExecutionKernelKind::CpuReferenceEmbedding),
        "TransformerLayer" | "Attention" | "SwiGluFfn" | "GdnRecurrent" | "Mamba2" | "RmsNorm"
        | "ResidualAdd" => Some(ExecutionKernelKind::CpuReferenceLayer),
        "LmHead" | "Head" => Some(ExecutionKernelKind::CpuLmHeadProjection),
        "FinalNormLmHead" => {
            if lm_projection_pruned {
                Some(ExecutionKernelKind::CpuReferenceFinalNorm)
            } else {
                Some(ExecutionKernelKind::CpuLmHeadProjection)
            }
        }
        "HybridBackbone" | "OpaqueNativeRegion" => Some(ExecutionKernelKind::NativeFusedRegion),
        "TapObserver" => Some(ExecutionKernelKind::CpuTapObserver),
        // Unimplemented / unbound compute ops (MatMul, MoeLayer, LatentMoeLayer, LowRankBridge,
        // CrossModelBridge, ReadOnlyHead, ActionHead, WritebackGate, ZeroInitGatedWriteback, etc.)
        // MUST fail closed rather than silently passing inputs through unchanged.
        _ => None,
    }
}

fn coverage_entry_to_doc(entry: &NodeCoverageEntry) -> DocValue {
    let binding_doc = match &entry.binding {
        NodeExecutionBinding::EditedOperator {
            operator_id,
            kernel_kind,
            param_digests,
            payload_digest,
        } => doc_table([
            ("kind", DocValue::Str("EditedOperator".to_string())),
            ("operator_id", DocValue::Str(operator_id.clone())),
            ("kernel_kind", DocValue::Str(format!("{kernel_kind:?}"))),
            (
                "param_digests",
                DocValue::Array(param_digests.iter().cloned().map(DocValue::Str).collect()),
            ),
            ("payload_digest", DocValue::Str(payload_digest.clone())),
        ]),
        NodeExecutionBinding::NativeRegion {
            region_id,
            backend,
            kernel_kind,
            param_digests,
        } => doc_table([
            ("kind", DocValue::Str("NativeRegion".to_string())),
            ("region_id", DocValue::Str(region_id.clone())),
            ("backend", DocValue::Str(backend.clone())),
            ("kernel_kind", DocValue::Str(format!("{kernel_kind:?}"))),
            (
                "param_digests",
                DocValue::Array(param_digests.iter().cloned().map(DocValue::Str).collect()),
            ),
        ]),
    };
    doc_table([
        ("node_id", DocValue::Str(entry.node_id.clone())),
        ("op", DocValue::Str(entry.op.clone())),
        ("op_version", DocValue::Int(i64::from(entry.op_version))),
        (
            "physical_layer",
            entry
                .physical_layer
                .map_or(DocValue::Null, |l| DocValue::Int(l as i64)),
        ),
        (
            "lm_projection_pruned",
            DocValue::Bool(entry.lm_projection_pruned),
        ),
        ("binding", binding_doc),
    ])
}

fn compute_binding_digest(
    coverage: &LiveNodeCoverageTable,
    compiled_bindings: &BTreeMap<String, CompiledOperatorBinding>,
) -> String {
    canonical_doc_sha256(&doc_table([
        ("codec", DocValue::Str("tv-hybrid-bindings/v2".to_string())),
        (
            "live_entries",
            DocValue::Array(
                coverage
                    .live_entries
                    .iter()
                    .map(coverage_entry_to_doc)
                    .collect(),
            ),
        ),
        (
            "compiled_operator_bindings",
            DocValue::Table(
                compiled_bindings
                    .iter()
                    .map(|(k, v)| (k.clone(), v.to_doc()))
                    .collect(),
            ),
        ),
    ]))
}

#[allow(clippy::too_many_arguments)]
fn compute_plan_digest(
    semantic_digest: &str,
    effective_backend: &str,
    active_outputs: &[String],
    need_logits: bool,
    need_final_hidden: bool,
    skipped_lm_head: bool,
    coverage: &LiveNodeCoverageTable,
    binding_digest: &str,
    edited_node_ids: &BTreeSet<String>,
    baseline_graph_digest: Option<&str>,
) -> String {
    let pruned_doc = DocValue::Array(
        coverage
            .pruned_nodes
            .iter()
            .map(|p| {
                doc_table([
                    ("node_id", DocValue::Str(p.node_id.clone())),
                    ("op", DocValue::Str(p.op.clone())),
                    ("reason", DocValue::Str(p.reason.clone())),
                ])
            })
            .collect(),
    );
    canonical_doc_sha256(&doc_table([
        ("codec", DocValue::Str("tv-hybrid-plan/v2".to_string())),
        (
            "semantic_digest",
            DocValue::Str(semantic_digest.to_string()),
        ),
        (
            "effective_backend",
            DocValue::Str(effective_backend.to_string()),
        ),
        (
            "active_outputs",
            DocValue::Array(active_outputs.iter().cloned().map(DocValue::Str).collect()),
        ),
        ("need_logits", DocValue::Bool(need_logits)),
        ("need_final_hidden", DocValue::Bool(need_final_hidden)),
        ("skipped_lm_head", DocValue::Bool(skipped_lm_head)),
        (
            "total_graph_nodes",
            DocValue::Int(coverage.total_graph_nodes as i64),
        ),
        ("pruned_nodes", pruned_doc),
        ("binding_digest", DocValue::Str(binding_digest.to_string())),
        (
            "edited_node_ids",
            DocValue::Array(edited_node_ids.iter().cloned().map(DocValue::Str).collect()),
        ),
        (
            "baseline_graph_digest",
            baseline_graph_digest.map_or(DocValue::Null, |d| DocValue::Str(d.to_string())),
        ),
    ]))
}

fn f32_slice_bytes(slice: &[f32]) -> u64 {
    std::mem::size_of_val(slice) as u64
}

fn gqa_attn_param_bytes(model: &HybridSecurityModel, layer_idx: usize) -> u64 {
    let (n1, attn, _, _) = &model.gqa_blocks[layer_idx];
    f32_slice_bytes(&n1.weight)
        + f32_slice_bytes(&attn.q_proj.weight)
        + f32_slice_bytes(&attn.k_proj.weight)
        + f32_slice_bytes(&attn.v_proj.weight)
        + f32_slice_bytes(&attn.o_proj.weight)
        + attn.q_bias.as_deref().map_or(0, f32_slice_bytes)
        + attn.k_bias.as_deref().map_or(0, f32_slice_bytes)
        + attn.v_bias.as_deref().map_or(0, f32_slice_bytes)
        + attn.q_norm_weight.as_deref().map_or(0, f32_slice_bytes)
        + attn.k_norm_weight.as_deref().map_or(0, f32_slice_bytes)
}

fn gqa_ffn_param_bytes(model: &HybridSecurityModel, layer_idx: usize) -> u64 {
    let (_, _, n2, ffn) = &model.gqa_blocks[layer_idx];
    f32_slice_bytes(&n2.weight)
        + f32_slice_bytes(&ffn.gate_proj.weight)
        + f32_slice_bytes(&ffn.up_proj.weight)
        + f32_slice_bytes(&ffn.down_proj.weight)
}

fn rec_mixer_param_bytes(model: &HybridSecurityModel, r_idx: usize) -> u64 {
    let (n1, rec, _, _) = &model.recurrent_blocks[r_idx];
    f32_slice_bytes(&n1.weight)
        + f32_slice_bytes(&rec.in_proj_weight)
        + f32_slice_bytes(&rec.out_proj_weight)
        + f32_slice_bytes(&rec.decay)
}

fn rec_ffn_param_bytes(model: &HybridSecurityModel, r_idx: usize) -> u64 {
    let (_, _, n2, ffn) = &model.recurrent_blocks[r_idx];
    f32_slice_bytes(&n2.weight)
        + f32_slice_bytes(&ffn.gate_proj.weight)
        + f32_slice_bytes(&ffn.up_proj.weight)
        + f32_slice_bytes(&ffn.down_proj.weight)
}

fn resolve_activation_input<'a>(
    input_name: &str,
    embedded_tokens: &'a [f32],
    value_tensors: &'a BTreeMap<String, Vec<f32>>,
    graph_digest: &str,
    node_id: &str,
) -> CoreResult<&'a [f32]> {
    if input_name == "token_ids" {
        Ok(embedded_tokens)
    } else if let Some(t) = value_tensors.get(input_name) {
        Ok(t.as_slice())
    } else {
        Err(compose_err(
            ComposeErrorCode::ValueUnknown,
            graph_digest,
            Some(node_id),
            Some(input_name),
            "materialized upstream SSA tensor",
            format!("missing runtime input tensor `{input_name}`"),
            "ensure every live node input is produced by an executed upstream node",
        ))
    }
}

fn resolve_first_input<'a>(
    node: &NodeSpec,
    embedded_tokens: &'a [f32],
    value_tensors: &'a BTreeMap<String, Vec<f32>>,
    graph_digest: &str,
    node_id: &str,
) -> CoreResult<&'a [f32]> {
    let first_in = node.inputs.first().ok_or(CoreError::InvalidLayout(
        "operator requires at least 1 input",
    ))?;
    resolve_activation_input(
        first_in,
        embedded_tokens,
        value_tensors,
        graph_digest,
        node_id,
    )
}

impl HybridExecutionPlan {
    /// Compiles a verified graph into a [`HybridExecutionPlan`] with complete
    /// [`LiveNodeCoverageTable`] enforcement, immutable operator bindings, and backward pruning.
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
            return Err(compose_err(
                ComposeErrorCode::PortSemantics,
                digest,
                None,
                Some("active_outputs"),
                "at least one live active output",
                "0 active outputs",
                "enable at least one output such as lm_logits or epilogue.post_mix_norm",
            ));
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

        // Validate every supplied operator override upfront and reject unknown/pruned bindings.
        for (target_id, ov) in &bindings.edited_operators {
            ov.validate()?;
            if !node_by_id.contains_key(target_id.as_str()) {
                return Err(compose_err(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    Some(target_id),
                    Some("edited_operators"),
                    "existing node stable_id for operator override",
                    format!("unknown node `{target_id}`"),
                    "bind operator overrides only to declared graph nodes",
                ));
            }
            if !live_ids.contains(target_id) {
                return Err(compose_err(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(target_id),
                    Some("edited_operator_live"),
                    "live reachable node for bound operator override",
                    format!("bound operator override on `{target_id}` was pruned"),
                    "wire edited node into an active output path before compiling",
                ));
            }
        }

        // Verify every active output is actually produced by a live node (or is a graph input).
        let mut live_produced_values: BTreeSet<&str> =
            spec.inputs.keys().map(String::as_str).collect();
        for nid in &live_ids {
            if let Some(node) = node_by_id.get(nid.as_str()) {
                for out in &node.outputs {
                    live_produced_values.insert(out.as_str());
                }
            }
        }
        for req_out in &active_outputs {
            if !live_produced_values.contains(req_out.as_str()) {
                return Err(compose_err(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    None,
                    Some(req_out),
                    "live producer for requested output",
                    format!("requested output `{req_out}` skipped or unproduced"),
                    "ensure every requested output is produced by an active live node",
                ));
            }
        }

        // 3. Build complete LiveNodeCoverageTable — reject unregistered, unimplemented, or
        //    uncovered compute nodes fail-closed!
        let mut live_entries = Vec::with_capacity(live_ids.len());
        let mut compiled_operator_bindings = BTreeMap::new();
        let skipped_lm_head = !need_logits;
        for nid in verified.topological_order() {
            if !live_ids.contains(nid) {
                continue;
            }
            let node = node_by_id.get(nid.as_str()).ok_or_else(|| {
                compose_err(
                    ComposeErrorCode::ValueUnknown,
                    digest,
                    Some(nid),
                    None,
                    "existing node",
                    nid,
                    "node missing from GraphSpec",
                )
            })?;
            if registry.lookup(&node.op, node.op_version).is_none() {
                let op_tag = format!("{}@v{}", node.op, node.op_version);
                return Err(compose_err(
                    ComposeErrorCode::PortSemantics,
                    digest,
                    Some(&node.stable_id),
                    Some(&op_tag),
                    "registered operator in OpRegistry",
                    format!("unregistered operator `{op_tag}`"),
                    "register operator implementation before compiling hybrid plan",
                ));
            }
            if node.op == "ResidualAdd" && node.inputs.len() < 2 {
                return Err(compose_err(
                    ComposeErrorCode::PortSemantics,
                    digest,
                    Some(&node.stable_id),
                    Some("inputs"),
                    ">= 2 inputs for ResidualAdd",
                    format!("{} input(s)", node.inputs.len()),
                    "provide at least two input SSA values to ResidualAdd",
                ));
            }
            if is_pure_observer_op(&node.op) && node.inputs.is_empty() {
                return Err(compose_err(
                    ComposeErrorCode::PortSemantics,
                    digest,
                    Some(&node.stable_id),
                    Some("inputs"),
                    ">= 1 input value to observe",
                    "0 inputs",
                    "wire TapObserver to an existing SSA value",
                ));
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
            let lm_projection_pruned = skipped_lm_head
                && matches!(
                    node.op.as_str(),
                    "FinalNormLmHead" | "HybridBackbone" | "OpaqueNativeRegion"
                );
            let native_kernel = default_kernel_for_op(&node.op, lm_projection_pruned);

            let binding = if let Some(ov) = bindings.edited_operators.get(&node.stable_id) {
                if native_kernel.is_none() && !ov.implements_compose_op(&node.op) {
                    return Err(compose_err(
                        ComposeErrorCode::BackendCap,
                        digest,
                        Some(&node.stable_id),
                        Some(&node.op),
                        "executable compute kernel beneath operator override",
                        format!("unimplemented compute op `{}` cannot use overlay", node.op),
                        "implement or bind a real compute kernel for this operator",
                    ));
                }
                if is_pure_observer_op(&node.op) && ov.is_mutating() {
                    return Err(compose_err(
                        ComposeErrorCode::PortSemantics,
                        digest,
                        Some(&node.stable_id),
                        Some("TapObserver"),
                        "read-only observer without mutating perturbation",
                        format!("mutating override `{}` on TapObserver", ov.operator_id()),
                        "pure observer nodes must not mutate the main activation stream",
                    ));
                }
                if matches!(ov, NodeOperatorOverride::BoundCrossBridge { .. }) {
                    if !matches!(
                        opts.backend_selection.target,
                        BackendTarget::Cpu | BackendTarget::Auto
                    ) {
                        return Err(compose_err(
                            ComposeErrorCode::BackendCap,
                            digest,
                            Some(&node.stable_id),
                            Some(&node.op),
                            "BackendTarget::Cpu",
                            format!("{:?}", opts.backend_selection.target),
                            "CrossModelBridge v1 supports explicit two-input CPU execution only; GPU plan rejected",
                        ));
                    }
                    if node.inputs.len() != 2 {
                        return Err(compose_err(
                            ComposeErrorCode::PortSemantics,
                            digest,
                            Some(&node.stable_id),
                            Some("inputs"),
                            "2 real SSA input edges [target_site, source_site]",
                            format!("{} input(s)", node.inputs.len()),
                            "wire both target_site and source_site into CrossModelBridge inputs",
                        ));
                    }
                }
                let compiled = ov.to_compiled_binding(&node.stable_id);
                param_digests.push(compiled.param_digest.clone());
                let payload_digest = compiled.payload_digest.clone();
                compiled_operator_bindings.insert(node.stable_id.clone(), compiled);
                NodeExecutionBinding::EditedOperator {
                    operator_id: ov.operator_id().to_string(),
                    kernel_kind: ov.kernel_kind(),
                    param_digests,
                    payload_digest,
                }
            } else if bindings.edited_node_ids.contains(&node.stable_id) {
                return Err(compose_err(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(&node.stable_id),
                    Some("edited_operator_binding"),
                    "executed edited operator binding for modified node",
                    "digest-only unexecuted edit (no operator binding)",
                    "bind a concrete edited operator implementation or split the native region",
                ));
            } else if bindings.bound_native_regions.contains(&node.region_id) {
                let kernel_kind = native_kernel.ok_or_else(|| {
                    compose_err(
                        ComposeErrorCode::BackendCap,
                        digest,
                        Some(&node.stable_id),
                        Some(&node.op),
                        "supported native or CPU kernel binding",
                        format!("unimplemented compute op `{}`", node.op),
                        "provide a real executable compute implementation for this operator",
                    )
                })?;
                NodeExecutionBinding::NativeRegion {
                    region_id: node.region_id.clone(),
                    backend: "cpu".to_string(),
                    kernel_kind,
                    param_digests,
                }
            } else {
                return Err(compose_err(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(&node.stable_id),
                    Some(&node.region_id),
                    "live node bound to either edited operator or native region",
                    format!(
                        "uncovered live node `{}` in unbound region `{}`",
                        node.stable_id, node.region_id
                    ),
                    "bind the containing native region or supply an edited operator implementation",
                ));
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

        // 4. Reject digest-only or pruned unexecuted edits.
        for edited_id in &bindings.edited_node_ids {
            if !live_ids.contains(edited_id) {
                return Err(compose_err(
                    ComposeErrorCode::BackendCap,
                    digest,
                    Some(edited_id),
                    Some("edited_node_live"),
                    "edited node reachable and executed in live coverage table",
                    format!("edited node `{edited_id}` was pruned and would never execute"),
                    "wire edited node into an active output path before running experiment",
                ));
            }
        }
        if let Some(ref base_digest) = bindings.baseline_graph_digest {
            if base_digest != digest
                && bindings.edited_operators.is_empty()
                && bindings.edited_node_ids.is_empty()
            {
                return Err(compose_err(
                    ComposeErrorCode::BackendCap,
                    digest,
                    None,
                    Some("edit_execution_proof"),
                    "at least one bound edited operator matching graph digest change",
                    format!(
                        "graph digest changed from {base_digest} to {digest} with 0 bound edits"
                    ),
                    "bind edited nodes to executable operators rather than digest-only mutations",
                ));
            }
        }

        let coverage = LiveNodeCoverageTable {
            total_graph_nodes: spec.nodes.len(),
            live_entries,
            pruned_nodes,
            active_outputs: active_outputs.clone(),
            lm_head_pruned: skipped_lm_head,
        };
        let effective_backend = "cpu".to_string();
        let binding_digest = compute_binding_digest(&coverage, &compiled_operator_bindings);
        let plan_digest = compute_plan_digest(
            digest,
            &effective_backend,
            &active_outputs,
            need_logits,
            need_final_hidden,
            skipped_lm_head,
            &coverage,
            &binding_digest,
            &bindings.edited_node_ids,
            bindings.baseline_graph_digest.as_deref(),
        );

        Ok(Self {
            semantic_digest: digest.to_string(),
            plan_digest,
            binding_digest,
            effective_backend,
            active_outputs,
            need_logits,
            need_final_hidden,
            skipped_lm_head,
            coverage,
            compiled_operator_bindings,
            edited_node_ids: bindings.edited_node_ids.clone(),
            baseline_graph_digest: bindings.baseline_graph_digest.clone(),
        })
    }

    /// Re-verifies internal plan digest and immutable operator binding consistency before execution.
    pub fn verify_integrity(&self) -> CoreResult<()> {
        let d = &self.semantic_digest;
        if self.active_outputs.is_empty() || !self.coverage.is_complete() {
            return Err(compose_err(
                ComposeErrorCode::PortSemantics,
                d,
                None,
                Some("plan_integrity"),
                "complete coverage table with >= 1 active output",
                format!(
                    "active_outputs={} complete={}",
                    self.active_outputs.len(),
                    self.coverage.is_complete()
                ),
                "compile HybridExecutionPlan via HybridExecutionPlan::compile",
            ));
        }
        let exp_bind = compute_binding_digest(&self.coverage, &self.compiled_operator_bindings);
        if exp_bind != self.binding_digest {
            return Err(compose_err(
                ComposeErrorCode::WeightDigest,
                d,
                None,
                Some("binding_digest"),
                exp_bind,
                &self.binding_digest,
                "compiled HybridExecutionPlan bindings were mutated or corrupted",
            ));
        }
        let exp_plan = compute_plan_digest(
            d,
            &self.effective_backend,
            &self.active_outputs,
            self.need_logits,
            self.need_final_hidden,
            self.skipped_lm_head,
            &self.coverage,
            &self.binding_digest,
            &self.edited_node_ids,
            self.baseline_graph_digest.as_deref(),
        );
        if exp_plan != self.plan_digest {
            return Err(compose_err(
                ComposeErrorCode::WeightDigest,
                d,
                None,
                Some("plan_digest"),
                exp_plan,
                &self.plan_digest,
                "compiled HybridExecutionPlan plan_digest does not match plan contents",
            ));
        }
        let mut seen_edited = 0_usize;
        for entry in &self.coverage.live_entries {
            if let NodeExecutionBinding::EditedOperator {
                operator_id,
                kernel_kind,
                payload_digest,
                ..
            } = &entry.binding
            {
                seen_edited += 1;
                let Some(compiled) = self.compiled_operator_bindings.get(&entry.node_id) else {
                    return Err(compose_err(
                        ComposeErrorCode::WeightDigest,
                        d,
                        Some(&entry.node_id),
                        Some("compiled_operator_bindings"),
                        payload_digest,
                        "missing compiled binding record",
                        "do not mutate HybridExecutionPlan after compilation",
                    ));
                };
                if compiled.operator_id != *operator_id
                    || compiled.kernel_kind != *kernel_kind
                    || compiled.payload_digest != *payload_digest
                {
                    return Err(compose_err(
                        ComposeErrorCode::WeightDigest,
                        d,
                        Some(&entry.node_id),
                        Some("compiled_operator_bindings"),
                        &compiled.payload_digest,
                        payload_digest,
                        "coverage binding disagrees with compiled operator binding",
                    ));
                }
            }
        }
        if seen_edited != self.compiled_operator_bindings.len() {
            return Err(compose_err(
                ComposeErrorCode::WeightDigest,
                d,
                None,
                Some("compiled_operator_bindings"),
                seen_edited.to_string(),
                self.compiled_operator_bindings.len().to_string(),
                "compiled operator binding count must equal coverage EditedOperator entries",
            ));
        }
        Ok(())
    }
}

#[path = "hybrid_exec_cpu.rs"]
mod hybrid_exec_cpu;
pub use hybrid_exec_cpu::{HybridCpuExecutor, find_first_divergence};

#[cfg(test)]
#[path = "hybrid_exec_tests.rs"]
mod tests;
