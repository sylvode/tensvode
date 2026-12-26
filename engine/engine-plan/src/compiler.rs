//! Deterministic 9-stage `tv-compose/v1` graph verifier, inference/training compiler,
//! support/rejection matrix enforcement (`§7.5`), and runtime bundle verifier (`C08`, `C19`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::compiler_matrix::{
    dtype_byte_width, enforce_backend_matrix, enforce_family_capability, resolve_backend,
    validate_observer_site, value_exists_in_graph,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_model_core::site_budget::{
    AvailableSiteDescriptor, TapBudgetLimits, TapBudgetPlan, TapBudgetPlanner,
};
use tensvode_model_ir::{
    BackendSelection, ComposeApprovalManifest, ComposeFamilyId, ComposeOverlayBundle,
    DEFAULT_CONTEXT_BASELINE_1M, DimExpr, EnvSnapshot, ExecutionPlan, GraphSpec, NativeRegionPlan,
    NodeSpec, NormStage, PatchOp, PatchSet, PlanReceipt, PortSpec, PosEncodingSpec, RegionKind,
    SemanticTag, TV_COMPOSE_SCHEMA_V1, TrainingPlan, TrainingTier, VerifiedGraph, WeightProvenance,
    sha256_hex,
};

/// Options passed to [`compile_inference`] controlling backend availability and tap ceilings.
#[derive(Clone, Debug)]
pub struct CompileOptions {
    pub env_snapshot: EnvSnapshot,
    pub backend_selection: BackendSelection,
    pub available_backends: Vec<String>,
    pub max_total_tap_bytes: usize,
    pub need_final_hidden: bool,
    pub need_logits: bool,
    pub requested_loop_passes: Option<usize>,
    pub overlay_sha256: Option<String>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            env_snapshot: EnvSnapshot::capture_from_process(),
            backend_selection: BackendSelection::default(),
            available_backends: vec!["cpu".to_string()],
            max_total_tap_bytes: 16 * 1024 * 1024,
            need_final_hidden: true,
            need_logits: true,
            requested_loop_passes: None,
            overlay_sha256: None,
        }
    }
}

/// Atomically pre-checks and applies a [`PatchSet`] onto a private clone of `base` (`F09`).
/// If any edit fails validation, `base` is untouched and a structured `ComposeErrorCode` is returned.
pub fn apply_patch_set(base: &GraphSpec, patches: &PatchSet) -> CoreResult<GraphSpec> {
    let base_digest = base.semantic_digest();
    if patches.schema != TV_COMPOSE_SCHEMA_V1 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &base_digest,
            None,
            Some("patch.schema".to_string()),
            TV_COMPOSE_SCHEMA_V1,
            &patches.schema,
            "set patch manifest schema to \"tv-compose/v1\"",
        )));
    }
    let mut cloned = base.clone();

    for op in &patches.ops {
        enforce_family_capability(&cloned.family, op, &base_digest)?;
        match op {
            PatchOp::AttachObserver(obs) => {
                validate_observer_site(&cloned, obs, &base_digest)?;
                cloned.observers.push(obs.clone());
            }
            PatchOp::AttachReadOnlyHead {
                head_id,
                source_value,
                output_name,
                output_port,
                head_bundle_sha256,
            } => {
                if !value_exists_in_graph(&cloned, source_value) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &base_digest,
                        Some(head_id.clone()),
                        Some(source_value.clone()),
                        "declared graph value",
                        source_value,
                        "attach read-only head to an existing value or stable site output",
                    )));
                }
                let mut attrs = BTreeMap::new();
                attrs.insert("head_bundle_sha256".to_string(), head_bundle_sha256.clone());
                let mut out_ports = BTreeMap::new();
                out_ports.insert(output_name.clone(), output_port.clone());
                cloned.nodes.push(NodeSpec {
                    stable_id: head_id.clone(),
                    op: "ReadOnlyHead".to_string(),
                    op_version: 1,
                    region_id: "epilogue".to_string(),
                    physical_layer: None,
                    attrs,
                    inputs: vec![source_value.clone()],
                    outputs: vec![output_name.clone()],
                    output_ports: out_ports,
                    input_ports: BTreeMap::new(),
                    params: vec![format!("head_param:{head_id}")],
                    effects: vec!["read_only".to_string()],
                });
                cloned
                    .outputs
                    .insert(output_name.clone(), output_port.clone());
            }
            PatchOp::ReplaceNode {
                target_node_id,
                replacement,
            } => {
                let Some(pos) = cloned
                    .nodes
                    .iter()
                    .position(|n| n.stable_id == *target_node_id)
                else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &base_digest,
                        Some(target_node_id.clone()),
                        None,
                        "existing node stable_id",
                        target_node_id,
                        "reference a valid stable_id from `tv compose inspect`",
                    )));
                };
                cloned.nodes[pos] = replacement.clone();
            }
            PatchOp::InsertStatelessBypass {
                after_node_id,
                bypass_node,
            } => {
                let Some(pos) = cloned
                    .nodes
                    .iter()
                    .position(|n| n.stable_id == *after_node_id)
                else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &base_digest,
                        Some(after_node_id.clone()),
                        None,
                        "existing node stable_id",
                        after_node_id,
                        "reference an existing anchor node for stateless bypass insertion",
                    )));
                };
                cloned.nodes.insert(pos + 1, bypass_node.clone());
            }
            PatchOp::InsertZeroInitGatedWriteback {
                writeback_id,
                target_site,
                source_value,
                gate_param_id,
                initial_gate_zero,
            } => {
                if !value_exists_in_graph(&cloned, source_value) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &base_digest,
                        Some(writeback_id.clone()),
                        Some(source_value.clone()),
                        "existing source activation",
                        source_value,
                        "bind zero-init gated writeback to a declared activation value",
                    )));
                }
                let mut attrs = BTreeMap::new();
                attrs.insert("target_site".to_string(), target_site.clone());
                attrs.insert(
                    "initial_gate_zero".to_string(),
                    initial_gate_zero.to_string(),
                );
                let out_name = format!("{writeback_id}.out");
                let port = PortSpec {
                    dtype: DType::FP32,
                    shape: vec![DimExpr::Static(cloned.hidden_dim)],
                    layout: "row_major".to_string(),
                    device: "host_or_native".to_string(),
                    semantic_tag: SemanticTag::ResidualStream,
                    pos_encoding: PosEncodingSpec::None,
                    norm_stage: NormStage::Unnormalized,
                    quant_scale: None,
                };
                let mut out_ports = BTreeMap::new();
                out_ports.insert(out_name.clone(), port);
                cloned.nodes.push(NodeSpec {
                    stable_id: writeback_id.clone(),
                    op: "ZeroInitGatedWriteback".to_string(),
                    op_version: 1,
                    region_id: "writeback".to_string(),
                    physical_layer: None,
                    attrs,
                    inputs: vec![source_value.clone()],
                    outputs: vec![out_name],
                    output_ports: out_ports,
                    input_ports: BTreeMap::new(),
                    params: vec![gate_param_id.clone()],
                    effects: vec!["gated_writeback".to_string()],
                });
            }
            PatchOp::SetLoopPasses { region_id, passes } => {
                let Some(reg) = cloned
                    .regions
                    .iter_mut()
                    .find(|r| r.region_id == *region_id)
                else {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &base_digest,
                        Some(region_id.clone()),
                        None,
                        "existing Repeat region_id",
                        region_id,
                        "target a declared Repeat region from `tv compose inspect`",
                    )));
                };
                match &mut reg.kind {
                    RegionKind::Repeat {
                        min_passes,
                        max_passes,
                        default_passes,
                        allowed_passes,
                        varying,
                    } => {
                        if *passes == 0
                            || (!*varying && *passes != *default_passes)
                            || *passes < *min_passes
                            || *passes > *max_passes
                            || (!allowed_passes.is_empty() && !allowed_passes.contains(passes))
                        {
                            return Err(CoreError::compose(ComposeDiagnostic::new(
                                ComposeErrorCode::DepthUnsupported,
                                &base_digest,
                                Some(region_id.clone()),
                                Some("passes".to_string()),
                                if *varying {
                                    format!(
                                        "one of {allowed_passes:?} in [{min_passes}, {max_passes}]"
                                    )
                                } else {
                                    format!("fixed depth {default_passes}")
                                },
                                passes.to_string(),
                                "choose a permitted loop depth or use a varying-depth model",
                            )));
                        }
                        *default_passes = *passes;
                    }
                    _ => {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::DepthUnsupported,
                            &base_digest,
                            Some(region_id.clone()),
                            None,
                            "Repeat region",
                            format!("{:?}", reg.kind),
                            "loop depth can only be configured on a Repeat region",
                        )));
                    }
                }
            }
            PatchOp::SetActiveOutputs {
                outputs,
                need_final_hidden,
                need_logits,
            } => {
                if !*need_logits && outputs.iter().any(|o| o == "lm_logits") {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        &base_digest,
                        None,
                        Some("lm_logits".to_string()),
                        "consistent need_logits=true when lm_logits is listed in outputs",
                        "outputs contains lm_logits while need_logits=false",
                        "remove lm_logits from outputs or set need_logits=true",
                    )));
                }
                if !*need_final_hidden && outputs.iter().any(|o| o == "epilogue.post_mix_norm") {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        &base_digest,
                        None,
                        Some("epilogue.post_mix_norm".to_string()),
                        "consistent need_final_hidden=true when epilogue.post_mix_norm is listed",
                        "outputs contains epilogue.post_mix_norm while need_final_hidden=false",
                        "remove epilogue.post_mix_norm from outputs or set need_final_hidden=true",
                    )));
                }
                for out_name in outputs {
                    if !cloned.outputs.contains_key(out_name)
                        && !value_exists_in_graph(&cloned, out_name)
                    {
                        return Err(CoreError::compose(ComposeDiagnostic::new(
                            ComposeErrorCode::ValueUnknown,
                            &base_digest,
                            None,
                            Some(out_name.clone()),
                            "declared graph output or node value",
                            out_name,
                            "select active outputs declared in GraphSpec",
                        )));
                    }
                }
                if !*need_logits {
                    cloned.outputs.remove("lm_logits");
                }
                if !*need_final_hidden {
                    cloned.outputs.remove("epilogue.post_mix_norm");
                }
                if *need_final_hidden && !cloned.outputs.contains_key("epilogue.post_mix_norm") {
                    cloned.outputs.insert(
                        "epilogue.post_mix_norm".to_string(),
                        PortSpec {
                            dtype: DType::FP32,
                            shape: vec![DimExpr::Static(cloned.hidden_dim)],
                            layout: "row_major".to_string(),
                            device: "host_or_native".to_string(),
                            semantic_tag: SemanticTag::Hidden,
                            pos_encoding: PosEncodingSpec::None,
                            norm_stage: NormStage::PostMixNorm,
                            quant_scale: None,
                        },
                    );
                }
            }
            PatchOp::AttachCrossBridge {
                bridge_id,
                source_model_sha256,
                source_site,
                target_site,
                rank,
                trainable,
            } => {
                if *rank == 0 {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::PortSemantics,
                        &base_digest,
                        Some(bridge_id.clone()),
                        Some("rank".to_string()),
                        ">= 1",
                        "0",
                        "specify positive low-rank dimension for cross bridge",
                    )));
                }
                if !value_exists_in_graph(&cloned, target_site) {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::ValueUnknown,
                        &base_digest,
                        Some(bridge_id.clone()),
                        Some(target_site.clone()),
                        "declared target_site value in target graph",
                        target_site,
                        "attach cross bridge target_site to an existing SSA value in target graph",
                    )));
                }
                // D06 / F09: Register external `source_site` as an explicit graph input port when
                // it comes from an external source model (e.g. JAM) rather than an internal node,
                // so BOTH `target_site` and `source_site` are real SSA input edges!
                if !value_exists_in_graph(&cloned, source_site) {
                    cloned.inputs.insert(
                        source_site.clone(),
                        PortSpec {
                            dtype: DType::FP32,
                            shape: vec![DimExpr::Symbolic {
                                symbol: "D_src".to_string(),
                                min: 1,
                                max: Some(65_536),
                            }],
                            layout: "row_major".to_string(),
                            device: "host_or_native".to_string(),
                            semantic_tag: SemanticTag::Hidden,
                            pos_encoding: PosEncodingSpec::None,
                            norm_stage: NormStage::Unnormalized,
                            quant_scale: None,
                        },
                    );
                }
                let mut attrs = BTreeMap::new();
                attrs.insert(
                    "source_model_sha256".to_string(),
                    source_model_sha256.clone(),
                );
                attrs.insert("source_site".to_string(), source_site.clone());
                attrs.insert("target_site".to_string(), target_site.clone());
                attrs.insert("rank".to_string(), rank.to_string());
                attrs.insert("trainable".to_string(), trainable.to_string());
                let out_val = format!("{bridge_id}.projected");
                let mut out_ports = BTreeMap::new();
                out_ports.insert(
                    out_val.clone(),
                    PortSpec {
                        dtype: DType::FP32,
                        shape: vec![DimExpr::Static(cloned.hidden_dim)],
                        layout: "row_major".to_string(),
                        device: "host_or_native".to_string(),
                        semantic_tag: SemanticTag::Hidden,
                        pos_encoding: PosEncodingSpec::None,
                        norm_stage: NormStage::PostNorm,
                        quant_scale: None,
                    },
                );
                cloned.nodes.push(NodeSpec {
                    stable_id: bridge_id.clone(),
                    op: "CrossModelBridge".to_string(),
                    op_version: 1,
                    region_id: "bridge".to_string(),
                    physical_layer: None,
                    attrs,
                    inputs: vec![target_site.clone(), source_site.clone()],
                    outputs: vec![out_val],
                    output_ports: out_ports,
                    input_ports: BTreeMap::new(),
                    params: vec![
                        format!("bridge_u:{bridge_id}"),
                        format!("bridge_v:{bridge_id}"),
                    ],
                    effects: vec!["cross_bridge".to_string()],
                });
            }
        }
    }

    Ok(cloned)
}

/// Verifies a [`GraphSpec`] across all structural, topological, port, weight, state, and depth
/// invariants, returning the unique [`VerifiedGraph`] witness token.
pub fn verify_graph(spec: &GraphSpec) -> CoreResult<VerifiedGraph> {
    let digest = spec.semantic_digest();
    if spec.schema != TV_COMPOSE_SCHEMA_V1 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::PortSemantics,
            &digest,
            None,
            Some("schema".to_string()),
            TV_COMPOSE_SCHEMA_V1,
            &spec.schema,
            "use schema \"tv-compose/v1\"",
        )));
    }

    // Family-level recomposition support gate (§7.5)
    if matches!(
        spec.family,
        ComposeFamilyId::DenseGgufDirect
            | ComposeFamilyId::DeepSeekMla
            | ComposeFamilyId::ModernBert
            | ComposeFamilyId::Generic(_)
            | ComposeFamilyId::ExternalOpaque(_)
    ) {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::FamilyUnsupported,
            &digest,
            None,
            Some("family".to_string()),
            "supported composition family (MicroSecHybrid, DenseHf, Inkling2Fixed/VarLoop, Qwen4)",
            spec.family.as_str(),
            "inspect is available, but recomposition is fail-closed for unsupported families in v0.3",
        )));
    }

    // 1. Unique node IDs, producer lookup, rooted SSA cycle detection
    let mut node_by_id: BTreeMap<&str, usize> = BTreeMap::new();
    let mut value_producer: BTreeMap<&str, usize> = BTreeMap::new();
    let mut value_port: BTreeMap<&str, &PortSpec> = BTreeMap::new();

    for (inp_name, port) in &spec.inputs {
        value_port.insert(inp_name.as_str(), port);
    }

    for (idx, node) in spec.nodes.iter().enumerate() {
        if node_by_id.insert(node.stable_id.as_str(), idx).is_some() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::GraphCycle,
                &digest,
                Some(node.stable_id.clone()),
                None,
                "unique node stable_id",
                &node.stable_id,
                "assign distinct stable_id values to every graph node",
            )));
        }
        for out in &node.outputs {
            if node.inputs.contains(out) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(out.clone()),
                    "acyclic node",
                    format!("self-loop on {out}"),
                    "remove self-loop or wrap recurrence in a Repeat region",
                )));
            }
            if value_producer.insert(out.as_str(), idx).is_some() {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::GraphCycle,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(out.clone()),
                    "single SSA producer",
                    format!("duplicate producer for {out}"),
                    "rename outputs to satisfy SSA single-assignment",
                )));
            }
            if let Some(p) = node.output_ports.get(out) {
                value_port.insert(out.as_str(), p);
            }
        }
    }

    // Check every input value is declared and check port semantics
    let n = spec.nodes.len();
    let mut indegree = vec![0_usize; n];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (dst, node) in spec.nodes.iter().enumerate() {
        for inp in &node.inputs {
            if let Some(&src) = value_producer.get(inp.as_str()) {
                adj[src].push(dst);
                indegree[dst] += 1;
            } else if !spec.inputs.contains_key(inp) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::ValueUnknown,
                    &digest,
                    Some(node.stable_id.clone()),
                    Some(inp.clone()),
                    "declared graph input or upstream node output",
                    inp,
                    "declare the missing value in GraphSpec.inputs or add its producer node",
                )));
            }
            if let (Some(actual_port), Some(expected_port)) =
                (value_port.get(inp.as_str()), node.input_ports.get(inp))
            {
                actual_port.check_compatible(expected_port, &digest, &node.stable_id, inp)?;
            }
        }
    }

    // Kahn's topological sort for multi-node cycle detection
    let mut queue = VecDeque::new();
    for (i, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(i);
        }
    }
    let mut topo_order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        topo_order.push(spec.nodes[u].stable_id.clone());
        for &v in &adj[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if topo_order.len() != n {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::GraphCycle,
            &digest,
            None,
            None,
            format!("{n} acyclic nodes"),
            format!("cycle across {} nodes", n - topo_order.len()),
            "eliminate cyclic data edges between nodes",
        )));
    }

    // 2. Weight slice & quantization superblock alignment validation
    let mut param_digests: BTreeMap<&str, &str> = BTreeMap::new();
    for w in &spec.weights {
        w.validate_slice_alignment(&digest)?;
        if let Some(prev) = param_digests.insert(w.param_id.as_str(), w.artifact_sha256.as_str()) {
            if prev != w.artifact_sha256 {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::WeightDigest,
                    &digest,
                    Some(w.param_id.clone()),
                    Some(w.tensor_key.clone()),
                    prev,
                    &w.artifact_sha256,
                    "all references to the same param_id must bind the exact same artifact SHA-256",
                )));
            }
        }
    }

    // 3. State slot non-aliasing & compatibility check (`E_STATE_INCOMPATIBLE`)
    let mut seen_state_ids = BTreeSet::new();
    let mut writer_slot_owner: BTreeMap<(usize, String), String> = BTreeMap::new();
    for st in &spec.states {
        if !seen_state_ids.insert(st.state_id.as_str()) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &digest,
                None,
                Some(st.state_id.clone()),
                "unique state_id",
                &st.state_id,
                "parameter sharing must not alias state slots; assign unique state_id per pass/slot",
            )));
        }
        let kind_key = format!("{:?}", st.kind);
        if let Some(prev_id) =
            writer_slot_owner.insert((st.slot_index, kind_key.clone()), st.state_id.clone())
        {
            if prev_id != st.state_id {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    None,
                    Some(st.state_id.clone()),
                    "exclusive (slot_index, state_kind) ownership",
                    format!(
                        "slot {} ({kind_key}) already owned by {prev_id}",
                        st.slot_index
                    ),
                    "allocate distinct slot indices for distinct loop passes or layers",
                )));
            }
        }
    }

    // 4. Region invariants (Repeat bounds & Route state consistency)
    for reg in &spec.regions {
        match &reg.kind {
            RegionKind::Repeat {
                min_passes,
                max_passes,
                default_passes,
                allowed_passes,
                varying,
            } => {
                if *min_passes == 0
                    || *default_passes == 0
                    || *min_passes > *max_passes
                    || *default_passes < *min_passes
                    || *default_passes > *max_passes
                    || (!*varying && allowed_passes.len() > 1)
                    || reg.node_ids.is_empty()
                {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::DepthUnsupported,
                        &digest,
                        Some(reg.region_id.clone()),
                        Some("repeat".to_string()),
                        "valid non-empty Repeat region with consistent min/default/max passes",
                        format!(
                            "nodes={} min={min_passes} default={default_passes} max={max_passes} varying={varying}",
                            reg.node_ids.len()
                        ),
                        "fix Repeat region bounds or allowed_passes metadata",
                    )));
                }
            }
            RegionKind::Route { branches } if branches.is_empty() => {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::StateIncompatible,
                    &digest,
                    Some(reg.region_id.clone()),
                    Some("route.branches".to_string()),
                    ">= 1 branch with matching state evolution",
                    "0 branches",
                    "declare at least one valid branch in Route region",
                )));
            }
            _ => {}
        }
    }

    // 5. Observer validation
    for obs in &spec.observers {
        validate_observer_site(spec, obs, &digest)?;
    }

    VerifiedGraph::from_verified_parts(spec.clone(), topo_order)
}

/// Runs the deterministic 9-stage inference compiler on a [`VerifiedGraph`].
pub fn compile_inference(
    verified: &VerifiedGraph,
    opts: &CompileOptions,
) -> CoreResult<(ExecutionPlan, PlanReceipt)> {
    let spec = verified.spec();
    let sem_digest = verified.semantic_digest();

    // Resolve explicit backend selection without silent fallback when `allow_fallback == false`
    let (effective_backend, fallback_occurred) =
        resolve_backend(opts.backend_selection, &opts.available_backends, sem_digest)?;

    // Check cross-hardware support matrix (§7.5)
    enforce_backend_matrix(
        spec,
        &effective_backend,
        opts.backend_selection.target,
        sem_digest,
    )?;

    // Validate requested loop depth override if supplied
    let mut session_loop_passes = None;
    for reg in &spec.regions {
        if let RegionKind::Repeat {
            default_passes,
            allowed_passes,
            varying,
            min_passes,
            max_passes,
            ..
        } = &reg.kind
        {
            let target_p = opts.requested_loop_passes.unwrap_or(*default_passes);
            if target_p == 0
                || (!*varying && target_p != *default_passes)
                || target_p < *min_passes
                || target_p > *max_passes
                || (!allowed_passes.is_empty() && !allowed_passes.contains(&target_p))
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    sem_digest,
                    Some(reg.region_id.clone()),
                    Some("session_loop_passes".to_string()),
                    format!("permitted depth (default={default_passes}, varying={varying})"),
                    target_p.to_string(),
                    "select a permitted loop depth for this model family",
                )));
            }
            session_loop_passes = Some(target_p);
        }
    }
    if opts.requested_loop_passes.is_some() && session_loop_passes.is_none() {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::DepthUnsupported,
            sem_digest,
            None,
            Some("session_loop_passes".to_string()),
            "model containing a Repeat region",
            format!("{:?}", opts.requested_loop_passes),
            "variable loop depth is only valid on looped model families",
        )));
    }

    // Observer tap byte budget enforcement (`E_TAP_LIMIT`)
    let mut total_tap_bytes = 0_usize;
    let mut active_tap_sites = Vec::new();
    for obs in &spec.observers {
        if obs.max_single_bytes == 0 || obs.max_single_bytes > obs.max_total_bytes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::TapLimit,
                sem_digest,
                Some(obs.id.clone()),
                Some(obs.site_selector.clone()),
                format!(
                    "0 < max_single_bytes <= max_total_bytes ({})",
                    obs.max_total_bytes
                ),
                obs.max_single_bytes.to_string(),
                "set observer max_single_bytes within max_total_bytes",
            )));
        }
        let elem_bytes = dtype_byte_width(obs.dtype);
        let est_bytes = spec
            .hidden_dim
            .checked_mul(elem_bytes)
            .ok_or(CoreError::ResourceExhausted("tap byte estimation overflow"))?;
        if est_bytes > obs.max_single_bytes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::TapLimit,
                sem_digest,
                Some(obs.id.clone()),
                Some(obs.site_selector.clone()),
                format!("<= {} bytes", obs.max_single_bytes),
                format!("{est_bytes} bytes"),
                "increase observer max_single_bytes or quantize tap dtype",
            )));
        }
        total_tap_bytes = total_tap_bytes
            .checked_add(est_bytes)
            .ok_or(CoreError::ResourceExhausted("total tap budget overflow"))?;
        if total_tap_bytes > opts.max_total_tap_bytes || total_tap_bytes > obs.max_total_bytes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::TapLimit,
                sem_digest,
                Some(obs.id.clone()),
                Some("total_tap_bytes".to_string()),
                format!(
                    "<= {} bytes",
                    opts.max_total_tap_bytes.min(obs.max_total_bytes)
                ),
                format!("{total_tap_bytes} bytes"),
                "reduce number of active observers or raise compile tap byte budget",
            )));
        }
        active_tap_sites.push(obs.site_selector.clone());
    }

    // Output pruning & reconciliation (`SetActiveOutputs` + `CompileOptions`, `A1.05` / `F07`)
    let (active_outputs, effective_need_logits, effective_need_final_hidden) =
        crate::hybrid_exec::reconcile_active_outputs(spec, None, opts, sem_digest)?;
    let skipped_lm_head = !effective_need_logits;
    let (live_node_ids, _pruned) = crate::hybrid_exec::compute_live_nodes_backward(
        spec,
        verified.topological_order(),
        &active_outputs,
    );

    // D06 / F09: Two-input `CrossModelBridge` / `LowRankBridge` v1 is defined strictly on CPU;
    // refuse to emit a fake executable GPU plan when `effective_backend != "cpu"`.
    if effective_backend != "cpu" {
        for node in &spec.nodes {
            if live_node_ids.contains(&node.stable_id)
                && matches!(node.op.as_str(), "CrossModelBridge" | "LowRankBridge")
            {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::BackendCap,
                    sem_digest,
                    Some(node.stable_id.clone()),
                    Some(node.op.clone()),
                    "cpu (explicit two-input CrossModelBridge kernel)",
                    &effective_backend,
                    "CrossModelBridge v1 is unsupported on GPU targets; do not emit fake GPU execution plans",
                )));
            }
        }
    }

    // Native region fusion partitioning covering 100% of live nodes (`S01` / `F04`).
    let mut native_regions = Vec::new();
    let mut covered_live: BTreeSet<String> = BTreeSet::new();
    for reg in &spec.regions {
        let reg_live: Vec<String> = reg
            .node_ids
            .iter()
            .filter(|nid| live_node_ids.contains(*nid))
            .cloned()
            .collect();
        if reg_live.is_empty() {
            continue;
        }
        for nid in &reg_live {
            covered_live.insert(nid.clone());
        }
        native_regions.push(NativeRegionPlan {
            region_id: reg.region_id.clone(),
            backend: effective_backend.clone(),
            fused_node_ids: reg_live,
            active_tap_sites: active_tap_sites.clone(),
            loop_passes: session_loop_passes,
            skip_lm_head: skipped_lm_head,
        });
    }
    let mut extra_by_region: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for nid in verified.topological_order() {
        if live_node_ids.contains(nid) && !covered_live.contains(nid) {
            let rid = spec
                .nodes
                .iter()
                .find(|n| n.stable_id == *nid)
                .map_or_else(|| "root".to_string(), |n| n.region_id.clone());
            extra_by_region.entry(rid).or_default().push(nid.clone());
            covered_live.insert(nid.clone());
        }
    }
    for (rid, nids) in extra_by_region {
        native_regions.push(NativeRegionPlan {
            region_id: rid,
            backend: effective_backend.clone(),
            fused_node_ids: nids,
            active_tap_sites: active_tap_sites.clone(),
            loop_passes: session_loop_passes,
            skip_lm_head: skipped_lm_head,
        });
    }
    if native_regions.is_empty() {
        let fallback_live: Vec<String> = verified
            .topological_order()
            .iter()
            .filter(|nid| live_node_ids.is_empty() || live_node_ids.contains(*nid))
            .cloned()
            .collect();
        native_regions.push(NativeRegionPlan {
            region_id: "root".to_string(),
            backend: effective_backend.clone(),
            fused_node_ids: fallback_live,
            active_tap_sites,
            loop_passes: session_loop_passes,
            skip_lm_head: skipped_lm_head,
        });
    }

    let peak_workspace_bytes = spec
        .hidden_dim
        .saturating_mul(4)
        .saturating_mul(4)
        .saturating_add(total_tap_bytes);

    let max_context_len = if spec.max_context_len == 0 {
        DEFAULT_CONTEXT_BASELINE_1M
    } else {
        spec.max_context_len
    };

    let plan_digest = sha256_hex(
        format!(
            "plan-v1|{}|{}|{}|{}|{}|{:?}|{:?}",
            sem_digest,
            opts.env_snapshot.digest,
            effective_backend,
            effective_need_final_hidden,
            effective_need_logits,
            session_loop_passes,
            opts.overlay_sha256
        )
        .as_bytes(),
    );

    let base_content_sha256 = spec
        .source_digests
        .get("base_content_sha256")
        .cloned()
        .unwrap_or_else(|| sem_digest.to_string());

    let plan = ExecutionPlan {
        semantic_digest: sem_digest.to_string(),
        plan_digest: plan_digest.clone(),
        env_snapshot: opts.env_snapshot.clone(),
        backend_selection: opts.backend_selection,
        effective_backend: effective_backend.clone(),
        fallback_occurred,
        active_outputs: active_outputs.clone(),
        need_final_hidden: effective_need_final_hidden,
        need_logits: effective_need_logits,
        skipped_lm_head,
        native_regions,
        total_tap_budget_bytes: total_tap_bytes,
        peak_workspace_bytes,
        max_context_len,
        session_loop_passes,
        overlay_sha256: opts.overlay_sha256.clone(),
    };

    let receipt = PlanReceipt {
        semantic_digest: sem_digest.to_string(),
        plan_digest,
        env_snapshot_digest: opts.env_snapshot.digest.clone(),
        base_content_sha256,
        overlay_sha256: opts.overlay_sha256.clone(),
        effective_backend,
        fallback_occurred,
        active_outputs,
        skipped_lm_head,
        lm_head_gemv_calls: 0,
        peak_budget_bytes: peak_workspace_bytes,
        toolchain_version: env!("CARGO_PKG_VERSION").to_string(),
    };

    Ok((plan, receipt))
}

/// Compiles a stratified [`TrainingPlan`] enforcing `T0`/`T1`/`T2` vs fail-closed `T2'` (`C19`/`F31`).
pub fn compile_training(
    verified: &VerifiedGraph,
    requested_tier: TrainingTier,
    requested_backend: &str,
    trainable_params: &[String],
) -> CoreResult<TrainingPlan> {
    let spec = verified.spec();
    let sem_digest = verified.semantic_digest();

    // Direct GGUF end-to-end backprop (`T2'`) is strictly fail-closed!
    if requested_tier == TrainingTier::T2Differentiable
        && matches!(
            spec.family,
            ComposeFamilyId::Inkling2Fixed
                | ComposeFamilyId::Inkling2VarLoop
                | ComposeFamilyId::Qwen4Production
                | ComposeFamilyId::DenseGgufDirect
        )
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("training_tier".to_string()),
            "T0OfflineHead or T1LatentHead on quantized GGUF backbones",
            format!("T2Differentiable on {}", spec.family.as_str()),
            "direct GGUF backprop (T2') is forbidden; extract frozen features and train T0/T1 heads",
        )));
    }

    if requested_tier == TrainingTier::T2Rejected {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("training_tier".to_string()),
            "T0/T1/T2",
            "T2Rejected",
            "select a supported training tier",
        )));
    }

    if matches!(spec.family, ComposeFamilyId::Qwen4Reference)
        && matches!(
            requested_tier,
            TrainingTier::T0OfflineHead | TrainingTier::T1LatentHead
        )
    {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::FamilyUnsupported,
            sem_digest,
            None,
            Some("family".to_string()),
            "production Qwen4 GGUF or HF/Micro model for T0/T1 training",
            spec.family.as_str(),
            "use Qwen4Production, Inkling2, DenseHf, or MicroSecHybrid for T0/T1 training",
        )));
    }

    // Check whether T2 contains custom graph nodes (writeback, cross bridge, or Repeat shared weights) (`F31`)
    let has_custom_grad_nodes = spec
        .nodes
        .iter()
        .any(|n| n.op == "ZeroInitGatedWriteback" || n.op == "CrossModelBridge")
        || spec
            .regions
            .iter()
            .any(|r| matches!(r.kind, RegionKind::Repeat { .. }));

    let is_gpu = requested_backend.starts_with("cuda") || requested_backend.starts_with("metal");
    if requested_tier == TrainingTier::T2Differentiable && has_custom_grad_nodes && is_gpu {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::BackendCap,
            sem_digest,
            None,
            Some("training_backend".to_string()),
            "cpu (C23 deterministic reference autodiff tape) for custom writeback/bridge/Repeat T2 gradients",
            requested_backend,
            "GPU LoRA/QLoRA trainers cover the 7 GQA projections only; route custom graph T2 backprop to CPU",
        )));
    }

    let use_cpu_reference_tape =
        requested_tier == TrainingTier::T2Differentiable && (has_custom_grad_nodes || !is_gpu);

    let trainable_set: BTreeSet<&str> = trainable_params.iter().map(String::as_str).collect();
    let mut frozen_params = Vec::new();
    let mut shared_alias_groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for w in &spec.weights {
        if w.provenance == WeightProvenance::Seeded && trainable_set.contains(w.param_id.as_str()) {
            // Explicit note: seeded weights are allowed in synthetic T2 tests, blocked on strict export
        }
        if !trainable_set.contains(w.param_id.as_str()) {
            frozen_params.push(w.param_id.clone());
        }
        if let Some(ref ag) = w.alias_group {
            shared_alias_groups
                .entry(ag.clone())
                .or_default()
                .push(w.param_id.clone());
        }
    }

    let plan_digest = sha256_hex(
        format!(
            "train-plan-v1|{}|{:?}|{}|{:?}",
            sem_digest, requested_tier, requested_backend, trainable_params
        )
        .as_bytes(),
    );
    let checkpoint_signature = sha256_hex(
        format!(
            "ckpt-sig-v1|{}|{}|{:?}",
            sem_digest, plan_digest, shared_alias_groups
        )
        .as_bytes(),
    );

    Ok(TrainingPlan {
        semantic_digest: sem_digest.to_string(),
        plan_digest,
        tier: requested_tier,
        backend: requested_backend.to_string(),
        use_cpu_reference_tape,
        frozen_params,
        trainable_params: trainable_params.to_vec(),
        shared_alias_groups,
        checkpoint_signature,
    })
}

/// Verifies a runtime [`ComposeOverlayBundle`] + optional [`ComposeApprovalManifest`]
/// without depending on `export-*` crates (`tv compose verify`, `F23` compliant).
pub fn verify_runtime_bundle(
    bundle: &ComposeOverlayBundle,
    expected_base_sha256: &str,
    expected_semantic_digest: &str,
    approval: Option<&ComposeApprovalManifest>,
    now_unix: u64,
    hmac_secret: Option<&[u8]>,
    ed25519_pubkey: Option<&[u8; 32]>,
) -> CoreResult<()> {
    if bundle.base_content_sha256 != expected_base_sha256 {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightDigest,
            expected_semantic_digest,
            Some(bundle.overlay_id.clone()),
            Some("base_content_sha256".to_string()),
            expected_base_sha256,
            &bundle.base_content_sha256,
            "bundle was compiled against a different base model content SHA-256",
        )));
    }
    if bundle.graph_semantic_digest != expected_semantic_digest {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::StaleSnapshot,
            expected_semantic_digest,
            Some(bundle.overlay_id.clone()),
            Some("graph_semantic_digest".to_string()),
            expected_semantic_digest,
            &bundle.graph_semantic_digest,
            "recompile bundle against the current verified graph semantic digest",
        )));
    }
    for head in &bundle.heads {
        head.validate_strict(expected_base_sha256)?;
    }
    if let Some(app) = approval {
        app.verify(
            &bundle.overlay_sha256,
            expected_base_sha256,
            expected_semantic_digest,
            now_unix,
            hmac_secret,
            ed25519_pubkey,
        )?;
    }
    Ok(())
}

/// Plans pre-execution tap byte budgets for all declared observers in `spec` via
/// [`TapBudgetPlanner::plan`] against `available_sites` and dynamic token length (`A1.07`).
pub fn compile_tap_budget_plan(
    spec: &GraphSpec,
    available_sites: &[AvailableSiteDescriptor],
    seq_len: usize,
    valid_tokens: usize,
    limits: &TapBudgetLimits,
) -> CoreResult<TapBudgetPlan> {
    if !limits.enabled || spec.observers.is_empty() {
        return TapBudgetPlanner::plan(&[], available_sites, seq_len.max(1), valid_tokens, limits);
    }
    let mut requests = Vec::with_capacity(spec.observers.len());
    for obs in &spec.observers {
        requests.push(crate::tap_runtime::observer_spec_to_tap_request(obs)?);
    }
    TapBudgetPlanner::plan(&requests, available_sites, seq_len, valid_tokens, limits)
}

/// Compiler entry point assembling a multi-head single-trunk native composite graph (`D03`).
/// Delegates to [`crate::native::compile_native_composite_graph`].
pub fn compile_native_composite(
    base: &GraphSpec,
    recipe: &tensvode_model_ir::NativeRecipeV1,
    head_digests: &BTreeMap<String, String>,
) -> CoreResult<(VerifiedGraph, crate::native::NativeCompiledGraphMeta)> {
    crate::native::compile_native_composite_graph(base, recipe, head_digests)
}

/// Compiler entry point deriving unified mathematical (`NativeTrainPlan`) and physical
/// (`StreamPlan`) training plans while preserving legacy `compile_training` rejections (`D03`, `V12`).
pub fn compile_native_stream_training(
    verified: &VerifiedGraph,
    run_cfg: &tensvode_model_ir::StreamRunConfigV1,
    available_vjps: &BTreeSet<tensvode_model_ir::CapabilityKey>,
    param_lengths: &BTreeMap<String, usize>,
    alias_groups: &BTreeMap<String, Vec<String>>,
) -> CoreResult<(
    tensvode_model_ir::NativeTrainPlan,
    tensvode_model_ir::StreamPlan,
)> {
    crate::train_stream::compile_native_training(
        verified,
        run_cfg,
        available_vjps,
        param_lengths,
        alias_groups,
    )
}
