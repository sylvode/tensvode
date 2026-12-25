#![allow(clippy::unwrap_used)]

use super::*;
use tensvode_core_dtype::DType;
use tensvode_engine_registry::PortableScalarBackend;
use tensvode_model_ir::{
    ComposeFamilyId, DimExpr, NormStage, PatchOp, PatchSet, PlanExecutor, PortSpec,
    PosEncodingSpec, RegionKind, RegionSpec, SemanticTag, StepInputs, TV_COMPOSE_SCHEMA_V1,
    WeightProvenance, WeightRef,
};

use crate::compiler::{apply_patch_set, compile_inference, verify_graph};
use crate::executor::CpuGraphPlanExecutor;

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

fn logits_port(vocab: usize) -> PortSpec {
    PortSpec {
        dtype: DType::FP32,
        shape: vec![DimExpr::Static(vocab)],
        layout: "row_major".to_string(),
        device: "cpu".to_string(),
        semantic_tag: SemanticTag::Logits,
        pos_encoding: PosEncodingSpec::None,
        norm_stage: NormStage::Unnormalized,
        quant_scale: None,
    }
}

fn token_ids_port() -> PortSpec {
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
    }
}

fn mk_weight(param_id: &str, seed: &[u8], tensor_key: &str, trainable: bool) -> WeightRef {
    WeightRef {
        param_id: param_id.to_string(),
        artifact_sha256: sha256_hex(seed),
        tensor_key: tensor_key.to_string(),
        slice_bounds: None,
        shard_axis: None,
        transpose: false,
        ggml_or_nf4_layout: "F32".to_string(),
        block_elems: 1,
        alias_group: None,
        provenance: WeightProvenance::Artifact,
        trainable,
    }
}

#[allow(clippy::too_many_arguments)]
fn mk_node(
    stable_id: &str,
    op: &str,
    region_id: &str,
    physical_layer: Option<usize>,
    inputs: &[&str],
    outputs: &[(&str, PortSpec)],
    params: &[&str],
    effects: &[&str],
) -> NodeSpec {
    NodeSpec {
        stable_id: stable_id.to_string(),
        op: op.to_string(),
        op_version: 1,
        region_id: region_id.to_string(),
        physical_layer,
        attrs: BTreeMap::new(),
        inputs: inputs.iter().map(|s| (*s).to_string()).collect(),
        outputs: outputs.iter().map(|(s, _)| (*s).to_string()).collect(),
        output_ports: outputs
            .iter()
            .map(|(s, p)| ((*s).to_string(), p.clone()))
            .collect(),
        input_ports: BTreeMap::new(),
        params: params.iter().map(|s| (*s).to_string()).collect(),
        effects: effects.iter().map(|s| (*s).to_string()).collect(),
    }
}

fn decomposed_tier0_graph(model: &HybridSecurityModel) -> GraphSpec {
    let h = model.config.hidden_dim;
    let v = model.config.vocab_size;
    let num_layers = model.gqa_blocks.len() + model.recurrent_blocks.len();
    let mut nodes = vec![mk_node(
        "embed",
        "Embedding",
        "prelude",
        None,
        &["token_ids"],
        &[("h_embed", hidden_port(h, NormStage::Unnormalized))],
        &["embed.w"],
        &[],
    )];
    let mut weights = vec![mk_weight("embed.w", b"embed-w", "embed.weight", false)];
    let mut prev = "h_embed".to_string();
    let mut layer_ids = Vec::new();
    for l in 0..num_layers {
        let nid = format!("layer.{l}");
        let out = format!("h_{l}");
        let pid = format!("layer.{l}.w");
        nodes.push(mk_node(
            &nid,
            "TransformerLayer",
            "backbone",
            Some(l),
            &[&prev],
            &[(&out, hidden_port(h, NormStage::PostNorm))],
            &[&pid],
            &[],
        ));
        weights.push(mk_weight(
            &pid,
            format!("layer-{l}-w").as_bytes(),
            &format!("layers.{l}.w"),
            true,
        ));
        layer_ids.push(nid);
        prev = out;
    }
    nodes.push(mk_node(
        "final_norm",
        "RmsNorm",
        "epilogue",
        None,
        &[&prev],
        &[(
            "epilogue.post_mix_norm",
            hidden_port(h, NormStage::PostMixNorm),
        )],
        &["final_norm.w"],
        &[],
    ));
    weights.push(mk_weight(
        "final_norm.w",
        b"final-norm-w",
        "final_norm.weight",
        false,
    ));
    nodes.push(mk_node(
        "lm_head",
        "LmHead",
        "epilogue",
        None,
        &["epilogue.post_mix_norm"],
        &[("lm_logits", logits_port(v))],
        &["lm_head.w"],
        &[],
    ));
    weights.push(mk_weight(
        "lm_head.w",
        b"lm-head-w",
        "lm_head.weight",
        false,
    ));

    GraphSpec {
        schema: TV_COMPOSE_SCHEMA_V1.to_string(),
        opset: 1,
        family: ComposeFamilyId::MicroSecHybrid,
        model_name: "tv-micro-sec-hybrid".to_string(),
        hidden_dim: h,
        vocab_size: v,
        max_context_len: 1_048_576,
        inputs: BTreeMap::from([("token_ids".to_string(), token_ids_port())]),
        outputs: BTreeMap::from([
            (
                "epilogue.post_mix_norm".to_string(),
                hidden_port(h, NormStage::PostMixNorm),
            ),
            ("lm_logits".to_string(), logits_port(v)),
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
        source_digests: BTreeMap::from([("base_content_sha256".to_string(), sha256_hex(b"tier0"))]),
    }
}

fn compile_and_run(
    graph: &GraphSpec,
    overrides: BTreeMap<String, NodeOperatorOverride>,
    model: Arc<HybridSecurityModel>,
    backend: Arc<dyn ComputeBackend>,
    tokens: &[u32],
) -> HybridStepResult {
    let registry = OpRegistry::default_catalog();
    let verified = verify_graph(graph).unwrap();
    let mut bindings = HybridRuntimeBindings::native_all_for_graph(graph);
    for (nid, ov) in &overrides {
        bindings.edited_operators.insert(nid.clone(), ov.clone());
        bindings.edited_node_ids.insert(nid.clone());
    }
    let plan = HybridExecutionPlan::compile(
        &verified,
        None,
        &CompileOptions::default(),
        &registry,
        &bindings,
    )
    .unwrap();
    let mut exec = HybridCpuExecutor::new(verified, plan, overrides, model, backend);
    exec.execute_step(tokens).unwrap()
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
    assert_eq!(
        base_plan.coverage.live_entries.len(),
        base_graph.nodes.len()
    );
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
    assert!(base_res.total_param_bytes_read > 0);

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
    assert_eq!(
        l1_rec.kernel_kind,
        ExecutionKernelKind::CpuPerturbationOverlay
    );
    assert!(l1_rec.param_bytes_read > 0);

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
    assert!(
        nolog_plan
            .coverage
            .pruned_nodes
            .iter()
            .any(|p| p.node_id == "lm_head")
    );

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

    let (plan_std, receipt_std) = compile_inference(&v_nolog, &CompileOptions::default()).unwrap();
    assert!(plan_std.skipped_lm_head);
    assert!(!plan_std.need_logits);
    let mut cpu_exec = CpuGraphPlanExecutor::new(v_nolog, plan_std, receipt_std, model, backend);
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

    // 4. Skipping a requested output rejected!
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

    // 5. Requesting an output removed via SetActiveOutputs is rejected!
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

#[test]
fn tv06_perturbation_changes_plan_digest_and_binding_digest() {
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let graph = decomposed_tier0_graph(&model);
    let verified = verify_graph(&graph).unwrap();
    let opts = CompileOptions::default();

    let base_plan = HybridExecutionPlan::compile(
        &verified,
        None,
        &opts,
        &registry,
        &HybridRuntimeBindings::native_all_for_graph(&graph),
    )
    .unwrap();

    let ov_a = NodeOperatorOverride::AffinePerturbation {
        operator_id: "perturb.layer.1".to_string(),
        scale: 1.0,
        bias: 0.5,
        param_digest: sha256_hex(b"same-tag"),
    };
    // Change ONLY `bias` (keeping identical graph, operator_id, AND param_digest!).
    let ov_b = NodeOperatorOverride::AffinePerturbation {
        operator_id: "perturb.layer.1".to_string(),
        scale: 1.0,
        bias: 0.75,
        param_digest: sha256_hex(b"same-tag"),
    };
    let ov_c = NodeOperatorOverride::ResidualDelta {
        operator_id: "perturb.layer.1".to_string(),
        delta: vec![0.25; model.config.hidden_dim],
        param_digest: sha256_hex(b"same-tag"),
    };
    let mut delta_d = vec![0.25; model.config.hidden_dim];
    delta_d[0] = 0.5;
    let ov_d = NodeOperatorOverride::ResidualDelta {
        operator_id: "perturb.layer.1".to_string(),
        delta: delta_d,
        param_digest: sha256_hex(b"same-tag"),
    };

    let compile_with = |ov: &NodeOperatorOverride| {
        let mut b = HybridRuntimeBindings::native_all_for_graph(&graph);
        b.edited_operators.insert("layer.1".to_string(), ov.clone());
        b.edited_node_ids.insert("layer.1".to_string());
        HybridExecutionPlan::compile(&verified, None, &opts, &registry, &b).unwrap()
    };

    let plan_a = compile_with(&ov_a);
    let plan_b = compile_with(&ov_b);
    let plan_c = compile_with(&ov_c);
    let plan_d = compile_with(&ov_d);

    let plan_digests: BTreeSet<&str> = [
        base_plan.plan_digest.as_str(),
        plan_a.plan_digest.as_str(),
        plan_b.plan_digest.as_str(),
        plan_c.plan_digest.as_str(),
        plan_d.plan_digest.as_str(),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        plan_digests.len(),
        5,
        "every distinct perturbation must change plan_digest"
    );

    let binding_digests: BTreeSet<&str> = [
        base_plan.binding_digest.as_str(),
        plan_a.binding_digest.as_str(),
        plan_b.binding_digest.as_str(),
        plan_c.binding_digest.as_str(),
        plan_d.binding_digest.as_str(),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        binding_digests.len(),
        5,
        "every distinct perturbation must change binding_digest"
    );

    let res_a = HybridCpuExecutor::new(
        verified.clone(),
        plan_a,
        BTreeMap::from([("layer.1".to_string(), ov_a)]),
        Arc::clone(&model),
        Arc::clone(&backend),
    )
    .execute_step(&[3, 7])
    .unwrap();
    let res_b = HybridCpuExecutor::new(
        verified,
        plan_b,
        BTreeMap::from([("layer.1".to_string(), ov_b)]),
        model,
        backend,
    )
    .execute_step(&[3, 7])
    .unwrap();
    assert_ne!(res_a.logits, res_b.logits);
}

#[test]
fn tv06_missing_mismatched_or_extra_runtime_perturbation_fails_closed() {
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let graph = decomposed_tier0_graph(&model);
    let verified = verify_graph(&graph).unwrap();
    let opts = CompileOptions::default();

    let ov_compiled = NodeOperatorOverride::AffinePerturbation {
        operator_id: "perturb.layer.1".to_string(),
        scale: 1.0,
        bias: 0.5,
        param_digest: sha256_hex(b"p-v1"),
    };
    let mut bindings = HybridRuntimeBindings::native_all_for_graph(&graph);
    bindings
        .edited_operators
        .insert("layer.1".to_string(), ov_compiled.clone());
    bindings.edited_node_ids.insert("layer.1".to_string());
    let edit_plan =
        HybridExecutionPlan::compile(&verified, None, &opts, &registry, &bindings).unwrap();

    // 1. Omitting compiled perturbation at execution time MUST fail closed!
    let mut missing_exec = HybridCpuExecutor::new(
        verified.clone(),
        edit_plan.clone(),
        BTreeMap::new(),
        Arc::clone(&model),
        Arc::clone(&backend),
    );
    let err = missing_exec.execute_step(&[3, 7]).unwrap_err();
    assert_eq!(err.compose_code(), Some(ComposeErrorCode::WeightDigest));
    assert_eq!(missing_exec.committed_state().materialized_len, 0);

    // 2. Substituting an altered perturbation at execution time MUST fail closed!
    let ov_altered = NodeOperatorOverride::AffinePerturbation {
        operator_id: "perturb.layer.1".to_string(),
        scale: 1.0,
        bias: 0.0,
        param_digest: sha256_hex(b"p-v1"),
    };
    let mut altered_exec = HybridCpuExecutor::new(
        verified.clone(),
        edit_plan.clone(),
        BTreeMap::from([("layer.1".to_string(), ov_altered)]),
        Arc::clone(&model),
        Arc::clone(&backend),
    );
    assert_eq!(
        altered_exec
            .execute_step(&[3, 7])
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::WeightDigest)
    );
    assert_eq!(altered_exec.committed_state().materialized_len, 0);

    // 3. Injecting an uncompiled runtime override onto a baseline plan MUST fail closed!
    let base_plan = HybridExecutionPlan::compile(
        &verified,
        None,
        &opts,
        &registry,
        &HybridRuntimeBindings::native_all_for_graph(&graph),
    )
    .unwrap();
    let mut extra_exec = HybridCpuExecutor::new(
        verified.clone(),
        base_plan,
        BTreeMap::from([("layer.1".to_string(), ov_compiled.clone())]),
        Arc::clone(&model),
        Arc::clone(&backend),
    );
    assert_eq!(
        extra_exec.execute_step(&[3, 7]).unwrap_err().compose_code(),
        Some(ComposeErrorCode::WeightDigest)
    );

    // 4. Tampering with compiled plan digest or compiled_operator_bindings fails closed!
    let mut tampered_plan = edit_plan;
    tampered_plan.plan_digest = sha256_hex(b"forged-plan");
    let mut tampered_exec = HybridCpuExecutor::new(
        verified,
        tampered_plan,
        BTreeMap::from([("layer.1".to_string(), ov_compiled)]),
        model,
        backend,
    );
    assert_eq!(
        tampered_exec
            .execute_step(&[3, 7])
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::WeightDigest)
    );
}

#[test]
fn tv06_unimplemented_compute_ops_strictly_rejected_never_passthrough() {
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let base_graph = decomposed_tier0_graph(&model);
    let opts = CompileOptions::default();

    let unimplemented_ops = [
        ("MatMul", None),
        ("MoeLayer", None),
        ("LatentMoeLayer", None),
        ("LowRankBridge", None),
        ("ActionHead", None),
        ("WritebackGate", None),
        ("ReadOnlyHead", Some(("head_bundle_sha256", "a"))),
        (
            "ZeroInitGatedWriteback",
            Some(("initial_gate_zero", "true")),
        ),
        ("CrossModelBridge", Some(("source_model_sha256", "b"))),
    ];

    for (op_name, req_attr) in unimplemented_ops {
        let mut g = base_graph.clone();
        let l1 = g
            .nodes
            .iter_mut()
            .find(|n| n.stable_id == "layer.1")
            .unwrap();
        l1.op = op_name.to_string();
        if let Some((k, v)) = req_attr {
            l1.attrs.insert(k.to_string(), v.to_string());
        }
        let v_g = verify_graph(&g).unwrap();

        // Unbound native region compilation MUST reject with BackendCap (never complete=true)!
        let native_bindings = HybridRuntimeBindings::native_all_for_graph(&g);
        assert_eq!(
            HybridExecutionPlan::compile(&v_g, None, &opts, &registry, &native_bindings)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap),
            "unbound compute op `{op_name}` must fail closed at compile time"
        );

        // Even attaching a perturbation overlay or IdentityProbe MUST NOT fake execution!
        for ov in [
            NodeOperatorOverride::AffinePerturbation {
                operator_id: format!("ov.{op_name}"),
                scale: 1.0,
                bias: 0.5,
                param_digest: sha256_hex(op_name.as_bytes()),
            },
            NodeOperatorOverride::IdentityProbe {
                operator_id: format!("probe.{op_name}"),
                param_digest: sha256_hex(op_name.as_bytes()),
            },
        ] {
            let mut b = HybridRuntimeBindings::native_all_for_graph(&g);
            b.edited_operators.insert("layer.1".to_string(), ov);
            b.edited_node_ids.insert("layer.1".to_string());
            assert_eq!(
                HybridExecutionPlan::compile(&v_g, None, &opts, &registry, &b)
                    .unwrap_err()
                    .compose_code(),
                Some(ComposeErrorCode::BackendCap),
                "overlay/probe must not satisfy unimplemented op `{op_name}`"
            );
        }

        // Defense-in-depth: even a forged plan carrying `op_name` MUST fail closed in execute_step!
        let base_plan = HybridExecutionPlan::compile(
            &verify_graph(&base_graph).unwrap(),
            None,
            &opts,
            &registry,
            &HybridRuntimeBindings::native_all_for_graph(&base_graph),
        )
        .unwrap();
        let mut forged = base_plan;
        forged.semantic_digest = v_g.semantic_digest().to_string();
        forged
            .coverage
            .live_entries
            .iter_mut()
            .find(|e| e.node_id == "layer.1")
            .unwrap()
            .op = op_name.to_string();
        forged.binding_digest =
            compute_binding_digest(&forged.coverage, &forged.compiled_operator_bindings);
        forged.plan_digest = compute_plan_digest(
            &forged.semantic_digest,
            &forged.effective_backend,
            &forged.active_outputs,
            forged.need_logits,
            forged.need_final_hidden,
            forged.skipped_lm_head,
            &forged.coverage,
            &forged.binding_digest,
            &forged.edited_node_ids,
            forged.baseline_graph_digest.as_deref(),
        );
        let mut exec = HybridCpuExecutor::new(
            v_g,
            forged,
            BTreeMap::new(),
            Arc::clone(&model),
            Arc::clone(&backend),
        );
        assert_eq!(
            exec.execute_step(&[3, 7]).unwrap_err().compose_code(),
            Some(ComposeErrorCode::BackendCap),
            "forged `{op_name}` plan must fail closed at execution time"
        );
        assert_eq!(exec.committed_state().materialized_len, 0);
    }
}

#[test]
fn tv06_pure_observer_tap_passes_main_stream_unchanged_and_records_observation() {
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let h = model.config.hidden_dim;
    let base_graph = decomposed_tier0_graph(&model);
    let base_res = compile_and_run(
        &base_graph,
        BTreeMap::new(),
        Arc::clone(&model),
        Arc::clone(&backend),
        &[3, 7],
    );

    // 1. Inline TapObserver inserted between layer.1 and layer.2 passes stream through unchanged.
    let mut inline_graph = base_graph.clone();
    inline_graph.nodes.insert(
        3,
        mk_node(
            "tap.inline",
            "TapObserver",
            "backbone",
            None,
            &["h_1"],
            &[("h_1_tap", hidden_port(h, NormStage::PostNorm))],
            &[],
            &["read_only"],
        ),
    );
    inline_graph
        .nodes
        .iter_mut()
        .find(|n| n.stable_id == "layer.2")
        .unwrap()
        .inputs = vec!["h_1_tap".to_string()];
    inline_graph
        .regions
        .iter_mut()
        .find(|r| r.region_id == "backbone")
        .unwrap()
        .node_ids
        .insert(2, "tap.inline".to_string());

    let inline_res = compile_and_run(
        &inline_graph,
        BTreeMap::new(),
        Arc::clone(&model),
        Arc::clone(&backend),
        &[3, 7],
    );
    assert!(inline_res.experiment_valid);
    assert_eq!(inline_res.logits, base_res.logits);
    assert_eq!(inline_res.final_hidden, base_res.final_hidden);
    let tap_rec = inline_res
        .receipts
        .iter()
        .find(|r| r.node_id == "tap.inline")
        .unwrap();
    assert_eq!(tap_rec.kernel_kind, ExecutionKernelKind::CpuTapObserver);
    assert_eq!(tap_rec.hit_count, 1);
    assert_eq!(tap_rec.param_bytes_read, 0);
    assert!(tap_rec.param_digests_read.is_empty());
    assert_eq!(
        inline_res.node_outputs.get("tap.inline"),
        base_res.node_outputs.get("layer.1")
    );

    // 2. Side TapObserver (0 outputs) observes h_1 while leaving main stream bit-identical.
    let mut side_graph = base_graph;
    side_graph.nodes.push(mk_node(
        "tap.side",
        "TapObserver",
        "backbone",
        None,
        &["h_1"],
        &[],
        &[],
        &["read_only"],
    ));
    side_graph
        .regions
        .iter_mut()
        .find(|r| r.region_id == "backbone")
        .unwrap()
        .node_ids
        .push("tap.side".to_string());
    let side_res = compile_and_run(
        &side_graph,
        BTreeMap::new(),
        Arc::clone(&model),
        Arc::clone(&backend),
        &[3, 7],
    );
    assert_eq!(side_res.logits, base_res.logits);
    let side_rec = side_res
        .receipts
        .iter()
        .find(|r| r.node_id == "tap.side")
        .unwrap();
    assert_eq!(side_rec.hit_count, 1);
    assert_eq!(side_rec.param_bytes_read, 0);
    assert_eq!(
        side_res.node_outputs.get("tap.side"),
        base_res.node_outputs.get("layer.1")
    );

    // 3. Mutating perturbation on pure observer TapObserver MUST be rejected!
    let v_side = verify_graph(&side_graph).unwrap();
    let mut bad_bindings = HybridRuntimeBindings::native_all_for_graph(&side_graph);
    bad_bindings.edited_operators.insert(
        "tap.side".to_string(),
        NodeOperatorOverride::AffinePerturbation {
            operator_id: "mutate.tap".to_string(),
            scale: 1.0,
            bias: 0.5,
            param_digest: sha256_hex(b"bad-tap"),
        },
    );
    assert_eq!(
        HybridExecutionPlan::compile(
            &v_side,
            None,
            &CompileOptions::default(),
            &registry,
            &bad_bindings
        )
        .unwrap_err()
        .compose_code(),
        Some(ComposeErrorCode::PortSemantics)
    );
}

#[test]
fn tv06_single_param_perturbation_every_supported_compute_op_localizes_first_divergence() {
    let base_model = HybridSecurityModel::deterministic_tier0_fixture();
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let h = base_model.config.hidden_dim;
    let v = base_model.config.vocab_size;
    let tokens = &[3_u32, 7_u32];

    // Graph A covers: Embedding, Attention, SwiGluFfn, TransformerLayer, GdnRecurrent,
    // ResidualAdd, RmsNorm, LmHead.
    let graph_a = GraphSpec {
        schema: TV_COMPOSE_SCHEMA_V1.to_string(),
        opset: 1,
        family: ComposeFamilyId::MicroSecHybrid,
        model_name: "tv-all-ops-a".to_string(),
        hidden_dim: h,
        vocab_size: v,
        max_context_len: 1_048_576,
        inputs: BTreeMap::from([("token_ids".to_string(), token_ids_port())]),
        outputs: BTreeMap::from([
            (
                "epilogue.post_mix_norm".to_string(),
                hidden_port(h, NormStage::PostMixNorm),
            ),
            ("lm_logits".to_string(), logits_port(v)),
        ]),
        nodes: vec![
            mk_node(
                "embed",
                "Embedding",
                "main",
                None,
                &["token_ids"],
                &[("h_emb", hidden_port(h, NormStage::Unnormalized))],
                &["w.emb"],
                &[],
            ),
            mk_node(
                "attn.0",
                "Attention",
                "main",
                Some(0),
                &["h_emb"],
                &[("h_attn0", hidden_port(h, NormStage::PostNorm))],
                &["w.attn0"],
                &[],
            ),
            mk_node(
                "ffn.0",
                "SwiGluFfn",
                "main",
                Some(0),
                &["h_attn0"],
                &[("h_ffn0", hidden_port(h, NormStage::PostNorm))],
                &["w.ffn0"],
                &[],
            ),
            mk_node(
                "layer.1",
                "TransformerLayer",
                "main",
                Some(1),
                &["h_ffn0"],
                &[("h_l1", hidden_port(h, NormStage::PostNorm))],
                &["w.l1"],
                &[],
            ),
            mk_node(
                "rec.2",
                "GdnRecurrent",
                "main",
                Some(2),
                &["h_l1"],
                &[("h_rec2", hidden_port(h, NormStage::PostNorm))],
                &["w.rec2"],
                &[],
            ),
            mk_node(
                "res_add",
                "ResidualAdd",
                "main",
                None,
                &["h_rec2", "h_emb"],
                &[("h_res", hidden_port(h, NormStage::PostNorm))],
                &[],
                &[],
            ),
            mk_node(
                "final_norm",
                "RmsNorm",
                "main",
                None,
                &["h_res"],
                &[(
                    "epilogue.post_mix_norm",
                    hidden_port(h, NormStage::PostMixNorm),
                )],
                &["w.fn"],
                &[],
            ),
            mk_node(
                "lm_head",
                "LmHead",
                "main",
                None,
                &["epilogue.post_mix_norm"],
                &[("lm_logits", logits_port(v))],
                &["w.lm"],
                &[],
            ),
        ],
        regions: vec![RegionSpec {
            region_id: "main".to_string(),
            kind: RegionKind::Sequence,
            node_ids: vec![
                "embed",
                "attn.0",
                "ffn.0",
                "layer.1",
                "rec.2",
                "res_add",
                "final_norm",
                "lm_head",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            state_ids: Vec::new(),
        }],
        states: Vec::new(),
        weights: vec![
            mk_weight("w.emb", b"emb", "emb.w", false),
            mk_weight("w.attn0", b"a0", "a0.w", true),
            mk_weight("w.ffn0", b"f0", "f0.w", true),
            mk_weight("w.l1", b"l1", "l1.w", true),
            mk_weight("w.rec2", b"r2", "r2.w", true),
            mk_weight("w.fn", b"fn", "fn.w", false),
            mk_weight("w.lm", b"lm", "lm.w", false),
        ],
        observers: Vec::new(),
        source_digests: BTreeMap::from([("base_content_sha256".to_string(), sha256_hex(b"a"))]),
    };

    let base_res_a = compile_and_run(
        &graph_a,
        BTreeMap::new(),
        Arc::new(base_model.clone()),
        Arc::clone(&backend),
        tokens,
    );
    for rec in &base_res_a.receipts {
        assert_eq!(rec.hit_count, 1);
        if rec.op == "ResidualAdd" {
            assert_eq!(rec.param_bytes_read, 0);
        } else {
            assert!(
                rec.param_bytes_read > 0,
                "compute op `{}` must record param_bytes_read > 0",
                rec.op
            );
        }
    }

    type PerturbCase = (
        &'static str,
        &'static [&'static str],
        fn(&mut HybridSecurityModel),
    );
    let cases: [PerturbCase; 7] = [
        ("embed", &[], |m| {
            m.embedding.table[3 * m.config.hidden_dim] += 0.25
        }),
        ("attn.0", &["embed"], |m| {
            m.gqa_blocks[0].1.o_proj.weight[0] += 0.25
        }),
        ("ffn.0", &["embed", "attn.0"], |m| {
            m.gqa_blocks[0].3.down_proj.weight[0] += 0.25
        }),
        ("layer.1", &["embed", "attn.0", "ffn.0"], |m| {
            m.gqa_blocks[1].1.o_proj.weight[0] += 0.25
        }),
        ("rec.2", &["embed", "attn.0", "ffn.0", "layer.1"], |m| {
            m.recurrent_blocks[0].1.out_proj_weight[0] += 0.25
        }),
        (
            "final_norm",
            &["embed", "attn.0", "ffn.0", "layer.1", "rec.2", "res_add"],
            |m| m.final_norm.weight[0] += 0.25,
        ),
        (
            "lm_head",
            &[
                "embed",
                "attn.0",
                "ffn.0",
                "layer.1",
                "rec.2",
                "res_add",
                "final_norm",
            ],
            |m| m.heads.lm_head.weight[0] += 0.25,
        ),
    ];
    for (target, expected_upstream, mutate_fn) in cases {
        let mut m = base_model.clone();
        mutate_fn(&mut m);
        let res = compile_and_run(
            &graph_a,
            BTreeMap::new(),
            Arc::new(m),
            Arc::clone(&backend),
            tokens,
        );
        let div = find_first_divergence(&base_res_a, &res).unwrap();
        assert_eq!(
            div.first_diff_node_id, target,
            "exact localization failed for `{target}`"
        );
        let exp_up: Vec<String> = expected_upstream.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(div.upstream_identical_nodes, exp_up);
        assert!(div.max_abs_diff > 0.0);
        assert_ne!(base_res_a.logits, res.logits);
    }

    // ResidualAdd single-scalar perturbation via 1-element ResidualDelta localizes to `res_add`.
    let res_add_ov = BTreeMap::from([(
        "res_add".to_string(),
        NodeOperatorOverride::ResidualDelta {
            operator_id: "perturb.res_add".to_string(),
            delta: vec![0.25],
            param_digest: sha256_hex(b"res-add-p"),
        },
    )]);
    let res_add_perturbed = compile_and_run(
        &graph_a,
        res_add_ov,
        Arc::new(base_model.clone()),
        Arc::clone(&backend),
        tokens,
    );
    let div_res_add = find_first_divergence(&base_res_a, &res_add_perturbed).unwrap();
    assert_eq!(div_res_add.first_diff_node_id, "res_add");
    assert_eq!(
        div_res_add.upstream_identical_nodes,
        vec!["embed", "attn.0", "ffn.0", "layer.1", "rec.2"]
    );

    // Mamba2 + FinalNormLmHead graph: single-param perturbation on each localizes cleanly!
    let mut graph_b = graph_a.clone();
    graph_b
        .nodes
        .retain(|n| n.stable_id != "final_norm" && n.stable_id != "lm_head");
    graph_b
        .nodes
        .iter_mut()
        .find(|n| n.stable_id == "rec.2")
        .unwrap()
        .op = "Mamba2".to_string();
    graph_b.nodes.push(mk_node(
        "final_norm_lm",
        "FinalNormLmHead",
        "main",
        None,
        &["h_res"],
        &[
            (
                "epilogue.post_mix_norm",
                hidden_port(h, NormStage::PostMixNorm),
            ),
            ("lm_logits", logits_port(v)),
        ],
        &["w.fn", "w.lm"],
        &[],
    ));
    graph_b.regions[0].node_ids = graph_b.nodes.iter().map(|n| n.stable_id.clone()).collect();
    let base_res_b = compile_and_run(
        &graph_b,
        BTreeMap::new(),
        Arc::new(base_model.clone()),
        Arc::clone(&backend),
        tokens,
    );
    let mut m_mamba = base_model.clone();
    m_mamba.recurrent_blocks[0].1.out_proj_weight[0] += 0.25;
    let res_mamba = compile_and_run(
        &graph_b,
        BTreeMap::new(),
        Arc::new(m_mamba),
        Arc::clone(&backend),
        tokens,
    );
    assert_eq!(
        find_first_divergence(&base_res_b, &res_mamba)
            .unwrap()
            .first_diff_node_id,
        "rec.2"
    );

    let mut m_fnlm = base_model.clone();
    m_fnlm.heads.lm_head.weight[0] += 0.25;
    let res_fnlm = compile_and_run(
        &graph_b,
        BTreeMap::new(),
        Arc::new(m_fnlm),
        Arc::clone(&backend),
        tokens,
    );
    let div_fnlm = find_first_divergence(&base_res_b, &res_fnlm).unwrap();
    assert_eq!(div_fnlm.first_diff_node_id, "final_norm_lm");
    assert!(div_fnlm.max_abs_diff > 0.0);

    // HybridBackbone & OpaqueNativeRegion: single-param & overlay perturbation changes both outputs!
    for backbone_op in ["HybridBackbone", "OpaqueNativeRegion"] {
        let g_bb = GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family: ComposeFamilyId::MicroSecHybrid,
            model_name: "tv-bb".to_string(),
            hidden_dim: h,
            vocab_size: v,
            max_context_len: 1_048_576,
            inputs: BTreeMap::from([("token_ids".to_string(), token_ids_port())]),
            outputs: BTreeMap::from([
                (
                    "epilogue.post_mix_norm".to_string(),
                    hidden_port(h, NormStage::PostMixNorm),
                ),
                ("lm_logits".to_string(), logits_port(v)),
            ]),
            nodes: vec![mk_node(
                "backbone",
                backbone_op,
                "main",
                Some(0),
                &["token_ids"],
                &[
                    (
                        "epilogue.post_mix_norm",
                        hidden_port(h, NormStage::PostMixNorm),
                    ),
                    ("lm_logits", logits_port(v)),
                ],
                &[],
                &[],
            )],
            regions: vec![RegionSpec {
                region_id: "main".to_string(),
                kind: RegionKind::Sequence,
                node_ids: vec!["backbone".to_string()],
                state_ids: Vec::new(),
            }],
            states: Vec::new(),
            weights: Vec::new(),
            observers: Vec::new(),
            source_digests: BTreeMap::from([(
                "base_content_sha256".to_string(),
                sha256_hex(b"bb"),
            )]),
        };
        let base_bb = compile_and_run(
            &g_bb,
            BTreeMap::new(),
            Arc::new(base_model.clone()),
            Arc::clone(&backend),
            tokens,
        );
        let mut m_bb = base_model.clone();
        m_bb.gqa_blocks[0].1.o_proj.weight[0] += 0.25;
        let pert_bb = compile_and_run(
            &g_bb,
            BTreeMap::new(),
            Arc::new(m_bb),
            Arc::clone(&backend),
            tokens,
        );
        assert_eq!(
            find_first_divergence(&base_bb, &pert_bb)
                .unwrap()
                .first_diff_node_id,
            "backbone"
        );
        assert_ne!(base_bb.logits, pert_bb.logits);

        // Overlay on HybridBackbone/OpaqueNativeRegion must also propagate into recomputed logits!
        let ov_bb = BTreeMap::from([(
            "backbone".to_string(),
            NodeOperatorOverride::AffinePerturbation {
                operator_id: format!("ov.{backbone_op}"),
                scale: 1.0,
                bias: 0.5,
                param_digest: sha256_hex(backbone_op.as_bytes()),
            },
        )]);
        let pert_ov_bb = compile_and_run(
            &g_bb,
            ov_bb,
            Arc::new(base_model.clone()),
            Arc::clone(&backend),
            tokens,
        );
        assert_ne!(base_bb.final_hidden, pert_ov_bb.final_hidden);
        assert_ne!(base_bb.logits, pert_ov_bb.logits);
    }
}

#[test]
fn tv06_missing_required_output_fails_closed_at_runtime() {
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let base_graph = decomposed_tier0_graph(&model);
    let verified = verify_graph(&base_graph).unwrap();
    let mut plan = HybridExecutionPlan::compile(
        &verified,
        None,
        &CompileOptions::default(),
        &registry,
        &HybridRuntimeBindings::native_all_for_graph(&base_graph),
    )
    .unwrap();

    // Forge a plan requiring a non-produced active output while keeping digests self-consistent.
    plan.active_outputs
        .push("unproduced_required_out".to_string());
    plan.coverage
        .active_outputs
        .push("unproduced_required_out".to_string());
    plan.binding_digest = compute_binding_digest(&plan.coverage, &plan.compiled_operator_bindings);
    plan.plan_digest = compute_plan_digest(
        &plan.semantic_digest,
        &plan.effective_backend,
        &plan.active_outputs,
        plan.need_logits,
        plan.need_final_hidden,
        plan.skipped_lm_head,
        &plan.coverage,
        &plan.binding_digest,
        &plan.edited_node_ids,
        plan.baseline_graph_digest.as_deref(),
    );

    let mut exec = HybridCpuExecutor::new(verified, plan, BTreeMap::new(), model, backend);
    assert_eq!(
        exec.execute_step(&[3, 7]).unwrap_err().compose_code(),
        Some(ComposeErrorCode::PortSemantics)
    );
    assert_eq!(exec.committed_state().materialized_len, 0);
}

#[test]
fn g2_bound_readonly_jev_mor_head_and_gated_writeback_execute_cleanly() {
    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let h_dim = model.config.hidden_dim;

    let mut g = decomposed_tier0_graph(&model);
    let wb_node_id = "wb.epilogue".to_string();
    let jev_node_id = "head.jev_mor".to_string();

    g.nodes.push(NodeSpec {
        stable_id: wb_node_id.clone(),
        op: "ZeroInitGatedWriteback".to_string(),
        op_version: 1,
        region_id: "region.epilogue".to_string(),
        physical_layer: Some(1),
        inputs: vec!["epilogue.post_mix_norm".to_string()],
        outputs: vec!["wb_hidden".to_string()],
        input_ports: BTreeMap::from([(
            "epilogue.post_mix_norm".to_string(),
            hidden_port(h_dim, NormStage::PostMixNorm),
        )]),
        output_ports: BTreeMap::from([(
            "wb_hidden".to_string(),
            hidden_port(h_dim, NormStage::PostMixNorm),
        )]),
        effects: Vec::new(),
        params: Vec::new(),
        attrs: BTreeMap::from([
            ("initial_gate_zero".to_string(), "true".to_string()),
            (
                "target_site".to_string(),
                "epilogue.post_mix_norm".to_string(),
            ),
            ("pass".to_string(), "1".to_string()),
        ]),
    });
    g.nodes.push(NodeSpec {
        stable_id: jev_node_id.clone(),
        op: "ReadOnlyHead".to_string(),
        op_version: 1,
        region_id: "region.epilogue".to_string(),
        physical_layer: Some(1),
        inputs: vec!["wb_hidden".to_string()],
        outputs: vec!["jev_probs".to_string()],
        input_ports: BTreeMap::from([(
            "wb_hidden".to_string(),
            hidden_port(h_dim, NormStage::PostMixNorm),
        )]),
        output_ports: BTreeMap::from([("jev_probs".to_string(), logits_port(2))]),
        effects: Vec::new(),
        params: Vec::new(),
        attrs: BTreeMap::from([("head_bundle_sha256".to_string(), "a".repeat(64))]),
    });
    g.outputs.remove("lm_logits");
    g.outputs.insert("jev_probs".to_string(), logits_port(2));

    let verified = verify_graph(&g).unwrap();
    let mut mor = JevMoRDecisionHead::try_new_zero_init(h_dim, 2, 1.0, 0.5).unwrap();
    for e in 0..8 {
        mor.expert_bias[e * 2] = 2.0;
        mor.expert_bias[e * 2 + 1] = -2.0;
    }
    let bundle = mor
        .to_head_bundle(
            "jev-mor-g2",
            "a".repeat(64),
            "b".repeat(64),
            "c".repeat(64),
            "g2",
        )
        .unwrap();
    let wb = LoopPassAwareWriteback {
        writeback_id: "wb.g2".to_string(),
        site_id: WritebackSiteId {
            layer: 1,
            pass: 1,
            site_name: "epilogue.post_mix_norm".to_string(),
        },
        gate_scalar: 0.0,
        delta: vec![1.0; h_dim],
        pass_only_once: true,
    };

    let mut bindings = HybridRuntimeBindings::native_all_for_graph(&g);
    bindings.edited_operators.insert(
        wb_node_id,
        NodeOperatorOverride::BoundGatedWriteback {
            operator_id: "op.wb.g2".to_string(),
            writeback: wb,
            param_digest: "d".repeat(64),
        },
    );
    bindings.edited_operators.insert(
        jev_node_id,
        NodeOperatorOverride::BoundReadOnlyHead {
            operator_id: "op.jev.g2".to_string(),
            head: Box::new(bundle),
            candidate_embeddings: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            param_digest: "e".repeat(64),
        },
    );

    let opts = CompileOptions {
        need_logits: false,
        ..CompileOptions::default()
    };
    let plan = HybridExecutionPlan::compile(&verified, None, &opts, &registry, &bindings).unwrap();
    assert!(plan.skipped_lm_head);
    let mut exec =
        HybridCpuExecutor::new(verified, plan, bindings.edited_operators, model, backend);
    let res = exec.execute_step(&[3, 7]).unwrap();
    assert_eq!(res.lm_head_invocations, 0);
    let probs = res.named_outputs.get("jev_probs").unwrap();
    assert_eq!(probs.len(), 2);
    assert!(probs[0] > 0.95);
    assert!(
        res.receipts
            .iter()
            .any(|r| r.kernel_kind == ExecutionKernelKind::CpuReadOnlyHead)
    );
    assert!(
        res.receipts
            .iter()
            .any(|r| r.kernel_kind == ExecutionKernelKind::CpuWritebackGate)
    );
}

#[test]
fn d06_two_input_cross_model_bridge_executes_on_cpu_and_rejects_gpu_or_causal_leak() {
    use tensvode_model_head::{GatedLowRankBridgeKernel, SpanAlignmentSpec};
    use tensvode_model_ir::{
        BackendSelection, BackendTarget, ObservationSiteContract, PatchOp, PatchSet,
        TV_COMPOSE_SCHEMA_V1,
    };

    let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
    let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
    let registry = OpRegistry::default_catalog();
    let h_dim = model.config.hidden_dim;
    let base_graph = decomposed_tier0_graph(&model);

    // 1. `AttachCrossBridge` wires BOTH `[target_site, source_site]` as real SSA inputs.
    let patched = apply_patch_set(
        &base_graph,
        &PatchSet {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            patch_id: "d06-cross-bridge".to_string(),
            ops: vec![PatchOp::AttachCrossBridge {
                bridge_id: "jam_bridge".to_string(),
                source_model_sha256: "8".repeat(64),
                source_site: "jam.world.delta".to_string(),
                target_site: "epilogue.post_mix_norm".to_string(),
                rank: 4,
                trainable: true,
            }],
        },
    )
    .unwrap();
    let mut g = patched;
    g.outputs.insert(
        "jam_bridge.projected".to_string(),
        g.nodes
            .iter()
            .find(|n| n.stable_id == "jam_bridge")
            .unwrap()
            .output_ports["jam_bridge.projected"]
            .clone(),
    );
    let bridge_node = g
        .nodes
        .iter()
        .find(|n| n.stable_id == "jam_bridge")
        .unwrap();
    assert_eq!(
        bridge_node.inputs,
        vec![
            "epilogue.post_mix_norm".to_string(),
            "jam.world.delta".to_string()
        ]
    );
    let verified = verify_graph(&g).unwrap();

    let src_contract = ObservationSiteContract::from_runtime_feature_mode(
        "8".repeat(64),
        "jam.world.delta",
        384,
        6,
        1,
        "cpu",
    )
    .unwrap();
    let tgt_contract = ObservationSiteContract::from_runtime_feature_mode(
        "a".repeat(64),
        "epilogue.post_mix_norm",
        h_dim,
        2,
        1,
        "cpu",
    )
    .unwrap();
    let alignment = SpanAlignmentSpec {
        source_span: (0, 2),
        target_span: (0, 2),
        source_digest: "8".repeat(64),
        target_digest: "a".repeat(64),
        source_site: "jam.world.delta".to_string(),
        target_site: "epilogue.post_mix_norm".to_string(),
        device: "cpu".to_string(),
        precision: "fp32".to_string(),
        coverage_ratio: 1.0,
    };
    let mut bridge_zero =
        GatedLowRankBridgeKernel::try_new_zero_gate(384, h_dim, 4, 20261225).unwrap();
    let ext_a: Vec<f32> = (0..(2 * 384))
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let ext_b: Vec<f32> = (0..(2 * 384))
        .map(|i| ((i as f32) * 0.031).cos() * 0.7)
        .collect();

    // 2. At `gate == 0.0`, bridged output is bit-for-bit identical to `epilogue.post_mix_norm`.
    let mut b_zero = HybridRuntimeBindings::native_all_for_graph(&g);
    b_zero.edited_operators.insert(
        "jam_bridge".to_string(),
        NodeOperatorOverride::BoundCrossBridge {
            operator_id: "op.jam.bridge".to_string(),
            bridge: bridge_zero.clone(),
            alignment: alignment.clone(),
            source_contract: src_contract.clone(),
            target_contract: tgt_contract.clone(),
            external_source_activation: Some(ext_a.clone()),
            param_digest: "9".repeat(64),
        },
    );
    let opts = CompileOptions {
        need_logits: false,
        ..CompileOptions::default()
    };
    let plan_zero =
        HybridExecutionPlan::compile(&verified, None, &opts, &registry, &b_zero).unwrap();
    let mut exec_zero = HybridCpuExecutor::new(
        verified.clone(),
        plan_zero,
        b_zero.edited_operators,
        model.clone(),
        backend.clone(),
    );
    let res_zero = exec_zero.execute_step(&[3, 7]).unwrap();
    assert_eq!(
        res_zero.named_outputs["jam_bridge.projected"],
        res_zero.final_hidden.as_ref().unwrap().as_slice()
    );

    // 3. Opening `gate = 0.75` changes output AND changing `source_site` activation changes output!
    bridge_zero.gate = 0.75;
    let run_with_src = |src_vec: Vec<f32>| -> Vec<f32> {
        let mut b = HybridRuntimeBindings::native_all_for_graph(&g);
        b.edited_operators.insert(
            "jam_bridge".to_string(),
            NodeOperatorOverride::BoundCrossBridge {
                operator_id: "op.jam.bridge".to_string(),
                bridge: bridge_zero.clone(),
                alignment: alignment.clone(),
                source_contract: src_contract.clone(),
                target_contract: tgt_contract.clone(),
                external_source_activation: Some(src_vec),
                param_digest: "9".repeat(64),
            },
        );
        let p = HybridExecutionPlan::compile(&verified, None, &opts, &registry, &b).unwrap();
        let mut ex = HybridCpuExecutor::new(
            verified.clone(),
            p,
            b.edited_operators,
            model.clone(),
            backend.clone(),
        );
        let r = ex.execute_step(&[3, 7]).unwrap();
        assert!(
            r.receipts
                .iter()
                .any(|rec| rec.kernel_kind == ExecutionKernelKind::CpuCrossBridge)
        );
        r.named_outputs["jam_bridge.projected"].clone()
    };
    let out_a = run_with_src(ext_a.clone());
    let out_b = run_with_src(ext_b);
    assert_ne!(out_a, *res_zero.final_hidden.as_ref().unwrap());
    assert_ne!(
        out_a, out_b,
        "CrossModelBridge must depend on source_site input"
    );

    // 4. Negative control A: requesting GPU backend (`Cuda` or `Metal`) fails closed with `BackendCap`!
    for gpu_target in [BackendTarget::Cuda { tp: 1 }, BackendTarget::Metal] {
        let gpu_opts = CompileOptions {
            backend_selection: BackendSelection {
                target: gpu_target,
                allow_fallback: false,
            },
            available_backends: vec!["cpu".to_string(), "cuda".to_string(), "metal".to_string()],
            need_logits: false,
            ..CompileOptions::default()
        };
        let mut b = HybridRuntimeBindings::native_all_for_graph(&g);
        b.edited_operators.insert(
            "jam_bridge".to_string(),
            NodeOperatorOverride::BoundCrossBridge {
                operator_id: "op.jam.bridge".to_string(),
                bridge: bridge_zero.clone(),
                alignment: alignment.clone(),
                source_contract: src_contract.clone(),
                target_contract: tgt_contract.clone(),
                external_source_activation: Some(ext_a.clone()),
                param_digest: "9".repeat(64),
            },
        );
        assert_eq!(
            HybridExecutionPlan::compile(&verified, None, &gpu_opts, &registry, &b)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
        assert_eq!(
            compile_inference(&verified, &gpu_opts)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
    }

    // 5. Negative control B: future-leaking `source_span` (`source_end > target_end`) fails closed!
    let mut bad_align = alignment;
    bad_align.source_span = (0, 3);
    let mut b_leak = HybridRuntimeBindings::native_all_for_graph(&g);
    b_leak.edited_operators.insert(
        "jam_bridge".to_string(),
        NodeOperatorOverride::BoundCrossBridge {
            operator_id: "op.jam.bridge".to_string(),
            bridge: bridge_zero,
            alignment: bad_align,
            source_contract: src_contract,
            target_contract: tgt_contract,
            external_source_activation: Some(ext_a),
            param_digest: "9".repeat(64),
        },
    );
    assert!(HybridExecutionPlan::compile(&verified, None, &opts, &registry, &b_leak).is_err());
}
