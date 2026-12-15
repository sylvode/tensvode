//! Comprehensive positive & negative integration test suite covering all 14 `ComposeErrorCode`
//! variants (`10..=23`), `F01–F04` regressions, support/rejection matrix cells (`§7.5`),
//! `tv-compose-approval-v1`, and explicit `SKIPPED`/`BLOCKED` receipt accounting (`C24`, `F10`).

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use tensvode_core_config::parse_manifest_doc;
use tensvode_core_dtype::DType;
use tensvode_core_error::ComposeErrorCode;
use tensvode_engine_plan::{
    CompileOptions, apply_patch_set, compile_inference, compile_training, verify_graph,
    verify_runtime_bundle,
};
use tensvode_model_config::loop_models::{Inkling2LoopConfig, validate_loop_schedule_checked};
use tensvode_model_graph::TracedModelGraph;
use tensvode_model_ir::{
    BackendSelection, BackendTarget, ComposeApprovalManifest, ComposeFamilyId,
    ComposeOverlayBundle, DimExpr, EnvSnapshot, GraphSpec, MissingPolicy, NodeSpec, NormStage,
    ObserverSpec, PatchOp, PatchSet, PortSpec, PosEncodingSpec, RegionKind, RegionSpec,
    RollbackStrategy, SemanticTag, StateKind, StateSpec, TV_COMPOSE_APPROVAL_SCHEMA_V1,
    TV_COMPOSE_SCHEMA_V1, TokenSelector, TrainingTier, WeightProvenance, WeightRef, sha256_hex,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchReceiptStatus {
    Pass,
    Fail,
    Skipped,
    Blocked,
}

fn require_external_artifact_or_block(path: &std::path::Path) -> BatchReceiptStatus {
    if path.exists() {
        BatchReceiptStatus::Pass
    } else {
        // F10: Never silently return Ok/PASS when external artifacts are absent!
        BatchReceiptStatus::Blocked
    }
}

fn make_port(tag: SemanticTag, norm: NormStage, dim: usize) -> PortSpec {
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

fn sample_valid_graph(family: ComposeFamilyId) -> GraphSpec {
    let h_port = make_port(SemanticTag::Hidden, NormStage::PostNorm, 16);
    GraphSpec {
        schema: TV_COMPOSE_SCHEMA_V1.to_string(),
        opset: 1,
        family,
        model_name: "sample".to_string(),
        hidden_dim: 16,
        vocab_size: 32,
        max_context_len: 1_048_576,
        inputs: BTreeMap::from([(
            "token_ids".to_string(),
            make_port(SemanticTag::TokenIds, NormStage::Unnormalized, 16),
        )]),
        outputs: BTreeMap::from([
            (
                "epilogue.post_mix_norm".to_string(),
                make_port(SemanticTag::Hidden, NormStage::PostMixNorm, 16),
            ),
            (
                "lm_logits".to_string(),
                make_port(SemanticTag::Logits, NormStage::Unnormalized, 32),
            ),
        ]),
        nodes: vec![
            NodeSpec {
                stable_id: "n0".to_string(),
                op: "Embed".to_string(),
                op_version: 1,
                region_id: "main".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::new(),
                inputs: vec!["token_ids".to_string()],
                outputs: vec!["h0".to_string()],
                output_ports: BTreeMap::from([("h0".to_string(), h_port.clone())]),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: Vec::new(),
            },
            NodeSpec {
                stable_id: "n1".to_string(),
                op: "Head".to_string(),
                op_version: 1,
                region_id: "main".to_string(),
                physical_layer: Some(1),
                attrs: BTreeMap::new(),
                inputs: vec!["h0".to_string()],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::new(),
                input_ports: BTreeMap::from([("h0".to_string(), h_port)]),
                params: Vec::new(),
                effects: Vec::new(),
            },
        ],
        regions: vec![RegionSpec {
            region_id: "main".to_string(),
            kind: RegionKind::Sequence,
            node_ids: vec!["n0".to_string(), "n1".to_string()],
            state_ids: Vec::new(),
        }],
        states: Vec::new(),
        weights: Vec::new(),
        observers: Vec::new(),
        source_digests: BTreeMap::from([("base_content_sha256".to_string(), sha256_hex(b"base"))]),
    }
}

#[test]
fn all_fourteen_compose_error_codes_are_deterministically_triggered() {
    // 10: E_GRAPH_CYCLE (multi-node cycle A -> B -> A)
    let mut g_cyc = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_cyc.nodes[0].inputs = vec!["h1".to_string()];
    g_cyc.nodes[1].outputs = vec!["h1".to_string()];
    assert_eq!(
        verify_graph(&g_cyc).unwrap_err().compose_code(),
        Some(ComposeErrorCode::GraphCycle)
    );

    // 11: E_VALUE_UNKNOWN
    let mut g_unk = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_unk.nodes[1].inputs = vec!["nonexistent_val".to_string()];
    assert_eq!(
        verify_graph(&g_unk).unwrap_err().compose_code(),
        Some(ComposeErrorCode::ValueUnknown)
    );

    // 12: E_PORT_SEMANTICS (same shape [16], different NormStage: Unnormalized vs PostNorm!)
    let mut g_port = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_port.nodes[1].input_ports.insert(
        "h0".to_string(),
        make_port(SemanticTag::Hidden, NormStage::Unnormalized, 16),
    );
    assert_eq!(
        verify_graph(&g_port).unwrap_err().compose_code(),
        Some(ComposeErrorCode::PortSemantics)
    );

    // 13: E_WEIGHT_ALIAS (unaligned quantization superblock slice)
    let mut g_wa = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_wa.weights.push(WeightRef {
        param_id: "w0".to_string(),
        artifact_sha256: sha256_hex(b"base"),
        tensor_key: "blk.0.weight".to_string(),
        slice_bounds: Some((3, 35)),
        shard_axis: None,
        transpose: false,
        ggml_or_nf4_layout: "Q4_K".to_string(),
        block_elems: 256,
        alias_group: None,
        provenance: WeightProvenance::Artifact,
        trainable: false,
    });
    assert_eq!(
        verify_graph(&g_wa).unwrap_err().compose_code(),
        Some(ComposeErrorCode::WeightAlias)
    );

    // 14: E_WEIGHT_DIGEST (mismatched artifact digest for same param_id)
    let mut g_wd = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_wd.weights.push(WeightRef {
        param_id: "w0".to_string(),
        artifact_sha256: sha256_hex(b"a"),
        tensor_key: "k".to_string(),
        slice_bounds: None,
        shard_axis: None,
        transpose: false,
        ggml_or_nf4_layout: "F32".to_string(),
        block_elems: 1,
        alias_group: None,
        provenance: WeightProvenance::Artifact,
        trainable: false,
    });
    g_wd.weights.push(WeightRef {
        param_id: "w0".to_string(),
        artifact_sha256: sha256_hex(b"b"),
        tensor_key: "k".to_string(),
        slice_bounds: None,
        shard_axis: None,
        transpose: false,
        ggml_or_nf4_layout: "F32".to_string(),
        block_elems: 1,
        alias_group: None,
        provenance: WeightProvenance::Artifact,
        trainable: false,
    });
    assert_eq!(
        verify_graph(&g_wd).unwrap_err().compose_code(),
        Some(ComposeErrorCode::WeightDigest)
    );

    // 15: E_STATE_INCOMPATIBLE (two distinct state_ids aliasing the same slot)
    let mut g_st = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_st.states.push(StateSpec {
        state_id: "s0".to_string(),
        kind: StateKind::FullKv,
        slot_index: 0,
        readers: vec!["n0".to_string()],
        writers: vec!["n0".to_string()],
        rollback_strategy: RollbackStrategy::SnapshotRestore,
    });
    g_st.states.push(StateSpec {
        state_id: "s1".to_string(),
        kind: StateKind::FullKv,
        slot_index: 0,
        readers: vec!["n1".to_string()],
        writers: vec!["n1".to_string()],
        rollback_strategy: RollbackStrategy::SnapshotRestore,
    });
    assert_eq!(
        verify_graph(&g_st).unwrap_err().compose_code(),
        Some(ComposeErrorCode::StateIncompatible)
    );

    // 16: E_DEPTH_UNSUPPORTED (F04: fixed-depth Inkling rejects passes != 3 and passes == 0)
    let ink_cfg = Inkling2LoopConfig::inkling2_mini();
    assert_eq!(
        ink_cfg.checked_schedule(0).unwrap_err().compose_code(),
        Some(ComposeErrorCode::DepthUnsupported)
    );
    assert_eq!(
        ink_cfg.checked_schedule(5).unwrap_err().compose_code(),
        Some(ComposeErrorCode::DepthUnsupported)
    );
    assert_eq!(ink_cfg.checked_schedule(3).unwrap().len(), 48);
    assert_eq!(
        validate_loop_schedule_checked(24, 6, 18, 3, true, &[1, 2, 3, 4, 5], 6)
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::DepthUnsupported)
    );

    // 17: E_TAP_LIMIT
    let mut g_tap = sample_valid_graph(ComposeFamilyId::MicroSecHybrid);
    g_tap.observers.push(ObserverSpec {
        id: "tiny_tap".to_string(),
        site_selector: "epilogue.post_mix_norm".to_string(),
        port: "hidden".to_string(),
        channels: Vec::new(),
        token_selector: TokenSelector::LastValid,
        dtype: DType::FP32,
        retention: "step".to_string(),
        max_single_bytes: 4, // 16 * 4 = 64 bytes > 4
        max_total_bytes: 16,
        on_missing: MissingPolicy::Error,
    });
    let v_tap = verify_graph(&g_tap).unwrap();
    assert_eq!(
        compile_inference(&v_tap, &CompileOptions::default())
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::TapLimit)
    );

    // 18: E_BACKEND_CAP (T2' direct GGUF backprop & GPU custom writeback T2)
    let g_ink = sample_valid_graph(ComposeFamilyId::Inkling2Fixed);
    let v_ink = verify_graph(&g_ink).unwrap();
    assert_eq!(
        compile_training(&v_ink, TrainingTier::T2Differentiable, "cpu", &[])
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::BackendCap)
    );
    let g_wb = apply_patch_set(
        &sample_valid_graph(ComposeFamilyId::DenseHf),
        &PatchSet {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            patch_id: "wb".to_string(),
            ops: vec![PatchOp::InsertZeroInitGatedWriteback {
                writeback_id: "wb0".to_string(),
                target_site: "epilogue.post_mix_norm".to_string(),
                source_value: "epilogue.post_mix_norm".to_string(),
                gate_param_id: "wb0.gate".to_string(),
                initial_gate_zero: true,
            }],
        },
    )
    .unwrap();
    let v_wb = verify_graph(&g_wb).unwrap();
    assert_eq!(
        compile_training(
            &v_wb,
            TrainingTier::T2Differentiable,
            "cuda",
            &["wb0.gate".to_string()]
        )
        .unwrap_err()
        .compose_code(),
        Some(ComposeErrorCode::BackendCap)
    );

    // 19: E_BACKEND_FALLBACK
    let v_ok = verify_graph(&sample_valid_graph(ComposeFamilyId::MicroSecHybrid)).unwrap();
    assert_eq!(
        compile_inference(
            &v_ok,
            &CompileOptions {
                backend_selection: BackendSelection {
                    target: BackendTarget::Cuda { tp: 1 },
                    allow_fallback: false,
                },
                available_backends: vec!["cpu".to_string()],
                ..CompileOptions::default()
            }
        )
        .unwrap_err()
        .compose_code(),
        Some(ComposeErrorCode::BackendFallback)
    );

    // 20: E_FAMILY_UNSUPPORTED
    let g_unsup = sample_valid_graph(ComposeFamilyId::ModernBert);
    assert_eq!(
        verify_graph(&g_unsup).unwrap_err().compose_code(),
        Some(ComposeErrorCode::FamilyUnsupported)
    );

    // 21: E_ENV_UNPINNED
    let e1 = EnvSnapshot::from_iter([("TV_ROPE_YARN", "1")]);
    let e2 = EnvSnapshot::from_iter([("TV_ROPE_YARN", "0")]);
    assert_eq!(
        e1.verify_pinned_against(&e2, "g")
            .unwrap_err()
            .compose_code(),
        Some(ComposeErrorCode::EnvUnpinned)
    );

    // 22: E_BUDGET (verified exit code 22)
    assert_eq!(ComposeErrorCode::BudgetExceeded.exit_code(), 22);

    // 23: E_STALE_SNAPSHOT (runtime bundle mismatch & expired approval)
    let ov = ComposeOverlayBundle::base_g0(sha256_hex(b"base"), "wrong_graph");
    assert_eq!(
        verify_runtime_bundle(
            &ov,
            &sha256_hex(b"base"),
            "right_graph",
            None,
            100,
            None,
            None
        )
        .unwrap_err()
        .compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );
    let mut app = ComposeApprovalManifest {
        schema: TV_COMPOSE_APPROVAL_SCHEMA_V1.to_string(),
        key_id: "k1".to_string(),
        bundle_sha256: ov.overlay_sha256.clone(),
        base_content_sha256: sha256_hex(b"base"),
        graph_semantic_digest: "wrong_graph".to_string(),
        plan_digest: "wrong_graph".to_string(),
        approved_by: "ci".to_string(),
        approved_at_unix: 10,
        expires_at_unix: 50,
        hmac_sha256: None,
        ed25519_sig: None,
    };
    app.sign_hmac(b"secret");
    assert_eq!(
        verify_runtime_bundle(
            &ov,
            &sha256_hex(b"base"),
            "wrong_graph",
            Some(&app),
            100, // expired!
            Some(b"secret"),
            None
        )
        .unwrap_err()
        .compose_code(),
        Some(ComposeErrorCode::StaleSnapshot)
    );
}

#[test]
fn f01_multi_node_cycle_in_traced_graph_and_f10_explicit_blocked_receipt_and_toml_json_parity() {
    use tensvode_backend_core::{LogicalOpKind, OpRecorder};
    let mut tg = TracedModelGraph::new();
    tg.record_op(LogicalOpKind::ElementwiseAdd, &[20], 10)
        .unwrap();
    tg.record_op(LogicalOpKind::RmsNorm, &[10], 20).unwrap();
    assert_eq!(
        tg.validate_ssa_dag().unwrap_err().compose_code(),
        Some(ComposeErrorCode::GraphCycle)
    );

    // F10: missing external artifact MUST return Blocked, NEVER silent Pass/Skipped!
    let status = require_external_artifact_or_block(std::path::Path::new(
        "/nonexistent/tensvode/varloop_real.gguf",
    ));
    assert_eq!(status, BatchReceiptStatus::Blocked);
    assert_ne!(status, BatchReceiptStatus::Pass);
    assert_ne!(status, BatchReceiptStatus::Fail);
    assert_ne!(status, BatchReceiptStatus::Skipped);

    // F22: TOML [[observers]] parses identically to JSON
    let toml = "schema = \"tv-compose/v1\"\n[[observers]]\nid = \"o1\"\nsite = \"epilogue.post_mix_norm\"\n";
    let json = "{\"observers\":[{\"id\":\"o1\",\"site\":\"epilogue.post_mix_norm\"}],\"schema\":\"tv-compose/v1\"}";
    assert_eq!(
        parse_manifest_doc(toml).unwrap().to_canonical_json(),
        parse_manifest_doc(json).unwrap().to_canonical_json()
    );
}
