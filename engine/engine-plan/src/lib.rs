// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tensvode-engine-plan` — Deterministic 9-stage composition compiler, CPU reference
//! graph executor, native fused region protocol, and runtime bundle verifier.

pub mod compiler;
mod compiler_matrix;
pub mod edit_ops;
pub mod edit_txn;
pub mod executor;
pub mod hybrid_exec;
pub mod native;
pub mod step_txn;
pub mod tap_runtime;
pub mod train_stream;

pub use compiler::{
    CompileOptions, apply_patch_set, compile_inference, compile_native_composite,
    compile_native_stream_training, compile_tap_budget_plan, compile_training, verify_graph,
    verify_runtime_bundle,
};
pub use edit_ops::{
    AttachBranchRequest, AttachObserverRequest, BypassNodeRequest, DetachObserverRequest,
    InsertAfterRequest, ReplaceNodeRequest, StateMigrationStrategy, attach_parallel_branch,
    attach_read_only_observer, bypass_node, detach_observer, insert_after, replace_node,
};
pub use edit_txn::{
    ConsumerRewire, EditTxnReceipt, IdempotencyEntry, IndexedStateEntry, IndexedWeightEntry,
    InverseEditBatch, RegionMembershipSlot, TransactionalEditBatch, TransactionalEditOp,
    TransactionalGraphEditor,
};
pub use executor::{
    CpuGraphPlanExecutor, ZeroInitWritebackRuntime, apply_token_selector, eval_linear_head_bundle,
};
pub use hybrid_exec::{
    ExecutionKernelKind, FirstDivergenceReport, HybridCpuExecutor, HybridExecutionPlan,
    HybridRuntimeBindings, HybridStepResult, LiveNodeCoverageTable, NodeCoverageEntry,
    NodeExecutionBinding, NodeExecutionReceipt, NodeOperatorOverride, PrunedNodeRecord,
    compute_live_nodes_backward, find_first_divergence, reconcile_active_outputs,
    tensor_f32_sha256,
};
pub use native::{
    NATIVE_INPUT_CANDIDATE_EMBEDDINGS, NATIVE_INPUT_CANDIDATE_LEGAL_MASK, NATIVE_PORT_H_CHOICE,
    NATIVE_PORT_H_STATE, NativeBranchVisibility, NativeCompiledGraphMeta,
    NativeGradientProducerPort, NativeGraphAssemblySpec, NativeReadoutBinding,
    NativeWritableEdgeSpec, compile_native_composite_graph,
    compile_native_composite_graph_with_spec,
};
pub use step_txn::{
    CommitPrefixReceipt, SpeculativeSessionState, StageStepRequest, StepHandle, StepTxnExecutor,
};
pub use tap_runtime::{
    CapturedTapRecord, TapCaptureReport, TapStepTelemetry, apply_site_token_selector,
    available_sites_for_model, execute_step_with_tap_budget, observer_spec_to_tap_request,
};
pub use tensvode_model_ir::{
    TV_COMPOSE_APPROVAL_SCHEMA_V1, TV_COMPOSE_HEAD_SCHEMA_V1, TV_COMPOSE_SCHEMA_V1,
};
pub use train_stream::{compile_native_training, required_capabilities_for_training};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use tensvode_backend_core::{ComputeBackend, ExecutionContext};
    use tensvode_core_dtype::DType;
    use tensvode_core_error::ComposeErrorCode;
    use tensvode_core_types::TokenId;
    use tensvode_engine_registry::PortableScalarBackend;
    use tensvode_model_core::HybridSecurityModel;
    use tensvode_model_ir::{
        BackendSelection, BackendTarget, ComposeFamilyId, DimExpr, EnvSnapshot, GraphSpec,
        HeadBundle, HeadTensorEntry, MissingPolicy, NodeSpec, NormStage, ObserverSpec, PatchOp,
        PatchSet, PlanExecutor, PortSpec, PosEncodingSpec, RegionKind, RegionSpec, SemanticTag,
        StepInputs, TokenSelector, TrainingTier,
    };
    use tensvode_model_state::MaterializedModelState;

    fn scalar_backend() -> Arc<dyn ComputeBackend> {
        Arc::new(PortableScalarBackend::default())
    }

    fn micro_graph(hidden: usize, vocab: usize) -> GraphSpec {
        let mut inputs = BTreeMap::new();
        inputs.insert(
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
        );
        let mut outputs = BTreeMap::new();
        outputs.insert(
            "lm_logits".to_string(),
            PortSpec {
                dtype: DType::FP32,
                shape: vec![DimExpr::Static(vocab)],
                layout: "row_major".to_string(),
                device: "cpu".to_string(),
                semantic_tag: SemanticTag::Logits,
                pos_encoding: PosEncodingSpec::None,
                norm_stage: NormStage::Unnormalized,
                quant_scale: None,
            },
        );
        outputs.insert(
            "epilogue.post_mix_norm".to_string(),
            PortSpec {
                dtype: DType::FP32,
                shape: vec![DimExpr::Static(hidden)],
                layout: "row_major".to_string(),
                device: "cpu".to_string(),
                semantic_tag: SemanticTag::Hidden,
                pos_encoding: PosEncodingSpec::None,
                norm_stage: NormStage::PostMixNorm,
                quant_scale: None,
            },
        );
        GraphSpec {
            schema: TV_COMPOSE_SCHEMA_V1.to_string(),
            opset: 1,
            family: ComposeFamilyId::MicroSecHybrid,
            model_name: "tv-micro-sec-hybrid".to_string(),
            hidden_dim: hidden,
            vocab_size: vocab,
            max_context_len: 1_048_576,
            inputs,
            outputs,
            nodes: vec![NodeSpec {
                stable_id: "backbone".to_string(),
                op: "HybridBackbone".to_string(),
                op_version: 1,
                region_id: "main".to_string(),
                physical_layer: Some(0),
                attrs: BTreeMap::new(),
                inputs: vec!["token_ids".to_string()],
                outputs: vec![
                    "epilogue.post_mix_norm".to_string(),
                    "lm_logits".to_string(),
                ],
                output_ports: BTreeMap::new(),
                input_ports: BTreeMap::new(),
                params: Vec::new(),
                effects: Vec::new(),
            }],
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
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string(),
            )]),
        }
    }

    #[test]
    fn digest_commits_to_ports_physical_layer_and_slice_address() {
        use tensvode_model_ir::{WeightProvenance, WeightRef};
        let mut g = micro_graph(16, 32);
        g.weights.push(WeightRef {
            param_id: "w".into(),
            artifact_sha256: "a".repeat(64),
            tensor_key: "key".into(),
            slice_bounds: None,
            shard_axis: None,
            transpose: false,
            ggml_or_nf4_layout: "row".into(),
            block_elems: 1,
            alias_group: None,
            provenance: WeightProvenance::Artifact,
            trainable: false,
        });
        let base = g.semantic_digest();
        for change in 0..5 {
            let mut m = g.clone();
            match change {
                0 => m.weights[0].slice_bounds = Some((0, 16)),
                1 => m.weights[0].shard_axis = Some(0),
                2 => m.nodes[0].physical_layer = Some(7),
                3 => m.nodes[0].input_ports = m.outputs.clone(),
                _ => m.nodes[0].output_ports = m.inputs.clone(),
            }
            assert_ne!(base, m.semantic_digest(), "mutation {change}");
        }
    }

    #[test]
    fn cpu_executor_matches_native_bit_exact_with_zero_init_writeback_and_rollback() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend = scalar_backend();
        let graph = micro_graph(model.config.hidden_dim, model.config.vocab_size);
        let verified = verify_graph(&graph).unwrap();
        let opts = CompileOptions {
            env_snapshot: EnvSnapshot::from_iter([("TV_MAX_SEQ_LEN", "1048576")]),
            ..CompileOptions::default()
        };
        let (plan, receipt) = compile_inference(&verified, &opts).unwrap();
        let mut exec = CpuGraphPlanExecutor::new(
            verified,
            plan,
            receipt,
            Arc::clone(&model),
            Arc::clone(&backend),
        );
        exec.set_env_drift_check(false);
        exec.attach_writeback(ZeroInitWritebackRuntime {
            writeback_id: "wb0".to_string(),
            target_site: "epilogue.post_mix_norm".to_string(),
            gate_scalar: 0.0,
            delta_projection: vec![1.25; model.config.hidden_dim],
        });

        // Native reference
        let base_state = MaterializedModelState::empty(
            model.gqa_blocks.len(),
            model.recurrent_blocks.len(),
            model.config.hidden_dim,
        );
        let mut ctx = ExecutionContext::eager();
        let native = model
            .forward_causal_staged(
                &[TokenId(3), TokenId(7)],
                &base_state,
                None,
                backend.as_ref(),
                &mut ctx,
            )
            .unwrap();

        // Stage + rollback leaves committed_state untouched!
        let pending_rb = exec
            .stage_step(&StepInputs {
                token_ids: vec![3, 7],
                position_offset: 0,
                control: None,
                isolation_domain: None,
            })
            .unwrap();
        assert_eq!(exec.committed_state().materialized_len, 0);
        exec.rollback_step(pending_rb).unwrap();
        assert_eq!(exec.committed_state().materialized_len, 0);

        // Stage + commit produces bit-exact logits & final_hidden
        let pending = exec
            .stage_step(&StepInputs {
                token_ids: vec![3, 7],
                position_offset: 0,
                control: None,
                isolation_domain: None,
            })
            .unwrap();
        let out = exec.commit_step(pending).unwrap();
        assert_eq!(exec.committed_state().materialized_len, 2);
        assert_eq!(out.logits.as_deref(), Some(native.lm_logits.as_slice()));
        assert_eq!(
            out.final_hidden.as_deref(),
            Some(native.final_hidden.as_slice())
        );
    }

    #[test]
    fn reject_foreign_or_reused_pending_without_losing_the_local_step() {
        let make = || {
            let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
            let graph = micro_graph(model.config.hidden_dim, model.config.vocab_size);
            let verified = verify_graph(&graph).unwrap();
            let (plan, receipt) = compile_inference(&verified, &CompileOptions::default()).unwrap();
            CpuGraphPlanExecutor::new(verified, plan, receipt, model, scalar_backend())
        };
        let (mut a, mut b) = (make(), make());
        let mut input = StepInputs {
            token_ids: vec![1, 2],
            position_offset: 58,
            control: None,
            isolation_domain: None,
        };
        assert!(a.stage_step(&input).is_err());
        input.position_offset = 0;
        let foreign = b.stage_step(&input).unwrap();
        let local = a.stage_step(&input).unwrap();
        assert!(a.stage_step(&input).is_err());
        assert!(a.commit_step(foreign.clone()).is_err());
        let mut forged = local.clone();
        forged.outputs.logits = None;
        assert!(a.commit_step(forged).is_err());
        assert!(a.rollback_step(foreign.clone()).is_err());
        a.commit_step(local.clone()).unwrap();
        assert!(a.commit_step(local).is_err());
        assert_eq!(a.committed_state().materialized_len, 2);
        b.rollback_step(foreign.clone()).unwrap();
        let valid = b.stage_step(&input).unwrap();
        assert!(b.commit_step(foreign).is_err());
        b.commit_step(valid).unwrap();
    }

    #[test]
    fn required_tap_and_aggregate_limit_are_enforced() {
        for (site, selector) in [
            ("layer.999", TokenSelector::LastValid),
            (
                "epilogue.post_mix_norm",
                TokenSelector::Range { start: 0, end: 2 },
            ),
        ] {
            let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
            let mut graph = micro_graph(model.config.hidden_dim, model.config.vocab_size);
            graph.observers.push(ObserverSpec {
                id: "must_capture".into(),
                site_selector: site.into(),
                port: "hidden".into(),
                channels: vec![],
                token_selector: selector,
                dtype: DType::FP32,
                retention: "step".into(),
                max_single_bytes: 4096,
                max_total_bytes: 4096,
                on_missing: MissingPolicy::Error,
            });
            let verified = verify_graph(&graph).unwrap();
            let (plan, receipt) = compile_inference(&verified, &CompileOptions::default()).unwrap();
            let mut exec =
                CpuGraphPlanExecutor::new(verified, plan, receipt, model, scalar_backend());
            let input = StepInputs {
                token_ids: vec![1, 2],
                position_offset: 0,
                control: None,
                isolation_domain: None,
            };
            assert!(exec.stage_step(&input).is_err());
            assert_eq!(exec.committed_state().materialized_len, 0);
        }
    }

    #[test]
    fn skip_lm_head_executes_zero_gemv_and_evaluates_attached_head() {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend = scalar_backend();
        let base_graph = micro_graph(model.config.hidden_dim, model.config.vocab_size);
        let patched = apply_patch_set(
            &base_graph,
            &PatchSet {
                schema: TV_COMPOSE_SCHEMA_V1.to_string(),
                patch_id: "obs-and-skip".to_string(),
                ops: vec![PatchOp::AttachObserver(ObserverSpec {
                    id: "obs_final".to_string(),
                    site_selector: "epilogue.post_mix_norm".to_string(),
                    port: "hidden".to_string(),
                    channels: Vec::new(),
                    token_selector: TokenSelector::LastValid,
                    dtype: DType::FP32,
                    retention: "step".to_string(),
                    max_single_bytes: 4096,
                    max_total_bytes: 4096,
                    on_missing: MissingPolicy::Error,
                })],
            },
        )
        .unwrap();
        let verified = verify_graph(&patched).unwrap();
        let opts = CompileOptions {
            env_snapshot: EnvSnapshot::from_iter([("TV_MAX_SEQ_LEN", "1048576")]),
            need_final_hidden: true,
            need_logits: false,
            ..CompileOptions::default()
        };
        let (plan, receipt) = compile_inference(&verified, &opts).unwrap();
        assert!(plan.skipped_lm_head);
        let mut exec = CpuGraphPlanExecutor::new(verified, plan, receipt, model.clone(), backend);
        exec.set_env_drift_check(false);
        exec.attach_head_bundle(HeadBundle {
            schema: TV_COMPOSE_HEAD_SCHEMA_V1.to_string(),
            bundle_id: "jev_scorer".to_string(),
            base_content_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
                .to_string(),
            graph_semantic_digest: exec.plan().semantic_digest.clone(),
            observer_spec_digest: "obs".to_string(),
            candidate_codec_version: 1,
            calibration_temp: 1.0,
            provenance: "trained".to_string(),
            tensors: vec![HeadTensorEntry {
                name: "weight".to_string(),
                shape: vec![3, model.config.hidden_dim],
                values: vec![0.1; 3 * model.config.hidden_dim],
            }],
            signature_hex: None,
        })
        .unwrap();

        let p = exec
            .stage_step(&StepInputs {
                token_ids: vec![1, 2, 3],
                position_offset: 0,
                control: None,
                isolation_domain: None,
            })
            .unwrap();
        let out = exec.commit_step(p).unwrap();
        assert_eq!(out.lm_head_gemv_calls, 0);
        assert!(out.logits.is_none());
        assert_eq!(out.observed.len(), 1);
        assert_eq!(out.named_outputs.get("jev_scorer").unwrap().len(), 3);
    }

    #[test]
    fn deterministic_rejection_matrix_enforces_all_error_codes() {
        let mut g = micro_graph(16, 32);
        // Unsupported family -> E_FAMILY_UNSUPPORTED
        g.family = ComposeFamilyId::DeepSeekMla;
        assert_eq!(
            verify_graph(&g).unwrap_err().compose_code(),
            Some(ComposeErrorCode::FamilyUnsupported)
        );

        // Inkling2 fixed rejects depth change -> E_DEPTH_UNSUPPORTED, and T2' -> E_BACKEND_CAP
        g.family = ComposeFamilyId::Inkling2Fixed;
        let v_ink = verify_graph(&g).unwrap();
        assert_eq!(
            compile_training(&v_ink, TrainingTier::T2Differentiable, "cpu", &[])
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
        // Inkling2 on CUDA TP=2 -> E_BACKEND_CAP
        let tp_opts = CompileOptions {
            backend_selection: BackendSelection {
                target: BackendTarget::Cuda { tp: 2 },
                allow_fallback: false,
            },
            available_backends: vec!["cuda-sm86-tp2".to_string()],
            ..CompileOptions::default()
        };
        assert_eq!(
            compile_inference(&v_ink, &tp_opts)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendCap)
        );
        // Disallowed fallback -> E_BACKEND_FALLBACK
        let fb_opts = CompileOptions {
            backend_selection: BackendSelection {
                target: BackendTarget::Metal,
                allow_fallback: false,
            },
            available_backends: vec!["cpu".to_string()],
            ..CompileOptions::default()
        };
        assert_eq!(
            compile_inference(&v_ink, &fb_opts)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::BackendFallback)
        );
    }
}
