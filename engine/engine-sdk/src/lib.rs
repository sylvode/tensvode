//! `tensvode-engine-sdk` -- Ergonomic Rust SDK, unified typed DIY action layer (`A3.10`),
//! experimental module lineage registry (`B1.10`), and strictly in-process `EvalInspectionApi`
//! enforcing layer whitelists & byte capture quotas.

pub mod diy_actions;
pub mod module_registry;
pub mod quant_sdk;
mod quant_sdk_lifecycle;
mod quant_sdk_types;
mod quant_sdk_verify;
pub mod tuning;

pub use diy_actions::{
    DiyActionEngine, DiyActionError, DiyActionKind, DiyActionPlan, DiyActionPreview,
    DiyActionReceipt, DiyActionRequest, DiyErrorCode, ResearchErrorCode, TV_DIY_ACTION_SCHEMA_V1,
};
pub use module_registry::{
    A1ReentrySpec, ModuleIndexKey, ModuleLifecycleState, ModuleLineageRecord, ModuleRegistry,
};
pub use quant_sdk::{
    ActivateArtifactOutcome, ActivateArtifactRequest, ActiveSnapshotLease,
    BadPageCircuitBreakerConfig, CircuitBreakerTripReport, CompiledDevicePlan,
    CompiledExecutionTier, DeviceTargetProfile, Ds41EditorWorkspace, FallbackPolicy, ImportMode,
    ImportedArtifactRecord, PrxQuantRouteDecision, PrxQuantRouteRequest, PublishedPrxRoute,
    QUANT_SDK_SCHEMA_V1, QuantEngramSummary, QuantHotSwapManager, QuantHotSwapStatus,
    QuantPackageDiff, QuantPackageInspection, QuantRollbackAuditRecord, QuantSdkFlags,
    QuantSdkService, QuantShardSummary, QuantStageToken, RollbackArtifactOutcome,
    RollbackArtifactRequest, StageArtifactOutcome, StageArtifactRequest,
    canonical_cli_parity_digest,
};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_builder::EngineBuilder;
pub use tensvode_engine_builder::ds41_prefill_stream::Ds41PrefillStreamOutput;
pub use tensvode_engine_builder::ds41_real_config::{
    DS41_REAL_BASELINE_CONTEXT_1M, Ds41RealConfig, Ds41RuntimeTokenizer,
};
pub use tensvode_engine_builder::ds41_real_dspark::{
    Ds41DsparkFullSnapshot, Ds41DsparkRollback, Ds41DsparkSession, Ds41SpecGenerateOutput,
};
pub use tensvode_engine_builder::ds41_real_forward::{
    Ds41GenerateOutput, Ds41RealEngine, Ds41SessionFullSnapshot, Ds41SessionState, Ds41TurnRollback,
};
pub use tensvode_engine_builder::ds41_trial_snapshot::{Ds41JointPrefixSnapshot, Ds41PrefixStage};
pub use tensvode_engine_builder::inkling2_fused_decode::{
    Inkling2CausalDecodeSession, Inkling2Loop1Probe,
};
pub use tensvode_engine_builder::inkling2_fused_tvqpack::{
    DEFAULT_DECISION_WINDOW_STRIDE, DEFAULT_DECISION_WINDOW_TOKENS, INKLING2_FUSED_QUANT_CODEC,
    INKLING2_FUSED_TVQPACK_SCHEMA, Inkling2BackendCapabilities, Inkling2FusedForwardOutput,
    Inkling2FusedLoop1Output, Inkling2FusedRuntime, Inkling2FusionLineage,
    Inkling2Loop1WindowBatch, Inkling2Loop1WindowProbe, Inkling2PayloadBlockSummary,
    Inkling2PrefixCacheStats, Inkling2WritebackAblationReport, Inkling2WritebackEvalMode,
    TvqPackGenerateOptions, TvqPackTokenLogprob, TvqPackTopLogprobEntry, Utf8StreamByteBuffer,
    build_sliding_window_spans, compute_exact_vocab_token_logprob, embed_inkling2_token_mean,
    is_inkling2_fused_tvqpack_dir, run_inkling2_loop1_fast_pass, select_window_frontier_offsets,
    tokenize_inkling2_text,
};
pub use tensvode_engine_builder::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2SourceFormat, Inkling2SteQatReport, Inkling2TopologySpec,
    Inkling2TvqpackReceipt, Inkling2WorkingLayer, Inkling2WorkingWeights,
    decode_modelopt_nvfp4_to_f32, quantize_2bit_group_symmetric,
};
pub use tensvode_engine_builder::inkling2_stage0_surgery::{
    Inkling2Stage0SurgeryOutput, LoopPassNormCheck, apply_inkling2_stage0_loop_safe_surgery,
};
pub use tensvode_engine_builder::math_vectors::emit_engine_math_vectors_json;
pub use tensvode_engine_builder::multimodal_av::AudioMelConfig;
pub use tensvode_engine_builder::multimodal_av_stream::{
    DirtyRect, MRope3dCoord, ServerVadEvent, StreamingAudioMelFrontend, StreamingMelChunk,
    StreamingServerVad, StreamingVideoFrontend, VideoFrameMeta, VideoGateOutcome,
};
pub use tensvode_engine_builder::qwen4_gguf::Qwen4GenerateOptions;
pub use tensvode_engine_builder::qwen4_ssd_kv_bridge::{
    SsdKvBridgeConfig, SsdKvBridgeStats, SsdKvRuntimeOverride, current_ssd_kv_runtime_override,
    set_ssd_kv_runtime_override,
};
pub use tensvode_engine_builder::realtime_scheduler::{
    ChunkedPrefillCoordinator, DEFAULT_PREFILL_CHUNK_SLICE, HighPriorityDecodeGuard,
    MAX_PREFILL_CHUNK_SLICE, MIN_PREFILL_CHUNK_SLICE, clamp_prefill_chunk_tokens,
};
pub use tensvode_engine_builder::realtime_session::{
    Ds41RealtimeSession, HybridRealtimeModelSession,
};
pub use tensvode_engine_builder::sd_load_plan::{
    SD_MODEL_LOAD_COMPARE_SCHEMA, SD_MODEL_LOAD_PLAN_SCHEMA, SdLoadPlanComparison,
    SdLoadPlanLifecycle, SdLoadPlanObject, SdModelLoadPlan, build_sd_model_load_plan,
    compare_sd_report_json_with_load_plan, detect_initial_load_plan_lifecycle,
    extract_safetensors_header_tensors, maybe_emit_sd_load_plan_sink, normalize_sd_plan_path,
    verify_regenerated_against_approved_plan,
};
pub use tensvode_engine_builder::tvqpack_runtime::{
    TVQPACK_BASELINE_CONTEXT_TOKENS, TvqPackGenerateReport, TvqPackRuntimeEngine, is_tvqpack_dir,
    verify_qidx_full_tree,
};
pub use tensvode_engine_builder::{
    ArtifactInspectionReport, ArtifactReadiness, BoundArtifact, ExpertLayerMask,
    Inkling2StrictSession, NemotronHLatentMoeLayer, StreamingDomainProfiler, StrictArtifactBinder,
    UniversalFamilyImporter, bind_artifact_strict, build_graph_spec_for_artifact,
    inspect_artifact_strict, inspect_model_path, inspect_nemotron_h_artifact,
    preflight_qwen4_gguf_strict, verify_logical_vs_physical_qwen4_parity,
};
pub use tensvode_engine_builder::{
    AudioEncoderConfig, AudioGgufEncoder, BackendKind, BackendSelectionPolicy, DecodedRgbImage,
    DeepSeekMlaConfig, DenseArchMath, DenseGgufArch, DeviceDescriptor, DeviceExecutionMode,
    DeviceReadinessStage, EncodedAudioTokens, EncodedVideoTokens, EncodedVisionTokens,
    ExecutionBackendKind, ExecutionChannel, ExecutionContractAudit, ExpertPool, ExpertScheduler,
    ExpertStreamingMetrics, GEMMA4_BASELINE_MAX_SEQ_LEN, Gemma3AttentionConfig,
    Gemma4GenerateOptions, Gemma4GenerateReport, Gemma4GgufEngine, Gemma4Metadata,
    HeadV1AdapterBundle, Inkling2ChatSession, Inkling2ComposeStepOutput, Inkling2DiyCheckpoint,
    Inkling2GgufEngine, Inkling2HostTapCollector, Inkling2LmHeadLora, Inkling2SiteWriteback,
    Inkling2SlotRouterTrace, Llama4IropeConfig, LoadedLoraAdapter, LookaheadMode,
    LoraAdapterBundle, MlaCompressedKvCache, MlxAffineMatrix, MlxQuantConfig,
    MmprojGgufVisionEncoder, MobileExecutionPlan, MobileMemoryBudgetInput, MobileMemoryBudgetPlan,
    MobileModelFamily, MobilePlanError, ModelIdentityReceipt, ModelProbeReport,
    MultiLoraAdapterBundle, MultiLoraTargetEntry, MultimodalEmbeddingSplicer, MultimodalSpan,
    PdTcpWireClient, PdTcpWireServer, PdWireStateBundle, PdWireTransferReceipt,
    PortableScalarBackend, QuantBackendSupportRow, Qwen4ExpGgufEngine, Qwen4GenerateReport,
    Qwen4MemoryMode, Qwen4MultiSlotBatchReport, Qwen4SlotOutput, ReclaimOutcome,
    ReleaseApprovalManifest, RequestedExecutionConfig, RequestedMobileBackend,
    SITE_EPILOGUE_POST_MIX_NORM, SITE_LOOP_PASS_END, SafetensorsDirProbe, ShardReceiptEntry,
    SplicedMultimodalSequence, StageDeviceProvenance, TV_HEAD_V1_SCHEMA_VERSION,
    TV_LORA_SCHEMA_VERSION, TV_LORA_V2_SCHEMA_VERSION, TV_RELEASE_APPROVAL_SCHEMA_V1,
    VerifiedHardwareToken, VideoEncoderConfig, VideoGgufEncoder, apply_head_v1_to_model,
    apply_lora_to_model, apply_multi_lora_to_model, compute_model_identity_receipt,
    compute_model_identity_receipt_with_any_lora, compute_receipt_from_base_with_any_lora,
    detect_dense_gguf_arch, discover_sibling_mmproj, format_gemma4_chat_prompt,
    format_gemma4_system_prefix, format_inkling2_turn_prompt, gemma3_gqa_decode_step,
    ggml_type_name, is_gemma4_gguf, is_inkling2_loop_gguf, is_qwen4exp_gguf, plan_mobile_execution,
    probe_local_model, probe_safetensors_dir, quant_backend_support_matrix, resolve_mobile_backend,
    resolve_target_linear_mut,
};
use tensvode_engine_core::TensvodeEngine;
pub use tensvode_engine_core::{
    AppendReceipt, CancellationToken, CheckpointRingLedger, DEFAULT_REALTIME_PREFILL_CHUNK,
    DEFAULT_STATE_CHECKPOINT_STRIDE, DecodeStepEvent, DecodeTurnSummary,
    REALTIME_BASELINE_CONTEXT_1M, REALTIME_INITIAL_KV_WINDOW, RealtimeDecodeOptions,
    RealtimeModelCapabilities, RealtimeModelSession, SessionAnchor, StreamInputChunk,
    TruncateReceipt,
};
pub use tensvode_engine_plan::{
    CompileOptions, CpuGraphPlanExecutor, HybridCpuExecutor, HybridExecutionPlan, StepTxnExecutor,
    TransactionalEditBatch, TransactionalGraphEditor, ZeroInitWritebackRuntime, apply_patch_set,
    compile_inference, compile_training, edit_ops, tap_runtime, verify_graph,
    verify_runtime_bundle,
};
use tensvode_model_core::{HiddenTapBuffer, LayerTapSpec};
pub use tensvode_model_ir::{
    AHandoffManifest, BackendSelection, BackendTarget, ComponentCutValidator, ComponentManifest,
    ComposeApprovalManifest, ComposeFamilyId, ComposeOverlayBundle, EnvSnapshot, ExecutionPlan,
    GraphDiffReport, GraphSpec, HeadBundle, LegalSubnetIndex, OpRegistry, PatchOp, PatchSet,
    PlanExecutor, PlanReceipt, ResidentGpuBackend, StepInputs, StepOutputs, SupernetSpec,
    TV_COMPOSE_SCHEMA_V1, TrainingPlan, TrainingTier, VerifiedGraph, evaluate_splice_compatibility,
    validate_handoff,
};

/// Local offline evaluation & export verification inspection handle.
/// Architectural invariant: `server-*` NEVER depends on `engine-sdk` or mounts this API.
pub struct EvalInspectionApi<'a> {
    engine: &'a TensvodeEngine,
    allowed_layers: Vec<usize>,
    max_capture_bytes: usize,
}

impl<'a> EvalInspectionApi<'a> {
    pub fn new(
        engine: &'a TensvodeEngine,
        allowed_layers: Vec<usize>,
        max_capture_bytes: usize,
    ) -> CoreResult<Self> {
        if max_capture_bytes == 0 {
            return Err(CoreError::Config(
                "EvalInspectionApi max_capture_bytes must be > 0",
            ));
        }
        Ok(Self {
            engine,
            allowed_layers,
            max_capture_bytes,
        })
    }

    pub fn capture_activations(
        &self,
        payload: &[u8],
        requested_layers: &[usize],
        capture_final_norm: bool,
    ) -> CoreResult<HiddenTapBuffer> {
        for &req_l in requested_layers {
            if !self.allowed_layers.contains(&req_l) {
                return Err(CoreError::Config(
                    "requested layer not in EvalInspectionApi whitelist",
                ));
            }
        }
        let spec = LayerTapSpec {
            capture_final_norm,
            capture_layers: requested_layers.to_vec(),
            max_capture_floats: self.max_capture_bytes / std::mem::size_of::<f32>(),
        };
        self.engine.run_local_eval_tap(payload, &spec)
    }
}

#[must_use]
pub fn create_tier0_engine() -> TensvodeEngine {
    EngineBuilder::new().build_tier0_fixture()
}

pub fn load_hf_engine(model_dir: &std::path::Path) -> CoreResult<TensvodeEngine> {
    EngineBuilder::new().build_from_hf_directory(model_dir)
}

pub fn load_hf_engine_with_lora(
    model_dir: &std::path::Path,
    adapter_dir: &std::path::Path,
) -> CoreResult<(TensvodeEngine, LoraAdapterBundle)> {
    EngineBuilder::new().build_from_hf_directory_with_lora(model_dir, adapter_dir)
}

pub fn load_hf_engine_with_any_lora(
    model_dir: &std::path::Path,
    adapter_dir: &std::path::Path,
) -> CoreResult<(TensvodeEngine, LoadedLoraAdapter)> {
    EngineBuilder::new().build_from_hf_directory_with_any_lora(model_dir, adapter_dir)
}

/// Fast in-memory hot-swap helper: applies a verified `tv-lora-v1`, `tv-lora-v2`, or `tv-head-v1`
/// bundle onto an already-loaded base `TensvodeEngine` with zero base-shard disk I/O.
pub fn load_hf_engine_from_base_with_any_lora(
    base_engine: &TensvodeEngine,
    base_sha256: &str,
    adapter_dir: &std::path::Path,
) -> CoreResult<(TensvodeEngine, LoadedLoraAdapter)> {
    EngineBuilder::build_from_base_engine_with_any_lora(base_engine, base_sha256, adapter_dir)
}

pub fn load_gguf_engine(gguf_path: &std::path::Path) -> CoreResult<TensvodeEngine> {
    EngineBuilder::new().build_from_gguf_file(gguf_path)
}

/// Auto-detects a local model path: loads a `.gguf` file or sharded `.gguf` directory
/// (without `config.json`) via `load_gguf_engine`, or a HuggingFace model directory via
/// `load_hf_engine`.
pub fn load_local_model_engine(path: &std::path::Path) -> CoreResult<TensvodeEngine> {
    if path.is_file() {
        let is_gguf = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
        if is_gguf {
            return load_gguf_engine(path);
        }
        return Err(CoreError::Unsupported(
            "unsupported model file format (expected a .gguf file or HuggingFace directory)",
        ));
    }
    if path.is_dir() {
        let has_config_json = path.join("config.json").is_file();
        if !has_config_json && dir_contains_gguf_files(path)? {
            return load_gguf_engine(path);
        }
        return load_hf_engine(path);
    }
    Err(CoreError::IoError(format!(
        "model path does not exist: {}",
        path.display()
    )))
}

fn dir_contains_gguf_files(dir: &std::path::Path) -> CoreResult<bool> {
    let entries = std::fs::read_dir(dir).map_err(|e| {
        CoreError::IoError(format!(
            "failed to inspect model directory {}: {e}",
            dir.display()
        ))
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| {
            CoreError::IoError(format!(
                "failed to read directory entry in {}: {e}",
                dir.display()
            ))
        })?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub fn load_verified_engine_with_key(
    artifact_dir: &std::path::Path,
    key_id: &str,
    trusted_pubkey: [u8; 32],
) -> CoreResult<TensvodeEngine> {
    let mut policy = tensvode_loader_validate::TrustRootPolicy::production();
    policy.add_trusted_key(key_id, trusted_pubkey);
    EngineBuilder::new()
        .with_trust_policy(policy)
        .build_from_directory(artifact_dir)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn eval_inspection_enforces_whitelist_and_byte_quota() {
        let engine = create_tier0_engine();
        let api = EvalInspectionApi::new(&engine, vec![0, 2], 16384).unwrap();

        // Whitelisted layer 0 + final norm succeeds
        let captured = api
            .capture_activations(b"ALERT sshd root", &[0], true)
            .unwrap();
        assert!(captured.final_norm_hidden.is_some());
        assert!(captured.layer_activations.contains_key(&0));

        // Non-whitelisted layer 1 rejected!
        assert!(matches!(
            api.capture_activations(b"ALERT", &[1], false),
            Err(CoreError::Config(_))
        ));

        // Tiny quota (32 bytes < 1 token * 128 floats * 4B = 512B) rejected with ResourceExhausted!
        let tiny_api = EvalInspectionApi::new(&engine, vec![0], 32).unwrap();
        assert!(matches!(
            tiny_api.capture_activations(b"ALERT", &[0], true),
            Err(CoreError::ResourceExhausted(_))
        ));
    }
}
