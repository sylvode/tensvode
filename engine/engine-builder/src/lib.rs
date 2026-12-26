//! `tensvode-engine-builder` -- Verified artifact & Tier-0 fixture builder assembling `TensvodeEngine`.

pub mod apple_quant_region;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod arch_frontier;
pub mod artifact_binder;
pub mod artifact_tvqpack_binder;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod compose_importers;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
mod cuda_gguf_wire;
pub mod ds41_attend;
pub mod ds41_dspark;
pub mod ds41_editor;
pub mod ds41_editor_schema;
pub mod ds41_engram_io;
pub mod ds41_prefill_stream;
pub mod ds41_prompt;
pub mod ds41_real_config;
pub(crate) mod ds41_real_cuda;
pub mod ds41_real_dspark;
pub mod ds41_real_forward;
pub(crate) mod ds41_real_metal;
#[cfg(test)]
mod ds41_real_parity_tests;
pub mod ds41_real_weights;
pub mod ds41_trial_snapshot;
pub mod ds41_vision;
pub mod family_12_matrix;
pub mod family_auto_adapter;
pub(crate) mod family_preflight;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod family_preflight_layers;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod gemma4_gguf;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod hw_autotune;
#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "cuda"
))]
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod inkling2_cuda_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod inkling2_decisions_logprobs;
pub mod inkling2_fused_cuda;
pub mod inkling2_fused_decode;
pub mod inkling2_fused_math;
pub mod inkling2_fused_metal;
pub mod inkling2_fused_rocm;
pub mod inkling2_fused_tvqpack;
pub mod inkling2_gguf;
pub mod inkling2_gguf_to_tvqpack;
pub mod inkling2_group_quant;
pub mod inkling2_hf_causal_load;
pub mod inkling2_native_bridge;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod inkling2_resident_wire;
pub mod inkling2_rocm_kv;
pub mod inkling2_ssd_kv;
pub mod inkling2_stage0_surgery;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod inkling2_strict;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod inkling2_tap;
pub mod inkling2_topology_verify;
pub mod inkling2_v5_verify;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod inkling2_varloop;
pub mod jam_artifact_binder;
pub mod jam_metal_backend;
pub(crate) mod json_schema_decoder;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod lora_adapter;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod lora_v2;
pub mod math_vectors;
#[cfg_attr(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    allow(dead_code)
)]
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod metal_batch_coord;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod mobile_probe;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod multimodal_av;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod multimodal_av_encoder;
pub mod multimodal_av_stream;
pub mod native_model;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod nemotron_h;
pub mod quant_pipeline_bridge;
#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "cuda"
))]
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen35_cuda_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen35_slot_pool;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_agent_cache;
#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "cuda"
))]
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_cuda_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_dflash_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_domain_profile;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_expert_async_io;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_expert_les;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_expert_pool;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_gguf;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_indexer_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_math;
#[cfg(test)]
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
mod qwen4_mobile_audit_tests;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_mtp;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_mtp_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_multislot_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_pool_parity;
#[cfg_attr(
    not(any(
        all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
        feature = "cuda"
    )),
    allow(dead_code)
)]
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_prefix_cache;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_resident_wire;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_slot_scheduler;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_ssd_kv_bridge;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub(crate) mod qwen4_suffix_draft;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod qwen4_surgery;
pub mod realtime_scheduler;
pub mod realtime_session;
pub mod rocm_budget;
pub mod sd_load_plan;
pub mod segmented_engram_kv_pools;
pub mod segmented_quant_pool;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod sensenova_loop;
pub mod tvqpack_runtime;
pub mod two_phase_batch;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod vision_gguf;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod vision_image;
#[allow(
    clippy::collapsible_if,
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks
)]
pub mod vision_mmproj;

pub use tensvode_backend_core::{
    BackendKind, BackendSelectionPolicy, DeviceDescriptor, DeviceExecutionMode,
    DeviceReadinessStage, ExecutionChannel, ExecutionContractAudit, RequestedExecutionConfig,
    StageDeviceProvenance, VerifiedHardwareToken,
};

#[cfg(test)]
mod quant_builder_ds41_tests;
#[cfg(test)]
mod quant_builder_tests;
pub use apple_quant_region::{
    ALLOWED_APPLE_PUBLIC_FRAMEWORKS, APPLE_ANE_CACHE_KEY_DOMAIN, AneCompileCache,
    AneOneShotCompletionBarrier, AnePlacementEvidence, AneRegionExecutionReceipt,
    ApplePlatformFingerprint, AppleQuantRegionExecutor, AppleQuantRegionSpec, CompiledAneRegion,
};
pub use arch_frontier::{
    DeepSeekMlaConfig, Gemma3AttentionConfig, Llama4IropeConfig, MlaCompressedKvCache,
    gemma3_gqa_decode_step,
};
pub use artifact_binder::{
    ArtifactInspectionReport, ArtifactReadiness, BoundArtifact, BoundShardInfo, BoundTensorRecord,
    StrictArtifactBinder, bind_artifact_strict, inspect_artifact_strict,
};
pub use artifact_tvqpack_binder::{DEFAULT_TVQPACK_CAPABILITIES, default_tvqpack_capabilities};
pub use compose_importers::{
    UniversalFamilyImporter, build_graph_spec_for_artifact, inspect_model_path,
};
pub use ds41_attend::{
    CompressedKvCache, CompressedKvEntry, CompressorPartialState, DS41_INDEX_BLOCK_SIZE,
    DS41_INDEX_TOP_K_BLOCKS, DS41_KV_PRODUCER_LAYERS, DS41_L20_REUSE_LAYERS, DS41_NUM_LAYERS,
    DS41_ONLINE_SOFTMAX_INIT_MAX, DS41_ROPE_TAIL_DIM, DS41_WINDOW_SIZE, DS41_WO_A_GROUPS,
    Ds41AttendLayerWeights, Ds41AttendTokenInputs, Ds41AttentionClass, Ds41CrossLayerEdge,
    Ds41CrossLayerEdgeKind, Ds41RopeConfig, DsSessionSnapshot, DsSessionState, IndexKCache,
    WindowKvEntry, WindowKvRingCache, apply_rope_tail, ds41_attend_output_project,
    ds41_attend_step_chunk, ds41_canonical_cross_layer_edges, ds41_layer_attention_class,
    ds41_layer_rope_config, online_softmax_sparse_attn_head,
};
pub use ds41_dspark::{
    DS41_DSPARK_DRAFT_LEN, DS41_DSPARK_NUM_EXPERTS, DS41_DSPARK_TARGET_LAYERS, DS41_DSPARK_TOP_K,
    DS41_DSPARK_WINDOW_SIZE, DS41_MTP_REQUIRED_TENSORS, DraftVerifyCommitOutcome,
    Ds41DraftProposal, Ds41DsparkDrafter, Ds41DsparkPrefillReceipt, Ds41MtpLayerWeights,
    draft_verify_commit, extract_dspark_main_hiddens, validate_ds41_mtp_binding,
};
pub use ds41_editor::{
    AttachedDraftBinding, DS41_BACKBONE_EXPERTS, DS41_BACKBONE_LAYERS, DS41_BACKBONE_MIN_SURVIVING,
    DS41_EXPERT_HIDDEN_DIM, DS41_EXPERT_INTERMEDIATE_DIM, DS41_MTP_MIN_SURVIVING,
    DS41_ROUTED_PROJECTION_COUNT, DS41_TOTAL_ROUTED_SCALARS, DS41_TOTAL_SCHEMA_KEYS,
    DonorExpertPayload, Ds41CheckedPatch, Ds41CommitReceipt, Ds41EditDraft, Ds41EditOp,
    Ds41EditPatch, Ds41EditWorkspace, Ds41Inventory, EditEdgeKind, EditProjectionRole,
    EditRequirements, EditTransactionPhase, EditableLayerState, EngramTableBinding,
    LogicalExpertRecord, RebindConsumerSpec, ResidencyTarget, ResidencyTier, RouterPolicy,
    SHARED_EXPERT_SENTINEL_ORIGIN_ID, SpliceAction, WorkspaceCrossLayerEdge,
    canonical_engram_digests,
};
pub use ds41_prompt::{
    DS41_ASSISTANT_STR, DS41_BOS_STR, DS41_DSML_CALLS_CLOSE, DS41_DSML_CALLS_OPEN,
    DS41_DSML_INVOKE_CLOSE, DS41_DSML_INVOKE_OPEN_PREFIX, DS41_DSML_PARAM_CLOSE,
    DS41_DSML_PARAM_OPEN_PREFIX, DS41_DSPARK_NOISE_TOKEN_ID, DS41_EOS_STR, DS41_IMAGE_STR,
    DS41_REASONING_EFFORT_DEFAULT, DS41_REASONING_EFFORT_MAX, DS41_REASONING_EFFORT_MIN,
    DS41_SYSTEM_STR, DS41_THINK_CLOSE_STR, DS41_THINK_OPEN_STR, DS41_USER_STR,
    Ds41ByteFallbackTokenizer, Ds41ControlToken, Ds41EncodedPrompt, Ds41Message, Ds41PromptMode,
    Ds41SpanTokenizer, Ds41SpecialTokenIds, Ds41ToolCall, Ds41UserPart, EncodedSpanKind,
    EncodedSpanTrace, ReasoningEffort, encode_ds41_prompt, format_dsml_tool_calls,
};
pub use ds41_vision::{
    DS41_ALIGNER_FOLD, DS41_ALIGNER_IN_DIM, DS41_LLM_HIDDEN_DIM, DS41_VIT_HIDDEN_DIM,
    DS41_VIT_NUM_LAYERS, DS41_VIT_PATCH_SIZE, Ds41AlignerWeights, Ds41EncodedVisionSpan,
    Ds41MultimodalBarrierOutput, Ds41VisionConfig, Ds41VisionEncoder, Ds41VisionSeparators,
    Ds41VitLayerWeights, apply_2d_rope, apply_ds41_multimodal_barriers, gelu_unclamped,
};
pub use family_12_matrix::{
    DS41_TENSOR_SIGNATURES, Family12MatrixRow, FamilyGroup12, detect_family_12,
    evaluate_honest_readiness, family_12_matrix,
};
pub use family_auto_adapter::*;
pub use gemma4_gguf::{
    DenseArchMath, DenseGgufArch, GEMMA4_BASELINE_MAX_SEQ_LEN, Gemma4GenerateOptions,
    Gemma4GenerateReport, Gemma4GgufEngine, Gemma4Metadata, detect_dense_gguf_arch,
    format_gemma4_chat_prompt, format_gemma4_system_prefix, is_gemma4_gguf,
};
pub use hw_autotune::{
    AppleGpuProfile, AppleGpuTier, AppleSiliconGen, HardwareProfile, Qwen4AutoTuneConfig,
    classify_apple_gpu_profile, detect_apple_gpu_profile, detect_hardware_profile,
    resolve_qwen4_autotune,
};
pub use inkling2_fused_decode::Inkling2ContinuationReceipt;
pub use inkling2_gguf::{
    Inkling2ChatSession, Inkling2DiyCheckpoint, Inkling2GgufEngine, Inkling2LmHeadLora,
    Inkling2SlotRouterTrace, format_inkling2_turn_prompt, is_inkling2_loop_gguf,
    parse_expert_mask_selection_file,
};
pub use inkling2_strict::{
    Inkling2ColdReplayReceipt, Inkling2StrictSession, Inkling2StrictStepOutput,
    assert_visit_slot_no_aliasing,
};
pub use inkling2_tap::{
    Inkling2ComposeStepOutput, Inkling2HostTapCollector, Inkling2SiteWriteback,
    SITE_EPILOGUE_POST_MIX_NORM, SITE_LOOP_MSG, SITE_LOOP_PASS_END, SITE_PRELUDE_OUT,
    TapCollectorSnapshot,
};
pub use inkling2_topology_verify::{
    ChunkedWriteReceipt, Inkling2BoundTensorDesc, Inkling2PresetKind, Inkling2TensorAxisOrder,
    PayloadSegmentSource, VerifiedInkling2Topology, build_expected_bound_descriptors_for_spec,
    map_short_conv_coord_inverse, map_source_to_short_conv_coord, map_source_to_w13_deinterleaved,
    map_w13_deinterleaved_to_source, write_chunked_segments_synced,
};
pub use lora_adapter::{
    LoraAdapterBundle, ModelIdentityReceipt, ShardReceiptEntry, TV_LORA_SCHEMA_VERSION,
    apply_lora_to_model, compute_model_identity_receipt, resolve_target_linear_mut,
};
pub use lora_v2::{
    HeadV1AdapterBundle, LoadedLoraAdapter, MultiLoraAdapterBundle, MultiLoraTargetEntry,
    ReleaseApprovalManifest, TV_HEAD_V1_SCHEMA_VERSION, TV_LORA_V2_SCHEMA_VERSION,
    TV_RELEASE_APPROVAL_SCHEMA_V1, apply_head_v1_to_model, apply_multi_lora_to_model,
    compute_model_identity_receipt_with_any_lora, compute_receipt_from_base_with_any_lora,
};
pub use mobile_probe::{
    MobileExecutionPlan, MobileModelFamily, MobilePlanError, ModelProbeReport,
    RequestedMobileBackend, plan_mobile_execution, probe_local_model, resolve_mobile_backend,
};
pub use multimodal_av_encoder::{
    AudioEncoderConfig, AudioGgufEncoder, EncodedAudioTokens, EncodedVideoTokens,
    MultimodalEmbeddingSplicer, MultimodalSpan, SplicedMultimodalSequence, VideoEncoderConfig,
    VideoGgufEncoder,
};
pub use native_model::{
    CausalNativeSession, NativeDirectC1Head, NativeGeneration, NativeModel, NativePredictorMode,
    NativePrefixDepthMode, NativeRenderedInput, NativeRouterHead, NativeSession,
    NativeSessionInput, NativeStepOutput, NativeTemplateRenderer, NativeTrunkBackend,
    PendingNativeStep, Qwen4HybridStreamState, Qwen4NativeTrunkConfig, StagedNativeStep,
    build_action_response_from_step,
};
pub use nemotron_h::{
    NemotronHConfig, NemotronHLatentExpert, NemotronHLatentMoeLayer, NemotronHLayerOpKind,
    NemotronHLayerOutput, NemotronHReadinessReport, inspect_nemotron_h_artifact,
    validate_nemotron_h_layer_op,
};
pub use qwen4_domain_profile::{
    DomainProfileShard, DomainStatus, ExpertDomainStats, LayerDomainProfile,
    StreamingDomainProfiler,
};
pub use qwen4_expert_les::{
    ExpertScheduler, IoAdmissionClass, IoAdmissionController, LookaheadMode,
};
pub use qwen4_expert_pool::{
    ExecutionBackendKind, ExpertByteRange, ExpertKey, ExpertPool, ExpertProjection,
    ExpertSlotLease, ExpertSlotState, ExpertSource, ExpertStreamingMetrics, ExpertTriplePayload,
    InFlightSlotTicket, MobileMemoryBudgetInput, MobileMemoryBudgetPlan, QuantBackendSupportRow,
    ReclaimOutcome, ReclaimPolicy, StreamingScratchBuffers, ggml_type_name,
    quant_backend_support_matrix,
};
pub use qwen4_gguf::{
    Qwen4CpuEvalSession, Qwen4ExpGgufEngine, Qwen4GenerateReport, Qwen4MemoryMode,
    Qwen4ObservedLayerRoute, Qwen4ObservedStep, is_qwen4exp_gguf,
};
pub use qwen4_mtp::{MtpExecutionReceipt, Qwen4MtpKind, Qwen4MtpStats, Qwen4NativeMtpPredictor};
pub use qwen4_multislot_wire::{Qwen4MultiSlotBatchReport, Qwen4SlotOutput};
pub use qwen4_pool_parity::{
    ExpertPoolIdentity, LayerMoeUploadDescriptor, Qwen4MoeUniformSpec,
    validate_qwen4_cuda_moe_preflight,
};
pub use qwen4_surgery::{
    ExpertLayerMask, Qwen4ComponentBreakdown, Qwen4ParityReport, Qwen4StrictPreflightReport,
    preflight_qwen4_gguf_strict, run_qwen4_mtp_verified_generation, validate_qwen4_trace_counts,
    verify_logical_vs_physical_qwen4_parity,
};
pub use segmented_quant_pool::{
    BackingEngramPageRead, BackingSegmentRead, BatchCoalesceKey, BatchPhase, EngramPageKey,
    EngramPageLease, EngramPagePool, ExpertTripleKey, ExpertTripleLease,
    MAX_POOL_SHORT_READ_RETRIES, PoolLookaheadMode, PoolSlotState, QuantProjRole,
    SegmentedBackingStore, SegmentedPoolMetrics, SegmentedQuantPool, SegmentedSlotKey,
    SessionKvPool, ThreePoolBudgets, ThreePoolMemoryManager, TwoPhaseBatchCoordinator,
    TwoPhaseBatchExecutor, TwoPhaseBatchRequest, TwoPhaseBatchResult, TwoPhasePreparedLeases,
    VerifiedExpertTriplePayload,
};
pub use tensvode_engine_registry::PortableScalarBackend;
pub use tensvode_kv_persist::{
    PdTcpWireClient, PdTcpWireServer, PdWireStateBundle, PdWireTransferReceipt,
};
pub use tensvode_loader_safetensors::{
    MlxAffineMatrix, MlxQuantConfig, SafetensorsDirProbe, probe_safetensors_dir,
};
pub use vision_gguf::{EncodedVisionTokens, MmprojGgufVisionEncoder, discover_sibling_mmproj};
pub use vision_image::DecodedRgbImage;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tensvode_backend_core::ComputeBackend;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::{EncodedInput, Tokenizer};
use tensvode_core_types::{ByteSpan, IsolationDomainId, TokenId};
use tensvode_engine_core::TensvodeEngine;
use tensvode_kv_core::CacheIsolationKey;
use tensvode_kv_scheduler::KvCacheScheduler;
use tensvode_loader_core::load_verified_directory;
use tensvode_loader_gguf::ShardedGgufReader;
use tensvode_loader_manifest::sha2;
use tensvode_loader_safetensors::ParsedSafeTensors;
use tensvode_loader_tokenizer::{ByteSecurityTokenizer, HfJsonTokenizer};
use tensvode_loader_validate::TrustRootPolicy;
use tensvode_loader_weights::{LoadedWeightMap, canonicalize_weight_name};
use tensvode_model_config::ModelConfig;
use tensvode_model_core::HybridSecurityModel;
use tensvode_runtime_core::InferenceRuntime;

#[derive(Clone)]
pub struct EngineBuilder {
    kv_pages: usize,
    page_tokens: usize,
    worker_threads: usize,
    trust_policy: TrustRootPolicy,
    backend_override: Option<Arc<dyn ComputeBackend>>,
}

impl std::fmt::Debug for EngineBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineBuilder")
            .field("kv_pages", &self.kv_pages)
            .field("page_tokens", &self.page_tokens)
            .field("worker_threads", &self.worker_threads)
            .field("trust_policy", &self.trust_policy)
            .field(
                "backend_override",
                &self
                    .backend_override
                    .as_ref()
                    .map(|b| b.descriptor().name.as_str()),
            )
            .finish()
    }
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            kv_pages: 64,
            page_tokens: 16,
            worker_threads: 1,
            trust_policy: TrustRootPolicy::production(),
            backend_override: None,
        }
    }

    #[must_use]
    pub fn with_kv_capacity(mut self, kv_pages: usize, page_tokens: usize) -> Self {
        self.kv_pages = kv_pages.max(4);
        self.page_tokens = page_tokens.max(2);
        self
    }

    #[must_use]
    pub fn with_worker_threads(mut self, threads: usize) -> Self {
        self.worker_threads = threads.max(1);
        self
    }

    #[must_use]
    pub fn with_trust_policy(mut self, policy: TrustRootPolicy) -> Self {
        self.trust_policy = policy;
        self
    }

    #[must_use]
    pub fn with_backend(mut self, backend: Arc<dyn ComputeBackend>) -> Self {
        self.backend_override = Some(backend);
        self
    }

    fn default_backend(&self) -> Arc<dyn ComputeBackend> {
        if let Some(backend) = &self.backend_override {
            return Arc::clone(backend);
        }
        #[cfg(feature = "metal")]
        {
            let metal = tensvode_metal_core::MetalBackendHandle::new();
            if metal.capability_axes().is_executable() {
                return Arc::new(metal);
            }
        }
        #[cfg(feature = "cuda")]
        {
            let cuda = tensvode_cuda_core::CudaBackendHandle::new_sm80();
            if cuda.capability_axes().is_executable() {
                return Arc::new(cuda);
            }
        }
        #[cfg(feature = "cann")]
        {
            let cann = tensvode_cann_core::CannBackendHandle::new_ascend910b2();
            if cann.capability_axes().is_executable() {
                return Arc::new(cann);
            }
        }
        #[cfg(feature = "cpu")]
        {
            Arc::new(tensvode_cpu_core::CpuBackend::new(self.worker_threads))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Arc::new(PortableScalarBackend::new())
        }
    }

    /// Builds a deterministic in-memory `tv-micro-sec-hybrid` Tier-0 engine without external files.
    #[must_use]
    pub fn build_tier0_fixture(self) -> TensvodeEngine {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(ByteSecurityTokenizer::tier0_micro_1024());
        self.assemble_engine(model, tokenizer, [0x16_u8; 16])
    }

    /// Verifies `tv-manifest.json` + detached Ed25519 `.sig` + shard SHA-256 + contiguous SafeTensors
    /// before instantiating `TensvodeEngine`.
    pub fn build_from_directory(self, artifact_dir: &Path) -> CoreResult<TensvodeEngine> {
        let bundle = load_verified_directory(artifact_dir, &self.trust_policy)?;
        let mut model = HybridSecurityModel::deterministic_tier0_fixture();
        model.load_from_weight_map(&bundle.weights.tensors)?;
        model.heads.classify_temperature = bundle.manifest.classify_temperature;
        model.heads.anomaly_threshold = bundle.manifest.anomaly_threshold;
        model.config.embedding_space_id = bundle.manifest.embedding_space_id.clone();

        let mut digest16 = [0_u8; 16];
        for (i, b) in bundle
            .manifest
            .shards
            .first()
            .map(|s| s.sha256_hex.as_bytes())
            .unwrap_or(b"0000000000000000")
            .iter()
            .take(16)
            .enumerate()
        {
            digest16[i] = *b;
        }
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(bundle.tokenizer);
        Ok(self.assemble_engine(Arc::new(model), tokenizer, digest16))
    }

    /// Loads an unencrypted HuggingFace model directory containing `config.json`, `tokenizer.json`,
    /// and one or more `.safetensors` weight shards into a ready `TensvodeEngine`.
    pub fn build_from_hf_directory(self, model_dir: &Path) -> CoreResult<TensvodeEngine> {
        let config_path = model_dir.join("config.json");
        let cfg_bytes = std::fs::read(&config_path).map_err(|e| {
            CoreError::IoError(format!("failed to read {}: {e}", config_path.display()))
        })?;
        let cfg = ModelConfig::from_hf_config_json(&cfg_bytes)?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tok_bytes = std::fs::read(&tokenizer_path).map_err(|e| {
            CoreError::IoError(format!("failed to read {}: {e}", tokenizer_path.display()))
        })?;
        let tokenizer = HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?;

        let dir_entries = std::fs::read_dir(model_dir).map_err(|e| {
            CoreError::IoError(format!(
                "failed to read HF model directory {}: {e}",
                model_dir.display()
            ))
        })?;
        let mut shard_files: Vec<(String, PathBuf)> = Vec::new();
        for entry_res in dir_entries {
            let entry = entry_res.map_err(|e| {
                CoreError::IoError(format!(
                    "failed to read directory entry in {}: {e}",
                    model_dir.display()
                ))
            })?;
            let file_type = entry.file_type().map_err(|e| {
                CoreError::IoError(format!(
                    "failed to inspect entry type in {}: {e}",
                    model_dir.display()
                ))
            })?;
            if !file_type.is_file() {
                continue;
            }
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
                let name = entry.file_name().to_string_lossy().into_owned();
                shard_files.push((name, path));
            }
        }
        shard_files.sort_by(|a, b| a.0.cmp(&b.0));

        if shard_files.is_empty() {
            return Err(CoreError::ArtifactCorrupted(
                "no .safetensors weight shards found in HF model directory",
            ));
        }

        let mut merged_tensors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut digest_input = Vec::with_capacity(cfg_bytes.len() + shard_files.len() * 64);
        digest_input.extend_from_slice(&cfg_bytes);

        for (shard_name, shard_path) in &shard_files {
            let shard_bytes = std::fs::read(shard_path).map_err(|e| {
                CoreError::IoError(format!(
                    "failed to read safetensors shard {}: {e}",
                    shard_path.display()
                ))
            })?;
            let parsed = ParsedSafeTensors::parse_and_validate(&shard_bytes)?;
            let loaded = LoadedWeightMap::from_safetensors(&parsed, &shard_bytes)?;
            for (tensor_name, values) in loaded.tensors {
                if merged_tensors.insert(tensor_name, values).is_some() {
                    return Err(CoreError::ArtifactCorrupted(
                        "duplicate tensor key across HF safetensors shards",
                    ));
                }
            }
            digest_input.extend_from_slice(shard_name.as_bytes());
            digest_input.extend_from_slice(&sha2::sha256(&shard_bytes));
        }

        let full_digest = sha2::sha256(&digest_input);
        let mut digest16 = [0_u8; 16];
        digest16.copy_from_slice(&full_digest[..16]);

        let mut model = HybridSecurityModel::from_config_for_weight_load(cfg, 0x5456_2026_0016)?;
        model.load_from_hf_weight_map(&merged_tensors)?;
        Ok(self.assemble_engine(Arc::new(model), Arc::new(tokenizer), digest16))
    }

    /// Loads a native GGUF v2/v3 single file or multi-shard directory directly into a ready
    /// `TensvodeEngine`.
    ///
    /// Opens via `ShardedGgufReader`, decodes dense/quantized tensors, canonicalizes GGUF tensor
    /// names, and prefers the embedded GGUF BPE tokenizer over sibling `tokenizer.json` or fallback.
    pub fn build_from_gguf_file(self, gguf_path: &Path) -> CoreResult<TensvodeEngine> {
        let reader = ShardedGgufReader::open(gguf_path)?;
        let hyperparams = reader.extract_model_hyperparams()?;

        let vocab_size = hyperparams.vocab_size.ok_or(CoreError::Config(
            "unable to determine vocab_size from GGUF metadata or token_embd.weight",
        ))?;
        if vocab_size == 0 {
            return Err(CoreError::Config("GGUF vocab_size must be > 0"));
        }

        let mut cfg = ModelConfig::tier0_micro_sec_hybrid();
        cfg.arch_id = hyperparams.architecture.clone();
        cfg.vocab_size = vocab_size;
        cfg.hidden_dim = hyperparams.embedding_length;
        cfg.num_q_heads = hyperparams.head_count;
        cfg.num_kv_heads = hyperparams.head_count_kv;
        cfg.head_dim = hyperparams.head_dim;
        cfg.ffn_dim = hyperparams.feed_forward_length;
        cfg.num_gqa_layers = hyperparams.block_count;
        cfg.num_recurrent_layers = 0;
        cfg.max_context_window = hyperparams.context_length;
        cfg.rms_eps = hyperparams.rms_norm_eps;
        cfg.rope_theta = hyperparams.rope_freq_base;
        cfg.num_classes = 4;
        cfg.num_sequence_tags = 9;
        cfg.embedding_space_id = "tv-gguf-imported-emb-v1".to_string();

        let mut digest_input = Vec::new();
        digest_input.extend_from_slice(hyperparams.architecture.as_bytes());
        digest_input.extend_from_slice(&(reader.shard_count() as u64).to_le_bytes());

        let tensor_names: Vec<String> = reader.tensor_names().map(str::to_string).collect();

        // Fast zero-FP32-inflation direct GGUF K-Quant CUDA path (avoids 28-56 GB RAM bloat on 7B-14B+ GGUFs).
        let direct_cuda = if self.backend_override.is_none() {
            cuda_gguf_wire::try_build_direct_cuda_gguf_session(&reader, &hyperparams, vocab_size)
                .ok()
                .flatten()
        } else {
            None
        };

        let model = if direct_cuda.is_some() {
            for name in &tensor_names {
                if let Some(info) = reader.tensor_info(name) {
                    digest_input.extend_from_slice(name.as_bytes());
                    digest_input.extend_from_slice(&info.ggml_type.to_le_bytes());
                    digest_input.extend_from_slice(&(info.byte_len as u64).to_le_bytes());
                }
            }
            HybridSecurityModel::from_config_resident_shell(cfg)?
        } else {
            let mut canonical_map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
            for name in &tensor_names {
                let values = reader.read_tensor_f32(name)?;
                if let Some(info) = reader.tensor_info(name) {
                    digest_input.extend_from_slice(name.as_bytes());
                    digest_input.extend_from_slice(&info.ggml_type.to_le_bytes());
                    digest_input.extend_from_slice(&(info.byte_len as u64).to_le_bytes());
                }
                let canonical = normalize_gguf_canonical_name(&canonicalize_weight_name(name));
                canonical_map.insert(canonical, values);
            }
            let mut m = HybridSecurityModel::from_config_for_weight_load(cfg, 0x5456_2026_0016)?;
            m.load_from_hf_weight_map(&canonical_map)?;
            m
        };

        let sibling_tokenizer = if gguf_path.is_dir() {
            Some(gguf_path.join("tokenizer.json"))
        } else {
            gguf_path.parent().map(|p| p.join("tokenizer.json"))
        };
        let tokenizer: Arc<dyn Tokenizer> = match reader.extract_embedded_tokenizer() {
            Ok(embedded) if embedded.vocab_size() >= 256 => Arc::new(embedded),
            _ => match sibling_tokenizer {
                Some(tok_path) if tok_path.is_file() => {
                    let tok_bytes = std::fs::read(&tok_path).map_err(|e| {
                        CoreError::IoError(format!(
                            "failed to read sibling tokenizer {}: {e}",
                            tok_path.display()
                        ))
                    })?;
                    Arc::new(HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?)
                }
                _ if vocab_size == 1024 && hyperparams.tokens.is_none() => {
                    Arc::new(ByteSecurityTokenizer::tier0_micro_1024())
                }
                _ => Arc::new(GgufFallbackTokenizer::from_gguf(
                    vocab_size,
                    hyperparams.tokens,
                    hyperparams.bos_token_id,
                    hyperparams.eos_token_id,
                )),
            },
        };

        let full_digest = sha2::sha256(&digest_input);
        let mut digest16 = [0_u8; 16];
        digest16.copy_from_slice(&full_digest[..16]);

        if let Some((backend, resident_session)) = direct_cuda {
            return Ok(self.assemble_engine_with_resident(
                Arc::new(model),
                tokenizer,
                digest16,
                backend,
                resident_session,
            ));
        }

        Ok(self.assemble_engine(Arc::new(model), tokenizer, digest16))
    }

    fn assemble_engine_with_resident(
        self,
        model: Arc<HybridSecurityModel>,
        tokenizer: Arc<dyn Tokenizer>,
        weights_digest_128: [u8; 16],
        backend: Arc<dyn ComputeBackend>,
        resident_session: Box<dyn tensvode_backend_core::ResidentDecodeSession>,
    ) -> TensvodeEngine {
        let kv_stride = model.config.num_kv_heads * model.config.head_dim;
        let kv_sched = KvCacheScheduler::new(
            self.kv_pages,
            self.page_tokens,
            kv_stride,
            model.config.has_recurrent_layers(),
        );
        let env_snap = tensvode_model_ir::EnvSnapshot::capture_from_process();
        let mut rope_hash = sha2::Sha256Stream::new();
        rope_hash.update(&model.config.rope_theta.to_bits().to_le_bytes());
        rope_hash.update(&(model.config.max_context_window as u64).to_le_bytes());
        rope_hash.update(env_snap.digest.as_bytes());
        let rope_bytes = rope_hash.finalize();
        let rope_config_digest_64 = u64::from_le_bytes([
            rope_bytes[0],
            rope_bytes[1],
            rope_bytes[2],
            rope_bytes[3],
            rope_bytes[4],
            rope_bytes[5],
            rope_bytes[6],
            rope_bytes[7],
        ]);
        let base_key = CacheIsolationKey {
            isolation_domain: IsolationDomainId::authorized_public(),
            weights_digest_128,
            kv_layout_fingerprint: ((kv_stride as u64) << 16) | (self.page_tokens as u64),
            tokenizer_digest_64: tokenizer.semantic_digest_64(),
            rope_config_digest_64,
            adapter_stack_digest_128: [0_u8; 16],
        };
        let runtime = Arc::new(InferenceRuntime::new_with_resident_session(
            model,
            tokenizer,
            backend,
            kv_sched,
            base_key,
            self.worker_threads,
            resident_session,
        ));
        TensvodeEngine::new(runtime)
    }

    fn assemble_engine(
        self,
        model: Arc<HybridSecurityModel>,
        tokenizer: Arc<dyn Tokenizer>,
        weights_digest_128: [u8; 16],
    ) -> TensvodeEngine {
        let backend = self.default_backend();
        let kv_stride = model.config.num_kv_heads * model.config.head_dim;
        let kv_sched = KvCacheScheduler::new(
            self.kv_pages,
            self.page_tokens,
            kv_stride,
            model.config.has_recurrent_layers(),
        );
        let env_snap = tensvode_model_ir::EnvSnapshot::capture_from_process();
        let mut rope_hash = sha2::Sha256Stream::new();
        rope_hash.update(&model.config.rope_theta.to_bits().to_le_bytes());
        rope_hash.update(&(model.config.max_context_window as u64).to_le_bytes());
        rope_hash.update(env_snap.digest.as_bytes());
        let rope_bytes = rope_hash.finalize();
        let rope_config_digest_64 = u64::from_le_bytes([
            rope_bytes[0],
            rope_bytes[1],
            rope_bytes[2],
            rope_bytes[3],
            rope_bytes[4],
            rope_bytes[5],
            rope_bytes[6],
            rope_bytes[7],
        ]);
        let base_key = CacheIsolationKey {
            isolation_domain: IsolationDomainId::authorized_public(),
            weights_digest_128,
            kv_layout_fingerprint: ((kv_stride as u64) << 16) | (self.page_tokens as u64),
            tokenizer_digest_64: tokenizer.semantic_digest_64(),
            rope_config_digest_64,
            adapter_stack_digest_128: [0_u8; 16],
        };
        let runtime = Arc::new(InferenceRuntime::new(
            model,
            tokenizer,
            backend,
            kv_sched,
            base_key,
            self.worker_threads,
        ));
        TensvodeEngine::new(runtime)
    }
}

fn normalize_gguf_canonical_name(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("layers.")
        && let Some((idx, suffix)) = rest.split_once('.')
    {
        let mapped = match suffix {
            "attn_q.bias" => "attn.q_proj.bias",
            "attn_k.bias" => "attn.k_proj.bias",
            "attn_v.bias" => "attn.v_proj.bias",
            other => other,
        };
        return format!("layers.{idx}.{mapped}");
    }
    name.to_string()
}

/// Deterministic fallback tokenizer for GGUF models without a sibling `tokenizer.json`.
#[derive(Clone, Debug)]
struct GgufFallbackTokenizer {
    vocab: Vec<Vec<u8>>,
    matches: Vec<(Vec<u8>, TokenId)>,
    bos: Option<TokenId>,
    eos: TokenId,
    digest_64: u64,
}

impl GgufFallbackTokenizer {
    fn from_gguf(
        vocab_size: usize,
        tokens: Option<Vec<String>>,
        bos_id: Option<u32>,
        eos_id: Option<u32>,
    ) -> Self {
        let mut vocab = Vec::with_capacity(vocab_size);
        let mut matches = Vec::new();
        if let Some(tok_list) = tokens {
            for (idx, tok) in tok_list.into_iter().take(vocab_size).enumerate() {
                let normalized = tok.replace(['\u{2581}', '\u{0120}'], " ");
                let raw = normalized.into_bytes();
                if !raw.is_empty() && !tok.starts_with('<') {
                    matches.push((raw.clone(), TokenId(idx as u32)));
                }
                vocab.push(raw);
            }
        }
        while vocab.len() < vocab_size {
            let idx = vocab.len();
            if idx < 256 {
                vocab.push(vec![idx as u8]);
            } else {
                vocab.push(format!("<tok_{idx}>").into_bytes());
            }
        }
        matches.sort_by_key(|m| std::cmp::Reverse(m.0.len()));

        let bos = bos_id.filter(|&id| (id as usize) < vocab_size).map(TokenId);
        let eos = eos_id
            .filter(|&id| (id as usize) < vocab_size)
            .map_or_else(|| TokenId(vocab_size.saturating_sub(1) as u32), TokenId);

        let mut hasher = sha2::Sha256Stream::new();
        hasher.update(b"tensvode-gguf-fallback-tok-v2\n");
        hasher.update(&(vocab_size as u64).to_le_bytes());
        hasher.update(&bos.map_or(u32::MAX, |t| t.0).to_le_bytes());
        hasher.update(&eos.0.to_le_bytes());
        for (idx, entry) in vocab.iter().enumerate() {
            hasher.update(&(idx as u64).to_le_bytes());
            hasher.update(&(entry.len() as u64).to_le_bytes());
            hasher.update(entry);
        }
        let digest_bytes = hasher.finalize();
        let h = u64::from_le_bytes([
            digest_bytes[0],
            digest_bytes[1],
            digest_bytes[2],
            digest_bytes[3],
            digest_bytes[4],
            digest_bytes[5],
            digest_bytes[6],
            digest_bytes[7],
        ]);

        Self {
            vocab,
            matches,
            bos,
            eos,
            digest_64: h,
        }
    }
}

impl Tokenizer for GgufFallbackTokenizer {
    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn eos_token(&self) -> TokenId {
        self.eos
    }

    fn bos_token(&self) -> Option<TokenId> {
        self.bos
    }

    fn encode_bytes(&self, raw: &[u8], as_utf8_text: Option<&str>) -> CoreResult<EncodedInput> {
        let mut tokens = Vec::with_capacity(raw.len());
        let mut spans = Vec::with_capacity(raw.len());
        let mut pos = 0_usize;
        let vocab_len = self.vocab.len().max(1);
        while pos < raw.len() {
            let mut found: Option<(usize, TokenId)> = None;
            for (pat, tid) in &self.matches {
                if raw[pos..].starts_with(pat) {
                    found = Some((pat.len(), *tid));
                    break;
                }
            }
            let (step, tok) =
                found.unwrap_or((1, TokenId((usize::from(raw[pos]) % vocab_len) as u32)));
            let span = ByteSpan::checked_for_bytes(pos, pos + step, raw, as_utf8_text).ok_or(
                CoreError::InvalidLayout("GGUF fallback tokenizer produced invalid byte span"),
            )?;
            tokens.push(tok);
            spans.push(span);
            pos += step;
        }
        Ok(EncodedInput {
            tokens,
            byte_spans: spans,
        })
    }

    fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
        if Some(token) == self.bos || token == self.eos {
            return Ok(&[]);
        }
        self.vocab
            .get(token.0 as usize)
            .map(Vec::as_slice)
            .ok_or(CoreError::InvalidLayout("TokenId exceeds GGUF vocabulary"))
    }

    fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
        let mut out = Vec::new();
        for &t in tokens {
            out.extend_from_slice(self.token_bytes(t)?);
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    fn semantic_digest_64(&self) -> u64 {
        self.digest_64
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::RequestId;
    use tensvode_engine_core::{
        ClassifyRequest, EmbedRequest, GenerateRequest, LengthOverflowPolicy, SamplingParams,
    };
    use tensvode_engine_registry::PortableScalarBackend;

    fn serialize_f32_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut payload = Vec::new();
        for (idx, (name, shape, values)) in tensors.iter().enumerate() {
            if idx > 0 {
                header.push(',');
            }
            let start = payload.len();
            for &v in *values {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            let shape_str = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }
        header.push('}');
        let header_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn with_backend_override_selects_explicit_backend() {
        let custom: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::new());
        let builder = EngineBuilder::new().with_backend(Arc::clone(&custom));
        let selected = builder.default_backend();
        assert_eq!(
            selected.descriptor().name,
            "Tensvode Portable Scalar Host Backend"
        );
        let engine = builder.build_tier0_fixture();
        assert_eq!(engine.goodput_snapshot().submitted, 0);
    }

    #[test]
    fn default_backend_builds_tier0_engine_cleanly() {
        let builder = EngineBuilder::new().with_worker_threads(2);
        let selected = builder.default_backend();
        assert!(!selected.descriptor().name.is_empty());
        let engine = builder.build_tier0_fixture();
        assert_eq!(engine.goodput_snapshot().submitted, 0);
    }

    #[cfg(feature = "cann")]
    #[test]
    fn cann_feature_registers_and_routes_ascend_backend_handle() {
        use tensvode_cann_core::{AscendSocProfile, CannBackendHandle};

        let probed = CannBackendHandle::new_ascend910b2();
        assert!(probed.capability_axes().compile_feature_enabled);
        assert!(probed.descriptor().name.contains("Ascend"));

        let simulated = Arc::new(CannBackendHandle::new_simulated_for_ci(
            AscendSocProfile::Ascend910B2,
            64,
        ));
        assert!(simulated.capability_axes().is_executable());

        let builder = EngineBuilder::new().with_backend(simulated);
        let selected = builder.default_backend();
        assert_eq!(selected.descriptor().arch_tag, "ascend910b2");
        assert!(selected.descriptor().name.contains("Ascend 910B2"));

        let engine = builder.build_tier0_fixture();
        assert_eq!(engine.goodput_snapshot().submitted, 0);

        // Default backend selection on driverless hosts falls back cleanly without panicking.
        let fallback_builder = EngineBuilder::new().with_worker_threads(1);
        let fallback_selected = fallback_builder.default_backend();
        assert!(!fallback_selected.descriptor().name.is_empty());
    }

    #[test]
    fn build_from_hf_directory_loads_qwen2_fixture_and_runs_generate_classify_embed() {
        let unique = format!(
            "tensvode_hf_dir_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).unwrap();

        let config_json = r#"{
            "model_type": "qwen2",
            "num_hidden_layers": 1,
            "hidden_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "intermediate_size": 12,
            "vocab_size": 16,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "max_position_embeddings": 128
        }"#;
        std::fs::write(dir.join("config.json"), config_json).unwrap();

        let tokenizer_json = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "S": 0, "E": 1, "C": 2, "\u0120": 3, "k": 4, "e": 5, "y": 6,
                    "SE": 7, "SEC": 8, "\u0120k": 9, "\u0120ke": 10, "\u0120key": 11,
                    "A": 12, "B": 13
                },
                "merges": [
                    "S E",
                    "SE C",
                    "\u0120 k",
                    "\u0120k e",
                    "\u0120ke y"
                ]
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tokenizer_json).unwrap();

        // Build deterministic PyTorch `[out, in]` weights + QKV biases for the 1-layer Qwen2 config.
        let fill = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * scale)
                .collect()
        };
        let embed = fill(16 * 8, 0.05);
        let final_norm = vec![1.0_f32; 8];
        let lm_head = fill(16 * 8, 0.04);
        let in_norm = vec![1.0_f32; 8];
        let q_w = fill(8 * 8, 0.03);
        let k_w = fill(4 * 8, 0.03);
        let v_w = fill(4 * 8, 0.03);
        let q_b = fill(8, 0.01);
        let k_b = fill(4, 0.01);
        let v_b = fill(4, 0.01);
        let o_w = fill(8 * 8, 0.03);
        let post_norm = vec![1.0_f32; 8];
        let gate_w = fill(12 * 8, 0.03);
        let up_w = fill(12 * 8, 0.03);
        let down_w = fill(8 * 12, 0.03);

        let st_bytes = serialize_f32_safetensors(&[
            ("model.embed_tokens.weight", &[16, 8], &embed),
            ("model.norm.weight", &[8], &final_norm),
            ("lm_head.weight", &[16, 8], &lm_head),
            ("model.layers.0.input_layernorm.weight", &[8], &in_norm),
            ("model.layers.0.self_attn.q_proj.weight", &[8, 8], &q_w),
            ("model.layers.0.self_attn.k_proj.weight", &[4, 8], &k_w),
            ("model.layers.0.self_attn.v_proj.weight", &[4, 8], &v_w),
            ("model.layers.0.self_attn.q_proj.bias", &[8], &q_b),
            ("model.layers.0.self_attn.k_proj.bias", &[4], &k_b),
            ("model.layers.0.self_attn.v_proj.bias", &[4], &v_b),
            ("model.layers.0.self_attn.o_proj.weight", &[8, 8], &o_w),
            (
                "model.layers.0.post_attention_layernorm.weight",
                &[8],
                &post_norm,
            ),
            ("model.layers.0.mlp.gate_proj.weight", &[12, 8], &gate_w),
            ("model.layers.0.mlp.up_proj.weight", &[12, 8], &up_w),
            ("model.layers.0.mlp.down_proj.weight", &[8, 12], &down_w),
        ]);
        std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        let engine = EngineBuilder::new().build_from_hf_directory(&dir).unwrap();
        assert_eq!(engine.model_config().hidden_dim, 8);
        assert_eq!(engine.model_config().vocab_size, 16);
        assert_eq!(engine.model_config().num_gqa_layers, 1);

        let gen_resp = engine
            .generate(&GenerateRequest {
                request_id: RequestId(101),
                domain: IsolationDomainId::authorized_public(),
                prompt: b"SEC key".to_vec(),
                max_new_tokens: 3,
                sampling: SamplingParams::default(),
                stop_strings: Vec::new(),
                draft_k: 0,
                overflow_policy: LengthOverflowPolicy::RejectOverflow,
                priority: 0,
            })
            .unwrap();
        assert!(gen_resp.generated_token_count >= 1);

        let cls_resp = engine
            .classify(&ClassifyRequest {
                request_id: RequestId(102),
                payload: b"SEC key".to_vec(),
                overflow_policy: LengthOverflowPolicy::default_for_security_scan(64),
            })
            .unwrap();
        assert!(cls_resp.anomaly_score.is_finite());

        let emb_resp = engine
            .embed(&EmbedRequest {
                request_id: RequestId(103),
                payload: b"SEC key".to_vec(),
                overflow_policy: LengthOverflowPolicy::RejectOverflow,
            })
            .unwrap();
        assert_eq!(emb_resp.vector.len(), 8);
        assert!(emb_resp.vector.iter().all(|v| v.is_finite()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_from_gguf_file_loads_synthetic_gguf_v3_and_runs_generate_and_embed() {
        use tensvode_loader_gguf::{GgufV3Writer, GgufValue};

        let unique = format!(
            "tensvode_gguf_file_test_{}_{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let gguf_path = std::env::temp_dir().join(unique);

        let hidden = 8_usize;
        let q_heads = 2_usize;
        let kv_heads = 1_usize;
        let head_dim = 4_usize;
        let ffn = 16_usize;
        let vocab = 16_usize;
        let q_out = q_heads * head_dim;
        let kv_out = kv_heads * head_dim;

        let mut writer = GgufV3Writer::new();
        writer.add_metadata("general.architecture", GgufValue::Str("qwen2".to_string()));
        writer.add_metadata("qwen2.block_count", GgufValue::U32(1));
        writer.add_metadata("qwen2.embedding_length", GgufValue::U32(hidden as u32));
        writer.add_metadata("qwen2.attention.head_count", GgufValue::U32(q_heads as u32));
        writer.add_metadata(
            "qwen2.attention.head_count_kv",
            GgufValue::U32(kv_heads as u32),
        );
        writer.add_metadata("qwen2.feed_forward_length", GgufValue::U32(ffn as u32));
        writer.add_metadata("qwen2.context_length", GgufValue::U32(128));
        writer.add_metadata("qwen2.rope.freq_base", GgufValue::F32(10_000.0));
        writer.add_metadata(
            "qwen2.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        let tok_strings = vec![
            "<bos>", "S", "E", "C", " ", "k", "e", "y", "SEC", " key", "A", "B", "C2", "D", "E2",
            "<eos>",
        ];
        writer.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                tok_strings
                    .into_iter()
                    .map(|s| GgufValue::Str(s.to_string()))
                    .collect(),
            ),
        );
        writer.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
        writer.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(15));

        let fill = |len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * scale)
                .collect()
        };

        writer
            .add_f32_tensor(
                "token_embd.weight",
                vec![hidden, vocab],
                &fill(vocab * hidden, 0.05),
            )
            .unwrap();
        writer
            .add_f32_tensor("output_norm.weight", vec![hidden], &vec![1.0_f32; hidden])
            .unwrap();
        writer
            .add_q4_0_tensor(
                "output.weight",
                vec![hidden, vocab],
                &fill(vocab * hidden, 0.04),
            )
            .unwrap();
        writer
            .add_f32_tensor(
                "blk.0.attn_norm.weight",
                vec![hidden],
                &vec![1.0_f32; hidden],
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.attn_q.weight",
                vec![hidden, q_out],
                &fill(q_out * hidden, 0.03),
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.attn_k.weight",
                vec![hidden, kv_out],
                &fill(kv_out * hidden, 0.03),
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.attn_v.weight",
                vec![hidden, kv_out],
                &fill(kv_out * hidden, 0.03),
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.attn_output.weight",
                vec![q_out, hidden],
                &fill(hidden * q_out, 0.03),
            )
            .unwrap();
        writer
            .add_f32_tensor(
                "blk.0.ffn_norm.weight",
                vec![hidden],
                &vec![1.0_f32; hidden],
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.ffn_gate.weight",
                vec![hidden, ffn],
                &fill(ffn * hidden, 0.03),
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.ffn_up.weight",
                vec![hidden, ffn],
                &fill(ffn * hidden, 0.03),
            )
            .unwrap();
        writer
            .add_q4_0_tensor(
                "blk.0.ffn_down.weight",
                vec![ffn, hidden],
                &fill(hidden * ffn, 0.03),
            )
            .unwrap();

        let gguf_bytes = writer.serialize().unwrap();
        std::fs::write(&gguf_path, gguf_bytes).unwrap();

        let engine = EngineBuilder::new()
            .build_from_gguf_file(&gguf_path)
            .unwrap();
        assert_eq!(engine.model_config().hidden_dim, hidden);
        assert_eq!(engine.model_config().vocab_size, vocab);
        assert_eq!(engine.model_config().num_gqa_layers, 1);

        let gen_resp = engine
            .generate(&GenerateRequest {
                request_id: RequestId(201),
                domain: IsolationDomainId::authorized_public(),
                prompt: b"SEC key".to_vec(),
                max_new_tokens: 3,
                sampling: SamplingParams::default(),
                stop_strings: Vec::new(),
                draft_k: 0,
                overflow_policy: LengthOverflowPolicy::RejectOverflow,
                priority: 0,
            })
            .unwrap();
        assert!(gen_resp.generated_token_count >= 1);

        let emb_resp = engine
            .embed(&EmbedRequest {
                request_id: RequestId(202),
                payload: b"SEC key".to_vec(),
                overflow_policy: LengthOverflowPolicy::RejectOverflow,
            })
            .unwrap();
        assert_eq!(emb_resp.vector.len(), hidden);
        assert!(emb_resp.vector.iter().all(|v| v.is_finite()));

        let _ = std::fs::remove_file(&gguf_path);
    }
}
