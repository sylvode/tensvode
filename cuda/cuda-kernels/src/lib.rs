//! `tensvode-cuda-kernels` -- Embedded SM70+ PTX 7.8 / 8.x kernel modules, occupancy estimator, and
//! Volta (`SM70` synchronous shared-memory) vs Ampere/Hopper/Blackwell (`SM80+` / `SM100`) pipeline selector.

#[allow(clippy::chunks_exact_to_as_chunks, clippy::collapsible_if)]
pub mod cuda_device_receipt;
#[allow(clippy::chunks_exact_to_as_chunks, clippy::collapsible_if)]
pub mod cuda_ds41;
pub mod cuda_ds_quant_src;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod cuda_gemma4;
pub mod cuda_gemma4_src;
#[allow(clippy::chunks_exact_to_as_chunks)]
pub mod cuda_gguf_batch;
pub mod cuda_gguf_batch_src;
pub mod cuda_gguf_dp4a_src;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod cuda_gguf_kquant;
pub mod cuda_gguf_kquant_src;
pub mod cuda_gguf_prefill;
#[allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]
pub mod cuda_inkling2;
pub mod cuda_inkling2_causal;
pub mod cuda_inkling2_loop1_fast;
pub mod cuda_inkling2_src;
pub mod cuda_inkling2_tap;
#[allow(clippy::chunks_exact_to_as_chunks)]
pub mod cuda_quant_fa;
pub mod cuda_quant_provider;
pub mod cuda_quant_qat;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod cuda_qwen35_dense;
pub mod cuda_qwen35_src;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod cuda_qwen4;
pub mod cuda_qwen4_src;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod cuda_resident;
pub mod cuda_resident_1m;
pub mod cuda_resident_prefill;
pub mod cuda_resident_prefill_src;
pub use cuda_resident_prefill::{Fp8PrefillBackend, select_fp8_prefill_backend};
pub mod cuda_resident_quant;
pub mod cuda_resident_quant_src;
pub mod cuda_resident_src;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod cuda_resident_tp;
pub mod cuda_sm100_nvfp4_tcgen05_src;
pub mod cuda_sm90_fp8_wgmma_src;
#[allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]
pub mod cuda_sm90_sm100_tc;
pub mod cuda_stream_train;
#[allow(clippy::manual_is_multiple_of)]
pub mod cuda_train_bwd;
pub mod cuda_train_bwd_src;
pub mod cuda_train_qlora;
pub mod cuda_train_qlora_src;
pub use cuda_device_receipt::{
    CudaActualBackend, CudaDeferredFreeError, CudaExecutionReceipt, CudaLayerDiff,
    CudaReceiptExpectation, CudaStepControlCoordinator, CudaStepControlFrame,
    StagedAllocationGuard, StagedDeviceAllocEntry, compute_cuda_layer_diff,
    precision_supported_on_sm, verify_cuda_receipt_authentic,
};
pub use cuda_ds_quant_src::{
    CUDA_DS_IH4_SWAR_GEMV_SOURCE, CUDA_DS_PAIR_GEMV_SOURCE, CUDA_GGML_NVFP4_G64_GEMV_SOURCE,
    CUDA_IQ2_S_GEMV_SOURCE, CUDA_MXFP4_UE8M0_GEMV_SOURCE, CUDA_SM70_W4A16_DP4A_SOURCE,
    CUDA_SM80_BF16_TC_SOURCE, DsQuantCudaKernelSpec, compile_ds_quant_cuda_kernel_nvrtc,
    ds_quant_cuda_catalog, find_ds_quant_cuda_kernel, verify_cuda_ih4_zero_shared_lut,
    verify_cuda_nvrtc_header_free, verify_cuda_pair_u16_index, verify_cuda_sm70_source_purity,
};
pub use cuda_ds41::{
    CUDA_DS41_BATCH_SOURCE, CUDA_DS41_CONTEXT_BASELINE_1M, CUDA_DS41_DEFAULT_LAYERS,
    CUDA_DS41_INITIAL_KV_CAPACITY, CUDA_DS41_MAX_BATCH, CudaDs41DedupExpertRef, CudaDs41GraphCache,
    CudaDs41GraphInvalidationReason, CudaDs41GraphKey, CudaDs41GraphOps, CudaDs41GraphStats,
    CudaDs41LinearRef, CudaDs41LiveSingleStreamSession, CudaDs41MultiGpuRuntime,
    CudaDs41RuntimeInfo, CudaDs41SharedExpertRef, CudaDs41SingleStreamConfig,
    CudaDs41SingleStreamPipe, LiveCudaDriverGraphOps, cuda_ds41_active_summary,
    global_cuda_ds41_runtime,
};
pub use cuda_gemma4::{
    CUDA_GEMMA4_MAX_PREFILL_BATCH, CudaGemma4ArchParams, CudaGemma4Config, CudaGemma4LayerUpload,
    CudaGemma4ModelUpload, CudaGemma4PrefixSnapshot, CudaGemma4QuantKind,
    CudaGemma4QuantMatrixUpload, CudaResidentGemma4Session, compute_cuda_gemma4_inv_freqs_f32,
    initial_gemma4_global_kv_cap, validate_cuda_gemma4_upload,
};
pub use cuda_gemma4_src::{CUDA_GEMMA4_KERNEL_NAMES, CUDA_GEMMA4_RESIDENT_SOURCE};
pub use cuda_gguf_kquant::{
    CudaGgufLayerRef, CudaGgufMatrixRef, CudaGgufResidentSession, CudaGgufResidentSpec,
    CudaGgufSlabExecutor, GGML_BF16, GGML_F16, GGML_F32, GGML_IQ4_XS, GGML_NVFP4, GGML_Q4_0,
    GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, ggml_cuda_block_layout, ggml_cuda_row_layout,
};
pub use cuda_gguf_kquant_src::CUDA_GGUF_KQUANT_SOURCE;
pub use cuda_inkling2::{
    CudaInk2MoeQuantKind, CudaInkling2Config, CudaInkling2HeaderUpload, CudaInkling2KvPlan,
    CudaInkling2LayerUpload, CudaInkling2LoopLayerUpload, CudaResidentInkling2Session,
    plan_cuda_inkling2_kv_budget,
};
pub use cuda_inkling2_src::CUDA_INKLING2_RESIDENT_SOURCE;
pub use cuda_quant_fa::{
    CUDA_SRC_FLASH_ATTN3_GQA_QUANT_KV, CUDA_SRC_FP8_NVFP4_TENSORCORE, CUDA_SRC_KQUANT_MOE_GEMV,
    CudaDeviceExpertMap, CudaExpertKey, CudaQuantKernelSpec, CudaSlotBinding,
    cuda_quant_fa_kernel_catalog, validate_ptx_module,
};
pub use cuda_quant_provider::{
    CudaEventLeaseHandle, CudaEventLeaseTracker, CudaPairExecutionTier, CudaQuantDispatchDecision,
    CudaQuantDispatchRequest, FORMAT_GGML_NVFP4_G64, FORMAT_TV_NVFP4_G16_BLACKWELL,
    HOPPER_TMA_MIN_ALIGN_BYTES, HOPPER_TMA_SWIZZLE_128B, Nvfp4ExecutionTarget, Nvfp4WireFormat,
    classify_cuda_pair_tier, select_cuda_quant_dispatch, validate_hopper_tma_alignment,
    validate_nvfp4_dispatch_format,
};
pub use cuda_quant_qat::{CUDA_QUANT_QAT_SOURCE, CudaPrimaryQatOutcome, CudaQuantQatSession};
pub use cuda_qwen4::{
    CudaQwen4AttnUpload, CudaQwen4Config, CudaQwen4DeltaNetUpload, CudaQwen4ExpertSlabUpload,
    CudaQwen4FullAttnUpload, CudaQwen4HcUpload, CudaQwen4LayerUpload, CudaQwen4MatrixUpload,
    CudaQwen4ModelUpload, CudaQwen4MoeUpload, CudaQwen4PleUpload, CudaQwen4PrefixSnapshot,
    CudaResidentQwen4Session, qwen4_cuda_block_layout,
};
pub use cuda_qwen4_src::CUDA_QWEN4_RESIDENT_SOURCE;
pub use cuda_qwen35_dense::{
    CUDA_QWEN35_PREFILL_CHUNK, CudaQwen35AttnUpload, CudaQwen35Config, CudaQwen35DeltaNetUpload,
    CudaQwen35DenseFfnUpload, CudaQwen35FullAttnUpload, CudaQwen35LayerUpload,
    CudaQwen35MatrixUpload, CudaQwen35ModelUpload, CudaQwen35PrefixSnapshot,
    CudaResidentQwen35Session, DEFAULT_CUDA_QWEN35_INITIAL_KV_TOKENS,
    initial_qwen35_cuda_kv_capacity, next_growing_qwen35_cuda_kv_capacity,
    qwen35_cuda_block_layout, validate_cuda_qwen35_upload,
};
pub use cuda_qwen35_src::CUDA_QWEN35_DENSE_SOURCE;
pub use cuda_resident::{
    CUDA_Q4_0_BLOCK_BYTES, CUDA_Q4_0_BLOCK_ELEMS, CudaResidentDecodeSession,
    CudaResidentLayerWeightsRef, CudaResidentPrecision, CudaResidentSpec,
};
pub use cuda_resident_1m::{
    compute_cuda_yarn_inv_freqs_explicit, compute_cuda_yarn_inv_freqs_f32,
    initial_cuda_kv_capacity_for_1m, next_growing_cuda_kv_capacity,
};
pub use cuda_resident_quant::{
    CUDA_NVFP4_BLOCK_ELEMS, PackedQuantizedTensorPlan, f32_to_fp4_e2m1, f32_to_fp8_e4m3,
    fp4_e2m1_to_f32, fp8_e4m3_to_f32, pack_f32_transposed_to_fp8_e4m3,
    pack_f32_transposed_to_nvfp4_split, pack_weight_for_sm_dispatch,
};
pub use cuda_resident_quant_src::CUDA_RESIDENT_QUANT_EXT_SOURCE;
pub use cuda_resident_src::CUDA_RESIDENT_SM70_SOURCE;
pub use cuda_resident_tp::{
    CUDA_RESIDENT_TP_ALLREDUCE_SOURCE, CudaResidentTpSession, CudaTpAllReduceMode,
};
pub use cuda_sm90_sm100_tc::{
    CUDA_SM90_FP8_TC_SOURCE, CUDA_SM100_NVFP4_TC_SOURCE, CudaQuantMode, Sm90Sm100KernelCatalog,
    Sm90Sm100KernelSpec, SmTensorCoreTier, TC_KV_CONTEXT_BASELINE_1M, TcGemmParityReport,
    TensorCoreDispatchPlan, select_tensor_core_tier, validate_guarded_cuda_source_for_sm,
    validate_tc_dispatch_for_sm, verify_fp8_tc_gemm_parity, verify_nvfp4_tc_gemm_parity,
};
#[cfg(unix)]
pub use cuda_stream_train::CudaPinnedHostBuffer;
pub use cuda_stream_train::{
    CUDA_NATIVE_STREAM_BWD_KERNELS, CUDA_NATIVE_STREAM_BWD_SOURCE, CudaPrecisionGateDecision,
    CudaStreamHardwareStatus, CudaStreamPrecisionGate, CudaStreamPrecisionMode,
    CudaStreamStepReceipt, CudaStreamTimelineTracker, CudaStreamTrainConfig,
    CudaStreamTrainSession, CudaWeightSlotLease, CudaWeightSlotPhase, GatedBridgeBwdOutput,
    LinearLoraBwdOutput, compute_transfer_overlap_ratio, cpu_ref_chunked_ce_lse_bwd_f32,
    cpu_ref_embedding_scatter_add_f32, cpu_ref_gated_bridge_bwd_f32, cpu_ref_linear_lora_bwd_f32,
    cpu_ref_rmsnorm_bwd_dx_dgamma_f32, interval_union_len_ns, probe_cuda_stream_hardware_status,
    verify_cuda_native_stream_bwd_source,
};
pub use cuda_train_bwd::{CUDA_TRAIN_BACKWARD_SM70_SOURCE, CudaTrainBackwardSession};
pub use cuda_train_qlora::{
    CudaBaseMatrix, CudaTrainPrecision, CudaTrainQloraExt, f32_to_bf16_bits, f32_to_f16_bits,
};
pub use cuda_train_qlora_src::CUDA_TRAIN_QLORA_SM70_SOURCE;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{CudaDeviceProfile, SmVersion};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaPipelineStrategy {
    VoltaSharedMemSyncHmma,
    AmpereAsyncCpMma,
    HopperTmaWgmma,
}

#[must_use]
pub const fn select_pipeline_strategy(profile: &CudaDeviceProfile) -> CudaPipelineStrategy {
    if profile.has_tma_wgmma {
        CudaPipelineStrategy::HopperTmaWgmma
    } else if profile.has_cp_async {
        CudaPipelineStrategy::AmpereAsyncCpMma
    } else {
        CudaPipelineStrategy::VoltaSharedMemSyncHmma
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaKernelSpec {
    pub symbol: &'static str,
    pub symbol_nul: &'static [u8],
    pub min_sm: SmVersion,
    pub registers_per_thread: u32,
    pub default_block_threads: u32,
    pub dynamic_shared_bytes: usize,
    pub ptx_header_stub: &'static str,
    pub ptx_image_nul: &'static [u8],
}

pub const PTX_TV_MATMUL_F32_NUL: &[u8] = b"\
.version 7.8
.target sm_70
.address_size 64
.visible .entry tv_gemm_splitk_f32(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_c,
    .param .u32 param_m,
    .param .u32 param_k,
    .param .u32 param_n,
    .param .f32 param_eps
) {
    .reg .pred %p<2>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_c];
    ld.param.u32 %r3, [param_m];
    ld.param.u32 %r4, [param_k];
    ld.param.u32 %r5, [param_n];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r6, %r0, %r1, %r2;

    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_EXIT;
    mul.lo.u32 %r7, %r3, %r5;
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_EXIT;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;

L_K_LOOP:
    setp.ge.u32 %p1, %r10, %r4;
    @%p1 bra L_K_DONE;

    mad.lo.u32 %r11, %r8, %r4, %r10;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];

    mad.lo.u32 %r12, %r10, %r5, %r9;
    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];

    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, 1;
    bra L_K_LOOP;

L_K_DONE:
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.f32 [%rd8], %f0;

L_EXIT:
    ret;
}
\0";

pub const PTX_TV_RMSNORM_F32_NUL: &[u8] = b"\
.version 7.8
.target sm_70
.address_size 64
.visible .entry tv_fused_add_rmsnorm_f32(
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u64 param_out,
    .param .u32 param_rows,
    .param .u32 param_hidden,
    .param .u32 param_unused,
    .param .f32 param_eps
) {
    .reg .pred %p<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_w];
    ld.param.u64 %rd2, [param_out];
    ld.param.u32 %r3, [param_rows];
    ld.param.u32 %r4, [param_hidden];
    ld.param.f32 %f0, [param_eps];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r5, %r0, %r1, %r2;

    setp.ge.u32 %p0, %r5, %r3;
    @%p0 bra L_EXIT;
    setp.eq.u32 %p0, %r4, 0;
    @%p0 bra L_EXIT;

    mul.lo.u32 %r6, %r5, %r4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r7, 0;

L_SUM_LOOP:
    setp.ge.u32 %p1, %r7, %r4;
    @%p1 bra L_SUM_DONE;

    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];
    fma.rn.f32 %f1, %f2, %f2, %f1;

    add.u32 %r7, %r7, 1;
    bra L_SUM_LOOP;

L_SUM_DONE:
    cvt.rn.f32.u32 %f3, %r4;
    div.rn.f32 %f4, %f1, %f3;
    add.f32 %f5, %f4, %f0;
    rsqrt.approx.f32 %f6, %f5;
    mov.u32 %r7, 0;

L_NORM_LOOP:
    setp.ge.u32 %p1, %r7, %r4;
    @%p1 bra L_EXIT;

    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f2, [%rd4];

    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f7, [%rd6];

    mul.f32 %f8, %f2, %f6;
    mul.f32 %f9, %f8, %f7;
    add.u64 %rd7, %rd2, %rd3;
    st.global.f32 [%rd7], %f9;

    add.u32 %r7, %r7, 1;
    bra L_NORM_LOOP;

L_EXIT:
    ret;
}
\0";

pub const PTX_TV_PAGED_GQA_F32_NUL: &[u8] = b"\
.version 7.8
.target sm_70
.address_size 64
.visible .entry tv_paged_gqa_decode_f32(
    .param .u64 param_q,
    .param .u64 param_kv,
    .param .u64 param_out,
    .param .u32 param_heads,
    .param .u32 param_seq,
    .param .u32 param_dim,
    .param .f32 param_scale
) {
    .reg .pred %p<2>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd0, [param_q];
    ld.param.u64 %rd1, [param_kv];
    ld.param.u64 %rd2, [param_out];
    ld.param.u32 %r3, [param_heads];
    ld.param.u32 %r4, [param_seq];
    ld.param.u32 %r5, [param_dim];
    ld.param.f32 %f0, [param_scale];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r6, %r0, %r1, %r2;

    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_EXIT;
    mul.lo.u32 %r7, %r3, %r5;
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_EXIT;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;

    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.f32 %f2, %f1, %f0;

    mov.f32 %f3, 0f00000000;
    mul.lo.u32 %r10, %r8, %r4;
    mov.u32 %r11, 0;

L_SEQ_LOOP:
    setp.ge.u32 %p1, %r11, %r4;
    @%p1 bra L_SEQ_DONE;

    add.u32 %r12, %r10, %r11;
    mad.lo.u32 %r12, %r12, %r5, %r9;
    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f4, [%rd6];

    fma.rn.f32 %f3, %f2, %f4, %f3;
    add.u32 %r11, %r11, 1;
    bra L_SEQ_LOOP;

L_SEQ_DONE:
    add.u64 %rd6, %rd2, %rd3;
    st.global.f32 [%rd6], %f3;

L_EXIT:
    ret;
}
\0";

/// Packed 4-bit unsigned nibble (`(nib - 8) * param_scale`) dequantizing GEMV PTX kernel
/// (`param_qweight` holds packed 4-bit pairs, 2 K-elements per byte, `A4-C3`).
pub const PTX_TV_MARLIN_Q4K_NUL: &[u8] = b"\
.version 8.0
.target sm_80
.address_size 64
.visible .entry tv_marlin_q4k_gemv_f32(
    .param .u64 param_x,
    .param .u64 param_qweight,
    .param .u64 param_out,
    .param .u32 param_m,
    .param .u32 param_k,
    .param .u32 param_n,
    .param .f32 param_scale
) {
    .reg .pred %p<2>;
    .reg .u32 %r<19>;
    .reg .s32 %s<2>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_qweight];
    ld.param.u64 %rd2, [param_out];
    ld.param.u32 %r3, [param_m];
    ld.param.u32 %r4, [param_k];
    ld.param.u32 %r5, [param_n];
    ld.param.f32 %f3, [param_scale];

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r6, %r0, %r1, %r2;

    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra L_EXIT;
    mul.lo.u32 %r7, %r3, %r5;
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_EXIT;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r10, 0;
    shr.u32 %r13, %r4, 1;

L_K_LOOP:
    setp.ge.u32 %p1, %r10, %r4;
    @%p1 bra L_K_DONE;

    mad.lo.u32 %r11, %r8, %r4, %r10;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.f32 %f1, [%rd4];

    shr.u32 %r14, %r10, 1;
    mad.lo.u32 %r12, %r9, %r13, %r14;
    cvt.u64.u32 %rd5, %r12;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.u8 %r15, [%rd6];
    and.b32 %r16, %r10, 1;
    shl.b32 %r16, %r16, 2;
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 15;
    sub.s32 %s0, %r17, 8;
    cvt.rn.f32.s32 %f2, %s0;

    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r10, %r10, 1;
    bra L_K_LOOP;

L_K_DONE:
    mul.f32 %f0, %f0, %f3;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.f32 [%rd8], %f0;

L_EXIT:
    ret;
}
\0";

static BUILTIN_CUDA_KERNELS: [CudaKernelSpec; 4] = [
    CudaKernelSpec {
        symbol: "tv_gemm_splitk_f32",
        symbol_nul: b"tv_gemm_splitk_f32\0",
        min_sm: SmVersion::VOLTA_SM70,
        registers_per_thread: 64,
        default_block_threads: 128,
        dynamic_shared_bytes: 32 * 1024,
        ptx_header_stub: ".version 7.8 .target sm_70 .address_size 64",
        ptx_image_nul: PTX_TV_MATMUL_F32_NUL,
    },
    CudaKernelSpec {
        symbol: "tv_fused_add_rmsnorm_f32",
        symbol_nul: b"tv_fused_add_rmsnorm_f32\0",
        min_sm: SmVersion::VOLTA_SM70,
        registers_per_thread: 32,
        default_block_threads: 256,
        dynamic_shared_bytes: 4 * 1024,
        ptx_header_stub: ".version 7.8 .target sm_70 .address_size 64",
        ptx_image_nul: PTX_TV_RMSNORM_F32_NUL,
    },
    CudaKernelSpec {
        symbol: "tv_paged_gqa_decode_f32",
        symbol_nul: b"tv_paged_gqa_decode_f32\0",
        min_sm: SmVersion::VOLTA_SM70,
        registers_per_thread: 48,
        default_block_threads: 128,
        dynamic_shared_bytes: 24 * 1024,
        ptx_header_stub: ".version 7.8 .target sm_70 .address_size 64",
        ptx_image_nul: PTX_TV_PAGED_GQA_F32_NUL,
    },
    CudaKernelSpec {
        symbol: "tv_marlin_q4k_gemv_f32",
        symbol_nul: b"tv_marlin_q4k_gemv_f32\0",
        min_sm: SmVersion::AMPERE_SM80,
        registers_per_thread: 64,
        default_block_threads: 256,
        dynamic_shared_bytes: 48 * 1024,
        ptx_header_stub: ".version 8.0 .target sm_80 .address_size 64",
        ptx_image_nul: PTX_TV_MARLIN_Q4K_NUL,
    },
];

#[must_use]
pub const fn builtin_cuda_kernels() -> &'static [CudaKernelSpec] {
    &BUILTIN_CUDA_KERNELS
}

/// Verifies that a PTX kernel image contains a valid PTX header (`.version`, `.target`,
/// `.visible .entry`) and real compute instructions (`ld.param`, `ld.global`, `st.global`,
/// `fma.rn.f32`) rather than an empty `ret;`-only stub.
pub fn validate_ptx_kernel_body(ptx: &[u8]) -> CoreResult<()> {
    let trimmed = match ptx.iter().position(|&b| b == 0) {
        Some(pos) => &ptx[..pos],
        None => ptx,
    };
    let text = std::str::from_utf8(trimmed)
        .map_err(|_| CoreError::ArtifactVerify("PTX image is not valid UTF-8"))?;
    if text.trim().is_empty() {
        return Err(CoreError::ArtifactVerify("PTX image is empty"));
    }
    if !text.contains(".version") || !text.contains(".target") || !text.contains(".visible .entry")
    {
        return Err(CoreError::ArtifactVerify(
            "PTX image missing required header directives (.version, .target, .visible .entry)",
        ));
    }
    let body_start = text.find('{').ok_or(CoreError::ArtifactVerify(
        "PTX kernel missing opening brace",
    ))?;
    let body_end = text.rfind('}').ok_or(CoreError::ArtifactVerify(
        "PTX kernel missing closing brace",
    ))?;
    if body_end <= body_start {
        return Err(CoreError::ArtifactVerify("PTX kernel body is malformed"));
    }
    let body = &text[body_start + 1..body_end];
    if body.trim() == "ret;" {
        return Err(CoreError::ArtifactVerify(
            "PTX kernel body is an empty ret;-only stub",
        ));
    }
    for required in ["ld.param", "ld.global", "st.global", "fma.rn.f32"] {
        if !body.contains(required) {
            return Err(CoreError::ArtifactVerify(
                "PTX kernel body missing required compute instructions",
            ));
        }
    }
    Ok(())
}

/// Validates register & dynamic shared-memory budgets and returns active blocks per SM.
pub fn query_kernel_occupancy_for_device(
    profile: &CudaDeviceProfile,
    spec: &CudaKernelSpec,
) -> CoreResult<u32> {
    if profile.sm < spec.min_sm {
        return Err(CoreError::Unsupported(
            "CUDA kernel requires higher SM compute capability than target device",
        ));
    }
    if spec.dynamic_shared_bytes > profile.max_shared_mem_per_block_optin {
        return Err(CoreError::ResourceExhausted(
            "CUDA kernel dynamic shared memory exceeds device opt-in limit",
        ));
    }
    let regs_per_block = spec
        .registers_per_thread
        .saturating_mul(spec.default_block_threads);
    if regs_per_block == 0 || regs_per_block > profile.max_registers_per_block {
        return Err(CoreError::ResourceExhausted(
            "CUDA kernel register footprint exceeds SM register file",
        ));
    }
    let by_regs = profile.max_registers_per_block / regs_per_block;
    let by_smem = profile
        .max_shared_mem_per_block_optin
        .checked_div(spec.dynamic_shared_bytes)
        .map_or(16, |v| v as u32);
    Ok(by_regs.min(by_smem).clamp(1, 32))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::DeviceId;

    #[test]
    fn sm70_blocks_sm80_marlin_kernel_while_accepting_sm70_ptx_modules() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        let a100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 80);
        assert_eq!(
            select_pipeline_strategy(&v100),
            CudaPipelineStrategy::VoltaSharedMemSyncHmma
        );
        assert_eq!(
            select_pipeline_strategy(&a100),
            CudaPipelineStrategy::AmpereAsyncCpMma
        );

        let kernels = builtin_cuda_kernels();
        assert!(query_kernel_occupancy_for_device(&v100, &kernels[0]).unwrap() >= 1);
        assert!(query_kernel_occupancy_for_device(&v100, &kernels[3]).is_err());
        assert!(query_kernel_occupancy_for_device(&a100, &kernels[3]).unwrap() >= 1);
    }

    #[test]
    fn embedded_ptx_kernels_contain_valid_compute_instructions() {
        validate_ptx_kernel_body(PTX_TV_MATMUL_F32_NUL).unwrap();
        validate_ptx_kernel_body(PTX_TV_RMSNORM_F32_NUL).unwrap();
        validate_ptx_kernel_body(PTX_TV_PAGED_GQA_F32_NUL).unwrap();
        validate_ptx_kernel_body(PTX_TV_MARLIN_Q4K_NUL).unwrap();
    }

    #[test]
    fn rejects_empty_ret_only_ptx_stub() {
        let empty_stub = b"\
.version 7.8
.target sm_70
.address_size 64
.visible .entry tv_empty_stub(
    .param .u64 param_a
) {
    ret;
}
\0";
        assert!(validate_ptx_kernel_body(empty_stub).is_err());
    }
}
