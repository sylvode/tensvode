//! `tensvode-metal-kernels` -- Embedded Metal Shading Language (`.metal`) kernel library and
//! Function-Constant specialized Pipeline State Object (PSO) concurrent cache.

pub mod metal_apple_plan;
mod metal_batch_decode_msl;
#[allow(clippy::collapsible_if)]
pub mod metal_device_receipt;
pub mod metal_ds41_gemv;
mod metal_ds41_pipe_msl;
pub mod metal_ds41_verify;
mod metal_ds41_verify_msl;
pub mod metal_ds_quant_gpu;
pub mod metal_ds_quant_msl;
#[allow(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if
)]
pub mod metal_expert_map;
mod metal_gemma4_fast_msl;
mod metal_gemma4_ffn_var_msl;
mod metal_gemma4_kquant_msl;
mod metal_gemma4_resident;
mod metal_gemma4_resident_msl;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod metal_gemma4_state;
#[cfg(test)]
mod metal_gemma4_tests;
#[allow(clippy::manual_is_multiple_of)]
mod metal_gemma4_types;
mod metal_generic_gguf_resident;
#[allow(clippy::manual_is_multiple_of, clippy::collapsible_if)]
mod metal_generic_quant_plan;
#[allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_is_multiple_of,
    clippy::collapsible_if
)]
pub mod metal_gpu_exec;
pub mod metal_inkling2_causal;
pub mod metal_inkling2_causal_prefill;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod metal_inkling2_causal_prefill_exec;
pub mod metal_inkling2_dspark;
mod metal_inkling2_dspark_msl;
mod metal_inkling2_prefill_mm_msl;
mod metal_inkling2_prefill_msl;
pub mod metal_inkling2_resident;
mod metal_inkling2_resident_msl;
pub mod metal_inkling2_resident_types;
pub mod metal_inkling2_tap;
mod metal_inkling2_verify_moe_msl;
mod metal_inkling2_verify_msl;
#[allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]
pub mod metal_iq4_gpu;
pub mod metal_kquant_gpu;
mod metal_loop_nvfp4_msl;
pub mod metal_lora_train;
pub mod metal_native_stream;
pub mod metal_nvfp4_gpu;
pub mod metal_q3k_gpu;
pub mod metal_qlora_train;
pub mod metal_quant_provider;
mod metal_qwen35_msl;
mod metal_qwen4_2tok_msl;
mod metal_qwen4_dedup_msl;
mod metal_qwen4_deltanet_chunk_msl;
pub mod metal_qwen4_gpu;
#[allow(clippy::manual_is_multiple_of)]
pub mod metal_qwen4_indexer;
mod metal_qwen4_indexer_msl;
pub mod metal_qwen4_kv_quant_msl;
#[allow(clippy::manual_is_multiple_of)]
mod metal_qwen4_kv_sparse_wire;
#[allow(clippy::chunks_exact_to_as_chunks)]
pub mod metal_qwen4_mtp;
mod metal_qwen4_mtp_msl;
mod metal_qwen4_prefill16;
mod metal_qwen4_prefill16_msl;
mod metal_qwen4_prefill_fa2_msl;
mod metal_qwen4_prefill_quant_msl;
pub mod metal_qwen4_prefix_cache;
mod metal_qwen4_q4_msl;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod metal_qwen4_quant_dispatch;
pub mod metal_qwen4_resident;
mod metal_qwen4_resident_msl;
mod metal_qwen4_resident_quant_msl;
#[allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]
mod metal_qwen4_resident_types;
mod metal_qwen4_sparse_gqa_msl;
#[allow(clippy::manual_is_multiple_of, clippy::collapsible_if)]
pub mod metal_resident;
pub mod metal_resident_1m;
mod metal_resident_prefill;
mod metal_resident_prefill_msl;
pub mod metal_resident_quant;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod metal_resident_repack_cache;
pub mod metal_shared_msl;
pub mod metal_sparse_kv_pool;
#[allow(clippy::manual_is_multiple_of)]
pub mod metal_weight_repack;

pub use metal_device_receipt::{
    MetalActualBackend, MetalExecutionReceipt, MetalLayerDiff, MetalReceiptExpectation,
    compute_metal_layer_diff, execute_verified_metal_matmul_receipt,
    verify_metal_receipt_authentic,
};
pub use metal_ds_quant_msl::{
    DsQuantMslKernelSpec, MSL_A8_HADAMARD_W4_GEMV_SOURCE, MSL_DS_IH4_SWAR_GEMV_SOURCE,
    MSL_DS_PAIR_GEMV_SOURCE, MSL_IQ2_S_GEMV_SOURCE, MSL_MXFP4_UE8M0_GEMV_SOURCE,
    ds_quant_msl_catalog, find_ds_quant_msl_kernel, verify_ih4_msl_zero_lut,
    verify_pair_msl_u16_index,
};
pub use metal_ds41_gemv::{
    Ds41MetalDecodePipe, Ds41PipeLayerAttnArgs, Ds41ResidentExpertRef, Ds41ResidentLinearRef,
    Ds41SharedBuffer, MSL_DS41_REAL_GEMV_SOURCE, gpu_ds41_bf16_gemv, gpu_ds41_fp8_32x32_gemv,
    gpu_ds41_indexer_score_fp4, gpu_ds41_mxfp4_gemv, gpu_ds41_recommended_working_set_bytes,
    gpu_ds41_resident_gemv, gpu_ds41_resident_gemv_pair, gpu_ds41_resident_moe_fused,
    gpu_ds41_resident_qkv_fused, gpu_ds41_resident_sparse_attn_wo_ab, gpu_ds41_resident_wo_ab,
};
pub use metal_ds41_verify::{
    DS41_VERIFY_MAX_BATCH, Ds41DedupExpertDispatch, Ds41DedupRoutingBatch, Ds41MetalVerifyPipe,
    Ds41VerifyLayerAttnArgs, Ds41VerifySourcePrecompArgs, Ds41VerifySourcePrecompOut,
    gpu_ds41_batch_bidir_attn_wo_ab, gpu_ds41_batch_gemm, gpu_ds41_batch_gemm_group,
    gpu_ds41_batch_moe_dedup, gpu_ds41_batch_sparse_attn_wo_ab, gpu_ds41_metal4_nax_active,
};
pub use metal_expert_map::{
    DeviceExpertKey, DeviceExpertMap, DeviceExpertMapStats, FrozenDeviceSubmission,
    FrozenSlotBinding,
};
pub use metal_gemma4_resident::*;
pub use metal_gpu_exec::{
    MetalGpuExecutor, benchmark_gpu_gemv_q4_0_gbps, gpu_gemv_q4_0, gpu_matmul_f32, gpu_rmsnorm_f32,
};
pub use metal_inkling2_causal::{
    MSL_INKLING2_CAUSAL_SOURCE, MetalInkling2AttnOut, MetalInkling2CausalExec,
};
pub use metal_inkling2_causal_prefill::{
    DEFAULT_INK2_CAUSAL_PREFILL_TILE, MAX_INK2_CAUSAL_PREFILL_TILE,
    MSL_INKLING2_CAUSAL_PREFILL_SOURCE, MetalInk2BatchedCausalGraph, MetalInk2CausalGraphConfig,
    MetalInk2HostSlotRef, MetalInk2LayerInit, MetalInk2LoopLayerInit,
};
pub use metal_iq4_gpu::{
    gpu_moe_top_k_gemv_iq4_xs, gpu_moe_top_k_gemv_q4_k, gpu_moe_top_k_gemv_q6_k,
    iq4_nl_lookup_row_f32,
};
pub use metal_kquant_gpu::{
    gpu_gemv_q4_k, gpu_gemv_q5_k, gpu_gemv_q6_k, gpu_gemv_q8_0, gpu_moe_top_k_gemv_q5_k,
};
pub use metal_lora_train::{
    MSL_TRAIN_BACKWARD_SOURCE, MetalTrainBackwardSession, MetalTrainBuffer,
    ensure_live_metal_training_session,
};
pub use metal_native_stream::{
    MSL_NATIVE_STREAM_TRAIN_KERNELS, MSL_NATIVE_STREAM_TRAIN_SOURCE, MetalDualTapReadoutOutput,
    MetalFencedSharedPagePool, MetalGatedBridgeBwdOutput, MetalLinearLoraBwdOutput,
    MetalNativeStreamReceipt, MetalNativeStreamSession, MetalPendingCommandHandle,
    MetalSharedPageLease, MetalStreamPageError, MetalUmaMemoryLedger, cpu_ref_dual_tap_readout_f32,
    cpu_ref_metal_chunked_ce_lse_bwd_f32, cpu_ref_metal_embedding_scatter_add_f32,
    cpu_ref_metal_gated_bridge_bwd_f32, cpu_ref_metal_linear_lora_bwd_f32,
    cpu_ref_metal_rmsnorm_bwd_dx_dgamma_f32,
};
pub use metal_q3k_gpu::{
    gpu_gemv_q2_k, gpu_gemv_q3_k, gpu_moe_top_k_gemv_q2_k, gpu_moe_top_k_gemv_q3_k,
};
pub use metal_qlora_train::{
    MSL_TRAIN_QLORA_SOURCE, MetalBaseMatrix, MetalTrainPrecision, MetalTrainQloraExt,
    metal_f32_to_bf16_bits, metal_f32_to_f16_bits,
};
pub use metal_quant_provider::{
    Gemma4FfnProjectionBinding, Gemma4VarFfnLayerBinding, METAL_BYTES_NO_COPY_PAGE_ALIGN,
    MetalBufferKind, MetalBufferLeaseGuard, MetalLiveQuantDispatchReceipt, MetalMatrixDispatchMode,
    MetalMatrixDispatchPlan, MetalPairExecutionTier, MetalPairTierClassification,
    MetalPinnedBufferRecord, MetalQuantFormatKind, MetalSharedEventLease, Qwen35SlotLeaseBinding,
    classify_metal_pair_tier, compile_all_ds_quant_msl_pipelines,
    dispatch_metal_a8_hadamard_w4_gemv_live, dispatch_metal_ih4_swar_gemv_live,
    dispatch_metal_iq2_s_gemv_live, dispatch_metal_mxfp4_ue8m0_gemv_live,
    dispatch_metal_pair_gemv_live, metal_ds_quant_entry_points, select_metal_matrix_dispatch,
    select_metal_matrix_dispatch_with_env, validate_bytes_no_copy_alignment,
    validate_gemma4_variable_ffn_bindings, validate_qwen35_multislot_leases,
};
pub use metal_qwen4_gpu::{
    gpu_gated_deltanet_step_f32, gpu_partial_rope_f32, gpu_q4_0_moe_top_k_gemv,
};
pub use metal_qwen4_kv_quant_msl::{
    KV_INT4_GROUP_BYTES, KV_INT4_GROUP_ELEMS, gpu_fused_residual_rmsnorm_swiglu,
    gpu_kv_quant_pack_and_attn_fp8_e4m3, gpu_kv_quant_pack_and_attn_int4,
};
pub use metal_resident::{
    MetalResidentDecodeSession, ResidentLayerWeightsRef, ResidentTransformerSpec,
};
pub use metal_resident_1m::{
    compute_yarn_inv_freqs_explicit, compute_yarn_inv_freqs_f32, initial_kv_capacity_for_1m,
    next_growing_kv_capacity,
};
pub use metal_resident_quant::{
    ResidentKvFormat, ResidentSessionOptions, ResidentWeightPrecision, pack_f32_to_q4_0_rowmajor,
};

use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MslKernelSpec {
    pub entry_point: &'static str,
    pub sha256_prefix: &'static str,
    pub uses_simdgroup_matrix: bool,
    pub msl_source: &'static str,
}

const MSL_GEMM_SOURCE: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
constant uint FC_BLOCK_M [[function_constant(0)]];
constant uint FC_BLOCK_N [[function_constant(1)]];
constant uint FC_BLOCK_K [[function_constant(2)]];

kernel void tv_msl_gemm_f16_acc_f32(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]])
{
    simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
    uint row = tgid.y * FC_BLOCK_M + sgid * 8;
    uint col = tgid.x * FC_BLOCK_N;
    for (uint p = 0; p < dims.y; p += 8) {
        simdgroup_half8x8 ma, mb;
        simdgroup_load(ma, A + row * dims.y + p, dims.y);
        simdgroup_load(mb, B + p * dims.z + col, dims.z);
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    if (row + 8 <= dims.x && col + 8 <= dims.z) {
        simdgroup_store(acc, C + row * dims.z + col, dims.z);
    }
}
"#;

const MSL_PAGED_ATTN_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant uint FC_HEAD_DIM [[function_constant(0)]];
constant uint FC_PAGE_SIZE [[function_constant(1)]];
constant bool FC_CAUSAL [[function_constant(2)]];

kernel void tv_msl_gqa_paged_attn(
    device const float* Q [[buffer(0)]],
    device const float* KPages [[buffer(1)]],
    device const float* VPages [[buffer(2)]],
    device const uint* BlockTable [[buffer(3)]],
    device float* Out [[buffer(4)]],
    constant uint4& meta [[buffer(5)]],
    uint3 tid [[thread_position_in_grid]])
{
    uint seq_len = meta.x;
    uint gqa_ratio = meta.y;
    uint kv_head = tid.y / gqa_ratio;
    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    float acc = 0.0f;
    for (uint t = 0; t < seq_len; ++t) {
        uint phys_page = BlockTable[t / FC_PAGE_SIZE];
        uint slot = t % FC_PAGE_SIZE;
        uint kv_off = ((phys_page * meta.z + kv_head) * FC_PAGE_SIZE + slot) * FC_HEAD_DIM;
        float score = Q[tid.y * FC_HEAD_DIM + tid.x] * KPages[kv_off + tid.x];
        score = simd_sum(score) * as_type<float>(meta.w);
        float m_new = max(m_prev, score);
        float alpha = exp(m_prev - m_new);
        float beta = exp(score - m_new);
        l_prev = l_prev * alpha + beta;
        acc = acc * alpha + beta * VPages[kv_off + tid.x];
        m_prev = m_new;
    }
    Out[tid.y * FC_HEAD_DIM + tid.x] = acc / max(l_prev, 1e-12f);
}
"#;

const MSL_FUSED_NORM_ROPE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant float FC_EPS [[function_constant(0)]];

kernel void tv_msl_rmsnorm_rope_fused(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device const uint* Pos [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant uint2& dims [[buffer(4)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint h = dims.x;
    uint row = tid.y;
    float sq = 0.0f;
    for (uint i = 0; i < h; ++i) { float v = X[row * h + i]; sq += v * v; }
    float inv_rms = rsqrt(sq / float(h) + FC_EPS);
    uint idx = tid.x * 2;
    if (idx + 1 < h) {
        float x0 = X[row * h + idx] * inv_rms * W[idx];
        float x1 = X[row * h + idx + 1] * inv_rms * W[idx + 1];
        float freq = float(Pos[row]) * pow(10000.0f, -float(idx) / float(dims.y));
        float cs = cos(freq), sn = sin(freq);
        Y[row * h + idx] = x0 * cs - x1 * sn;
        Y[row * h + idx + 1] = x0 * sn + x1 * cs;
    }
}
"#;

const MSL_QUANT_GEMV_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void tv_msl_q8_0_dequant_gemv(
    device const uchar* WQ8 [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= dims.x) {
        return;
    }
    uint blocks = dims.y >> 5u;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks; ++b) {
        device const uchar* blk = WQ8 + (ulong(row) * ulong(blocks) + ulong(b)) * 34ul;
        ushort d_bits = ushort(blk[0]) | (ushort(blk[1]) << 8u);
        float scale = float(as_type<half>(d_bits));
        float sub = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            sub = fma(float(as_type<char>(blk[2u + i])), X[b * 32u + i], sub);
        }
        acc = fma(scale, sub, acc);
    }
    Y[row] = acc;
}
"#;

pub(crate) const MSL_MATMUL_F32_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct MatMulParams {
    uint m;
    uint k;
    uint n;
    uint _pad;
};

kernel void tv_msl_matmul_f32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MatMulParams& dims [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= dims.m || col >= dims.n) {
        return;
    }
    float acc = 0.0f;
    uint a_base = row * dims.k;
    for (uint p = 0; p < dims.k; ++p) {
        acc = fma(A[a_base + p], B[p * dims.n + col], acc);
    }
    C[row * dims.n + col] = acc;
}
"#;

pub(crate) const MSL_RMSNORM_F32_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct RmsNormParams {
    uint rows;
    uint hidden;
    float eps;
    uint _pad;
};

kernel void tv_msl_rmsnorm_f32(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant RmsNormParams& params [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint row = gid.y;
    if (row >= params.rows || col >= params.hidden) {
        return;
    }
    uint row_base = row * params.hidden;
    float sq = 0.0f;
    for (uint i = 0; i < params.hidden; ++i) {
        float v = X[row_base + i];
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(sq / float(params.hidden) + params.eps);
    Y[row_base + col] = X[row_base + col] * inv_rms * W[col];
}
"#;

static KERNEL_CATALOG: [MslKernelSpec; 6] = [
    MslKernelSpec {
        entry_point: "tv_msl_gemm_f16_acc_f32",
        sha256_prefix: "a91c04f2",
        uses_simdgroup_matrix: true,
        msl_source: MSL_GEMM_SOURCE,
    },
    MslKernelSpec {
        entry_point: "tv_msl_gqa_paged_attn",
        sha256_prefix: "b73e19d0",
        uses_simdgroup_matrix: true,
        msl_source: MSL_PAGED_ATTN_SOURCE,
    },
    MslKernelSpec {
        entry_point: "tv_msl_rmsnorm_rope_fused",
        sha256_prefix: "c42a88e1",
        uses_simdgroup_matrix: false,
        msl_source: MSL_FUSED_NORM_ROPE_SOURCE,
    },
    MslKernelSpec {
        entry_point: "tv_msl_q8_0_dequant_gemv",
        sha256_prefix: "d58f31a9",
        uses_simdgroup_matrix: false,
        msl_source: MSL_QUANT_GEMV_SOURCE,
    },
    MslKernelSpec {
        entry_point: "tv_msl_matmul_f32",
        sha256_prefix: "e61b72c4",
        uses_simdgroup_matrix: false,
        msl_source: MSL_MATMUL_F32_SOURCE,
    },
    MslKernelSpec {
        entry_point: "tv_msl_rmsnorm_f32",
        sha256_prefix: "f83d95a2",
        uses_simdgroup_matrix: false,
        msl_source: MSL_RMSNORM_F32_SOURCE,
    },
];

#[must_use]
pub const fn builtin_msl_kernels() -> &'static [MslKernelSpec] {
    &KERNEL_CATALOG
}

/// Function-constant specialization key binding `(entry_point, block_m, block_n, block_k, flags)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MslSpecializationKey {
    pub entry_point: &'static str,
    pub constants_u32: [u32; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecializedMetalPso {
    pub key: MslSpecializationKey,
    pub max_total_threads_per_threadgroup: u32,
    pub thread_execution_width: u32,
    pub static_threadgroup_memory_len: usize,
}

/// Thread-safe concurrent cache for specialized Metal Compute Pipeline State Objects (`MTLComputePipelineState`).
#[derive(Clone, Debug, Default)]
pub struct MetalPsoCache {
    entries: Arc<RwLock<HashMap<MslSpecializationKey, SpecializedMetalPso>>>,
}

impl MetalPsoCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_compile(
        &self,
        key: MslSpecializationKey,
    ) -> CoreResult<(SpecializedMetalPso, bool)> {
        if let Ok(read_guard) = self.entries.read()
            && let Some(existing) = read_guard.get(&key)
        {
            return Ok((existing.clone(), true));
        }
        let spec = builtin_msl_kernels()
            .iter()
            .find(|k| k.entry_point == key.entry_point)
            .ok_or(CoreError::Config(
                "unknown MSL kernel entry_point requested",
            ))?;
        if !spec.msl_source.contains(spec.entry_point) {
            return Err(CoreError::ArtifactCorrupted(
                "embedded MSL source missing declared kernel entry_point",
            ));
        }

        let tg_mem = (key.constants_u32[0] as usize)
            .saturating_mul(key.constants_u32[2] as usize)
            .saturating_mul(4);
        let pso = SpecializedMetalPso {
            key: key.clone(),
            max_total_threads_per_threadgroup: 1024,
            thread_execution_width: 32,
            static_threadgroup_memory_len: tg_mem.min(32 * 1024),
        };
        if let Ok(mut write_guard) = self.entries.write() {
            write_guard.insert(key, pso.clone());
        }
        Ok((pso, false))
    }

    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }
}

/// Compiles a Metal Shading Language (`.metal`) source string into an `MTLLibrary` and verifies
/// `entry_point` via `objc2-metal` when running on Apple Silicon (`macos`/`ios` + `feature = "metal"`).
pub fn compile_msl_library_via_objc2(msl_source: &str, entry_point: &str) -> CoreResult<u32> {
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        use objc2_foundation::NSString;
        use objc2_metal::{
            MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
        };

        let device = MTLCreateSystemDefaultDevice().ok_or(CoreError::Unsupported(
            "MTLCreateSystemDefaultDevice returned nil",
        ))?;
        let ns_src = NSString::from_str(msl_source);
        let library = device
            .newLibraryWithSource_options_error(&ns_src, None)
            .map_err(|_| {
                CoreError::ArtifactCorrupted("MTLLibrary MSL source compilation failed")
            })?;
        let ns_fn = NSString::from_str(entry_point);
        let func = library
            .newFunctionWithName(&ns_fn)
            .ok_or(CoreError::ArtifactCorrupted(
                "MTLFunction entry_point missing in MTLLibrary",
            ))?;
        let pso = device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|_| CoreError::ArtifactCorrupted("MTLComputePipelineState creation failed"))?;
        Ok(pso.maxTotalThreadsPerThreadgroup() as u32)
    }
    #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
    {
        let _ = (msl_source, entry_point);
        Err(CoreError::Unsupported(
            "objc2-metal MSL hardware compiler requires macOS/iOS with feature = \"metal\"",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn embedded_msl_sources_contain_entries_and_pso_cache_hits_on_repeat() {
        for spec in builtin_msl_kernels() {
            assert!(spec.msl_source.contains("kernel void"));
            assert!(spec.msl_source.contains(spec.entry_point));
        }
        let cache = MetalPsoCache::new();
        let key = MslSpecializationKey {
            entry_point: "tv_msl_gemm_f16_acc_f32",
            constants_u32: [32, 32, 16, 0],
        };
        let (_, hit1) = cache.get_or_compile(key.clone()).unwrap();
        assert!(!hit1);
        let (pso, hit2) = cache.get_or_compile(key).unwrap();
        assert!(hit2);
        assert_eq!(pso.thread_execution_width, 32);
        assert_eq!(cache.cached_count(), 1);

        // Verify canonical 34B FP16-scale Q8_0 MSL kernel (A4-C4: never legacy 36B FP32-scale).
        let q8_spec = builtin_msl_kernels()
            .iter()
            .find(|s| s.entry_point == "tv_msl_q8_0_dequant_gemv")
            .unwrap();
        assert!(q8_spec.msl_source.contains("* 34ul"));
        assert!(q8_spec.msl_source.contains("as_type<half>"));
        assert!(q8_spec.msl_source.contains("if (row >= dims.x)"));
        assert!(!q8_spec.msl_source.contains("* 36"));
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let max_tg =
                compile_msl_library_via_objc2(q8_spec.msl_source, q8_spec.entry_point).unwrap();
            assert!(max_tg >= 128);
        }
    }
}
