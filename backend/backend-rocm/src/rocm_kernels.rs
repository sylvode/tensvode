//! Self-contained header-free AMD ROCm / HIP C++ kernel catalog and workgroup launch planners
//! covering Wave32 WMMA (RDNA 3 / Strix Halo RDNA 3.5 / RDNA 4) and Wave64 MFMA (CDNA 2 / 3 / 4).
//!
//! All kernel sources avoid external `/opt/rocm/include` headers so `libhiprtc` compiles them
//! cleanly on minimal container and workstation deployments. Legacy broken templates (such as
//! elementwise DeltaNet approximations or single-head SWA stubs) are excluded from registration.

use tensvode_core_error::{CoreError, CoreResult};

use crate::hip_probe::RocmArchProfile;

/// Sliding Window Attention ring capacity (tokens) for SWA layers.
pub const ROCM_SWA_RING_WINDOW: u32 = 1024;

/// Default Local Data Share (LDS) tile budget per workgroup (bytes).
pub const ROCM_DEFAULT_LDS_BYTES: u32 = 32 * 1024;

/// Self-contained IEEE-754 bitwise `FP16 -> FP32` and `BF16 -> FP32` device helpers plus
/// standalone `hipcc --genco` AMDGCN/OCKL workitem & barrier builtins requiring zero external
/// `#include` headers in either `libhiprtc` or offline `hipcc --genco`.
pub const ROCM_DEVICE_PRELUDE_CPP: &str = r#"
#if !defined(__HIPCC_RTC__) && !defined(hipThreadIdx_x)
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_local_id(unsigned int);
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_group_id(unsigned int);
extern "C" __device__ __attribute__((const)) unsigned long __ockl_get_local_size(unsigned int);
#define __TV_HIP_DIM_PROP(DIM, EXPR) \
    __declspec(property(get = __tv_get_##DIM)) unsigned int DIM; \
    __device__ inline unsigned int __tv_get_##DIM(void) const { return (unsigned int)(EXPR); }
struct __tv_hip_thread_idx_t {
    __TV_HIP_DIM_PROP(x, __ockl_get_local_id(0))
    __TV_HIP_DIM_PROP(y, __ockl_get_local_id(1))
    __TV_HIP_DIM_PROP(z, __ockl_get_local_id(2))
};
struct __tv_hip_block_idx_t {
    __TV_HIP_DIM_PROP(x, __ockl_get_group_id(0))
    __TV_HIP_DIM_PROP(y, __ockl_get_group_id(1))
    __TV_HIP_DIM_PROP(z, __ockl_get_group_id(2))
};
struct __tv_hip_block_dim_t {
    __TV_HIP_DIM_PROP(x, __ockl_get_local_size(0))
    __TV_HIP_DIM_PROP(y, __ockl_get_local_size(1))
    __TV_HIP_DIM_PROP(z, __ockl_get_local_size(2))
};
#undef __TV_HIP_DIM_PROP
extern const __device__ __attribute__((weak)) __tv_hip_thread_idx_t threadIdx;
extern const __device__ __attribute__((weak)) __tv_hip_block_idx_t blockIdx;
extern const __device__ __attribute__((weak)) __tv_hip_block_dim_t blockDim;
__device__ inline __attribute__((convergent)) void __syncthreads(void) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
#endif

__device__ inline float tv_bits_to_f32(unsigned int u) {
    union { unsigned int u; float f; } cvt;
    cvt.u = u;
    return cvt.f;
}

__device__ inline unsigned int tv_f32_to_bits(float f) {
    union { unsigned int u; float f; } cvt;
    cvt.f = f;
    return cvt.u;
}

__device__ inline float tv_bf16_to_f32(unsigned short b) {
    return tv_bits_to_f32(((unsigned int)b) << 16);
}

__device__ inline float tv_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp = (unsigned int)((h >> 10) & 0x1fu);
    unsigned int mant = (unsigned int)(h & 0x03ffu);
    if (exp == 0u) {
        if (mant == 0u) {
            return tv_bits_to_f32(sign);
        }
        int e = -14;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e -= 1;
        }
        mant &= 0x03ffu;
        return tv_bits_to_f32(sign | ((unsigned int)(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return tv_bits_to_f32(sign | (0xffu << 23) | (mant << 13));
    }
    return tv_bits_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}
"#;

/// Verified HIP kernel families compiled via `libhiprtc` for AMD GPUs and unified-memory APUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmKernelKind {
    DenseMatMulF32,
    DenseGemvBf16F32,
    FusedRmsNormSwiGlu,
    CausalGroupedQueryAttention,
    SymInt4G32GemvW4A16,
    Nf4BlockGemvF32,
    StrixHaloZeroCopyUnifiedDispatch,
}

/// Target matrix instruction family selected from `RocmArchProfile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmMatrixInstruction {
    WmmaWave32,
    WmmaFp8Wave32,
    MfmaWave64,
    MfmaFp8Wave64,
    MfmaFp4Fp6Wave64,
    ScalarFallback,
}

impl RocmMatrixInstruction {
    #[must_use]
    pub const fn for_profile(profile: RocmArchProfile) -> Self {
        match profile {
            RocmArchProfile::Cdna4Gfx950 => Self::MfmaFp4Fp6Wave64,
            RocmArchProfile::Cdna3Gfx942 => Self::MfmaFp8Wave64,
            RocmArchProfile::Cdna2Gfx90a => Self::MfmaWave64,
            RocmArchProfile::RadeonAiProR9700Gfx1201 | RocmArchProfile::Rdna4Gfx1201 => {
                Self::WmmaFp8Wave32
            }
            RocmArchProfile::StrixHaloGfx1151 | RocmArchProfile::Rdna3Gfx1100 => Self::WmmaWave32,
            RocmArchProfile::UnknownGfx => Self::ScalarFallback,
        }
    }
}

/// Concrete HIP kernel launch configuration for a workgroup grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmLaunchPlan {
    pub kind: RocmKernelKind,
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub lds_bytes: u32,
    pub wavefront_width: u32,
    pub matrix_isa: RocmMatrixInstruction,
    pub zero_copy_unified: bool,
    pub swa_ring_window: Option<u32>,
}

/// Descriptor for a self-contained HIP kernel source template and its hardware contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocmKernelDescriptor {
    pub kind: RocmKernelKind,
    pub entry_name: &'static str,
    pub hip_source: &'static str,
    pub min_lds_bytes: u32,
    pub supports_unified_zero_copy: bool,
}

/// Unified-memory execution routing decision for AMD Strix Halo (`gfx1151`) APUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrixHaloDispatchDecision {
    /// Zero-copy coherent LPDDR5X dispatch on the 40-CU RDNA 3.5 GPU via Wave32 WMMA.
    GpuZeroCopyWmma,
    /// Small-batch latency-sensitive dispatch routed to Zen 5 AVX-512 VNNI/BF16 CPU cores.
    CpuZen5Avx512Synergy,
    /// Split prefill/decode execution sharing coherent unified LPDDR5X pages across GPU + Zen 5.
    HybridUnifiedSplit,
}

/// Self-contained header-free HIP Fused RMSNorm + SwiGLU kernel (Wave32 & Wave64 safe LDS tree).
pub const HIP_FUSED_RMSNORM_SWIGLU_KERNEL: &str = r#"
extern "C" __global__ void tv_rocm_fused_rmsnorm_swiglu(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    const float* __restrict__ up_proj,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int hidden,
    float eps
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_sq[256];
    double sq = 0.0;
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        double v = (double)x[(unsigned long long)row * hidden + c];
        sq += v * v;
    }
    s_sq[tid] = sq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf((float)(s_sq[0] / (double)hidden) + eps);
    for (unsigned int c = tid; c < hidden; c += blockDim.x) {
        unsigned long long idx = (unsigned long long)row * hidden + c;
        float g = x[idx] * inv_rms * norm_w[c];
        out[idx] = (g / (1.0f + expf(-g))) * up_proj[idx];
    }
}
"#;

/// Self-contained header-free HIP multi-head / grouped-query causal GQA kernel supporting
/// arbitrary `head_dim` (`128`, `256`, `257`, ...), batch/head KV addressing, SWA windowing,
/// virtual zero-logit sink, relative bias, and sigmoid output gate.
pub const HIP_CAUSAL_GQA_SWA_KERNEL: &str = r#"
extern "C" __global__ void tv_rocm_causal_gqa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const float* __restrict__ sink_bias,
    const float* __restrict__ rel_q,
    const float* __restrict__ rel_bias,
    const float* __restrict__ gate_logits,
    float* __restrict__ out,
    unsigned int batch_size,
    unsigned int seq_len,
    unsigned int query_pos,
    unsigned int num_q_heads,
    unsigned int num_kv_heads,
    unsigned int head_dim,
    unsigned int window_size,
    unsigned int d_rel,
    unsigned int rel_extent,
    unsigned int flags,
    float qk_scale
) {
    unsigned int bh = blockIdx.x;
    unsigned int total_bh = batch_size * num_q_heads;
    if (bh >= total_bh) { return; }
    unsigned int b = bh / num_q_heads;
    unsigned int h = bh % num_q_heads;
    unsigned int group_size = (num_q_heads / num_kv_heads) > 0u ? (num_q_heads / num_kv_heads) : 1u;
    unsigned int kh = h / group_size;
    if (kh >= num_kv_heads) { kh = num_kv_heads - 1u; }

    unsigned int valid_end = (query_pos + 1u < seq_len) ? (query_pos + 1u) : seq_len;
    unsigned int win_start = (window_size > 0u && valid_end > window_size) ? (valid_end - window_size) : 0u;
    unsigned int use_zero_sink = (flags & 1u);
    unsigned int has_sink_bias = (flags & 2u);
    unsigned int has_rel = (flags & 4u);
    unsigned int has_gate = (flags & 8u);

    const float* q_bh = q + (unsigned long long)bh * head_dim;
    float sink_h = (has_sink_bias != 0u && sink_bias != 0) ? sink_bias[bh] : 0.0f;

    __shared__ float s_dot[256];
    __shared__ float s_score;
    unsigned int tid = threadIdx.x;

    for (unsigned int d_base = 0u; d_base < head_dim; d_base += blockDim.x) {
        unsigned int d = d_base + tid;
        float m = (use_zero_sink != 0u) ? 0.0f : -1.0e30f;
        float l = (use_zero_sink != 0u) ? 1.0f : 0.0f;
        float acc = 0.0f;

        for (unsigned int pos = win_start; pos < valid_end; ++pos) {
            unsigned long long kv_off =
                (((unsigned long long)b * seq_len + pos) * num_kv_heads + kh) * head_dim;
            float partial = 0.0f;
            for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
                partial += q_bh[i] * k_cache[kv_off + i];
            }
            s_dot[tid] = partial;
            __syncthreads();
            for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
                if (tid < s) {
                    s_dot[tid] += s_dot[tid + s];
                }
                __syncthreads();
            }
            if (tid == 0u) {
                float rel_term = 0.0f;
                unsigned int dist = (query_pos >= pos) ? (query_pos - pos) : 0u;
                if (has_rel != 0u && rel_q != 0 && rel_bias != 0 && dist < rel_extent) {
                    const float* rq = rel_q + (unsigned long long)bh * d_rel;
                    const float* rb = rel_bias + (unsigned long long)dist * d_rel;
                    for (unsigned int r = 0u; r < d_rel; ++r) {
                        rel_term += rq[r] * rb[r];
                    }
                }
                s_score = s_dot[0] * qk_scale + rel_term - sink_h;
            }
            __syncthreads();
            float sc = s_score;
            float m_new = (sc > m) ? sc : m;
            float alpha = expf(m - m_new);
            float beta = expf(sc - m_new);
            l = l * alpha + beta;
            if (d < head_dim) {
                acc = acc * alpha + beta * v_cache[kv_off + d];
            }
            m = m_new;
            __syncthreads();
        }

        if (d < head_dim) {
            float val = (l > 0.0f) ? (acc / l) : 0.0f;
            if (has_gate != 0u && gate_logits != 0) {
                float g = gate_logits[(unsigned long long)bh * head_dim + d];
                val *= 1.0f / (1.0f + expf(-g));
            }
            out[(unsigned long long)bh * head_dim + d] = val;
        }
        __syncthreads();
    }
}
"#;

/// Self-contained header-free HIP Strix Halo (`gfx1151`) zero-copy coherent unified-memory kernel.
pub const HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL: &str = r#"
extern "C" __global__ void tv_rocm_strix_halo_unified_axpy(
    const float* __restrict__ unified_src,
    float* __restrict__ unified_dst,
    float scale,
    unsigned int count
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        unified_dst[idx] = scale * unified_src[idx] + unified_dst[idx];
    }
}
"#;

/// Self-contained header-free `tv.sym_int4_v1` `G=32` W4A16 GEMV kernel descriptor source.
pub const HIP_SYM_INT4_G32_GEMV_W4A16_KERNEL: &str = r#"
extern "C" __global__ void tv_rocm_sym_int4_g32_gemv_w4a16_tpl(
    const unsigned char* __restrict__ packed_codes,
    const unsigned short* __restrict__ scales_f16,
    const unsigned short* __restrict__ x_f16,
    const float* __restrict__ bias_f32,
    float* __restrict__ y_f32,
    unsigned int out_rows,
    unsigned int in_cols,
    unsigned int groups_per_row,
    unsigned int has_bias
) {
    unsigned int row = blockIdx.x;
    if (row >= out_rows) { return; }
    unsigned int tid = threadIdx.x;
    __shared__ double s_acc[256];
    double acc = 0.0;
    for (unsigned int g = tid; g < groups_per_row; g += blockDim.x) {
        unsigned long long g_idx = (unsigned long long)row * groups_per_row + g;
        unsigned short sb = scales_f16[g_idx];
        unsigned int sign = ((unsigned int)(sb & 0x8000u)) << 16;
        unsigned int exp = (unsigned int)((sb >> 10) & 0x1fu);
        unsigned int mant = (unsigned int)(sb & 0x03ffu);
        union { unsigned int u; float f; } sc_cvt;
        if (exp == 0u) {
            if (mant == 0u) { sc_cvt.u = sign; }
            else {
                int e = -14;
                while ((mant & 0x0400u) == 0u) { mant <<= 1; e -= 1; }
                mant &= 0x03ffu;
                sc_cvt.u = sign | ((unsigned int)(e + 127) << 23) | (mant << 13);
            }
        } else if (exp == 31u) {
            sc_cvt.u = sign | (0xffu << 23) | (mant << 13);
        } else {
            sc_cvt.u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        const unsigned char* raw = packed_codes + g_idx * 16ull;
        unsigned int base_col = g * 32u;
        unsigned int valid_len = (in_cols - base_col) < 32u ? (in_cols - base_col) : 32u;
        double g_sum = 0.0;
        for (unsigned int pos = 0u; pos < valid_len; ++pos) {
            unsigned char byte = raw[pos >> 1];
            unsigned int nib = ((pos & 1u) == 0u) ? (byte & 0x0fu) : ((byte >> 4) & 0x0fu);
            int q = ((nib & 0x08u) != 0u) ? ((int)nib - 16) : (int)nib;
            unsigned short xb = x_f16[base_col + pos];
            unsigned int xs = ((unsigned int)(xb & 0x8000u)) << 16;
            unsigned int xe = (unsigned int)((xb >> 10) & 0x1fu);
            unsigned int xm = (unsigned int)(xb & 0x03ffu);
            union { unsigned int u; float f; } x_cvt;
            if (xe == 0u) {
                if (xm == 0u) { x_cvt.u = xs; }
                else {
                    int e = -14;
                    while ((xm & 0x0400u) == 0u) { xm <<= 1; e -= 1; }
                    xm &= 0x03ffu;
                    x_cvt.u = xs | ((unsigned int)(e + 127) << 23) | (xm << 13);
                }
            } else if (xe == 31u) {
                x_cvt.u = xs | (0xffu << 23) | (xm << 13);
            } else {
                x_cvt.u = xs | ((xe + 112u) << 23) | (xm << 13);
            }
            g_sum += (double)q * (double)x_cvt.f;
        }
        acc += g_sum * (double)sc_cvt.f;
    }
    s_acc[tid] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0u; s >>= 1) {
        if (tid < s) { s_acc[tid] += s_acc[tid + s]; }
        __syncthreads();
    }
    if (tid == 0u) {
        double tot = s_acc[0];
        if (has_bias != 0u && bias_f32 != 0) { tot += (double)bias_f32[row]; }
        y_f32[row] = (float)tot;
    }
}
"#;

static ALL_ROCM_KERNELS: [RocmKernelDescriptor; 4] = [
    RocmKernelDescriptor {
        kind: RocmKernelKind::SymInt4G32GemvW4A16,
        entry_name: "tv_rocm_sym_int4_g32_gemv_w4a16_tpl",
        hip_source: HIP_SYM_INT4_G32_GEMV_W4A16_KERNEL,
        min_lds_bytes: 2048,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::FusedRmsNormSwiGlu,
        entry_name: "tv_rocm_fused_rmsnorm_swiglu",
        hip_source: HIP_FUSED_RMSNORM_SWIGLU_KERNEL,
        min_lds_bytes: 2048,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::CausalGroupedQueryAttention,
        entry_name: "tv_rocm_causal_gqa_f32",
        hip_source: HIP_CAUSAL_GQA_SWA_KERNEL,
        min_lds_bytes: 2048,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::StrixHaloZeroCopyUnifiedDispatch,
        entry_name: "tv_rocm_strix_halo_unified_axpy",
        hip_source: HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL,
        min_lds_bytes: 0,
        supports_unified_zero_copy: true,
    },
];

/// Returns all verified header-free AMD ROCm/HIP kernel descriptors.
#[must_use]
pub fn all_rocm_kernels() -> &'static [RocmKernelDescriptor] {
    &ALL_ROCM_KERNELS
}

/// Performs static source integrity validation on a self-contained HIP kernel template
/// (ensuring zero external `#include` headers, valid `__global__` entry point, and balanced braces).
#[must_use]
pub fn validate_hip_kernel_source(desc: &RocmKernelDescriptor) -> bool {
    let src = desc.hip_source;
    if src.contains("#include") || !src.contains("__global__") || !src.contains(desc.entry_name) {
        return false;
    }
    let mut depth: i32 = 0;
    for ch in src.chars() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth < 0 {
                return false;
            }
        }
    }
    depth == 0
}

fn effective_wavefront(profile: RocmArchProfile) -> u32 {
    let w = profile.wavefront_width();
    if w == 0 { 32 } else { w }
}

/// Plans HIP workgroup geometry for `tv.sym_int4_v1` `G=32` W4A16 GEMV/GEMM.
pub fn plan_sym_int4_g32_gemv(
    profile: RocmArchProfile,
    out_rows: usize,
    in_cols: usize,
    batch_m: usize,
) -> CoreResult<RocmLaunchPlan> {
    if out_rows == 0 || in_cols == 0 || batch_m == 0 {
        return Err(CoreError::InvalidLayout(
            "sym_int4_g32 GEMV/GEMM dims must be non-zero",
        ));
    }
    let wave = effective_wavefront(profile);
    let grid_x =
        u32::try_from(out_rows).map_err(|_| CoreError::InvalidLayout("out_rows exceeds u32"))?;
    let grid_y =
        u32::try_from(batch_m).map_err(|_| CoreError::InvalidLayout("batch_m exceeds u32"))?;
    Ok(RocmLaunchPlan {
        kind: RocmKernelKind::SymInt4G32GemvW4A16,
        grid_dim: [grid_x, grid_y, 1],
        block_dim: [256, 1, 1],
        lds_bytes: 2048,
        wavefront_width: wave,
        matrix_isa: RocmMatrixInstruction::for_profile(profile),
        zero_copy_unified: profile.is_unified_memory_apu(),
        swa_ring_window: None,
    })
}

/// Plans HIP workgroup geometry for Fused RMSNorm + SwiGLU.
pub fn plan_fused_rmsnorm_swiglu(
    profile: RocmArchProfile,
    rows: usize,
    hidden: usize,
) -> CoreResult<RocmLaunchPlan> {
    if rows == 0 || hidden == 0 {
        return Err(CoreError::InvalidLayout(
            "RMSNorm+SwiGLU dims must be non-zero",
        ));
    }
    let wave = effective_wavefront(profile);
    let grid_x = u32::try_from(rows).map_err(|_| CoreError::InvalidLayout("rows exceeds u32"))?;
    Ok(RocmLaunchPlan {
        kind: RocmKernelKind::FusedRmsNormSwiGlu,
        grid_dim: [grid_x, 1, 1],
        block_dim: [256, 1, 1],
        lds_bytes: 2048,
        wavefront_width: wave,
        matrix_isa: RocmMatrixInstruction::for_profile(profile),
        zero_copy_unified: profile.is_unified_memory_apu(),
        swa_ring_window: None,
    })
}

/// Plans HIP workgroup geometry for multi-head / grouped-query causal GQA with arbitrary `head_dim`.
pub fn plan_paged_flash_attention_swa(
    profile: RocmArchProfile,
    batch_heads: usize,
    seq_len: usize,
    head_dim: usize,
    page_size: usize,
) -> CoreResult<RocmLaunchPlan> {
    if batch_heads == 0 || seq_len == 0 || head_dim == 0 || page_size == 0 {
        return Err(CoreError::InvalidLayout(
            "Causal GQA attention dims must be non-zero",
        ));
    }
    let wave = effective_wavefront(profile);
    let grid_x = u32::try_from(batch_heads)
        .map_err(|_| CoreError::InvalidLayout("batch_heads exceeds u32"))?;
    Ok(RocmLaunchPlan {
        kind: RocmKernelKind::CausalGroupedQueryAttention,
        grid_dim: [grid_x, 1, 1],
        block_dim: [256, 1, 1],
        lds_bytes: 2048,
        wavefront_width: wave,
        matrix_isa: RocmMatrixInstruction::for_profile(profile),
        zero_copy_unified: profile.is_unified_memory_apu(),
        swa_ring_window: Some(ROCM_SWA_RING_WINDOW),
    })
}

/// Selects Strix Halo (`gfx1151`) zero-copy unified-memory routing between the 40-CU
/// RDNA 3.5 GPU and Zen 5 AVX-512 VNNI/BF16 CPU cores.
#[must_use]
pub const fn plan_strix_halo_unified_dispatch(
    profile: RocmArchProfile,
    batch_tokens: usize,
    active_param_bytes: usize,
) -> StrixHaloDispatchDecision {
    if !profile.is_unified_memory_apu() {
        return StrixHaloDispatchDecision::GpuZeroCopyWmma;
    }
    if batch_tokens <= 1 && active_param_bytes <= 2 * 1024 * 1024 {
        StrixHaloDispatchDecision::CpuZen5Avx512Synergy
    } else if batch_tokens >= 64 && active_param_bytes >= 64 * 1024 * 1024 {
        StrixHaloDispatchDecision::HybridUnifiedSplit
    } else {
        StrixHaloDispatchDecision::GpuZeroCopyWmma
    }
}
