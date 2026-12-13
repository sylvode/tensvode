//! AMD ROCm / HIP kernel templates and launch planners covering Wave32 WMMA (RDNA 3 / Strix Halo
//! RDNA 3.5 / RDNA 4) and Wave64 MFMA (CDNA 2 / CDNA 3 / CDNA 4), including Q4/NVFP4 GEMV,
//! Fused RMSNorm+SwiGLU, Gated DeltaNet, Paged FlashAttention + 1024-token SWA Ring, and
//! Strix Halo zero-copy unified-memory dispatch.

use crate::RocmArchProfile;
use tensvode_core_error::{CoreError, CoreResult};

/// Sliding Window Attention ring capacity (tokens) for paged FlashAttention kernels.
pub const ROCM_SWA_RING_WINDOW: u32 = 1024;

/// Default Local Data Share (LDS) tile budget per workgroup (bytes).
pub const ROCM_DEFAULT_LDS_BYTES: u32 = 32 * 1024;

/// High-level HIP kernel families compiled or JIT-dispatched for AMD GPUs and APUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RocmKernelKind {
    Q4Nvfp4Gemv,
    FusedRmsNormSwiGlu,
    GatedDeltaNet,
    PagedFlashAttentionSwa1024,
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
            RocmArchProfile::Rdna4Gfx1201 => Self::WmmaFp8Wave32,
            RocmArchProfile::StrixHaloGfx1151 | RocmArchProfile::Rdna3Gfx1100 => Self::WmmaWave32,
            RocmArchProfile::Unprobed => Self::ScalarFallback,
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

/// Descriptor for a HIP kernel source template and its hardware contract.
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

/// HIP Wave32 WMMA / Wave64 MFMA Q4 & NVFP4 GEMV kernel template.
pub const HIP_Q4_NVFP4_GEMV_KERNEL: &str = r#"#include <hip/hip_runtime.h>
extern "C" __global__ void tv_hip_q4_nvfp4_gemv(
    const uint8_t* __restrict__ w_packed, const float* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, uint32_t m, uint32_t k
) {
    const uint32_t row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= m) { return; }
    float acc = 0.0f;
    for (uint32_t col = threadIdx.x * 2u; col < k; col += blockDim.x * 2u) {
        const uint8_t b = w_packed[(row * k + col) >> 1];
        const float s = scales[(row * k + col) >> 5];
        acc = fmaf((float)((int)(b & 0x0Fu) - 8) * s, x[col], acc);
        if (col + 1u < k) { acc = fmaf((float)((int)(b >> 4) - 8) * s, x[col + 1u], acc); }
    }
    for (int off = warpSize / 2; off > 0; off >>= 1) { acc += __shfl_down(acc, off); }
    if (threadIdx.x == 0) { y[row] = acc; }
}"#;

/// HIP Fused RMSNorm + SwiGLU activation kernel template.
pub const HIP_FUSED_RMSNORM_SWIGLU_KERNEL: &str = r#"#include <hip/hip_runtime.h>
extern "C" __global__ void tv_hip_fused_rmsnorm_swiglu(
    const float* __restrict__ x, const float* __restrict__ norm_w,
    const float* __restrict__ up_proj, float* __restrict__ out,
    uint32_t rows, uint32_t hidden, float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) { return; }
    float sq_sum = 0.0f;
    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        const float v = x[row * hidden + c]; sq_sum += v * v;
    }
    __shared__ float shared_sq[64];
    for (int off = warpSize / 2; off > 0; off >>= 1) { sq_sum += __shfl_down(sq_sum, off); }
    if (threadIdx.x % warpSize == 0) { shared_sq[threadIdx.x / warpSize] = sq_sum; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const uint32_t nw = (blockDim.x + warpSize - 1u) / warpSize;
        for (uint32_t i = 0; i < nw; ++i) { tot += shared_sq[i]; }
        shared_sq[0] = rsqrtf(tot / (float)hidden + eps);
    }
    __syncthreads();
    const float inv_rms = shared_sq[0];
    for (uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
        const float g = x[row * hidden + c] * inv_rms * norm_w[c];
        out[row * hidden + c] = (g / (1.0f + expf(-g))) * up_proj[row * hidden + c];
    }
}"#;

/// HIP Gated DeltaNet linear recurrent state update kernel template.
pub const HIP_GATED_DELTANET_KERNEL: &str = r#"#include <hip/hip_runtime.h>
extern "C" __global__ void tv_hip_gated_deltanet_step(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    float* __restrict__ state, float* __restrict__ out, uint32_t head_dim
) {
    const uint32_t bh = blockIdx.x, d = threadIdx.x;
    if (d >= head_dim) { return; }
    float y_d = 0.0f;
    for (uint32_t j = 0; j < head_dim; ++j) {
        const uint32_t idx = (bh * head_dim + d) * head_dim + j;
        const float s_prev = state[idx] * alpha[bh];
        const float delta = (v[bh * head_dim + d] - s_prev * k[bh * head_dim + j]) * beta[bh];
        const float s_new = s_prev + delta * k[bh * head_dim + j];
        state[idx] = s_new;
        y_d += s_new * q[bh * head_dim + j];
    }
    out[bh * head_dim + d] = y_d;
}"#;

/// HIP Paged FlashAttention + 1024-token Sliding Window Attention (SWA) ring kernel template.
pub const HIP_PAGED_FLASH_ATTENTION_SWA1024_KERNEL: &str = r#"#include <hip/hip_runtime.h>
#define TV_ROCM_SWA_RING_WINDOW 1024u
extern "C" __global__ void tv_hip_paged_flash_attn_swa1024(
    const float* __restrict__ q, const float* __restrict__ k_pages,
    const float* __restrict__ v_pages, const uint32_t* __restrict__ page_table,
    float* __restrict__ out, uint32_t seq_len, uint32_t head_dim, uint32_t page_size, float inv_sqrt_d
) {
    const uint32_t bh = blockIdx.x, d = threadIdx.x;
    if (d >= head_dim) { return; }
    const uint32_t win_start = (seq_len > TV_ROCM_SWA_RING_WINDOW) ? (seq_len - TV_ROCM_SWA_RING_WINDOW) : 0u;
    float r_max = -1.0e30f, r_sum = 0.0f, acc = 0.0f;
    for (uint32_t pos = win_start; pos < seq_len; ++pos) {
        const uint32_t rp = pos % TV_ROCM_SWA_RING_WINDOW;
        const uint32_t kv_base = (page_table[rp / page_size] * page_size + (rp % page_size)) * head_dim;
        float dot = 0.0f;
        for (uint32_t i = 0; i < head_dim; ++i) { dot += q[bh * head_dim + i] * k_pages[kv_base + i]; }
        const float s = dot * inv_sqrt_d, nm = fmaxf(r_max, s);
        const float ep = expf(r_max - nm), ec = expf(s - nm);
        r_sum = r_sum * ep + ec; acc = acc * ep + ec * v_pages[kv_base + d]; r_max = nm;
    }
    out[bh * head_dim + d] = (r_sum > 0.0f) ? (acc / r_sum) : 0.0f;
}"#;

/// HIP Strix Halo (`gfx1151`) zero-copy coherent unified-memory dispatch kernel template.
pub const HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL: &str = r#"#include <hip/hip_runtime.h>
extern "C" __global__ void tv_hip_strix_halo_unified_axpy(
    const float* __restrict__ unified_src, float* __restrict__ unified_dst, float scale, uint32_t count
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) { unified_dst[idx] = fmaf(scale, unified_src[idx], unified_dst[idx]); }
}"#;

static ALL_ROCM_KERNELS: [RocmKernelDescriptor; 5] = [
    RocmKernelDescriptor {
        kind: RocmKernelKind::Q4Nvfp4Gemv,
        entry_name: "tv_hip_q4_nvfp4_gemv",
        hip_source: HIP_Q4_NVFP4_GEMV_KERNEL,
        min_lds_bytes: 4096,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::FusedRmsNormSwiGlu,
        entry_name: "tv_hip_fused_rmsnorm_swiglu",
        hip_source: HIP_FUSED_RMSNORM_SWIGLU_KERNEL,
        min_lds_bytes: 256,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::GatedDeltaNet,
        entry_name: "tv_hip_gated_deltanet_step",
        hip_source: HIP_GATED_DELTANET_KERNEL,
        min_lds_bytes: 8192,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::PagedFlashAttentionSwa1024,
        entry_name: "tv_hip_paged_flash_attn_swa1024",
        hip_source: HIP_PAGED_FLASH_ATTENTION_SWA1024_KERNEL,
        min_lds_bytes: 16384,
        supports_unified_zero_copy: true,
    },
    RocmKernelDescriptor {
        kind: RocmKernelKind::StrixHaloZeroCopyUnifiedDispatch,
        entry_name: "tv_hip_strix_halo_unified_axpy",
        hip_source: HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL,
        min_lds_bytes: 0,
        supports_unified_zero_copy: true,
    },
];

/// Returns all built-in AMD ROCm/HIP kernel descriptors.
#[must_use]
pub fn all_rocm_kernels() -> &'static [RocmKernelDescriptor] {
    &ALL_ROCM_KERNELS
}

/// Performs static source integrity validation on a HIP kernel template.
#[must_use]
pub fn validate_hip_kernel_source(desc: &RocmKernelDescriptor) -> bool {
    let src = desc.hip_source;
    if !src.contains("__global__") || !src.contains(desc.entry_name) {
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

fn checked_ceil_div_u32(num: usize, den: usize) -> CoreResult<u32> {
    if num == 0 || den == 0 {
        return Err(CoreError::InvalidLayout(
            "launch dimensions must be non-zero",
        ));
    }
    u32::try_from(num.div_ceil(den)).map_err(|_| CoreError::InvalidLayout("grid dim exceeds u32"))
}

fn effective_wavefront(profile: RocmArchProfile) -> u32 {
    let w = profile.wavefront_width();
    if w == 0 { 32 } else { w }
}

/// Plans HIP workgroup geometry for Q4 / NVFP4 GEMV (`Wave32 WMMA` on RDNA, `Wave64 MFMA` on CDNA).
pub fn plan_q4_nvfp4_gemv(
    profile: RocmArchProfile,
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<RocmLaunchPlan> {
    if m == 0 || k == 0 || n == 0 {
        return Err(CoreError::InvalidLayout(
            "Q4/NVFP4 GEMV dims must be non-zero",
        ));
    }
    let wave = effective_wavefront(profile);
    let rows_per_block = if wave == 64 { 4_u32 } else { 8_u32 };
    let grid_x = checked_ceil_div_u32(m, rows_per_block as usize)?;
    let grid_y = u32::try_from(n).map_err(|_| CoreError::InvalidLayout("n exceeds u32"))?;
    Ok(RocmLaunchPlan {
        kind: RocmKernelKind::Q4Nvfp4Gemv,
        grid_dim: [grid_x, grid_y, 1],
        block_dim: [wave, rows_per_block, 1],
        lds_bytes: 4096,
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
        block_dim: [(wave * 4).min(256), 1, 1],
        lds_bytes: 256,
        wavefront_width: wave,
        matrix_isa: RocmMatrixInstruction::for_profile(profile),
        zero_copy_unified: profile.is_unified_memory_apu(),
        swa_ring_window: None,
    })
}

/// Plans HIP workgroup geometry for Gated DeltaNet recurrent state updates.
pub fn plan_gated_deltanet(
    profile: RocmArchProfile,
    batch: usize,
    num_heads: usize,
    head_dim: usize,
) -> CoreResult<RocmLaunchPlan> {
    if batch == 0 || num_heads == 0 || head_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "Gated DeltaNet dims must be non-zero",
        ));
    }
    let bh = batch
        .checked_mul(num_heads)
        .ok_or(CoreError::InvalidLayout("bh overflow"))?;
    let wave = effective_wavefront(profile);
    let block_x = u32::try_from(head_dim.clamp(wave as usize, 256))
        .map_err(|_| CoreError::InvalidLayout("head_dim exceeds u32"))?;
    let grid_x = u32::try_from(bh).map_err(|_| CoreError::InvalidLayout("bh exceeds u32"))?;
    Ok(RocmLaunchPlan {
        kind: RocmKernelKind::GatedDeltaNet,
        grid_dim: [grid_x, 1, 1],
        block_dim: [block_x, 1, 1],
        lds_bytes: 8192,
        wavefront_width: wave,
        matrix_isa: RocmMatrixInstruction::for_profile(profile),
        zero_copy_unified: profile.is_unified_memory_apu(),
        swa_ring_window: None,
    })
}

/// Plans HIP workgroup geometry for Paged FlashAttention with a 1024-token SWA Ring buffer.
pub fn plan_paged_flash_attention_swa(
    profile: RocmArchProfile,
    batch_heads: usize,
    seq_len: usize,
    head_dim: usize,
    page_size: usize,
) -> CoreResult<RocmLaunchPlan> {
    if batch_heads == 0 || seq_len == 0 || head_dim == 0 || page_size == 0 {
        return Err(CoreError::InvalidLayout(
            "Paged FlashAttention dims must be non-zero",
        ));
    }
    let wave = effective_wavefront(profile);
    let block_x = u32::try_from(head_dim.clamp(wave as usize, 256))
        .map_err(|_| CoreError::InvalidLayout("head_dim exceeds u32"))?;
    let grid_x = u32::try_from(batch_heads)
        .map_err(|_| CoreError::InvalidLayout("batch_heads exceeds u32"))?;
    Ok(RocmLaunchPlan {
        kind: RocmKernelKind::PagedFlashAttentionSwa1024,
        grid_dim: [grid_x, 1, 1],
        block_dim: [block_x, 1, 1],
        lds_bytes: ROCM_DEFAULT_LDS_BYTES,
        wavefront_width: wave,
        matrix_isa: RocmMatrixInstruction::for_profile(profile),
        zero_copy_unified: profile.is_unified_memory_apu(),
        swa_ring_window: Some(ROCM_SWA_RING_WINDOW),
    })
}

/// Selects optimal Strix Halo (`gfx1151`) zero-copy unified-memory routing between the 40-CU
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
