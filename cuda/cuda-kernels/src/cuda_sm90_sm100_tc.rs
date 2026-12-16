//! SM90 (Hopper WGMMA FP8 E4M3) & SM100/SM103/SM120/SM121 (Blackwell NVFP4 block-scaled MMA)
//! native Tensor Core dispatch, header-free multi-arch NVRTC CUDA/PTX sources, SM guard
//! validation, and CPU reference numerical parity verification.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;
use tensvode_cuda_device::{CudaDeviceProfile, SmVersion};

use crate::cuda_resident::CudaResidentPrecision;
use crate::cuda_resident_quant::{
    CUDA_NVFP4_BLOCK_ELEMS, f32_to_fp4_e2m1, f32_to_fp8_e4m3, fp4_e2m1_to_f32, fp8_e4m3_to_f32,
    pack_f32_transposed_to_fp8_e4m3, pack_f32_transposed_to_nvfp4_split,
};

/// Mandatory 1M context baseline (`1,048,576` tokens) used for KV page alignment validation.
pub const TC_KV_CONTEXT_BASELINE_1M: usize = 1_048_576;

/// Hardware Tensor Core generation tier selected for CUDA linear/GEMM dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmTensorCoreTier {
    Sm70VoltaFp16,
    Sm80AmpereBf16,
    Sm89AdaFp8,
    Sm90HopperWgmmaFp8,
    Sm100BlackwellTcgen05Nvfp4,
}

/// Quantization mode requested for CUDA Tensor Core dispatch planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaQuantMode {
    Fp16,
    Bf16,
    Q4_0,
    Q4_0Dp4a,
    Fp8E4M3,
    Nvfp4,
}

impl From<CudaResidentPrecision> for CudaQuantMode {
    fn from(value: CudaResidentPrecision) -> Self {
        match value {
            CudaResidentPrecision::Fp16 => Self::Fp16,
            CudaResidentPrecision::Q4_0 => Self::Q4_0,
            CudaResidentPrecision::Q4_0Dp4a => Self::Q4_0Dp4a,
            CudaResidentPrecision::Fp8E4M3 => Self::Fp8E4M3,
            CudaResidentPrecision::Nvfp4 => Self::Nvfp4,
        }
    }
}

/// Deterministic Tensor Core tile geometry, shared-memory staging, 1M KV alignment,
/// launch contract, and SM-guarded fallback plan produced by [`select_tensor_core_tier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorCoreDispatchPlan {
    pub tier: SmTensorCoreTier,
    pub quant: CudaQuantMode,
    pub sm_major: u32,
    pub sm_minor: u32,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub block_threads: u32,
    pub block_dim: [u32; 3],
    pub shared_mem_staging_bytes: usize,
    pub kv_context_baseline_tokens: usize,
    pub kv_page_align_tokens: usize,
    pub kv_tma_align_bytes: usize,
    pub uses_native_tensor_core: bool,
    pub kernel_symbol: &'static str,
    pub active_kernel_name: &'static str,
    pub fallback_kernel_name: &'static str,
    pub requires_aligned_k: bool,
    pub fallback_reason: Option<&'static str>,
}

/// Selects the highest safe Tensor Core execution tier for `(sm_major, sm_minor, quant)`.
/// Never schedules SM90 WGMMA or SM100 NVFP4 native instructions onto pre-Hopper/pre-Blackwell SMs.
#[must_use]
pub const fn select_tensor_core_tier(
    sm_major: u32,
    sm_minor: u32,
    quant: CudaQuantMode,
) -> TensorCoreDispatchPlan {
    let sm_code = sm_major * 10 + sm_minor;
    let kv_tma_align_bytes = if sm_code >= 90 {
        128
    } else if sm_code >= 80 {
        64
    } else {
        32
    };
    let kv_page_align_tokens = if sm_code >= 90 { 128 } else { 64 };
    let base_tier = if sm_code >= 90 {
        SmTensorCoreTier::Sm90HopperWgmmaFp8
    } else if sm_code >= 89 {
        SmTensorCoreTier::Sm89AdaFp8
    } else if sm_code >= 80 {
        SmTensorCoreTier::Sm80AmpereBf16
    } else {
        SmTensorCoreTier::Sm70VoltaFp16
    };
    let amp_or_volta = if sm_code >= 80 {
        SmTensorCoreTier::Sm80AmpereBf16
    } else {
        SmTensorCoreTier::Sm70VoltaFp16
    };

    let (
        tier,
        tile_m,
        tile_n,
        tile_k,
        block_dim,
        smem,
        native,
        active_kernel_name,
        fallback_kernel_name,
        requires_aligned_k,
        fallback,
    ) = match quant {
        CudaQuantMode::Nvfp4 if sm_code >= 100 => (
            SmTensorCoreTier::Sm100BlackwellTcgen05Nvfp4,
            64,
            64,
            64,
            [128, 1, 1],
            18_432,
            true,
            "tv_cuda_sm100_gemm_nvfp4_tc",
            "tv_cuda_sm100_gemm_nvfp4_fallback",
            true,
            None,
        ),
        CudaQuantMode::Nvfp4 => (
            base_tier,
            16,
            16,
            16,
            [16, 16, 1],
            4_096,
            false,
            "tv_cuda_sm100_gemm_nvfp4_fallback",
            "tv_cuda_sm100_gemm_nvfp4_fallback",
            false,
            Some("pre-Blackwell SM lacks native NVFP4 TC; using guarded register-decoded path"),
        ),
        CudaQuantMode::Fp8E4M3 if sm_code >= 90 => (
            SmTensorCoreTier::Sm90HopperWgmmaFp8,
            64,
            64,
            32,
            [128, 1, 1],
            16_384,
            true,
            "tv_cuda_sm90_gemm_fp8_e4m3_tc",
            "tv_cuda_sm90_gemm_fp8_e4m3_fallback",
            true,
            None,
        ),
        CudaQuantMode::Fp8E4M3 if sm_code >= 89 => (
            SmTensorCoreTier::Sm89AdaFp8,
            64,
            32,
            32,
            [128, 1, 1],
            8_192,
            true,
            "tv_cuda_sm90_gemm_fp8_e4m3_tc",
            "tv_cuda_sm90_gemm_fp8_e4m3_fallback",
            true,
            None,
        ),
        CudaQuantMode::Fp8E4M3 => (
            base_tier,
            16,
            16,
            32,
            [16, 16, 1],
            4_096,
            false,
            "tv_cuda_sm90_gemm_fp8_e4m3_fallback",
            "tv_cuda_sm90_gemm_fp8_e4m3_fallback",
            false,
            Some("pre-Ada SM lacks native FP8 TC; using guarded pure-ALU FP8 fallback"),
        ),
        CudaQuantMode::Bf16 if sm_code >= 80 => (
            SmTensorCoreTier::Sm80AmpereBf16,
            16,
            8,
            16,
            [128, 1, 1],
            8_192,
            true,
            "tv_cuda_gemm_bf16_tc",
            "tv_cuda_gemm_bf16_fallback",
            true,
            None,
        ),
        CudaQuantMode::Bf16 => (
            SmTensorCoreTier::Sm70VoltaFp16,
            16,
            16,
            16,
            [16, 8, 1],
            4_096,
            false,
            "tv_cuda_gemm_fp16_hmma",
            "tv_cuda_gemm_fp16_fallback",
            false,
            Some("SM70/SM75 lacks native BF16 TC; falling back to FP16/FP32"),
        ),
        CudaQuantMode::Fp16 if sm_code >= 80 => (
            SmTensorCoreTier::Sm80AmpereBf16,
            16,
            8,
            16,
            [128, 1, 1],
            8_192,
            true,
            "tv_cuda_gemm_fp16_hmma",
            "tv_cuda_gemm_fp16_fallback",
            true,
            None,
        ),
        CudaQuantMode::Fp16 => (
            SmTensorCoreTier::Sm70VoltaFp16,
            16,
            16,
            16,
            [16, 8, 1],
            4_096,
            true,
            "tv_cuda_gemm_fp16_hmma",
            "tv_cuda_gemm_fp16_fallback",
            true,
            None,
        ),
        CudaQuantMode::Q4_0 | CudaQuantMode::Q4_0Dp4a => (
            amp_or_volta,
            1,
            8,
            32,
            [256, 1, 1],
            2_048,
            false,
            "tv_cuda_gemv_q4_0_dp4a_bias",
            "tv_cuda_gemv_q4_0_dp4a_bias",
            false,
            Some("Q4_0 executes via dequant/dp4a CUDA cores"),
        ),
    };
    let block_threads = block_dim[0] * block_dim[1] * block_dim[2];

    TensorCoreDispatchPlan {
        tier,
        quant,
        sm_major,
        sm_minor,
        tile_m,
        tile_n,
        tile_k,
        block_threads,
        block_dim,
        shared_mem_staging_bytes: smem,
        kv_context_baseline_tokens: TC_KV_CONTEXT_BASELINE_1M,
        kv_page_align_tokens,
        kv_tma_align_bytes,
        uses_native_tensor_core: native,
        kernel_symbol: active_kernel_name,
        active_kernel_name,
        fallback_kernel_name,
        requires_aligned_k,
        fallback_reason: fallback,
    }
}

/// Computes exact 3D CUDA grid dimensions `[grid_x, grid_y, grid_z]` matching `plan`:
/// `blockIdx.x` tiles columns `0..n` by `plan.tile_n` and `blockIdx.y` tiles rows `0..m`
/// by `plan.tile_m`.
#[must_use]
pub const fn compute_tc_grid_dims(plan: &TensorCoreDispatchPlan, m: usize, n: usize) -> [u32; 3] {
    if m == 0 || n == 0 || plan.tile_m == 0 || plan.tile_n == 0 {
        return [0, 0, 0];
    }
    let gx = n.div_ceil(plan.tile_n as usize) as u32;
    let gy = m.div_ceil(plan.tile_m as usize) as u32;
    [gx, gy, 1]
}

/// Selects the exact launched kernel symbol for `(plan, m, n, k)`: returns
/// `plan.active_kernel_name` when native Tensor Core alignment conditions hold, or
/// `plan.fallback_kernel_name` on fallback tiers or unaligned `K`.
#[must_use]
pub const fn select_effective_kernel_for_shape(
    plan: &TensorCoreDispatchPlan,
    m: usize,
    n: usize,
    k: usize,
) -> &'static str {
    if !plan.uses_native_tensor_core || m == 0 || n == 0 || k == 0 {
        return plan.fallback_kernel_name;
    }
    if plan.requires_aligned_k && (plan.tile_k == 0 || k % (plan.tile_k as usize) != 0) {
        return plan.fallback_kernel_name;
    }
    plan.active_kernel_name
}

/// Deterministic coordinate coverage report proving every output element in `0..m x 0..n` is
/// covered exactly once with zero duplicates, zero OOB writes, and zero wasted blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TcTileCoverageReport {
    pub m: usize,
    pub n: usize,
    pub grid_dims: [u32; 3],
    pub total_blocks: usize,
    pub active_blocks: usize,
    pub inactive_blocks: usize,
    pub total_writes: usize,
    pub covered_unique: usize,
    pub duplicate_writes: usize,
    pub oob_writes: usize,
}

fn emit_block_strided_tile_coords(
    plan: &TensorCoreDispatchPlan,
    bx: u32,
    by: u32,
    m: usize,
    n: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let tile_m = plan.tile_m as usize;
    let tile_n = plan.tile_n as usize;
    let tm = (by as usize).saturating_mul(tile_m);
    let tn = (bx as usize).saturating_mul(tile_n);
    let bdx = plan.block_dim[0] as usize;
    let bdy = plan.block_dim[1] as usize;
    let stride = bdx.saturating_mul(bdy);
    let tile_elems = tile_m.saturating_mul(tile_n);
    if stride == 0 || tile_n == 0 {
        return;
    }
    for ty in 0..bdy {
        for tx in 0..bdx {
            let tid = ty * bdx + tx;
            let mut local = tid;
            while local < tile_elems {
                let row = tm + (local / tile_n);
                let col = tn + (local % tile_n);
                if row < m && col < n {
                    out.push((row, col));
                }
                local += stride;
            }
        }
    }
}

fn emit_block_warp_mma_coords(
    plan: &TensorCoreDispatchPlan,
    bx: u32,
    by: u32,
    m: usize,
    n: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let tile_m = plan.tile_m as usize;
    let tile_n = plan.tile_n as usize;
    let tm = (by as usize).saturating_mul(tile_m);
    let tn = (bx as usize).saturating_mul(tile_n);
    let bdx = plan.block_dim[0] as usize;
    let bdy = plan.block_dim[1] as usize;
    let n_subtiles = tile_n / 8;
    for ty in 0..bdy {
        for tx in 0..bdx {
            let tid = ty * bdx + tx;
            let warp = tid >> 5;
            let lane = tid & 31;
            let grp = lane >> 2;
            let tin = lane & 3;
            let m0 = tm + warp * 16;
            let r0 = m0 + grp;
            let r1 = r0 + 8;
            let cp = tin * 2;
            for nt in 0..n_subtiles {
                let c0 = tn + nt * 8 + cp;
                let c1 = c0 + 1;
                if r0 < m && c0 < n {
                    out.push((r0, c0));
                }
                if r0 < m && c1 < n {
                    out.push((r0, c1));
                }
                if r1 < m && c0 < n {
                    out.push((r1, c0));
                }
                if r1 < m && c1 < n {
                    out.push((r1, c1));
                }
            }
        }
    }
}

/// Coordinates written by one launched CUDA threadblock `[block_x, block_y]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TcBlockWrittenCoords {
    pub block_xy: [u32; 2],
    pub coords: Vec<(usize, usize)>,
}

/// Host-side deterministic per-block coordinate enumerator mirroring the exact CUDA C++
/// thread/block writeback indexing formula for each [`TensorCoreDispatchPlan`] tier.
#[must_use]
pub fn enumerate_written_coords_per_block(
    plan: &TensorCoreDispatchPlan,
    m: usize,
    n: usize,
) -> Vec<TcBlockWrittenCoords> {
    let grid = compute_tc_grid_dims(plan, m, n);
    if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
        return Vec::new();
    }
    let uses_warp_mma_map = plan.uses_native_tensor_core
        && matches!(
            (plan.tier, plan.quant),
            (SmTensorCoreTier::Sm90HopperWgmmaFp8, CudaQuantMode::Fp8E4M3)
                | (SmTensorCoreTier::Sm89AdaFp8, CudaQuantMode::Fp8E4M3)
                | (
                    SmTensorCoreTier::Sm100BlackwellTcgen05Nvfp4,
                    CudaQuantMode::Nvfp4
                )
        );
    let mut per_block = Vec::with_capacity((grid[0] as usize) * (grid[1] as usize));
    for by in 0..grid[1] {
        for bx in 0..grid[0] {
            let mut coords = Vec::new();
            if uses_warp_mma_map {
                emit_block_warp_mma_coords(plan, bx, by, m, n, &mut coords);
            } else {
                emit_block_strided_tile_coords(plan, bx, by, m, n, &mut coords);
            }
            per_block.push(TcBlockWrittenCoords {
                block_xy: [bx, by],
                coords,
            });
        }
    }
    per_block
}

/// Host-side deterministic coordinate coverage enumerator mirroring the exact CUDA kernel
/// writeback coordinates across all threadblocks launched by [`compute_tc_grid_dims`].
#[must_use]
pub fn enumerate_written_coords(
    plan: &TensorCoreDispatchPlan,
    m: usize,
    n: usize,
) -> Vec<(usize, usize)> {
    let mut all = Vec::with_capacity(m.saturating_mul(n));
    for block in enumerate_written_coords_per_block(plan, m, n) {
        all.extend(block.coords);
    }
    all
}

/// Host-side deterministic coordinate enumerator mirroring the strided tile fallback kernels
/// (`tv_cuda_sm90_gemm_fp8_e4m3_fallback` / `tv_cuda_sm100_gemm_nvfp4_fallback`) under the
/// exact same [`compute_tc_grid_dims`] launch geometry.
#[must_use]
pub fn enumerate_strided_fallback_coords(
    plan: &TensorCoreDispatchPlan,
    m: usize,
    n: usize,
) -> Vec<(usize, usize)> {
    let grid = compute_tc_grid_dims(plan, m, n);
    if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
        return Vec::new();
    }
    let mut all = Vec::with_capacity(m.saturating_mul(n));
    for by in 0..grid[1] {
        for bx in 0..grid[0] {
            emit_block_strided_tile_coords(plan, bx, by, m, n, &mut all);
        }
    }
    all
}

/// Verifies exhaustively that `(plan, m, n)` covers every output coordinate in `0..m x 0..n`
/// exactly once with zero duplicates, zero out-of-bounds writes, and zero inactive threadblocks.
pub fn verify_tc_tile_coverage(
    plan: &TensorCoreDispatchPlan,
    m: usize,
    n: usize,
) -> CoreResult<TcTileCoverageReport> {
    let grid_dims = compute_tc_grid_dims(plan, m, n);
    let per_block = enumerate_written_coords_per_block(plan, m, n);
    let total_blocks = per_block.len();
    let mut active_blocks = 0_usize;
    let mut inactive_blocks = 0_usize;
    let mut total_writes = 0_usize;
    let mut oob_writes = 0_usize;
    let mut duplicate_writes = 0_usize;
    let mut covered_unique = 0_usize;
    let mut hits = vec![0_u32; m.saturating_mul(n)];

    for block in &per_block {
        if block.coords.is_empty() {
            inactive_blocks += 1;
        } else {
            active_blocks += 1;
        }
        for &(r, c) in &block.coords {
            total_writes += 1;
            if r >= m || c >= n {
                oob_writes += 1;
                continue;
            }
            let idx = r * n + c;
            if hits[idx] == 0 {
                covered_unique += 1;
            } else {
                duplicate_writes += 1;
            }
            hits[idx] = hits[idx].saturating_add(1);
        }
    }

    let report = TcTileCoverageReport {
        m,
        n,
        grid_dims,
        total_blocks,
        active_blocks,
        inactive_blocks,
        total_writes,
        covered_unique,
        duplicate_writes,
        oob_writes,
    };
    if oob_writes > 0
        || duplicate_writes > 0
        || inactive_blocks > 0
        || covered_unique != m.saturating_mul(n)
    {
        return Err(CoreError::InvalidLayout(
            "TensorCoreDispatchPlan tile coverage failed exact-once writeback invariant",
        ));
    }
    Ok(report)
}

/// Header-free multi-arch CUDA C++ + inline PTX source for SM90 Hopper FP8 E4M3FN Tensor Core
/// GEMM (`wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3`), with SM89 Ada
/// (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` over exact `64x32` block tile),
/// unified tile-strided pure-ALU fallback (`tv_cuda_sm90_gemm_fp8_e4m3_fallback`), per-channel /
/// per-block scale epilogue, and residual add.
pub const CUDA_SM90_FP8_TC_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TV_FP8_TILE_M 64u
#define TV_FP8_TILE_N 64u
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define TV_FP8_TILE_M 64u
#define TV_FP8_TILE_N 32u
#else
#define TV_FP8_TILE_M 16u
#define TV_FP8_TILE_N 16u
#endif

__device__ __forceinline__ float tv_sm90_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = ((uint32_t)(b & 0x80u)) << 24u, e = (uint32_t)((b >> 3u) & 0x0Fu), m = (uint32_t)(b & 0x07u);
    if (e == 0u) { float v = (float)m * 0.001953125f; return (s != 0u) ? -v : v; }
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ void tv_sm90_fp8_tile_fallback(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t block_k, uint32_t add_residual,
    uint32_t tile_m, uint32_t tile_n)
{
    uint32_t tm = blockIdx.y * tile_m;
    uint32_t tn = blockIdx.x * tile_n;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t stride = blockDim.x * blockDim.y;
    uint32_t tile_elems = tile_m * tile_n;
    for (uint32_t local = tid; local < tile_elems; local += stride) {
        uint32_t row = tm + (local / tile_n);
        uint32_t col = tn + (local % tile_n);
        if (row >= M || col >= N) continue;
        const uint8_t* ar = A_fp8 + (uint64_t)row * K;
        const uint8_t* br = B_fp8 + (uint64_t)col * K;
        float tot = 0.0f;
        if (block_k) {
            uint32_t nkb = (K + block_k - 1u) / block_k;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                uint32_t k0 = kb * block_k, k1 = (k0 + block_k < K) ? (k0 + block_k) : K;
                float acc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    acc = fmaf(tv_sm90_fp8_e4m3_to_f32(ar[k]), tv_sm90_fp8_e4m3_to_f32(br[k]), acc);
                }
                tot = fmaf(acc, B_scales[(uint64_t)col * nkb + kb], tot);
            }
        } else {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc = fmaf(tv_sm90_fp8_e4m3_to_f32(ar[k]), tv_sm90_fp8_e4m3_to_f32(br[k]), acc);
            }
            tot = acc * B_scales[col];
        }
        uint64_t o = (uint64_t)row * N + col;
        C_f32[o] = tot * A_scales[row] + (add_residual ? Residual[o] : 0.0f);
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
__device__ __forceinline__ uint64_t tv_wgmma_desc(const void* p, uint32_t sbo) {
    uint32_t a;
    asm("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }\n" : "=r"(a) : "l"(p));
    return (uint64_t)((a & 0x3FFFFu) >> 4u) | (1ULL << 16u) | (((uint64_t)((sbo & 0x3FFFFu) >> 4u)) << 32u);
}
#endif

extern "C" __global__ void tv_cuda_sm90_gemm_fp8_e4m3_fallback(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t block_k, uint32_t add_residual)
{
    tv_sm90_fp8_tile_fallback(
        A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
        M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
}

extern "C" __global__ void tv_cuda_sm90_gemm_fp8_e4m3_tc(
    const uint8_t* __restrict__ A_fp8, const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ A_scales, const float* __restrict__ B_scales,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t block_k, uint32_t add_residual)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)
    if (K == 0u || (K % 32u) != 0u || (block_k != 0u && (block_k % 32u) != 0u)) {
        tv_sm90_fp8_tile_fallback(
            A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
            M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
        return;
    }
    __shared__ __align__(128) uint8_t sa[2048u];
    __shared__ __align__(128) uint8_t sb[2048u];
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t warp = tid >> 5u, lane = tid & 31u;
    uint32_t tm = blockIdx.y * TV_FP8_TILE_M, tn = blockIdx.x * TV_FP8_TILE_N;
    uint32_t nkb = block_k ? ((K + block_k - 1u) / block_k) : 1u, kstep = block_k ? block_k : K;
    float tot[32], d[32];
    #pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) { tot[i] = 0.0f; d[i] = 0.0f; }
    uint64_t da = tv_wgmma_desc(sa, 256u), db = tv_wgmma_desc(sb, 256u);
    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        uint32_t ks = kb * kstep, ke = (ks + kstep < K) ? (ks + kstep) : K;
        #pragma unroll
        for (uint32_t i = 0u; i < 32u; ++i) d[i] = 0.0f;
        for (uint32_t k0 = ks; k0 < ke; k0 += 32u) {
            for (uint32_t idx = tid; idx < 2048u; idx += 128u) {
                uint32_t r = idx >> 5u, gk = k0 + (idx & 31u);
                sa[idx] = (tm + r < M && gk < ke) ? A_fp8[(uint64_t)(tm + r) * K + gk] : 0u;
                sb[idx] = (tn + r < N && gk < ke) ? B_fp8[(uint64_t)(tn + r) * K + gk] : 0u;
            }
            __syncthreads();
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1;\n"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
                  "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
                  "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
                  "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
                : "l"(da), "l"(db));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            __syncthreads();
        }
        uint32_t cp = (lane & 3u) * 2u;
        #pragma unroll
        for (uint32_t ng = 0u; ng < 8u; ++ng) {
            uint32_t c0 = tn + ng * 8u + cp, c1 = c0 + 1u;
            float s0 = (c0 < N) ? B_scales[block_k ? ((uint64_t)c0 * nkb + kb) : c0] : 0.0f;
            float s1 = (c1 < N) ? B_scales[block_k ? ((uint64_t)c1 * nkb + kb) : c1] : 0.0f;
            tot[ng*4u+0u] = fmaf(d[ng*4u+0u], s0, tot[ng*4u+0u]); tot[ng*4u+1u] = fmaf(d[ng*4u+1u], s1, tot[ng*4u+1u]);
            tot[ng*4u+2u] = fmaf(d[ng*4u+2u], s0, tot[ng*4u+2u]); tot[ng*4u+3u] = fmaf(d[ng*4u+3u], s1, tot[ng*4u+3u]);
        }
    }
    uint32_t r0 = tm + warp * 16u + (lane >> 2u), r1 = r0 + 8u, cp = (lane & 3u) * 2u;
    float a0s = (r0 < M) ? A_scales[r0] : 0.0f, a1s = (r1 < M) ? A_scales[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ng = 0u; ng < 8u; ++ng) {
        uint32_t c0 = tn + ng * 8u + cp, c1 = c0 + 1u;
        if (r0 < M && c0 < N) { uint64_t o = (uint64_t)r0 * N + c0; C_f32[o] = tot[ng*4u+0u]*a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r0 < M && c1 < N) { uint64_t o = (uint64_t)r0 * N + c1; C_f32[o] = tot[ng*4u+1u]*a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c0 < N) { uint64_t o = (uint64_t)r1 * N + c0; C_f32[o] = tot[ng*4u+2u]*a1s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c1 < N) { uint64_t o = (uint64_t)r1 * N + c1; C_f32[o] = tot[ng*4u+3u]*a1s + (add_residual ? Residual[o] : 0.0f); }
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (K == 0u || (K % 32u) != 0u || (block_k != 0u && (block_k % 32u) != 0u)) {
        tv_sm90_fp8_tile_fallback(
            A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
            M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
        return;
    }
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t lane = tid & 31u, warp = tid >> 5u, grp = lane >> 2u, tin = lane & 3u;
    uint32_t tm = blockIdx.y * TV_FP8_TILE_M, tn = blockIdx.x * TV_FP8_TILE_N;
    uint32_t m0 = tm + warp * 16u;
    uint32_t nkb = block_k ? ((K + block_k - 1u) / block_k) : 1u, kstep = block_k ? block_k : K;
    uint32_t r0 = m0 + grp, r1 = r0 + 8u;
    float a0s = (r0 < M) ? A_scales[r0] : 0.0f, a1s = (r1 < M) ? A_scales[r1] : 0.0f;
    for (uint32_t nt = 0u; nt < (TV_FP8_TILE_N / 8u); ++nt) {
        uint32_t n0 = tn + nt * 8u;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            uint32_t ks = kb * kstep, ke = (ks + kstep < K) ? (ks + kstep) : K;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint32_t k0 = ks; k0 < ke; k0 += 32u) {
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, b0 = 0u, b1 = 0u;
                uint32_t ra0 = m0 + grp, ra1 = ra0 + 8u, rb = n0 + grp;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    uint32_t kl = k0 + tin * 4u + j, kh = kl + 16u;
                    if (ra0 < M && kl < ke) a0 |= ((uint32_t)A_fp8[(uint64_t)ra0 * K + kl]) << (j * 8u);
                    if (ra1 < M && kl < ke) a1 |= ((uint32_t)A_fp8[(uint64_t)ra1 * K + kl]) << (j * 8u);
                    if (ra0 < M && kh < ke) a2 |= ((uint32_t)A_fp8[(uint64_t)ra0 * K + kh]) << (j * 8u);
                    if (ra1 < M && kh < ke) a3 |= ((uint32_t)A_fp8[(uint64_t)ra1 * K + kh]) << (j * 8u);
                    if (rb < N && kl < ke)  b0 |= ((uint32_t)B_fp8[(uint64_t)rb * K + kl]) << (j * 8u);
                    if (rb < N && kh < ke)  b1 |= ((uint32_t)B_fp8[(uint64_t)rb * K + kh]) << (j * 8u);
                }
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
            }
            uint32_t c0 = n0 + tin * 2u, c1 = c0 + 1u;
            float s0 = (c0 < N) ? B_scales[block_k ? ((uint64_t)c0 * nkb + kb) : c0] : 0.0f;
            float s1 = (c1 < N) ? B_scales[block_k ? ((uint64_t)c1 * nkb + kb) : c1] : 0.0f;
            t0 = fmaf(d0, s0, t0); t1 = fmaf(d1, s1, t1); t2 = fmaf(d2, s0, t2); t3 = fmaf(d3, s1, t3);
        }
        uint32_t c0 = n0 + tin * 2u, c1 = c0 + 1u;
        if (r0 < M && c0 < N) { uint64_t o = (uint64_t)r0 * N + c0; C_f32[o] = t0 * a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r0 < M && c1 < N) { uint64_t o = (uint64_t)r0 * N + c1; C_f32[o] = t1 * a0s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c0 < N) { uint64_t o = (uint64_t)r1 * N + c0; C_f32[o] = t2 * a1s + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c1 < N) { uint64_t o = (uint64_t)r1 * N + c1; C_f32[o] = t3 * a1s + (add_residual ? Residual[o] : 0.0f); }
    }
#else
    tv_sm90_fp8_tile_fallback(
        A_fp8, B_fp8, A_scales, B_scales, Residual, C_f32,
        M, N, K, block_k, add_residual, TV_FP8_TILE_M, TV_FP8_TILE_N);
#endif
}
"#;

/// Header-free multi-arch CUDA C++ + inline PTX source for SM100/SM120 Blackwell NVFP4
/// (`E2M1` + `E4M3` micro-block scale, block=16) Tensor Core GEMM over exact `64x64` output tiles
/// with dual-level scaling and unified tile-strided fallback (`tv_cuda_sm100_gemm_nvfp4_fallback`).
pub const CUDA_SM100_NVFP4_TC_SOURCE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define TV_NVFP4_TILE_M 64u
#define TV_NVFP4_TILE_N 64u
#else
#define TV_NVFP4_TILE_M 16u
#define TV_NVFP4_TILE_N 16u
#endif

__device__ __forceinline__ float tv_sm100_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = ((uint32_t)(b & 0x80u)) << 24u, e = (uint32_t)((b >> 3u) & 0x0Fu), m = (uint32_t)(b & 0x07u);
    if (e == 0u) { float v = (float)m * 0.001953125f; return (s != 0u) ? -v : v; }
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
}

__device__ __forceinline__ float tv_sm100_fp4_e2m1_to_f32(uint32_t nib) {
    uint32_t mag = nib & 0x07u;
    float v = (mag <= 4u) ? ((float)mag * 0.5f) : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return ((nib & 0x08u) != 0u) ? -v : v;
}

__device__ __forceinline__ void tv_sm100_nvfp4_tile_fallback(
    const uint8_t* __restrict__ A_qs, const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_qs, const uint8_t* __restrict__ B_scales,
    float dual_ts, const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t blocks16, uint32_t row_qb,
    uint32_t add_residual, uint32_t tile_m, uint32_t tile_n)
{
    uint32_t tm = blockIdx.y * tile_m;
    uint32_t tn = blockIdx.x * tile_n;
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t stride = blockDim.x * blockDim.y;
    uint32_t tile_elems = tile_m * tile_n;
    for (uint32_t local = tid; local < tile_elems; local += stride) {
        uint32_t row = tm + (local / tile_n);
        uint32_t col = tn + (local % tile_n);
        if (row >= M || col >= N) continue;
        const uint8_t* aq = A_qs + (uint64_t)row * row_qb;
        const uint8_t* as_r = A_scales + (uint64_t)row * blocks16;
        const uint8_t* bq = B_qs + (uint64_t)col * row_qb;
        const uint8_t* bs_r = B_scales + (uint64_t)col * blocks16;
        float tot = 0.0f;
        for (uint32_t b = 0u; b < blocks16; ++b) {
            float sc = tv_sm100_fp8_e4m3_to_f32(as_r[b]) * tv_sm100_fp8_e4m3_to_f32(bs_r[b]);
            uint32_t bk = b * 16u;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint8_t pa = aq[b * 8u + j], pb = bq[b * 8u + j];
                if (bk + j * 2u < K) {
                    dot = fmaf(tv_sm100_fp4_e2m1_to_f32(pa & 0x0Fu), tv_sm100_fp4_e2m1_to_f32(pb & 0x0Fu), dot);
                }
                if (bk + j * 2u + 1u < K) {
                    dot = fmaf(tv_sm100_fp4_e2m1_to_f32(pa >> 4u), tv_sm100_fp4_e2m1_to_f32(pb >> 4u), dot);
                }
            }
            tot = fmaf(sc, dot, tot);
        }
        uint64_t o = (uint64_t)row * N + col;
        C_f32[o] = tot * dual_ts + (add_residual ? Residual[o] : 0.0f);
    }
}

extern "C" __global__ void tv_cuda_sm100_gemm_nvfp4_fallback(
    const uint8_t* __restrict__ A_qs, const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_qs, const uint8_t* __restrict__ B_scales,
    float tensor_scale_a, float tensor_scale_b,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t add_residual)
{
    uint32_t blocks16 = (K + 15u) >> 4u, row_qb = blocks16 * 8u;
    float dual_ts = tensor_scale_a * tensor_scale_b;
    tv_sm100_nvfp4_tile_fallback(
        A_qs, A_scales, B_qs, B_scales, dual_ts, Residual, C_f32,
        M, N, K, blocks16, row_qb, add_residual, TV_NVFP4_TILE_M, TV_NVFP4_TILE_N);
}

extern "C" __global__ void tv_cuda_sm100_gemm_nvfp4_tc(
    const uint8_t* __restrict__ A_qs, const uint8_t* __restrict__ A_scales,
    const uint8_t* __restrict__ B_qs, const uint8_t* __restrict__ B_scales,
    float tensor_scale_a, float tensor_scale_b,
    const float* __restrict__ Residual, float* __restrict__ C_f32,
    uint32_t M, uint32_t N, uint32_t K, uint32_t add_residual)
{
    uint32_t blocks16 = (K + 15u) >> 4u, row_qb = blocks16 * 8u;
    float dual_ts = tensor_scale_a * tensor_scale_b;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    if (K == 0u || (K % 64u) != 0u) {
        tv_sm100_nvfp4_tile_fallback(
            A_qs, A_scales, B_qs, B_scales, dual_ts, Residual, C_f32,
            M, N, K, blocks16, row_qb, add_residual, TV_NVFP4_TILE_M, TV_NVFP4_TILE_N);
        return;
    }
    uint32_t tid = threadIdx.y * blockDim.x + threadIdx.x;
    uint32_t lane = tid & 31u, warp = tid >> 5u, grp = lane >> 2u, tin = lane & 3u;
    uint32_t tm = blockIdx.y * TV_NVFP4_TILE_M, tn = blockIdx.x * TV_NVFP4_TILE_N;
    uint32_t m0 = tm + warp * 16u;
    uint32_t r0 = m0 + grp, r1 = r0 + 8u;
    for (uint32_t nt = 0u; nt < (TV_NVFP4_TILE_N / 8u); ++nt) {
        uint32_t n0 = tn + nt * 8u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t b0 = 0u; b0 < blocks16; b0 += 4u) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, blo = 0u, bhi = 0u;
            uint32_t sa0 = 0u, sa1 = 0u, sfb = 0u;
            uint32_t ra0 = m0 + grp, ra1 = ra0 + 8u, rb = n0 + grp, olo = b0 * 8u + tin * 4u, ohi = olo + 16u;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (ra0 < M && olo + j < row_qb) a0 |= ((uint32_t)A_qs[(uint64_t)ra0 * row_qb + olo + j]) << (j * 8u);
                if (ra1 < M && olo + j < row_qb) a1 |= ((uint32_t)A_qs[(uint64_t)ra1 * row_qb + olo + j]) << (j * 8u);
                if (ra0 < M && ohi + j < row_qb) a2 |= ((uint32_t)A_qs[(uint64_t)ra0 * row_qb + ohi + j]) << (j * 8u);
                if (ra1 < M && ohi + j < row_qb) a3 |= ((uint32_t)A_qs[(uint64_t)ra1 * row_qb + ohi + j]) << (j * 8u);
                if (rb < N && olo + j < row_qb)  blo |= ((uint32_t)B_qs[(uint64_t)rb * row_qb + olo + j]) << (j * 8u);
                if (rb < N && ohi + j < row_qb)  bhi |= ((uint32_t)B_qs[(uint64_t)rb * row_qb + ohi + j]) << (j * 8u);
                if (b0 + j < blocks16) {
                    if (ra0 < M) sa0 |= ((uint32_t)A_scales[(uint64_t)ra0 * blocks16 + b0 + j]) << (j * 8u);
                    if (ra1 < M) sa1 |= ((uint32_t)A_scales[(uint64_t)ra1 * blocks16 + b0 + j]) << (j * 8u);
                    if (rb < N)  sfb |= ((uint32_t)B_scales[(uint64_t)rb * blocks16 + b0 + j]) << (j * 8u);
                }
            }
            uint32_t sfa = ((tin & 1u) == 0u) ? sa0 : sa1;
            uint16_t bid_a = 0u, tid_a = 0u, bid_b = 0u, tid_b = 0u;
            asm volatile(
                "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(blo),"r"(bhi),
                  "r"(sfa),"h"(bid_a),"h"(tid_a),"r"(sfb),"h"(bid_b),"h"(tid_b));
        }
        uint32_t c0 = n0 + tin * 2u, c1 = c0 + 1u;
        if (r0 < M && c0 < N) { uint64_t o = (uint64_t)r0 * N + c0; C_f32[o] = d0 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
        if (r0 < M && c1 < N) { uint64_t o = (uint64_t)r0 * N + c1; C_f32[o] = d1 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c0 < N) { uint64_t o = (uint64_t)r1 * N + c0; C_f32[o] = d2 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
        if (r1 < M && c1 < N) { uint64_t o = (uint64_t)r1 * N + c1; C_f32[o] = d3 * dual_ts + (add_residual ? Residual[o] : 0.0f); }
    }
#else
    tv_sm100_nvfp4_tile_fallback(
        A_qs, A_scales, B_qs, B_scales, dual_ts, Residual, C_f32,
        M, N, K, blocks16, row_qb, add_residual, TV_NVFP4_TILE_M, TV_NVFP4_TILE_N);
#endif
}
"#;

/// Descriptor for one SM90/SM100 Tensor Core kernel in [`Sm90Sm100KernelCatalog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm90Sm100KernelSpec {
    pub symbol: &'static str,
    pub fallback_symbol: &'static str,
    pub quant: CudaQuantMode,
    pub native_min_sm: SmVersion,
    pub fallback_min_sm: SmVersion,
    pub block_threads: u32,
    pub shared_mem_bytes: usize,
    pub cuda_source: &'static str,
    pub raw_native_ptx_probe: &'static str,
}

const RAW_SM90_FP8_PTX_PROBE: &str = ".version 8.3\n.target sm_90a\n.address_size 64\n\
.visible .entry tv_cuda_sm90_gemm_fp8_e4m3_tc() {\n\
    wgmma.fence.sync.aligned;\n    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3;\n    ret;\n}";

const RAW_SM100_NVFP4_PTX_PROBE: &str = ".version 8.7\n.target sm_100a\n.address_size 64\n\
.visible .entry tv_cuda_sm100_gemm_nvfp4_tc() {\n\
    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3;\n    ret;\n}";

static SM90_SM100_KERNEL_SPECS: [Sm90Sm100KernelSpec; 2] = [
    Sm90Sm100KernelSpec {
        symbol: "tv_cuda_sm90_gemm_fp8_e4m3_tc",
        fallback_symbol: "tv_cuda_sm90_gemm_fp8_e4m3_fallback",
        quant: CudaQuantMode::Fp8E4M3,
        native_min_sm: SmVersion::HOPPER_SM90,
        fallback_min_sm: SmVersion::VOLTA_SM70,
        block_threads: 128,
        shared_mem_bytes: 16_384,
        cuda_source: CUDA_SM90_FP8_TC_SOURCE,
        raw_native_ptx_probe: RAW_SM90_FP8_PTX_PROBE,
    },
    Sm90Sm100KernelSpec {
        symbol: "tv_cuda_sm100_gemm_nvfp4_tc",
        fallback_symbol: "tv_cuda_sm100_gemm_nvfp4_fallback",
        quant: CudaQuantMode::Nvfp4,
        native_min_sm: SmVersion::BLACKWELL_SM100,
        fallback_min_sm: SmVersion::VOLTA_SM70,
        block_threads: 128,
        shared_mem_bytes: 18_432,
        cuda_source: CUDA_SM100_NVFP4_TC_SOURCE,
        raw_native_ptx_probe: RAW_SM100_NVFP4_PTX_PROBE,
    },
];

/// Catalog of multi-arch SM90 Hopper FP8 and SM100/SM120 Blackwell NVFP4 Tensor Core kernels.
#[derive(Clone, Copy, Debug)]
pub struct Sm90Sm100KernelCatalog {
    entries: &'static [Sm90Sm100KernelSpec],
}

impl Default for Sm90Sm100KernelCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl Sm90Sm100KernelCatalog {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: &SM90_SM100_KERNEL_SPECS,
        }
    }

    #[must_use]
    pub const fn entries(&self) -> &'static [Sm90Sm100KernelSpec] {
        self.entries
    }

    #[must_use]
    pub fn find_by_symbol(&self, symbol: &str) -> Option<&'static Sm90Sm100KernelSpec> {
        self.entries
            .iter()
            .find(|e| e.symbol == symbol || e.fallback_symbol == symbol)
    }

    #[must_use]
    pub fn select_for_quant(&self, quant: CudaQuantMode) -> Option<&'static Sm90Sm100KernelSpec> {
        self.entries.iter().find(|e| e.quant == quant)
    }
}

/// Validates raw PTX instruction and `.target sm_XX` SM guards (including SM103/SM121).
pub fn validate_ptx_sm_guard(sm: SmVersion, ptx: &str) -> CoreResult<()> {
    if (ptx.contains("tcgen05.")
        || ptx.contains("kind::mxf4nvf4")
        || ptx.contains(".target sm_100")
        || ptx.contains(".target sm_103")
        || ptx.contains(".target sm_120")
        || ptx.contains(".target sm_121"))
        && sm < SmVersion::BLACKWELL_SM100
    {
        return Err(CoreError::Unsupported(
            "raw SM100/SM103/SM120/SM121 Blackwell NVFP4 PTX rejected on pre-Blackwell SM",
        ));
    }
    if (ptx.contains("wgmma.") || ptx.contains(".target sm_90")) && sm < SmVersion::HOPPER_SM90 {
        return Err(CoreError::Unsupported(
            "raw SM90 Hopper WGMMA PTX rejected on pre-Hopper SM",
        ));
    }
    if (ptx.contains("e4m3.e4m3") || ptx.contains(".target sm_89")) && sm < SmVersion::ADA_SM89 {
        return Err(CoreError::Unsupported(
            "raw SM89 Ada FP8 MMA PTX rejected on pre-Ada SM",
        ));
    }
    Ok(())
}

/// Validates that a [`TensorCoreDispatchPlan`] (and optional raw PTX payload) obeys SM capability
/// guards, opt-in shared-memory limits, and 1M context KV page alignment.
pub fn validate_tc_dispatch_for_sm(
    sm: SmVersion,
    plan: &TensorCoreDispatchPlan,
    raw_ptx: Option<&str>,
) -> CoreResult<()> {
    if let Some(ptx) = raw_ptx {
        validate_ptx_sm_guard(sm, ptx)?;
    }
    if plan.tile_m == 0 || plan.tile_n == 0 || plan.tile_k == 0 {
        return Err(CoreError::InvalidLayout(
            "TensorCoreDispatchPlan tile dimensions must be non-zero",
        ));
    }
    let block_total = plan.block_dim[0]
        .saturating_mul(plan.block_dim[1])
        .saturating_mul(plan.block_dim[2]);
    if block_total == 0 || block_total != plan.block_threads || plan.block_dim[2] != 1 {
        return Err(CoreError::InvalidLayout(
            "TensorCoreDispatchPlan block_dim does not match block_threads",
        ));
    }
    if plan.active_kernel_name.is_empty() || plan.fallback_kernel_name.is_empty() {
        return Err(CoreError::InvalidLayout(
            "TensorCoreDispatchPlan kernel symbols must be non-empty",
        ));
    }
    if plan.kv_context_baseline_tokens < TC_KV_CONTEXT_BASELINE_1M
        || plan.kv_page_align_tokens == 0
        || plan.kv_context_baseline_tokens % plan.kv_page_align_tokens != 0
    {
        return Err(CoreError::InvalidLayout(
            "TensorCoreDispatchPlan violates 1M context KV page alignment",
        ));
    }
    let min_tier_sm = match plan.tier {
        SmTensorCoreTier::Sm70VoltaFp16 => SmVersion::VOLTA_SM70,
        SmTensorCoreTier::Sm80AmpereBf16 => SmVersion::AMPERE_SM80,
        SmTensorCoreTier::Sm89AdaFp8 => SmVersion::ADA_SM89,
        SmTensorCoreTier::Sm90HopperWgmmaFp8 => SmVersion::HOPPER_SM90,
        SmTensorCoreTier::Sm100BlackwellTcgen05Nvfp4 => SmVersion::BLACKWELL_SM100,
    };
    if sm < min_tier_sm {
        return Err(CoreError::Unsupported(
            "TensorCoreDispatchPlan tier requires a newer SM architecture",
        ));
    }
    if plan.uses_native_tensor_core {
        let min_q = match plan.quant {
            CudaQuantMode::Nvfp4 => SmVersion::BLACKWELL_SM100,
            CudaQuantMode::Fp8E4M3 => SmVersion::ADA_SM89,
            CudaQuantMode::Bf16 => SmVersion::AMPERE_SM80,
            _ => SmVersion::VOLTA_SM70,
        };
        if sm < min_q {
            return Err(CoreError::Unsupported(
                "native Tensor Core quant mode unsupported on target SM",
            ));
        }
    }
    let profile = CudaDeviceProfile::for_architecture(DeviceId(0), sm, 16);
    if plan.shared_mem_staging_bytes > profile.max_shared_mem_per_block_optin {
        return Err(CoreError::ResourceExhausted(
            "TensorCoreDispatchPlan shared-memory staging exceeds SM opt-in limit",
        ));
    }
    Ok(())
}

/// Validates that a multi-arch NVRTC CUDA C++ source is header-free and guards SM90/SM100 PTX.
pub fn validate_guarded_cuda_source_for_sm(sm: SmVersion, cuda_source: &str) -> CoreResult<()> {
    if sm < SmVersion::VOLTA_SM70 {
        return Err(CoreError::Unsupported(
            "Tensvode CUDA kernels require SM70+ Volta or newer",
        ));
    }
    if cuda_source.contains("#include") {
        return Err(CoreError::ArtifactVerify(
            "NVRTC CUDA source must be header-free (no #include)",
        ));
    }
    if cuda_source.contains("wgmma.")
        && !(cuda_source.contains("__CUDA_ARCH__ >= 900") && cuda_source.contains("#else"))
    {
        return Err(CoreError::ArtifactVerify(
            "SM90 wgmma PTX must be guarded by __CUDA_ARCH__ >= 900 with #else",
        ));
    }
    if cuda_source.contains("kind::mxf4nvf4")
        && !(cuda_source.contains("__CUDA_ARCH__ >= 1000") && cuda_source.contains("#else"))
    {
        return Err(CoreError::ArtifactVerify(
            "SM100 NVFP4 PTX must be guarded by __CUDA_ARCH__ >= 1000 with #else",
        ));
    }
    Ok(())
}

/// Numerical parity summary comparing quantized Tensor Core GEMM against FP64-accumulated FP32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TcGemmParityReport {
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
    pub relative_l2_err: f32,
    pub max_rel_l2_limit: f32,
    pub elements_checked: usize,
}

fn fp64_reference_gemm(a: &[f32], w: &[f32], m: usize, k: usize, n: usize) -> CoreResult<Vec<f32>> {
    if m == 0
        || k == 0
        || n == 0
        || a.len() != m.saturating_mul(k)
        || w.len() != k.saturating_mul(n)
    {
        return Err(CoreError::InvalidLayout(
            "GEMM parity dimensions or buffer lengths invalid",
        ));
    }
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[r * k + p]) * f64::from(w[p * n + c]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    Ok(out)
}

fn score_parity(
    approx: &[f32],
    reference: &[f32],
    max_rel_l2: f32,
    msg: &'static str,
) -> CoreResult<TcGemmParityReport> {
    let (mut max_abs, mut sum_abs, mut diff_sq, mut ref_sq) = (0.0_f32, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&y, &r) in approx.iter().zip(reference.iter()) {
        let d = (f64::from(y) - f64::from(r)).abs();
        max_abs = max_abs.max(d as f32);
        sum_abs += d;
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
    }
    let rel_l2 = if ref_sq > 0.0 {
        (diff_sq.sqrt() / ref_sq.sqrt()) as f32
    } else {
        diff_sq.sqrt() as f32
    };
    if !rel_l2.is_finite() || rel_l2 > max_rel_l2 {
        return Err(CoreError::NumericalFault(msg));
    }
    Ok(TcGemmParityReport {
        max_abs_err: max_abs,
        mean_abs_err: (sum_abs / (reference.len().max(1) as f64)) as f32,
        relative_l2_err: rel_l2,
        max_rel_l2_limit: max_rel_l2,
        elements_checked: reference.len(),
    })
}

/// CPU reference parity verifier for SM90 FP8 E4M3FN Tensor Core GEMM against FP64 reference.
pub fn verify_fp8_tc_gemm_parity(
    a_f32: &[f32],
    w_in_out_f32: &[f32],
    m: usize,
    k: usize,
    n: usize,
    max_rel_l2: f32,
) -> CoreResult<TcGemmParityReport> {
    let c_ref = fp64_reference_gemm(a_f32, w_in_out_f32, m, k, n)?;
    let (w_fp8, w_scale_bytes) = pack_f32_transposed_to_fp8_e4m3(w_in_out_f32, k, n);
    let w_scales: Vec<f32> = w_scale_bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let (mut a_fp8, mut a_scales) = (vec![0_u8; m * k], vec![0.0_f32; m]);
    for r in 0..m {
        let row = &a_f32[r * k..(r + 1) * k];
        let amax = row.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let sc = if amax > 0.0 { amax / 448.0_f32 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0_f32 / sc } else { 0.0 };
        a_scales[r] = sc;
        for (p, &v) in row.iter().enumerate() {
            a_fp8[r * k + p] = f32_to_fp8_e4m3(v * inv);
        }
    }
    let mut c_fp8 = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f32;
            for p in 0..k {
                acc = fp8_e4m3_to_f32(a_fp8[r * k + p])
                    .mul_add(fp8_e4m3_to_f32(w_fp8[c * k + p]), acc);
            }
            c_fp8[r * n + c] = acc * a_scales[r] * w_scales[c];
        }
    }
    score_parity(
        &c_fp8,
        &c_ref,
        max_rel_l2,
        "FP8 E4M3 Tensor Core GEMM parity error exceeded threshold",
    )
}

/// CPU reference parity verifier for SM100/SM120 Blackwell NVFP4 (`E2M1` + `E4M3` micro-block
/// scale, block=16) dual-level Tensor Core GEMM against FP64 reference.
pub fn verify_nvfp4_tc_gemm_parity(
    a_f32: &[f32],
    w_in_out_f32: &[f32],
    m: usize,
    k: usize,
    n: usize,
    max_rel_l2: f32,
) -> CoreResult<TcGemmParityReport> {
    let c_ref = fp64_reference_gemm(a_f32, w_in_out_f32, m, k, n)?;
    let blocks16 = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS);
    let (w_scales, w_qs) = pack_f32_transposed_to_nvfp4_split(w_in_out_f32, k, n);
    let a_amax = a_f32.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let tensor_scale_a = if a_amax > 0.0 {
        (a_amax / (6.0_f32 * 448.0_f32)).max(1.0_f32 / 64.0_f32)
    } else {
        1.0_f32
    };
    let inv_ta = 1.0_f32 / tensor_scale_a;
    let (mut a_scales, mut a_qs) = (vec![0_u8; m * blocks16], vec![0_u8; m * blocks16 * 8]);
    for r in 0..m {
        for b in 0..blocks16 {
            let base = b * CUDA_NVFP4_BLOCK_ELEMS;
            let mut blk_amax = 0.0_f32;
            for j in 0..CUDA_NVFP4_BLOCK_ELEMS {
                if base + j < k {
                    blk_amax = blk_amax.max((a_f32[r * k + base + j] * inv_ta).abs());
                }
            }
            let sc_fp8 = f32_to_fp8_e4m3(blk_amax / 6.0_f32);
            let eff = fp8_e4m3_to_f32(sc_fp8);
            let inv = if eff > 0.0 { 1.0_f32 / eff } else { 0.0 };
            a_scales[r * blocks16 + b] = sc_fp8;
            let dst = &mut a_qs[(r * blocks16 + b) * 8..(r * blocks16 + b + 1) * 8];
            for j in 0..8 {
                let v0 = if base + j * 2 < k {
                    a_f32[r * k + base + j * 2] * inv_ta * inv
                } else {
                    0.0
                };
                let v1 = if base + j * 2 + 1 < k {
                    a_f32[r * k + base + j * 2 + 1] * inv_ta * inv
                } else {
                    0.0
                };
                dst[j] = (f32_to_fp4_e2m1(v0) & 0x0F) | ((f32_to_fp4_e2m1(v1) & 0x0F) << 4);
            }
        }
    }
    let mut c_nvfp4 = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut total = 0.0_f32;
            for b in 0..blocks16 {
                let sc = fp8_e4m3_to_f32(a_scales[r * blocks16 + b])
                    * fp8_e4m3_to_f32(w_scales[c * blocks16 + b]);
                let (ao, bo, bk) = ((r * blocks16 + b) * 8, (c * blocks16 + b) * 8, b * 16);
                let mut dot = 0.0_f32;
                for j in 0..8 {
                    let (pa, pb) = (a_qs[ao + j], w_qs[bo + j]);
                    if bk + j * 2 < k {
                        dot = fp4_e2m1_to_f32(pa & 0x0F).mul_add(fp4_e2m1_to_f32(pb & 0x0F), dot);
                    }
                    if bk + j * 2 + 1 < k {
                        dot = fp4_e2m1_to_f32(pa >> 4).mul_add(fp4_e2m1_to_f32(pb >> 4), dot);
                    }
                }
                total = sc.mul_add(dot, total);
            }
            c_nvfp4[r * n + c] = total * tensor_scale_a;
        }
    }
    score_parity(
        &c_nvfp4,
        &c_ref,
        max_rel_l2,
        "NVFP4 Tensor Core GEMM parity error exceeded threshold",
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn sm_tier_selection_and_guard_validator_enforce_sm70_through_sm120_rules() {
        let catalog = Sm90Sm100KernelCatalog::new();
        assert_eq!(catalog.entries().len(), 2);
        let fp8 = catalog
            .find_by_symbol("tv_cuda_sm90_gemm_fp8_e4m3_tc")
            .unwrap();
        let nv4 = catalog
            .find_by_symbol("tv_cuda_sm100_gemm_nvfp4_tc")
            .unwrap();
        for sm in [
            SmVersion::VOLTA_SM70,
            SmVersion::AMPERE_SM80,
            SmVersion::ADA_SM89,
            SmVersion::HOPPER_SM90,
            SmVersion::BLACKWELL_SM100,
            SmVersion::BLACKWELL_SM103,
            SmVersion::BLACKWELL_SM120,
            SmVersion::BLACKWELL_SM121,
        ] {
            validate_guarded_cuda_source_for_sm(sm, fp8.cuda_source).unwrap();
            validate_guarded_cuda_source_for_sm(sm, nv4.cuda_source).unwrap();
        }
        assert!(fp8.cuda_source.contains("wgmma.fence.sync.aligned"));
        assert!(
            fp8.cuda_source
                .contains("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3")
        );
        assert!(
            fp8.cuda_source
                .contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32")
        );
        assert!(nv4.cuda_source.contains("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3"));

        let p70 = select_tensor_core_tier(7, 0, CudaQuantMode::Fp8E4M3);
        assert_eq!(p70.tier, SmTensorCoreTier::Sm70VoltaFp16);
        assert!(!p70.uses_native_tensor_core && p70.fallback_reason.is_some());
        validate_tc_dispatch_for_sm(SmVersion::VOLTA_SM70, &p70, None).unwrap();
        assert!(
            validate_tc_dispatch_for_sm(
                SmVersion::VOLTA_SM70,
                &p70,
                Some(fp8.raw_native_ptx_probe)
            )
            .is_err()
        );
        assert!(
            validate_tc_dispatch_for_sm(
                SmVersion::VOLTA_SM70,
                &p70,
                Some(nv4.raw_native_ptx_probe)
            )
            .is_err()
        );

        let p89 = select_tensor_core_tier(8, 9, CudaQuantMode::Fp8E4M3);
        assert_eq!(p89.tier, SmTensorCoreTier::Sm89AdaFp8);
        assert!(p89.uses_native_tensor_core);
        validate_tc_dispatch_for_sm(SmVersion::ADA_SM89, &p89, None).unwrap();
        assert!(
            validate_tc_dispatch_for_sm(SmVersion::ADA_SM89, &p89, Some(fp8.raw_native_ptx_probe))
                .is_err()
        );

        let p90 = select_tensor_core_tier(9, 0, CudaQuantMode::Fp8E4M3);
        assert_eq!(p90.tier, SmTensorCoreTier::Sm90HopperWgmmaFp8);
        assert_eq!((p90.tile_m, p90.tile_n, p90.tile_k), (64, 64, 32));
        validate_tc_dispatch_for_sm(SmVersion::HOPPER_SM90, &p90, Some(fp8.raw_native_ptx_probe))
            .unwrap();
        assert!(
            validate_tc_dispatch_for_sm(
                SmVersion::HOPPER_SM90,
                &p90,
                Some(nv4.raw_native_ptx_probe)
            )
            .is_err()
        );

        for (maj, min, sm, tgt_ptx) in [
            (10, 0, SmVersion::BLACKWELL_SM100, ".target sm_100"),
            (10, 3, SmVersion::BLACKWELL_SM103, ".target sm_103"),
            (12, 0, SmVersion::BLACKWELL_SM120, ".target sm_120"),
            (12, 1, SmVersion::BLACKWELL_SM121, ".target sm_121"),
        ] {
            let p_nv4 = select_tensor_core_tier(maj, min, CudaQuantMode::Nvfp4);
            assert_eq!(p_nv4.tier, SmTensorCoreTier::Sm100BlackwellTcgen05Nvfp4);
            assert!(
                p_nv4.uses_native_tensor_core
                    && p_nv4.kv_context_baseline_tokens == TC_KV_CONTEXT_BASELINE_1M
            );
            validate_ptx_sm_guard(sm, tgt_ptx).unwrap();
            assert!(validate_ptx_sm_guard(SmVersion::HOPPER_SM90, tgt_ptx).is_err());
            validate_tc_dispatch_for_sm(sm, &p_nv4, Some(nv4.raw_native_ptx_probe)).unwrap();
            validate_tc_dispatch_for_sm(sm, &p_nv4, Some(tgt_ptx)).unwrap();
        }
    }

    #[test]
    fn fp8_and_nvfp4_cpu_reference_gemm_parity_meets_strict_bounds() {
        let gen_mat = |mut seed: u64, len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = seed;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    ((z >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0
                })
                .collect()
        };
        for (m, k, n) in [(16_usize, 64_usize, 32_usize), (7, 48, 19)] {
            let a = gen_mat(12_345, m * k);
            let w = gen_mat(67_890, k * n);
            let fp8_rep = verify_fp8_tc_gemm_parity(&a, &w, m, k, n, 0.045).unwrap();
            assert_eq!(fp8_rep.elements_checked, m * n);
            let nv4_rep = verify_nvfp4_tc_gemm_parity(&a, &w, m, k, n, 0.18).unwrap();
            assert_eq!(nv4_rep.elements_checked, m * n);
            assert!(fp8_rep.relative_l2_err < nv4_rep.relative_l2_err);
        }
    }

    #[test]
    fn tv27_exhaustive_tile_coordinate_coverage_across_all_five_tiers_and_tail_shapes() {
        let plans = [
            select_tensor_core_tier(7, 0, CudaQuantMode::Fp16),
            select_tensor_core_tier(7, 0, CudaQuantMode::Fp8E4M3),
            select_tensor_core_tier(7, 0, CudaQuantMode::Nvfp4),
            select_tensor_core_tier(8, 0, CudaQuantMode::Bf16),
            select_tensor_core_tier(8, 0, CudaQuantMode::Fp8E4M3),
            select_tensor_core_tier(8, 9, CudaQuantMode::Fp8E4M3),
            select_tensor_core_tier(9, 0, CudaQuantMode::Fp8E4M3),
            select_tensor_core_tier(9, 0, CudaQuantMode::Nvfp4),
            select_tensor_core_tier(10, 0, CudaQuantMode::Nvfp4),
            select_tensor_core_tier(10, 3, CudaQuantMode::Nvfp4),
            select_tensor_core_tier(12, 0, CudaQuantMode::Nvfp4),
            select_tensor_core_tier(12, 1, CudaQuantMode::Nvfp4),
        ];
        // Verify all 5 hardware tiers are represented.
        assert!(
            plans
                .iter()
                .any(|p| p.tier == SmTensorCoreTier::Sm70VoltaFp16)
        );
        assert!(
            plans
                .iter()
                .any(|p| p.tier == SmTensorCoreTier::Sm80AmpereBf16)
        );
        assert!(plans.iter().any(|p| p.tier == SmTensorCoreTier::Sm89AdaFp8));
        assert!(
            plans
                .iter()
                .any(|p| p.tier == SmTensorCoreTier::Sm90HopperWgmmaFp8)
        );
        assert!(
            plans
                .iter()
                .any(|p| p.tier == SmTensorCoreTier::Sm100BlackwellTcgen05Nvfp4)
        );

        let shapes = [
            (64_usize, 64_usize),
            (63, 65),
            (65, 63),
            (1, 1),
            (17, 33),
            (129, 257),
        ];

        for plan in plans {
            let sm = SmVersion {
                major: plan.sm_major as u8,
                minor: plan.sm_minor as u8,
            };
            validate_tc_dispatch_for_sm(sm, &plan, None).unwrap();
            assert_eq!(
                plan.block_dim[0] * plan.block_dim[1] * plan.block_dim[2],
                plan.block_threads
            );

            for &(m, n) in &shapes {
                let grid = compute_tc_grid_dims(&plan, m, n);
                assert_eq!(grid[0], n.div_ceil(plan.tile_n as usize) as u32);
                assert_eq!(grid[1], m.div_ceil(plan.tile_m as usize) as u32);
                assert_eq!(grid[2], 1);

                let rep = verify_tc_tile_coverage(&plan, m, n).unwrap();
                assert_eq!(rep.covered_unique, m * n);
                assert_eq!(rep.total_writes, m * n);
                assert_eq!(rep.duplicate_writes, 0);
                assert_eq!(rep.oob_writes, 0);
                assert_eq!(rep.inactive_blocks, 0);
                assert_eq!(rep.active_blocks, (grid[0] as usize) * (grid[1] as usize));

                let coords = enumerate_written_coords(&plan, m, n);
                assert_eq!(coords.len(), m * n);

                // Verify the strided fallback path also covers every coordinate exactly once
                // under the exact same grid & block geometry.
                let fb_coords = enumerate_strided_fallback_coords(&plan, m, n);
                assert_eq!(fb_coords.len(), m * n);
                let mut seen = vec![false; m * n];
                for &(r, c) in &fb_coords {
                    assert!(r < m && c < n, "fallback OOB ({r}, {c}) for {m}x{n}");
                    let idx = r * n + c;
                    assert!(!seen[idx], "fallback duplicate ({r}, {c}) for {m}x{n}");
                    seen[idx] = true;
                }
                assert!(seen.into_iter().all(|v| v));
            }
        }

        // Explicitly confirm the TV-27 counterexample (SM100 64x64) now covers all 4096/4096 elements.
        let sm100 = select_tensor_core_tier(10, 0, CudaQuantMode::Nvfp4);
        assert_eq!((sm100.tile_m, sm100.tile_n, sm100.tile_k), (64, 64, 64));
        assert_eq!(compute_tc_grid_dims(&sm100, 64, 64), [1, 1, 1]);
        assert_eq!(enumerate_written_coords(&sm100, 64, 64).len(), 4096);
    }

    #[test]
    fn tv27_unaligned_k_selects_safe_fallback_and_passes_fp8_nvfp4_parity() {
        let catalog = Sm90Sm100KernelCatalog::new();
        let fp8_sm89 = select_tensor_core_tier(8, 9, CudaQuantMode::Fp8E4M3);
        let fp8_sm90 = select_tensor_core_tier(9, 0, CudaQuantMode::Fp8E4M3);
        let nv4_sm100 = select_tensor_core_tier(10, 0, CudaQuantMode::Nvfp4);
        let nv4_sm120 = select_tensor_core_tier(12, 0, CudaQuantMode::Nvfp4);

        for plan in [fp8_sm89, fp8_sm90, nv4_sm100, nv4_sm120] {
            assert!(plan.requires_aligned_k);
            // Aligned K selects active native TC kernel.
            let aligned_k = (plan.tile_k as usize) * 2;
            let active = select_effective_kernel_for_shape(&plan, 63, 65, aligned_k);
            assert_eq!(active, plan.active_kernel_name);
            let spec = catalog.find_by_symbol(active).unwrap();
            assert!(spec.cuda_source.contains(active));

            // Unaligned K = 17, 33, 65 selects validated fallback kernel symbol present in CUDA source.
            for unaligned_k in [17_usize, 33, 65] {
                let eff = select_effective_kernel_for_shape(&plan, 63, 65, unaligned_k);
                assert_eq!(eff, plan.fallback_kernel_name);
                assert_ne!(eff, plan.active_kernel_name);
                let fb_spec = catalog.find_by_symbol(eff).unwrap();
                assert!(fb_spec.cuda_source.contains(eff));
            }
        }

        // Pre-Ada FP8 and Pre-Blackwell NVFP4 always resolve to safe fallback symbols.
        let fp8_sm70 = select_tensor_core_tier(7, 0, CudaQuantMode::Fp8E4M3);
        assert_eq!(
            select_effective_kernel_for_shape(&fp8_sm70, 64, 64, 64),
            "tv_cuda_sm90_gemm_fp8_e4m3_fallback"
        );
        let nv4_sm90 = select_tensor_core_tier(9, 0, CudaQuantMode::Nvfp4);
        assert_eq!(
            select_effective_kernel_for_shape(&nv4_sm90, 64, 64, 64),
            "tv_cuda_sm100_gemm_nvfp4_fallback"
        );

        // Numerical reference parity on unaligned K (17, 33, 65) and tail (M, N) shapes.
        let gen_mat = |mut seed: u64, len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| {
                    seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = seed;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    ((z >> 40) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0
                })
                .collect()
        };
        for (m, k, n) in [(17_usize, 17_usize, 33_usize), (63, 33, 65), (65, 65, 63)] {
            let a = gen_mat(0x1234_5678 ^ (k as u64), m * k);
            let w = gen_mat(0x8765_4321 ^ (n as u64), k * n);
            let fp8_rep = verify_fp8_tc_gemm_parity(&a, &w, m, k, n, 0.05).unwrap();
            assert_eq!(fp8_rep.elements_checked, m * n);
            let nv4_rep = verify_nvfp4_tc_gemm_parity(&a, &w, m, k, n, 0.22).unwrap();
            assert_eq!(nv4_rep.elements_checked, m * n);
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Sm100PrePtxOps {
        a: [u32; 4],
        b: [u32; 2],
        sa0: u32,
        sa1: u32,
        sfa: u32,
        sfb: u32,
        sel: [u16; 4], // [bid_a, tid_a, bid_b, tid_b]
    }

    struct Sm100HostEmulation {
        pre_ptx: Vec<Sm100PrePtxOps>,
        native_out: Vec<f32>,
        fallback_out: Vec<f32>,
        touched_a_scale_indices: usize,
    }

    fn emulate_sm100_nvfp4_tile(
        a_qs: &[u8],
        a_scales: &[u8],
        b_qs: &[u8],
        b_scales: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Sm100HostEmulation {
        assert_eq!(k % 64, 0);
        let (blocks16, row_qb) = (k / 16, (k / 16) * 8);
        let plan = select_tensor_core_tier(10, 0, CudaQuantMode::Nvfp4);
        let grid = compute_tc_grid_dims(&plan, m, n);
        let mut fallback_out = vec![0.0_f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut tot = 0.0_f32;
                for b in 0..blocks16 {
                    let sc = fp8_e4m3_to_f32(a_scales[r * blocks16 + b])
                        * fp8_e4m3_to_f32(b_scales[c * blocks16 + b]);
                    let mut dot = 0.0_f32;
                    for j in 0..8 {
                        let (pa, pb) = (a_qs[r * row_qb + b * 8 + j], b_qs[c * row_qb + b * 8 + j]);
                        dot = fp4_e2m1_to_f32(pa & 0x0F).mul_add(fp4_e2m1_to_f32(pb & 0x0F), dot);
                        dot = fp4_e2m1_to_f32(pa >> 4).mul_add(fp4_e2m1_to_f32(pb >> 4), dot);
                    }
                    tot = sc.mul_add(dot, tot);
                }
                fallback_out[r * n + c] = tot;
            }
        }

        let (mut pre_ptx, mut native_out) = (Vec::new(), vec![0.0_f32; m * n]);
        let mut a_scale_seen = vec![false; m * blocks16];
        let unpack_e2m1 = |word: u32, dst: &mut [f32]| {
            for j in 0..4_usize {
                let byte = ((word >> (j * 8)) & 0xFF) as u8;
                dst[j * 2] = fp4_e2m1_to_f32(byte & 0x0F);
                dst[j * 2 + 1] = fp4_e2m1_to_f32(byte >> 4);
            }
        };

        for by in 0..(grid[1] as usize) {
            for bx in 0..(grid[0] as usize) {
                let (tm, tn) = (by * (plan.tile_m as usize), bx * (plan.tile_n as usize));
                for warp in 0..4_usize {
                    let m0 = tm + warp * 16;
                    for nt in 0..((plan.tile_n as usize) / 8) {
                        let n0 = tn + nt * 8;
                        let mut acc = [[0.0_f32; 4]; 32];
                        for b0 in (0..blocks16).step_by(4) {
                            let mut wops = [Sm100PrePtxOps::default(); 32];
                            for (lane, wop) in wops.iter_mut().enumerate() {
                                let (grp, tin) = (lane >> 2, lane & 3);
                                let (ra0, ra1, rb) = (m0 + grp, m0 + grp + 8, n0 + grp);
                                let (olo, ohi) = (b0 * 8 + tin * 4, b0 * 8 + tin * 4 + 16);
                                let (mut a, mut b, mut sa0, mut sa1, mut sfb) =
                                    ([0_u32; 4], [0_u32; 2], 0_u32, 0_u32, 0_u32);
                                for j in 0..4_usize {
                                    let sh = (j * 8) as u32;
                                    if ra0 < m && olo + j < row_qb {
                                        a[0] |= u32::from(a_qs[ra0 * row_qb + olo + j]) << sh;
                                    }
                                    if ra1 < m && olo + j < row_qb {
                                        a[1] |= u32::from(a_qs[ra1 * row_qb + olo + j]) << sh;
                                    }
                                    if ra0 < m && ohi + j < row_qb {
                                        a[2] |= u32::from(a_qs[ra0 * row_qb + ohi + j]) << sh;
                                    }
                                    if ra1 < m && ohi + j < row_qb {
                                        a[3] |= u32::from(a_qs[ra1 * row_qb + ohi + j]) << sh;
                                    }
                                    if rb < n && olo + j < row_qb {
                                        b[0] |= u32::from(b_qs[rb * row_qb + olo + j]) << sh;
                                    }
                                    if rb < n && ohi + j < row_qb {
                                        b[1] |= u32::from(b_qs[rb * row_qb + ohi + j]) << sh;
                                    }
                                    if b0 + j < blocks16 {
                                        if ra0 < m {
                                            let idx = ra0 * blocks16 + b0 + j;
                                            a_scale_seen[idx] = true;
                                            sa0 |= u32::from(a_scales[idx]) << sh;
                                        }
                                        if ra1 < m {
                                            let idx = ra1 * blocks16 + b0 + j;
                                            a_scale_seen[idx] = true;
                                            sa1 |= u32::from(a_scales[idx]) << sh;
                                        }
                                        if rb < n {
                                            sfb |=
                                                u32::from(b_scales[rb * blocks16 + b0 + j]) << sh;
                                        }
                                    }
                                }
                                let sfa = if (tin & 1) == 0 { sa0 } else { sa1 };
                                *wop = Sm100PrePtxOps {
                                    a,
                                    b,
                                    sa0,
                                    sa1,
                                    sfa,
                                    sfb,
                                    sel: [0, 0, 0, 0],
                                };
                                pre_ptx.push(*wop);
                            }

                            // Reconstruct PTX m16n8k64 scale_vec::4X (bid=0, tid=0) tile strictly
                            // from warp register operands: lane 4*q+0 -> SFA[q], lane 4*q+1 ->
                            // SFA[q+8], lane 4*q+0 -> SFB[q].
                            let (mut a_tile, mut b_tile) =
                                ([[0.0_f32; 64]; 16], [[0.0_f32; 64]; 8]);
                            let (mut sfa_t, mut sfb_t) = ([[0.0_f32; 4]; 16], [[0.0_f32; 4]; 8]);
                            for q in 0..8_usize {
                                for t in 0..4_usize {
                                    let op = wops[q * 4 + t];
                                    unpack_e2m1(op.a[0], &mut a_tile[q][t * 8..t * 8 + 8]);
                                    unpack_e2m1(op.a[1], &mut a_tile[q + 8][t * 8..t * 8 + 8]);
                                    unpack_e2m1(op.a[2], &mut a_tile[q][32 + t * 8..40 + t * 8]);
                                    unpack_e2m1(
                                        op.a[3],
                                        &mut a_tile[q + 8][32 + t * 8..40 + t * 8],
                                    );
                                    unpack_e2m1(op.b[0], &mut b_tile[q][t * 8..t * 8 + 8]);
                                    unpack_e2m1(op.b[1], &mut b_tile[q][32 + t * 8..40 + t * 8]);
                                }
                                let (op_lo, op_hi) = (wops[q * 4], wops[q * 4 + 1]);
                                assert_eq!((op_lo.sel, op_hi.sel), ([0; 4], [0; 4]));
                                for kb in 0..4_usize {
                                    sfa_t[q][kb] =
                                        fp8_e4m3_to_f32(((op_lo.sfa >> (kb * 8)) & 0xFF) as u8);
                                    sfa_t[q + 8][kb] =
                                        fp8_e4m3_to_f32(((op_hi.sfa >> (kb * 8)) & 0xFF) as u8);
                                    sfb_t[q][kb] =
                                        fp8_e4m3_to_f32(((op_lo.sfb >> (kb * 8)) & 0xFF) as u8);
                                }
                            }
                            for (lane, lane_acc) in acc.iter_mut().enumerate() {
                                let (grp, tin) = (lane >> 2, lane & 3);
                                for (slot, &(lr, lc)) in [
                                    (grp, tin * 2),
                                    (grp, tin * 2 + 1),
                                    (grp + 8, tin * 2),
                                    (grp + 8, tin * 2 + 1),
                                ]
                                .iter()
                                .enumerate()
                                {
                                    let mut step = 0.0_f32;
                                    for kb in 0..4_usize {
                                        let mut dot = 0.0_f32;
                                        for p in 0..16_usize {
                                            dot = a_tile[lr][kb * 16 + p]
                                                .mul_add(b_tile[lc][kb * 16 + p], dot);
                                        }
                                        step = (sfa_t[lr][kb] * sfb_t[lc][kb]).mul_add(dot, step);
                                    }
                                    lane_acc[slot] += step;
                                }
                            }
                        }
                        for (lane, lane_acc) in acc.iter().enumerate() {
                            let (grp, tin) = (lane >> 2, lane & 3);
                            let (r0, r1, c0, c1) =
                                (m0 + grp, m0 + grp + 8, n0 + tin * 2, n0 + tin * 2 + 1);
                            for (row, col, val) in [
                                (r0, c0, lane_acc[0]),
                                (r0, c1, lane_acc[1]),
                                (r1, c0, lane_acc[2]),
                                (r1, c1, lane_acc[3]),
                            ] {
                                if row < m && col < n {
                                    native_out[row * n + col] = val;
                                }
                            }
                        }
                    }
                }
            }
        }
        Sm100HostEmulation {
            pre_ptx,
            native_out,
            fallback_out,
            touched_a_scale_indices: a_scale_seen.into_iter().filter(|&v| v).count(),
        }
    }

    #[test]
    fn tv27_sm100_per_row_a_scale_alignment_propagates_both_row_halves_and_matches_reference() {
        // 1) Verify CUDA source binds separate sa0 (r0 = rows 0..7) and sa1 (r1 = r0 + 8 = rows 8..15),
        //    selects sfa per lane via ((tin & 1u) == 0u) ? sa0 : sa1 with bid_a=0, tid_a=0,
        //    and preserves fallback plus SM89/SM90/SM100 FP8 a0s/a1s alignment.
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains("uint32_t sa0 = 0u, sa1 = 0u, sfb = 0u;"));
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains(
            "if (ra0 < M) sa0 |= ((uint32_t)A_scales[(uint64_t)ra0 * blocks16 + b0 + j]) << (j * 8u);"
        ));
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains(
            "if (ra1 < M) sa1 |= ((uint32_t)A_scales[(uint64_t)ra1 * blocks16 + b0 + j]) << (j * 8u);"
        ));
        assert!(
            CUDA_SM100_NVFP4_TC_SOURCE.contains("uint32_t sfa = ((tin & 1u) == 0u) ? sa0 : sa1;")
        );
        assert!(
            CUDA_SM100_NVFP4_TC_SOURCE
                .contains("uint16_t bid_a = 0u, tid_a = 0u, bid_b = 0u, tid_b = 0u;")
        );
        assert!(CUDA_SM100_NVFP4_TC_SOURCE.contains("tv_cuda_sm100_gemm_nvfp4_fallback"));
        assert!(
            CUDA_SM90_FP8_TC_SOURCE.contains("(__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1000)")
        );
        assert_eq!(
            CUDA_SM90_FP8_TC_SOURCE
                .matches("float a0s = (r0 < M) ? A_scales[r0] : 0.0f, a1s = (r1 < M) ? A_scales[r1] : 0.0f;")
                .count(),
            2
        );

        // 2) Exact TV-27 64x64x64 counterexample: E2M1 +1.0 (0x22) and E4M3 +1.0 (0x38) -> +2.0 (0x40).
        let (m, n, k) = (64_usize, 64_usize, 64_usize);
        let (a_qs, b_qs) = (vec![0x22_u8; m * (k / 2)], vec![0x22_u8; n * (k / 2)]);
        let (base_a_sc, b_sc) = (vec![0x38_u8; m * (k / 16)], vec![0x38_u8; n * (k / 16)]);
        let base = emulate_sm100_nvfp4_tile(&a_qs, &base_a_sc, &b_qs, &b_sc, m, n, k);
        assert_eq!(
            (base.pre_ptx.len(), base.touched_a_scale_indices),
            (1024, 256)
        );
        assert!(
            base.fallback_out.iter().all(|&v| v == 64.0) && base.native_out == base.fallback_out
        );

        for group in [0_usize, 1_usize] {
            let mut pert_sc = base_a_sc.clone();
            for r in 0..m {
                if (r % 16) / 8 == group {
                    pert_sc[r * 4..r * 4 + 4].fill(0x40_u8);
                }
            }
            let pert = emulate_sm100_nvfp4_tile(&a_qs, &pert_sc, &b_qs, &b_sc, m, n, k);
            assert_eq!(pert.touched_a_scale_indices, 256);
            let sa0_chg = base
                .pre_ptx
                .iter()
                .zip(&pert.pre_ptx)
                .filter(|(a, b)| a.sa0 != b.sa0)
                .count();
            let sa1_chg = base
                .pre_ptx
                .iter()
                .zip(&pert.pre_ptx)
                .filter(|(a, b)| a.sa1 != b.sa1)
                .count();
            let sfa_chg = base
                .pre_ptx
                .iter()
                .zip(&pert.pre_ptx)
                .filter(|(a, b)| a.sfa != b.sfa)
                .count();
            if group == 0 {
                assert_eq!((sa0_chg, sa1_chg, sfa_chg), (1024, 0, 512));
            } else {
                // Previously 0/1024 before TV-27 fix; now every lower-half lane updates accurately.
                assert_eq!((sa0_chg, sa1_chg, sfa_chg), (0, 1024, 512));
            }
            assert_eq!(
                base.native_out
                    .iter()
                    .zip(&pert.native_out)
                    .filter(|(a, b)| a != b)
                    .count(),
                2048
            );
            for (idx, (&got, &fb)) in pert.native_out.iter().zip(&pert.fallback_out).enumerate() {
                let exp = if ((idx / n) % 16) / 8 == group {
                    128.0_f32
                } else {
                    64.0_f32
                };
                assert_eq!((fb, got), (exp, exp));
            }
        }

        // 3) Heterogeneous per-row + per-K-block scales & tail shape (65x67x64) parity.
        let (sc_pal, nib_pal): ([u8; 4], [u8; 4]) =
            ([0x30, 0x38, 0x3C, 0x40], [0x22, 0x32, 0x42, 0xA2]);
        for (hm, hn, hk) in [(64_usize, 64_usize, 64_usize), (65, 67, 64)] {
            let hb = hk / 16;
            let ha: Vec<u8> = (0..(hm * (hk / 2)))
                .map(|i| nib_pal[(i * 7 + 3) % 4])
                .collect();
            let hb_q: Vec<u8> = (0..(hn * (hk / 2)))
                .map(|i| nib_pal[(i * 5 + 1) % 4])
                .collect();
            let ha_s: Vec<u8> = (0..(hm * hb))
                .map(|i| sc_pal[(i * 3 + (i / hb)) % 4])
                .collect();
            let hb_s: Vec<u8> = (0..(hn * hb)).map(|i| sc_pal[(i * 5 + 2) % 4]).collect();
            let emu = emulate_sm100_nvfp4_tile(&ha, &ha_s, &hb_q, &hb_s, hm, hn, hk);
            assert_eq!(emu.touched_a_scale_indices, hm * hb);
            for (&got, &fb) in emu.native_out.iter().zip(&emu.fallback_out) {
                assert!(
                    (got - fb).abs() <= 1e-4,
                    "mismatch: native={got} fallback={fb}"
                );
            }
        }

        // 4) Verify SM89/SM90/SM100 FP8 per-row A-scale perturbation for BOTH row halves (0..7 & 8..15).
        let fp8_one = fp8_e4m3_to_f32(f32_to_fp8_e4m3(1.0));
        for group in [0_usize, 1_usize] {
            let a_sc: Vec<f32> = (0..m)
                .map(|r| if (r % 16) / 8 == group { 2.0 } else { 1.0 })
                .collect();
            let mut ep_out = vec![0.0_f32; m * n];
            for warp in 0..4_usize {
                for lane in 0..32_usize {
                    let (r0, r1, tin) = (
                        warp * 16 + (lane >> 2),
                        warp * 16 + (lane >> 2) + 8,
                        lane & 3,
                    );
                    let (a0s, a1s, dot) = (a_sc[r0], a_sc[r1], (k as f32) * fp8_one * fp8_one);
                    for nt in 0..8_usize {
                        let (c0, c1) = (nt * 8 + tin * 2, nt * 8 + tin * 2 + 1);
                        ep_out[r0 * n + c0] = dot * a0s;
                        ep_out[r0 * n + c1] = dot * a0s;
                        ep_out[r1 * n + c0] = dot * a1s;
                        ep_out[r1 * n + c1] = dot * a1s;
                    }
                }
            }
            for r in 0..m {
                let exp = if (r % 16) / 8 == group {
                    128.0_f32
                } else {
                    64.0_f32
                };
                assert!(ep_out[r * n..(r + 1) * n].iter().all(|&v| v == exp));
            }
        }
    }
}
