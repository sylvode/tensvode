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
pub use crate::cuda_sm90_fp8_wgmma_src::CUDA_SM90_FP8_TC_SOURCE;
use crate::cuda_sm90_fp8_wgmma_src::RAW_SM90_FP8_PTX_PROBE;
pub use crate::cuda_sm100_nvfp4_tcgen05_src::CUDA_SM100_NVFP4_TC_SOURCE;
use crate::cuda_sm100_nvfp4_tcgen05_src::RAW_SM100_NVFP4_PTX_PROBE;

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
}
