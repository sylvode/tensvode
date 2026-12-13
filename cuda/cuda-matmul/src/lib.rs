//! `tensvode-cuda-matmul` — Tensor Core (`HMMA` SM70 / `MMA` SM80 / `WGMMA` SM90) dense GEMM
//! and Split-K small-batch decode GEMV planner & reference executor.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_kernels::CudaPipelineStrategy;

#[must_use]
pub const fn gemm_kernel_symbol(strategy: CudaPipelineStrategy, m_rows: usize) -> &'static str {
    if m_rows <= 4 {
        return "tv_cuda_splitk_gemv_f16_acc_f32";
    }
    match strategy {
        CudaPipelineStrategy::VoltaSharedMemSyncHmma => "tv_cuda_sm70_hmma_gemm_f16",
        CudaPipelineStrategy::AmpereAsyncCpMma => "tv_cuda_sm80_cpasync_mma_gemm",
        CudaPipelineStrategy::HopperTmaWgmma => "tv_cuda_sm90_tma_wgmma_gemm",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaMatmulLaunchDescriptor {
    pub symbol: &'static str,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub split_k_slices: u32,
    pub pipeline_stages: u32,
    pub dynamic_shared_bytes: usize,
}

/// Plans grid, Split-K factor (`m <= 4` decode saturation), and pipeline stages (`2` sync stages on SM70 Volta vs `4` `cp.async` stages on SM80+).
pub fn plan_cuda_matmul_launch(
    strategy: CudaPipelineStrategy,
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<CudaMatmulLaunchDescriptor> {
    if m == 0 || k == 0 || n == 0 {
        return Err(CoreError::InvalidLayout(
            "CUDA GEMM dimensions must be strictly positive",
        ));
    }
    let symbol = gemm_kernel_symbol(strategy, m);
    if m <= 4 {
        let split_k = if k >= 2048 {
            8_u32
        } else if k >= 512 {
            4
        } else {
            1
        };
        return Ok(CudaMatmulLaunchDescriptor {
            symbol,
            grid: ((n as u32).div_ceil(128), m as u32, split_k),
            block: (128, 1, 1),
            split_k_slices: split_k,
            pipeline_stages: 1,
            dynamic_shared_bytes: 4096,
        });
    }

    let (tile_m, tile_n, stages, block_threads, smem) = match strategy {
        CudaPipelineStrategy::VoltaSharedMemSyncHmma => (64_u32, 64_u32, 2_u32, 128_u32, 32 * 1024),
        CudaPipelineStrategy::AmpereAsyncCpMma => (128, 128, 4, 128, 64 * 1024),
        CudaPipelineStrategy::HopperTmaWgmma => (128, 256, 4, 256, 128 * 1024),
    };
    Ok(CudaMatmulLaunchDescriptor {
        symbol,
        grid: ((n as u32).div_ceil(tile_n), (m as u32).div_ceil(tile_m), 1),
        block: (block_threads, 1, 1),
        split_k_slices: 1,
        pipeline_stages: stages,
        dynamic_shared_bytes: smem,
    })
}

/// Executes deterministic Split-K / tiled Tensor-Core-equivalent FP32-accumulated GEMM `C[m, n] = A[m, k] * B[k, n]`.
pub fn cuda_splitk_matmul_f32(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    split_k: usize,
) -> CoreResult<Vec<f32>> {
    if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
        return Err(CoreError::InvalidLayout(
            "cuda_splitk_matmul_f32 input length mismatch",
        ));
    }
    let slices = split_k.clamp(1, k.max(1));
    let k_per_slice = k.div_ceil(slices);
    let mut partials = vec![0.0_f32; slices * m * n];

    for s in 0..slices {
        let p_start = s * k_per_slice;
        let p_end = (p_start + k_per_slice).min(k);
        if p_start >= p_end {
            continue;
        }
        let slice_out = &mut partials[s * m * n..(s + 1) * m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0_f64;
                for p in p_start..p_end {
                    acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
                }
                slice_out[r * n + c] = acc as f32;
            }
        }
    }

    // Deterministic fixed-order Split-K workspace reduction (never non-deterministic atomicAdd for golden verification!)
    let mut out = vec![0.0_f32; m * n];
    for s in 0..slices {
        let slice_out = &partials[s * m * n..(s + 1) * m * n];
        for (dst, &val) in out.iter_mut().zip(slice_out.iter()) {
            *dst += val;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn plans_volta_vs_hopper_stages_and_reduces_splitk_accurately() {
        let sm70_plan =
            plan_cuda_matmul_launch(CudaPipelineStrategy::VoltaSharedMemSyncHmma, 32, 1024, 1024)
                .unwrap();
        assert_eq!(sm70_plan.pipeline_stages, 2);
        assert_eq!(sm70_plan.symbol, "tv_cuda_sm70_hmma_gemm_f16");

        let decode_plan =
            plan_cuda_matmul_launch(CudaPipelineStrategy::AmpereAsyncCpMma, 2, 2048, 4096).unwrap();
        assert_eq!(decode_plan.split_k_slices, 8);

        let a: Vec<f32> = (0..2 * 64).map(|i| (i as f32) * 0.02 - 0.5).collect();
        let b: Vec<f32> = (0..64 * 5).map(|i| ((i as f32) * 0.1).cos()).collect();
        let c1 = cuda_splitk_matmul_f32(&a, &b, 2, 64, 5, 1).unwrap();
        let c4 = cuda_splitk_matmul_f32(&a, &b, 2, 64, 5, 4).unwrap();
        for (u, v) in c1.iter().zip(c4.iter()) {
            assert!((u - v).abs() < 1e-5);
        }
    }
}
