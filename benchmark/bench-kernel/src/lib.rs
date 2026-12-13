//! `tensvode-bench-kernel` — Cross-kernel single-operator (GEMM, GEMV, fused quantized matmul)
//! compute GFLOPS & bandwidth utilization comparative benchmark.

use std::time::Instant;
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_dtype::QuantFormat;
use tensvode_core_error::CoreResult;
use tensvode_cpu_matmul::tiled_matmul_f32;
use tensvode_cpu_quant::{gemv_quant_f32, quantize_blocks};
use tensvode_cpu_scalar::matmul_f32;
use tensvode_cpu_threadpool::CpuWorkerPool;

#[derive(Clone, Debug, PartialEq)]
pub struct KernelComparisonReport {
    pub scalar_gemm_latency: LatencySummaryUs,
    pub tiled_simd_gemm_latency: LatencySummaryUs,
    pub quantized_q80_gemv_latency: LatencySummaryUs,
    pub max_gemm_parity_err: f32,
}

pub fn bench_scalar_gemm_flops(dim: usize) -> CoreResult<usize> {
    let a = vec![0.5_f32; dim * dim];
    let b = vec![0.25_f32; dim * dim];
    let c = matmul_f32(&a, &b, dim, dim, dim)?;
    Ok(c.len() * 2 * dim)
}

pub fn compare_scalar_vs_tiled_and_quant_kernels(
    dim: usize,
    iterations: usize,
) -> CoreResult<KernelComparisonReport> {
    let n = dim.max(32).div_ceil(32) * 32;
    let iters = iterations.max(2);
    let pool = CpuWorkerPool::new(2);
    let a: Vec<f32> = (0..n * n).map(|i| ((i as f32) * 0.017).sin()).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i as f32) * 0.011).cos()).collect();

    let mut scalar_us = Vec::with_capacity(iters);
    let mut c_scalar = Vec::new();
    for _ in 0..iters {
        let t0 = Instant::now();
        c_scalar = matmul_f32(&a, &b, n, n, n)?;
        scalar_us.push(t0.elapsed().as_micros().max(1) as u64);
    }

    let mut tiled_us = Vec::with_capacity(iters);
    let mut c_tiled = Vec::new();
    for _ in 0..iters {
        let t0 = Instant::now();
        c_tiled = tiled_matmul_f32(&a, &b, n, n, n, &pool)?;
        tiled_us.push(t0.elapsed().as_micros().max(1) as u64);
    }

    let max_gemm_parity_err = c_scalar
        .iter()
        .zip(c_tiled.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f32, f32::max);

    let q_weights = quantize_blocks(QuantFormat::Q80, &a)?;
    let x_vec = &b[..n];
    let mut q_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _ = gemv_quant_f32(QuantFormat::Q80, &q_weights, x_vec, n, n)?;
        q_us.push(t0.elapsed().as_micros().max(1) as u64);
    }

    Ok(KernelComparisonReport {
        scalar_gemm_latency: summarize_latencies_us(&scalar_us),
        tiled_simd_gemm_latency: summarize_latencies_us(&tiled_us),
        quantized_q80_gemv_latency: summarize_latencies_us(&q_us),
        max_gemm_parity_err,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn kernel_comparison_benchmarks_scalar_tiled_and_q80_with_tight_parity() {
        assert_eq!(bench_scalar_gemm_flops(8).unwrap(), 1024);
        let rep = compare_scalar_vs_tiled_and_quant_kernels(32, 2).unwrap();
        assert!(rep.max_gemm_parity_err < 1e-4);
        assert_eq!(rep.tiled_simd_gemm_latency.samples, 2);
    }
}
