//! `tensvode-cpu-bench` — CPU microkernel GFLOPS, memory bandwidth GB/s, and SIMD ISA dispatch regression benchmark suite.

use std::time::Instant;
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_dtype::QuantFormat;
use tensvode_core_error::CoreResult;
use tensvode_cpu_matmul::tiled_matmul_f32;
use tensvode_cpu_quant::{gemv_quant_f32, quantize_blocks};
use tensvode_cpu_simd::{SimdIsaTier, SimdKernelTable};
use tensvode_cpu_threadpool::CpuWorkerPool;

#[derive(Clone, Debug, PartialEq)]
pub struct CpuMicrokernelBenchReport {
    pub kernel_name: String,
    pub isa_tier: &'static str,
    pub latency: LatencySummaryUs,
    pub achieved_gflops: f64,
    pub achieved_bandwidth_gbps: f64,
    pub max_abs_error_vs_scalar: f32,
}

/// Benchmarks dot-product throughput across all supported SIMD tiers on the current host and checks parity vs. `Scalar`.
pub fn bench_simd_isa_dot_ablation(
    vec_len: usize,
    iterations: usize,
) -> CoreResult<Vec<CpuMicrokernelBenchReport>> {
    let n = vec_len.max(16);
    let iters = iterations.max(1);
    let lhs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin()).collect();
    let rhs: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.029).cos()).collect();
    let scalar_ref = (SimdKernelTable::for_tier(SimdIsaTier::Scalar).dot_f32)(&lhs, &rhs)?;

    let mut reports = Vec::new();
    for tier in [
        SimdIsaTier::Scalar,
        SimdIsaTier::Neon,
        SimdIsaTier::Avx2Fma,
        SimdIsaTier::Avx512F,
    ] {
        let tbl = SimdKernelTable::for_tier(tier);
        let mut samples = Vec::with_capacity(iters);
        let mut last_val = 0.0_f32;
        for _ in 0..iters {
            let t0 = Instant::now();
            last_val = (tbl.dot_f32)(&lhs, &rhs)?;
            samples.push(t0.elapsed().as_micros().max(1) as u64);
        }
        let summary = summarize_latencies_us(&samples);
        let flops = (2 * n) as f64;
        let bytes = (2 * n * 4) as f64;
        let sec = (summary.p50_us * 1e-6).max(1e-9);
        reports.push(CpuMicrokernelBenchReport {
            kernel_name: format!("dot_f32[n={n}]"),
            isa_tier: tier.name(),
            latency: summary,
            achieved_gflops: (flops / sec) * 1e-9,
            achieved_bandwidth_gbps: (bytes / sec) * 1e-9,
            max_abs_error_vs_scalar: (last_val - scalar_ref).abs(),
        });
    }
    Ok(reports)
}

/// Benchmarks cache-blocked packed GEMM `C[m, n] = A[m, k] * B[k, n]`.
pub fn bench_tiled_gemm_f32(
    m: usize,
    k: usize,
    n: usize,
    threads: usize,
    iterations: usize,
) -> CoreResult<CpuMicrokernelBenchReport> {
    let pool = CpuWorkerPool::new(threads);
    let a: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.01).sin()).collect();
    let b: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.02).cos()).collect();
    let ref_out = tensvode_cpu_scalar::matmul_f32(&a, &b, m, k, n)?;

    let iters = iterations.max(1);
    let mut samples = Vec::with_capacity(iters);
    let mut last_out = Vec::new();
    for _ in 0..iters {
        let t0 = Instant::now();
        last_out = tiled_matmul_f32(&a, &b, m, k, n, &pool)?;
        samples.push(t0.elapsed().as_micros().max(1) as u64);
    }
    let max_err = last_out
        .iter()
        .zip(ref_out.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f32, f32::max);
    let summary = summarize_latencies_us(&samples);
    let flops = (2 * m * k * n) as f64;
    let bytes = ((m * k + k * n + m * n) * 4) as f64;
    let sec = (summary.p50_us * 1e-6).max(1e-9);
    Ok(CpuMicrokernelBenchReport {
        kernel_name: format!("tiled_gemm[{m}x{k}x{n},t={threads}]"),
        isa_tier: SimdKernelTable::for_host().tier.name(),
        latency: summary,
        achieved_gflops: (flops / sec) * 1e-9,
        achieved_bandwidth_gbps: (bytes / sec) * 1e-9,
        max_abs_error_vs_scalar: max_err,
    })
}

/// Benchmarks effective memory bandwidth of fused quantized GEMV (`Q8_0` / `Q4_K`).
pub fn bench_quantized_gemv(
    format: QuantFormat,
    rows: usize,
    cols: usize,
    iterations: usize,
) -> CoreResult<CpuMicrokernelBenchReport> {
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.03).sin() * 0.5)
        .collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
    let w_q = quantize_blocks(format, &w)?;
    let y_ref = tensvode_cpu_scalar::matmul_f32(&w, &x, rows, cols, 1)?;

    let iters = iterations.max(1);
    let mut samples = Vec::with_capacity(iters);
    let mut y_q = Vec::new();
    for _ in 0..iters {
        let t0 = Instant::now();
        y_q = gemv_quant_f32(format, &w_q, &x, rows, cols)?;
        samples.push(t0.elapsed().as_micros().max(1) as u64);
    }
    let max_err = y_q
        .iter()
        .zip(y_ref.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0_f32, f32::max);
    let summary = summarize_latencies_us(&samples);
    let bytes = (w_q.len() + (cols + rows) * 4) as f64;
    let flops = (2 * rows * cols) as f64;
    let sec = (summary.p50_us * 1e-6).max(1e-9);
    Ok(CpuMicrokernelBenchReport {
        kernel_name: format!("gemv_{format:?}[{rows}x{cols}]"),
        isa_tier: SimdKernelTable::for_host().tier.name(),
        latency: summary,
        achieved_gflops: (flops / sec) * 1e-9,
        achieved_bandwidth_gbps: (bytes / sec) * 1e-9,
        max_abs_error_vs_scalar: max_err,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cpu_bench_suite_executes_ablation_gemm_and_quant_gemv() {
        let dot_reps = bench_simd_isa_dot_ablation(256, 3).unwrap();
        assert_eq!(dot_reps.len(), 4);
        for r in &dot_reps {
            assert!(r.max_abs_error_vs_scalar < 1e-4);
            assert!(r.achieved_gflops > 0.0);
        }

        let gemm_rep = bench_tiled_gemm_f32(16, 64, 16, 2, 2).unwrap();
        assert!(gemm_rep.max_abs_error_vs_scalar < 1e-4);

        let q_rep = bench_quantized_gemv(QuantFormat::Q80, 8, 256, 2).unwrap();
        assert!(q_rep.max_abs_error_vs_scalar < 0.25);
        assert!(q_rep.achieved_bandwidth_gbps > 0.0);
    }
}
