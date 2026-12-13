//! `tensvode-metal-bench` — Apple GPU kernel timing, cold/warm PSO calibration latency,
//! single-switch fusion ablation, and unified-memory pressure transition benchmarks.

use std::time::Instant;
use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_error::CoreResult;
use tensvode_core_types::{AllocationId, ByteSize};
use tensvode_metal_calibration::{MetalTileConfig, serialize_calibrated_tile_entry};
use tensvode_metal_core::MetalBackendHandle;
use tensvode_metal_device::AppleGpuFamily;
use tensvode_metal_fusion::metal_fused_rmsnorm_rope_f32;
use tensvode_metal_memory::{MetalHeapPool, UnifiedMemoryPressureStage};
use tensvode_metal_planner::select_verified_gemm_pso;

#[derive(Clone, Debug, PartialEq)]
pub struct MetalBenchSuiteReport {
    pub probe_tag: String,
    pub cold_pso_compile_us: u64,
    pub warm_pso_lookup_latency: LatencySummaryUs,
    pub fused_norm_rope_latency: LatencySummaryUs,
    pub observed_pressure_stages: Vec<UnifiedMemoryPressureStage>,
}

#[must_use]
pub fn probe_metal_bench_summary() -> String {
    let h = MetalBackendHandle::new();
    format!("{}:{}", h.descriptor().name, h.descriptor().arch_tag)
}

/// Runs cold vs. warm PSO specialization, single-switch fused RMSNorm+RoPE timing, and 4-stage unified memory pressure transitions.
pub fn run_metal_ablation_and_pressure_bench(
    iterations: usize,
) -> CoreResult<MetalBenchSuiteReport> {
    let iters = iterations.max(4);
    let sim = MetalBackendHandle::new_simulated_for_ci(AppleGpuFamily::Apple9M4, 24, "24D60");
    let prof = sim.device_profile();
    let cal_line = serialize_calibrated_tile_entry(
        prof,
        "a91c04f2",
        64,
        MetalTileConfig {
            block_m: 64,
            block_n: 64,
            block_k: 16,
            simdgroups_per_threadgroup: 8,
            from_calibrated_cache: true,
        },
    );

    let t_cold = Instant::now();
    let first = select_verified_gemm_pso(prof, sim.pso_cache(), 64, 128, 128, 16, Some(&cal_line))?;
    let cold_pso_compile_us = t_cold.elapsed().as_micros().max(1) as u64;
    assert!(!first.pso_cache_hit);

    let mut warm_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let hit =
            select_verified_gemm_pso(prof, sim.pso_cache(), 64, 128, 128, 16, Some(&cal_line))?;
        warm_samples.push(t0.elapsed().as_micros().max(1) as u64);
        assert!(hit.pso_cache_hit);
    }

    let x = vec![0.5_f32; 8 * 64];
    let w = vec![1.0_f32; 64];
    let pos: Vec<u32> = (0..8).collect();
    let mut fused_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let _y = metal_fused_rmsnorm_rope_f32(&x, &w, &pos, 4, 16, 1e-5, 10000.0)?;
        fused_samples.push(t0.elapsed().as_micros().max(1) as u64);
    }

    let mut ctx = ExecutionContext::eager();
    let _ = sim.matmul_f32(&[1.0; 16], &[1.0; 16], 4, 4, 4, &mut ctx)?;

    let mut mem = MetalHeapPool::with_budget(ByteSize(1000));
    let mut stages = Vec::new();
    stages.push(mem.evaluate_pressure_directive(16, 0).stage);
    mem.register_allocation(AllocationId(1), ByteSize(720))?;
    stages.push(mem.evaluate_pressure_directive(16, 0).stage);
    mem.register_allocation(AllocationId(2), ByteSize(130))?;
    stages.push(mem.evaluate_pressure_directive(16, 0).stage);
    mem.register_allocation(AllocationId(3), ByteSize(100))?;
    stages.push(mem.evaluate_pressure_directive(16, 0).stage);
    mem.set_app_in_background(true);
    stages.push(mem.evaluate_pressure_directive(16, 0).stage);

    Ok(MetalBenchSuiteReport {
        probe_tag: probe_metal_bench_summary(),
        cold_pso_compile_us,
        warm_pso_lookup_latency: summarize_latencies_us(&warm_samples),
        fused_norm_rope_latency: summarize_latencies_us(&fused_samples),
        observed_pressure_stages: stages,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn metal_bench_covers_cold_warm_pso_fusion_and_all_five_pressure_transitions() {
        let rep = run_metal_ablation_and_pressure_bench(4).unwrap();
        assert_eq!(
            rep.observed_pressure_stages,
            vec![
                UnifiedMemoryPressureStage::Normal,
                UnifiedMemoryPressureStage::Stage1ShrinkBatchSize,
                UnifiedMemoryPressureStage::Stage2PauseAdmissionAndEvictZeroLeasePages,
                UnifiedMemoryPressureStage::Stage3CancelLowPriorityInFlightSequences,
                UnifiedMemoryPressureStage::Stage4BackgroundFullDrain,
            ]
        );
    }
}
