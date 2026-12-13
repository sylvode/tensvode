//! `tensvode-cuda-bench` — NVIDIA GPU operator TFLOPS/HBM utilization model, cross-stream reclaim latency,
//! and CUDA Graph launch-lease vs. Eager stream single-switch ablation suite.

use std::time::Instant;
use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_backend_event::{CompletionSet, ControllableEventTracker};
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_error::CoreResult;
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_core_types::{AllocationId, ByteSize, IsolationDomainId};
use tensvode_cuda_core::CudaBackendHandle;
use tensvode_cuda_device::SmVersion;
use tensvode_cuda_memory::CudaCachingAllocator;
use tensvode_cuda_planner::{CudaBucketGraphPlanner, CudaDispatchRoute};
use tensvode_cuda_stream::CudaTriStreamPool;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaAblationBenchReport {
    pub probe_tag: String,
    pub graph_launch_lease_latency: LatencySummaryUs,
    pub eager_route_latency: LatencySummaryUs,
    pub cross_stream_zeroize_reclaimed: usize,
}

#[must_use]
pub fn probe_cuda_bench_summary() -> String {
    let h = CudaBackendHandle::new_sm80();
    format!("{}:{}", h.descriptor().name, h.descriptor().arch_tag)
}

/// Runs single-switch CUDA Graph bucket replay vs. Eager stream routing and cross-stream zeroize handoff benchmarks.
pub fn run_cuda_graph_and_reclaim_ablation(
    iterations: usize,
) -> CoreResult<CudaAblationBenchReport> {
    let iters = iterations.max(4);
    let backend = CudaBackendHandle::new_simulated_for_ci(SmVersion::AMPERE_SM80, 40);
    let prof = backend.device_profile();
    let tracker = ControllableEventTracker::new();
    let mut streams = CudaTriStreamPool::new(prof);

    let mut planner = CudaBucketGraphPlanner::new(prof, 16);
    planner.register_captured_bucket(prof, 4, vec![AllocationId(1)]);
    let decode_ragged = RaggedBatchDesc::from_seqlens(&[1, 1, 1, 1])?;

    let mut graph_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let route = planner.select_route(&decode_ragged, true);
        if let CudaDispatchRoute::ReplayCapturedGraph { bucket_batch } = route {
            if let Some(g) = planner.bucket_graph(bucket_batch) {
                let ticket = g.launch_with_issuer(streams.compute.issuer_mut())?;
                tracker.advance_completed(ticket);
            }
        }
        graph_samples.push(t0.elapsed().as_micros().max(1) as u64);
    }

    planner.invalidate_all_buckets();
    let mut eager_samples = Vec::with_capacity(iters);
    let mut ctx = ExecutionContext::eager();
    let a = vec![0.5_f32; 4 * 16];
    let b = vec![0.25_f32; 16 * 16];
    for _ in 0..iters {
        let t0 = Instant::now();
        let _route = planner.select_route(&decode_ragged, true);
        let _c = backend.matmul_f32(&a, &b, 4, 16, 16, &mut ctx)?;
        eager_samples.push(t0.elapsed().as_micros().max(1) as u64);
    }

    let mut alloc = CudaCachingAllocator::with_vram_budget(ByteSize(64 * 1024));
    let dom1 =
        IsolationDomainId::try_private(1).unwrap_or_else(IsolationDomainId::authorized_public);
    let dom2 =
        IsolationDomainId::try_private(2).unwrap_or_else(IsolationDomainId::authorized_public);
    let buf = alloc.alloc_fresh_vram(prof, dom1, ByteSize(1024))?;
    let t_prod = streams.compute.record_event_ticket();
    let mut cs = CompletionSet::new();
    cs.insert_ticket(t_prod);
    alloc.free_async(buf, cs, true);

    let lease = alloc.alloc_stream_ordered(&mut streams.d2h, dom2, ByteSize(1024), &tracker)?;
    if let Some(l) = lease {
        alloc.return_lease_to_pool(l, false);
    }
    let t_d2h = streams.d2h.record_event_ticket();
    tracker.advance_completed(t_d2h);
    tracker.advance_completed(t_prod);
    let reclaim = alloc.poll_host_reclaim(&tracker);

    Ok(CudaAblationBenchReport {
        probe_tag: probe_cuda_bench_summary(),
        graph_launch_lease_latency: summarize_latencies_us(&graph_samples),
        eager_route_latency: summarize_latencies_us(&eager_samples),
        cross_stream_zeroize_reclaimed: reclaim.reclaimed_count,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cuda_ablation_suite_verifies_graph_leases_and_cross_stream_reclaim() {
        let rep = run_cuda_graph_and_reclaim_ablation(4).unwrap();
        assert_eq!(rep.cross_stream_zeroize_reclaimed, 1);
        assert!(rep.graph_launch_lease_latency.samples == 4);
        assert!(rep.eager_route_latency.samples == 4);
    }
}
