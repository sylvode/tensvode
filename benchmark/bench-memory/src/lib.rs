//! `tensvode-bench-memory` — Page-pool churn, multi-timeline + zeroize-fence reclaim latency,
//! and steady-state drain zero-leak verification harness.

use std::time::Instant;
use tensvode_backend_buffer::ManagedBuffer;
use tensvode_backend_event::{CompletionSet, ControllableEventTracker, TicketIssuer, TimelineId};
use tensvode_backend_memory::DeferredMemoryPool;
use tensvode_bench_core::{LatencySummaryUs, summarize_latencies_us};
use tensvode_core_error::CoreResult;
use tensvode_core_types::{AllocationId, ByteSize, DeviceId, IsolationDomainId};
use tensvode_kv_scheduler::KvCacheScheduler;

#[derive(Clone, Debug, PartialEq)]
pub struct SteadyStateMemoryReport {
    pub cycles_executed: usize,
    pub handoff_and_reclaim_latency: LatencySummaryUs,
    pub final_in_flight_buffers: usize,
    pub total_reclaimed_buffers: usize,
}

pub fn measure_page_alloc_cycle(pages: usize) -> CoreResult<usize> {
    let mut sched = KvCacheScheduler::new(pages.max(1), 16, 64, true);
    let mut allocated = 0_usize;
    for _ in 0..pages {
        let _ = sched.allocate_staging_page(IsolationDomainId::authorized_public())?;
        allocated += 1;
    }
    Ok(allocated)
}

/// Runs `cycles` of cross-tenant multi-timeline buffer allocation -> stream handoff zeroize -> retire -> drain,
/// proving `still_in_flight == 0` and zero monotonic memory leak after steady-state drain.
pub fn run_steady_state_zero_leak_churn(cycles: usize) -> CoreResult<SteadyStateMemoryReport> {
    let n = cycles.max(4);
    let tracker = ControllableEventTracker::new();
    let tl_a = TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: 0,
    };
    let tl_b = TimelineId {
        device: DeviceId(0),
        generation: 1,
        queue: 1,
    };
    let mut iss_a = TicketIssuer::new(tl_a);
    let mut iss_b = TicketIssuer::new(tl_b);
    let mut pool = DeferredMemoryPool::new();

    let dom1 =
        IsolationDomainId::try_private(1).unwrap_or_else(IsolationDomainId::authorized_public);
    let dom2 =
        IsolationDomainId::try_private(2).unwrap_or_else(IsolationDomainId::authorized_public);

    let mut samples = Vec::with_capacity(n);
    let mut total_reclaimed = 0_usize;
    for i in 0..n {
        let t0 = Instant::now();
        let buf = ManagedBuffer::allocate_zeroed(
            AllocationId((i + 1) as u64),
            DeviceId(0),
            1,
            dom1,
            ByteSize(4096),
        );
        let ta = iss_a.issue_next();
        let mut cs = CompletionSet::new();
        cs.insert_ticket(ta);
        pool.retire(buf, cs, true);

        if let Some(mut lease) =
            pool.try_stream_handoff(tl_b, dom2, ByteSize(4096), &tracker, &mut iss_b)?
        {
            let tb = iss_b.issue_next();
            lease.record_queue_use(tb)?;
            let (rbuf, rcs) = lease.into_retired_parts();
            pool.retire(rbuf, rcs, false);
            tracker.advance_completed(ta);
            tracker.advance_completed(tb);
        }
        let rep = pool.poll_reclaim(&tracker, Some(&mut iss_b));
        total_reclaimed += rep.reclaimed_count;
        samples.push(t0.elapsed().as_micros().max(1) as u64);
    }

    let final_drain = pool.poll_reclaim(&tracker, None);
    total_reclaimed += final_drain.reclaimed_count;

    Ok(SteadyStateMemoryReport {
        cycles_executed: n,
        handoff_and_reclaim_latency: summarize_latencies_us(&samples),
        final_in_flight_buffers: final_drain.still_in_flight,
        total_reclaimed_buffers: total_reclaimed,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn steady_state_churn_drains_retire_queue_to_exact_zero() {
        assert_eq!(measure_page_alloc_cycle(4).unwrap(), 4);
        let rep = run_steady_state_zero_leak_churn(12).unwrap();
        assert_eq!(rep.final_in_flight_buffers, 0);
        assert_eq!(rep.total_reclaimed_buffers, 12);
    }
}
