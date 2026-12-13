//! `tensvode-cuda-memory` — Stream-ordered CUDA VRAM caching allocator enforcing same-generation
//! stream fence handoff, immediate zeroization-ticket folding into `CompletionSet`, and VRAM cap accounting.

use tensvode_backend_event::{CompletionSet, EventTracker};
use tensvode_backend_memory::{DeferredMemoryPool, QueueBoundLease, ReclaimReport};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, IsolationDomainId};
use tensvode_cuda_buffer::{CudaBuffer, CudaMemorySpace};
use tensvode_cuda_device::CudaDeviceProfile;
use tensvode_cuda_stream::CudaStreamHandle;

#[derive(Debug)]
pub struct CudaCachingAllocator {
    pool: DeferredMemoryPool,
    vram_budget: ByteSize,
    active_allocated_bytes: usize,
    peak_allocated_bytes: usize,
    next_alloc_id: u64,
}

impl Default for CudaCachingAllocator {
    fn default() -> Self {
        Self::with_vram_budget(ByteSize(40 * 1024 * 1024 * 1024))
    }
}

impl CudaCachingAllocator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_vram_budget(vram_budget: ByteSize) -> Self {
        Self {
            pool: DeferredMemoryPool::new(),
            vram_budget,
            active_allocated_bytes: 0,
            peak_allocated_bytes: 0,
            next_alloc_id: 1,
        }
    }

    #[must_use]
    pub const fn active_bytes(&self) -> ByteSize {
        ByteSize(self.active_allocated_bytes)
    }

    #[must_use]
    pub const fn peak_bytes(&self) -> ByteSize {
        ByteSize(self.peak_allocated_bytes)
    }

    /// Allocates a fresh 256-byte rounded `DeviceVram` buffer within `vram_budget`.
    pub fn alloc_fresh_vram(
        &mut self,
        profile: &CudaDeviceProfile,
        domain: IsolationDomainId,
        min_bytes: ByteSize,
    ) -> CoreResult<CudaBuffer> {
        let aligned = if min_bytes.0 == 0 {
            256
        } else {
            min_bytes.0.div_ceil(256) * 256
        };
        let next_active = self
            .active_allocated_bytes
            .checked_add(aligned)
            .ok_or(CoreError::ResourceExhausted("VRAM byte counter overflow"))?;
        if next_active > self.vram_budget.0 {
            return Err(CoreError::ResourceExhausted(
                "CUDA VRAM budget exceeded in CudaCachingAllocator",
            ));
        }
        self.active_allocated_bytes = next_active;
        self.peak_allocated_bytes = self.peak_allocated_bytes.max(next_active);
        let aid = AllocationId(self.next_alloc_id);
        self.next_alloc_id += 1;
        Ok(CudaBuffer::allocate(
            profile,
            aid,
            domain,
            ByteSize(aligned),
            CudaMemorySpace::DeviceVram,
        ))
    }

    pub fn free_async(&mut self, buf: CudaBuffer, after: CompletionSet, needs_zeroize: bool) {
        self.pool.retire(buf.inner, after, needs_zeroize);
    }

    /// Retires an unused or completed `QueueBoundLease` back into the pool preserving its merged zeroize `CompletionSet`!
    pub fn return_lease_to_pool(&mut self, lease: QueueBoundLease, needs_zeroize: bool) {
        let (buf, completion) = lease.into_retired_parts();
        self.pool.retire(buf, completion, needs_zeroize);
    }

    /// Stream-ordered handoff: inserts stream waits on prior `CompletionSet`, enqueues device zeroize on cross-tenant
    /// transition and IMMEDIATELY folds `t_zero` into the lease's `CompletionSet`!
    pub fn alloc_stream_ordered(
        &mut self,
        stream: &mut CudaStreamHandle,
        domain: IsolationDomainId,
        min_bytes: ByteSize,
        tracker: &dyn EventTracker,
    ) -> CoreResult<Option<QueueBoundLease>> {
        self.pool.try_stream_handoff(
            stream.timeline(),
            domain,
            min_bytes,
            tracker,
            stream.issuer_mut(),
        )
    }

    pub fn poll_host_reclaim(&mut self, tracker: &dyn EventTracker) -> ReclaimReport {
        let rep = self.pool.poll_reclaim(tracker, None);
        self.active_allocated_bytes = self
            .active_allocated_bytes
            .saturating_sub(rep.reclaimed_bytes);
        rep
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::{ControllableEventTracker, SubmissionTicket};
    use tensvode_core_types::DeviceId;
    use tensvode_cuda_device::SmVersion;
    use tensvode_cuda_stream::CudaStreamRole;

    #[test]
    fn cross_tenant_stream_handoff_folds_zeroize_ticket_preventing_premature_host_reclaim() {
        let prof = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 1);
        let tracker = ControllableEventTracker::new();
        let mut s_prod = CudaStreamHandle::new(&prof, CudaStreamRole::Compute);
        let mut s_cons = CudaStreamHandle::new(&prof, CudaStreamRole::TransferD2H);
        let mut alloc = CudaCachingAllocator::with_vram_budget(ByteSize(4096));

        let dom1 = IsolationDomainId::try_private(1).unwrap();
        let dom2 = IsolationDomainId::try_private(2).unwrap();
        let b = alloc.alloc_fresh_vram(&prof, dom1, ByteSize(512)).unwrap();
        let t_prod = s_prod.record_event_ticket();
        let mut cs = CompletionSet::new();
        cs.insert_ticket(t_prod);
        alloc.free_async(b, cs, true);

        // Stream handoff to dom2 on `s_cons` mints epoch=1 zeroize ticket on `s_cons`, then caller immediately returns lease without launching work!
        let lease = alloc
            .alloc_stream_ordered(&mut s_cons, dom2, ByteSize(512), &tracker)
            .unwrap()
            .unwrap();
        alloc.return_lease_to_pool(lease, false);

        // Mark `t_prod` complete while `s_cons` zeroize ticket is STILL PENDING: host MUST NOT reclaim!
        tracker.advance_completed(t_prod);
        let rep_early = alloc.poll_host_reclaim(&tracker);
        assert_eq!(rep_early.reclaimed_count, 0);
        assert_eq!(rep_early.still_in_flight, 1);

        // Now advance `s_cons` past epoch 1 -> zeroize ticket is completed -> host safely reclaims!
        let t_after_zero: SubmissionTicket = s_cons.record_event_ticket();
        tracker.advance_completed(t_after_zero);
        let rep_done = alloc.poll_host_reclaim(&tracker);
        assert_eq!(rep_done.reclaimed_count, 1);
        assert_eq!(alloc.active_bytes(), ByteSize(0));
    }
}
