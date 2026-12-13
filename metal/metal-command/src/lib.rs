//! `tensvode-metal-command` — `MTLCommandQueue`, command buffer pool, encoder lease issuance,
//! and `MTLSharedEvent` multi-timeline dependency tracking.

use tensvode_backend_event::{
    CompletionSet, EventTracker, SubmissionTicket, TicketIssuer, TimelineId,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::AllocationId;
use tensvode_metal_device::MetalDeviceProfile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalQueueRole {
    PrimaryCompute = 0,
    AuxiliaryBlitOrPrefetch = 1,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedDispatchRecord {
    pub pso_entry: &'static str,
    pub threadgroups: (u32, u32, u32),
    pub threads_per_threadgroup: (u32, u32, u32),
    pub threadgroup_memory_bytes: usize,
    pub bound_allocations: Vec<AllocationId>,
}

#[derive(Debug)]
pub struct MetalCommandStream {
    timeline: TimelineId,
    issuer: TicketIssuer,
    max_threadgroup_memory: usize,
    staged_dispatches: Vec<EncodedDispatchRecord>,
    committed_buffers: u64,
}

impl MetalCommandStream {
    #[must_use]
    pub fn new(profile: &MetalDeviceProfile, queue_index: u16) -> Self {
        let timeline = TimelineId {
            device: profile.descriptor.id,
            generation: profile.descriptor.generation,
            queue: queue_index,
        };
        Self {
            timeline,
            issuer: TicketIssuer::new(timeline),
            max_threadgroup_memory: profile.max_threadgroup_memory_bytes,
            staged_dispatches: Vec::new(),
            committed_buffers: 0,
        }
    }

    #[must_use]
    pub const fn timeline(&self) -> TimelineId {
        self.timeline
    }

    #[must_use]
    pub const fn committed_command_buffers(&self) -> u64 {
        self.committed_buffers
    }

    /// Inserts an `MTLSharedEvent` GPU-side wait (`encodeWaitForEvent:value:`) if `self.timeline` does not already dominate `deps`.
    pub fn encode_wait_on_shared_event(
        &self,
        deps: &CompletionSet,
        tracker: &dyn EventTracker,
    ) -> CoreResult<bool> {
        if deps.is_empty() || tracker.queue_dominates(self.timeline, deps) {
            return Ok(false);
        }
        tracker.enqueue_device_wait(self.timeline, deps)?;
        Ok(true)
    }

    /// Validates threadgroup dimensions & shared-memory budget before recording a compute dispatch into the active command buffer.
    pub fn encode_compute_dispatch(&mut self, rec: EncodedDispatchRecord) -> CoreResult<()> {
        if rec.threadgroups.0 == 0
            || rec.threadgroups.1 == 0
            || rec.threadgroups.2 == 0
            || rec.threads_per_threadgroup.0 == 0
        {
            return Err(CoreError::InvalidLayout(
                "Metal compute dispatch requires non-zero grid and threadgroup dimensions",
            ));
        }
        let threads_total = (rec.threads_per_threadgroup.0 as usize)
            .saturating_mul(rec.threads_per_threadgroup.1 as usize)
            .saturating_mul(rec.threads_per_threadgroup.2 as usize);
        if threads_total > 1024 {
            return Err(CoreError::Config(
                "Metal threads_per_threadgroup exceeds Apple GPU 1024-thread architectural limit",
            ));
        }
        if rec.threadgroup_memory_bytes > self.max_threadgroup_memory {
            return Err(CoreError::ResourceExhausted(
                "Metal dispatch threadgroup_memory_bytes exceeds device limit",
            ));
        }
        self.staged_dispatches.push(rec);
        Ok(())
    }

    /// Commits the current command buffer (`[cmdBuf commit]`) and signals the monotonic `MTLSharedEvent` ticket.
    pub fn commit_command_buffer(&mut self) -> SubmissionTicket {
        self.staged_dispatches.clear();
        self.committed_buffers += 1;
        self.issuer.issue_next()
    }

    /// Commits and returns both the `SubmissionTicket` and the deduplicated set of all `AllocationId`s bound by dispatches.
    pub fn commit_with_retained_allocations(&mut self) -> (SubmissionTicket, Vec<AllocationId>) {
        let mut retained = Vec::new();
        for d in self.staged_dispatches.drain(..) {
            for aid in d.bound_allocations {
                if !retained.contains(&aid) {
                    retained.push(aid);
                }
            }
        }
        self.committed_buffers += 1;
        (self.issuer.issue_next(), retained)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::ControllableEventTracker;
    use tensvode_metal_device::AppleGpuFamily;

    #[test]
    fn validates_threadgroup_limits_waits_on_shared_events_and_tracks_allocations() {
        let prof =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M3, 16, "24C101");
        let tracker = ControllableEventTracker::new();
        let mut q0 = MetalCommandStream::new(&prof, 0);
        let q1 = MetalCommandStream::new(&prof, 1);

        q0.encode_compute_dispatch(EncodedDispatchRecord {
            pso_entry: "tv_msl_gemm_f16_acc_f32",
            threadgroups: (4, 4, 1),
            threads_per_threadgroup: (128, 1, 1),
            threadgroup_memory_bytes: 16 * 1024,
            bound_allocations: vec![AllocationId(10), AllocationId(20), AllocationId(10)],
        })
        .unwrap();
        let (t0, retained) = q0.commit_with_retained_allocations();
        assert_eq!(retained, vec![AllocationId(10), AllocationId(20)]);

        let mut deps = CompletionSet::new();
        deps.insert_ticket(t0);
        assert!(q1.encode_wait_on_shared_event(&deps, &tracker).unwrap());
        // Second wait on same ticket is elided because `q1` now dominates `deps`!
        assert!(!q1.encode_wait_on_shared_event(&deps, &tracker).unwrap());
    }
}
