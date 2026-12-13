//! `tensvode-cuda-stream` — Independent Compute, H2D, and D2H timeline management and
//! hardware `cudaEvent`-style cross-stream dependency orchestration.

use tensvode_backend_event::{
    CompletionSet, EventTracker, SubmissionTicket, TicketIssuer, TimelineId,
};
use tensvode_core_error::CoreResult;
use tensvode_cuda_device::CudaDeviceProfile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaStreamRole {
    Compute = 0,
    TransferH2D = 1,
    TransferD2H = 2,
}

#[derive(Debug)]
pub struct CudaStreamHandle {
    pub role: CudaStreamRole,
    timeline: TimelineId,
    issuer: TicketIssuer,
}

impl CudaStreamHandle {
    #[must_use]
    pub fn new(profile: &CudaDeviceProfile, role: CudaStreamRole) -> Self {
        let timeline = TimelineId {
            device: profile.descriptor.id,
            generation: profile.descriptor.generation,
            queue: role as u16,
        };
        Self {
            role,
            timeline,
            issuer: TicketIssuer::new(timeline),
        }
    }

    #[must_use]
    pub const fn timeline(&self) -> TimelineId {
        self.timeline
    }

    pub fn record_event_ticket(&mut self) -> SubmissionTicket {
        self.issuer.issue_next()
    }

    pub fn issuer_mut(&mut self) -> &mut TicketIssuer {
        &mut self.issuer
    }

    /// Inserts `cudaStreamWaitEvent(self, ticket)` if `self.timeline` does not already dominate `required`.
    pub fn wait_on_tickets(
        &self,
        required: &CompletionSet,
        tracker: &dyn EventTracker,
    ) -> CoreResult<bool> {
        if required.is_empty() || tracker.queue_dominates(self.timeline, required) {
            return Ok(false);
        }
        tracker.enqueue_device_wait(self.timeline, required)?;
        Ok(true)
    }
}

/// Tri-stream device context separating primary compute from asynchronous H2D weight/prompt upload and D2H KV persistence.
#[derive(Debug)]
pub struct CudaTriStreamPool {
    pub compute: CudaStreamHandle,
    pub h2d: CudaStreamHandle,
    pub d2h: CudaStreamHandle,
}

impl CudaTriStreamPool {
    #[must_use]
    pub fn new(profile: &CudaDeviceProfile) -> Self {
        Self {
            compute: CudaStreamHandle::new(profile, CudaStreamRole::Compute),
            h2d: CudaStreamHandle::new(profile, CudaStreamRole::TransferH2D),
            d2h: CudaStreamHandle::new(profile, CudaStreamRole::TransferD2H),
        }
    }

    /// Records an H2D completion event and immediately inserts a GPU-side wait onto the Compute stream (zero host stall).
    pub fn handoff_h2d_to_compute(
        &mut self,
        tracker: &dyn EventTracker,
    ) -> CoreResult<SubmissionTicket> {
        let t = self.h2d.record_event_ticket();
        let mut cs = CompletionSet::new();
        cs.insert_ticket(t);
        let _ = self.compute.wait_on_tickets(&cs, tracker)?;
        Ok(t)
    }

    /// Ensures the D2H persistence stream waits on `compute_producer_ticket` before copying KV pages to host RAM.
    pub fn fence_d2h_after_compute(
        &self,
        compute_producer_ticket: SubmissionTicket,
        tracker: &dyn EventTracker,
    ) -> CoreResult<bool> {
        let mut cs = CompletionSet::new();
        cs.insert_ticket(compute_producer_ticket);
        self.d2h.wait_on_tickets(&cs, tracker)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::ControllableEventTracker;
    use tensvode_core_types::DeviceId;
    use tensvode_cuda_device::SmVersion;

    #[test]
    fn tri_stream_pool_chains_h2d_compute_and_d2h_without_host_blocking() {
        let prof = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 40);
        let tracker = ControllableEventTracker::new();
        let mut streams = CudaTriStreamPool::new(&prof);

        let h2d_ticket = streams.handoff_h2d_to_compute(&tracker).unwrap();
        let mut cs_h2d = CompletionSet::new();
        cs_h2d.insert_ticket(h2d_ticket);
        assert!(tracker.queue_dominates(streams.compute.timeline(), &cs_h2d));
        assert!(!tracker.queue_dominates(streams.d2h.timeline(), &cs_h2d));

        let comp_ticket = streams.compute.record_event_ticket();
        assert!(
            streams
                .fence_d2h_after_compute(comp_ticket, &tracker)
                .unwrap()
        );
        let mut cs_comp = CompletionSet::new();
        cs_comp.insert_ticket(comp_ticket);
        assert!(tracker.queue_dominates(streams.d2h.timeline(), &cs_comp));
    }
}
