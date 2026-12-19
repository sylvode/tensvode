//! `tensvode-cuda-graph` — Captured graph execution instance with `Open -> Draining -> Invalidated`
//! launch-lease state machine and per-allocation `CompletionSet` merging.

pub mod address_lease;
pub mod ds41_graph_coverage;
pub mod multi_gpu_contract;

pub use address_lease::{KvAddressGeneration, TwoPhaseKvLeaseManager};
pub use ds41_graph_coverage::{
    Ds41GraphCoverageReceipt, GraphCaptureTier, LayerCaptureBoundary, classify_ds41_graph_coverage,
};
pub use multi_gpu_contract::{
    MultiGpuContractReport, MultiGpuVerificationVerdict, ParallelismTopologyKind,
    RankExecutionReceipt, verify_multi_gpu_contract,
};

use std::sync::Mutex;
pub use tensvode_backend_event::{CompletionSet, SubmissionTicket, TicketIssuer, TimelineId};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, DeviceId};
use tensvode_cuda_device::DynamicCudaDriver;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphState {
    Open,
    Draining,
    Invalidated,
    Faulted,
}

#[derive(Debug)]
struct GraphInner {
    state: GraphState,
    in_flight_launches: usize,
    pinned_allocations: Vec<AllocationId>,
    accumulated_tickets: CompletionSet,
}

/// Manages a captured hardware graph and its `GraphPinnedSet` lifetime safety.
#[derive(Debug)]
pub struct CapturedGraphInstance {
    device: DeviceId,
    inner: Mutex<GraphInner>,
}

pub struct GraphLaunchPermit<'a> {
    graph: &'a CapturedGraphInstance,
    ticket_registered: bool,
}

impl CapturedGraphInstance {
    #[must_use]
    pub fn new(device: DeviceId, pinned_allocations: Vec<AllocationId>) -> Self {
        Self {
            device,
            inner: Mutex::new(GraphInner {
                state: GraphState::Open,
                in_flight_launches: 0,
                pinned_allocations,
                accumulated_tickets: CompletionSet::new(),
            }),
        }
    }

    /// Step 1 of launch: atomically checks `Open` and increments `in_flight_launches`.
    pub fn acquire_launch_permit(&self) -> CoreResult<GraphLaunchPermit<'_>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: self.device,
            reason: "graph mutex poisoned",
        })?;
        if guard.state != GraphState::Open {
            return Err(CoreError::InvalidLayout(
                "cannot launch graph after invalidation started",
            ));
        }
        guard.in_flight_launches += 1;
        Ok(GraphLaunchPermit {
            graph: self,
            ticket_registered: false,
        })
    }

    /// Convenience single-step launch using a queue `TicketIssuer`.
    /// Launches a real `CUgraphExec` via `DynamicCudaDriver::launch_graph_exec` strictly inside
    /// the `Open` launch permit critical section, registering the returned `SubmissionTicket`.
    pub fn launch_hardware_graph(
        &self,
        driver: &DynamicCudaDriver,
        raw_graph_exec: usize,
        raw_stream: usize,
        issuer: &mut TicketIssuer,
    ) -> CoreResult<SubmissionTicket> {
        let permit = self.acquire_launch_permit()?;
        driver.launch_graph_exec(raw_graph_exec, raw_stream)?;
        let ticket = issuer.issue_next();
        permit.complete_with_ticket(ticket)?;
        Ok(ticket)
    }

    pub fn launch_with_issuer(&self, issuer: &mut TicketIssuer) -> CoreResult<SubmissionTicket> {
        let permit = self.acquire_launch_permit()?;
        let ticket = issuer.issue_next();
        permit.complete_with_ticket(ticket)?;
        Ok(ticket)
    }

    /// Closes new launches; once all `in_flight_launches` register their tickets, transitions to
    /// `Invalidated` and returns `(pinned_allocations, required_completion_set)` to merge into each
    /// allocation's individual retirement `CompletionSet`.
    pub fn try_invalidate_and_drain(
        &self,
    ) -> CoreResult<Option<(Vec<AllocationId>, CompletionSet)>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: self.device,
            reason: "graph mutex poisoned",
        })?;
        match guard.state {
            GraphState::Faulted => Err(CoreError::DeviceFault {
                device: self.device,
                reason: "graph faulted due to unregistered in-flight launch",
            }),
            GraphState::Open | GraphState::Draining => {
                guard.state = GraphState::Draining;
                if guard.in_flight_launches > 0 {
                    return Ok(None);
                }
                guard.state = GraphState::Invalidated;
                Ok(Some((
                    guard.pinned_allocations.clone(),
                    guard.accumulated_tickets.clone(),
                )))
            }
            GraphState::Invalidated => Ok(Some((
                guard.pinned_allocations.clone(),
                guard.accumulated_tickets.clone(),
            ))),
        }
    }

    #[must_use]
    pub fn state(&self) -> GraphState {
        self.inner.lock().map_or(GraphState::Faulted, |g| g.state)
    }

    /// Realtime barge-in / KV-growth invalidation hook (Spec §4.3): transitions `Open -> Draining`
    /// or `Invalidated` so no stale `CUgraphExec` can execute against rolled-back or reallocated KV pages.
    /// Returns `true` if invalidation completed immediately (`in_flight_launches == 0`).
    pub fn invalidate_for_realtime_truncate(&self) -> CoreResult<bool> {
        Ok(self.try_invalidate_and_drain()?.is_some())
    }
}

impl GraphLaunchPermit<'_> {
    pub fn complete_with_ticket(mut self, ticket: SubmissionTicket) -> CoreResult<()> {
        let mut guard = self
            .graph
            .inner
            .lock()
            .map_err(|_| CoreError::DeviceFault {
                device: self.graph.device,
                reason: "graph mutex poisoned",
            })?;
        guard.accumulated_tickets.insert_ticket(ticket);
        guard.in_flight_launches = guard.in_flight_launches.saturating_sub(1);
        self.ticket_registered = true;
        Ok(())
    }

    pub fn abort_before_driver_submit(mut self) {
        if let Ok(mut guard) = self.graph.inner.lock() {
            guard.in_flight_launches = guard.in_flight_launches.saturating_sub(1);
        }
        self.ticket_registered = true;
    }
}

impl Drop for GraphLaunchPermit<'_> {
    fn drop(&mut self) {
        if !self.ticket_registered {
            if let Ok(mut guard) = self.graph.inner.lock() {
                guard.in_flight_launches = guard.in_flight_launches.saturating_sub(1);
                // If launch permit is dropped without registering a ticket or explicit pre-submit abort, quarantine!
                guard.state = GraphState::Faulted;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::TimelineId;

    #[test]
    fn graph_launch_permit_interleaved_with_invalidation_drains_safely() {
        let dev = DeviceId(0);
        let tl = TimelineId {
            device: dev,
            generation: 1,
            queue: 2,
        };
        let mut issuer = TicketIssuer::new(tl);
        let graph = CapturedGraphInstance::new(dev, vec![AllocationId(10), AllocationId(20)]);

        // Required interleaving: acquire launch permit -> invalidate -> register ticket -> drain!
        let permit = graph.acquire_launch_permit().unwrap();
        // Concurrent invalidation enters Draining and blocks new launches, but cannot finalize yet!
        assert_eq!(graph.try_invalidate_and_drain().unwrap(), None);
        assert_eq!(graph.state(), GraphState::Draining);
        assert!(graph.acquire_launch_permit().is_err());

        // In-flight permit finishes driver launch and registers ticket
        let t1 = issuer.issue_next();
        permit.complete_with_ticket(t1).unwrap();

        // Now drain succeeds and hands back both pinned allocations + ticket t1!
        let (pinned, cs) = graph.try_invalidate_and_drain().unwrap().unwrap();
        assert_eq!(graph.state(), GraphState::Invalidated);
        assert_eq!(pinned, vec![AllocationId(10), AllocationId(20)]);
        assert_eq!(cs.entries(), &[(tl, 1)]);
    }
}
