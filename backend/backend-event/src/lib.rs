//! `tensvode-backend-event` — Multi-timeline tickets, deduplicated `CompletionSet`, and controllable
//! `EventTracker` preventing cross-queue numeric epoch conflation.

use std::collections::HashMap;
use std::sync::Mutex;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimelineId {
    pub device: DeviceId,
    pub generation: u32,
    pub queue: u16,
}

/// Monotonic ticket strictly scoped to a single `TimelineId`.
/// Fields are private so callers can only obtain tickets via `TicketIssuer` upon hardware enqueue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmissionTicket {
    timeline: TimelineId,
    epoch: u64,
}

impl SubmissionTicket {
    #[must_use]
    pub const fn timeline(self) -> TimelineId {
        self.timeline
    }

    #[must_use]
    pub const fn epoch(self) -> u64 {
        self.epoch
    }
}

/// Authorized queue encoder ticket minting capability.
#[derive(Debug)]
pub struct TicketIssuer {
    timeline: TimelineId,
    next_epoch: u64,
}

impl TicketIssuer {
    #[must_use]
    pub const fn new(timeline: TimelineId) -> Self {
        Self {
            timeline,
            next_epoch: 1,
        }
    }

    pub fn issue_next(&mut self) -> SubmissionTicket {
        let ep = self.next_epoch;
        self.next_epoch = self.next_epoch.saturating_add(1);
        SubmissionTicket {
            timeline: self.timeline,
            epoch: ep,
        }
    }
}

/// Multi-timeline join condition keeping the maximum required epoch per distinct `TimelineId`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompletionSet {
    requirements: Vec<(TimelineId, u64)>,
}

impl CompletionSet {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            requirements: Vec::new(),
        }
    }

    pub fn insert_ticket(&mut self, ticket: SubmissionTicket) {
        for &mut (tl, ref mut ep) in &mut self.requirements {
            if tl == ticket.timeline {
                if ticket.epoch > *ep {
                    *ep = ticket.epoch;
                }
                return;
            }
        }
        self.requirements.push((ticket.timeline, ticket.epoch));
    }

    pub fn merge_from(&mut self, other: &Self) {
        for &(tl, ep) in &other.requirements {
            self.insert_ticket(SubmissionTicket {
                timeline: tl,
                epoch: ep,
            });
        }
    }

    #[must_use]
    pub fn entries(&self) -> &[(TimelineId, u64)] {
        &self.requirements
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requirements.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionStatus {
    Pending,
    Completed,
}

pub trait EventTracker: Send + Sync {
    fn poll(&self, required: &CompletionSet) -> CoreResult<CompletionStatus>;
    fn enqueue_device_wait(&self, target: TimelineId, required: &CompletionSet) -> CoreResult<()>;
    /// Checks whether `target` already dominates all requirements on its own timeline and via recorded waits.
    fn queue_dominates(&self, target: TimelineId, required: &CompletionSet) -> bool;
}

/// Deterministic controllable multi-timeline tracker used for CPU execution and fault tests.
#[derive(Debug, Default)]
pub struct ControllableEventTracker {
    state: Mutex<TrackerState>,
}

#[derive(Debug, Default)]
struct TrackerState {
    completed_epochs: HashMap<TimelineId, u64>,
    recorded_waits: HashMap<TimelineId, CompletionSet>,
    faulted_generations: Vec<(DeviceId, u32)>,
}

impl ControllableEventTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn advance_completed(&self, ticket: SubmissionTicket) {
        if let Ok(mut guard) = self.state.lock() {
            let entry = guard.completed_epochs.entry(ticket.timeline).or_insert(0);
            if ticket.epoch > *entry {
                *entry = ticket.epoch;
            }
        }
    }

    pub fn inject_generation_fault(&self, device: DeviceId, generation: u32) {
        if let Ok(mut guard) = self.state.lock() {
            guard.faulted_generations.push((device, generation));
        }
    }
}

impl EventTracker for ControllableEventTracker {
    fn poll(&self, required: &CompletionSet) -> CoreResult<CompletionStatus> {
        let guard = self.state.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "event tracker mutex poisoned",
        })?;
        for &(tl, req_ep) in required.entries() {
            if guard
                .faulted_generations
                .contains(&(tl.device, tl.generation))
            {
                return Err(CoreError::DeviceFault {
                    device: tl.device,
                    reason: "device generation marked faulted",
                });
            }
            let done = guard.completed_epochs.get(&tl).copied().unwrap_or(0);
            if done < req_ep {
                return Ok(CompletionStatus::Pending);
            }
        }
        Ok(CompletionStatus::Completed)
    }

    fn enqueue_device_wait(&self, target: TimelineId, required: &CompletionSet) -> CoreResult<()> {
        let mut guard = self.state.lock().map_err(|_| CoreError::DeviceFault {
            device: target.device,
            reason: "event tracker mutex poisoned",
        })?;
        if guard
            .faulted_generations
            .contains(&(target.device, target.generation))
        {
            return Err(CoreError::DeviceFault {
                device: target.device,
                reason: "target timeline generation faulted",
            });
        }
        for &(tl, _) in required.entries() {
            if tl.device != target.device || tl.generation != target.generation {
                return Err(CoreError::DeviceFault {
                    device: target.device,
                    reason: "cross-device or stale-generation stream wait forbidden",
                });
            }
        }
        guard
            .recorded_waits
            .entry(target)
            .or_default()
            .merge_from(required);
        Ok(())
    }

    fn queue_dominates(&self, target: TimelineId, required: &CompletionSet) -> bool {
        let Ok(guard) = self.state.lock() else {
            return false;
        };
        let waited = guard.recorded_waits.get(&target);
        for &(tl, req_ep) in required.entries() {
            if tl == target {
                continue;
            }
            let done = guard.completed_epochs.get(&tl).copied().unwrap_or(0);
            if done >= req_ep {
                continue;
            }
            let covered_by_wait = waited.is_some_and(|cs| {
                cs.entries()
                    .iter()
                    .any(|&(wtl, wep)| wtl == tl && wep >= req_ep)
            });
            if !covered_by_wait {
                return false;
            }
        }
        true
    }
}
