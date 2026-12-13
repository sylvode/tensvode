//! `tensvode-backend-memory` — `RetireQueue`, immediate zeroize-ticket insertion into
//! `CompletionSet` prior to handing out `QueueBoundLease`, and host-polled physical reclamation.

use tensvode_backend_buffer::ManagedBuffer;
use tensvode_backend_event::{
    CompletionSet, CompletionStatus, EventTracker, SubmissionTicket, TicketIssuer, TimelineId,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, IsolationDomainId};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    pub reclaimed_count: usize,
    pub reclaimed_bytes: usize,
    pub still_in_flight: usize,
    pub quarantined_count: usize,
}

#[derive(Debug)]
struct RetiredEntry {
    buffer: ManagedBuffer,
    after: CompletionSet,
    needs_zeroize: bool,
    zeroize_submitted: bool,
}

/// Queue-scoped lease returned by stream-ordered handoff.
/// Can ONLY be used on `bound_timeline` after its recorded device waits and zeroize fence.
#[derive(Debug)]
pub struct QueueBoundLease {
    bound_timeline: TimelineId,
    buffer: ManagedBuffer,
    active_completion: CompletionSet,
}

impl QueueBoundLease {
    #[must_use]
    pub const fn bound_timeline(&self) -> TimelineId {
        self.bound_timeline
    }

    #[must_use]
    pub const fn buffer(&self) -> &ManagedBuffer {
        &self.buffer
    }

    #[must_use]
    pub fn buffer_mut(&mut self) -> &mut ManagedBuffer {
        &mut self.buffer
    }

    pub fn record_queue_use(&mut self, ticket: SubmissionTicket) -> CoreResult<()> {
        if ticket.timeline() != self.bound_timeline {
            return Err(CoreError::InvalidLayout(
                "QueueBoundLease used on a timeline different from its bound queue without explicit wait",
            ));
        }
        self.active_completion.insert_ticket(ticket);
        Ok(())
    }

    /// Explicitly transfers this lease to `next_timeline` by recording a device-side wait first.
    pub fn transfer_to_queue(
        &mut self,
        next_timeline: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<()> {
        tracker.enqueue_device_wait(next_timeline, &self.active_completion)?;
        self.bound_timeline = next_timeline;
        Ok(())
    }

    #[must_use]
    pub fn into_retired_parts(self) -> (ManagedBuffer, CompletionSet) {
        (self.buffer, self.active_completion)
    }
}

/// Deferred reclamation pool implementing both Stream-Ordered Handoff and Host-Polled Reclaim.
#[derive(Debug, Default)]
pub struct DeferredMemoryPool {
    retired: Vec<RetiredEntry>,
    free_ready: Vec<ManagedBuffer>,
    quarantined: Vec<AllocationId>,
    in_flight_bytes: usize,
    free_bytes: usize,
}

impl DeferredMemoryPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn retire(&mut self, buffer: ManagedBuffer, after: CompletionSet, needs_zeroize: bool) {
        self.in_flight_bytes = self.in_flight_bytes.saturating_add(buffer.byte_len().0);
        self.retired.push(RetiredEntry {
            buffer,
            after,
            needs_zeroize,
            zeroize_submitted: false,
        });
    }

    /// Stream-Ordered Handoff:
    /// 1. Verifies same device & generation, no active host/graph borrows.
    /// 2. Records device wait on `target_queue` for all unfinished prior accesses.
    /// 3. If cross-domain (`buffer.domain()!= new_domain` or `needs_zeroize`), issues async zeroize
    ///    on `target_queue` AND IMMEDIATELY inserts `zeroize_ticket` into `active_completion` BEFORE
    ///    returning `QueueBoundLease` (preventing premature host reclaim if caller drops lease early!).
    pub fn try_stream_handoff(
        &mut self,
        target_queue: TimelineId,
        new_domain: IsolationDomainId,
        min_bytes: ByteSize,
        tracker: &dyn EventTracker,
        zeroize_issuer: &mut TicketIssuer,
    ) -> CoreResult<Option<QueueBoundLease>> {
        let candidate_idx = self.retired.iter().position(|entry| {
            entry.buffer.device() == target_queue.device
                && entry.buffer.generation() == target_queue.generation
                && entry.buffer.byte_len() >= min_bytes
                && !entry.buffer.has_active_host_or_graph_borrows()
        });
        let Some(idx) = candidate_idx else {
            return Ok(None);
        };
        let mut entry = self.retired.swap_remove(idx);
        self.in_flight_bytes = self
            .in_flight_bytes
            .saturating_sub(entry.buffer.byte_len().0);

        if let Err(err) = tracker.enqueue_device_wait(target_queue, &entry.after) {
            self.quarantined.push(entry.buffer.id());
            return Err(err);
        }

        let mut active_completion = entry.after;
        let cross_domain = entry.buffer.domain() != new_domain || entry.needs_zeroize;
        if cross_domain {
            entry.buffer.zeroize_host_bytes();
            let zeroize_ticket = zeroize_issuer.issue_next();
            if zeroize_ticket.timeline() != target_queue {
                self.quarantined.push(entry.buffer.id());
                return Err(CoreError::DeviceFault {
                    device: target_queue.device,
                    reason: "zeroize ticket issuer timeline mismatch",
                });
            }
            // CRITICAL invariant: merge zeroize ticket BEFORE returning lease!
            active_completion.insert_ticket(zeroize_ticket);
            entry.buffer.set_domain(new_domain);
        }

        Ok(Some(QueueBoundLease {
            bound_timeline: target_queue,
            buffer: entry.buffer,
            active_completion,
        }))
    }

    /// Host-Polled Physical Reclaim:
    /// Only reclaims when ALL timelines in `after` (including any zeroize tickets) have completed
    /// AND host/graph borrows are zero.
    pub fn poll_reclaim(
        &mut self,
        tracker: &dyn EventTracker,
        mut zeroize_enqueue: Option<&mut TicketIssuer>,
    ) -> ReclaimReport {
        let mut reclaimed_count = 0_usize;
        let mut reclaimed_bytes = 0_usize;
        let mut quarantined_now = 0_usize;
        let mut remaining = Vec::with_capacity(self.retired.len());

        for mut entry in self.retired.drain(..) {
            if entry.buffer.has_active_host_or_graph_borrows() {
                remaining.push(entry);
                continue;
            }
            match tracker.poll(&entry.after) {
                Ok(CompletionStatus::Completed) => {
                    if entry.needs_zeroize && !entry.zeroize_submitted {
                        if let Some(issuer) = zeroize_enqueue.as_deref_mut() {
                            entry.buffer.zeroize_host_bytes();
                            let zt = issuer.issue_next();
                            entry.after.insert_ticket(zt);
                            entry.zeroize_submitted = true;
                            remaining.push(entry);
                            continue;
                        }
                        // Host synchronous fallback when no async queue issuer provided
                        entry.buffer.zeroize_host_bytes();
                        entry.needs_zeroize = false;
                    }
                    let sz = entry.buffer.byte_len().0;
                    self.in_flight_bytes = self.in_flight_bytes.saturating_sub(sz);
                    self.free_bytes = self.free_bytes.saturating_add(sz);
                    reclaimed_count += 1;
                    reclaimed_bytes += sz;
                    self.free_ready.push(entry.buffer);
                }
                Ok(CompletionStatus::Pending) => {
                    remaining.push(entry);
                }
                Err(_) => {
                    let sz = entry.buffer.byte_len().0;
                    self.in_flight_bytes = self.in_flight_bytes.saturating_sub(sz);
                    self.quarantined.push(entry.buffer.id());
                    quarantined_now += 1;
                }
            }
        }
        self.retired = remaining;
        ReclaimReport {
            reclaimed_count,
            reclaimed_bytes,
            still_in_flight: self.retired.len(),
            quarantined_count: quarantined_now,
        }
    }

    #[must_use]
    pub fn take_host_reclaimed(&mut self, domain: IsolationDomainId) -> Option<ManagedBuffer> {
        let mut buf = self.free_ready.pop()?;
        self.free_bytes = self.free_bytes.saturating_sub(buf.byte_len().0);
        buf.set_domain(domain);
        Some(buf)
    }

    #[must_use]
    pub const fn in_flight_bytes(&self) -> usize {
        self.in_flight_bytes
    }

    #[must_use]
    pub const fn free_bytes(&self) -> usize {
        self.free_bytes
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;
    use tensvode_backend_event::ControllableEventTracker;
    use tensvode_core_types::DeviceId;

    #[test]
    fn multi_queue_out_of_order_and_aborted_zeroize_lease_never_prematurely_reclaim() {
        let tracker = ControllableEventTracker::new();
        let dev = DeviceId(0);
        let q_a = TimelineId {
            device: dev,
            generation: 1,
            queue: 0,
        };
        let q_b = TimelineId {
            device: dev,
            generation: 1,
            queue: 1,
        };
        let mut issuer_a = TicketIssuer::new(q_a);
        let mut issuer_b = TicketIssuer::new(q_b);

        let t_a1 = issuer_a.issue_next(); // A:1
        let t_b1 = issuer_b.issue_next(); // B:1
        let t_b2 = issuer_b.issue_next(); // B:2

        let dom1 = IsolationDomainId::private_tenant(NonZeroU64::new(1).unwrap());
        let dom2 = IsolationDomainId::private_tenant(NonZeroU64::new(2).unwrap());
        let buf = ManagedBuffer::allocate_zeroed(AllocationId(42), dev, 1, dom1, ByteSize(64));

        let mut cs = CompletionSet::new();
        cs.insert_ticket(t_a1);
        cs.insert_ticket(t_b2);

        let mut pool = DeferredMemoryPool::new();
        pool.retire(buf, cs, true);

        // Multi-timeline fence check: A:1 complete, B:1 complete (< B:2) -> MUST NOT reclaim!
        tracker.advance_completed(t_a1);
        tracker.advance_completed(t_b1);
        assert_eq!(pool.poll_reclaim(&tracker, None).reclaimed_count, 0);

        // Now handoff on Q_B to Tenant 2 (enqueues wait on A:1,B:2 + zeroize B:3), then caller ABORTS early!
        let lease = pool
            .try_stream_handoff(q_b, dom2, ByteSize(64), &tracker, &mut issuer_b)
            .unwrap()
            .unwrap();
        let (aborted_buf, active_cs) = lease.into_retired_parts();
        pool.retire(aborted_buf, active_cs, false);

        // B:2 completes, BUT zeroize ticket B:3 has NOT completed yet -> MUST STILL NOT host-reclaim!
        tracker.advance_completed(t_b2);
        assert_eq!(pool.poll_reclaim(&tracker, None).reclaimed_count, 0);

        // Once B:3 (the zeroize kernel) finishes on GPU, host physical reclaim succeeds!
        let fake_b3_probe = CompletionSet::new();
        let _ = fake_b3_probe;
        // Advance B to epoch 3
        let mut mirror_b = TicketIssuer::new(q_b);
        let _ = mirror_b.issue_next();
        let _ = mirror_b.issue_next();
        let t_b3 = mirror_b.issue_next();
        tracker.advance_completed(t_b3);
        let rep = pool.poll_reclaim(&tracker, None);
        assert_eq!(rep.reclaimed_count, 1);
    }
}
