//! `tensvode-metal-memory` — Unified-memory `AllocationId`-deduplicated budget ledger,
//! `recommendedMaxWorkingSetSize` enforcement, and iOS 4-stage memory-pressure backoff deducting
//! ledger bytes strictly after zeroization fence completion.

use std::collections::BTreeMap;
use tensvode_backend_event::{CompletionSet, EventTracker};
use tensvode_backend_memory::{DeferredMemoryPool, ReclaimReport};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize};
use tensvode_metal_buffer::MetalBuffer;

/// Four-level progressive iOS / unified-memory pressure backoff action:
/// `Shrink batch size -> Pause admission and evict zero-lease pages -> Cancel low-priority in-flight sequences -> Full background drain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum UnifiedMemoryPressureStage {
    Normal = 0,
    Stage1ShrinkBatchSize = 1,
    Stage2PauseAdmissionAndEvictZeroLeasePages = 2,
    Stage3CancelLowPriorityInFlightSequences = 3,
    Stage4BackgroundFullDrain = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedMemoryActionDirective {
    pub stage: UnifiedMemoryPressureStage,
    pub max_batch_cap: usize,
    pub allow_new_admissions: bool,
    pub evict_zero_lease_cache: bool,
    pub cancel_low_priority_sequences: bool,
    pub drain_all_queues: bool,
}

#[derive(Debug)]
pub struct MetalHeapPool {
    pool: DeferredMemoryPool,
    working_set_budget: ByteSize,
    live_allocations: BTreeMap<AllocationId, ByteSize>,
    pending_zeroize_deductions: Vec<(AllocationId, ByteSize, CompletionSet)>,
    entered_background: bool,
}

impl Default for MetalHeapPool {
    fn default() -> Self {
        Self::with_budget(ByteSize(12 * 1024 * 1024 * 1024))
    }
}

impl MetalHeapPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_budget(working_set_budget: ByteSize) -> Self {
        Self {
            pool: DeferredMemoryPool::new(),
            working_set_budget,
            live_allocations: BTreeMap::new(),
            pending_zeroize_deductions: Vec::new(),
            entered_background: false,
        }
    }

    /// Registers a physical allocation by `AllocationId`; aliased tensor views sharing the same `AllocationId`
    /// are deduplicated so unified memory is never double-counted.
    pub fn register_allocation(&mut self, id: AllocationId, size: ByteSize) -> CoreResult<bool> {
        if self.live_allocations.contains_key(&id) {
            return Ok(false);
        }
        let next_total =
            self.accounted_bytes()
                .checked_add(size)
                .ok_or(CoreError::ResourceExhausted(
                    "Metal working-set byte counter overflow",
                ))?;
        if next_total > self.working_set_budget {
            return Err(CoreError::ResourceExhausted(
                "allocation exceeds Metal recommendedMaxWorkingSetSize budget",
            ));
        }
        self.live_allocations.insert(id, size);
        Ok(true)
    }

    #[must_use]
    pub fn accounted_bytes(&self) -> ByteSize {
        let live: usize = self.live_allocations.values().map(|b| b.0).sum();
        let retiring: usize = self
            .pending_zeroize_deductions
            .iter()
            .map(|(_, b, _)| b.0)
            .sum();
        ByteSize(live.saturating_add(retiring))
    }

    pub fn set_app_in_background(&mut self, in_background: bool) {
        self.entered_background = in_background;
    }

    /// Evaluates the 4-stage iOS / Apple Silicon memory-pressure policy from current ledger utilization & OS warning flag.
    #[must_use]
    pub fn evaluate_pressure_directive(
        &self,
        default_max_batch: usize,
        os_memory_warning_level: u8,
    ) -> UnifiedMemoryActionDirective {
        if self.entered_background || os_memory_warning_level >= 4 {
            return UnifiedMemoryActionDirective {
                stage: UnifiedMemoryPressureStage::Stage4BackgroundFullDrain,
                max_batch_cap: 0,
                allow_new_admissions: false,
                evict_zero_lease_cache: true,
                cancel_low_priority_sequences: true,
                drain_all_queues: true,
            };
        }
        let used = self.accounted_bytes().0;
        let budget = self.working_set_budget.0.max(1);
        let pct = (used.saturating_mul(100)) / budget;

        let stage = if os_memory_warning_level == 3 || pct >= 92 {
            UnifiedMemoryPressureStage::Stage3CancelLowPriorityInFlightSequences
        } else if os_memory_warning_level == 2 || pct >= 82 {
            UnifiedMemoryPressureStage::Stage2PauseAdmissionAndEvictZeroLeasePages
        } else if os_memory_warning_level == 1 || pct >= 70 {
            UnifiedMemoryPressureStage::Stage1ShrinkBatchSize
        } else {
            UnifiedMemoryPressureStage::Normal
        };

        match stage {
            UnifiedMemoryPressureStage::Normal => UnifiedMemoryActionDirective {
                stage,
                max_batch_cap: default_max_batch.max(1),
                allow_new_admissions: true,
                evict_zero_lease_cache: false,
                cancel_low_priority_sequences: false,
                drain_all_queues: false,
            },
            UnifiedMemoryPressureStage::Stage1ShrinkBatchSize => UnifiedMemoryActionDirective {
                stage,
                max_batch_cap: (default_max_batch / 2).max(1),
                allow_new_admissions: true,
                evict_zero_lease_cache: false,
                cancel_low_priority_sequences: false,
                drain_all_queues: false,
            },
            UnifiedMemoryPressureStage::Stage2PauseAdmissionAndEvictZeroLeasePages => {
                UnifiedMemoryActionDirective {
                    stage,
                    max_batch_cap: 1,
                    allow_new_admissions: false,
                    evict_zero_lease_cache: true,
                    cancel_low_priority_sequences: false,
                    drain_all_queues: false,
                }
            }
            UnifiedMemoryPressureStage::Stage3CancelLowPriorityInFlightSequences => {
                UnifiedMemoryActionDirective {
                    stage,
                    max_batch_cap: 1,
                    allow_new_admissions: false,
                    evict_zero_lease_cache: true,
                    cancel_low_priority_sequences: true,
                    drain_all_queues: false,
                }
            }
            UnifiedMemoryPressureStage::Stage4BackgroundFullDrain => UnifiedMemoryActionDirective {
                stage,
                max_batch_cap: 0,
                allow_new_admissions: false,
                evict_zero_lease_cache: true,
                cancel_low_priority_sequences: true,
                drain_all_queues: true,
            },
        }
    }

    /// Moves `buf` out of active `live_allocations` into `RetireQueue`, holding its bytes in `pending_zeroize_deductions`
    /// so the shared memory ledger is NEVER prematurely deducted before zeroization completes on device.
    pub fn retire_buffer(&mut self, buf: MetalBuffer, after: CompletionSet, zeroize: bool) {
        let id = buf.inner.id();
        let sz = self
            .live_allocations
            .remove(&id)
            .unwrap_or_else(|| buf.inner.byte_len());
        self.pending_zeroize_deductions
            .push((id, sz, after.clone()));
        self.pool.retire(buf.inner, after, zeroize);
    }

    pub fn poll_reclaim(&mut self, tracker: &dyn EventTracker) -> ReclaimReport {
        let rep = self.pool.poll_reclaim(tracker, None);
        self.pending_zeroize_deductions.retain(|(_, _, req)| {
            !matches!(
                tracker.poll(req),
                Ok(tensvode_backend_event::CompletionStatus::Completed)
            )
        });
        rep
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer, TimelineId};
    use tensvode_core_types::{DeviceId, IsolationDomainId};
    use tensvode_metal_buffer::MetalStorageMode;
    use tensvode_metal_device::{AppleGpuFamily, MetalDeviceProfile};

    #[test]
    fn deduplicates_allocation_id_enforces_4stage_backoff_and_defers_ledger_deduction() {
        let prof =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M3, 1, "24C101");
        let mut pool = MetalHeapPool::with_budget(ByteSize(1000));

        assert!(
            pool.register_allocation(AllocationId(1), ByteSize(750))
                .unwrap()
        );
        // Duplicate view registration of AllocationId(1) must NOT double-count!
        assert!(
            !pool
                .register_allocation(AllocationId(1), ByteSize(750))
                .unwrap()
        );
        assert_eq!(pool.accounted_bytes(), ByteSize(750));

        // 75% utilization -> Stage 1 shrink batch
        let d1 = pool.evaluate_pressure_directive(16, 0);
        assert_eq!(d1.stage, UnifiedMemoryPressureStage::Stage1ShrinkBatchSize);
        assert_eq!(d1.max_batch_cap, 8);

        let tracker = ControllableEventTracker::new();
        let tl = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 0,
        };
        let mut issuer = TicketIssuer::new(tl);
        let t_zero = issuer.issue_next();
        let mut cs = CompletionSet::new();
        cs.insert_ticket(t_zero);

        let buf = MetalBuffer::allocate(
            &prof,
            AllocationId(1),
            IsolationDomainId::authorized_public(),
            ByteSize(750),
            MetalStorageMode::SharedUnified,
        );
        pool.retire_buffer(buf, cs, true);

        // Before `t_zero` completes, ledger MUST still account 750 bytes!
        let _ = pool.poll_reclaim(&tracker);
        assert_eq!(pool.accounted_bytes(), ByteSize(750));

        // After `t_zero` completes, ledger drops cleanly to 0!
        tracker.advance_completed(t_zero);
        let _ = pool.poll_reclaim(&tracker);
        assert_eq!(pool.accounted_bytes(), ByteSize(0));
    }
}
