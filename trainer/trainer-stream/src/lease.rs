//! Generation-fenced weight slot state machine (`SlotState`), `WeightLease`, `V06` stale-callback
//! timeline guard, same-version shared loop-core weight reuse without cross-pass activation
//! aliasing, and cancellable speculative expert prefetch (`D12`, `§7.2–§7.3`, `V06`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use tensvode_backend_event::{
    CompletionSet, CompletionStatus, EventTracker, SubmissionTicket, TimelineId,
};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_trainer_store::PinnedPageHandle;

/// Strict lifecycle state of a device streaming weight slot (`§7.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotState {
    Free,
    Loading,
    Ready,
    InUse,
    Retiring,
}

/// Active lease binding a device weight slot to a single `(run_id, step, param_version,
/// device_epoch, slot_generation)` tuple (`§7.2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightLease {
    pub run_id: String,
    pub step: u64,
    pub param_version: u64,
    pub device_epoch: u32,
    pub timeline: TimelineId,
    pub slot_index: usize,
    pub slot_generation: u64,
    pub byte_range: (u64, u64),
    pub resident_key: Option<String>,
    pub speculative_expert: Option<u32>,
    pub pinned_source_page: Option<PinnedPageHandle>,
    pub ready_events: CompletionSet,
    pub retire_events: CompletionSet,
}

/// Outcome of delivering an asynchronous completion/release callback to a weight slot (`V06`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaseReleaseOutcome {
    /// Matching `(device_epoch, slot_generation)` and all `retire_events` completed -> `SlotState::Free`.
    Released,
    /// Matching lease is `Retiring`, but one or more `retire_events` are still `Pending`.
    AwaitingRetireEvents,
    /// Delayed/stale callback for an old `(device_epoch, slot_generation)` was ignored without
    /// disturbing the active slot or new lease (`V06`)!
    IgnoredStaleCallback {
        current_device_epoch: u32,
        current_slot_generation: u64,
        callback_device_epoch: u32,
        callback_slot_generation: u64,
    },
}

#[derive(Clone, Debug)]
struct ManagedWeightSlot {
    slot_index: usize,
    state: SlotState,
    slot_generation: u64,
    lease: Option<WeightLease>,
}

/// Distinct per-pass / per-visit activation slot key guaranteeing shared loop-core weight reuse
/// NEVER aliases or overwrites distinct-pass activations (`§7.3` bullet 3).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PassActivationKey {
    pub graph_node: String,
    pub microbatch: usize,
    pub pass: usize,
    pub visit: usize,
}

#[derive(Clone, Debug, Default)]
pub struct PassActivationGuard {
    key_to_buffer_id: BTreeMap<PassActivationKey, u64>,
    used_buffer_ids: BTreeSet<u64>,
}

impl PassActivationGuard {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds a distinct activation storage buffer ID to `(graph_node, microbatch, pass, visit)`.
    /// Rejects any attempt to reuse the same `activation_buffer_id` across two different passes or
    /// visits (`§7.3`).
    pub fn bind_distinct_pass_activation(
        &mut self,
        key: PassActivationKey,
        activation_buffer_id: u64,
    ) -> CoreResult<()> {
        if let Some(&existing) = self.key_to_buffer_id.get(&key) {
            if existing != activation_buffer_id {
                return Err(CoreError::InvalidLayout(
                    "conflicting activation_buffer_id rebound for identical PassActivationKey",
                ));
            }
            return Ok(());
        }
        if !self.used_buffer_ids.insert(activation_buffer_id) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                "",
                Some(key.graph_node),
                Some(format!("pass={} visit={}", key.pass, key.visit)),
                "distinct activation buffer per (microbatch, pass, visit)",
                format!("aliased activation_buffer_id={activation_buffer_id}"),
                "reuse shared loop-core weights across passes, never distinct-pass activation buffers",
            )));
        }
        self.key_to_buffer_id.insert(key, activation_buffer_id);
        Ok(())
    }
}

/// Manages `1..=N` device weight slots across `Resident`, `StreamSync`, and `StreamAsync` modes (`D12`).
#[derive(Clone, Debug)]
pub struct WeightSlotManager {
    run_id: String,
    device_epoch: u32,
    slot_capacity_bytes: u64,
    slots: Vec<ManagedWeightSlot>,
    stale_callbacks_ignored: u64,
    loop_core_reuses: u64,
    cancelled_speculative_prefetches: u64,
}

impl WeightSlotManager {
    pub fn new(
        run_id: impl Into<String>,
        num_slots: usize,
        slot_capacity_bytes: u64,
        initial_device_epoch: u32,
    ) -> CoreResult<Self> {
        if num_slots == 0 || slot_capacity_bytes == 0 {
            return Err(CoreError::Config(
                "WeightSlotManager requires num_slots >= 1 and slot_capacity_bytes > 0",
            ));
        }
        let mut slots = Vec::with_capacity(num_slots);
        for idx in 0..num_slots {
            slots.push(ManagedWeightSlot {
                slot_index: idx,
                state: SlotState::Free,
                slot_generation: 0,
                lease: None,
            });
        }
        Ok(Self {
            run_id: run_id.into(),
            device_epoch: initial_device_epoch,
            slot_capacity_bytes,
            slots,
            stale_callbacks_ignored: 0,
            loop_core_reuses: 0,
            cancelled_speculative_prefetches: 0,
        })
    }

    #[must_use]
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    #[must_use]
    pub const fn device_epoch(&self) -> u32 {
        self.device_epoch
    }

    #[must_use]
    pub const fn stale_callbacks_ignored(&self) -> u64 {
        self.stale_callbacks_ignored
    }

    #[must_use]
    pub const fn loop_core_reuses(&self) -> u64 {
        self.loop_core_reuses
    }

    #[must_use]
    pub const fn cancelled_speculative_prefetches(&self) -> u64 {
        self.cancelled_speculative_prefetches
    }

    pub fn slot_state(&self, slot_index: usize) -> CoreResult<SlotState> {
        self.slots
            .get(slot_index)
            .map(|s| s.state)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))
    }

    pub fn active_lease(&self, slot_index: usize) -> CoreResult<Option<&WeightLease>> {
        self.slots
            .get(slot_index)
            .map(|s| s.lease.as_ref())
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))
    }

    /// Advances the device epoch (e.g. after context reset / recovery), resetting all slots to
    /// `Free` on the new epoch while bumping `slot_generation` so ANY late callback from the prior
    /// device epoch is deterministically rejected (`V06`).
    pub fn switch_device_epoch(&mut self, next_device_epoch: u32) -> CoreResult<()> {
        if next_device_epoch <= self.device_epoch {
            return Err(CoreError::Config(
                "switch_device_epoch requires strictly increasing device_epoch",
            ));
        }
        self.device_epoch = next_device_epoch;
        for slot in &mut self.slots {
            slot.state = SlotState::Free;
            slot.lease = None;
            slot.slot_generation = slot
                .slot_generation
                .checked_add(1)
                .ok_or(CoreError::ResourceExhausted("slot_generation u64 overflow"))?;
        }
        Ok(())
    }

    /// Checks if a resident shared loop-core weight group (`resident_key`) is ALREADY present in
    /// any slot at the exact same `(param_version, device_epoch)` (`Ready` or `Retiring`) and
    /// revives it to `Ready` without redundant H2D DMA (`§7.3` bullet 3).
    pub fn try_reuse_resident_loop_core(
        &mut self,
        resident_key: &str,
        step: u64,
        param_version: u64,
    ) -> Option<WeightLease> {
        for slot in &mut self.slots {
            if matches!(slot.state, SlotState::Ready | SlotState::Retiring)
                && let Some(ref mut lease) = slot.lease
                && lease.resident_key.as_deref() == Some(resident_key)
                && lease.param_version == param_version
                && lease.device_epoch == self.device_epoch
                && lease.speculative_expert.is_none()
            {
                lease.step = step;
                slot.state = SlotState::Ready;
                self.loop_core_reuses = self.loop_core_reuses.saturating_add(1);
                return Some(lease.clone());
            }
        }
        None
    }

    pub fn first_free_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .find(|s| s.state == SlotState::Free)
            .map(|s| s.slot_index)
    }

    /// Transitions a `Free` slot into `Loading`, minting a new generation-fenced [`WeightLease`].
    #[allow(clippy::too_many_arguments)]
    pub fn begin_load(
        &mut self,
        slot_index: usize,
        step: u64,
        param_version: u64,
        timeline: TimelineId,
        byte_range: (u64, u64),
        resident_key: Option<String>,
        speculative_expert: Option<u32>,
        pinned_source_page: Option<PinnedPageHandle>,
        h2d_ticket: SubmissionTicket,
    ) -> CoreResult<WeightLease> {
        if timeline.generation != self.device_epoch {
            return Err(CoreError::DeviceFault {
                device: timeline.device,
                reason: "H2D timeline generation does not match WeightSlotManager device_epoch",
            });
        }
        let byte_len = byte_range
            .1
            .checked_sub(byte_range.0)
            .ok_or(CoreError::InvalidLayout("WeightLease inverted byte_range"))?;
        if byte_len == 0 || byte_len > self.slot_capacity_bytes {
            return Err(CoreError::ResourceExhausted(
                "WeightLease byte_range zero or exceeds slot_capacity_bytes",
            ));
        }

        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))?;
        if slot.state != SlotState::Free {
            return Err(CoreError::ResourceExhausted(
                "cannot begin_load on non-Free weight slot",
            ));
        }

        slot.slot_generation = slot
            .slot_generation
            .checked_add(1)
            .ok_or(CoreError::ResourceExhausted("slot_generation u64 overflow"))?;
        let mut ready_events = CompletionSet::new();
        ready_events.insert_ticket(h2d_ticket);

        let lease = WeightLease {
            run_id: self.run_id.clone(),
            step,
            param_version,
            device_epoch: self.device_epoch,
            timeline,
            slot_index,
            slot_generation: slot.slot_generation,
            byte_range,
            resident_key,
            speculative_expert,
            pinned_source_page,
            ready_events,
            retire_events: CompletionSet::new(),
        };
        slot.state = SlotState::Loading;
        slot.lease = Some(lease.clone());
        Ok(lease)
    }

    /// Transitions `Loading -> Ready` once H2D upload is enqueued/completed (`§7.3`).
    pub fn mark_ready(&mut self, slot_index: usize, expected_gen: u64) -> CoreResult<WeightLease> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))?;
        if slot.slot_generation != expected_gen || slot.state != SlotState::Loading {
            return Err(CoreError::InvalidLayout(
                "mark_ready requires matching slot_generation in SlotState::Loading",
            ));
        }
        slot.state = SlotState::Ready;
        slot.lease
            .clone()
            .ok_or(CoreError::InvalidLayout("missing lease in Ready slot"))
    }

    /// Transitions `Ready -> InUse` ONLY after verifying that `compute_timeline` dominates all
    /// `ready_events` via [`EventTracker::queue_dominates`] (`§7.2`: "只有已满足依赖的队列能消费").
    pub fn acquire_in_use_for_compute(
        &mut self,
        slot_index: usize,
        expected_gen: u64,
        expected_param_version: u64,
        compute_timeline: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<WeightLease> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))?;
        if slot.slot_generation != expected_gen || slot.state != SlotState::Ready {
            return Err(CoreError::InvalidLayout(
                "acquire_in_use_for_compute requires SlotState::Ready and matching generation",
            ));
        }
        let lease = slot
            .lease
            .as_ref()
            .ok_or(CoreError::InvalidLayout("missing lease in Ready slot"))?;
        if lease.param_version != expected_param_version || lease.device_epoch != self.device_epoch
        {
            return Err(CoreError::InvalidLayout(
                "WeightLease param_version or device_epoch mismatch on compute consume",
            ));
        }
        if compute_timeline.generation != self.device_epoch {
            return Err(CoreError::DeviceFault {
                device: compute_timeline.device,
                reason: "compute_timeline generation mismatch with WeightSlotManager",
            });
        }
        if !tracker.queue_dominates(compute_timeline, &lease.ready_events) {
            return Err(CoreError::WouldDeadlock(
                "compute queue has not waited on WeightLease ready_events",
            ));
        }
        slot.state = SlotState::InUse;
        Ok(lease.clone())
    }

    /// Keeps an `InUse` slot in `Ready` state when the immediately following visit reuses the
    /// exact same `(param_version, resident_key)` weights, while still recording `use_ticket` in
    /// `retire_events` so eventual retirement waits for all consumers (`§7.3` bullet 3).
    pub fn keep_ready_for_reused_visit(
        &mut self,
        slot_index: usize,
        expected_gen: u64,
        use_ticket: SubmissionTicket,
    ) -> CoreResult<()> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))?;
        if slot.slot_generation != expected_gen || slot.state != SlotState::InUse {
            return Err(CoreError::InvalidLayout(
                "keep_ready_for_reused_visit requires matching generation in SlotState::InUse",
            ));
        }
        if let Some(ref mut lease) = slot.lease {
            lease.retire_events.insert_ticket(use_ticket);
        }
        slot.state = SlotState::Ready;
        Ok(())
    }

    /// Transitions `InUse -> Retiring`, attaching the compute queue's `last_use_ticket` so the
    /// slot cannot be freed until compute finishes reading the weights (`§7.3`).
    pub fn begin_retire(
        &mut self,
        slot_index: usize,
        expected_gen: u64,
        last_use_ticket: Option<SubmissionTicket>,
    ) -> CoreResult<()> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))?;
        if slot.slot_generation != expected_gen
            || !matches!(
                slot.state,
                SlotState::InUse | SlotState::Ready | SlotState::Loading
            )
        {
            return Err(CoreError::InvalidLayout(
                "begin_retire requires matching slot_generation in active slot",
            ));
        }
        if let Some(ref mut lease) = slot.lease {
            let ready_copy = lease.ready_events.clone();
            lease.retire_events.merge_from(&ready_copy);
            if let Some(t) = last_use_ticket {
                lease.retire_events.insert_ticket(t);
            }
        }
        slot.state = SlotState::Retiring;
        Ok(())
    }

    /// Reconciles cancellable speculative expert prefetches against the actual Top-k expert IDs:
    /// - **NEVER alters `actual_topk`** (returns exact `actual_topk.to_vec()`).
    /// - Cancels any `Loading`/`Ready` speculative slot whose `expert_id` is NOT in `actual_topk`,
    ///   moving it to `Retiring` (and immediately `Free` if its H2D event already completed).
    pub fn reconcile_actual_topk_routing(
        &mut self,
        actual_topk: &[u32],
        tracker: &dyn EventTracker,
    ) -> CoreResult<Vec<u32>> {
        let keep: BTreeSet<u32> = actual_topk.iter().copied().collect();
        let mut to_cancel = Vec::new();
        for slot in &self.slots {
            if matches!(slot.state, SlotState::Loading | SlotState::Ready)
                && let Some(ref lease) = slot.lease
                && let Some(exp_id) = lease.speculative_expert
                && !keep.contains(&exp_id)
            {
                to_cancel.push((slot.slot_index, slot.slot_generation, lease.device_epoch));
            }
        }
        for (idx, generation, epoch) in to_cancel {
            self.cancelled_speculative_prefetches =
                self.cancelled_speculative_prefetches.saturating_add(1);
            self.begin_retire(idx, generation, None)?;
            let _ = self.try_release_with_callback(idx, epoch, generation, tracker)?;
        }
        Ok(actual_topk.to_vec())
    }

    /// **`V06` Timeline Guard**: Processes an async completion callback for `(slot_index,
    /// callback_device_epoch, callback_slot_generation)`.
    ///
    /// If the slot was reused (`slot_generation` changed) or `device_epoch` switched, this method
    /// returns [`LeaseReleaseOutcome::IgnoredStaleCallback`] and **NEVER releases the new lease**!
    pub fn try_release_with_callback(
        &mut self,
        slot_index: usize,
        callback_device_epoch: u32,
        callback_slot_generation: u64,
        tracker: &dyn EventTracker,
    ) -> CoreResult<LeaseReleaseOutcome> {
        let slot = self
            .slots
            .get_mut(slot_index)
            .ok_or(CoreError::InvalidLayout("slot_index out of bounds"))?;

        let cur_epoch = self.device_epoch;
        let cur_gen = slot.slot_generation;
        let lease_epoch = slot.lease.as_ref().map_or(cur_epoch, |l| l.device_epoch);

        if callback_device_epoch != cur_epoch
            || callback_device_epoch != lease_epoch
            || callback_slot_generation != cur_gen
        {
            self.stale_callbacks_ignored = self.stale_callbacks_ignored.saturating_add(1);
            return Ok(LeaseReleaseOutcome::IgnoredStaleCallback {
                current_device_epoch: cur_epoch,
                current_slot_generation: cur_gen,
                callback_device_epoch,
                callback_slot_generation,
            });
        }

        if slot.state != SlotState::Retiring {
            // Do not prematurely release Loading/Ready/InUse leases even on matching generation!
            return Ok(LeaseReleaseOutcome::AwaitingRetireEvents);
        }

        if let Some(ref lease) = slot.lease
            && !lease.retire_events.is_empty()
            && tracker.poll(&lease.retire_events)? != CompletionStatus::Completed
        {
            return Ok(LeaseReleaseOutcome::AwaitingRetireEvents);
        }

        slot.state = SlotState::Free;
        slot.lease = None;
        Ok(LeaseReleaseOutcome::Released)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer};
    use tensvode_core_types::DeviceId;

    #[test]
    fn v06_stale_callback_across_slot_reuse_and_device_epoch_never_releases_new_lease() {
        let tracker = ControllableEventTracker::new();
        let tl_ep1_h2d = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 1,
        };
        let tl_ep1_comp = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 0,
        };
        let mut h2d_issuer_ep1 = TicketIssuer::new(tl_ep1_h2d);
        let mut comp_issuer_ep1 = TicketIssuer::new(tl_ep1_comp);

        let mut mgr = WeightSlotManager::new("run-v06", 2, 4_096, 1).unwrap();

        // 1. Upload into slot 0 on (device_epoch=1, slot_generation=1)
        let t_up1 = h2d_issuer_ep1.issue_next();
        let l1 = mgr
            .begin_load(0, 1, 10, tl_ep1_h2d, (0, 1_024), None, None, None, t_up1)
            .unwrap();
        assert_eq!(l1.slot_generation, 1);
        mgr.mark_ready(0, 1).unwrap();

        // Compute queue cannot consume before waiting on ready_events!
        assert!(
            mgr.acquire_in_use_for_compute(0, 1, 10, tl_ep1_comp, &tracker)
                .is_err()
        );
        tracker
            .enqueue_device_wait(tl_ep1_comp, &l1.ready_events)
            .unwrap();
        mgr.acquire_in_use_for_compute(0, 1, 10, tl_ep1_comp, &tracker)
            .unwrap();
        let t_comp1 = comp_issuer_ep1.issue_next();
        mgr.begin_retire(0, 1, Some(t_comp1)).unwrap();

        // Complete upload, delay callback, switch device_epoch 1 -> 2 and reuse slot 0!
        tracker.advance_completed(t_up1);
        mgr.switch_device_epoch(2).unwrap();

        let tl_ep2_h2d = TimelineId {
            device: DeviceId(0),
            generation: 2,
            queue: 1,
        };
        let mut h2d_issuer_ep2 = TicketIssuer::new(tl_ep2_h2d);
        let t_up2 = h2d_issuer_ep2.issue_next();
        let l2 = mgr
            .begin_load(0, 2, 10, tl_ep2_h2d, (0, 2_048), None, None, None, t_up2)
            .unwrap();
        mgr.mark_ready(0, l2.slot_generation).unwrap();

        // Late callback arrives from old (device_epoch=1, slot_generation=1) -> MUST BE IGNORED!
        let outcome = mgr.try_release_with_callback(0, 1, 1, &tracker).unwrap();
        assert!(matches!(
            outcome,
            LeaseReleaseOutcome::IgnoredStaleCallback { .. }
        ));
        // New lease in slot 0 MUST still be Ready and intact!
        assert_eq!(mgr.slot_state(0).unwrap(), SlotState::Ready);
        assert_eq!(mgr.active_lease(0).unwrap(), Some(&l2));
        assert_eq!(mgr.stale_callbacks_ignored(), 1);
    }

    #[test]
    fn d12_loop_core_reuse_forbids_activation_aliasing_and_speculative_prefetch_preserves_topk() {
        let tracker = ControllableEventTracker::new();
        let tl = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 0,
        };
        let mut issuer = TicketIssuer::new(tl);
        let mut mgr = WeightSlotManager::new("run-loop", 2, 4_096, 1).unwrap();

        // Pass 1 loads shared loop-core weight group
        let t1 = issuer.issue_next();
        tracker.advance_completed(t1);
        let l1 = mgr
            .begin_load(
                0,
                1,
                5,
                tl,
                (0, 1_024),
                Some("inkling.loop_blk.6".into()),
                None,
                None,
                t1,
            )
            .unwrap();
        mgr.mark_ready(0, l1.slot_generation).unwrap();
        mgr.acquire_in_use_for_compute(0, l1.slot_generation, 5, tl, &tracker)
            .unwrap();
        mgr.begin_retire(0, l1.slot_generation, None).unwrap();

        // Pass 2 reuses same-version loop-core weights directly from slot 0 without H2D reload!
        let reused = mgr
            .try_reuse_resident_loop_core("inkling.loop_blk.6", 1, 5)
            .unwrap();
        assert_eq!(reused.slot_index, 0);
        assert_eq!(mgr.loop_core_reuses(), 1);
        // Different param_version (6 != 5) MUST NOT reuse stale weights!
        assert!(
            mgr.try_reuse_resident_loop_core("inkling.loop_blk.6", 2, 6)
                .is_none()
        );

        // Activation guard forbids aliasing pass 0 and pass 1 activations to same buffer!
        let mut act_guard = PassActivationGuard::new();
        act_guard
            .bind_distinct_pass_activation(
                PassActivationKey {
                    graph_node: "loop_blk.6".into(),
                    microbatch: 0,
                    pass: 0,
                    visit: 6,
                },
                100,
            )
            .unwrap();
        assert!(
            act_guard
                .bind_distinct_pass_activation(
                    PassActivationKey {
                        graph_node: "loop_blk.6".into(),
                        microbatch: 0,
                        pass: 1,
                        visit: 18,
                    },
                    100, // illegal reuse of pass-0 activation buffer!
                )
                .is_err()
        );

        // Speculative expert prefetch for expert 7 cancelled when actual Top-k is [2, 5]!
        let t_spec = issuer.issue_next();
        tracker.advance_completed(t_spec);
        mgr.begin_load(1, 1, 5, tl, (0, 512), None, Some(7), None, t_spec)
            .unwrap();
        let actual = mgr
            .reconcile_actual_topk_routing(&[2, 5], &tracker)
            .unwrap();
        assert_eq!(actual, vec![2, 5]);
        assert_eq!(mgr.cancelled_speculative_prefetches(), 1);
        assert_eq!(mgr.slot_state(1).unwrap(), SlotState::Free);
    }
}
