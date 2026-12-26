//! Unified `Resident / StreamSync / StreamAsync` schedule driver (`StreamStepExecutor`) running
//! from one identical [`NativeTrainPlan`] (`math_plan_digest`), with bounded queue backpressure,
//! fault/cancel/consumer-exit drain (`V06`), replay verification (`V07`), and `autodiff-checkpoint`
//! admission bridge (`D12`, `§7.2–§7.3`, `§13.3.5`).

use std::collections::BTreeMap;

use tensvode_autodiff_checkpoint::{CheckpointSegmentPlan, plan_activation_checkpoints};
use tensvode_backend_event::{EventTracker, SubmissionTicket, TimelineId};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_model_ir::{
    NativeTrainPlan, StreamExecutionMode, StreamPlan, VisitPhase, VisitPlanSpec,
};
use tensvode_trainer_store::{AdmissionActivationPlan, plan_checked_activation_checkpoints};

use crate::bucket::{FixedOffsetGradSlab, HostUnpackedGradSlab};
use crate::lease::{PassActivationGuard, PassActivationKey, WeightLease, WeightSlotManager};
use crate::receipt::{StreamStepReceipt, TimeIntervalNs, compute_interval_union_overlap};
use crate::replay::{ReplayRecord, VisitReplayEntry, verify_visit_replay_pair};

/// Computes checked byte length for `numel` elements of `dtype` inside a streaming weight slot.
pub fn checked_slot_element_bytes(numel: usize, dtype: DType) -> CoreResult<u64> {
    let n = u64::try_from(numel)
        .map_err(|_| CoreError::ResourceExhausted("slot numel u64 overflow"))?;
    n.checked_mul(dtype.element_bytes() as u64)
        .ok_or(CoreError::ResourceExhausted(
            "slot byte product overflowed u64",
        ))
}

/// Merges per-step sparse hit bitmaps across ranks via global logical OR (`§8.2` step 2).
pub fn merge_hit_bitmap_across_ranks_or(
    local_hits: &[bool],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<Vec<bool>> {
    if local_hits.is_empty() {
        return Ok(Vec::new());
    }
    let indicator: Vec<f32> = local_hits
        .iter()
        .map(|&b| if b { 1.0_f32 } else { 0.0_f32 })
        .collect();
    let summed = comm.all_reduce_sum_f32(&indicator)?;
    let finite = summed.iter().all(|v| v.is_finite() && *v >= 0.0);
    if comm.all_reduce_min_u32(u32::from(finite))? != 1 {
        return Err(CoreError::NumericalFault(
            "non-finite hit bitmap reduction across ranks",
        ));
    }
    Ok(summed.into_iter().map(|v| v > 0.0).collect())
}

/// Bridges `tensvode_autodiff_checkpoint::plan_activation_checkpoints` directly into
/// `tensvode_trainer_store::AdmissionActivationPlan`, verifying exact agreement (`V04`).
pub fn plan_stream_activation_checkpoints(
    num_layers: usize,
    bytes_per_layer_full: usize,
    bytes_per_boundary: usize,
    activation_budget_bytes: usize,
) -> CoreResult<(CheckpointSegmentPlan, AdmissionActivationPlan)> {
    let ckpt = plan_activation_checkpoints(
        num_layers,
        bytes_per_layer_full,
        bytes_per_boundary,
        activation_budget_bytes,
    )?;
    let adm = plan_checked_activation_checkpoints(
        num_layers,
        bytes_per_layer_full,
        bytes_per_boundary,
        activation_budget_bytes,
    )?;
    if ckpt.checkpointed_layer_mask != adm.checkpointed_layer_mask
        || (ckpt.estimated_peak_bytes as u64) != adm.estimated_peak_bytes
    {
        return Err(CoreError::InvalidLayout(
            "autodiff-checkpoint and trainer-store activation planners disagreed",
        ));
    }
    Ok((ckpt, adm))
}

/// Bounded H2D / D2H DMA transfer queue contract (`D12`, `V06`).
pub trait StreamTransferQueue {
    fn queue_capacity(&self) -> usize;
    fn in_flight_count(&self) -> usize;
    fn h2d_timeline(&self) -> TimelineId;
    fn d2h_timeline(&self) -> TimelineId;

    /// Submits an H2D weight upload into `slot_index`, returning `(ticket, byte_len, interval)`.
    /// Must return `Err(CoreError::ResourceExhausted(...))` when bounded queue capacity is full!
    fn submit_h2d_weight(
        &mut self,
        slot_index: usize,
        visit: &VisitPlanSpec,
        param_version: u64,
    ) -> CoreResult<(SubmissionTicket, u64, TimeIntervalNs)>;

    /// Submits a D2H gradient slab copy from `slab_index`, returning `(ticket, byte_len, interval)`.
    fn submit_d2h_grad(
        &mut self,
        slab_index: usize,
        elem_count: usize,
        param_version: u64,
    ) -> CoreResult<(SubmissionTicket, u64, TimeIntervalNs)>;

    /// Cancels not-yet-dispatched speculative/prefetch requests on fault or cancellation (`V06`).
    fn cancel_pending_prefetches(&mut self) -> usize;

    /// Drains all already-submitted hardware tickets in bounded time before returning from an
    /// error, cancel, or step completion (`§7.3` bullet 2, `V06`).
    fn drain_submitted(&mut self, tracker: &dyn EventTracker) -> CoreResult<usize>;
}

/// Result of executing one forward or recompute+backward visit on the compute timeline.
#[derive(Clone, Debug)]
pub struct VisitComputeOutcome {
    pub compute_ticket: SubmissionTicket,
    pub compute_interval: TimeIntervalNs,
    pub activation_buffer_id: u64,
    pub replay_entry: VisitReplayEntry,
    /// Sparse hit parameter gradients produced during `VisitPhase::RecomputeAndBackward`.
    pub backward_hit_grads: BTreeMap<ParamId, Vec<f32>>,
}

/// Compute engine trait injected into [`StreamStepExecutor`] (`§11`).
pub trait StreamVisitCompute {
    fn compute_timeline(&self) -> TimelineId;

    fn execute_visit(
        &mut self,
        visit: &VisitPlanSpec,
        lease: &WeightLease,
        param_version: u64,
    ) -> CoreResult<VisitComputeOutcome>;
}

/// Host gradient accumulator / consumer thread contract (`§7.3`, `V06`).
pub trait HostGradConsumer {
    fn is_consumer_alive(&self) -> bool;
    fn accumulate_host_slab(&mut self, slab: HostUnpackedGradSlab) -> CoreResult<()>;
}

/// Step execution output pairing the [`StreamStepReceipt`] with the verified [`ReplayRecord`].
#[derive(Clone, Debug)]
pub struct StreamStepExecutionOutcome {
    pub receipt: StreamStepReceipt,
    pub forward_replay: ReplayRecord,
}

#[derive(Clone, Debug)]
struct PrefetchedVisitHandle {
    visit_index: usize,
    slot_index: usize,
    slot_generation: u64,
}

/// Unified schedule executor driving `Resident`, `StreamSync` (1 slot), and `StreamAsync`
/// (>= 2 double-buffered slots) from one identical `NativeTrainPlan` (`D12`, `§7.2–§7.3`).
#[derive(Debug)]
pub struct StreamStepExecutor {
    pub run_id: String,
    pub slot_capacity_bytes: u64,
    pub device_epoch: u32,
}

impl StreamStepExecutor {
    pub fn new(
        run_id: impl Into<String>,
        slot_capacity_bytes: u64,
        device_epoch: u32,
    ) -> CoreResult<Self> {
        if slot_capacity_bytes == 0 {
            return Err(CoreError::Config(
                "StreamStepExecutor slot_capacity_bytes must be > 0",
            ));
        }
        Ok(Self {
            run_id: run_id.into(),
            slot_capacity_bytes,
            device_epoch,
        })
    }

    fn abort_and_drain<Q: StreamTransferQueue>(
        queue: &mut Q,
        tracker: &dyn EventTracker,
        primary_err: CoreError,
    ) -> CoreError {
        let _ = queue.cancel_pending_prefetches();
        let _ = queue.drain_submitted(tracker);
        primary_err
    }

    /// Executes all planned visits for one microbatch/step at locked `param_version`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_step<Q, C, H>(
        &self,
        step: u64,
        microbatch: usize,
        param_version: u64,
        input_cursor: u64,
        math_plan: &NativeTrainPlan,
        stream_plan: &StreamPlan,
        grad_slabs: &mut [FixedOffsetGradSlab],
        cancel_after_visit: Option<usize>,
        queue: &mut Q,
        compute: &mut C,
        host_consumer: &mut H,
        tracker: &dyn EventTracker,
    ) -> CoreResult<StreamStepExecutionOutcome>
    where
        Q: StreamTransferQueue,
        C: StreamVisitCompute,
        H: HostGradConsumer,
    {
        if math_plan.math_plan_digest.is_empty()
            || stream_plan.math_plan_digest != math_plan.math_plan_digest
        {
            return Err(CoreError::ArtifactVerify(
                "StreamPlan math_plan_digest does not match NativeTrainPlan",
            ));
        }
        stream_plan.queue_spec.validate(stream_plan.mode)?;
        if grad_slabs.is_empty() {
            return Err(CoreError::Config(
                "StreamStepExecutor requires at least one FixedOffsetGradSlab",
            ));
        }
        if queue.queue_capacity() == 0 {
            return Err(CoreError::Config(
                "StreamTransferQueue capacity must be >= 1",
            ));
        }

        let num_slots = match stream_plan.mode {
            StreamExecutionMode::Resident => stream_plan.visits.len().max(1),
            StreamExecutionMode::StreamSync => 1,
            StreamExecutionMode::StreamAsync => stream_plan.queue_spec.weight_slots,
        };
        let mut slot_mgr = WeightSlotManager::new(
            self.run_id.clone(),
            num_slots,
            self.slot_capacity_bytes,
            self.device_epoch,
        )?;
        let mut act_guard = PassActivationGuard::new();

        let mut compute_intervals = Vec::new();
        let mut transfer_intervals = Vec::new();
        let mut h2d_bytes = 0_u64;
        let mut d2h_bytes = 0_u64;
        let mut forward_visits = 0_usize;
        let mut recompute_backward_visits = 0_usize;
        let mut forward_entries_by_key: BTreeMap<(String, usize, usize), VisitReplayEntry> =
            BTreeMap::new();
        let mut forward_replay_vec = Vec::new();
        let mut slab_cursor = 0_usize;

        let visits = &stream_plan.visits;
        for (idx, v) in visits.iter().enumerate() {
            if v.visit_ordinal != idx {
                return Err(CoreError::InvalidLayout(
                    "StreamPlan visits must be ordered contiguously by visit_ordinal",
                ));
            }
        }

        // Helper closure staging one visit into a slot (reusing resident loop-core if eligible).
        let stage_visit = |v_idx: usize,
                           v_spec: &VisitPlanSpec,
                           mgr: &mut WeightSlotManager,
                           q: &mut Q,
                           xfer_ivs: &mut Vec<TimeIntervalNs>,
                           h2d_acc: &mut u64|
         -> CoreResult<PrefetchedVisitHandle> {
            let res_key = v_spec
                .physical_layer
                .map(|ly| format!("layer_{ly}_node_{}", v_spec.graph_node));
            if let Some(ref key) = res_key
                && let Some(reused) = mgr.try_reuse_resident_loop_core(key, step, param_version)
            {
                return Ok(PrefetchedVisitHandle {
                    visit_index: v_idx,
                    slot_index: reused.slot_index,
                    slot_generation: reused.slot_generation,
                });
            }
            let target_slot = match stream_plan.mode {
                StreamExecutionMode::Resident => v_idx % mgr.num_slots(),
                StreamExecutionMode::StreamSync => 0,
                StreamExecutionMode::StreamAsync => mgr.first_free_slot().ok_or(
                    CoreError::ResourceExhausted("no Free weight slot for async prefetch"),
                )?,
            };
            let (ticket, bytes, iv) = q.submit_h2d_weight(target_slot, v_spec, param_version)?;
            if stream_plan.mode != StreamExecutionMode::Resident {
                xfer_ivs.push(iv);
                *h2d_acc = h2d_acc
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceExhausted("h2d_bytes u64 overflow"))?;
            }
            let byte_len = bytes.max(4).min(self.slot_capacity_bytes);
            let lease = mgr.begin_load(
                target_slot,
                step,
                param_version,
                q.h2d_timeline(),
                (0, byte_len),
                res_key,
                None,
                None,
                ticket,
            )?;
            mgr.mark_ready(target_slot, lease.slot_generation)?;
            Ok(PrefetchedVisitHandle {
                visit_index: v_idx,
                slot_index: target_slot,
                slot_generation: lease.slot_generation,
            })
        };

        let mut prefetched_next: Option<PrefetchedVisitHandle> = None;

        for idx in 0..visits.len() {
            if let Some(cancel_at) = cancel_after_visit
                && idx >= cancel_at
            {
                return Err(Self::abort_and_drain(
                    queue,
                    tracker,
                    CoreError::Cancelled("StreamStepExecutor cancelled in flight"),
                ));
            }
            if !host_consumer.is_consumer_alive() {
                return Err(Self::abort_and_drain(
                    queue,
                    tracker,
                    CoreError::HandlePoisoned("host gradient consumer exited mid-step"),
                ));
            }

            // Acquire current visit slot (from async prefetch or synchronous load).
            let current_handle = match prefetched_next.take() {
                Some(h) if h.visit_index == idx => h,
                _ => match stage_visit(
                    idx,
                    &visits[idx],
                    &mut slot_mgr,
                    queue,
                    &mut transfer_intervals,
                    &mut h2d_bytes,
                ) {
                    Ok(h) => h,
                    Err(e) => return Err(Self::abort_and_drain(queue, tracker, e)),
                },
            };

            // In StreamAsync mode, overlap H2D prefetch of visit `idx + 1` into the alternate slot
            // BEFORE running compute on visit `idx` (`§7.3` double-buffering)!
            if stream_plan.mode == StreamExecutionMode::StreamAsync
                && stream_plan.queue_spec.prefetch_visits > 0
                && idx + 1 < visits.len()
                && slot_mgr.first_free_slot().is_some()
            {
                match stage_visit(
                    idx + 1,
                    &visits[idx + 1],
                    &mut slot_mgr,
                    queue,
                    &mut transfer_intervals,
                    &mut h2d_bytes,
                ) {
                    Ok(next_h) => prefetched_next = Some(next_h),
                    Err(e) => return Err(Self::abort_and_drain(queue, tracker, e)),
                }
            }

            let cur_visit = &visits[idx];
            let ready_events = match slot_mgr.active_lease(current_handle.slot_index) {
                Ok(Some(l)) => l.ready_events.clone(),
                _ => {
                    return Err(Self::abort_and_drain(
                        queue,
                        tracker,
                        CoreError::InvalidLayout("missing active lease before compute"),
                    ));
                }
            };
            if let Err(e) = tracker.enqueue_device_wait(compute.compute_timeline(), &ready_events) {
                return Err(Self::abort_and_drain(queue, tracker, e));
            }

            let lease = match slot_mgr.acquire_in_use_for_compute(
                current_handle.slot_index,
                current_handle.slot_generation,
                param_version,
                compute.compute_timeline(),
                tracker,
            ) {
                Ok(l) => l,
                Err(e) => return Err(Self::abort_and_drain(queue, tracker, e)),
            };

            let comp_out = match compute.execute_visit(cur_visit, &lease, param_version) {
                Ok(o) => o,
                Err(e) => return Err(Self::abort_and_drain(queue, tracker, e)),
            };
            compute_intervals.push(comp_out.compute_interval);

            match cur_visit.phase {
                VisitPhase::Forward => {
                    forward_visits += 1;
                    if let Err(e) = act_guard.bind_distinct_pass_activation(
                        PassActivationKey {
                            graph_node: cur_visit.graph_node.clone(),
                            microbatch,
                            pass: cur_visit.pass,
                            visit: cur_visit.visit,
                        },
                        comp_out.activation_buffer_id,
                    ) {
                        return Err(Self::abort_and_drain(queue, tracker, e));
                    }
                    forward_entries_by_key.insert(
                        (
                            cur_visit.graph_node.clone(),
                            cur_visit.pass,
                            cur_visit.visit,
                        ),
                        comp_out.replay_entry.clone(),
                    );
                    forward_replay_vec.push(comp_out.replay_entry);
                }
                VisitPhase::RecomputeAndBackward => {
                    recompute_backward_visits += 1;
                    let key = (
                        cur_visit.graph_node.clone(),
                        cur_visit.pass,
                        cur_visit.visit,
                    );
                    if let Some(fwd_entry) = forward_entries_by_key.get(&key) {
                        // Compare per-visit state/RNG/mask/Top-k/boundaries ignoring visit_ordinal offset!
                        let mut normalized_rec = comp_out.replay_entry.clone();
                        normalized_rec.visit_ordinal = fwd_entry.visit_ordinal;
                        if verify_visit_replay_pair(fwd_entry, &normalized_rec).is_err() {
                            return Err(Self::abort_and_drain(
                                queue,
                                tracker,
                                CoreError::NumericalFault(
                                    "recompute visit diverged from forward ReplayRecord",
                                ),
                            ));
                        }
                    }

                    // Pack produced backward gradients into independent FixedOffsetGradSlab -> D2H -> host!
                    if !host_consumer.is_consumer_alive() {
                        return Err(Self::abort_and_drain(
                            queue,
                            tracker,
                            CoreError::HandlePoisoned(
                                "host gradient consumer exited before D2H unpack",
                            ),
                        ));
                    }
                    let slab_idx = slab_cursor % grad_slabs.len();
                    slab_cursor += 1;
                    let slab = &mut grad_slabs[slab_idx];
                    if let Err(e) = slab.reserve(param_version).and_then(|()| {
                        slab.pack_sparse_slab(param_version, &comp_out.backward_hit_grads)
                    }) {
                        return Err(Self::abort_and_drain(queue, tracker, e));
                    }
                    let (d2h_ticket, copy_bytes, d2h_iv) =
                        match queue.submit_d2h_grad(slab_idx, slab.total_elems(), param_version) {
                            Ok(res) => res,
                            Err(e) => return Err(Self::abort_and_drain(queue, tracker, e)),
                        };
                    if stream_plan.mode != StreamExecutionMode::Resident {
                        transfer_intervals.push(d2h_iv);
                        d2h_bytes = d2h_bytes
                            .checked_add(copy_bytes)
                            .ok_or(CoreError::ResourceExhausted("d2h_bytes u64 overflow"))?;
                    }
                    if let Err(e) = slab.enqueue_d2h(d2h_ticket) {
                        return Err(Self::abort_and_drain(queue, tracker, e));
                    }
                    // Drain D2H ticket so host consumer reads only completed D2H memory (`V01`).
                    if let Err(e) = queue.drain_submitted(tracker) {
                        return Err(Self::abort_and_drain(queue, tracker, e));
                    }
                    let unpacked = match slab.read_to_host_after_d2h(tracker) {
                        Ok(u) => u,
                        Err(e) => return Err(Self::abort_and_drain(queue, tracker, e)),
                    };
                    if let Err(e) = host_consumer
                        .accumulate_host_slab(unpacked)
                        .and_then(|()| slab.mark_accumulated_and_release())
                    {
                        return Err(Self::abort_and_drain(queue, tracker, e));
                    }
                }
            }

            // Retire weight slot (Resident keeps weights resident until step exit; if `prefetched_next`
            // reused this exact slot & generation, keep it Ready for the next visit without H2D reload!).
            let held_by_next = prefetched_next.as_ref().is_some_and(|nh| {
                nh.slot_index == current_handle.slot_index
                    && nh.slot_generation == current_handle.slot_generation
            });
            if stream_plan.mode == StreamExecutionMode::Resident || held_by_next {
                if let Err(e) = slot_mgr.keep_ready_for_reused_visit(
                    current_handle.slot_index,
                    current_handle.slot_generation,
                    comp_out.compute_ticket,
                ) {
                    return Err(Self::abort_and_drain(queue, tracker, e));
                }
            } else {
                if let Err(e) = slot_mgr.begin_retire(
                    current_handle.slot_index,
                    current_handle.slot_generation,
                    Some(comp_out.compute_ticket),
                ) {
                    return Err(Self::abort_and_drain(queue, tracker, e));
                }
                let _ = queue.drain_submitted(tracker)?;
                let _ = slot_mgr.try_release_with_callback(
                    current_handle.slot_index,
                    self.device_epoch,
                    current_handle.slot_generation,
                    tracker,
                )?;
            }
        }

        let drained_tickets_on_exit = queue.drain_submitted(tracker)?;
        let (compute_union_ns, transfer_union_ns, overlap_intersection_ns, ratio) =
            compute_interval_union_overlap(&compute_intervals, &transfer_intervals)?;

        let forward_replay = ReplayRecord {
            run_id: self.run_id.clone(),
            step,
            microbatch,
            param_version,
            input_cursor,
            visits: forward_replay_vec,
        };

        let receipt = StreamStepReceipt {
            run_id: self.run_id.clone(),
            step,
            mode: stream_plan.mode,
            math_plan_digest: math_plan.math_plan_digest.clone(),
            stream_plan_digest: stream_plan.stream_plan_digest.clone(),
            param_version,
            visits_executed: visits.len(),
            forward_visits,
            recompute_backward_visits,
            h2d_bytes,
            d2h_bytes,
            loop_core_reuses: slot_mgr.loop_core_reuses(),
            cancelled_speculative_prefetches: slot_mgr.cancelled_speculative_prefetches(),
            stale_callbacks_ignored: slot_mgr.stale_callbacks_ignored(),
            compute_union_ns,
            transfer_union_ns,
            overlap_intersection_ns,
            compute_transfer_overlap_ratio: ratio,
            drained_tickets_on_exit,
            replay_verified: true,
        };

        Ok(StreamStepExecutionOutcome {
            receipt,
            forward_replay,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer};
    use tensvode_core_types::DeviceId;
    use tensvode_model_ir::{
        CostNormalizationSpec, MemoryBudgetLimitsMib, StreamQueueSpec,
        TV_NATIVE_TRAIN_PLAN_SCHEMA_V1, TV_STREAM_PLAN_SCHEMA_V1, TaskObjectiveWeights,
        TrainableScopeKind, TrainingStageId, UnifiedOptimizerSpec, sha256_hex,
    };

    use crate::replay::{compute_causal_mask_digest, compute_dropout_mask_digest};

    struct SimTransferQueue {
        cap: usize,
        pending: Vec<SubmissionTicket>,
        h2d_tl: TimelineId,
        d2h_tl: TimelineId,
        h2d_issuer: TicketIssuer,
        d2h_issuer: TicketIssuer,
        clock_ns: u64,
        cancelled: usize,
        drained_total: usize,
    }

    impl SimTransferQueue {
        fn new(cap: usize) -> Self {
            let h2d_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 1,
            };
            let d2h_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 2,
            };
            Self {
                cap,
                pending: Vec::new(),
                h2d_tl,
                d2h_tl,
                h2d_issuer: TicketIssuer::new(h2d_tl),
                d2h_issuer: TicketIssuer::new(d2h_tl),
                clock_ns: 0,
                cancelled: 0,
                drained_total: 0,
            }
        }
    }

    struct AutoCompletingQueue<'a> {
        inner: SimTransferQueue,
        ctrl: &'a ControllableEventTracker,
    }

    impl StreamTransferQueue for AutoCompletingQueue<'_> {
        fn queue_capacity(&self) -> usize {
            self.inner.cap
        }
        fn in_flight_count(&self) -> usize {
            self.inner.pending.len()
        }
        fn h2d_timeline(&self) -> TimelineId {
            self.inner.h2d_tl
        }
        fn d2h_timeline(&self) -> TimelineId {
            self.inner.d2h_tl
        }
        fn submit_h2d_weight(
            &mut self,
            _slot_index: usize,
            _visit: &VisitPlanSpec,
            _param_version: u64,
        ) -> CoreResult<(SubmissionTicket, u64, TimeIntervalNs)> {
            if self.inner.pending.len() >= self.inner.cap {
                return Err(CoreError::ResourceExhausted(
                    "QueueFull in SimTransferQueue",
                ));
            }
            let t = self.inner.h2d_issuer.issue_next();
            self.inner.pending.push(t);
            let start = self.inner.clock_ns;
            let end = start + 100;
            self.inner.clock_ns += 50;
            Ok((t, 1_024, TimeIntervalNs::new(start, end).unwrap()))
        }
        fn submit_d2h_grad(
            &mut self,
            _slab_index: usize,
            elem_count: usize,
            _param_version: u64,
        ) -> CoreResult<(SubmissionTicket, u64, TimeIntervalNs)> {
            if self.inner.pending.len() >= self.inner.cap {
                return Err(CoreError::ResourceExhausted("QueueFull on D2H"));
            }
            let t = self.inner.d2h_issuer.issue_next();
            self.inner.pending.push(t);
            let start = self.inner.clock_ns;
            let end = start + 60;
            self.inner.clock_ns = end;
            Ok((
                t,
                (elem_count as u64) * 4,
                TimeIntervalNs::new(start, end).unwrap(),
            ))
        }
        fn cancel_pending_prefetches(&mut self) -> usize {
            self.inner.cancelled += 1;
            self.inner.cancelled
        }
        fn drain_submitted(&mut self, _tracker: &dyn EventTracker) -> CoreResult<usize> {
            let n = self.inner.pending.len();
            for t in self.inner.pending.drain(..) {
                self.ctrl.advance_completed(t);
            }
            self.inner.drained_total += n;
            Ok(n)
        }
    }

    struct SimCompute<'a> {
        tl: TimelineId,
        issuer: TicketIssuer,
        ctrl: &'a ControllableEventTracker,
        clock_ns: u64,
        inject_replay_fault: bool,
    }

    impl StreamVisitCompute for SimCompute<'_> {
        fn compute_timeline(&self) -> TimelineId {
            self.tl
        }
        fn execute_visit(
            &mut self,
            visit: &VisitPlanSpec,
            _lease: &WeightLease,
            _param_version: u64,
        ) -> CoreResult<VisitComputeOutcome> {
            let t = self.issuer.issue_next();
            self.ctrl.advance_completed(t);
            let start = self.clock_ns + 20;
            let end = start + 80;
            self.clock_ns = end;

            let seg = visit.recompute_segment_id;
            let drop_step =
                if self.inject_replay_fault && visit.phase == VisitPhase::RecomputeAndBackward {
                    999 // deliberate divergence!
                } else {
                    1
                };
            let drop_sha = compute_dropout_mask_digest(42, drop_step, seg, 8, 0.25)?;
            let replay_entry = VisitReplayEntry {
                visit_ordinal: visit.visit_ordinal,
                graph_node: visit.graph_node.clone(),
                physical_layer: visit.physical_layer,
                pass: visit.pass,
                visit: visit.visit,
                seq_valid_len: 8,
                causal_mask_sha256: compute_causal_mask_digest(8, &[true; 8]),
                dropout_seed_step_segment: (42, drop_step, seg),
                dropout_len: 8,
                dropout_prob_bits: 0.25_f64.to_bits(),
                dropout_mask_sha256: drop_sha,
                topk_expert_ids: vec![0, 2],
                compute_route: None,
                loop_bank_boundary_sha256: Some(sha256_hex(b"bank")),
                short_conv_boundary_sha256: None,
                recurrent_state_sha256: None,
                activation_boundary_sha256: sha256_hex(b"act"),
            };
            let mut grads = BTreeMap::new();
            if visit.phase == VisitPhase::RecomputeAndBackward {
                let factor = (visit.pass + 1) as f32;
                grads.insert(ParamId(1), vec![1.0 * factor, -2.0 * factor]);
            }
            Ok(VisitComputeOutcome {
                compute_ticket: t,
                compute_interval: TimeIntervalNs::new(start, end)?,
                activation_buffer_id: 1_000 + (visit.visit_ordinal as u64),
                replay_entry,
                backward_hit_grads: grads,
            })
        }
    }

    struct SimHostConsumer {
        alive: bool,
        accum: BTreeMap<ParamId, Vec<f32>>,
    }

    impl HostGradConsumer for SimHostConsumer {
        fn is_consumer_alive(&self) -> bool {
            self.alive
        }
        fn accumulate_host_slab(&mut self, slab: HostUnpackedGradSlab) -> CoreResult<()> {
            for e in slab.entries {
                if e.hit {
                    let dst = self
                        .accum
                        .entry(e.param_id)
                        .or_insert_with(|| vec![0.0_f32; e.grad.len()]);
                    for (d, g) in dst.iter_mut().zip(e.grad.iter()) {
                        *d += *g;
                    }
                }
            }
            Ok(())
        }
    }

    fn build_plans(mode: StreamExecutionMode) -> (NativeTrainPlan, StreamPlan) {
        let mut math = NativeTrainPlan {
            schema: TV_NATIVE_TRAIN_PLAN_SCHEMA_V1.into(),
            graph_semantic_digest: "a".repeat(64),
            base_weights_sha256: "b".repeat(64),
            template_sha256: "c".repeat(64),
            observation_contracts: BTreeMap::new(),
            stage: TrainingStageId::S3,
            scope_kind: TrainableScopeKind::JointLora,
            trainable_param_ids: vec!["p1".into()],
            frozen_param_ids: Vec::new(),
            canonical_alias_groups: BTreeMap::new(),
            objective_weights: TaskObjectiveWeights::default(),
            reduction_rule: "per_task_global_valid".into(),
            cost_spec: CostNormalizationSpec::default(),
            optimizer: UnifiedOptimizerSpec::default(),
            compute_dtype: "fp32".into(),
            seed: 42,
            math_plan_digest: String::new(),
        };
        let d_math = math.seal_math_digest().unwrap();
        let visits = vec![
            VisitPlanSpec {
                visit_ordinal: 0,
                graph_node: "blk.0".into(),
                physical_layer: Some(0),
                pass: 0,
                visit: 0,
                phase: VisitPhase::Forward,
                slot_index: 0,
                input_deps: Vec::new(),
                state_reads: Vec::new(),
                state_writes: Vec::new(),
                save_boundary: true,
                recompute_segment_id: 0,
                backward_param_ids: Vec::new(),
            },
            VisitPlanSpec {
                visit_ordinal: 1,
                graph_node: "blk.1".into(),
                physical_layer: Some(1),
                pass: 1,
                visit: 1,
                phase: VisitPhase::Forward,
                slot_index: 1,
                input_deps: Vec::new(),
                state_reads: Vec::new(),
                state_writes: Vec::new(),
                save_boundary: true,
                recompute_segment_id: 1,
                backward_param_ids: Vec::new(),
            },
            VisitPlanSpec {
                visit_ordinal: 2,
                graph_node: "blk.1".into(),
                physical_layer: Some(1),
                pass: 1,
                visit: 1,
                phase: VisitPhase::RecomputeAndBackward,
                slot_index: 0,
                input_deps: Vec::new(),
                state_reads: Vec::new(),
                state_writes: Vec::new(),
                save_boundary: false,
                recompute_segment_id: 1,
                backward_param_ids: vec!["p1".into()],
            },
            VisitPlanSpec {
                visit_ordinal: 3,
                graph_node: "blk.0".into(),
                physical_layer: Some(0),
                pass: 0,
                visit: 0,
                phase: VisitPhase::RecomputeAndBackward,
                slot_index: 1,
                input_deps: Vec::new(),
                state_reads: Vec::new(),
                state_writes: Vec::new(),
                save_boundary: false,
                recompute_segment_id: 0,
                backward_param_ids: vec!["p1".into()],
            },
        ];
        let mut sp = StreamPlan {
            schema: TV_STREAM_PLAN_SCHEMA_V1.into(),
            math_plan_digest: d_math,
            stream_plan_digest: String::new(),
            mode,
            backend: "cpu".into(),
            devices: vec![0],
            limits_mib: MemoryBudgetLimitsMib {
                host_total: 4096,
                pinned_subset: 512,
                device_each: 2048,
                device_reserve: 256,
            },
            queue_spec: StreamQueueSpec {
                weight_slots: if mode == StreamExecutionMode::StreamAsync {
                    2
                } else {
                    1
                },
                grad_slabs: 2,
                bucket_mib: 16,
                prefetch_visits: usize::from(mode == StreamExecutionMode::StreamAsync),
                replay: "budgeted".into(),
                candidate: "ram".into(),
                timeout_ms: 5_000,
            },
            visits,
            checkpointed_layers: vec![true, true],
            estimated_peak_host_bytes: 1_024,
            estimated_peak_device_bytes: 1_024,
        };
        sp.seal_stream_digest().unwrap();
        (math, sp)
    }

    #[test]
    fn d12_resident_sync_and_async_share_math_plan_and_produce_identical_grads_plus_v04_v06_v07_faults()
     {
        // V04 bridge check with autodiff-checkpoint
        assert!(plan_stream_activation_checkpoints(4, 100, 20, 100).is_err());
        let (_, adm160) = plan_stream_activation_checkpoints(4, 100, 20, 160).unwrap();
        assert_eq!(adm160.estimated_peak_bytes, 160);

        let exec = StreamStepExecutor::new("run-d12", 16_384, 1).unwrap();
        let mut grads_by_mode = Vec::new();
        let mut digests = Vec::new();

        for mode in [
            StreamExecutionMode::Resident,
            StreamExecutionMode::StreamSync,
            StreamExecutionMode::StreamAsync,
        ] {
            let (math, sp) = build_plans(mode);
            digests.push(math.math_plan_digest.clone());
            let tracker = ControllableEventTracker::new();
            let mut q = AutoCompletingQueue {
                inner: SimTransferQueue::new(8),
                ctrl: &tracker,
            };
            let comp_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 0,
            };
            let mut comp = SimCompute {
                tl: comp_tl,
                issuer: TicketIssuer::new(comp_tl),
                ctrl: &tracker,
                clock_ns: 0,
                inject_replay_fault: false,
            };
            let mut consumer = SimHostConsumer {
                alive: true,
                accum: BTreeMap::new(),
            };
            let mut slabs = vec![
                FixedOffsetGradSlab::from_param_lengths(
                    0,
                    &[(ParamId(1), 2), (ParamId(2), 3)],
                    1,
                    0,
                )
                .unwrap(),
            ];
            let out = exec
                .execute_step(
                    1,
                    0,
                    1,
                    0,
                    &math,
                    &sp,
                    &mut slabs,
                    None,
                    &mut q,
                    &mut comp,
                    &mut consumer,
                    &tracker,
                )
                .unwrap();
            assert_eq!(out.receipt.visits_executed, 4);
            if mode == StreamExecutionMode::StreamAsync {
                assert!(out.receipt.compute_transfer_overlap_ratio > 0.0);
            }
            grads_by_mode.push(consumer.accum);
        }

        // Identical math_plan_digest AND identical accumulated FP32 gradients across R / S / A!
        assert_eq!(digests[0], digests[1]);
        assert_eq!(digests[1], digests[2]);
        assert_eq!(grads_by_mode[0], grads_by_mode[1]);
        assert_eq!(grads_by_mode[1], grads_by_mode[2]);
        assert_eq!(grads_by_mode[0][&ParamId(1)], vec![3.0, -6.0]);

        // V06 Fault 1: QueueFull (cap = 1 under StreamAsync double-prefetch) drains submitted tickets cleanly!
        let (math, sp_async) = build_plans(StreamExecutionMode::StreamAsync);
        {
            let tracker = ControllableEventTracker::new();
            let mut q_full = AutoCompletingQueue {
                inner: SimTransferQueue::new(1),
                ctrl: &tracker,
            };
            let comp_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 0,
            };
            let mut comp = SimCompute {
                tl: comp_tl,
                issuer: TicketIssuer::new(comp_tl),
                ctrl: &tracker,
                clock_ns: 0,
                inject_replay_fault: false,
            };
            let mut consumer = SimHostConsumer {
                alive: true,
                accum: BTreeMap::new(),
            };
            let mut slabs =
                vec![FixedOffsetGradSlab::from_param_lengths(0, &[(ParamId(1), 2)], 1, 0).unwrap()];
            assert!(
                exec.execute_step(
                    1,
                    0,
                    1,
                    0,
                    &math,
                    &sp_async,
                    &mut slabs,
                    None,
                    &mut q_full,
                    &mut comp,
                    &mut consumer,
                    &tracker
                )
                .is_err()
            );
            assert_eq!(q_full.in_flight_count(), 0); // Drained!
        }

        // V06 Fault 2: In-flight cancel at visit 2 drains submitted tickets cleanly!
        {
            let tracker = ControllableEventTracker::new();
            let mut q_cancel = AutoCompletingQueue {
                inner: SimTransferQueue::new(8),
                ctrl: &tracker,
            };
            let comp_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 0,
            };
            let mut comp = SimCompute {
                tl: comp_tl,
                issuer: TicketIssuer::new(comp_tl),
                ctrl: &tracker,
                clock_ns: 0,
                inject_replay_fault: false,
            };
            let mut consumer = SimHostConsumer {
                alive: true,
                accum: BTreeMap::new(),
            };
            let mut slabs =
                vec![FixedOffsetGradSlab::from_param_lengths(0, &[(ParamId(1), 2)], 1, 0).unwrap()];
            assert!(
                exec.execute_step(
                    1,
                    0,
                    1,
                    0,
                    &math,
                    &sp_async,
                    &mut slabs,
                    Some(2),
                    &mut q_cancel,
                    &mut comp,
                    &mut consumer,
                    &tracker
                )
                .is_err()
            );
            assert_eq!(q_cancel.in_flight_count(), 0);
        }

        // V06 Fault 3: Host consumer exit returns HandlePoisoned after draining!
        {
            let tracker = ControllableEventTracker::new();
            let mut q_dead = AutoCompletingQueue {
                inner: SimTransferQueue::new(8),
                ctrl: &tracker,
            };
            let comp_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 0,
            };
            let mut comp = SimCompute {
                tl: comp_tl,
                issuer: TicketIssuer::new(comp_tl),
                ctrl: &tracker,
                clock_ns: 0,
                inject_replay_fault: false,
            };
            let mut dead_consumer = SimHostConsumer {
                alive: false,
                accum: BTreeMap::new(),
            };
            let mut slabs =
                vec![FixedOffsetGradSlab::from_param_lengths(0, &[(ParamId(1), 2)], 1, 0).unwrap()];
            assert!(
                exec.execute_step(
                    1,
                    0,
                    1,
                    0,
                    &math,
                    &sp_async,
                    &mut slabs,
                    None,
                    &mut q_dead,
                    &mut comp,
                    &mut dead_consumer,
                    &tracker
                )
                .is_err()
            );
            assert_eq!(q_dead.in_flight_count(), 0);
        }

        // V07 Fault: Recompute dropout divergence aborts step and drains submitted tickets!
        {
            let tracker = ControllableEventTracker::new();
            let mut q_div = AutoCompletingQueue {
                inner: SimTransferQueue::new(8),
                ctrl: &tracker,
            };
            let comp_tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 0,
            };
            let mut comp = SimCompute {
                tl: comp_tl,
                issuer: TicketIssuer::new(comp_tl),
                ctrl: &tracker,
                clock_ns: 0,
                inject_replay_fault: true,
            };
            let mut consumer = SimHostConsumer {
                alive: true,
                accum: BTreeMap::new(),
            };
            let mut slabs =
                vec![FixedOffsetGradSlab::from_param_lengths(0, &[(ParamId(1), 2)], 1, 0).unwrap()];
            assert!(
                exec.execute_step(
                    1,
                    0,
                    1,
                    0,
                    &math,
                    &sp_async,
                    &mut slabs,
                    None,
                    &mut q_div,
                    &mut comp,
                    &mut consumer,
                    &tracker
                )
                .is_err()
            );
            assert_eq!(q_div.in_flight_count(), 0);
        }
    }
}
