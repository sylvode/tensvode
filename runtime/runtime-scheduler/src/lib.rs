//! `tensvode-runtime-scheduler` — Continuous batching scheduler coordinating Chunked Prefill,
//! active Decode slots, step-boundary preemption, and `RaggedBatchDesc` iteration assembly.

pub mod compose_depth;
pub mod cost_controller;

pub use compose_depth::{
    ColdReplayReport, ComposeDepthBucketScheduler, DepthControllerConfig, DepthSessionController,
    DepthStateSlotKey, DepthStepOutcome, PlanDepthBucketKey, SessionDepthLock,
    resolve_visit_coordinates,
};
pub use cost_controller::{
    CompiledSubnetProfile, CostController, CostDecision, CostPolicy, LearnedLinearPolicy,
    PolicyComparisonReport, PolicySignalDescriptor, PreInferenceSignals, RuleBasedPolicy,
    SignalScope, StaticPolicy, compare_cost_policies,
};

use std::collections::{HashMap, VecDeque};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, SeqId, TokenId};
pub use tensvode_runtime_admission::AdmissionConfig;
use tensvode_runtime_admission::check_queue_and_memory_admission;
use tensvode_runtime_batch::PackedIterationBatch;
use tensvode_runtime_queue::{PriorityRequestQueue, QueuedGenerateJob};
use tensvode_runtime_resource::MemoryBudgetLedger;

/// Task class tracked by the continuous batching scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScheduledTaskKind {
    Generate,
    Classify,
    Redact,
    Embed,
    Rerank,
}

/// Replayable scheduler transition event recorded for D21A/D21B verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerTraceEvent {
    Admitted {
        seq_id: SeqId,
        reserved_bytes: usize,
        used_bytes_after: usize,
    },
    Preempted {
        seq_id: SeqId,
    },
    Resumed {
        seq_id: SeqId,
    },
    Completed {
        seq_id: SeqId,
        used_bytes_after: usize,
    },
    Cancelled {
        seq_id: SeqId,
        used_bytes_after: usize,
    },
    StepCommitted {
        batch_epoch: u64,
        decode_tokens: usize,
        prefill_tokens: usize,
        budget: usize,
    },
    StepPackRejected {
        batch_epoch: u64,
    },
}

/// Fairness policy summary when `max_step_tokens == 1` vs `>= 2` (D21A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingleTokenBudgetPolicy {
    /// When `budget == 1`, runnable Decode retains strict priority while waiting Prefill waits
    /// until budget >= 2 or decode completes; when `budget >= 2`, anti-starvation reserves >= 1
    /// token for waiting Prefill on step 5 after 4 consecutive saturated decode steps.
    DecodeFirstUntilBudgetGe2,
}

/// Point-in-time accounting snapshot of `ContinuousBatchScheduler`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    pub active_sequences: usize,
    pub preempted_sequences: usize,
    pub queued_requests: usize,
    pub max_active_sequences: usize,
    pub offered_total: u64,
    pub admitted_total: u64,
    pub rejected_total: u64,
    pub completed_total: u64,
    pub cancelled_total: u64,
    pub step_ticks_total: u64,
    pub used_memory_bytes: usize,
    pub available_memory_bytes: usize,
    pub batch_epoch: u64,
}

#[derive(Clone, Copy, Debug)]
struct TrackedSequenceLease {
    alloc_id: AllocationId,
    #[allow(dead_code)]
    kind: ScheduledTaskKind,
    #[allow(dead_code)]
    priority: u8,
}

/// Live sequence tracked across continuous batching iterations (`Prefilling` chunks -> 1-token `Decoding`).
#[derive(Clone, Debug)]
pub struct ActiveContinuousSeq {
    pub seq_id: SeqId,
    pub priority: u8,
    pub prompt_tokens: Vec<TokenId>,
    pub materialized_pos: usize,
    pub frontier_token: TokenId,
    pub remaining_decode_budget: usize,
}

impl ActiveContinuousSeq {
    #[must_use]
    pub fn is_prefill_pending(&self) -> bool {
        self.prompt_tokens.len() > 1 && self.materialized_pos < self.prompt_tokens.len() - 1
    }
}

pub struct ContinuousScheduler {
    pub config: AdmissionConfig,
    pub queue: PriorityRequestQueue,
    pub ledger: MemoryBudgetLedger,
    active_pool: VecDeque<ActiveContinuousSeq>,
    preempted_pool: VecDeque<ActiveContinuousSeq>,
    active_leases: HashMap<SeqId, TrackedSequenceLease>,
    max_active_sequences: usize,
    next_seq_id: u64,
    next_alloc_id: u64,
    offered_total: u64,
    admitted_total: u64,
    rejected_total: u64,
    completed_total: u64,
    cancelled_total: u64,
    step_ticks_total: u64,
    batch_epoch: u64,
    decode_rr_cursor: usize,
    prefill_starved_steps: usize,
    event_log: Vec<SchedulerTraceEvent>,
    peak_used_memory_bytes: usize,
    rejected_pack_batches: u64,
}

/// Canonical alias for the continuous batching scheduler integrated into `InferenceRuntime`.
pub type ContinuousBatchScheduler = ContinuousScheduler;

impl ContinuousScheduler {
    #[must_use]
    pub fn new(config: AdmissionConfig, hard_memory_limit: ByteSize) -> Self {
        let max_active_sequences = config.max_queue_depth.max(1);
        Self {
            queue: PriorityRequestQueue::new(config.max_queue_depth),
            config,
            ledger: MemoryBudgetLedger::new(hard_memory_limit),
            active_pool: VecDeque::new(),
            preempted_pool: VecDeque::new(),
            active_leases: HashMap::new(),
            max_active_sequences,
            next_seq_id: 1,
            next_alloc_id: 1,
            offered_total: 0,
            admitted_total: 0,
            rejected_total: 0,
            completed_total: 0,
            cancelled_total: 0,
            step_ticks_total: 0,
            batch_epoch: 1,
            decode_rr_cursor: 0,
            prefill_starved_steps: 0,
            event_log: Vec::new(),
            peak_used_memory_bytes: 0,
            rejected_pack_batches: 0,
        }
    }

    #[must_use]
    pub fn event_log(&self) -> &[SchedulerTraceEvent] {
        &self.event_log
    }

    #[must_use]
    pub const fn peak_used_memory_bytes(&self) -> usize {
        self.peak_used_memory_bytes
    }

    #[must_use]
    pub const fn rejected_pack_batches(&self) -> u64 {
        self.rejected_pack_batches
    }

    #[must_use]
    pub const fn single_token_budget_policy(&self) -> SingleTokenBudgetPolicy {
        SingleTokenBudgetPolicy::DecodeFirstUntilBudgetGe2
    }

    #[must_use]
    pub fn with_max_active_sequences(mut self, max_active_sequences: usize) -> Self {
        self.max_active_sequences = max_active_sequences.max(1);
        self
    }

    fn allocate_seq_and_alloc_ids(&mut self) -> (SeqId, AllocationId) {
        let seq_id = SeqId(self.next_seq_id);
        self.next_seq_id = self.next_seq_id.saturating_add(1);
        let alloc_id = AllocationId(self.next_alloc_id);
        self.next_alloc_id = self.next_alloc_id.saturating_add(1);
        (seq_id, alloc_id)
    }

    /// Admits and registers an autoregressive generation sequence in priority order,
    /// enforcing active slot capacity and memory headroom accounting.
    pub fn admit_and_register_generate(
        &mut self,
        priority: u8,
        prompt_tokens: Vec<TokenId>,
        max_new_tokens: usize,
    ) -> CoreResult<SeqId> {
        self.offered_total = self.offered_total.saturating_add(1);
        let _ = self.queue.prune_cancelled();
        if self.active_leases.len() >= self.max_active_sequences {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(CoreError::ResourceExhausted(
                "scheduler active sequence capacity exceeded",
            ));
        }

        let worst_case_tokens = prompt_tokens.len().saturating_add(max_new_tokens).max(1);
        if let Err(err) = check_queue_and_memory_admission(
            &self.config,
            self.queue.len(),
            worst_case_tokens,
            &self.ledger,
        ) {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(err);
        }

        let (seq_id, alloc_id) = self.allocate_seq_and_alloc_ids();
        let reserved_bytes =
            ByteSize(worst_case_tokens.saturating_mul(self.config.per_token_kv_bytes));
        if let Err(err) = self.ledger.acquire_reference(alloc_id, reserved_bytes) {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(err);
        }

        let frontier_token = prompt_tokens.last().copied().unwrap_or(TokenId(0));
        let seq = ActiveContinuousSeq {
            seq_id,
            priority,
            prompt_tokens,
            materialized_pos: 0,
            frontier_token,
            remaining_decode_budget: max_new_tokens.max(1),
        };
        // Insert in priority order (lower numeric priority value = higher urgency).
        let insert_idx = self
            .active_pool
            .iter()
            .position(|existing| existing.priority > priority)
            .unwrap_or(self.active_pool.len());
        self.active_pool.insert(insert_idx, seq);
        self.active_leases.insert(
            seq_id,
            TrackedSequenceLease {
                alloc_id,
                kind: ScheduledTaskKind::Generate,
                priority,
            },
        );
        self.admitted_total = self.admitted_total.saturating_add(1);
        let used = self.ledger.used_unique_bytes().0;
        self.peak_used_memory_bytes = self.peak_used_memory_bytes.max(used);
        self.event_log.push(SchedulerTraceEvent::Admitted {
            seq_id,
            reserved_bytes: reserved_bytes.0,
            used_bytes_after: used,
        });
        Ok(seq_id)
    }

    /// Admits and registers a non-AR task (`classify`, `redact`, `embed`, `rerank`)
    /// through scheduler capacity and memory admission accounting.
    pub fn admit_and_register_task(
        &mut self,
        kind: ScheduledTaskKind,
        priority: u8,
        estimated_tokens: usize,
    ) -> CoreResult<SeqId> {
        self.offered_total = self.offered_total.saturating_add(1);
        let _ = self.queue.prune_cancelled();
        if self.active_leases.len() >= self.max_active_sequences {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(CoreError::ResourceExhausted(
                "scheduler active sequence capacity exceeded",
            ));
        }

        let tokens = estimated_tokens.max(1);
        if let Err(err) =
            check_queue_and_memory_admission(&self.config, self.queue.len(), tokens, &self.ledger)
        {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(err);
        }

        let (seq_id, alloc_id) = self.allocate_seq_and_alloc_ids();
        let reserved_bytes = ByteSize(tokens.saturating_mul(self.config.per_token_kv_bytes));
        if let Err(err) = self.ledger.acquire_reference(alloc_id, reserved_bytes) {
            self.rejected_total = self.rejected_total.saturating_add(1);
            return Err(err);
        }

        self.active_leases.insert(
            seq_id,
            TrackedSequenceLease {
                alloc_id,
                kind,
                priority,
            },
        );
        self.admitted_total = self.admitted_total.saturating_add(1);
        let used = self.ledger.used_unique_bytes().0;
        self.peak_used_memory_bytes = self.peak_used_memory_bytes.max(used);
        self.event_log.push(SchedulerTraceEvent::Admitted {
            seq_id,
            reserved_bytes: reserved_bytes.0,
            used_bytes_after: used,
        });
        Ok(seq_id)
    }

    /// Runs one step-boundary scheduling tick, pruning cancelled queued jobs and
    /// advancing active continuous batching sequences.
    pub fn schedule_step(
        &mut self,
        max_step_tokens: usize,
        prefill_chunk_cap: usize,
        max_context_window: u32,
    ) -> CoreResult<Option<PackedIterationBatch>> {
        let _ = self.queue.prune_cancelled();
        let batch = self.build_mixed_continuous_step(
            max_step_tokens,
            prefill_chunk_cap,
            max_context_window,
        )?;
        self.step_ticks_total = self.step_ticks_total.saturating_add(1);
        Ok(batch)
    }

    /// Marks `seq_id` as completed, releasing its scheduler slot and memory budget lease.
    pub fn complete_sequence(&mut self, seq_id: SeqId) -> bool {
        self.active_pool.retain(|s| s.seq_id != seq_id);
        self.preempted_pool.retain(|s| s.seq_id != seq_id);
        if let Some(lease) = self.active_leases.remove(&seq_id) {
            self.ledger.release_reference(lease.alloc_id);
            self.completed_total = self.completed_total.saturating_add(1);
            self.event_log.push(SchedulerTraceEvent::Completed {
                seq_id,
                used_bytes_after: self.ledger.used_unique_bytes().0,
            });
            true
        } else {
            false
        }
    }

    /// Cancels `seq_id`, immediately releasing its scheduler slot and memory budget lease.
    pub fn cancel_sequence(&mut self, seq_id: SeqId) -> bool {
        self.active_pool.retain(|s| s.seq_id != seq_id);
        self.preempted_pool.retain(|s| s.seq_id != seq_id);
        if let Some(lease) = self.active_leases.remove(&seq_id) {
            self.ledger.release_reference(lease.alloc_id);
            self.cancelled_total = self.cancelled_total.saturating_add(1);
            self.event_log.push(SchedulerTraceEvent::Cancelled {
                seq_id,
                used_bytes_after: self.ledger.used_unique_bytes().0,
            });
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn active_scheduled_sequences(&self) -> usize {
        self.active_leases.len().max(self.active_pool.len())
    }

    #[must_use]
    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            active_sequences: self.active_scheduled_sequences(),
            preempted_sequences: self.preempted_pool.len(),
            queued_requests: self.queue.len(),
            max_active_sequences: self.max_active_sequences,
            offered_total: self.offered_total,
            admitted_total: self.admitted_total,
            rejected_total: self.rejected_total,
            completed_total: self.completed_total,
            cancelled_total: self.cancelled_total,
            step_ticks_total: self.step_ticks_total,
            used_memory_bytes: self.ledger.used_unique_bytes().0,
            available_memory_bytes: self.ledger.available_bytes().0,
            batch_epoch: self.batch_epoch,
        }
    }

    pub fn admit_generate(
        &mut self,
        job: QueuedGenerateJob,
        prompt_tokens: usize,
    ) -> CoreResult<()> {
        let worst_case_tokens = prompt_tokens.saturating_add(job.request.max_new_tokens);
        check_queue_and_memory_admission(
            &self.config,
            self.queue.len(),
            worst_case_tokens,
            &self.ledger,
        )?;
        self.queue.enqueue(job.request, job.cancel)
    }

    pub fn next_scheduled_job(&mut self) -> Option<QueuedGenerateJob> {
        self.queue.pop_next()
    }

    pub fn enroll_active_sequence(&mut self, seq: ActiveContinuousSeq) {
        self.active_pool.push_back(seq);
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.active_pool.len()
    }

    #[must_use]
    pub fn preempted_count(&self) -> usize {
        self.preempted_pool.len()
    }

    /// Preempts the lowest-priority active sequence at a clean step boundary when high-priority security traffic arrives.
    pub fn preempt_lowest_priority(&mut self) -> Option<ActiveContinuousSeq> {
        if self.active_pool.is_empty() {
            return None;
        }
        let mut worst_idx = 0;
        for (i, s) in self.active_pool.iter().enumerate() {
            if s.priority > self.active_pool[worst_idx].priority {
                // Note: priority 0 = real-time security block (highest), larger integer = lower priority
                worst_idx = i;
            }
        }
        let removed = self.active_pool.remove(worst_idx)?;
        self.preempted_pool.push_front(removed.clone());
        self.event_log.push(SchedulerTraceEvent::Preempted {
            seq_id: removed.seq_id,
        });
        Some(removed)
    }

    /// Assembles one mixed Continuous Batching step (`PackedIterationBatch`) atomically:
    /// 1. Pass 1 (Decode-first, `TV-05`): schedules 1-token decode steps for runnable `Decoding`
    ///    sequences by priority with round-robin fairness when Decodes exceed `max_step_tokens`
    ///    and anti-starvation reservation for waiting Prefill requests.
    /// 2. Pass 2 (Chunked Prefill): fills remaining `max_step_tokens` budget with Chunked Prefill
    ///    slices (`<= prefill_chunk_cap`) maintaining `M <= L - 1`.
    /// 3. Pre-commit validation (`TV-03`): validates `PackedIterationBatch::pack` BEFORE mutating
    ///    `active_pool`, `preempted_pool`, positions, budgets, or `batch_epoch`. Any packing or
    ///    context-window error leaves scheduler state completely unchanged.
    pub fn build_mixed_continuous_step(
        &mut self,
        max_step_tokens: usize,
        prefill_chunk_cap: usize,
        max_context_window: u32,
    ) -> CoreResult<Option<PackedIterationBatch>> {
        let mut cand_active = self.active_pool.clone();
        let mut resumed_from_preempted = false;
        if cand_active.is_empty() && !self.preempted_pool.is_empty() {
            if let Some(resumed) = self.preempted_pool.front().cloned() {
                cand_active.push_back(resumed);
                resumed_from_preempted = true;
            }
        }
        if cand_active.is_empty() {
            return Ok(None);
        }

        let budget = max_step_tokens.max(1);
        let chunk_cap = prefill_chunk_cap.max(1);
        let n = cand_active.len();
        let rr_start = if n > 0 { self.decode_rr_cursor % n } else { 0 };

        let mut decode_indices: Vec<(u8, usize, usize)> = Vec::new();
        let mut prefill_indices: Vec<(u8, usize)> = Vec::new();
        for (idx, seq) in cand_active.iter().enumerate() {
            if !seq.is_prefill_pending() && seq.remaining_decode_budget > 0 {
                let rotated = (idx + n - rr_start) % n;
                decode_indices.push((seq.priority, rotated, idx));
            } else if seq.is_prefill_pending() {
                prefill_indices.push((seq.priority, idx));
            }
        }
        decode_indices.sort_by_key(|&(prio, rot, _)| (prio, rot));
        prefill_indices.sort_by_key(|&(prio, idx)| (prio, idx));

        // Reserve at least 1 token for waiting Prefill after 4 consecutive Decode-saturated steps.
        const MAX_PREFILL_STARVE_STEPS: usize = 4;
        let decode_budget_cap = if !prefill_indices.is_empty()
            && decode_indices.len() >= budget
            && budget >= 2
            && self.prefill_starved_steps >= MAX_PREFILL_STARVE_STEPS
        {
            budget - 1
        } else {
            budget
        };

        let mut used_tokens = 0_usize;
        let mut packed_items: Vec<(SeqId, Vec<TokenId>, u32)> = Vec::new();
        let mut decode_scheduled = 0_usize;
        let mut prefill_scheduled_tokens = 0_usize;

        // Pass 1: runnable Decode sequences first (immune to queue arrival order).
        for &(_, _, idx) in &decode_indices {
            if used_tokens >= decode_budget_cap {
                break;
            }
            let seq = &mut cand_active[idx];
            let start_pos = seq.materialized_pos as u32;
            packed_items.push((seq.seq_id, vec![seq.frontier_token], start_pos));
            seq.materialized_pos += 1;
            seq.remaining_decode_budget -= 1;
            used_tokens += 1;
            decode_scheduled += 1;
        }

        // Pass 2: fill remaining budget with Chunked Prefill slices (`M <= L - 1`).
        for &(_, idx) in &prefill_indices {
            if used_tokens >= budget {
                break;
            }
            let seq = &mut cand_active[idx];
            let target_m = seq.prompt_tokens.len() - 1;
            let rem_prefill = target_m - seq.materialized_pos;
            if rem_prefill == 0 {
                continue;
            }
            let take = rem_prefill.min(chunk_cap).min(budget - used_tokens);
            let slice =
                seq.prompt_tokens[seq.materialized_pos..seq.materialized_pos + take].to_vec();
            let start_pos = seq.materialized_pos as u32;
            seq.materialized_pos += take;
            used_tokens += take;
            prefill_scheduled_tokens += take;
            packed_items.push((seq.seq_id, slice, start_pos));
        }

        if packed_items.is_empty() {
            cand_active.retain(|s| s.remaining_decode_budget > 0 || s.is_prefill_pending());
            if resumed_from_preempted {
                let _ = self.preempted_pool.pop_front();
            }
            self.active_pool = cand_active;
            return Ok(None);
        }

        // Validate packed batch BEFORE mutating scheduler state (`TV-03`).
        let ver = self.batch_epoch;
        let batch = match PackedIterationBatch::pack(ver, &packed_items, max_context_window) {
            Ok(b) => b,
            Err(err) => {
                self.rejected_pack_batches = self.rejected_pack_batches.saturating_add(1);
                self.event_log
                    .push(SchedulerTraceEvent::StepPackRejected { batch_epoch: ver });
                return Err(err);
            }
        };

        // Atomic commit after pack validation succeeds.
        if resumed_from_preempted {
            if let Some(resumed) = self.preempted_pool.pop_front() {
                self.event_log.push(SchedulerTraceEvent::Resumed {
                    seq_id: resumed.seq_id,
                });
            }
        }
        cand_active.retain(|s| s.remaining_decode_budget > 0 || s.is_prefill_pending());
        self.active_pool = cand_active;
        self.batch_epoch += 1;
        if decode_indices.len() > decode_scheduled {
            self.decode_rr_cursor = rr_start.wrapping_add(decode_scheduled.max(1));
        } else {
            self.decode_rr_cursor = 0;
        }
        if !prefill_indices.is_empty() && prefill_scheduled_tokens == 0 {
            self.prefill_starved_steps = self.prefill_starved_steps.saturating_add(1);
        } else {
            self.prefill_starved_steps = 0;
        }
        self.event_log.push(SchedulerTraceEvent::StepCommitted {
            batch_epoch: ver,
            decode_tokens: decode_scheduled,
            prefill_tokens: prefill_scheduled_tokens,
            budget,
        });
        Ok(Some(batch))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn continuous_scheduler_interleaves_active_decode_with_chunked_prefill_and_preempts() {
        let mut sched =
            ContinuousScheduler::new(AdmissionConfig::default(), ByteSize(64 * 1024 * 1024));

        // Seq 1: already prefilled (`L=4, M=3`), in active 1-token decoding
        sched.enroll_active_sequence(ActiveContinuousSeq {
            seq_id: SeqId(1),
            priority: 0,
            prompt_tokens: vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)],
            materialized_pos: 3,
            frontier_token: TokenId(4),
            remaining_decode_budget: 2,
        });
        // Seq 2: 7-token prompt needing chunked prefill up to M = 6 (`L - 1`)
        sched.enroll_active_sequence(ActiveContinuousSeq {
            seq_id: SeqId(2),
            priority: 2,
            prompt_tokens: (10..17).map(TokenId).collect(),
            materialized_pos: 0,
            frontier_token: TokenId(16),
            remaining_decode_budget: 1,
        });

        // Step 1 with max_step_tokens=4, prefill_chunk_cap=3 -> packs 1 decode token (Seq 1) + 3 prefill tokens (Seq 2)!
        let step1 = sched
            .build_mixed_continuous_step(4, 3, 512)
            .unwrap()
            .unwrap();
        assert_eq!(step1.seq_ids, vec![SeqId(1), SeqId(2)]);
        assert_eq!(step1.ragged_desc.cu_seqlens, vec![0, 1, 4]);

        // Preempt lowest-priority sequence (Seq 2 has priority 2 > Seq 1 priority 0)
        let pre = sched.preempt_lowest_priority().unwrap();
        assert_eq!(pre.seq_id, SeqId(2));
        assert_eq!(sched.preempted_count(), 1);
    }

    #[test]
    fn admission_capacity_step_ticks_and_cancel_reclaim_accounting() {
        let mut sched =
            ContinuousBatchScheduler::new(AdmissionConfig::default(), ByteSize(1024 * 1024))
                .with_max_active_sequences(2);

        let s1 = sched
            .admit_and_register_generate(1, vec![TokenId(1), TokenId(2), TokenId(3)], 2)
            .unwrap();
        let s2 = sched
            .admit_and_register_task(ScheduledTaskKind::Classify, 0, 8)
            .unwrap();
        assert_eq!(sched.active_scheduled_sequences(), 2);

        // Third concurrent request exceeds max_active_sequences = 2 -> rejected cleanly
        let err = sched
            .admit_and_register_task(ScheduledTaskKind::Embed, 0, 4)
            .unwrap_err();
        assert!(matches!(err, CoreError::ResourceExhausted(_)));

        let batch = sched.schedule_step(4, 2, 512).unwrap();
        assert!(batch.is_some());

        assert!(sched.cancel_sequence(s1));
        assert!(sched.complete_sequence(s2));
        assert_eq!(sched.active_scheduled_sequences(), 0);

        let snap = sched.snapshot();
        assert_eq!(snap.offered_total, 3);
        assert_eq!(snap.admitted_total, 2);
        assert_eq!(snap.rejected_total, 1);
        assert_eq!(snap.completed_total, 1);
        assert_eq!(snap.cancelled_total, 1);
        assert_eq!(snap.step_ticks_total, 1);
        assert_eq!(snap.used_memory_bytes, 0);
    }

    #[test]
    fn t05_decode_priority_holds_regardless_of_queue_order_and_anti_starvation_works() {
        for prefill_first in [true, false] {
            let mut sched =
                ContinuousScheduler::new(AdmissionConfig::default(), ByteSize(64 * 1024 * 1024));
            let long_prefill = ActiveContinuousSeq {
                seq_id: SeqId(10),
                priority: 1,
                prompt_tokens: (0..400).map(TokenId).collect(),
                materialized_pos: 0,
                frontier_token: TokenId(399),
                remaining_decode_budget: 8,
            };
            let active_decode = ActiveContinuousSeq {
                seq_id: SeqId(20),
                priority: 1,
                prompt_tokens: vec![TokenId(1), TokenId(2), TokenId(3), TokenId(4)],
                materialized_pos: 3,
                frontier_token: TokenId(4),
                remaining_decode_budget: 8,
            };
            if prefill_first {
                sched.enroll_active_sequence(long_prefill);
                sched.enroll_active_sequence(active_decode);
            } else {
                sched.enroll_active_sequence(active_decode);
                sched.enroll_active_sequence(long_prefill);
            }

            let step = sched
                .build_mixed_continuous_step(256, 256, 1024)
                .unwrap()
                .unwrap();
            // Decode Seq(20) MUST be scheduled first with 1 token, leaving <= 255 for Prefill Seq(10).
            assert_eq!(step.seq_ids, vec![SeqId(20), SeqId(10)]);
            assert_eq!(step.ragged_desc.cu_seqlens, vec![0, 1, 256]);
        }

        // Budget=1 with 2 Decodes rotates fairly across steps.
        let mut rr = ContinuousScheduler::new(AdmissionConfig::default(), ByteSize(1024 * 1024));
        for id in [1_u64, 2] {
            rr.enroll_active_sequence(ActiveContinuousSeq {
                seq_id: SeqId(id),
                priority: 1,
                prompt_tokens: vec![TokenId(1), TokenId(2)],
                materialized_pos: 1,
                frontier_token: TokenId(2),
                remaining_decode_budget: 3,
            });
        }
        let s1 = rr.build_mixed_continuous_step(1, 1, 128).unwrap().unwrap();
        let s2 = rr.build_mixed_continuous_step(1, 1, 128).unwrap().unwrap();
        assert_eq!(s1.seq_ids, vec![SeqId(1)]);
        assert_eq!(s2.seq_ids, vec![SeqId(2)]);
    }

    #[test]
    fn t06_pack_failure_rolls_back_all_scheduler_state_atomically() {
        let mut sched = ContinuousScheduler::new(AdmissionConfig::default(), ByteSize(1024 * 1024));
        // Sequence already at start_pos == max_context_window (64) needing 1 decode token -> pack MUST fail.
        sched.enroll_active_sequence(ActiveContinuousSeq {
            seq_id: SeqId(99),
            priority: 0,
            prompt_tokens: (0..65).map(TokenId).collect(),
            materialized_pos: 64,
            frontier_token: TokenId(64),
            remaining_decode_budget: 2,
        });
        let before_snap = sched.snapshot();
        let before_pos = sched.active_pool[0].materialized_pos;
        let before_budget = sched.active_pool[0].remaining_decode_budget;

        let err = sched.schedule_step(16, 16, 64).unwrap_err();
        assert!(matches!(err, CoreError::InputLengthExceeded { .. }));

        // Verify ZERO state mutation after pack error (`TV-03` / `T06`).
        let after_snap = sched.snapshot();
        assert_eq!(after_snap.batch_epoch, before_snap.batch_epoch);
        assert_eq!(after_snap.step_ticks_total, before_snap.step_ticks_total);
        assert_eq!(sched.active_pool.len(), 1);
        assert_eq!(sched.active_pool[0].materialized_pos, before_pos);
        assert_eq!(sched.active_pool[0].remaining_decode_budget, before_budget);
        assert_eq!(sched.rejected_pack_batches(), 1);
    }

    #[test]
    fn d21_fairness_budget_ge_2_anti_starvation_step5_and_memory_conservation_replay() {
        let mut sched =
            ContinuousScheduler::new(AdmissionConfig::default(), ByteSize(64 * 1024 * 1024));
        // 2 saturated decode sequences + 1 waiting prefill sequence with budget=2.
        for id in [1_u64, 2] {
            let sid = sched
                .admit_and_register_generate(0, vec![TokenId(id as u32)], 10)
                .unwrap();
            assert_eq!(sid, SeqId(id));
        }
        let prefill_sid = sched
            .admit_and_register_generate(1, (10..20).map(TokenId).collect(), 2)
            .unwrap();
        assert_eq!(prefill_sid, SeqId(3));

        // Steps 1..=4: 2 decodes saturate budget=2; prefill gets 0 tokens
        for step in 1..=4 {
            let b = sched.schedule_step(2, 4, 1024).unwrap().unwrap();
            assert_eq!(b.ragged_desc.total_tokens, 2, "step {step} token budget");
            assert!(
                !b.seq_ids.contains(&prefill_sid),
                "step {step} should still prioritize saturated decodes"
            );
        }
        // Step 5 (after 4 consecutive starved steps, budget >= 2): prefill MUST receive >= 1 token!
        let step5 = sched.schedule_step(2, 4, 1024).unwrap().unwrap();
        assert!(step5.seq_ids.contains(&prefill_sid));
        assert!(step5.ragged_desc.total_tokens <= 2);

        // Complete/cancel all sequences -> exact memory conservation (used_memory_bytes == 0)!
        assert!(sched.complete_sequence(SeqId(1)));
        assert!(sched.complete_sequence(SeqId(2)));
        assert!(sched.cancel_sequence(prefill_sid));
        let final_snap = sched.snapshot();
        assert_eq!(final_snap.used_memory_bytes, 0);
        assert!(sched.peak_used_memory_bytes() > 0);
        assert!(sched.event_log().len() >= 10);
    }
}
