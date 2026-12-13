//! `tensvode-runtime-scheduler` — Continuous batching scheduler coordinating Chunked Prefill,
//! active Decode slots, step-boundary preemption, and `RaggedBatchDesc` iteration assembly.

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
        }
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
        self.step_ticks_total = self.step_ticks_total.saturating_add(1);
        self.build_mixed_continuous_step(max_step_tokens, prefill_chunk_cap, max_context_window)
    }

    /// Marks `seq_id` as completed, releasing its scheduler slot and memory budget lease.
    pub fn complete_sequence(&mut self, seq_id: SeqId) -> bool {
        self.active_pool.retain(|s| s.seq_id != seq_id);
        self.preempted_pool.retain(|s| s.seq_id != seq_id);
        if let Some(lease) = self.active_leases.remove(&seq_id) {
            self.ledger.release_reference(lease.alloc_id);
            self.completed_total = self.completed_total.saturating_add(1);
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
        Some(removed)
    }

    /// Assembles one mixed Continuous Batching step (`PackedIterationBatch`):
    /// 1. Schedules 1-token decode steps for in-flight `Decoding` sequences first (preserving low ITL latency).
    /// 2. Fills remaining `max_step_tokens` budget with Chunked Prefill slices (`<= prefill_chunk_cap`) maintaining `M <= L - 1`!
    pub fn build_mixed_continuous_step(
        &mut self,
        max_step_tokens: usize,
        prefill_chunk_cap: usize,
        max_context_window: u32,
    ) -> CoreResult<Option<PackedIterationBatch>> {
        if self.active_pool.is_empty() && !self.preempted_pool.is_empty() {
            if let Some(resumed) = self.preempted_pool.pop_front() {
                self.active_pool.push_back(resumed);
            }
        }
        if self.active_pool.is_empty() {
            return Ok(None);
        }

        let budget = max_step_tokens.max(1);
        let chunk_cap = prefill_chunk_cap.max(1);
        let mut used_tokens = 0_usize;
        let mut packed_items: Vec<(SeqId, Vec<TokenId>, u32)> = Vec::new();
        let count = self.active_pool.len();
        let mut next_active = VecDeque::with_capacity(count);

        for mut seq in self.active_pool.drain(..) {
            if !seq.is_prefill_pending() && seq.remaining_decode_budget > 0 && used_tokens < budget
            {
                let start_pos = seq.materialized_pos as u32;
                packed_items.push((seq.seq_id, vec![seq.frontier_token], start_pos));
                seq.materialized_pos += 1;
                seq.remaining_decode_budget -= 1;
                used_tokens += 1;
                if seq.remaining_decode_budget > 0 {
                    next_active.push_back(seq);
                }
            } else if seq.is_prefill_pending() && used_tokens < budget {
                let target_m = seq.prompt_tokens.len() - 1;
                let rem_prefill = target_m - seq.materialized_pos;
                let take = rem_prefill.min(chunk_cap).min(budget - used_tokens);
                let slice =
                    seq.prompt_tokens[seq.materialized_pos..seq.materialized_pos + take].to_vec();
                let start_pos = seq.materialized_pos as u32;
                seq.materialized_pos += take;
                used_tokens += take;
                packed_items.push((seq.seq_id, slice, start_pos));
                next_active.push_back(seq);
            } else if seq.remaining_decode_budget > 0 || seq.is_prefill_pending() {
                next_active.push_back(seq);
            }
        }
        self.active_pool = next_active;

        if packed_items.is_empty() {
            return Ok(None);
        }
        let ver = self.batch_epoch;
        self.batch_epoch += 1;
        let batch = PackedIterationBatch::pack(ver, &packed_items, max_context_window)?;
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
}
