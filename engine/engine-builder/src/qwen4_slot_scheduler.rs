//! Multi-slot continuous batching scheduler with per-slot isolation and shared-weight batch decode.

use std::collections::VecDeque;
use std::sync::atomic::{Ordering, compiler_fence};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};

/// Default maximum number of concurrent decode slots sharing one model weight read per step.
pub const MAX_CONCURRENT_SLOTS: usize = 4;

/// Default per-slot recurrent/KV scratch state buffer length in `f32` elements.
pub const DEFAULT_STATE_BUFFER_FLOATS: usize = 64;

/// Lifecycle state of an active or queued slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotStatus {
    Pending,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
}

/// Request specification submitted to `MultiSlotBatchScheduler`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotRequestSpec {
    pub request_id: u64,
    pub domain_id: IsolationDomainId,
    pub prompt_tokens: Vec<TokenId>,
    pub max_new_tokens: usize,
    pub eos_token_id: TokenId,
    pub stop_token_ids: Vec<TokenId>,
    pub varloop_passes: Option<usize>,
}

/// Per-slot independent recurrent/KV state owned exclusively by one active request.
///
/// The state buffer is unconditionally zeroized on release and on `Drop` to enforce
/// strict multi-tenant isolation across slot reuse.
#[derive(Debug)]
pub struct ActiveSlotState {
    pub slot_index: usize,
    pub request_id: u64,
    pub domain_id: IsolationDomainId,
    pub state_buffer: Vec<f32>,
    pub pos: usize,
    pub generated: Vec<TokenId>,
    pub status: SlotStatus,
    pub max_new_tokens: usize,
    pub eos_token_id: TokenId,
    pub stop_token_ids: Vec<TokenId>,
    pub varloop_passes: Option<usize>,
    last_token: TokenId,
}

impl ActiveSlotState {
    fn new(slot_index: usize, spec: SlotRequestSpec, state_buffer_len: usize) -> CoreResult<Self> {
        let Some(&last_token) = spec.prompt_tokens.last() else {
            return Err(CoreError::InvalidLayout(
                "slot request prompt_tokens must not be empty",
            ));
        };
        Ok(Self {
            slot_index,
            request_id: spec.request_id,
            domain_id: spec.domain_id,
            state_buffer: vec![0.0_f32; state_buffer_len],
            pos: spec.prompt_tokens.len(),
            generated: Vec::with_capacity(spec.max_new_tokens.min(256)),
            status: SlotStatus::Prefilling,
            max_new_tokens: spec.max_new_tokens,
            eos_token_id: spec.eos_token_id,
            stop_token_ids: spec.stop_token_ids,
            varloop_passes: spec.varloop_passes,
            last_token,
        })
    }

    /// Overwrites the per-slot recurrent/KV buffer with zeros and emits a compiler fence
    /// so dead-store elimination cannot strip zeroization before slot release.
    pub fn zeroize_state(&mut self) {
        self.state_buffer.fill(0.0_f32);
        compiler_fence(Ordering::SeqCst);
    }

    /// Returns the last committed token driving the next decode step.
    #[must_use]
    pub const fn last_token(&self) -> TokenId {
        self.last_token
    }

    fn is_stop_token(&self, token: TokenId) -> bool {
        token == self.eos_token_id || self.stop_token_ids.contains(&token)
    }
}

impl Drop for ActiveSlotState {
    fn drop(&mut self) {
        self.zeroize_state();
    }
}

/// Borrowed view of one active `Decoding` slot passed into the shared-weight batch evaluator.
#[derive(Debug)]
pub struct SlotBatchInput<'a> {
    pub slot_index: usize,
    pub request_id: u64,
    pub domain_id: IsolationDomainId,
    pub token_id: TokenId,
    pub pos: usize,
    pub varloop_passes: Option<usize>,
    pub state_buffer: &'a mut [f32],
}

/// Summary of a completed or cancelled slot after its state buffer has been zeroized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletedSlotResult {
    pub request_id: u64,
    pub domain_id: IsolationDomainId,
    pub generated: Vec<TokenId>,
    pub final_status: SlotStatus,
    pub final_pos: usize,
}

/// Telemetry returned by each `step_shared_weight_batch` invocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchStepMetrics {
    pub active_batch_size: usize,
    pub tokens_generated: usize,
    pub weight_reads_saved: usize,
    pub amortized_speedup_factor: f64,
    pub slots_retired: usize,
    pub slots_admitted_next: usize,
}

/// Continuous batching scheduler managing up to `max_slots` concurrent requests.
///
/// All active `Decoding` slots are evaluated in a single shared-weight forward call,
/// amortizing model weight bandwidth across concurrent requests while maintaining
/// independent, zeroized-on-release per-slot recurrent/KV buffers.
#[derive(Debug)]
pub struct MultiSlotBatchScheduler {
    max_slots: usize,
    state_buffer_len: usize,
    slots: Vec<Option<ActiveSlotState>>,
    admission_queue: VecDeque<SlotRequestSpec>,
    completed: Vec<CompletedSlotResult>,
    total_weight_reads: usize,
    total_weight_reads_saved: usize,
    total_tokens_generated: usize,
    zeroized_releases: usize,
}

impl Default for MultiSlotBatchScheduler {
    fn default() -> Self {
        Self::new(MAX_CONCURRENT_SLOTS, DEFAULT_STATE_BUFFER_FLOATS)
    }
}

impl MultiSlotBatchScheduler {
    /// Creates a new scheduler with `max_slots` (clamped to at least 1) and per-slot state size.
    #[must_use]
    pub fn new(max_slots: usize, state_buffer_len: usize) -> Self {
        let cap = max_slots.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(None);
        }
        Self {
            max_slots: cap,
            state_buffer_len: state_buffer_len.max(1),
            slots,
            admission_queue: VecDeque::new(),
            completed: Vec::new(),
            total_weight_reads: 0,
            total_weight_reads_saved: 0,
            total_tokens_generated: 0,
            zeroized_releases: 0,
        }
    }

    /// Returns whether two isolation domains may share read-only immutable prefix caches.
    /// Mutable per-slot recurrent/KV buffers are NEVER shared across slots.
    #[must_use]
    pub const fn can_share_readonly_prefix(a: IsolationDomainId, b: IsolationDomainId) -> bool {
        a.is_public() || b.is_public() || a.raw() == b.raw()
    }

    /// Admits a request into any free slot immediately, or enqueues it in the FIFO admission
    /// queue if all `max_slots` are occupied.
    ///
    /// Returns the assigned slot index (`0..max_slots`) when admitted immediately, or
    /// `max_slots + queue_position` when queued for admission on a future step.
    pub fn admit_request(&mut self, req: SlotRequestSpec) -> CoreResult<usize> {
        if req.prompt_tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "request prompt_tokens must not be empty",
            ));
        }
        if self.contains_request_id(req.request_id) {
            return Err(CoreError::Config("duplicate request_id in slot scheduler"));
        }
        if req.max_new_tokens == 0 {
            self.completed.push(CompletedSlotResult {
                request_id: req.request_id,
                domain_id: req.domain_id,
                generated: Vec::new(),
                final_status: SlotStatus::Completed,
                final_pos: req.prompt_tokens.len(),
            });
            return Ok(0);
        }
        if let Some(slot_idx) = self.find_free_slot() {
            self.slots[slot_idx] =
                Some(ActiveSlotState::new(slot_idx, req, self.state_buffer_len)?);
            return Ok(slot_idx);
        }
        let queue_pos = self.admission_queue.len();
        self.admission_queue.push_back(req);
        Ok(self.max_slots + queue_pos)
    }

    /// Cancels an active or queued request, immediately zeroizing its per-slot state buffer
    /// if active and refilling the freed slot from the FIFO queue.
    pub fn cancel_request(&mut self, request_id: u64) -> bool {
        for slot_idx in 0..self.max_slots {
            if self.slots[slot_idx]
                .as_ref()
                .is_some_and(|s| s.request_id == request_id)
            {
                if let Some(mut state) = self.slots[slot_idx].take() {
                    state.status = SlotStatus::Cancelled;
                    let result = CompletedSlotResult {
                        request_id: state.request_id,
                        domain_id: state.domain_id,
                        generated: std::mem::take(&mut state.generated),
                        final_status: SlotStatus::Cancelled,
                        final_pos: state.pos,
                    };
                    state.zeroize_state();
                    self.zeroized_releases += 1;
                    drop(state);
                    self.completed.push(result);
                    let _ = self.refill_free_slots();
                    return true;
                }
            }
        }
        if let Some(pos) = self
            .admission_queue
            .iter()
            .position(|r| r.request_id == request_id)
        {
            if let Some(req) = self.admission_queue.remove(pos) {
                self.completed.push(CompletedSlotResult {
                    request_id: req.request_id,
                    domain_id: req.domain_id,
                    generated: Vec::new(),
                    final_status: SlotStatus::Cancelled,
                    final_pos: req.prompt_tokens.len(),
                });
                return true;
            }
        }
        false
    }

    /// Executes one continuous-batching decode step across all currently active `Decoding` slots.
    pub fn step_shared_weight_batch<F>(&mut self, mut batch_eval: F) -> CoreResult<BatchStepMetrics>
    where
        F: FnMut(&mut [SlotBatchInput<'_>]) -> CoreResult<Vec<TokenId>>,
    {
        for slot in self.slots.iter_mut().flatten() {
            if slot.status == SlotStatus::Prefilling {
                slot.status = SlotStatus::Decoding;
            }
        }

        let active_indices: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                s.as_ref()
                    .filter(|x| x.status == SlotStatus::Decoding)
                    .map(|_| i)
            })
            .collect();

        if active_indices.is_empty() {
            let admitted = self.refill_free_slots()?;
            return Ok(BatchStepMetrics {
                active_batch_size: 0,
                tokens_generated: 0,
                weight_reads_saved: 0,
                amortized_speedup_factor: 1.0,
                slots_retired: 0,
                slots_admitted_next: admitted,
            });
        }

        let sampled_tokens = {
            let mut active_inputs: Vec<SlotBatchInput<'_>> =
                Vec::with_capacity(active_indices.len());
            for slot in self.slots.iter_mut().flatten() {
                if slot.status == SlotStatus::Decoding {
                    active_inputs.push(SlotBatchInput {
                        slot_index: slot.slot_index,
                        request_id: slot.request_id,
                        domain_id: slot.domain_id,
                        token_id: slot.last_token,
                        pos: slot.pos,
                        varloop_passes: slot.varloop_passes,
                        state_buffer: slot.state_buffer.as_mut_slice(),
                    });
                }
            }
            let out = batch_eval(&mut active_inputs)?;
            if out.len() != active_inputs.len() {
                return Err(CoreError::InvalidLayout(
                    "batch_eval returned token count mismatched with active batch size",
                ));
            }
            out
        };

        let active_batch_size = active_indices.len();
        let mut slots_retired = 0usize;

        for (&slot_idx, &next_tok) in active_indices.iter().zip(sampled_tokens.iter()) {
            let should_retire = if let Some(slot) = self.slots[slot_idx].as_mut() {
                slot.generated.push(next_tok);
                slot.pos = slot.pos.saturating_add(1);
                slot.last_token = next_tok;
                slot.is_stop_token(next_tok) || slot.generated.len() >= slot.max_new_tokens
            } else {
                false
            };

            if should_retire {
                if let Some(mut finished) = self.slots[slot_idx].take() {
                    finished.status = SlotStatus::Completed;
                    let result = CompletedSlotResult {
                        request_id: finished.request_id,
                        domain_id: finished.domain_id,
                        generated: std::mem::take(&mut finished.generated),
                        final_status: SlotStatus::Completed,
                        final_pos: finished.pos,
                    };
                    finished.zeroize_state();
                    self.zeroized_releases += 1;
                    drop(finished);
                    self.completed.push(result);
                    slots_retired += 1;
                }
            }
        }

        let slots_admitted_next = self.refill_free_slots()?;
        let weight_reads_saved = active_batch_size.saturating_sub(1);
        let amortized_speedup_factor = active_batch_size as f64;

        self.total_weight_reads += 1;
        self.total_weight_reads_saved += weight_reads_saved;
        self.total_tokens_generated += active_batch_size;

        Ok(BatchStepMetrics {
            active_batch_size,
            tokens_generated: active_batch_size,
            weight_reads_saved,
            amortized_speedup_factor,
            slots_retired,
            slots_admitted_next,
        })
    }

    fn refill_free_slots(&mut self) -> CoreResult<usize> {
        let mut admitted = 0usize;
        while let Some(slot_idx) = self.find_free_slot() {
            let Some(next_req) = self.admission_queue.pop_front() else {
                break;
            };
            self.slots[slot_idx] = Some(ActiveSlotState::new(
                slot_idx,
                next_req,
                self.state_buffer_len,
            )?);
            admitted += 1;
        }
        Ok(admitted)
    }

    fn find_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    fn contains_request_id(&self, request_id: u64) -> bool {
        self.slots
            .iter()
            .flatten()
            .any(|s| s.request_id == request_id)
            || self
                .admission_queue
                .iter()
                .any(|r| r.request_id == request_id)
    }

    #[must_use]
    pub const fn max_slots(&self) -> usize {
        self.max_slots
    }
    #[must_use]
    pub fn active_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
    #[must_use]
    pub fn queued_len(&self) -> usize {
        self.admission_queue.len()
    }
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.active_slot_count() > 0 || !self.admission_queue.is_empty()
    }
    #[must_use]
    pub fn slot(&self, slot_index: usize) -> Option<&ActiveSlotState> {
        self.slots.get(slot_index).and_then(Option::as_ref)
    }
    #[must_use]
    pub fn completed_results(&self) -> &[CompletedSlotResult] {
        &self.completed
    }
    pub fn drain_completed(&mut self) -> Vec<CompletedSlotResult> {
        std::mem::take(&mut self.completed)
    }
    #[must_use]
    pub const fn total_weight_reads(&self) -> usize {
        self.total_weight_reads
    }
    #[must_use]
    pub const fn total_weight_reads_saved(&self) -> usize {
        self.total_weight_reads_saved
    }
    #[must_use]
    pub const fn total_tokens_generated(&self) -> usize {
        self.total_tokens_generated
    }
    #[must_use]
    pub const fn zeroized_releases(&self) -> usize {
        self.zeroized_releases
    }

    /// Cumulative amortized weight-bandwidth speedup (`total_tokens_generated / total_weight_reads`).
    #[must_use]
    pub fn cumulative_amortized_speedup(&self) -> f64 {
        if self.total_weight_reads == 0 {
            1.0
        } else {
            (self.total_tokens_generated as f64) / (self.total_weight_reads as f64)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn make_req(
        id: u64,
        tenant: u64,
        prompt_len: usize,
        max_new: usize,
        eos: u32,
        stops: &[u32],
    ) -> SlotRequestSpec {
        let domain_id = IsolationDomainId::try_private(tenant)
            .unwrap_or_else(IsolationDomainId::authorized_public);
        let prompt_tokens = (0..prompt_len)
            .map(|i| TokenId((id as u32) * 100 + (i as u32) + 1))
            .collect();
        SlotRequestSpec {
            request_id: id,
            domain_id,
            prompt_tokens,
            max_new_tokens: max_new,
            eos_token_id: TokenId(eos),
            stop_token_ids: stops.iter().copied().map(TokenId).collect(),
            varloop_passes: Some(2),
        }
    }

    #[test]
    fn four_concurrent_staggered_requests_complete_cleanly() {
        let mut sched = MultiSlotBatchScheduler::default();
        assert_eq!(sched.max_slots(), MAX_CONCURRENT_SLOTS);
        assert_eq!(
            sched
                .admit_request(make_req(1, 10, 3, 4, 999, &[]))
                .unwrap(),
            0
        );
        assert_eq!(
            sched
                .admit_request(make_req(2, 20, 2, 6, 999, &[203]))
                .unwrap(),
            1
        );

        let (mut step, mut eval_calls) = (0usize, 0usize);
        while sched.has_pending_work() {
            if step == 1 {
                assert_eq!(
                    sched
                        .admit_request(make_req(3, 30, 4, 5, 302, &[]))
                        .unwrap(),
                    2
                );
            } else if step == 2 {
                assert_eq!(
                    sched
                        .admit_request(make_req(4, 40, 1, 3, 999, &[]))
                        .unwrap(),
                    3
                );
            }
            let metrics = sched
                .step_shared_weight_batch(|inputs| {
                    eval_calls += 1;
                    Ok(inputs
                        .iter_mut()
                        .map(|inp| {
                            let g = inp.state_buffer[0] as u32 + 1;
                            inp.state_buffer[0] = g as f32;
                            TokenId((inp.request_id as u32) * 100 + g)
                        })
                        .collect())
                })
                .unwrap();
            assert!(metrics.active_batch_size >= 1);
            step += 1;
        }

        let results = sched.drain_completed();
        assert_eq!(results.len(), 4);
        assert_eq!(sched.zeroized_releases(), 4);
        assert_eq!(sched.total_tokens_generated(), 12);
        assert!(eval_calls <= 6);
        let find = |id: u64| results.iter().find(|r| r.request_id == id).unwrap();
        assert_eq!(
            find(1).generated,
            vec![TokenId(101), TokenId(102), TokenId(103), TokenId(104)]
        );
        assert_eq!(
            find(2).generated,
            vec![TokenId(201), TokenId(202), TokenId(203)]
        );
        assert_eq!(find(3).generated, vec![TokenId(301), TokenId(302)]);
        assert_eq!(
            find(4).generated,
            vec![TokenId(401), TokenId(402), TokenId(403)]
        );
        assert!(
            results
                .iter()
                .all(|r| r.final_status == SlotStatus::Completed)
        );
    }

    #[test]
    fn shared_weight_read_amortization_exceeds_2x_on_four_slots() {
        let mut sched = MultiSlotBatchScheduler::default();
        for id in 1..=4 {
            assert_eq!(
                sched
                    .admit_request(make_req(id, id, 2, 8, 9999, &[]))
                    .unwrap(),
                (id - 1) as usize
            );
        }
        let mut forward_calls = 0usize;
        while sched.has_pending_work() {
            let m = sched
                .step_shared_weight_batch(|inputs| {
                    forward_calls += 1;
                    assert_eq!(inputs.len(), 4);
                    Ok(inputs.iter().map(|i| TokenId(i.token_id.0 + 1)).collect())
                })
                .unwrap();
            assert_eq!(
                (
                    m.active_batch_size,
                    m.tokens_generated,
                    m.weight_reads_saved
                ),
                (4, 4, 3)
            );
            assert!(m.amortized_speedup_factor >= 2.0);
        }
        assert_eq!(
            (
                forward_calls,
                sched.total_tokens_generated(),
                sched.total_weight_reads_saved()
            ),
            (8, 32, 24)
        );
        assert!(sched.cumulative_amortized_speedup() >= 2.0);
        assert!((sched.cumulative_amortized_speedup() - 4.0).abs() < 1e-9);
    }

    #[test]
    fn strict_isolation_domain_and_zeroization_on_release_and_cancel() {
        let mut sched = MultiSlotBatchScheduler::new(4, 16);
        let d1 = IsolationDomainId::try_private(101).unwrap();
        let d2 = IsolationDomainId::try_private(202).unwrap();
        assert!(!MultiSlotBatchScheduler::can_share_readonly_prefix(d1, d2));
        assert!(MultiSlotBatchScheduler::can_share_readonly_prefix(
            IsolationDomainId::authorized_public(),
            d1
        ));

        sched
            .admit_request(make_req(1, 101, 2, 2, 9999, &[]))
            .unwrap();
        sched
            .admit_request(make_req(2, 202, 2, 5, 9999, &[]))
            .unwrap();
        sched
            .step_shared_weight_batch(|inputs| {
                for inp in inputs.iter_mut() {
                    inp.state_buffer.fill(inp.domain_id.raw() as f32);
                }
                Ok(vec![TokenId(10), TokenId(20)])
            })
            .unwrap();

        assert!(sched.cancel_request(2));
        assert_eq!(sched.zeroized_releases(), 1);
        assert!(sched.slot(1).is_none());

        let reused = sched
            .admit_request(make_req(3, 303, 2, 1, 9999, &[]))
            .unwrap();
        assert_eq!(reused, 1);
        assert!(
            sched
                .slot(reused)
                .unwrap()
                .state_buffer
                .iter()
                .all(|&v| v == 0.0)
        );

        sched
            .step_shared_weight_batch(|inputs| {
                for inp in inputs.iter() {
                    if inp.request_id == 1 {
                        assert!(inp.state_buffer.iter().all(|&v| (v - 101.0).abs() < 1e-6));
                    } else {
                        assert!(inp.state_buffer.iter().all(|&v| v == 0.0));
                    }
                }
                Ok(vec![TokenId(11), TokenId(31)])
            })
            .unwrap();

        assert_eq!(
            (sched.active_slot_count(), sched.zeroized_releases()),
            (0, 3)
        );
        let done = sched.drain_completed();
        assert_eq!(
            done.iter()
                .find(|r| r.request_id == 2)
                .unwrap()
                .final_status,
            SlotStatus::Cancelled
        );
    }

    #[test]
    fn queue_backpressure_and_automatic_refill_on_slot_finish() {
        let mut sched = MultiSlotBatchScheduler::default();
        assert_eq!(
            sched
                .admit_request(make_req(1, 1, 2, 1, 9999, &[]))
                .unwrap(),
            0
        );
        assert_eq!(
            sched
                .admit_request(make_req(2, 2, 2, 3, 9999, &[]))
                .unwrap(),
            1
        );
        assert_eq!(
            sched
                .admit_request(make_req(3, 3, 2, 3, 9999, &[]))
                .unwrap(),
            2
        );
        assert_eq!(
            sched
                .admit_request(make_req(4, 4, 2, 3, 9999, &[]))
                .unwrap(),
            3
        );
        assert_eq!(
            sched
                .admit_request(make_req(5, 5, 2, 2, 9999, &[]))
                .unwrap(),
            4
        );
        assert_eq!(
            sched
                .admit_request(make_req(6, 6, 2, 2, 9999, &[]))
                .unwrap(),
            5
        );
        assert_eq!((sched.active_slot_count(), sched.queued_len()), (4, 2));

        let m1 = sched
            .step_shared_weight_batch(|inputs| {
                Ok(inputs
                    .iter()
                    .map(|i| TokenId(i.request_id as u32))
                    .collect())
            })
            .unwrap();
        assert_eq!(
            (
                m1.active_batch_size,
                m1.slots_retired,
                m1.slots_admitted_next,
                sched.queued_len()
            ),
            (4, 1, 1, 1)
        );
        assert_eq!(sched.slot(0).unwrap().request_id, 5);
        assert_eq!(sched.slot(0).unwrap().status, SlotStatus::Prefilling);

        let m2 = sched
            .step_shared_weight_batch(|inputs| {
                let ids: Vec<u64> = inputs.iter().map(|i| i.request_id).collect();
                assert_eq!(ids, vec![5, 2, 3, 4]);
                Ok(inputs
                    .iter()
                    .map(|i| TokenId(i.request_id as u32))
                    .collect())
            })
            .unwrap();
        assert_eq!((m2.active_batch_size, m2.slots_retired), (4, 0));

        while sched.has_pending_work() {
            sched
                .step_shared_weight_batch(|inputs| {
                    Ok(inputs
                        .iter()
                        .map(|i| TokenId(i.request_id as u32))
                        .collect())
                })
                .unwrap();
        }
        let done = sched.drain_completed();
        assert_eq!(
            (
                done.len(),
                sched.zeroized_releases(),
                done[0].request_id,
                done[5].request_id
            ),
            (6, 6, 1, 6)
        );
    }

    #[test]
    fn rejects_invalid_requests_and_batch_eval_mismatch() {
        let mut sched = MultiSlotBatchScheduler::default();
        let empty = SlotRequestSpec {
            request_id: 1,
            domain_id: IsolationDomainId::authorized_public(),
            prompt_tokens: Vec::new(),
            max_new_tokens: 4,
            eos_token_id: TokenId(2),
            stop_token_ids: Vec::new(),
            varloop_passes: None,
        };
        assert!(matches!(
            sched.admit_request(empty),
            Err(CoreError::InvalidLayout(_))
        ));
        sched.admit_request(make_req(2, 1, 2, 0, 999, &[])).unwrap();
        assert_eq!(
            (sched.active_slot_count(), sched.completed_results().len()),
            (0, 1)
        );
        sched.admit_request(make_req(3, 1, 2, 4, 999, &[])).unwrap();
        assert!(matches!(
            sched.admit_request(make_req(3, 1, 2, 4, 999, &[])),
            Err(CoreError::Config(_))
        ));
        assert!(matches!(
            sched.step_shared_weight_batch(|_| Ok(Vec::new())),
            Err(CoreError::InvalidLayout(_))
        ));
    }
}
