//! Single-owner continuous batching worker loop with bounded admission, independent
//! high-priority cancel/control channel, KV physical page reservation, submission receipts,
//! and strict slot-epoch result verification (`TV-04`, Audit Sections 4.1, 4.3, T07, T08).

use std::collections::{BTreeMap, HashMap, VecDeque};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{RequestId, TokenId};

/// Request submitted into the bounded admission queue of `ContinuousBatchWorker`.
#[derive(Clone, Debug)]
pub struct BatchWorkerRequest {
    pub request_id: RequestId,
    pub priority: u8,
    pub prompt_tokens: Vec<TokenId>,
    pub max_new_tokens: usize,
    pub eos_token_id: TokenId,
}

/// Per-row attribution captured immutably at device submission time (`Audit 4.3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowAttribution {
    pub row_idx: usize,
    pub slot_id: usize,
    pub slot_epoch: u64,
    pub request_id: RequestId,
    pub position_before: usize,
    pub planned_tokens: usize,
    pub is_decode: bool,
}

/// Immutable receipt owned by the worker for one in-flight device batch submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmissionReceipt {
    pub submission_id: u64,
    pub rows: Vec<RowAttribution>,
}

/// Per-row outcome returned by a device executor (supports `0..=N` tokens for speculative steps).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchRowOutcome {
    pub row_idx: usize,
    pub slot_id: usize,
    pub slot_epoch: u64,
    pub accepted_tokens: Vec<TokenId>,
    pub committed_state_len: usize,
    pub hit_eos: bool,
}

/// Device batch completion returned asynchronously or synchronously for a `SubmissionReceipt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchCompletion {
    pub submission_id: u64,
    pub outcomes: Vec<BatchRowOutcome>,
}

/// Observability trace proving real cross-request batching on the executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchExecutionTrace {
    pub submission_id: u64,
    pub distinct_requests: usize,
    pub total_rows: usize,
    pub total_tokens: usize,
}

/// Device batch execution contract implemented by real GPU adapters and `MockBatchExecutor`.
pub trait BatchStepExecutor {
    fn execute_batch(
        &mut self,
        receipt: &SubmissionReceipt,
        row_tokens: &[Vec<TokenId>],
    ) -> CoreResult<BatchCompletion>;
}

/// Configuration for `ContinuousBatchWorker` admission, KV paging, and step budgets.
#[derive(Clone, Copy, Debug)]
pub struct BatchWorkerConfig {
    pub max_slots: usize,
    pub max_queue_depth: usize,
    pub total_kv_pages: usize,
    pub page_size_tokens: usize,
    pub max_step_tokens: usize,
    pub prefill_chunk_cap: usize,
    pub output_queue_cap: usize,
}

impl Default for BatchWorkerConfig {
    fn default() -> Self {
        Self {
            max_slots: 8,
            max_queue_depth: 64,
            total_kv_pages: 256,
            page_size_tokens: 16,
            max_step_tokens: 256,
            prefill_chunk_cap: 128,
            output_queue_cap: 1024,
        }
    }
}

/// Terminal or live output state collected per request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestOutputState {
    pub request_id: RequestId,
    pub emitted_tokens: Vec<TokenId>,
    pub completed: bool,
    pub cancelled: bool,
    pub quarantined: bool,
}

#[derive(Clone, Debug)]
struct WorkerSlot {
    epoch: u64,
    request_id: RequestId,
    priority: u8,
    prompt_tokens: Vec<TokenId>,
    materialized_pos: usize,
    frontier_token: TokenId,
    generated: usize,
    max_new_tokens: usize,
    eos_token_id: TokenId,
    reserved_pages: usize,
    in_flight: bool,
    cancelled: bool,
}

impl WorkerSlot {
    fn is_prefill_pending(&self) -> bool {
        self.prompt_tokens.len() > 1 && self.materialized_pos < self.prompt_tokens.len() - 1
    }
}

/// Single-owner continuous batching coordinator separating bounded admission, independent
/// control/cancel processing, KV page budgets, and strict epoch-verified result commits.
pub struct ContinuousBatchWorker {
    cfg: BatchWorkerConfig,
    admission_queue: VecDeque<BatchWorkerRequest>,
    control_cancel_queue: VecDeque<RequestId>,
    slots: Vec<Option<WorkerSlot>>,
    slot_epochs: Vec<u64>,
    used_kv_pages: usize,
    next_submission_id: u64,
    in_flight_receipts: BTreeMap<u64, SubmissionReceipt>,
    outputs: HashMap<RequestId, RequestOutputState>,
    traces: Vec<BatchExecutionTrace>,
    decode_rr_cursor: usize,
    stale_drops_total: u64,
    duplicate_receipts_rejected: u64,
    malformed_batches_rejected: u64,
}

impl ContinuousBatchWorker {
    #[must_use]
    pub fn new(cfg: BatchWorkerConfig) -> Self {
        let max_slots = cfg.max_slots.max(1);
        Self {
            cfg: BatchWorkerConfig {
                max_slots,
                page_size_tokens: cfg.page_size_tokens.max(1),
                max_step_tokens: cfg.max_step_tokens.max(1),
                prefill_chunk_cap: cfg.prefill_chunk_cap.max(1),
                output_queue_cap: cfg.output_queue_cap.max(1),
                ..cfg
            },
            admission_queue: VecDeque::new(),
            control_cancel_queue: VecDeque::new(),
            slots: vec![None; max_slots],
            slot_epochs: vec![0; max_slots],
            used_kv_pages: 0,
            next_submission_id: 1,
            in_flight_receipts: BTreeMap::new(),
            outputs: HashMap::new(),
            traces: Vec::new(),
            decode_rr_cursor: 0,
            stale_drops_total: 0,
            duplicate_receipts_rejected: 0,
            malformed_batches_rejected: 0,
        }
    }

    /// Computes exact KV pages required (`prompt_len + max_new_tokens - 1`, Audit Section 4.2).
    #[must_use]
    pub fn required_kv_pages(&self, prompt_len: usize, max_new_tokens: usize) -> usize {
        let positions = prompt_len
            .saturating_add(max_new_tokens)
            .saturating_sub(1)
            .max(1);
        positions.div_ceil(self.cfg.page_size_tokens)
    }

    /// Submits a request into the bounded admission queue. Rejects immediately if queue is full
    /// or the single request can never fit into `total_kv_pages` (preventing head-of-line blocking).
    pub fn submit_request(&mut self, req: BatchWorkerRequest) -> CoreResult<()> {
        if req.prompt_tokens.is_empty() || req.max_new_tokens == 0 {
            return Err(CoreError::InvalidLayout(
                "request prompt_tokens and max_new_tokens must be non-empty",
            ));
        }
        let needed_pages = self.required_kv_pages(req.prompt_tokens.len(), req.max_new_tokens);
        if needed_pages > self.cfg.total_kv_pages {
            return Err(CoreError::ResourceExhausted(
                "single request exceeds total KV page capacity",
            ));
        }
        if self.admission_queue.len() >= self.cfg.max_queue_depth {
            return Err(CoreError::ResourceExhausted(
                "bounded admission queue is full",
            ));
        }
        self.outputs.insert(
            req.request_id,
            RequestOutputState {
                request_id: req.request_id,
                emitted_tokens: Vec::new(),
                completed: false,
                cancelled: false,
                quarantined: false,
            },
        );
        self.admission_queue.push_back(req);
        Ok(())
    }

    /// Enqueues a cancellation on the independent control channel (never blocked by admission queue).
    pub fn cancel_request(&mut self, request_id: RequestId) {
        self.control_cancel_queue.push_back(request_id);
    }

    /// Drains all pending control-channel cancellations immediately (`T08`).
    pub fn process_control_cancels(&mut self) -> usize {
        let mut processed = 0_usize;
        while let Some(req_id) = self.control_cancel_queue.pop_front() {
            processed += 1;
            if let Some(out) = self.outputs.get_mut(&req_id) {
                out.cancelled = true;
            }
            // Remove from waiting admission queue if not yet slotted.
            let before = self.admission_queue.len();
            self.admission_queue.retain(|r| r.request_id != req_id);
            if self.admission_queue.len() < before {
                continue;
            }
            // If active in a slot: free immediately when idle, or mark cancelled awaiting in-flight completion.
            for idx in 0..self.slots.len() {
                let should_release = match self.slots[idx].as_mut() {
                    Some(slot) if slot.request_id == req_id => {
                        slot.cancelled = true;
                        !slot.in_flight
                    }
                    _ => false,
                };
                if should_release {
                    self.release_slot(idx);
                }
            }
        }
        processed
    }

    /// Admits waiting requests into free slots whenever KV page budget allows.
    pub fn admit_pending_requests(&mut self) -> usize {
        let mut admitted = 0_usize;
        let mut deferred = VecDeque::new();
        while let Some(req) = self.admission_queue.pop_front() {
            let needed = self.required_kv_pages(req.prompt_tokens.len(), req.max_new_tokens);
            let free_slot = self.slots.iter().position(Option::is_none);
            if let Some(slot_id) = free_slot {
                if self.used_kv_pages + needed <= self.cfg.total_kv_pages {
                    self.slot_epochs[slot_id] = self.slot_epochs[slot_id].saturating_add(1);
                    let epoch = self.slot_epochs[slot_id];
                    let frontier_token = req.prompt_tokens.last().copied().unwrap_or(TokenId(0));
                    self.used_kv_pages += needed;
                    self.slots[slot_id] = Some(WorkerSlot {
                        epoch,
                        request_id: req.request_id,
                        priority: req.priority,
                        prompt_tokens: req.prompt_tokens,
                        materialized_pos: 0,
                        frontier_token,
                        generated: 0,
                        max_new_tokens: req.max_new_tokens,
                        eos_token_id: req.eos_token_id,
                        reserved_pages: needed,
                        in_flight: false,
                        cancelled: false,
                    });
                    admitted += 1;
                    continue;
                }
            }
            deferred.push_back(req);
        }
        self.admission_queue = deferred;
        admitted
    }

    fn release_slot(&mut self, slot_id: usize) {
        if let Some(slot) = self.slots[slot_id].take() {
            self.used_kv_pages = self.used_kv_pages.saturating_sub(slot.reserved_pages);
            // Advance epoch on release so any delayed completion for the vacated slot is rejected.
            self.slot_epochs[slot_id] = self.slot_epochs[slot_id].saturating_add(1);
        }
    }

    /// Builds and marks in-flight one Decode-first continuous batch submission (`TV-04` / `TV-05`).
    pub fn prepare_submission(&mut self) -> Option<(SubmissionReceipt, Vec<Vec<TokenId>>)> {
        self.process_control_cancels();
        self.admit_pending_requests();

        let n = self.slots.len();
        let rr_start = self.decode_rr_cursor % n;
        let mut decode_slots: Vec<(u8, usize, usize)> = Vec::new();
        let mut prefill_slots: Vec<(u8, usize)> = Vec::new();

        for (idx, slot_opt) in self.slots.iter().enumerate() {
            let Some(slot) = slot_opt else {
                continue;
            };
            if slot.in_flight || slot.cancelled {
                continue;
            }
            if let Some(out) = self.outputs.get(&slot.request_id) {
                if out.emitted_tokens.len() >= self.cfg.output_queue_cap {
                    continue; // Backpressure: pause scheduling when per-request output queue is full.
                }
            }
            if !slot.is_prefill_pending() && slot.generated < slot.max_new_tokens {
                let rotated = (idx + n - rr_start) % n;
                decode_slots.push((slot.priority, rotated, idx));
            } else if slot.is_prefill_pending() {
                prefill_slots.push((slot.priority, idx));
            }
        }
        decode_slots.sort_by_key(|&(p, rot, _)| (p, rot));
        prefill_slots.sort_by_key(|&(p, idx)| (p, idx));

        let mut used_tokens = 0_usize;
        let mut rows = Vec::new();
        let mut row_tokens = Vec::new();
        let mut decode_taken = 0_usize;

        for &(_, _, slot_id) in &decode_slots {
            if used_tokens >= self.cfg.max_step_tokens {
                break;
            }
            if let Some(slot) = self.slots[slot_id].as_mut() {
                slot.in_flight = true;
                rows.push(RowAttribution {
                    row_idx: rows.len(),
                    slot_id,
                    slot_epoch: slot.epoch,
                    request_id: slot.request_id,
                    position_before: slot.materialized_pos,
                    planned_tokens: 1,
                    is_decode: true,
                });
                row_tokens.push(vec![slot.frontier_token]);
                used_tokens += 1;
                decode_taken += 1;
            }
        }

        for &(_, slot_id) in &prefill_slots {
            if used_tokens >= self.cfg.max_step_tokens {
                break;
            }
            if let Some(slot) = self.slots[slot_id].as_mut() {
                let target_m = slot.prompt_tokens.len() - 1;
                let rem = target_m.saturating_sub(slot.materialized_pos);
                let take = rem
                    .min(self.cfg.prefill_chunk_cap)
                    .min(self.cfg.max_step_tokens - used_tokens);
                if take == 0 {
                    continue;
                }
                slot.in_flight = true;
                let slice = slot.prompt_tokens[slot.materialized_pos..slot.materialized_pos + take]
                    .to_vec();
                rows.push(RowAttribution {
                    row_idx: rows.len(),
                    slot_id,
                    slot_epoch: slot.epoch,
                    request_id: slot.request_id,
                    position_before: slot.materialized_pos,
                    planned_tokens: take,
                    is_decode: false,
                });
                row_tokens.push(slice);
                used_tokens += take;
            }
        }

        if rows.is_empty() {
            return None;
        }
        if decode_slots.len() > decode_taken {
            self.decode_rr_cursor = rr_start.wrapping_add(decode_taken.max(1));
        } else {
            self.decode_rr_cursor = 0;
        }
        let submission_id = self.next_submission_id;
        self.next_submission_id = self.next_submission_id.saturating_add(1);
        let receipt = SubmissionReceipt {
            submission_id,
            rows,
        };
        let distinct_requests = receipt.rows.len();
        self.traces.push(BatchExecutionTrace {
            submission_id,
            distinct_requests,
            total_rows: receipt.rows.len(),
            total_tokens: used_tokens,
        });
        self.in_flight_receipts
            .insert(submission_id, receipt.clone());
        Some((receipt, row_tokens))
    }

    /// Validates and commits a device completion atomically (`T07`).
    ///
    /// Rejects duplicate receipts, mismatched outcome counts, mismatched row/slot attributions,
    /// or out-of-range state lengths with ZERO partial commits. Stale-epoch or cancelled rows
    /// discard output safely and release slot resources once in-flight work completes.
    pub fn apply_completion(&mut self, completion: BatchCompletion) -> CoreResult<()> {
        let Some(receipt) = self
            .in_flight_receipts
            .get(&completion.submission_id)
            .cloned()
        else {
            self.duplicate_receipts_rejected = self.duplicate_receipts_rejected.saturating_add(1);
            return Err(CoreError::InvalidLayout(
                "unknown or duplicate batch submission receipt",
            ));
        };

        // Pre-validate every row BEFORE mutating any slot or request output (zero partial commit!).
        if completion.outcomes.len() != receipt.rows.len() {
            self.malformed_batches_rejected = self.malformed_batches_rejected.saturating_add(1);
            self.quarantine_submission(&receipt);
            return Err(CoreError::InvalidLayout(
                "batch completion row count mismatch",
            ));
        }
        for (expected, got) in receipt.rows.iter().zip(completion.outcomes.iter()) {
            if got.row_idx != expected.row_idx
                || got.slot_id != expected.slot_id
                || got.committed_state_len > expected.planned_tokens
            {
                self.malformed_batches_rejected = self.malformed_batches_rejected.saturating_add(1);
                self.quarantine_submission(&receipt);
                return Err(CoreError::InvalidLayout(
                    "batch completion row attribution or length mismatch",
                ));
            }
        }

        // Remove receipt once validated (prevents duplicate commit).
        self.in_flight_receipts.remove(&completion.submission_id);

        for (expected, got) in receipt.rows.iter().zip(completion.outcomes) {
            let current_epoch = self.slot_epochs.get(expected.slot_id).copied().unwrap_or(0);
            if got.slot_epoch != expected.slot_epoch || got.slot_epoch != current_epoch {
                self.stale_drops_total = self.stale_drops_total.saturating_add(1);
                continue;
            }
            let Some(slot) = self.slots[expected.slot_id].as_mut() else {
                self.stale_drops_total = self.stale_drops_total.saturating_add(1);
                continue;
            };
            if slot.epoch != got.slot_epoch || slot.request_id != expected.request_id {
                self.stale_drops_total = self.stale_drops_total.saturating_add(1);
                continue;
            }
            slot.in_flight = false;
            if slot.cancelled {
                self.release_slot(expected.slot_id);
                continue;
            }
            slot.materialized_pos += got.committed_state_len;
            let mut finished = false;
            if expected.is_decode {
                for tok in got.accepted_tokens {
                    if tok == slot.eos_token_id {
                        finished = true;
                        break;
                    }
                    if slot.generated < slot.max_new_tokens {
                        slot.generated += 1;
                        slot.frontier_token = tok;
                        if let Some(out) = self.outputs.get_mut(&slot.request_id) {
                            out.emitted_tokens.push(tok);
                        }
                    }
                    if slot.generated >= slot.max_new_tokens {
                        finished = true;
                        break;
                    }
                }
                if got.hit_eos {
                    finished = true;
                }
            }
            if finished {
                if let Some(out) = self.outputs.get_mut(&slot.request_id) {
                    out.completed = true;
                }
                self.release_slot(expected.slot_id);
            }
        }
        Ok(())
    }

    fn quarantine_submission(&mut self, receipt: &SubmissionReceipt) {
        self.in_flight_receipts.remove(&receipt.submission_id);
        for row in &receipt.rows {
            if let Some(out) = self.outputs.get_mut(&row.request_id) {
                out.quarantined = true;
            }
            if self.slots[row.slot_id]
                .as_ref()
                .is_some_and(|s| s.epoch == row.slot_epoch)
            {
                self.release_slot(row.slot_id);
            }
        }
    }

    /// Executes one full batch iteration synchronously through `executor`.
    pub fn step_once<E: BatchStepExecutor>(&mut self, executor: &mut E) -> CoreResult<bool> {
        let Some((receipt, row_tokens)) = self.prepare_submission() else {
            return Ok(false);
        };
        let completion = executor.execute_batch(&receipt, &row_tokens)?;
        self.apply_completion(completion)?;
        Ok(true)
    }

    #[must_use]
    pub fn used_kv_pages(&self) -> usize {
        self.used_kv_pages
    }

    #[must_use]
    pub fn in_flight_count(&self) -> usize {
        self.in_flight_receipts.len()
    }

    #[must_use]
    pub fn traces(&self) -> &[BatchExecutionTrace] {
        &self.traces
    }

    #[must_use]
    pub fn output(&self, request_id: RequestId) -> Option<&RequestOutputState> {
        self.outputs.get(&request_id)
    }

    #[must_use]
    pub fn stale_drops_total(&self) -> u64 {
        self.stale_drops_total
    }

    #[must_use]
    pub fn duplicate_receipts_rejected(&self) -> u64 {
        self.duplicate_receipts_rejected
    }

    #[must_use]
    pub fn malformed_batches_rejected(&self) -> u64 {
        self.malformed_batches_rejected
    }
}

/// Deterministic mock batch executor for verifying multi-request batching, cancellation,
/// epoch attribution, and serial parity without GPU hardware (`Audit Section 7`).
#[derive(Default)]
pub struct MockBatchExecutor {
    per_slot_acc: HashMap<(usize, u64), u32>,
}

impl BatchStepExecutor for MockBatchExecutor {
    fn execute_batch(
        &mut self,
        receipt: &SubmissionReceipt,
        row_tokens: &[Vec<TokenId>],
    ) -> CoreResult<BatchCompletion> {
        let mut outcomes = Vec::with_capacity(receipt.rows.len());
        for (row, toks) in receipt.rows.iter().zip(row_tokens.iter()) {
            let acc = self
                .per_slot_acc
                .entry((row.slot_id, row.slot_epoch))
                .or_insert(0);
            for &t in toks {
                *acc = acc.wrapping_mul(31).wrapping_add(t.0).wrapping_add(7);
            }
            let accepted_tokens = if row.is_decode {
                vec![TokenId((*acc % 1000) + 1)]
            } else {
                Vec::new()
            };
            outcomes.push(BatchRowOutcome {
                row_idx: row.row_idx,
                slot_id: row.slot_id,
                slot_epoch: row.slot_epoch,
                accepted_tokens,
                committed_state_len: toks.len(),
                hit_eos: false,
            });
        }
        Ok(BatchCompletion {
            submission_id: receipt.submission_id,
            outcomes,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn run_serial_baseline(prompt: Vec<TokenId>, max_new: usize) -> Vec<TokenId> {
        let mut worker = ContinuousBatchWorker::new(BatchWorkerConfig::default());
        let mut exec = MockBatchExecutor::default();
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(1),
                priority: 0,
                prompt_tokens: prompt,
                max_new_tokens: max_new,
                eos_token_id: TokenId(999_999),
            })
            .unwrap();
        while worker.step_once(&mut exec).unwrap() {}
        worker.output(RequestId(1)).unwrap().emitted_tokens.clone()
    }

    #[test]
    fn dual_request_concurrent_decode_and_chunked_prefill_matches_serial_baseline() {
        let prompt_a: Vec<TokenId> = (1..=4).map(TokenId).collect();
        let prompt_b: Vec<TokenId> = (100..=119).map(TokenId).collect();
        let baseline_a = run_serial_baseline(prompt_a.clone(), 6);
        let baseline_b = run_serial_baseline(prompt_b.clone(), 4);

        let mut worker = ContinuousBatchWorker::new(BatchWorkerConfig {
            max_slots: 4,
            max_queue_depth: 16,
            total_kv_pages: 64,
            page_size_tokens: 8,
            max_step_tokens: 6,
            prefill_chunk_cap: 5,
            output_queue_cap: 64,
        });
        let mut exec = MockBatchExecutor::default();

        // Admit A and finish its short prefill so A is actively Decoding when B arrives.
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(10),
                priority: 0,
                prompt_tokens: prompt_a,
                max_new_tokens: 6,
                eos_token_id: TokenId(999_999),
            })
            .unwrap();
        worker.step_once(&mut exec).unwrap(); // A prefill (3 tokens)

        // Now submit long-prompt B while A is generating.
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(20),
                priority: 1,
                prompt_tokens: prompt_b,
                max_new_tokens: 4,
                eos_token_id: TokenId(999_999),
            })
            .unwrap();
        while worker.step_once(&mut exec).unwrap() {}

        // Prove genuine cross-request batching occurred in at least one single executor call!
        assert!(
            worker.traces().iter().any(|t| t.distinct_requests >= 2),
            "expected at least one true multi-request batch forward"
        );
        assert_eq!(
            worker.output(RequestId(10)).unwrap().emitted_tokens,
            baseline_a
        );
        assert_eq!(
            worker.output(RequestId(20)).unwrap().emitted_tokens,
            baseline_b
        );
        assert_eq!(worker.used_kv_pages(), 0);
        assert_eq!(worker.in_flight_count(), 0);
    }

    #[test]
    fn t07_rejects_bad_count_bad_row_duplicate_and_stale_epoch_without_partial_commit() {
        let mut worker = ContinuousBatchWorker::new(BatchWorkerConfig::default());
        let mut exec = MockBatchExecutor::default();
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(1),
                priority: 0,
                prompt_tokens: vec![TokenId(5)],
                max_new_tokens: 3,
                eos_token_id: TokenId(999),
            })
            .unwrap();
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(2),
                priority: 0,
                prompt_tokens: vec![TokenId(6)],
                max_new_tokens: 3,
                eos_token_id: TokenId(999),
            })
            .unwrap();

        let (receipt, row_tokens) = worker.prepare_submission().unwrap();
        assert_eq!(receipt.rows.len(), 2);

        // 1. Wrong outcome count -> rejected with ZERO partial commit (neither req gets tokens).
        let bad_count = BatchCompletion {
            submission_id: receipt.submission_id,
            outcomes: vec![BatchRowOutcome {
                row_idx: 0,
                slot_id: receipt.rows[0].slot_id,
                slot_epoch: receipt.rows[0].slot_epoch,
                accepted_tokens: vec![TokenId(42)],
                committed_state_len: 1,
                hit_eos: false,
            }],
        };
        assert!(worker.apply_completion(bad_count).is_err());
        assert!(
            worker
                .output(RequestId(1))
                .unwrap()
                .emitted_tokens
                .is_empty()
        );
        assert!(
            worker
                .output(RequestId(2))
                .unwrap()
                .emitted_tokens
                .is_empty()
        );
        assert!(worker.output(RequestId(1)).unwrap().quarantined);
        assert_eq!(worker.used_kv_pages(), 0);
        assert_eq!(worker.malformed_batches_rejected(), 1);

        // 2. Duplicate receipt -> rejected cleanly.
        let valid_again = exec.execute_batch(&receipt, &row_tokens).unwrap();
        assert!(worker.apply_completion(valid_again).is_err());
        assert_eq!(worker.duplicate_receipts_rejected(), 1);

        // 3. Stale-epoch completion after cancel + slot reuse must be dropped without touching new slot!
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(3),
                priority: 0,
                prompt_tokens: vec![TokenId(7)],
                max_new_tokens: 2,
                eos_token_id: TokenId(999),
            })
            .unwrap();
        let (r3, t3) = worker.prepare_submission().unwrap();
        let mut stale_comp = exec.execute_batch(&r3, &t3).unwrap();
        stale_comp.outcomes[0].slot_epoch = stale_comp.outcomes[0].slot_epoch.saturating_sub(1);
        worker.apply_completion(stale_comp).unwrap();
        assert_eq!(worker.stale_drops_total(), 1);
        assert!(
            worker
                .output(RequestId(3))
                .unwrap()
                .emitted_tokens
                .is_empty()
        );
    }

    #[test]
    fn t08_saturated_admission_and_page_budget_still_processes_cancel_and_resumes() {
        let mut worker = ContinuousBatchWorker::new(BatchWorkerConfig {
            max_slots: 2,
            max_queue_depth: 1,
            total_kv_pages: 4,
            page_size_tokens: 8,
            max_step_tokens: 16,
            prefill_chunk_cap: 16,
            output_queue_cap: 32,
        });
        // Occupy all 4 KV pages with 2 active slots (each needs 2 pages: (12 + 4 - 1).div_ceil(8) = 2).
        for id in [1_u64, 2] {
            worker
                .submit_request(BatchWorkerRequest {
                    request_id: RequestId(id),
                    priority: 0,
                    prompt_tokens: (0..12).map(TokenId).collect(),
                    max_new_tokens: 4,
                    eos_token_id: TokenId(999),
                })
                .unwrap();
            assert_eq!(worker.admit_pending_requests(), 1);
        }
        assert_eq!(worker.used_kv_pages(), 4);

        // Fill bounded admission queue (capacity = 1).
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(3),
                priority: 0,
                prompt_tokens: (0..12).map(TokenId).collect(),
                max_new_tokens: 4,
                eos_token_id: TokenId(999),
            })
            .unwrap();
        // Next request is rejected because admission queue is full.
        assert!(matches!(
            worker.submit_request(BatchWorkerRequest {
                request_id: RequestId(4),
                priority: 0,
                prompt_tokens: vec![TokenId(1)],
                max_new_tokens: 2,
                eos_token_id: TokenId(999),
            }),
            Err(CoreError::ResourceExhausted(_))
        ));

        // Independent control channel MUST still accept and process cancellations for slots 1 & 2!
        worker.cancel_request(RequestId(1));
        worker.cancel_request(RequestId(2));
        assert_eq!(worker.process_control_cancels(), 2);
        assert_eq!(worker.used_kv_pages(), 0);

        // Waiting request 3 is now admitted and request 4 can be submitted cleanly!
        assert_eq!(worker.admit_pending_requests(), 1);
        assert_eq!(worker.used_kv_pages(), 2);
        worker
            .submit_request(BatchWorkerRequest {
                request_id: RequestId(4),
                priority: 0,
                prompt_tokens: vec![TokenId(1)],
                max_new_tokens: 2,
                eos_token_id: TokenId(999),
            })
            .unwrap();
        assert_eq!(worker.admit_pending_requests(), 1);
    }

    #[test]
    fn t11_long_soak_mixed_short_long_with_periodic_cancel_zero_leaks() {
        let mut worker = ContinuousBatchWorker::new(BatchWorkerConfig {
            max_slots: 6,
            max_queue_depth: 32,
            total_kv_pages: 96,
            page_size_tokens: 8,
            max_step_tokens: 32,
            prefill_chunk_cap: 16,
            output_queue_cap: 128,
        });
        let mut exec = MockBatchExecutor::default();
        let total_requests = 480_u64;
        let mut next_id = 1_u64;
        let mut cancelled_ids = Vec::new();

        while next_id <= total_requests
            || worker.used_kv_pages() > 0
            || worker.in_flight_count() > 0
        {
            // Submit a burst of mixed short (4-tok) and long (40-tok) requests whenever queue has room.
            while next_id <= total_requests {
                let prompt_len = if next_id % 5 == 0 { 40 } else { 4 };
                let max_new = if next_id % 3 == 0 { 6 } else { 3 };
                let req = BatchWorkerRequest {
                    request_id: RequestId(next_id),
                    priority: (next_id % 3) as u8,
                    prompt_tokens: (0..prompt_len)
                        .map(|k| TokenId((next_id as u32) * 100 + k as u32))
                        .collect(),
                    max_new_tokens: max_new,
                    eos_token_id: TokenId(999_999),
                };
                if worker.submit_request(req).is_err() {
                    break;
                }
                // Periodically cancel every 7th request to stress slot reuse & resource reclamation.
                if next_id % 7 == 0 {
                    worker.cancel_request(RequestId(next_id));
                    cancelled_ids.push(RequestId(next_id));
                }
                next_id += 1;
            }
            if !worker.step_once(&mut exec).unwrap() {
                break;
            }
            assert!(worker.used_kv_pages() <= 96);
        }

        // After full drain: zero leaked KV pages, zero in-flight receipts, zero malformed batches!
        assert_eq!(worker.used_kv_pages(), 0);
        assert_eq!(worker.in_flight_count(), 0);
        assert_eq!(worker.malformed_batches_rejected(), 0);
        assert!(worker.traces().iter().any(|t| t.distinct_requests >= 2));

        let mut completed_count = 0_usize;
        for id in 1..=total_requests {
            let out = worker.output(RequestId(id)).unwrap();
            assert!(!out.quarantined);
            if cancelled_ids.contains(&RequestId(id)) {
                assert!(out.cancelled);
            } else {
                assert!(out.completed);
                completed_count += 1;
            }
        }
        assert!(completed_count > 400);
    }
}
