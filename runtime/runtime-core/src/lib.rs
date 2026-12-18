//! `tensvode-runtime-core` — Unified `InferenceRuntime` integrating `KvCacheScheduler`,
//! `ContinuousBatchScheduler`, `RuntimeExecutor`, `RuntimeMetrics`, and `CancellationToken` lifecycle.

use std::sync::{Arc, Mutex};
use std::time::Instant;
use tensvode_backend_core::{ComputeBackend, ResidentDecodeSession};
use tensvode_backend_event::{ControllableEventTracker, TimelineId};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{ByteSize, DeviceId, SeqId};
use tensvode_decode_core::FinishReason;
use tensvode_kv_core::{
    CacheIsolationKey, PageShareEligibility, PublishedNodeRecord, RecurrentCheckpoint,
};
use tensvode_kv_scheduler::KvCacheScheduler;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_state::MaterializedModelState;
use tensvode_runtime_cancel::CancellationToken;
use tensvode_runtime_executor::{RESIDENT_MAX_SEQ_LEN, RuntimeExecutor};
use tensvode_runtime_metrics::RuntimeMetrics;
use tensvode_runtime_request::{
    ClassifyRequest, ClassifyResponse, EmbedRequest, EmbedResponse, GenerateRequest,
    GenerateResponse, RedactRequest, RedactResponse, RerankRequest, RerankResponse,
};
use tensvode_runtime_scheduler::{
    AdmissionConfig, ContinuousBatchScheduler, ScheduledTaskKind, SchedulerSnapshot,
};
use tensvode_runtime_worker::RuntimeWorkerPool;

const DEFAULT_HARD_MEMORY_LIMIT_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_MAX_ACTIVE_SEQUENCES: usize = 256;
const DEFAULT_STEP_TOKEN_BUDGET: usize = 32;
const DEFAULT_PREFILL_CHUNK_CAP: usize = 16;

fn default_scheduler_for_model(model: &HybridSecurityModel) -> ContinuousBatchScheduler {
    let kv_stride = model.config.num_kv_heads * model.config.head_dim;
    let per_token_kv_bytes = (kv_stride * 2 * std::mem::size_of::<f32>()).max(64);
    let config = AdmissionConfig {
        max_context_window: (model.config.max_context_window as usize).max(64),
        max_queue_depth: DEFAULT_MAX_ACTIVE_SEQUENCES,
        per_token_kv_bytes,
    };
    ContinuousBatchScheduler::new(config, ByteSize(DEFAULT_HARD_MEMORY_LIMIT_BYTES))
        .with_max_active_sequences(DEFAULT_MAX_ACTIVE_SEQUENCES)
}

struct ScheduledSlotGuard<'a> {
    runtime: &'a InferenceRuntime,
    seq_id: SeqId,
    released: bool,
}

impl<'a> ScheduledSlotGuard<'a> {
    const fn new(runtime: &'a InferenceRuntime, seq_id: SeqId) -> Self {
        Self {
            runtime,
            seq_id,
            released: false,
        }
    }

    fn complete(mut self) {
        self.released = true;
        if let Ok(mut sched) = self.runtime.batch_scheduler.lock() {
            let _ = sched.complete_sequence(self.seq_id);
        }
    }

    fn cancel_and_reclaim(mut self, cancel: &CancellationToken, t0: Instant) {
        self.released = true;
        if let Ok(mut sched) = self.runtime.batch_scheduler.lock() {
            let _ = sched.cancel_sequence(self.seq_id);
        }
        let reclaim_ns = (t0.elapsed().as_nanos() as u64).max(1);
        if let Some(c_ns) = cancel.cancelled_at_ns() {
            cancel.mark_resources_reclaimed(c_ns.saturating_add(reclaim_ns));
        }
        self.runtime
            .metrics
            .record_cancel_reclaim_latency(reclaim_ns);
    }
}

impl Drop for ScheduledSlotGuard<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            if let Ok(mut sched) = self.runtime.batch_scheduler.lock() {
                let _ = sched.cancel_sequence(self.seq_id);
            }
        }
    }
}

pub struct InferenceRuntime {
    model: Arc<HybridSecurityModel>,
    tokenizer: Arc<dyn Tokenizer>,
    #[cfg(not(test))]
    backend: Arc<dyn ComputeBackend>,
    #[cfg(test)]
    backend: Option<Arc<dyn ComputeBackend>>,
    resident_session: Option<Mutex<Box<dyn ResidentDecodeSession>>>,
    kv_scheduler: Mutex<KvCacheScheduler>,
    batch_scheduler: Mutex<ContinuousBatchScheduler>,
    base_cache_key: CacheIsolationKey,
    metrics: Arc<RuntimeMetrics>,
    workers: RuntimeWorkerPool,
}

impl InferenceRuntime {
    #[must_use]
    pub fn new(
        model: Arc<HybridSecurityModel>,
        tokenizer: Arc<dyn Tokenizer>,
        backend: Arc<dyn ComputeBackend>,
        kv_scheduler: KvCacheScheduler,
        base_cache_key: CacheIsolationKey,
        worker_threads: usize,
    ) -> Self {
        let batch_scheduler = default_scheduler_for_model(&model);
        let resident_session =
            match RuntimeExecutor::try_create_resident_session(&model, backend.as_ref()) {
                Ok(sess) => sess.map(Mutex::new),
                Err(err) => {
                    eprintln!(
                        "[tv-resident] backend={} init fell back to non-resident path: {err}",
                        backend.descriptor().name
                    );
                    None
                }
            };
        Self {
            model,
            tokenizer,
            #[cfg(not(test))]
            backend,
            #[cfg(test)]
            backend: Some(backend),
            resident_session,
            kv_scheduler: Mutex::new(kv_scheduler),
            batch_scheduler: Mutex::new(batch_scheduler),
            base_cache_key,
            metrics: Arc::new(RuntimeMetrics::new()),
            workers: RuntimeWorkerPool::new(worker_threads),
        }
    }

    /// Builds an `InferenceRuntime` with a caller-provided pre-built GPU-resident decode session
    /// (e.g., direct zero-FP32-inflation GGUF K-Quant CUDA session).
    #[must_use]
    pub fn new_with_resident_session(
        model: Arc<HybridSecurityModel>,
        tokenizer: Arc<dyn Tokenizer>,
        backend: Arc<dyn ComputeBackend>,
        kv_scheduler: KvCacheScheduler,
        base_cache_key: CacheIsolationKey,
        worker_threads: usize,
        resident_session: Box<dyn ResidentDecodeSession>,
    ) -> Self {
        let batch_scheduler = default_scheduler_for_model(&model);
        Self {
            model,
            tokenizer,
            #[cfg(not(test))]
            backend,
            #[cfg(test)]
            backend: Some(backend),
            resident_session: Some(Mutex::new(resident_session)),
            kv_scheduler: Mutex::new(kv_scheduler),
            batch_scheduler: Mutex::new(batch_scheduler),
            base_cache_key,
            metrics: Arc::new(RuntimeMetrics::new()),
            workers: RuntimeWorkerPool::new(worker_threads),
        }
    }

    /// Replaces the default `ContinuousBatchScheduler` with a custom-configured scheduler.
    #[must_use]
    pub fn with_scheduler(mut self, scheduler: ContinuousBatchScheduler) -> Self {
        self.batch_scheduler = Mutex::new(scheduler);
        self
    }

    /// Forks a new `InferenceRuntime` from an already-loaded base runtime, replacing ONLY the
    /// model weights & weight digest while reusing the existing `Arc<dyn Tokenizer>` and
    /// `Arc<dyn ComputeBackend>` with zero base-shard disk I/O or tokenizer re-parsing.
    #[must_use]
    pub fn clone_with_model(
        &self,
        model: Arc<HybridSecurityModel>,
        weights_digest_128: [u8; 16],
    ) -> Arc<Self> {
        let kv_stride = model.config.num_kv_heads * model.config.head_dim;
        let kv_sched =
            KvCacheScheduler::new(64, 16, kv_stride, model.config.has_recurrent_layers());
        let mut key = self.base_cache_key.clone();
        key.weights_digest_128 = weights_digest_128;
        Arc::new(Self::new(
            model,
            Arc::clone(&self.tokenizer),
            Arc::clone(self.backend()),
            kv_sched,
            key,
            1,
        ))
    }

    #[must_use]
    pub fn model(&self) -> &Arc<HybridSecurityModel> {
        &self.model
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Arc<dyn Tokenizer> {
        &self.tokenizer
    }

    #[cfg(not(test))]
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn ComputeBackend> {
        &self.backend
    }

    #[cfg(test)]
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn ComputeBackend> {
        match self.backend.as_ref() {
            Some(b) => b,
            None => unreachable!("test runtime constructed without hardware backend"),
        }
    }

    #[must_use]
    pub fn has_resident_session(&self) -> bool {
        self.resident_session.is_some()
    }

    /// Extracts the last-token `final_norm` hidden state directly from the GPU-resident decode
    /// session (`skip_lm_head`, zero CPU forward fallback). Returns `Ok(None)` if this runtime
    /// has no resident session or the session does not implement GPU hidden tap.
    pub fn try_resident_final_norm_hidden(
        &self,
        tokens: &[tensvode_core_types::TokenId],
    ) -> CoreResult<Option<Vec<f32>>> {
        let Some(ref session_mtx) = self.resident_session else {
            return Ok(None);
        };
        if tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "empty token sequence for resident final_norm hidden tap",
            ));
        }
        let ids: Vec<u32> = tokens.iter().map(|t| t.0).collect();
        let mut session = session_mtx
            .lock()
            .map_err(|_| CoreError::ResourceExhausted("resident_session mutex poisoned"))?;
        session.reset_kv();
        session.prefill_final_norm_hidden(&ids, 0)
    }

    /// Evaluates summed response token log-probability directly on the GPU-resident session
    /// (GPU prefill + GPU LM-head matmul + GPU log-softmax). Returns `Ok(None)` when no resident
    /// session is mounted or the session does not implement GPU logprob scoring.
    pub fn try_resident_score_sequence_logprob(
        &self,
        token_ids: &[u32],
        response_start_pos: usize,
    ) -> CoreResult<Option<f64>> {
        let Some(ref session_mtx) = self.resident_session else {
            return Ok(None);
        };
        let mut session = session_mtx
            .lock()
            .map_err(|_| CoreError::ResourceExhausted("resident_session mutex poisoned"))?;
        session.score_sequence_logprob(token_ids, response_start_pos)
    }

    #[must_use]
    pub fn metrics(&self) -> &Arc<RuntimeMetrics> {
        &self.metrics
    }

    /// Returns a point-in-time accounting snapshot from `ContinuousBatchScheduler`.
    #[must_use]
    pub fn scheduler_snapshot(&self) -> SchedulerSnapshot {
        match self.batch_scheduler.lock() {
            Ok(sched) => sched.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        }
    }

    /// Returns the number of currently active sequences holding scheduler slots.
    #[must_use]
    pub fn active_scheduled_sequences(&self) -> usize {
        match self.batch_scheduler.lock() {
            Ok(sched) => sched.active_scheduled_sequences(),
            Err(poisoned) => poisoned.into_inner().active_scheduled_sequences(),
        }
    }

    fn tick_scheduler_step(&self) -> CoreResult<()> {
        let mut sched = self
            .batch_scheduler
            .lock()
            .map_err(|_| CoreError::ResourceExhausted("batch_scheduler mutex poisoned"))?;
        let _ = sched.schedule_step(
            DEFAULT_STEP_TOKEN_BUDGET,
            DEFAULT_PREFILL_CHUNK_CAP,
            self.model.config.max_context_window,
        )?;
        Ok(())
    }

    fn release_unpublished_staging_page(&self, staging_page: tensvode_core_types::PageId) {
        if let Ok(mut kv) = self.kv_scheduler.lock() {
            let _ = kv.arena.release_lease(staging_page);
            let _ = kv.arena.free_and_zeroize(staging_page);
        }
    }

    pub fn generate_streaming<F>(
        &self,
        req: &GenerateRequest,
        cancel: &CancellationToken,
        mut on_delta: F,
    ) -> CoreResult<GenerateResponse>
    where
        F: FnMut(&str) -> CoreResult<()>,
    {
        self.metrics.record_submitted();
        let t0 = Instant::now();
        if cancel.is_cancelled() {
            let reclaim_ns = (t0.elapsed().as_nanos() as u64).max(1);
            if let Some(c_ns) = cancel.cancelled_at_ns() {
                cancel.mark_resources_reclaimed(c_ns.saturating_add(reclaim_ns));
            }
            self.metrics.record_cancel_reclaim_latency(reclaim_ns);
            return Err(CoreError::Cancelled(
                "request cancelled before scheduler admission",
            ));
        }

        let encoded = self.tokenizer.encode_bytes(&req.prompt, None)?;
        let domain_key = self.base_cache_key.with_domain(req.domain);

        // 1. Register sequence in ContinuousBatchScheduler with priority & capacity admission.
        let seq_id = {
            let mut sched = self
                .batch_scheduler
                .lock()
                .map_err(|_| CoreError::ResourceExhausted("batch_scheduler mutex poisoned"))?;
            match sched.admit_and_register_generate(
                req.priority,
                encoded.tokens.clone(),
                req.max_new_tokens,
            ) {
                Ok(id) => id,
                Err(e) => {
                    self.metrics.record_rejected_overload();
                    return Err(e);
                }
            }
        };
        let slot_guard = ScheduledSlotGuard::new(self, seq_id);

        // 2. Allocate staging page and check tenant-isolated Radix prefix match.
        let (staging_page, matched_len, restored_rec) = {
            let mut kv = self
                .kv_scheduler
                .lock()
                .map_err(|_| CoreError::ResourceExhausted("kv_scheduler mutex poisoned"))?;
            let page = match kv.allocate_staging_page(req.domain) {
                Ok(p) => p,
                Err(e) => {
                    self.metrics.record_rejected_overload();
                    return Err(e);
                }
            };
            let tl = TimelineId {
                device: DeviceId(0),
                generation: 1,
                queue: 0,
            };
            let tracker = ControllableEventTracker::new();
            let matched = match kv.match_prompt(&domain_key, &encoded.tokens, tl, &tracker) {
                Ok(m) => m,
                Err(e) => {
                    let _ = kv.arena.release_lease(page);
                    let _ = kv.arena.free_and_zeroize(page);
                    return Err(e);
                }
            };
            (page, matched.restored_len, matched.recurrent_snapshot)
        };
        self.metrics.record_admitted();

        let restored_state = None::<MaterializedModelState>;
        let _ = restored_rec;
        // Without a verified materialized state, do not claim restored tokens or bypass resident fast-path (`TV-02`).
        let verified_restored_len = restored_state
            .as_ref()
            .map_or(0, |s| s.materialized_len.min(matched_len));

        // 3. Initial prefill step-boundary scheduling tick (decoupled from text-delta callbacks, `TV-04`).
        if let Err(e) = self.tick_scheduler_step() {
            self.release_unpublished_staging_page(staging_page);
            return Err(e);
        }

        let mut step_delta = |delta: &str| -> CoreResult<()> {
            if cancel.is_cancelled() {
                return Err(CoreError::Cancelled(
                    "request cancelled during streaming generation",
                ));
            }
            on_delta(delta)
        };

        let exec_res = self.execute_generate_inner(
            req,
            &encoded.tokens,
            verified_restored_len,
            restored_state,
            cancel,
            &mut step_delta,
        );

        match exec_res {
            Ok((resp, final_mat, eligibility)) => {
                let actual_restored = resp.restored_prefix_tokens;
                let cold_prefill_cap = encoded.tokens.len().saturating_sub(1);
                let matched_capped = matched_len.min(cold_prefill_cap);
                let recomputed = matched_capped.saturating_sub(actual_restored);
                self.metrics.record_prefix_accounting(
                    matched_capped as u64,
                    actual_restored as u64,
                    actual_restored as u64,
                    recomputed as u64,
                );
                let was_cancelled =
                    cancel.is_cancelled() || resp.finish_reason == FinishReason::Cancelled;

                // Only publish to shared Radix tree if NOT tainted by StopString crop and NOT cancelled.
                if eligibility == PageShareEligibility::CleanShareable
                    && !was_cancelled
                    && final_mat.materialized_len > 0
                {
                    let pub_tokens = encoded.tokens
                        [..final_mat.materialized_len.min(encoded.tokens.len())]
                        .to_vec();
                    if !pub_tokens.is_empty() {
                        let rec_snap = if self.model.config.has_recurrent_layers() {
                            Some(RecurrentCheckpoint {
                                exact_prefix_len: pub_tokens.len(),
                                hidden_state: final_mat
                                    .recurrent_h
                                    .iter()
                                    .flat_map(|v| v.iter().copied())
                                    .collect(),
                            })
                        } else {
                            None
                        };
                        let exact_len = pub_tokens.len();
                        let mut published = false;
                        if let Ok(mut kv) = self.kv_scheduler.lock() {
                            if let Ok(Some(_)) = kv.publish_committed_page(
                                None,
                                domain_key,
                                PublishedNodeRecord {
                                    page_id: staging_page,
                                    domain: req.domain,
                                    tokens: pub_tokens,
                                    exact_prefix_len: exact_len,
                                    is_partial_public_tail: false,
                                    tail_zeroized_proven: true,
                                    eligibility,
                                    producer_ticket: None,
                                    recurrent_snapshot: rec_snap,
                                },
                            ) {
                                published = true;
                            }
                        }
                        if !published {
                            self.release_unpublished_staging_page(staging_page);
                        }
                    } else {
                        self.release_unpublished_staging_page(staging_page);
                    }
                } else {
                    self.release_unpublished_staging_page(staging_page);
                }

                if was_cancelled {
                    slot_guard.cancel_and_reclaim(cancel, t0);
                } else {
                    slot_guard.complete();
                    let total_us = t0.elapsed().as_micros() as u64;
                    let tpot_us = total_us / (resp.generated_token_count.max(1) as u64);
                    self.metrics.record_completion(total_us, tpot_us, true);
                }
                Ok(resp)
            }
            Err(e) => {
                self.release_unpublished_staging_page(staging_page);
                if cancel.is_cancelled() || matches!(e, CoreError::Cancelled(_)) {
                    slot_guard.cancel_and_reclaim(cancel, t0);
                }
                Err(e)
            }
        }
    }

    fn execute_generate_inner<F>(
        &self,
        req: &GenerateRequest,
        encoded_tokens: &[tensvode_core_types::TokenId],
        restored_len: usize,
        restored_state: Option<MaterializedModelState>,
        cancel: &CancellationToken,
        on_delta: &mut F,
    ) -> CoreResult<(
        GenerateResponse,
        MaterializedModelState,
        PageShareEligibility,
    )>
    where
        F: FnMut(&str) -> CoreResult<()>,
    {
        let seq_cap = std::env::var("TV_MAX_SEQ_LEN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(RESIDENT_MAX_SEQ_LEN);
        let yarn_enabled = std::env::var("TV_ROPE_YARN")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes"))
            || std::env::var("TV_ROPE_SCALE_FACTOR")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .is_some_and(|f| f > 1.0);
        let effective_max_ctx = if yarn_enabled {
            (self.model.config.max_context_window as usize).max(seq_cap)
        } else {
            self.model.config.max_context_window as usize
        };
        let resident_cap = effective_max_ctx.min(seq_cap);
        let resident_speculative_eligible = req.draft_k > 0
            && req.sampling.temperature <= 0.0
            && (req.sampling.repetition_penalty - 1.0).abs() <= f64::EPSILON;
        if (req.draft_k == 0 || resident_speculative_eligible)
            && restored_len == 0
            && encoded_tokens.len().saturating_add(req.max_new_tokens) <= resident_cap
        {
            if let Some(sess_mu) = self.resident_session.as_ref() {
                let mut sess = sess_mu
                    .lock()
                    .map_err(|_| CoreError::ResourceExhausted("resident_session mutex poisoned"))?;
                let resp = RuntimeExecutor::execute_generate_resident(
                    sess.as_mut(),
                    &self.model,
                    self.tokenizer.as_ref(),
                    req,
                    || cancel.check(),
                    on_delta,
                )?;
                let empty_mat = MaterializedModelState::empty(
                    self.model.gqa_blocks.len(),
                    self.model.recurrent_blocks.len(),
                    self.model.config.hidden_dim,
                );
                return Ok((resp, empty_mat, PageShareEligibility::CleanShareable));
            }
        }
        #[cfg(not(test))]
        {
            RuntimeExecutor::execute_generate(
                &self.model,
                self.tokenizer.as_ref(),
                self.backend.as_ref(),
                req,
                restored_len,
                restored_state,
                || cancel.check(),
                on_delta,
            )
        }
        #[cfg(test)]
        {
            if let Some(backend) = self.backend.as_ref() {
                RuntimeExecutor::execute_generate(
                    &self.model,
                    self.tokenizer.as_ref(),
                    backend.as_ref(),
                    req,
                    restored_len,
                    restored_state,
                    || cancel.check(),
                    on_delta,
                )
            } else {
                self.execute_generate_unit_test_fallback(req, encoded_tokens, cancel, on_delta)
            }
        }
    }

    fn admit_non_ar_task(
        &self,
        kind: ScheduledTaskKind,
        estimated_tokens: usize,
    ) -> CoreResult<ScheduledSlotGuard<'_>> {
        let seq_id = {
            let mut sched = self
                .batch_scheduler
                .lock()
                .map_err(|_| CoreError::ResourceExhausted("batch_scheduler mutex poisoned"))?;
            match sched.admit_and_register_task(kind, 0, estimated_tokens.max(1)) {
                Ok(id) => id,
                Err(e) => {
                    self.metrics.record_rejected_overload();
                    return Err(e);
                }
            }
        };
        self.metrics.record_admitted();
        Ok(ScheduledSlotGuard::new(self, seq_id))
    }

    pub fn classify(&self, req: &ClassifyRequest) -> CoreResult<ClassifyResponse> {
        self.metrics.record_submitted();
        let t0 = Instant::now();
        let est_tokens = req.payload.len().div_ceil(4).max(1);
        let slot_guard = self.admit_non_ar_task(ScheduledTaskKind::Classify, est_tokens)?;
        self.tick_scheduler_step()?;

        let res = self.execute_classify_inner(req);
        if res.is_ok() {
            slot_guard.complete();
            let total_us = t0.elapsed().as_micros() as u64;
            self.metrics.record_completion(total_us, total_us, true);
        }
        res
    }

    fn execute_classify_inner(&self, req: &ClassifyRequest) -> CoreResult<ClassifyResponse> {
        #[cfg(not(test))]
        {
            RuntimeExecutor::execute_classify(
                &self.model,
                self.tokenizer.as_ref(),
                self.backend.as_ref(),
                req,
            )
        }
        #[cfg(test)]
        {
            if let Some(backend) = self.backend.as_ref() {
                RuntimeExecutor::execute_classify(
                    &self.model,
                    self.tokenizer.as_ref(),
                    backend.as_ref(),
                    req,
                )
            } else {
                let encoded = self.tokenizer.encode_bytes(&req.payload, None)?;
                Ok(ClassifyResponse {
                    request_id: req.request_id,
                    predicted_label: 0,
                    calibrated_probabilities: vec![0.9, 0.1],
                    anomaly_score: 0.1,
                    is_anomalous: false,
                    truncation: tensvode_runtime_request::TruncationReport {
                        truncated: false,
                        original_tokens: encoded.tokens.len(),
                        effective_token_span: (0, encoded.tokens.len()),
                        windows_evaluated: 1,
                    },
                })
            }
        }
    }

    pub fn redact(&self, req: &RedactRequest) -> CoreResult<RedactResponse> {
        self.metrics.record_submitted();
        let t0 = Instant::now();
        let est_tokens = req.payload.len().div_ceil(4).max(1);
        let slot_guard = self.admit_non_ar_task(ScheduledTaskKind::Redact, est_tokens)?;
        self.tick_scheduler_step()?;

        let res = RuntimeExecutor::execute_redact(
            &self.model,
            self.tokenizer.as_ref(),
            self.backend().as_ref(),
            req,
        );
        if res.is_ok() {
            slot_guard.complete();
            let total_us = t0.elapsed().as_micros() as u64;
            self.metrics.record_completion(total_us, total_us, true);
        }
        res
    }

    pub fn embed(&self, req: &EmbedRequest) -> CoreResult<EmbedResponse> {
        self.metrics.record_submitted();
        let t0 = Instant::now();
        let est_tokens = req.payload.len().div_ceil(4).max(1);
        let slot_guard = self.admit_non_ar_task(ScheduledTaskKind::Embed, est_tokens)?;
        self.tick_scheduler_step()?;

        let res = RuntimeExecutor::execute_embed(
            &self.model,
            self.tokenizer.as_ref(),
            self.backend().as_ref(),
            req,
        );
        if res.is_ok() {
            slot_guard.complete();
            let total_us = t0.elapsed().as_micros() as u64;
            self.metrics.record_completion(total_us, total_us, true);
        }
        res
    }

    pub fn rerank(&self, req: &RerankRequest) -> CoreResult<RerankResponse> {
        self.metrics.record_submitted();
        let t0 = Instant::now();
        let total_bytes = req
            .query
            .len()
            .saturating_add(req.candidates.iter().map(Vec::len).sum());
        let est_tokens = total_bytes.div_ceil(4).max(1);
        let slot_guard = self.admit_non_ar_task(ScheduledTaskKind::Rerank, est_tokens)?;
        self.tick_scheduler_step()?;

        let res = RuntimeExecutor::execute_rerank(
            &self.model,
            self.tokenizer.as_ref(),
            self.backend().as_ref(),
            req,
        );
        if res.is_ok() {
            slot_guard.complete();
            let total_us = t0.elapsed().as_micros() as u64;
            self.metrics.record_completion(total_us, total_us, true);
        }
        res
    }

    pub fn shutdown_workers(&self) -> CoreResult<usize> {
        self.workers.shutdown_and_join()
    }

    #[cfg(test)]
    fn new_for_unit_test(
        model: Arc<HybridSecurityModel>,
        tokenizer: Arc<dyn Tokenizer>,
        kv_scheduler: KvCacheScheduler,
        base_cache_key: CacheIsolationKey,
        worker_threads: usize,
    ) -> Self {
        let batch_scheduler = default_scheduler_for_model(&model);
        Self {
            model,
            tokenizer,
            backend: None,
            resident_session: None,
            kv_scheduler: Mutex::new(kv_scheduler),
            batch_scheduler: Mutex::new(batch_scheduler),
            base_cache_key,
            metrics: Arc::new(RuntimeMetrics::new()),
            workers: RuntimeWorkerPool::new(worker_threads),
        }
    }

    #[cfg(test)]
    fn execute_generate_unit_test_fallback<F>(
        &self,
        req: &GenerateRequest,
        encoded_tokens: &[tensvode_core_types::TokenId],
        cancel: &CancellationToken,
        on_delta: &mut F,
    ) -> CoreResult<(
        GenerateResponse,
        MaterializedModelState,
        PageShareEligibility,
    )>
    where
        F: FnMut(&str) -> CoreResult<()>,
    {
        let mut text = String::new();
        let mut generated = 0_usize;
        let mut finish_reason = FinishReason::MaxNewTokens;
        for step in 0..req.max_new_tokens.max(1) {
            if cancel.is_cancelled() {
                finish_reason = FinishReason::Cancelled;
                break;
            }
            let piece = format!("t{step} ");
            if let Err(e) = on_delta(&piece) {
                if cancel.is_cancelled() || matches!(e, CoreError::Cancelled(_)) {
                    finish_reason = FinishReason::Cancelled;
                    break;
                }
                return Err(e);
            }
            text.push_str(&piece);
            generated += 1;
        }
        let mut mat = MaterializedModelState::empty(
            self.model.gqa_blocks.len(),
            self.model.recurrent_blocks.len(),
            self.model.config.hidden_dim,
        );
        mat.materialized_len = encoded_tokens.len();
        let resp = GenerateResponse {
            request_id: req.request_id,
            text,
            generated_token_count: generated,
            finish_reason,
            restored_prefix_tokens: 0,
            truncation: tensvode_runtime_request::TruncationReport {
                truncated: false,
                original_tokens: encoded_tokens.len(),
                effective_token_span: (0, encoded_tokens.len()),
                windows_evaluated: 1,
            },
        };
        Ok((resp, mat, PageShareEligibility::CleanShareable))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use tensvode_core_traits::EncodedInput;
    use tensvode_core_types::{ByteSpan, IsolationDomainId, RequestId, TokenId};
    use tensvode_decode_core::SamplingParams;
    use tensvode_runtime_request::LengthOverflowPolicy;

    struct ByteTestTokenizer;

    impl Tokenizer for ByteTestTokenizer {
        fn vocab_size(&self) -> usize {
            256
        }

        fn eos_token(&self) -> TokenId {
            TokenId(0)
        }

        fn bos_token(&self) -> Option<TokenId> {
            None
        }

        fn encode_bytes(
            &self,
            raw: &[u8],
            _as_utf8_text: Option<&str>,
        ) -> CoreResult<EncodedInput> {
            let mut tokens = Vec::with_capacity(raw.len().max(1));
            let mut byte_spans = Vec::with_capacity(raw.len().max(1));
            if raw.is_empty() {
                tokens.push(TokenId(1));
                byte_spans.push(ByteSpan {
                    start: 0,
                    end: 0,
                    utf8_boundary_aligned: true,
                });
            } else {
                for (i, &b) in raw.iter().enumerate() {
                    tokens.push(TokenId(u32::from(b).max(1)));
                    byte_spans.push(ByteSpan {
                        start: i,
                        end: i + 1,
                        utf8_boundary_aligned: true,
                    });
                }
            }
            Ok(EncodedInput { tokens, byte_spans })
        }

        fn token_bytes(&self, _token: TokenId) -> CoreResult<&[u8]> {
            Ok(b"a")
        }

        fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
            Ok(format!("decoded-{}", tokens.len()))
        }

        fn semantic_digest_64(&self) -> u64 {
            0x1234_5678_9ABC_DEF0
        }
    }

    fn build_test_runtime() -> InferenceRuntime {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(ByteTestTokenizer);
        let kv_stride = model.config.num_kv_heads * model.config.head_dim;
        let kv_sched =
            KvCacheScheduler::new(32, 16, kv_stride, model.config.has_recurrent_layers());
        let base_key = CacheIsolationKey {
            isolation_domain: IsolationDomainId::authorized_public(),
            weights_digest_128: [7_u8; 16],
            kv_layout_fingerprint: 16,
            tokenizer_digest_64: tokenizer.semantic_digest_64(),
            rope_config_digest_64: model.config.rope_theta.to_bits() as u64,
            adapter_stack_digest_128: [0_u8; 16],
        };
        InferenceRuntime::new_for_unit_test(model, tokenizer, kv_sched, base_key, 2)
    }

    fn sample_generate_request(id: u64, prompt: &[u8], max_new_tokens: usize) -> GenerateRequest {
        GenerateRequest {
            request_id: RequestId(id),
            domain: IsolationDomainId::authorized_public(),
            prompt: prompt.to_vec(),
            max_new_tokens,
            sampling: SamplingParams::default(),
            stop_strings: Vec::new(),
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::default_for_generate(),
            priority: 1,
        }
    }

    fn sample_classify_request(id: u64, payload: &[u8]) -> ClassifyRequest {
        ClassifyRequest {
            request_id: RequestId(id),
            payload: payload.to_vec(),
            overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
        }
    }

    #[test]
    fn concurrent_generate_and_classify_drain_scheduler_slots_to_zero() {
        let runtime = Arc::new(build_test_runtime());
        let num_gen = 3_usize;
        let num_cls = 3_usize;
        let gen_barrier = Arc::new(Barrier::new(num_gen));
        let peak_active = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::with_capacity(num_gen + num_cls);

        for i in 0..num_gen {
            let rt = Arc::clone(&runtime);
            let barrier = Arc::clone(&gen_barrier);
            let peak = Arc::clone(&peak_active);
            handles.push(thread::spawn(move || {
                let req = sample_generate_request(100 + i as u64, b"security alert prompt", 3);
                let cancel = CancellationToken::new();
                let mut synced = false;
                let resp = rt
                    .generate_streaming(&req, &cancel, |_delta| {
                        if !synced {
                            synced = true;
                            barrier.wait();
                            let active = rt.active_scheduled_sequences();
                            peak.fetch_max(active, Ordering::SeqCst);
                        }
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(resp.generated_token_count, 3);
                assert_eq!(resp.finish_reason, FinishReason::MaxNewTokens);
            }));
        }

        for i in 0..num_cls {
            let rt = Arc::clone(&runtime);
            handles.push(thread::spawn(move || {
                let req = sample_classify_request(200 + i as u64, b"GET /admin/login HTTP/1.1");
                let resp = rt.classify(&req).unwrap();
                assert_eq!(resp.request_id, RequestId(200 + i as u64));
            }));
        }

        for h in handles {
            h.join().unwrap();
        }

        assert!(peak_active.load(Ordering::SeqCst) >= num_gen);
        assert_eq!(runtime.active_scheduled_sequences(), 0);

        let snap = runtime.scheduler_snapshot();
        assert_eq!(snap.active_sequences, 0);
        assert_eq!(snap.offered_total, (num_gen + num_cls) as u64);
        assert_eq!(snap.admitted_total, (num_gen + num_cls) as u64);
        assert_eq!(snap.rejected_total, 0);
        assert_eq!(snap.completed_total, (num_gen + num_cls) as u64);
        assert_eq!(snap.cancelled_total, 0);
        assert_eq!(snap.used_memory_bytes, 0);
        assert!(snap.step_ticks_total >= (num_gen + num_cls) as u64);

        let goodput = runtime.metrics().snapshot_goodput();
        assert_eq!(goodput.submitted, (num_gen + num_cls) as u64);
        assert_eq!(goodput.admitted, (num_gen + num_cls) as u64);
        assert_eq!(goodput.rejected_overload, 0);
        assert_eq!(goodput.completed_within_slo, (num_gen + num_cls) as u64);

        let _ = runtime.shutdown_workers();
    }

    #[test]
    fn cancelled_in_flight_request_releases_slot_and_records_metrics() {
        let runtime = Arc::new(build_test_runtime());
        let req = sample_generate_request(301, b"streaming payload to cancel", 5);
        let cancel = CancellationToken::new();
        let mut observed_active = 0_usize;
        let mut deltas_seen = 0_usize;

        let resp = runtime
            .generate_streaming(&req, &cancel, |_delta| {
                deltas_seen += 1;
                observed_active = runtime.active_scheduled_sequences();
                if deltas_seen == 1 {
                    cancel.cancel(1_000);
                }
                Ok(())
            })
            .unwrap();

        assert_eq!(observed_active, 1);
        assert_eq!(resp.finish_reason, FinishReason::Cancelled);
        assert_eq!(runtime.active_scheduled_sequences(), 0);

        let snap = runtime.scheduler_snapshot();
        assert_eq!(snap.active_sequences, 0);
        assert_eq!(snap.offered_total, 1);
        assert_eq!(snap.admitted_total, 1);
        assert_eq!(snap.completed_total, 0);
        assert_eq!(snap.cancelled_total, 1);
        assert_eq!(snap.used_memory_bytes, 0);

        assert_eq!(runtime.metrics().cancelled_total.load(Ordering::Relaxed), 1);
        assert!(
            runtime
                .metrics()
                .max_cancel_reclaim_ns
                .load(Ordering::Relaxed)
                >= 1
        );
        assert!(cancel.cancel_to_reclaim_latency_ns().is_some());

        let _ = runtime.shutdown_workers();
    }

    #[test]
    fn scheduler_capacity_overload_rejects_cleanly_and_records_metrics() {
        let tight_scheduler =
            ContinuousBatchScheduler::new(AdmissionConfig::default(), ByteSize(64 * 1024 * 1024))
                .with_max_active_sequences(1);
        let runtime = Arc::new(build_test_runtime().with_scheduler(tight_scheduler));

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let rt1 = Arc::clone(&runtime);
        let entered1 = Arc::clone(&entered);
        let release1 = Arc::clone(&release);
        let holder = thread::spawn(move || {
            let req = sample_generate_request(401, b"occupy single slot", 2);
            let cancel = CancellationToken::new();
            let mut held = false;
            rt1.generate_streaming(&req, &cancel, |_delta| {
                if !held {
                    held = true;
                    entered1.wait();
                    release1.wait();
                }
                Ok(())
            })
            .unwrap()
        });

        // Wait until first request holds the sole scheduler slot.
        entered.wait();
        assert_eq!(runtime.active_scheduled_sequences(), 1);

        // Second request must be cleanly rejected with ResourceExhausted.
        let overflow_req = sample_classify_request(402, b"overflow classify request");
        let err = runtime.classify(&overflow_req).unwrap_err();
        assert!(matches!(err, CoreError::ResourceExhausted(_)));

        // Release first request and verify clean drain.
        release.wait();
        let resp = holder.join().unwrap();
        assert_eq!(resp.finish_reason, FinishReason::MaxNewTokens);
        assert_eq!(runtime.active_scheduled_sequences(), 0);

        let snap = runtime.scheduler_snapshot();
        assert_eq!(snap.offered_total, 2);
        assert_eq!(snap.admitted_total, 1);
        assert_eq!(snap.rejected_total, 1);
        assert_eq!(snap.completed_total, 1);
        assert_eq!(snap.active_sequences, 0);

        let goodput = runtime.metrics().snapshot_goodput();
        assert_eq!(goodput.submitted, 2);
        assert_eq!(goodput.admitted, 1);
        assert_eq!(goodput.rejected_overload, 1);
        assert_eq!(goodput.completed_within_slo, 1);

        let _ = runtime.shutdown_workers();
    }

    #[test]
    fn t03_prefix_index_hit_without_materialized_state_reports_zero_restored_and_tracks_recompute()
    {
        let runtime = build_test_runtime();
        let prompt = b"shared security prefix prompt body for audit t03";
        let req1 = sample_generate_request(501, prompt, 2);
        let cancel1 = CancellationToken::new();
        let r1 = runtime
            .generate_streaming(&req1, &cancel1, |_| Ok(()))
            .unwrap();
        assert_eq!(r1.restored_prefix_tokens, 0);

        // Second request hits the Radix index, but without a materialized KV/recurrent snapshot
        // it must fall back cleanly to cold prefill and report restored_prefix_tokens == 0.
        let req2 = sample_generate_request(502, prompt, 2);
        let cancel2 = CancellationToken::new();
        let r2 = runtime
            .generate_streaming(&req2, &cancel2, |_| Ok(()))
            .unwrap();
        assert_eq!(r2.restored_prefix_tokens, 0);
        assert_eq!(r1.text, r2.text);

        let pcache = runtime.metrics().snapshot_prefix_cache();
        assert_eq!(pcache.restored_tokens, 0);
        assert_eq!(pcache.skipped_prefill_tokens, 0);
        assert_eq!(pcache.recomputed_tokens, pcache.matched_tokens);
        let _ = runtime.shutdown_workers();
    }
}
