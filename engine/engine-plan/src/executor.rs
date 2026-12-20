// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! Fine-grained CPU reference graph executor (`CpuGraphPlanExecutor`, `C09`) implementing
//! `PlanExecutor` and `StateTxn` with two-phase `stage -> commit / rollback`, internal
//! observation taps, read-only heads, zero-initialized gated writeback, and optional LM-head skip.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

// Unique across instances of this CPU adapter in one process. Never wrap.
static STEP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_dtype::DType;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_core::site_budget::TapBudgetLimits;
use tensvode_model_head::{
    BoundedDecisionRequest, JevMoRDecisionHead, LoopPassAwareWriteback, TV_COMPOSE_JEV_SCHEMA_V2,
    WritebackPassTracker, WritebackSiteId, apply_validated_gated_writeback,
};
use tensvode_model_ir::{
    EnvSnapshot, ExecutionPlan, ExecutionSite, HeadBundle, ObservedTensor, PendingStep,
    PlanExecutor, PlanReceipt, SiteStage, StateTxn, StepInputs, StepOutputs, TokenSelector,
    VerifiedGraph,
};
use tensvode_model_state::MaterializedModelState;

use crate::tap_runtime::{
    TapStepTelemetry, execute_step_with_tap_budget, observer_spec_to_tap_request,
};

static CPU_EXECUTOR_ID_SEQ: AtomicU64 = AtomicU64::new(1);

/// In-memory zero-init gated writeback parameters applied at a declared site.
#[derive(Clone, Debug)]
pub struct ZeroInitWritebackRuntime {
    pub writeback_id: String,
    pub target_site: String,
    pub gate_scalar: f32,
    pub delta_projection: Vec<f32>,
}

/// CPU fine-grained reference executor backed by a real [`HybridSecurityModel`] and
/// [`ComputeBackend`], guaranteeing exact identity recomposition equivalence and atomic rollback.
pub struct CpuGraphPlanExecutor {
    executor_id: u64,
    epoch: u64,
    verified: VerifiedGraph,
    plan: ExecutionPlan,
    receipt: PlanReceipt,
    model: Arc<HybridSecurityModel>,
    backend: Arc<dyn ComputeBackend>,
    committed_state: MaterializedModelState,
    staged_state: Option<(PendingStep, MaterializedModelState)>,
    heads: Vec<HeadBundle>,
    writebacks: Vec<ZeroInitWritebackRuntime>,
    pass_aware_writebacks: Vec<LoopPassAwareWriteback>,
    total_lm_head_gemv_calls: u64,
    check_env_drift: bool,
    probes_enabled: bool,
    tap_limits_override: Option<TapBudgetLimits>,
    last_tap_telemetry: TapStepTelemetry,
}

impl CpuGraphPlanExecutor {
    /// Constructs a new CPU reference graph executor from a verified graph, compiled plan,
    /// and concrete [`HybridSecurityModel`].
    #[must_use]
    pub fn new(
        verified: VerifiedGraph,
        plan: ExecutionPlan,
        receipt: PlanReceipt,
        model: Arc<HybridSecurityModel>,
        backend: Arc<dyn ComputeBackend>,
    ) -> Self {
        let committed_state = MaterializedModelState::empty(
            model.gqa_blocks.len(),
            model.recurrent_blocks.len(),
            model.config.hidden_dim,
        );
        let probes_enabled = !verified.spec().observers.is_empty();
        let executor_id = CPU_EXECUTOR_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        Self {
            executor_id,
            epoch: 0,
            verified,
            plan,
            receipt,
            model,
            backend,
            committed_state,
            staged_state: None,
            heads: Vec::new(),
            writebacks: Vec::new(),
            pass_aware_writebacks: Vec::new(),
            total_lm_head_gemv_calls: 0,
            check_env_drift: true,
            probes_enabled,
            tap_limits_override: None,
            last_tap_telemetry: TapStepTelemetry::default(),
        }
    }

    /// Unique runtime identity of this executor instance.
    #[must_use]
    pub const fn executor_id(&self) -> u64 {
        self.executor_id
    }

    /// Monotonic session transaction epoch incremented on commit/rollback/reset.
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Enables or disables observation probes (disabled guarantees 0 extra readback bytes).
    pub fn set_probes_enabled(&mut self, enabled: bool) {
        self.probes_enabled = enabled;
    }

    /// Overrides the pre-execution [`TapBudgetLimits`] enforced before staging each step.
    pub fn set_tap_budget_limits(&mut self, limits: TapBudgetLimits) {
        self.probes_enabled = limits.enabled;
        self.tap_limits_override = Some(limits);
    }

    /// Returns tap telemetry counters from the most recent staged step.
    #[must_use]
    pub const fn last_tap_telemetry(&self) -> TapStepTelemetry {
        self.last_tap_telemetry
    }

    /// Attaches a validated read-only [`HeadBundle`] (`tv-compose-head-v1`) to be evaluated on
    /// `epilogue.post_mix_norm`.
    pub fn attach_head_bundle(&mut self, head: HeadBundle) -> CoreResult<()> {
        head.validate_strict(&self.receipt.base_content_sha256)?;
        self.heads.push(head);
        Ok(())
    }

    /// Attaches a zero-initialized gated writeback runtime (`gate_scalar == 0.0` guarantees exact
    /// bit-for-bit parity with the unmodified model).
    pub fn attach_writeback(&mut self, wb: ZeroInitWritebackRuntime) {
        self.writebacks.push(wb);
    }

    /// Attaches a loop-pass-aware writeback routed strictly through [`apply_validated_gated_writeback`]
    /// at its declared [`WritebackSiteId`].
    pub fn attach_pass_aware_writeback(&mut self, wb: LoopPassAwareWriteback) {
        self.pass_aware_writebacks.push(wb);
    }

    /// Disables process env drift checking (useful in parallel unit tests mutating process env).
    pub fn set_env_drift_check(&mut self, enabled: bool) {
        self.check_env_drift = enabled;
    }

    /// Exposes the current committed [`MaterializedModelState`] for equivalence assertions.
    #[must_use]
    pub fn committed_state(&self) -> &MaterializedModelState {
        &self.committed_state
    }

    /// Total LM-head GEMV invocations executed so far (strictly `0` when `skipped_lm_head`).
    #[must_use]
    pub fn lm_head_gemv_calls(&self) -> u64 {
        self.total_lm_head_gemv_calls
    }
}

impl StateTxn for CpuGraphPlanExecutor {
    fn current_position(&self) -> usize {
        self.committed_state.materialized_len
    }

    fn commit(&mut self, pending: PendingStep) -> CoreResult<StepOutputs> {
        self.check_pending(&pending)?;
        let (local, state) = self
            .staged_state
            .take()
            .ok_or(CoreError::InvalidLayout("pending step disappeared"))?;
        self.committed_state = state;
        self.epoch = self.epoch.saturating_add(1);
        Ok(local.outputs)
    }
    fn rollback(&mut self, pending: PendingStep) -> CoreResult<()> {
        self.check_pending(&pending)?;
        self.staged_state = None;
        self.epoch = self.epoch.saturating_add(1);
        Ok(())
    }
}

impl CpuGraphPlanExecutor {
    fn check_pending(&self, ticket: &PendingStep) -> CoreResult<()> {
        if !self
            .staged_state
            .as_ref()
            .is_some_and(|(local, _)| local == ticket)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.plan.semantic_digest,
                None,
                Some("pending_step".to_string()),
                "active local step",
                ticket.step_id.to_string(),
                "use the unmodified ticket of this session",
            )));
        }
        Ok(())
    }
}

impl PlanExecutor for CpuGraphPlanExecutor {
    fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    fn receipt(&self) -> PlanReceipt {
        let mut r = self.receipt.clone();
        r.lm_head_gemv_calls = self.total_lm_head_gemv_calls;
        r
    }

    fn stage_step(&mut self, inputs: &StepInputs) -> CoreResult<PendingStep> {
        if self.check_env_drift {
            let live_env = EnvSnapshot::capture_from_process();
            self.plan
                .env_snapshot
                .verify_pinned_against(&live_env, &self.plan.semantic_digest)?;
        }
        if self.staged_state.is_some()
            || inputs.position_offset != self.committed_state.materialized_len
        {
            return Err(CoreError::InvalidLayout(
                "finish the active step and use the committed position",
            ));
        }
        if self.plan.effective_backend != "cpu" {
            return Err(CoreError::InvalidLayout(
                "CPU reference cannot execute a non-CPU receipt",
            ));
        }
        if inputs.token_ids.is_empty() {
            return Err(CoreError::InvalidLayout(
                "PlanExecutor::stage_step requires at least 1 token",
            ));
        }

        let tokens: Vec<TokenId> = inputs.token_ids.iter().copied().map(TokenId).collect();
        let spec = self.verified.spec();
        let compute_logits = self.plan.need_logits && !self.plan.skipped_lm_head;

        // Pre-execution TapBudgetPlanner validation BEFORE forward or buffer allocation (`A1.07`)!
        let (tap_requests, tap_limits) = if !self.probes_enabled || spec.observers.is_empty() {
            (Vec::new(), TapBudgetLimits::disabled())
        } else {
            let mut reqs = Vec::with_capacity(spec.observers.len());
            for obs in &spec.observers {
                reqs.push(observer_spec_to_tap_request(obs)?);
            }
            let limits = if let Some(ref custom) = self.tap_limits_override {
                custom.clone()
            } else {
                let cap = self.plan.total_tap_budget_bytes;
                let max_raw = cap.saturating_mul(tokens.len().max(1));
                TapBudgetLimits {
                    enabled: true,
                    max_raw_capture_bytes: max_raw,
                    max_device_pool_bytes: cap,
                    max_host_readback_bytes: cap,
                    max_async_inflight_bytes: cap,
                    max_global_bytes: max_raw.saturating_add(cap.saturating_mul(2)),
                }
            };
            (reqs, limits)
        };

        let (staged, tap_report) = execute_step_with_tap_budget(
            self.model.as_ref(),
            self.backend.as_ref(),
            &self.committed_state,
            &tokens,
            tokens.len(),
            &tap_requests,
            &tap_limits,
            compute_logits,
        )?;
        self.last_tap_telemetry = tap_report.telemetry;

        let lm_calls = if compute_logits {
            tokens.len() as u64
        } else {
            0
        };
        self.total_lm_head_gemv_calls = self.total_lm_head_gemv_calls.saturating_add(lm_calls);

        // Apply zero-initialized gated writebacks strictly via `apply_validated_gated_writeback`
        // matching the target `WritebackSiteId` (`gate == 0.0` => bit-exact identity).
        let mut final_hidden = staged.final_hidden.clone();
        let mut logits = if compute_logits {
            Some(staged.lm_logits.clone())
        } else {
            None
        };
        let mut hidden_modified = false;
        let h_dim = self.model.config.hidden_dim;
        let epilogue_site = WritebackSiteId {
            layer: self
                .model
                .gqa_blocks
                .len()
                .saturating_add(self.model.recurrent_blocks.len())
                .saturating_sub(1),
            pass: 0,
            site_name: "epilogue.post_mix_norm".to_string(),
        };
        let gate_scale = inputs
            .control
            .as_ref()
            .map_or(1.0_f32, |c| c.writeback_gate_scale);
        for wb in &self.writebacks {
            let g = wb.gate_scalar * gate_scale;
            if wb.delta_projection.is_empty() {
                continue;
            }
            let target_site = WritebackSiteId {
                layer: epilogue_site.layer,
                pass: 0,
                site_name: if wb.target_site.is_empty() {
                    "epilogue.post_mix_norm".to_string()
                } else {
                    wb.target_site.clone()
                },
            };
            if target_site == epilogue_site {
                let mut delta_h = vec![0.0_f32; h_dim];
                for (dst, &src) in delta_h.iter_mut().zip(wb.delta_projection.iter()) {
                    *dst = src;
                }
                for tok_idx in 0..tokens.len() {
                    let base = tok_idx * h_dim;
                    apply_validated_gated_writeback(
                        &mut final_hidden[base..base + h_dim],
                        &delta_h,
                        g,
                        &target_site,
                        &epilogue_site,
                    )?;
                }
                if g != 0.0 {
                    hidden_modified = true;
                }
            }
        }
        // Reset pass tracker per token so `pass_only_once` applies at most once per (token, site)
        // instead of skipping tokens 1..N across a batch (J20).
        for tok_idx in 0..tokens.len() {
            let mut pass_tracker = WritebackPassTracker::new();
            let base = tok_idx * h_dim;
            for wb in &self.pass_aware_writebacks {
                let applied = pass_tracker.try_apply(
                    wb,
                    &mut final_hidden[base..base + h_dim],
                    &epilogue_site,
                    gate_scale,
                )?;
                if applied && wb.gate_scalar * gate_scale != 0.0 {
                    hidden_modified = true;
                }
            }
        }
        if hidden_modified && compute_logits {
            let mut ctx2 = ExecutionContext::eager();
            let recomputed = self.model.heads.lm_logits(
                &final_hidden,
                tokens.len(),
                self.backend.as_ref(),
                &mut ctx2,
            )?;
            logits = Some(recomputed);
        }

        // Convert planned & captured tap records into `ObservedTensor`s with exact site metadata.
        let h_dim = self.model.config.hidden_dim;
        let mut observed = Vec::with_capacity(tap_report.captures.len());
        for cap in tap_report.captures {
            let data_f32 = if hidden_modified && cap.site.root == "epilogue" {
                crate::tap_runtime::apply_site_token_selector(
                    &final_hidden,
                    tokens.len(),
                    tokens.len(),
                    h_dim,
                    cap.site.token_selector,
                )?
            } else {
                cap.data_f32
            };
            observed.push(ObservedTensor {
                observer_id: cap.observer_id,
                site: ExecutionSite {
                    node_id: cap.site.base_site_key(),
                    region_id: "cpu_ref".to_string(),
                    physical_layer: cap.site.physical_layer.unwrap_or(0),
                    pass: cap.site.pass,
                    visit: cap.site.visit,
                    stage: if cap.site.root == "epilogue" {
                        SiteStage::PostFinalNorm
                    } else {
                        SiteStage::BeforeVisit
                    },
                    tp_rank: cap.site.tp_rank,
                },
                dtype: DType::FP32,
                shape: vec![data_f32.len()],
                data_f32,
            });
        }

        // Evaluate attached read-only HeadBundles on LastValid `epilogue.post_mix_norm`
        let last_hidden = apply_token_selector(
            &final_hidden,
            tokens.len(),
            h_dim,
            &TokenSelector::LastValid,
        );
        let mut named_outputs = BTreeMap::new();
        for head in &self.heads {
            let scores = eval_linear_head_bundle(head, &last_hidden)?;
            named_outputs.insert(head.bundle_id.clone(), scores);
        }

        // Stage next MaterializedModelState without mutating `self.committed_state`!
        let next_state = staged.commit_at_slot(
            &self.committed_state,
            tokens.len() - 1,
            self.model.config.num_kv_heads,
            self.model.config.head_dim,
        )?;
        let staged_pos = next_state.materialized_len;
        let mut step_id = STEP_SEQUENCE.load(Ordering::Relaxed);
        loop {
            let next = step_id
                .checked_add(1)
                .ok_or(CoreError::InvalidLayout("CPU step id exhausted"))?;
            match STEP_SEQUENCE.compare_exchange_weak(
                step_id,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => step_id = current,
            }
        }
        let pending = PendingStep {
            step_id,
            staged_pos,
            outputs: StepOutputs {
                logits,
                final_hidden: if self.plan.need_final_hidden {
                    Some(final_hidden)
                } else {
                    None
                },
                named_outputs,
                observed,
                lm_head_gemv_calls: lm_calls,
            },
        };
        // Reference implementation keeps authoritative outputs locally. A native
        // adapter should use an opaque non-forgeable handle instead of this clone.
        self.staged_state = Some((pending.clone(), next_state));
        Ok(pending)
    }

    fn commit_step(&mut self, pending: PendingStep) -> CoreResult<StepOutputs> {
        self.commit(pending)
    }

    fn rollback_step(&mut self, pending: PendingStep) -> CoreResult<()> {
        self.rollback(pending)
    }

    fn reset_session(&mut self, _loop_passes: Option<usize>) -> CoreResult<()> {
        self.staged_state = None;
        self.epoch = self.epoch.saturating_add(1);
        self.committed_state = MaterializedModelState::empty(
            self.model.gqa_blocks.len(),
            self.model.recurrent_blocks.len(),
            self.model.config.hidden_dim,
        );
        Ok(())
    }
}

/// Applies [`TokenSelector`] over a flattened `[seq_len, hidden_dim]` activation tensor.
#[must_use]
pub fn apply_token_selector(
    flat: &[f32],
    seq_len: usize,
    hidden_dim: usize,
    selector: &TokenSelector,
) -> Vec<f32> {
    if seq_len == 0 || hidden_dim == 0 || flat.len() < seq_len * hidden_dim {
        return flat.to_vec();
    }
    match selector {
        TokenSelector::LastValid => {
            let start = (seq_len - 1) * hidden_dim;
            flat[start..start + hidden_dim].to_vec()
        }
        TokenSelector::Range { start, end } => {
            let s = (*start).min(seq_len);
            let e = (*end).min(seq_len).max(s);
            flat[s * hidden_dim..e * hidden_dim].to_vec()
        }
        TokenSelector::MeanPool => {
            let mut acc = vec![0.0_f32; hidden_dim];
            let inv = 1.0 / (seq_len as f32);
            for t in 0..seq_len {
                let row = &flat[t * hidden_dim..(t + 1) * hidden_dim];
                for (a, &v) in acc.iter_mut().zip(row.iter()) {
                    *a += v * inv;
                }
            }
            acc
        }
    }
}

/// Evaluates a linear (`tv-compose-head-v1`) or Mixture-of-Readouts (`tv-compose-jev-v2`)
/// [`HeadBundle`] on a `[H]` feature vector.
pub fn eval_linear_head_bundle(head: &HeadBundle, feat: &[f32]) -> CoreResult<Vec<f32>> {
    if head.schema == TV_COMPOSE_JEV_SCHEMA_V2 {
        let mor = JevMoRDecisionHead::from_head_bundle(head)?;
        let out = mor.prejudge_bounded(feat, &BoundedDecisionRequest::default())?;
        return Ok(out.probs);
    }
    let weight = head
        .tensors
        .iter()
        .find(|t| t.name == "weight" || t.name.ends_with(".weight"))
        .ok_or(CoreError::InvalidLayout("HeadBundle missing weight tensor"))?;
    if weight.shape.len() != 2 {
        return Err(CoreError::InvalidLayout(
            "HeadBundle weight tensor must be rank-2 [out_dim, in_dim]",
        ));
    }
    let out_dim = weight.shape[0];
    let in_dim = weight.shape[1];
    if feat.len() != in_dim {
        return Err(CoreError::InvalidLayout(
            "HeadBundle input feature dimension mismatch",
        ));
    }
    let bias = head
        .tensors
        .iter()
        .find(|t| t.name == "bias" || t.name.ends_with(".bias"));
    let inv_temp = 1.0 / head.calibration_temp.max(1e-6);
    let mut out = vec![0.0_f32; out_dim];
    for (o, dst) in out.iter_mut().enumerate() {
        let row = &weight.values[o * in_dim..(o + 1) * in_dim];
        let mut sum = 0.0_f32;
        for (&w, &x) in row.iter().zip(feat.iter()) {
            sum += w * x;
        }
        if let Some(b) = bias {
            if let Some(&bv) = b.values.get(o) {
                sum += bv;
            }
        }
        *dst = sum * inv_temp;
    }
    Ok(out)
}
