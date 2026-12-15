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
use tensvode_model_core::{HiddenTapBuffer, HybridSecurityModel, LayerTapSpec};
use tensvode_model_ir::{
    EnvSnapshot, ExecutionPlan, ExecutionSite, HeadBundle, ObservedTensor, PendingStep,
    PlanExecutor, PlanReceipt, SiteStage, StateTxn, StepInputs, StepOutputs, TokenSelector,
    VerifiedGraph,
};
use tensvode_model_state::MaterializedModelState;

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
    verified: VerifiedGraph,
    plan: ExecutionPlan,
    receipt: PlanReceipt,
    model: Arc<HybridSecurityModel>,
    backend: Arc<dyn ComputeBackend>,
    committed_state: MaterializedModelState,
    staged_state: Option<(PendingStep, MaterializedModelState)>,
    heads: Vec<HeadBundle>,
    writebacks: Vec<ZeroInitWritebackRuntime>,
    total_lm_head_gemv_calls: u64,
    check_env_drift: bool,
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
        Self {
            verified,
            plan,
            receipt,
            model,
            backend,
            committed_state,
            staged_state: None,
            heads: Vec::new(),
            writebacks: Vec::new(),
            total_lm_head_gemv_calls: 0,
            check_env_drift: true,
        }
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
        Ok(local.outputs)
    }
    fn rollback(&mut self, pending: PendingStep) -> CoreResult<()> {
        self.check_pending(&pending)?;
        self.staged_state = None;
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

        // Build LayerTapSpec only when observers are declared (zero alloc when observers empty!)
        let mut capture_layers = Vec::new();
        let mut capture_final = false;
        let mut max_floats = 0_usize;
        for obs in &spec.observers {
            if obs.site_selector == "epilogue.post_mix_norm" {
                capture_final = true;
            } else if let Some(rest) = obs.site_selector.strip_prefix("layer.") {
                if let Ok(idx) = rest.parse::<usize>() {
                    capture_layers.push(idx);
                }
            }
            max_floats = max_floats.max(obs.max_total_bytes / 4);
        }

        let mut tap_buf = HiddenTapBuffer::default();
        let tap_spec = if !spec.observers.is_empty() {
            Some(LayerTapSpec {
                capture_final_norm: capture_final,
                capture_layers,
                max_capture_floats: max_floats.max(1),
            })
        } else {
            None
        };

        let mut ctx = ExecutionContext::eager();
        let compute_logits = self.plan.need_logits;
        let staged = self.model.forward_causal_staged_with_lm_option(
            &tokens,
            &self.committed_state,
            tap_spec.as_ref().map(|s| (s, &mut tap_buf)),
            compute_logits,
            self.backend.as_ref(),
            &mut ctx,
        )?;

        let lm_calls = if compute_logits {
            tokens.len() as u64
        } else {
            0
        };
        self.total_lm_head_gemv_calls = self.total_lm_head_gemv_calls.saturating_add(lm_calls);

        // Apply zero-initialized gated writeback (`gate == 0.0` => exact zero perturbation!)
        let mut final_hidden = staged.final_hidden.clone();
        let mut logits = if compute_logits {
            Some(staged.lm_logits.clone())
        } else {
            None
        };
        let mut hidden_modified = false;
        for wb in &self.writebacks {
            let g = inputs
                .control
                .as_ref()
                .map_or(wb.gate_scalar, |c| wb.gate_scalar * c.writeback_gate_scale);
            if g != 0.0 && !wb.delta_projection.is_empty() {
                let h_dim = self.model.config.hidden_dim;
                for tok_idx in 0..tokens.len() {
                    let base = tok_idx * h_dim;
                    for (d, &delta) in wb.delta_projection.iter().take(h_dim).enumerate() {
                        if let Some(slot) = final_hidden.get_mut(base + d) {
                            *slot += g * delta;
                        }
                    }
                }
                hidden_modified = true;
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

        // Collect bounded observer outputs honoring TokenSelector
        let h_dim = self.model.config.hidden_dim;
        let mut observed = Vec::with_capacity(spec.observers.len());
        let mut total_observed_bytes = 0_usize;
        for obs in &spec.observers {
            let raw_opt = if obs.site_selector == "epilogue.post_mix_norm" {
                Some(final_hidden.as_slice())
            } else if let Some(rest) = obs.site_selector.strip_prefix("layer.") {
                rest.parse::<usize>()
                    .ok()
                    .and_then(|idx| tap_buf.layer_activations.get(&idx).map(Vec::as_slice))
            } else {
                None
            };
            if let Some(raw) = raw_opt {
                let selected = apply_token_selector(raw, tokens.len(), h_dim, &obs.token_selector);
                let byte_len = selected.len() * std::mem::size_of::<f32>();
                total_observed_bytes = total_observed_bytes.saturating_add(byte_len);
                if byte_len > obs.max_single_bytes
                    || total_observed_bytes > obs.max_total_bytes
                    || total_observed_bytes > self.plan.total_tap_budget_bytes
                {
                    return Err(CoreError::compose(ComposeDiagnostic::new(
                        ComposeErrorCode::TapLimit,
                        &self.plan.semantic_digest,
                        Some(obs.id.clone()),
                        Some(obs.site_selector.clone()),
                        format!("<= {} bytes", obs.max_single_bytes),
                        format!("{byte_len} bytes"),
                        "narrow token_selector to LastValid or increase observer byte budget",
                    )));
                }
                observed.push(ObservedTensor {
                    observer_id: obs.id.clone(),
                    site: ExecutionSite {
                        node_id: obs.site_selector.clone(),
                        region_id: "cpu_ref".to_string(),
                        physical_layer: 0,
                        pass: 0,
                        visit: 0,
                        stage: if obs.site_selector == "epilogue.post_mix_norm" {
                            SiteStage::PostFinalNorm
                        } else {
                            SiteStage::BeforeVisit
                        },
                        tp_rank: None,
                    },
                    dtype: DType::FP32,
                    shape: vec![selected.len()],
                    data_f32: selected,
                });
            } else if obs.on_missing == tensvode_model_ir::MissingPolicy::Error {
                return Err(CoreError::InvalidLayout("required observer site missing"));
            }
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

/// Evaluates a linear (+ optional bias + temperature scaling) [`HeadBundle`] on a `[H]` feature vector.
pub fn eval_linear_head_bundle(head: &HeadBundle, feat: &[f32]) -> CoreResult<Vec<f32>> {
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
