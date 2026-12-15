//! Unforgeable opaque step handles (`StepHandle`) and transactional speculative accept
//! (`stage_step` -> `commit_prefix` / `abort_step`) with bit-exact token-by-token parity
//! across KV, SWA ring, short-conv, GDN, Mamba, and sampler RNG state (`A1.06`).
//!
//! Resolves audit findings `S08`, `S09`, and `F05`:
//! - `StepHandle` has private fields and a crate-private constructor so callers can never
//!   forge, mutate, or cross-bind a ticket.
//! - Every handle is bound to `(executor_id, session_id, tenant, isolation_domain,
//!   snapshot_digest, position, epoch, accepted_len, device_event_id)`.
//! - Any rejected `commit_prefix`, `abort_step`, or re-entrant `stage_step` leaves an active
//!   valid pending ticket and committed session state completely untouched.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_ir::sha256_hex;
use tensvode_model_state::MaterializedModelState;

static NEXT_EXECUTOR_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STEP_NONCE: AtomicU64 = AtomicU64::new(1);
static NEXT_DEVICE_EVENT_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_monotonic(counter: &AtomicU64, err_msg: &'static str) -> CoreResult<u64> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let next = cur
            .checked_add(1)
            .ok_or(CoreError::ResourceExhausted(err_msg))?;
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(cur),
            Err(observed) => cur = observed,
        }
    }
}

/// Unforgeable opaque step transaction ticket (`A1.06`).
///
/// External crates can inspect bound metadata via read-only accessors but cannot construct,
/// clone, or mutate any field of `StepHandle`.
#[derive(Debug, PartialEq, Eq)]
pub struct StepHandle {
    executor_id: u64,
    session_id: u64,
    tenant: String,
    isolation_domain: String,
    snapshot_digest: String,
    position: usize,
    epoch: u64,
    draft_len: usize,
    accepted_len: Option<usize>,
    device_event_id: u64,
    nonce: u64,
}

impl StepHandle {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        executor_id: u64,
        session_id: u64,
        tenant: String,
        isolation_domain: String,
        snapshot_digest: String,
        position: usize,
        epoch: u64,
        draft_len: usize,
        accepted_len: Option<usize>,
        device_event_id: u64,
        nonce: u64,
    ) -> Self {
        Self {
            executor_id,
            session_id,
            tenant,
            isolation_domain,
            snapshot_digest,
            position,
            epoch,
            draft_len,
            accepted_len,
            device_event_id,
            nonce,
        }
    }

    #[must_use]
    pub const fn executor_id(&self) -> u64 {
        self.executor_id
    }

    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    #[must_use]
    pub fn tenant(&self) -> &str {
        &self.tenant
    }

    #[must_use]
    pub fn isolation_domain(&self) -> &str {
        &self.isolation_domain
    }

    #[must_use]
    pub fn snapshot_digest(&self) -> &str {
        &self.snapshot_digest
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    #[must_use]
    pub const fn draft_len(&self) -> usize {
        self.draft_len
    }

    #[must_use]
    pub const fn accepted_len(&self) -> Option<usize> {
        self.accepted_len
    }

    #[must_use]
    pub const fn device_event_id(&self) -> u64 {
        self.device_event_id
    }

    #[must_use]
    pub const fn nonce(&self) -> u64 {
        self.nonce
    }
}

/// Complete per-session state spanning KV, sliding-window ring, short convolution, GDN
/// recurrent state, Mamba SSM state, and deterministic sampler RNG state (`A1.06`).
#[derive(Clone, Debug)]
pub struct SpeculativeSessionState {
    pub position: usize,
    pub model_state: MaterializedModelState,
    pub swa_window: usize,
    pub swa_ring: Vec<f32>,
    pub swa_cursor: usize,
    pub conv_taps: usize,
    pub short_conv: Vec<f32>,
    pub gdn_state: Vec<f32>,
    pub mamba_state: Vec<f32>,
    pub sampler_rng_state: u64,
    pub sampler_step_counter: u64,
    pub last_accepted_token: Option<u32>,
}

fn vec_f32_bit_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn nested_f32_bit_eq(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| vec_f32_bit_eq(x, y))
}

impl PartialEq for SpeculativeSessionState {
    fn eq(&self, other: &Self) -> bool {
        self.position == other.position
            && self.model_state.materialized_len == other.model_state.materialized_len
            && nested_f32_bit_eq(&self.model_state.gqa_k, &other.model_state.gqa_k)
            && nested_f32_bit_eq(&self.model_state.gqa_v, &other.model_state.gqa_v)
            && nested_f32_bit_eq(
                &self.model_state.recurrent_h,
                &other.model_state.recurrent_h,
            )
            && self.swa_window == other.swa_window
            && self.swa_cursor == other.swa_cursor
            && vec_f32_bit_eq(&self.swa_ring, &other.swa_ring)
            && self.conv_taps == other.conv_taps
            && vec_f32_bit_eq(&self.short_conv, &other.short_conv)
            && vec_f32_bit_eq(&self.gdn_state, &other.gdn_state)
            && vec_f32_bit_eq(&self.mamba_state, &other.mamba_state)
            && self.sampler_rng_state == other.sampler_rng_state
            && self.sampler_step_counter == other.sampler_step_counter
            && self.last_accepted_token == other.last_accepted_token
    }
}

impl Eq for SpeculativeSessionState {}

impl SpeculativeSessionState {
    /// Initializes an empty session state for `model` with fixed deterministic sampler seed.
    #[must_use]
    pub fn empty_for_model(
        model: &HybridSecurityModel,
        swa_window: usize,
        conv_taps: usize,
        sampler_seed: u64,
    ) -> Self {
        let h = model.config.hidden_dim;
        let win = swa_window.max(1);
        let taps = conv_taps.max(1);
        Self {
            position: 0,
            model_state: MaterializedModelState::empty(
                model.gqa_blocks.len(),
                model.recurrent_blocks.len(),
                h,
            ),
            swa_window: win,
            swa_ring: vec![0.0_f32; win * h],
            swa_cursor: 0,
            conv_taps: taps,
            short_conv: vec![0.0_f32; taps * h],
            gdn_state: vec![0.0_f32; h],
            mamba_state: vec![0.0_f32; h],
            sampler_rng_state: if sampler_seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                sampler_seed
            },
            sampler_step_counter: 0,
            last_accepted_token: None,
        }
    }

    /// Advances SWA ring, short-conv, GDN, Mamba, and sampler RNG state deterministically for
    /// one accepted token given its post-norm hidden vector `hidden_row` (`[H]`).
    fn advance_auxiliary_one_token(&mut self, token_id: u32, hidden_row: &[f32]) {
        let h = hidden_row.len();
        if h == 0 {
            return;
        }
        // 1. Sliding-window ring buffer overwrite at `swa_cursor % swa_window`.
        let slot = self.swa_cursor % self.swa_window;
        let ring_base = slot * h;
        if ring_base + h <= self.swa_ring.len() {
            self.swa_ring[ring_base..ring_base + h].copy_from_slice(hidden_row);
        }
        self.swa_cursor = self.swa_cursor.saturating_add(1);

        // 2. Short convolution shift register (`conv_taps` x `H`).
        if self.conv_taps > 1 && self.short_conv.len() == self.conv_taps * h {
            self.short_conv.copy_within(h.., 0);
            let tail = (self.conv_taps - 1) * h;
            self.short_conv[tail..tail + h].copy_from_slice(hidden_row);
        } else if self.short_conv.len() == h {
            self.short_conv.copy_from_slice(hidden_row);
        }

        // 3. GDN recurrent state update: `S_t = 0.875 * S_{t-1} + 0.125 * x_t`.
        for (s, &x) in self.gdn_state.iter_mut().zip(hidden_row.iter()) {
            *s = (*s) * 0.875 + x * 0.125;
        }

        // 4. Mamba-2 SSM state update: `h_t = 0.90 * h_{t-1} + 0.10 * (x_t + token_bias)`.
        let tok_bias = ((token_id % 97) as f32) * 1e-3;
        for (m, &x) in self.mamba_state.iter_mut().zip(hidden_row.iter()) {
            *m = (*m) * 0.90 + (x + tok_bias) * 0.10;
        }

        // 5. Deterministic xorshift64* sampler RNG advance coupled to accepted token.
        let mut s =
            self.sampler_rng_state ^ u64::from(token_id).wrapping_mul(0x517c_c1b7_2722_0a95);
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.sampler_rng_state = s;
        self.sampler_step_counter = self.sampler_step_counter.saturating_add(1);
        self.last_accepted_token = Some(token_id);
    }

    /// Computes canonical bit-exact SHA-256 over ALL 6 state components + position.
    #[must_use]
    pub fn state_digest(&self) -> String {
        let mut bytes = Vec::with_capacity(512);
        bytes.extend_from_slice(&(self.position as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.model_state.materialized_len as u64).to_le_bytes());
        let push_f32s = |dst: &mut Vec<u8>, vals: &[f32]| {
            dst.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                dst.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        };
        bytes.extend_from_slice(&(self.model_state.gqa_k.len() as u64).to_le_bytes());
        for (k, v) in self
            .model_state
            .gqa_k
            .iter()
            .zip(self.model_state.gqa_v.iter())
        {
            push_f32s(&mut bytes, k);
            push_f32s(&mut bytes, v);
        }
        bytes.extend_from_slice(&(self.model_state.recurrent_h.len() as u64).to_le_bytes());
        for r in &self.model_state.recurrent_h {
            push_f32s(&mut bytes, r);
        }
        bytes.extend_from_slice(&(self.swa_window as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.swa_cursor as u64).to_le_bytes());
        push_f32s(&mut bytes, &self.swa_ring);
        bytes.extend_from_slice(&(self.conv_taps as u64).to_le_bytes());
        push_f32s(&mut bytes, &self.short_conv);
        push_f32s(&mut bytes, &self.gdn_state);
        push_f32s(&mut bytes, &self.mamba_state);
        bytes.extend_from_slice(&self.sampler_rng_state.to_le_bytes());
        bytes.extend_from_slice(&self.sampler_step_counter.to_le_bytes());
        bytes.extend_from_slice(&self.last_accepted_token.unwrap_or(u32::MAX).to_le_bytes());
        sha256_hex(&bytes)
    }
}

/// Request payload for [`StepTxnExecutor::stage_step`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageStepRequest {
    pub tenant: String,
    pub isolation_domain: String,
    pub snapshot_digest: String,
    pub position: usize,
    pub expected_epoch: u64,
    pub draft_tokens: Vec<u32>,
}

/// Receipt emitted by [`StepTxnExecutor::commit_prefix`].
#[derive(Clone, Debug, PartialEq)]
pub struct CommitPrefixReceipt {
    pub executor_id: u64,
    pub session_id: u64,
    pub accepted_len: usize,
    pub new_position: usize,
    pub new_epoch: u64,
    pub device_event_id: u64,
    pub state_digest: String,
    pub accepted_logits: Vec<f32>,
}

struct PendingStepTxn {
    handle_snapshot: StepHandle,
    /// Prefix trajectories `0..=draft_len`, where index `k` is exact state after accepting `k` tokens.
    prefix_states: Vec<SpeculativeSessionState>,
    full_logits: Vec<f32>,
    vocab_size: usize,
}

/// Transactional step executor enforcing unforgeable opaque [`StepHandle`] bindings and
/// bit-identical zero / partial / full speculative prefix commit (`A1.06`).
pub struct StepTxnExecutor {
    executor_id: u64,
    session_id: u64,
    tenant: String,
    isolation_domain: String,
    snapshot_digest: String,
    epoch: u64,
    model: Arc<HybridSecurityModel>,
    backend: Arc<dyn ComputeBackend>,
    committed_state: SpeculativeSessionState,
    pending: Option<PendingStepTxn>,
    committed_nonces: BTreeSet<u64>,
    cancelled_nonces: BTreeSet<u64>,
}

impl StepTxnExecutor {
    /// Creates a new transactional step executor bound to a unique `executor_id`, `session_id`,
    /// `tenant`, `isolation_domain`, and `snapshot_digest`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session_id: u64,
        tenant: impl Into<String>,
        isolation_domain: impl Into<String>,
        snapshot_digest: impl Into<String>,
        model: Arc<HybridSecurityModel>,
        backend: Arc<dyn ComputeBackend>,
        swa_window: usize,
        conv_taps: usize,
        sampler_seed: u64,
    ) -> CoreResult<Self> {
        let executor_id = alloc_monotonic(&NEXT_EXECUTOR_ID, "executor_id exhausted")?;
        let committed_state =
            SpeculativeSessionState::empty_for_model(&model, swa_window, conv_taps, sampler_seed);
        Ok(Self {
            executor_id,
            session_id,
            tenant: tenant.into(),
            isolation_domain: isolation_domain.into(),
            snapshot_digest: snapshot_digest.into(),
            epoch: 0,
            model,
            backend,
            committed_state,
            pending: None,
            committed_nonces: BTreeSet::new(),
            cancelled_nonces: BTreeSet::new(),
        })
    }

    #[must_use]
    pub const fn executor_id(&self) -> u64 {
        self.executor_id
    }

    #[must_use]
    pub const fn session_id(&self) -> u64 {
        self.session_id
    }

    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    #[must_use]
    pub const fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    #[must_use]
    pub fn committed_state(&self) -> &SpeculativeSessionState {
        &self.committed_state
    }

    /// Stages a draft token batch `draft_tokens` (`len >= 1`) without mutating committed state,
    /// returning an unforgeable opaque [`StepHandle`].
    pub fn stage_step(&mut self, req: &StageStepRequest) -> CoreResult<StepHandle> {
        if self.pending.is_some() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("reentrant_stage".to_string()),
                "no active pending step before staging",
                "re-entrant stage_step while pending ticket is active",
                "commit or abort the active StepHandle before staging a new step",
            )));
        }
        if req.tenant != self.tenant || req.isolation_domain != self.isolation_domain {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("isolation_domain".to_string()),
                format!("{}/{}", self.tenant, self.isolation_domain),
                format!("{}/{}", req.tenant, req.isolation_domain),
                "stage_step must match the session's bound tenant and isolation_domain",
            )));
        }
        if req.snapshot_digest != self.snapshot_digest {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("snapshot_digest".to_string()),
                &self.snapshot_digest,
                &req.snapshot_digest,
                "refresh snapshot digest before staging a step",
            )));
        }
        if req.expected_epoch != self.epoch {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("epoch".to_string()),
                self.epoch.to_string(),
                req.expected_epoch.to_string(),
                "synchronize session epoch before staging a step",
            )));
        }
        if req.position != self.committed_state.position {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("position".to_string()),
                self.committed_state.position.to_string(),
                req.position.to_string(),
                "stage_step position must equal committed session position",
            )));
        }
        if req.draft_tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "StepTxnExecutor::stage_step requires at least 1 draft token",
            ));
        }

        let tokens: Vec<TokenId> = req.draft_tokens.iter().copied().map(TokenId).collect();
        let draft_len = tokens.len();
        let h_dim = self.model.config.hidden_dim;
        let mut ctx = ExecutionContext::eager();
        let staged_fwd = self.model.forward_causal_staged_with_lm_option(
            &tokens,
            &self.committed_state.model_state,
            None,
            true,
            self.backend.as_ref(),
            &mut ctx,
        )?;

        // Build exact prefix trajectories `0..=draft_len`:
        // index 0 = exact pre-step state (for 0-accept),
        // index k = exact state after accepting `draft_tokens[0..k]`!
        let mut prefix_states = Vec::with_capacity(draft_len + 1);
        prefix_states.push(self.committed_state.clone());

        let mut running_aux = self.committed_state.clone();
        for (idx, &tok_u32) in req.draft_tokens.iter().enumerate() {
            let model_state = staged_fwd.commit_at_slot(
                &self.committed_state.model_state,
                idx,
                self.model.config.num_kv_heads,
                self.model.config.head_dim,
            )?;
            let row = &staged_fwd.final_hidden[idx * h_dim..(idx + 1) * h_dim];
            running_aux.advance_auxiliary_one_token(tok_u32, row);
            running_aux.position = self.committed_state.position + idx + 1;
            running_aux.model_state = model_state;
            prefix_states.push(running_aux.clone());
        }

        let device_event_id = alloc_monotonic(&NEXT_DEVICE_EVENT_ID, "device_event_id exhausted")?;
        let nonce = alloc_monotonic(&NEXT_STEP_NONCE, "step_nonce exhausted")?;

        let make_handle = || {
            StepHandle::new(
                self.executor_id,
                self.session_id,
                self.tenant.clone(),
                self.isolation_domain.clone(),
                self.snapshot_digest.clone(),
                self.committed_state.position,
                self.epoch,
                draft_len,
                None,
                device_event_id,
                nonce,
            )
        };

        let internal_copy = make_handle();
        let caller_handle = make_handle();
        self.pending = Some(PendingStepTxn {
            handle_snapshot: internal_copy,
            prefix_states,
            full_logits: staged_fwd.lm_logits,
            vocab_size: staged_fwd.vocab_size,
        });
        Ok(caller_handle)
    }

    fn verify_handle_without_consuming(&self, handle: &StepHandle) -> CoreResult<()> {
        if self.cancelled_nonces.contains(&handle.nonce) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("cancelled_handle".to_string()),
                "active uncancelled StepHandle",
                format!("cancelled nonce {}", handle.nonce),
                "cannot commit or re-abort a previously cancelled StepHandle",
            )));
        }
        if self.committed_nonces.contains(&handle.nonce) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("duplicate_handle".to_string()),
                "unused active StepHandle",
                format!("already committed nonce {}", handle.nonce),
                "StepHandle is single-use and was already committed",
            )));
        }
        let Some(ref active) = self.pending else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("pending_step".to_string()),
                "active pending step",
                "none",
                "stage_step before calling commit_prefix or abort_step",
            )));
        };
        let expected = &active.handle_snapshot;
        if handle.executor_id != self.executor_id
            || handle.session_id != self.session_id
            || handle.tenant != self.tenant
            || handle.isolation_domain != self.isolation_domain
            || handle.snapshot_digest != self.snapshot_digest
            || handle.position != self.committed_state.position
            || handle.epoch != self.epoch
            || handle.device_event_id != expected.device_event_id
            || handle.nonce != expected.nonce
            || handle.draft_len != expected.draft_len
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StaleSnapshot,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("step_handle_binding".to_string()),
                format!(
                    "exec={} sess={} pos={} epoch={} nonce={}",
                    expected.executor_id,
                    expected.session_id,
                    expected.position,
                    expected.epoch,
                    expected.nonce
                ),
                format!(
                    "exec={} sess={} pos={} epoch={} nonce={}",
                    handle.executor_id,
                    handle.session_id,
                    handle.position,
                    handle.epoch,
                    handle.nonce
                ),
                "present the exact active StepHandle minted by this executor and epoch",
            )));
        }
        Ok(())
    }

    /// Atomically commits `accepted_tokens` (`0..=draft_len`) of a staged step.
    ///
    /// - `accepted_tokens == 0`: zero accept (state remains bit-identical to pre-step).
    /// - `0 < accepted_tokens < draft_len`: partial speculative accept.
    /// - `accepted_tokens == draft_len`: full accept.
    ///
    /// Any validation error returns BEFORE consuming or modifying the active pending ticket!
    pub fn commit_prefix(
        &mut self,
        handle: &StepHandle,
        accepted_tokens: usize,
    ) -> CoreResult<CommitPrefixReceipt> {
        self.verify_handle_without_consuming(handle)?;
        if accepted_tokens > handle.draft_len {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &self.snapshot_digest,
                Some(format!("session.{}", self.session_id)),
                Some("accepted_tokens".to_string()),
                format!("<= draft_len ({})", handle.draft_len),
                accepted_tokens.to_string(),
                "accepted_tokens cannot exceed staged draft_len",
            )));
        }

        // Safe to consume only after EVERY binding and bounds check passed.
        let staged = self
            .pending
            .take()
            .ok_or(CoreError::InvalidLayout("pending step disappeared"))?;
        self.committed_nonces.insert(handle.nonce);
        self.committed_state = staged.prefix_states[accepted_tokens].clone();
        self.epoch = self.epoch.saturating_add(1);

        let accepted_logits = if accepted_tokens == 0 {
            Vec::new()
        } else {
            let take = accepted_tokens.saturating_mul(staged.vocab_size);
            staged.full_logits[..take.min(staged.full_logits.len())].to_vec()
        };

        Ok(CommitPrefixReceipt {
            executor_id: self.executor_id,
            session_id: self.session_id,
            accepted_len: accepted_tokens,
            new_position: self.committed_state.position,
            new_epoch: self.epoch,
            device_event_id: handle.device_event_id,
            state_digest: self.committed_state.state_digest(),
            accepted_logits,
        })
    }

    /// Atomically aborts an active staged step, releasing staged buffers without altering
    /// committed state. Rejecting an invalid/foreign handle NEVER consumes a valid pending ticket!
    pub fn abort_step(&mut self, handle: &StepHandle) -> CoreResult<()> {
        self.verify_handle_without_consuming(handle)?;
        let _ = self.pending.take();
        self.cancelled_nonces.insert(handle.nonce);
        self.epoch = self.epoch.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_engine_registry::PortableScalarBackend;

    fn make_executor(session_id: u64, domain: &str) -> StepTxnExecutor {
        let model = Arc::new(HybridSecurityModel::deterministic_tier0_fixture());
        let backend: Arc<dyn ComputeBackend> = Arc::new(PortableScalarBackend::default());
        StepTxnExecutor::new(
            session_id,
            "tenant-alpha",
            domain,
            "snap-sha256-001",
            model,
            backend,
            4,
            3,
            0x1234_5678,
        )
        .unwrap()
    }

    fn commit_token_by_token(tokens: &[u32]) -> SpeculativeSessionState {
        let mut ref_exec = make_executor(999, "dom-a");
        for (pos, &tok) in tokens.iter().enumerate() {
            let h = ref_exec
                .stage_step(&StageStepRequest {
                    tenant: "tenant-alpha".to_string(),
                    isolation_domain: "dom-a".to_string(),
                    snapshot_digest: "snap-sha256-001".to_string(),
                    position: pos,
                    expected_epoch: ref_exec.epoch(),
                    draft_tokens: vec![tok],
                })
                .unwrap();
            let rec = ref_exec.commit_prefix(&h, 1).unwrap();
            assert_eq!(rec.accepted_len, 1);
            assert_eq!(rec.new_position, pos + 1);
        }
        ref_exec.committed_state().clone()
    }

    #[test]
    fn t_a1_06_pos() {
        let mut spec_exec = make_executor(1, "dom-a");
        let initial_digest = spec_exec.committed_state().state_digest();

        // 1. Zero accept (`accepted_tokens = 0`) keeps ALL 6 states bit-identical!
        let h0 = spec_exec
            .stage_step(&StageStepRequest {
                tenant: "tenant-alpha".to_string(),
                isolation_domain: "dom-a".to_string(),
                snapshot_digest: "snap-sha256-001".to_string(),
                position: 0,
                expected_epoch: 0,
                draft_tokens: vec![5, 8, 11],
            })
            .unwrap();
        assert_eq!(h0.executor_id(), spec_exec.executor_id());
        assert_eq!(h0.session_id(), 1);
        assert_eq!(h0.tenant(), "tenant-alpha");
        assert_eq!(h0.isolation_domain(), "dom-a");
        assert_eq!(h0.snapshot_digest(), "snap-sha256-001");
        assert_eq!(h0.position(), 0);
        assert_eq!(h0.epoch(), 0);
        assert!(h0.device_event_id() > 0);

        let r0 = spec_exec.commit_prefix(&h0, 0).unwrap();
        assert_eq!(r0.accepted_len, 0);
        assert_eq!(r0.new_position, 0);
        assert_eq!(r0.state_digest, initial_digest);
        assert!(r0.accepted_logits.is_empty());
        assert_eq!(spec_exec.committed_state().position, 0);

        // 2. Partial accept (`2 < 4`) matches 2 single-token reference commits bit-identically!
        let h1 = spec_exec
            .stage_step(&StageStepRequest {
                tenant: "tenant-alpha".to_string(),
                isolation_domain: "dom-a".to_string(),
                snapshot_digest: "snap-sha256-001".to_string(),
                position: 0,
                expected_epoch: spec_exec.epoch(),
                draft_tokens: vec![3, 7, 13, 19],
            })
            .unwrap();
        let r1 = spec_exec.commit_prefix(&h1, 2).unwrap();
        assert_eq!(r1.accepted_len, 2);
        assert_eq!(r1.new_position, 2);

        let ref_after_2 = commit_token_by_token(&[3, 7]);
        assert_eq!(spec_exec.committed_state(), &ref_after_2);
        assert_eq!(r1.state_digest, ref_after_2.state_digest());

        // 3. Full accept (`3 == 3`, wrapping SWA window=4 and shifting short-conv taps=3)
        //    matches 5 single-token reference commits bit-identically across KV/SWA/conv/GDN/Mamba/sampler!
        let h2 = spec_exec
            .stage_step(&StageStepRequest {
                tenant: "tenant-alpha".to_string(),
                isolation_domain: "dom-a".to_string(),
                snapshot_digest: "snap-sha256-001".to_string(),
                position: 2,
                expected_epoch: spec_exec.epoch(),
                draft_tokens: vec![4, 9, 15],
            })
            .unwrap();
        let r2 = spec_exec.commit_prefix(&h2, 3).unwrap();
        assert_eq!(r2.accepted_len, 3);
        assert_eq!(r2.new_position, 5);

        let ref_after_5 = commit_token_by_token(&[3, 7, 4, 9, 15]);
        assert_eq!(spec_exec.committed_state(), &ref_after_5);
        assert_eq!(r2.state_digest, ref_after_5.state_digest());
        assert_eq!(
            spec_exec.committed_state().swa_cursor,
            ref_after_5.swa_cursor
        );
        assert_eq!(spec_exec.committed_state().swa_ring, ref_after_5.swa_ring);
        assert_eq!(
            spec_exec.committed_state().short_conv,
            ref_after_5.short_conv
        );
        assert_eq!(spec_exec.committed_state().gdn_state, ref_after_5.gdn_state);
        assert_eq!(
            spec_exec.committed_state().mamba_state,
            ref_after_5.mamba_state
        );
        assert_eq!(
            spec_exec.committed_state().sampler_rng_state,
            ref_after_5.sampler_rng_state
        );
    }

    #[test]
    fn t_a1_06_neg() {
        let mut exec_a = make_executor(10, "dom-a");
        let mut exec_b = make_executor(10, "dom-a");

        // Wrong offset rejected before staging.
        assert_eq!(
            exec_a
                .stage_step(&StageStepRequest {
                    tenant: "tenant-alpha".to_string(),
                    isolation_domain: "dom-a".to_string(),
                    snapshot_digest: "snap-sha256-001".to_string(),
                    position: 58,
                    expected_epoch: 0,
                    draft_tokens: vec![1, 2],
                })
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );

        // Wrong domain / wrong snapshot / stale epoch rejected at stage_step.
        assert!(
            exec_a
                .stage_step(&StageStepRequest {
                    tenant: "tenant-alpha".to_string(),
                    isolation_domain: "dom-evil".to_string(),
                    snapshot_digest: "snap-sha256-001".to_string(),
                    position: 0,
                    expected_epoch: 0,
                    draft_tokens: vec![1, 2],
                })
                .is_err()
        );
        assert!(
            exec_a
                .stage_step(&StageStepRequest {
                    tenant: "tenant-alpha".to_string(),
                    isolation_domain: "dom-a".to_string(),
                    snapshot_digest: "snap-stale".to_string(),
                    position: 0,
                    expected_epoch: 0,
                    draft_tokens: vec![1, 2],
                })
                .is_err()
        );
        assert!(
            exec_a
                .stage_step(&StageStepRequest {
                    tenant: "tenant-alpha".to_string(),
                    isolation_domain: "dom-a".to_string(),
                    snapshot_digest: "snap-sha256-001".to_string(),
                    position: 0,
                    expected_epoch: 9,
                    draft_tokens: vec![1, 2],
                })
                .is_err()
        );

        // Stage and abort a handle on exec_a to obtain a cancelled stale-epoch handle.
        let cancelled_h = exec_a
            .stage_step(&StageStepRequest {
                tenant: "tenant-alpha".to_string(),
                isolation_domain: "dom-a".to_string(),
                snapshot_digest: "snap-sha256-001".to_string(),
                position: 0,
                expected_epoch: 0,
                draft_tokens: vec![1, 2],
            })
            .unwrap();
        exec_a.abort_step(&cancelled_h).unwrap();
        assert_eq!(exec_a.epoch(), 1);
        assert_eq!(exec_a.committed_state().position, 0);

        // Stage a valid handle on exec_a (epoch=1) and a foreign handle on exec_b (epoch=0).
        let valid_a = exec_a
            .stage_step(&StageStepRequest {
                tenant: "tenant-alpha".to_string(),
                isolation_domain: "dom-a".to_string(),
                snapshot_digest: "snap-sha256-001".to_string(),
                position: 0,
                expected_epoch: 1,
                draft_tokens: vec![3, 7],
            })
            .unwrap();
        let foreign_b = exec_b
            .stage_step(&StageStepRequest {
                tenant: "tenant-alpha".to_string(),
                isolation_domain: "dom-a".to_string(),
                snapshot_digest: "snap-sha256-001".to_string(),
                position: 0,
                expected_epoch: 0,
                draft_tokens: vec![3, 7],
            })
            .unwrap();

        // Re-entrant stage_step rejected with ZERO side effects on `valid_a`!
        assert_eq!(
            exec_a
                .stage_step(&StageStepRequest {
                    tenant: "tenant-alpha".to_string(),
                    isolation_domain: "dom-a".to_string(),
                    snapshot_digest: "snap-sha256-001".to_string(),
                    position: 0,
                    expected_epoch: 1,
                    draft_tokens: vec![9],
                })
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert!(exec_a.has_pending());

        // Foreign handle rejected on BOTH commit_prefix and abort_step without losing `valid_a`!
        assert_eq!(
            exec_a
                .commit_prefix(&foreign_b, 2)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(
            exec_a.abort_step(&foreign_b).unwrap_err().compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert!(exec_a.has_pending());

        // Cancelled / stale-epoch handle rejected without losing `valid_a`!
        assert_eq!(
            exec_a
                .commit_prefix(&cancelled_h, 1)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(
            exec_a.abort_step(&cancelled_h).unwrap_err().compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert!(exec_a.has_pending());

        // Out-of-bounds accepted_tokens rejected without losing `valid_a`!
        assert_eq!(
            exec_a
                .commit_prefix(&valid_a, 99)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::PortSemantics)
        );
        assert!(exec_a.has_pending());

        // Valid pending handle STILL commits cleanly!
        let ok_rec = exec_a.commit_prefix(&valid_a, 2).unwrap();
        assert_eq!(ok_rec.new_position, 2);
        assert!(!exec_a.has_pending());

        // Duplicate commit of already-committed handle rejected!
        assert_eq!(
            exec_a
                .commit_prefix(&valid_a, 2)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StaleSnapshot)
        );
        assert_eq!(exec_a.committed_state().position, 2);
    }
}
