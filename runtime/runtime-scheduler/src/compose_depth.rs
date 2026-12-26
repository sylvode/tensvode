//! Session-locked variable depth scheduling, `(plan_digest, loop_passes)` batch bucketing,
//! `(isolation_domain, depth_cfg, physical_layer, pass, state_kind)` state slot addressing,
//! bounded routing/step budgets with deterministic fallback, and atomic cold-replay depth
//! transitions (`A3.06`, `C03`, `C13`, `S11`).

use std::collections::BTreeMap;

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::SeqId;
use tensvode_model_ir::{ActionKind, ControlVector, ExecutionSite, LegalActionLattice, sha256_hex};

/// Batch bucketing key ensuring sequences with different compiled plans or loop depths are
/// NEVER co-scheduled inside the same GPU decode/prefill batch (`C13`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlanDepthBucketKey {
    pub plan_digest: String,
    pub loop_passes: usize,
}

/// Authoritative state-slot addressing key preventing cross-domain, cross-depth, and
/// same-visit/different-physical-layer state collisions (`A3.06`, `v3training.md` P1).
///
/// For example, in a 24-layer model with loop core `[6, 18)`:
/// - Visit 18 at `depth_cfg = 1` resolves to `(physical_layer = 18, pass = 0)` (coda).
/// - Visit 18 at `depth_cfg = 2` resolves to `(physical_layer = 6, pass = 1)` (loop pass 2).
///
/// Because both `depth_cfg`, `physical_layer`, and `pass` are part of the key, they can NEVER collide.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DepthStateSlotKey {
    pub isolation_domain: String,
    pub depth_cfg: usize,
    pub physical_layer: usize,
    pub pass: usize,
    pub state_kind: String,
}

/// Resolves a runtime `visit` index into `(physical_layer, pass)` for a looped model with
/// loop core `[loop_start, loop_end)` repeated `depth_cfg` times across `total_physical_layers`.
pub fn resolve_visit_coordinates(
    visit: usize,
    loop_start: usize,
    loop_end: usize,
    depth_cfg: usize,
    total_physical_layers: usize,
) -> CoreResult<(usize, usize)> {
    if depth_cfg == 0 || loop_end < loop_start || loop_end > total_physical_layers {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::DepthUnsupported,
            "",
            None,
            Some("loop_geometry".to_string()),
            "depth_cfg >= 1 and loop_start <= loop_end <= total_physical_layers",
            format!(
                "loop=[{loop_start},{loop_end}) depth={depth_cfg} total={total_physical_layers}"
            ),
            "declare valid non-empty loop geometry and positive depth_cfg",
        )));
    }
    let core_len = loop_end - loop_start;
    let total_loop_visits = core_len.saturating_mul(depth_cfg);
    let total_visits = total_physical_layers
        .saturating_sub(core_len)
        .saturating_add(total_loop_visits);
    if visit >= total_visits {
        return Err(CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::DepthUnsupported,
            "",
            None,
            Some("visit".to_string()),
            format!("< {total_visits}"),
            visit.to_string(),
            "visit index exceeds total effective layers for this depth_cfg",
        )));
    }
    if visit < loop_start {
        Ok((visit, 0))
    } else if visit < loop_start + total_loop_visits {
        let rel = visit - loop_start;
        let pass = rel / core_len;
        let physical_layer = loop_start + (rel % core_len);
        Ok((physical_layer, pass))
    } else {
        let coda_offset = visit - (loop_start + total_loop_visits);
        Ok((loop_end + coda_offset, 0))
    }
}

/// Per-session immutable depth lock; changing depth requires explicit `cold_replay_to_depth`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionDepthLock {
    pub seq_id: SeqId,
    pub plan_digest: String,
    pub locked_passes: usize,
    pub allowed_passes: Vec<usize>,
    pub is_varying: bool,
    pub kv_cleared_epoch: u64,
}

impl SessionDepthLock {
    /// Creates a depth-locked session after strictly validating non-empty `allowed_passes` and
    /// `initial_passes` membership (`S11`: empty `allowed_passes` ALWAYS rejects!).
    pub fn lock(
        seq_id: SeqId,
        plan_digest: impl Into<String>,
        initial_passes: usize,
        allowed_passes: Vec<usize>,
        is_varying: bool,
    ) -> CoreResult<Self> {
        let digest = plan_digest.into();
        if allowed_passes.is_empty()
            || allowed_passes.contains(&0)
            || initial_passes == 0
            || !allowed_passes.contains(&initial_passes)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &digest,
                Some(format!("session.{seq_id:?}")),
                Some("locked_passes".to_string()),
                format!("non-empty positive allowed_passes containing {initial_passes}"),
                format!("initial={initial_passes}, allowed={allowed_passes:?}"),
                "provide a non-empty positive allowed_passes set containing initial_passes",
            )));
        }
        if !is_varying && allowed_passes.len() > 1 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &digest,
                Some(format!("session.{seq_id:?}")),
                Some("allowed_passes".to_string()),
                "single fixed depth when is_varying=false",
                format!("{allowed_passes:?}"),
                "fixed-depth models permit exactly one allowed depth",
            )));
        }
        Ok(Self {
            seq_id,
            plan_digest: digest,
            locked_passes: initial_passes,
            allowed_passes,
            is_varying,
            kv_cleared_epoch: 0,
        })
    }

    /// Rejects mid-session depth mutation without explicit cold replay.
    pub fn assert_step_depth(&self, requested_passes: usize) -> CoreResult<()> {
        if requested_passes != self.locked_passes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some(format!("session.{:?}", self.seq_id)),
                Some("step_passes".to_string()),
                format!("session-locked depth {}", self.locked_passes),
                requested_passes.to_string(),
                "call cold_replay_to_depth() to clear KV/conv state before switching loop depth",
            )));
        }
        Ok(())
    }

    /// Switches a varying-depth session to `new_passes` via mandatory cold replay (increments
    /// `kv_cleared_epoch` so caller resets KV & short-conv state before re-prefilling).
    pub fn cold_replay_to_depth(&mut self, new_passes: usize) -> CoreResult<u64> {
        if !self.is_varying && new_passes != self.locked_passes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some(format!("session.{:?}", self.seq_id)),
                Some("cold_replay_depth".to_string()),
                format!("fixed depth {}", self.locked_passes),
                new_passes.to_string(),
                "fixed-depth models reject changing depth even under cold replay",
            )));
        }
        if self.allowed_passes.is_empty()
            || new_passes == 0
            || !self.allowed_passes.contains(&new_passes)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                Some(format!("session.{:?}", self.seq_id)),
                Some("cold_replay_depth".to_string()),
                format!("one of {:?}", self.allowed_passes),
                new_passes.to_string(),
                "select a legal target depth for cold replay",
            )));
        }
        self.locked_passes = new_passes;
        self.kv_cleared_epoch = self.kv_cleared_epoch.saturating_add(1);
        Ok(self.kv_cleared_epoch)
    }

    #[must_use]
    pub fn bucket_key(&self) -> PlanDepthBucketKey {
        PlanDepthBucketKey {
            plan_digest: self.plan_digest.clone(),
            loop_passes: self.locked_passes,
        }
    }
}

/// Buckets active sessions strictly by `(plan_digest, loop_passes)` and validates every
/// `ControlVector` against the session's `LegalActionLattice` (`C13`).
#[derive(Clone, Debug, Default)]
pub struct ComposeDepthBucketScheduler {
    sessions: BTreeMap<u64, SessionDepthLock>,
}

impl ComposeDepthBucketScheduler {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a new depth-locked session, strictly rejecting duplicate `seq_id` instead of
    /// silently overwriting (`S11`).
    pub fn register_session(&mut self, lock: SessionDepthLock) -> CoreResult<()> {
        if self.sessions.contains_key(&lock.seq_id.0) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &lock.plan_digest,
                Some(format!("session.{:?}", lock.seq_id)),
                Some("seq_id".to_string()),
                "unique unregistered SeqId",
                format!("duplicate SeqId {:?}", lock.seq_id),
                "remove existing session before re-registering the same SeqId",
            )));
        }
        self.sessions.insert(lock.seq_id.0, lock);
        Ok(())
    }

    pub fn remove_session(&mut self, seq_id: SeqId) -> Option<SessionDepthLock> {
        self.sessions.remove(&seq_id.0)
    }

    pub fn session_mut(&mut self, seq_id: SeqId) -> Option<&mut SessionDepthLock> {
        self.sessions.get_mut(&seq_id.0)
    }

    #[must_use]
    pub fn session(&self, seq_id: SeqId) -> Option<&SessionDepthLock> {
        self.sessions.get(&seq_id.0)
    }

    /// Partitions all active sessions into homogeneous `(plan_digest, loop_passes)` batches.
    #[must_use]
    pub fn form_plan_depth_buckets(&self) -> BTreeMap<PlanDepthBucketKey, Vec<SeqId>> {
        let mut buckets: BTreeMap<PlanDepthBucketKey, Vec<SeqId>> = BTreeMap::new();
        for lock in self.sessions.values() {
            buckets
                .entry(lock.bucket_key())
                .or_default()
                .push(lock.seq_id);
        }
        buckets
    }

    /// Validates a per-step [`ControlVector`] against both `lattice` and the session's depth lock.
    pub fn validate_step_control(
        &self,
        seq_id: SeqId,
        control: &ControlVector,
        lattice: &LegalActionLattice,
    ) -> CoreResult<()> {
        let lock = self.sessions.get(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                "",
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session via SessionDepthLock before issuing ControlVector",
            ))
        })?;
        if lattice.allowed_actions.is_empty() || lattice.allowed_depths.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &lock.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("legal_action_lattice".to_string()),
                "non-empty allowed_actions and allowed_depths",
                format!(
                    "actions={} depths={}",
                    lattice.allowed_actions.len(),
                    lattice.allowed_depths.len()
                ),
                "declare non-empty LegalActionLattice before controlling session depth",
            )));
        }
        lattice.validate(control, &lock.plan_digest)?;
        if let Some(p) = control.target_loop_passes {
            lock.assert_step_depth(p)?;
        }
        Ok(())
    }
}

/// Configuration for [`DepthSessionController`] enforcing bounded passes, legal action lattice,
/// routing/timeout budget caps, and mandatory declared deterministic fallback (`A3.06`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepthControllerConfig {
    pub plan_digest: String,
    pub isolation_domain: String,
    pub min_passes: usize,
    pub max_passes: usize,
    pub allowed_depths: Vec<usize>,
    pub is_varying: bool,
    pub lattice: LegalActionLattice,
    pub max_routing_steps: usize,
    pub max_budget_ms: u64,
    /// Mandatory explicitly declared fallback depth activated on budget/timeout saturation.
    pub fallback_depth: Option<usize>,
    /// Mandatory explicitly declared fallback action activated on budget/timeout saturation.
    pub fallback_action: Option<ActionKind>,
    pub total_physical_layers: usize,
    pub loop_start: usize,
    pub loop_end: usize,
}

impl DepthControllerConfig {
    /// Validates every bounded-repeat, lattice, budget, and fallback invariant fail-closed.
    pub fn validate(&self) -> CoreResult<()> {
        if self.plan_digest.trim().is_empty() || self.isolation_domain.trim().is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.plan_digest,
                None,
                Some("isolation_domain".to_string()),
                "non-empty plan_digest and isolation_domain",
                format!(
                    "plan={:?} domain={:?}",
                    self.plan_digest, self.isolation_domain
                ),
                "scope DepthSessionController to an explicit plan_digest and isolation_domain",
            )));
        }
        if self.min_passes == 0
            || self.min_passes > self.max_passes
            || self.allowed_depths.is_empty()
            || self
                .allowed_depths
                .iter()
                .any(|&d| d == 0 || d < self.min_passes || d > self.max_passes)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                None,
                Some("allowed_depths".to_string()),
                format!(
                    "non-empty depths within [{}, {}]",
                    self.min_passes, self.max_passes
                ),
                format!("{:?}", self.allowed_depths),
                "declare non-empty allowed_depths strictly within [min_passes, max_passes]",
            )));
        }
        if self.lattice.allowed_actions.is_empty() || self.lattice.allowed_depths.is_empty() {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                None,
                Some("lattice".to_string()),
                "non-empty LegalActionLattice actions and depths",
                format!(
                    "actions={} depths={}",
                    self.lattice.allowed_actions.len(),
                    self.lattice.allowed_depths.len()
                ),
                "populate LegalActionLattice before constructing DepthSessionController",
            )));
        }
        for &d in &self.allowed_depths {
            if !self.lattice.allowed_depths.contains(&d) {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    &self.plan_digest,
                    None,
                    Some("lattice.allowed_depths".to_string()),
                    format!("lattice containing depth {d}"),
                    format!("{:?}", self.lattice.allowed_depths),
                    "align controller allowed_depths with LegalActionLattice.allowed_depths",
                )));
            }
        }
        let Some(fb_depth) = self.fallback_depth else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                None,
                Some("fallback_depth".to_string()),
                "explicitly declared deterministic fallback_depth",
                "None",
                "undeclared fallback is forbidden; specify a legal fallback_depth",
            )));
        };
        let Some(fb_action) = self.fallback_action else {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                &self.plan_digest,
                None,
                Some("fallback_action".to_string()),
                "explicitly declared deterministic fallback_action",
                "None",
                "undeclared fallback is forbidden; specify a legal fallback_action",
            )));
        };
        if !self.allowed_depths.contains(&fb_depth)
            || !self.lattice.allowed_actions.contains(&fb_action)
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                None,
                Some("fallback".to_string()),
                "fallback_depth and fallback_action inside declared legal lattice",
                format!("depth={fb_depth}, action={fb_action:?}"),
                "fallback must be a legal verified depth and action",
            )));
        }
        if self.max_routing_steps == 0 || self.max_budget_ms == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::BudgetExceeded,
                &self.plan_digest,
                None,
                Some("routing_budget".to_string()),
                "positive max_routing_steps and max_budget_ms",
                format!("steps={} ms={}", self.max_routing_steps, self.max_budget_ms),
                "declare positive routing step and latency budget limits",
            )));
        }
        if self.loop_end < self.loop_start
            || self.loop_end > self.total_physical_layers
            || self.total_physical_layers == 0
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.plan_digest,
                None,
                Some("loop_geometry".to_string()),
                "valid loop_start <= loop_end <= total_physical_layers",
                format!(
                    "[{}, {}) of {}",
                    self.loop_start, self.loop_end, self.total_physical_layers
                ),
                "configure valid loop layer bounds",
            )));
        }
        Ok(())
    }
}

/// Provenance tag distinguishing real session backend execution from the legacy scalar simulator
/// reference (`D08`, `§1.1`, `§2.2` row 3, Gate 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DepthExecutionProvenance {
    /// Driven by a real stateful `NativeSession` / causal trunk via [`RealDepthSessionBackend`].
    RealSessionBackend,
    /// Driven by the legacy scalar reference simulator (`apply_token_to_slots`); NEVER valid as
    /// real model execution evidence.
    ScalarSimulatorReference,
}

/// Receipt returned by one real session step inside [`RealDepthSessionBackend`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RealDepthBackendStepReceipt {
    pub visited_layers: usize,
    pub state_digest: String,
}

/// Callback contract allowing [`DepthSessionController`] to drive a real stateful `NativeSession`
/// / causal trunk without cyclic crate dependencies (`D08`, `§2.2` row 3, `§11`).
pub trait RealDepthSessionBackend {
    /// Executes one token on `seq_id` locked at `locked_depth` inside `isolation_domain`.
    /// Must fail closed with zero committed state mutation on error.
    fn execute_token_at_depth(
        &mut self,
        seq_id: SeqId,
        isolation_domain: &str,
        locked_depth: usize,
        token_id: u32,
        control: &ControlVector,
    ) -> CoreResult<RealDepthBackendStepReceipt>;

    /// Atomically cold-replays `prefix_tokens` at `new_depth` into a clean candidate state,
    /// verifies parity against a fresh cold session at `new_depth`, and commits on success,
    /// returning `(candidate_state_digest, fresh_reference_digest)`.
    fn cold_replay_prefix_to_depth(
        &mut self,
        seq_id: SeqId,
        isolation_domain: &str,
        old_depth: usize,
        new_depth: usize,
        prefix_tokens: &[u32],
    ) -> CoreResult<(String, String)>;

    /// Queries the real session's canonical committed state digest for `seq_id`.
    fn current_state_digest(&self, seq_id: SeqId) -> CoreResult<String>;
}

/// Outcome of one controlled routing/execution step in [`DepthSessionController`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DepthStepOutcome {
    pub seq_id: SeqId,
    pub applied_depth: usize,
    pub applied_action: ActionKind,
    pub fallback_activated: bool,
    pub fallback_reason: Option<String>,
    pub routing_steps_used: usize,
    pub elapsed_budget_ms: u64,
    pub visited_layers: usize,
    pub state_digest: String,
    pub provenance: DepthExecutionProvenance,
}

/// Report emitted by [`DepthSessionController::switch_depth_with_cold_replay`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColdReplayReport {
    pub seq_id: SeqId,
    pub old_depth: usize,
    pub new_depth: usize,
    pub replayed_tokens: usize,
    pub new_kv_cleared_epoch: u64,
    pub new_epoch: u64,
    pub candidate_state_digest: String,
    pub fresh_reference_digest: String,
    pub provenance: DepthExecutionProvenance,
}

#[derive(Clone, Debug)]
struct DepthSessionRuntime {
    lock: SessionDepthLock,
    isolation_domain: String,
    committed_prefix_tokens: Vec<u32>,
    state_slots: BTreeMap<DepthStateSlotKey, Vec<f32>>,
    routing_steps_used: usize,
    elapsed_budget_ms: u64,
    epoch: u64,
    provenance: Option<DepthExecutionProvenance>,
    real_backend_digest: Option<String>,
}

impl DepthSessionRuntime {
    fn effective_state_digest(&self) -> String {
        if let Some(ref d) = self.real_backend_digest {
            d.clone()
        } else {
            self.state_digest()
        }
    }

    fn state_digest(&self) -> String {
        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&(self.lock.locked_passes as u64).to_le_bytes());
        buf.extend_from_slice(&(self.committed_prefix_tokens.len() as u64).to_le_bytes());
        for &tok in &self.committed_prefix_tokens {
            buf.extend_from_slice(&tok.to_le_bytes());
        }
        for (k, vals) in &self.state_slots {
            buf.extend_from_slice(&(k.isolation_domain.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.isolation_domain.as_bytes());
            buf.extend_from_slice(&(k.depth_cfg as u64).to_le_bytes());
            buf.extend_from_slice(&(k.physical_layer as u64).to_le_bytes());
            buf.extend_from_slice(&(k.pass as u64).to_le_bytes());
            buf.extend_from_slice(&(k.state_kind.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.state_kind.as_bytes());
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        sha256_hex(&buf)
    }

    fn apply_token_to_slots(
        &mut self,
        token_id: u32,
        cfg: &DepthControllerConfig,
    ) -> CoreResult<usize> {
        let depth_cfg = self.lock.locked_passes;
        let core_len = cfg.loop_end - cfg.loop_start;
        let total_visits = cfg
            .total_physical_layers
            .saturating_sub(core_len)
            .saturating_add(core_len.saturating_mul(depth_cfg));

        let pos = self.committed_prefix_tokens.len();
        let mut h_val = ((token_id % 1024) as f32 + 1.0) * 0.01 + (pos as f32) * 1e-4;
        for visit in 0..total_visits {
            let (phys_layer, pass) = resolve_visit_coordinates(
                visit,
                cfg.loop_start,
                cfg.loop_end,
                depth_cfg,
                cfg.total_physical_layers,
            )?;
            // Cross-check against canonical `ExecutionSite::compute_visit` formula!
            let expected_visit = ExecutionSite::compute_visit(
                phys_layer,
                pass,
                cfg.loop_start,
                cfg.loop_end,
                depth_cfg,
            )?;
            if expected_visit != visit {
                return Err(CoreError::InvalidLayout(
                    "visit coordinate mismatch against ExecutionSite::compute_visit",
                ));
            }

            let layer_factor = 1.0 + (phys_layer as f32) * 0.03 + (pass as f32) * 0.07;
            h_val = (h_val * 0.91 + layer_factor * 0.09).tanh();

            let kv_key = DepthStateSlotKey {
                isolation_domain: self.isolation_domain.clone(),
                depth_cfg,
                physical_layer: phys_layer,
                pass,
                state_kind: "kv".to_string(),
            };
            let kv_slot = self.state_slots.entry(kv_key).or_default();
            kv_slot.push(h_val);
            kv_slot.push(h_val * 0.5 + (pass as f32) * 0.01);

            let conv_key = DepthStateSlotKey {
                isolation_domain: self.isolation_domain.clone(),
                depth_cfg,
                physical_layer: phys_layer,
                pass,
                state_kind: "short_conv".to_string(),
            };
            let conv_slot = self
                .state_slots
                .entry(conv_key)
                .or_insert_with(|| vec![0.0_f32; 4]);
            conv_slot.copy_within(1.., 0);
            if let Some(last) = conv_slot.last_mut() {
                *last = h_val;
            }
        }
        self.committed_prefix_tokens.push(token_id);
        Ok(total_visits)
    }
}

/// Bounded-repeat, depth-bucketed session controller with deterministic fallback and atomic
/// cold-replay depth transitions (`A3.06`).
#[derive(Clone, Debug)]
pub struct DepthSessionController {
    config: DepthControllerConfig,
    bucket_scheduler: ComposeDepthBucketScheduler,
    sessions: BTreeMap<u64, DepthSessionRuntime>,
}

impl DepthSessionController {
    /// Constructs a validated [`DepthSessionController`], rejecting invalid depth bounds,
    /// empty allowed sets, or undeclared fallback configurations.
    pub fn new(config: DepthControllerConfig) -> CoreResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            bucket_scheduler: ComposeDepthBucketScheduler::new(),
            sessions: BTreeMap::new(),
        })
    }

    #[must_use]
    pub fn config(&self) -> &DepthControllerConfig {
        &self.config
    }

    /// Registers a new session locked at `initial_depth`, strictly rejecting duplicate `seq_id`
    /// or illegal depths.
    pub fn register_session(&mut self, seq_id: SeqId, initial_depth: usize) -> CoreResult<()> {
        if initial_depth > self.config.max_passes || initial_depth < self.config.min_passes {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("initial_depth".to_string()),
                format!("[{}, {}]", self.config.min_passes, self.config.max_passes),
                initial_depth.to_string(),
                "initial_depth must lie within controller [min_passes, max_passes]",
            )));
        }
        let lock = SessionDepthLock::lock(
            seq_id,
            self.config.plan_digest.clone(),
            initial_depth,
            self.config.allowed_depths.clone(),
            self.config.is_varying,
        )?;
        self.bucket_scheduler.register_session(lock.clone())?;
        self.sessions.insert(
            seq_id.0,
            DepthSessionRuntime {
                lock,
                isolation_domain: self.config.isolation_domain.clone(),
                committed_prefix_tokens: Vec::new(),
                state_slots: BTreeMap::new(),
                routing_steps_used: 0,
                elapsed_budget_ms: 0,
                epoch: 0,
                provenance: None,
                real_backend_digest: None,
            },
        );
        Ok(())
    }

    /// Returns homogeneous `(plan_digest, loop_passes)` execution batches.
    #[must_use]
    pub fn form_buckets(&self) -> BTreeMap<PlanDepthBucketKey, Vec<SeqId>> {
        self.bucket_scheduler.form_plan_depth_buckets()
    }

    /// Looks up a state slot ONLY if `key` matches BOTH the session's `isolation_domain` AND
    /// its current `depth_cfg` (forbidding cross-bucket / cross-depth state reuse).
    #[must_use]
    pub fn lookup_state_slot(&self, seq_id: SeqId, key: &DepthStateSlotKey) -> Option<&[f32]> {
        let sess = self.sessions.get(&seq_id.0)?;
        if key.isolation_domain != sess.isolation_domain || key.depth_cfg != sess.lock.locked_passes
        {
            return None;
        }
        sess.state_slots.get(key).map(Vec::as_slice)
    }

    /// Returns the canonical state digest of `seq_id`.
    pub fn session_state_digest(&self, seq_id: SeqId) -> CoreResult<String> {
        let sess = self.sessions.get(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session before querying state digest",
            ))
        })?;
        Ok(sess.effective_state_digest())
    }

    /// Returns the execution provenance locked onto `seq_id` (`None` before first step).
    #[must_use]
    pub fn session_provenance(&self, seq_id: SeqId) -> Option<DepthExecutionProvenance> {
        self.sessions.get(&seq_id.0).and_then(|s| s.provenance)
    }

    /// Returns the current locked depth of `seq_id`.
    pub fn session_depth(&self, seq_id: SeqId) -> Option<usize> {
        self.sessions.get(&seq_id.0).map(|s| s.lock.locked_passes)
    }

    /// Executes one controlled step under `LegalActionLattice`, routing budget, and timeout caps.
    ///
    /// - Exceeding `max_passes` or proposing an illegal action fails closed immediately.
    /// - Reaching `max_routing_steps` or `max_budget_ms` deterministically activates the
    ///   declared fixed fallback (`fallback_depth`, `fallback_action`).
    pub fn step_with_control(
        &mut self,
        seq_id: SeqId,
        token_id: u32,
        control: &ControlVector,
        step_latency_ms: u64,
    ) -> CoreResult<DepthStepOutcome> {
        if let Some(p) = control.target_loop_passes {
            if p > self.config.max_passes || p < self.config.min_passes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    &self.config.plan_digest,
                    Some(format!("session.{seq_id:?}")),
                    Some("target_loop_passes".to_string()),
                    format!("<= max_passes ({})", self.config.max_passes),
                    p.to_string(),
                    "requested loop passes exceed controller max_passes bound",
                )));
            }
        }
        self.bucket_scheduler
            .validate_step_control(seq_id, control, &self.config.lattice)?;

        let sess = self.sessions.get_mut(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session before stepping",
            ))
        })?;
        if sess.provenance == Some(DepthExecutionProvenance::RealSessionBackend) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("provenance".to_string()),
                "RealSessionBackend",
                "ScalarSimulatorReference",
                "cannot mix scalar simulator reference steps into a real backend session",
            )));
        }

        let next_steps = sess.routing_steps_used.saturating_add(1);
        let next_ms = sess.elapsed_budget_ms.saturating_add(step_latency_ms);
        let budget_reached =
            next_steps > self.config.max_routing_steps || next_ms > self.config.max_budget_ms;

        if budget_reached {
            let fb_depth = self
                .config
                .fallback_depth
                .ok_or(CoreError::Config("missing fallback_depth"))?;
            let fb_action = self
                .config
                .fallback_action
                .ok_or(CoreError::Config("missing fallback_action"))?;
            let reason = if next_steps > self.config.max_routing_steps {
                format!(
                    "routing_step_budget_reached:{}>{}",
                    next_steps, self.config.max_routing_steps
                )
            } else {
                format!(
                    "timeout_budget_reached:{}>{}",
                    next_ms, self.config.max_budget_ms
                )
            };
            sess.provenance = Some(DepthExecutionProvenance::ScalarSimulatorReference);
            return Ok(DepthStepOutcome {
                seq_id,
                applied_depth: fb_depth,
                applied_action: fb_action,
                fallback_activated: true,
                fallback_reason: Some(reason),
                routing_steps_used: sess.routing_steps_used,
                elapsed_budget_ms: sess.elapsed_budget_ms,
                visited_layers: 0,
                state_digest: sess.state_digest(),
                provenance: DepthExecutionProvenance::ScalarSimulatorReference,
            });
        }

        let visited_layers = sess.apply_token_to_slots(token_id, &self.config)?;
        sess.routing_steps_used = next_steps;
        sess.elapsed_budget_ms = next_ms;
        sess.provenance = Some(DepthExecutionProvenance::ScalarSimulatorReference);

        Ok(DepthStepOutcome {
            seq_id,
            applied_depth: sess.lock.locked_passes,
            applied_action: control.action,
            fallback_activated: false,
            fallback_reason: None,
            routing_steps_used: sess.routing_steps_used,
            elapsed_budget_ms: sess.elapsed_budget_ms,
            visited_layers,
            state_digest: sess.state_digest(),
            provenance: DepthExecutionProvenance::ScalarSimulatorReference,
        })
    }

    /// Drives one controlled step through a real stateful session backend (`NativeSession` /
    /// causal trunk), tagging the outcome explicitly as [`DepthExecutionProvenance::RealSessionBackend`].
    pub fn step_with_real_backend<B: RealDepthSessionBackend>(
        &mut self,
        seq_id: SeqId,
        token_id: u32,
        control: &ControlVector,
        step_latency_ms: u64,
        backend: &mut B,
    ) -> CoreResult<DepthStepOutcome> {
        if let Some(p) = control.target_loop_passes {
            if p > self.config.max_passes || p < self.config.min_passes {
                return Err(CoreError::compose(ComposeDiagnostic::new(
                    ComposeErrorCode::DepthUnsupported,
                    &self.config.plan_digest,
                    Some(format!("session.{seq_id:?}")),
                    Some("target_loop_passes".to_string()),
                    format!("<= max_passes ({})", self.config.max_passes),
                    p.to_string(),
                    "requested loop passes exceed controller max_passes bound",
                )));
            }
        }
        self.bucket_scheduler
            .validate_step_control(seq_id, control, &self.config.lattice)?;

        let sess = self.sessions.get_mut(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session before stepping with real backend",
            ))
        })?;
        if sess.provenance == Some(DepthExecutionProvenance::ScalarSimulatorReference) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("provenance".to_string()),
                "ScalarSimulatorReference",
                "RealSessionBackend",
                "cannot mix real session backend steps into a scalar simulator session",
            )));
        }

        let next_steps = sess.routing_steps_used.saturating_add(1);
        let next_ms = sess.elapsed_budget_ms.saturating_add(step_latency_ms);
        let budget_reached =
            next_steps > self.config.max_routing_steps || next_ms > self.config.max_budget_ms;

        if budget_reached {
            let fb_depth = self
                .config
                .fallback_depth
                .ok_or(CoreError::Config("missing fallback_depth"))?;
            let fb_action = self
                .config
                .fallback_action
                .ok_or(CoreError::Config("missing fallback_action"))?;
            let reason = if next_steps > self.config.max_routing_steps {
                format!(
                    "routing_step_budget_reached:{}>{}",
                    next_steps, self.config.max_routing_steps
                )
            } else {
                format!(
                    "timeout_budget_reached:{}>{}",
                    next_ms, self.config.max_budget_ms
                )
            };
            let current_digest = match &sess.real_backend_digest {
                Some(d) => d.clone(),
                None => backend.current_state_digest(seq_id)?,
            };
            sess.provenance = Some(DepthExecutionProvenance::RealSessionBackend);
            sess.real_backend_digest = Some(current_digest.clone());
            return Ok(DepthStepOutcome {
                seq_id,
                applied_depth: fb_depth,
                applied_action: fb_action,
                fallback_activated: true,
                fallback_reason: Some(reason),
                routing_steps_used: sess.routing_steps_used,
                elapsed_budget_ms: sess.elapsed_budget_ms,
                visited_layers: 0,
                state_digest: current_digest,
                provenance: DepthExecutionProvenance::RealSessionBackend,
            });
        }

        let receipt = backend.execute_token_at_depth(
            seq_id,
            &sess.isolation_domain,
            sess.lock.locked_passes,
            token_id,
            control,
        )?;
        sess.committed_prefix_tokens.push(token_id);
        sess.routing_steps_used = next_steps;
        sess.elapsed_budget_ms = next_ms;
        sess.provenance = Some(DepthExecutionProvenance::RealSessionBackend);
        sess.real_backend_digest = Some(receipt.state_digest.clone());

        Ok(DepthStepOutcome {
            seq_id,
            applied_depth: sess.lock.locked_passes,
            applied_action: control.action,
            fallback_activated: false,
            fallback_reason: None,
            routing_steps_used: sess.routing_steps_used,
            elapsed_budget_ms: sess.elapsed_budget_ms,
            visited_layers: receipt.visited_layers,
            state_digest: receipt.state_digest,
            provenance: DepthExecutionProvenance::RealSessionBackend,
        })
    }

    /// Atomically switches `seq_id` to `new_depth` via cold replay into an isolated candidate
    /// state, verifies exact KV/short-conv state digest parity against a fresh session at
    /// `new_depth`, and ONLY swaps on full success (keeping old session intact on any error!).
    pub fn switch_depth_with_cold_replay(
        &mut self,
        seq_id: SeqId,
        new_depth: usize,
    ) -> CoreResult<ColdReplayReport> {
        self.switch_depth_with_cold_replay_checked(seq_id, new_depth, |_, _| Ok(()))
    }

    /// Same as [`Self::switch_depth_with_cold_replay`], allowing a caller-provided verification
    /// hook before commit so failure recovery can be deterministically verified.
    pub fn switch_depth_with_cold_replay_checked<F>(
        &mut self,
        seq_id: SeqId,
        new_depth: usize,
        pre_commit_check: F,
    ) -> CoreResult<ColdReplayReport>
    where
        F: FnOnce(&str, &str) -> CoreResult<()>,
    {
        if new_depth == 0
            || new_depth < self.config.min_passes
            || new_depth > self.config.max_passes
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("new_depth".to_string()),
                format!(
                    "depth in [{}, {}]",
                    self.config.min_passes, self.config.max_passes
                ),
                new_depth.to_string(),
                "target depth exceeds controller bounds",
            )));
        }
        let existing = self.sessions.get(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session before cold replay depth switch",
            ))
        })?;
        if existing.provenance == Some(DepthExecutionProvenance::RealSessionBackend) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("provenance".to_string()),
                "switch_depth_with_real_backend",
                "switch_depth_with_cold_replay (scalar simulator)",
                "use switch_depth_with_real_backend for real backend sessions",
            )));
        }
        let old_depth = existing.lock.locked_passes;

        // 1. Validate depth transition on a cloned lock (zero mutation on failure!).
        let mut candidate_lock = existing.lock.clone();
        let new_kv_epoch = candidate_lock.cold_replay_to_depth(new_depth)?;

        // 2. Cold-replay committed prefix in a completely isolated candidate state.
        let mut candidate = DepthSessionRuntime {
            lock: candidate_lock.clone(),
            isolation_domain: existing.isolation_domain.clone(),
            committed_prefix_tokens: Vec::with_capacity(existing.committed_prefix_tokens.len()),
            state_slots: BTreeMap::new(),
            routing_steps_used: existing.routing_steps_used,
            elapsed_budget_ms: existing.elapsed_budget_ms,
            epoch: existing.epoch.saturating_add(1),
            provenance: Some(DepthExecutionProvenance::ScalarSimulatorReference),
            real_backend_digest: None,
        };
        for &tok in &existing.committed_prefix_tokens {
            let _ = candidate.apply_token_to_slots(tok, &self.config)?;
        }
        let candidate_digest = candidate.state_digest();

        // 3. Independently build a fresh session at `new_depth` and verify bit-exact parity!
        let fresh_lock = SessionDepthLock::lock(
            seq_id,
            self.config.plan_digest.clone(),
            new_depth,
            self.config.allowed_depths.clone(),
            self.config.is_varying,
        )?;
        let mut fresh = DepthSessionRuntime {
            lock: fresh_lock,
            isolation_domain: existing.isolation_domain.clone(),
            committed_prefix_tokens: Vec::with_capacity(existing.committed_prefix_tokens.len()),
            state_slots: BTreeMap::new(),
            routing_steps_used: 0,
            elapsed_budget_ms: 0,
            epoch: 0,
            provenance: Some(DepthExecutionProvenance::ScalarSimulatorReference),
            real_backend_digest: None,
        };
        for &tok in &existing.committed_prefix_tokens {
            let _ = fresh.apply_token_to_slots(tok, &self.config)?;
        }
        let fresh_digest = fresh.state_digest();
        if candidate_digest != fresh_digest {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("cold_replay_parity".to_string()),
                fresh_digest,
                candidate_digest,
                "cold replay candidate state diverged from fresh session reference",
            )));
        }
        pre_commit_check(&candidate_digest, &fresh_digest)?;

        // 4. Atomic commit: update both live session and bucket scheduler lock together!
        let replayed_tokens = candidate.committed_prefix_tokens.len();
        let new_epoch = candidate.epoch;
        if let Some(sched_lock) = self.bucket_scheduler.session_mut(seq_id) {
            *sched_lock = candidate_lock;
        }
        self.sessions.insert(seq_id.0, candidate);

        Ok(ColdReplayReport {
            seq_id,
            old_depth,
            new_depth,
            replayed_tokens,
            new_kv_cleared_epoch: new_kv_epoch,
            new_epoch,
            candidate_state_digest: candidate_digest,
            fresh_reference_digest: fresh_digest,
            provenance: DepthExecutionProvenance::ScalarSimulatorReference,
        })
    }

    /// Atomically switches `seq_id` to `new_depth` by delegating prefix cold-replay to a real
    /// session backend (`NativeSession` / causal trunk) and verifying exact parity (`D08`, `C06`).
    pub fn switch_depth_with_real_backend<B: RealDepthSessionBackend>(
        &mut self,
        seq_id: SeqId,
        new_depth: usize,
        backend: &mut B,
    ) -> CoreResult<ColdReplayReport> {
        if new_depth == 0
            || new_depth < self.config.min_passes
            || new_depth > self.config.max_passes
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("new_depth".to_string()),
                format!(
                    "depth in [{}, {}]",
                    self.config.min_passes, self.config.max_passes
                ),
                new_depth.to_string(),
                "target depth exceeds controller bounds",
            )));
        }
        let existing = self.sessions.get(&seq_id.0).ok_or_else(|| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::ValueUnknown,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                None,
                "registered session",
                "unknown seq_id",
                "register session before real-backend cold replay depth switch",
            ))
        })?;
        if existing.provenance == Some(DepthExecutionProvenance::ScalarSimulatorReference) {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("provenance".to_string()),
                "RealSessionBackend",
                "ScalarSimulatorReference",
                "cannot run real-backend cold replay on a scalar simulator session",
            )));
        }
        let old_depth = existing.lock.locked_passes;
        let mut candidate_lock = existing.lock.clone();
        let new_kv_epoch = candidate_lock.cold_replay_to_depth(new_depth)?;
        let prefix = existing.committed_prefix_tokens.clone();
        let domain = existing.isolation_domain.clone();

        let (candidate_digest, fresh_digest) =
            backend.cold_replay_prefix_to_depth(seq_id, &domain, old_depth, new_depth, &prefix)?;
        if candidate_digest.is_empty() || candidate_digest != fresh_digest {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &self.config.plan_digest,
                Some(format!("session.{seq_id:?}")),
                Some("cold_replay_parity".to_string()),
                fresh_digest,
                candidate_digest,
                "real backend cold replay candidate state diverged from fresh session reference",
            )));
        }

        let replayed_tokens = prefix.len();
        let new_epoch = if let Some(sess) = self.sessions.get_mut(&seq_id.0) {
            sess.lock = candidate_lock.clone();
            sess.epoch = sess.epoch.saturating_add(1);
            sess.provenance = Some(DepthExecutionProvenance::RealSessionBackend);
            sess.real_backend_digest = Some(candidate_digest.clone());
            sess.epoch
        } else {
            1
        };
        if let Some(sched_lock) = self.bucket_scheduler.session_mut(seq_id) {
            *sched_lock = candidate_lock;
        }

        Ok(ColdReplayReport {
            seq_id,
            old_depth,
            new_depth,
            replayed_tokens,
            new_kv_cleared_epoch: new_kv_epoch,
            new_epoch,
            candidate_state_digest: candidate_digest,
            fresh_reference_digest: fresh_digest,
            provenance: DepthExecutionProvenance::RealSessionBackend,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_controller_config() -> DepthControllerConfig {
        DepthControllerConfig {
            plan_digest: "plan-varloop-v1".to_string(),
            isolation_domain: "tenant-a:dom-1".to_string(),
            min_passes: 1,
            max_passes: 3,
            allowed_depths: vec![1, 2, 3],
            is_varying: true,
            lattice: LegalActionLattice {
                allowed_actions: vec![
                    ActionKind::EmitToken,
                    ActionKind::ContinueLoop,
                    ActionKind::HaltLoop,
                ],
                allowed_depths: vec![1, 2, 3],
            },
            max_routing_steps: 4,
            max_budget_ms: 100,
            fallback_depth: Some(1),
            fallback_action: Some(ActionKind::HaltLoop),
            total_physical_layers: 24,
            loop_start: 6,
            loop_end: 18,
        }
    }

    #[test]
    fn session_depth_lock_enforces_cold_replay_and_buckets_by_plan_and_depth() {
        let mut sched = ComposeDepthBucketScheduler::new();
        let s1 = SessionDepthLock::lock(SeqId(1), "planA", 2, vec![1, 2, 3, 4, 5], true).unwrap();
        let s2 = SessionDepthLock::lock(SeqId(2), "planA", 4, vec![1, 2, 3, 4, 5], true).unwrap();
        let s3 = SessionDepthLock::lock(SeqId(3), "planA", 2, vec![1, 2, 3, 4, 5], true).unwrap();
        sched.register_session(s1).unwrap();
        sched.register_session(s2).unwrap();
        sched.register_session(s3).unwrap();

        let buckets = sched.form_plan_depth_buckets();
        assert_eq!(buckets.len(), 2);
        assert_eq!(
            buckets[&PlanDepthBucketKey {
                plan_digest: "planA".to_string(),
                loop_passes: 2
            }]
                .len(),
            2
        );

        let lattice = LegalActionLattice {
            allowed_actions: vec![ActionKind::EmitToken, ActionKind::HaltLoop],
            allowed_depths: vec![1, 2, 3, 4, 5],
        };
        let bad_ctrl = ControlVector {
            step_index: 1,
            action: ActionKind::EmitToken,
            target_loop_passes: Some(5),
            writeback_gate_scale: 0.0,
            confidence: 0.9,
        };
        assert_eq!(
            sched
                .validate_step_control(SeqId(1), &bad_ctrl, &lattice)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        let epoch = sched
            .session_mut(SeqId(1))
            .unwrap()
            .cold_replay_to_depth(5)
            .unwrap();
        assert_eq!(epoch, 1);
        assert!(
            sched
                .validate_step_control(SeqId(1), &bad_ctrl, &lattice)
                .is_ok()
        );
    }

    #[test]
    fn t_a3_06_pos() {
        // 1. Verify visit 18 at depth 1 (physical layer 18, pass 0) NEVER collides with
        //    visit 18 at depth 2 (pass 2 physical layer 6)!
        let (phys_d1, pass_d1) = resolve_visit_coordinates(18, 6, 18, 1, 24).unwrap();
        let (phys_d2, pass_d2) = resolve_visit_coordinates(18, 6, 18, 2, 24).unwrap();
        assert_eq!((phys_d1, pass_d1), (18, 0));
        assert_eq!((phys_d2, pass_d2), (6, 1));
        let k_d1 = DepthStateSlotKey {
            isolation_domain: "tenant-a:dom-1".to_string(),
            depth_cfg: 1,
            physical_layer: phys_d1,
            pass: pass_d1,
            state_kind: "kv".to_string(),
        };
        let k_d2 = DepthStateSlotKey {
            isolation_domain: "tenant-a:dom-1".to_string(),
            depth_cfg: 2,
            physical_layer: phys_d2,
            pass: pass_d2,
            state_kind: "kv".to_string(),
        };
        assert_ne!(k_d1, k_d2);

        // 2. Execute within max passes, verify state slot lookup, and switch depth 1 -> 2 -> 1!
        let mut ctrl = DepthSessionController::new(sample_controller_config()).unwrap();
        ctrl.register_session(SeqId(1), 1).unwrap();
        let step_ctrl = |depth: usize, idx: u64| ControlVector {
            step_index: idx,
            action: ActionKind::EmitToken,
            target_loop_passes: Some(depth),
            writeback_gate_scale: 0.0,
            confidence: 0.9,
        };
        let o1 = ctrl
            .step_with_control(SeqId(1), 11, &step_ctrl(1, 0), 10)
            .unwrap();
        assert!(!o1.fallback_activated);
        assert_eq!(o1.visited_layers, 24);
        let o2 = ctrl
            .step_with_control(SeqId(1), 22, &step_ctrl(1, 1), 10)
            .unwrap();
        assert!(!o2.fallback_activated);
        let digest_d1_before = o2.state_digest.clone();
        assert!(ctrl.lookup_state_slot(SeqId(1), &k_d1).is_some());
        // Cross-depth lookup for depth 2 slot while locked at depth 1 returns None!
        assert!(ctrl.lookup_state_slot(SeqId(1), &k_d2).is_none());

        // Switch 1 -> 2 via cold replay: matches fresh cold session at depth 2 identically!
        let rep_1_to_2 = ctrl.switch_depth_with_cold_replay(SeqId(1), 2).unwrap();
        assert_eq!(rep_1_to_2.old_depth, 1);
        assert_eq!(rep_1_to_2.new_depth, 2);
        assert_eq!(rep_1_to_2.replayed_tokens, 2);
        assert_eq!(
            rep_1_to_2.candidate_state_digest,
            rep_1_to_2.fresh_reference_digest
        );
        assert!(ctrl.lookup_state_slot(SeqId(1), &k_d2).is_some());
        assert!(ctrl.lookup_state_slot(SeqId(1), &k_d1).is_none());

        // Switch 2 -> 1 via cold replay: matches original depth 1 state digest bit-identically!
        let rep_2_to_1 = ctrl.switch_depth_with_cold_replay(SeqId(1), 1).unwrap();
        assert_eq!(rep_2_to_1.candidate_state_digest, digest_d1_before);
        assert_eq!(
            rep_2_to_1.candidate_state_digest,
            rep_2_to_1.fresh_reference_digest
        );

        // 3. Budget / timeout limit deterministically activates fixed declared fallback!
        let o3 = ctrl
            .step_with_control(SeqId(1), 33, &step_ctrl(1, 2), 95) // 20 + 95 = 115 > 100ms
            .unwrap();
        assert!(o3.fallback_activated);
        assert_eq!(o3.applied_depth, 1);
        assert_eq!(o3.applied_action, ActionKind::HaltLoop);
        assert!(
            o3.fallback_reason
                .as_deref()
                .is_some_and(|r| r.contains("timeout_budget_reached"))
        );
    }

    #[test]
    fn t_a3_06_neg() {
        // 1. Empty allowed_passes MUST reject (fixes audit S11)!
        assert_eq!(
            SessionDepthLock::lock(SeqId(1), "planA", 1, Vec::new(), true)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        let mut empty_cfg = sample_controller_config();
        empty_cfg.allowed_depths.clear();
        assert_eq!(
            DepthSessionController::new(empty_cfg)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 2. Undeclared fallback MUST reject!
        let mut no_fb_cfg = sample_controller_config();
        no_fb_cfg.fallback_depth = None;
        assert_eq!(
            DepthSessionController::new(no_fb_cfg)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        let mut illegal_fb_cfg = sample_controller_config();
        illegal_fb_cfg.fallback_action = Some(ActionKind::Abstain); // not in lattice!
        assert_eq!(
            DepthSessionController::new(illegal_fb_cfg)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 3. Duplicate session registration MUST reject without overwriting!
        let mut ctrl = DepthSessionController::new(sample_controller_config()).unwrap();
        ctrl.register_session(SeqId(7), 1).unwrap();
        assert_eq!(
            ctrl.register_session(SeqId(7), 2)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert_eq!(ctrl.session_depth(SeqId(7)), Some(1));

        // 4. Exceeding max_passes rejected!
        let over_max = ControlVector {
            step_index: 0,
            action: ActionKind::EmitToken,
            target_loop_passes: Some(9),
            writeback_gate_scale: 0.0,
            confidence: 0.9,
        };
        assert_eq!(
            ctrl.step_with_control(SeqId(7), 5, &over_max, 5)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );

        // 5. Cross-domain state slot lookup returns None (zero cross-bucket reuse)!
        let ok_ctrl = ControlVector {
            step_index: 0,
            action: ActionKind::EmitToken,
            target_loop_passes: Some(1),
            writeback_gate_scale: 0.0,
            confidence: 0.9,
        };
        ctrl.step_with_control(SeqId(7), 5, &ok_ctrl, 5).unwrap();
        let wrong_domain_key = DepthStateSlotKey {
            isolation_domain: "tenant-evil:dom-9".to_string(),
            depth_cfg: 1,
            physical_layer: 6,
            pass: 0,
            state_kind: "kv".to_string(),
        };
        assert!(
            ctrl.lookup_state_slot(SeqId(7), &wrong_domain_key)
                .is_none()
        );

        // 6. Failed cold replay keeps old session lock, depth, and state 100% intact!
        let old_digest = ctrl.session_state_digest(SeqId(7)).unwrap();
        let err_replay = ctrl
            .switch_depth_with_cold_replay_checked(SeqId(7), 2, |_, _| {
                Err(CoreError::ResourceExhausted(
                    "simulated replay allocation failure",
                ))
            })
            .unwrap_err();
        assert!(matches!(err_replay, CoreError::ResourceExhausted(_)));
        assert_eq!(ctrl.session_depth(SeqId(7)), Some(1));
        assert_eq!(ctrl.session_state_digest(SeqId(7)).unwrap(), old_digest);
    }

    struct MockRealSessionBackend {
        per_seq: BTreeMap<u64, (usize, Vec<u32>)>,
        fail_next_step: bool,
        fail_next_replay: bool,
    }

    impl MockRealSessionBackend {
        fn new() -> Self {
            Self {
                per_seq: BTreeMap::new(),
                fail_next_step: false,
                fail_next_replay: false,
            }
        }

        fn digest_for(domain: &str, depth: usize, toks: &[u32]) -> String {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"real-session-v1:");
            bytes.extend_from_slice(domain.as_bytes());
            bytes.extend_from_slice(&(depth as u64).to_le_bytes());
            for &t in toks {
                bytes.extend_from_slice(&t.to_le_bytes());
            }
            sha256_hex(&bytes)
        }
    }

    impl RealDepthSessionBackend for MockRealSessionBackend {
        fn execute_token_at_depth(
            &mut self,
            seq_id: SeqId,
            isolation_domain: &str,
            locked_depth: usize,
            token_id: u32,
            _control: &ControlVector,
        ) -> CoreResult<RealDepthBackendStepReceipt> {
            if self.fail_next_step {
                self.fail_next_step = false;
                return Err(CoreError::ResourceExhausted("backend step OOM"));
            }
            let entry = self
                .per_seq
                .entry(seq_id.0)
                .or_insert_with(|| (locked_depth, Vec::new()));
            entry.0 = locked_depth;
            entry.1.push(token_id);
            let visited_layers = 6 + 12 * locked_depth + 6;
            Ok(RealDepthBackendStepReceipt {
                visited_layers,
                state_digest: Self::digest_for(isolation_domain, locked_depth, &entry.1),
            })
        }

        fn cold_replay_prefix_to_depth(
            &mut self,
            seq_id: SeqId,
            isolation_domain: &str,
            _old_depth: usize,
            new_depth: usize,
            prefix_tokens: &[u32],
        ) -> CoreResult<(String, String)> {
            if self.fail_next_replay {
                self.fail_next_replay = false;
                return Err(CoreError::ResourceExhausted("backend cold replay failed"));
            }
            let cand = Self::digest_for(isolation_domain, new_depth, prefix_tokens);
            let fresh = Self::digest_for(isolation_domain, new_depth, prefix_tokens);
            self.per_seq
                .insert(seq_id.0, (new_depth, prefix_tokens.to_vec()));
            Ok((cand, fresh))
        }

        fn current_state_digest(&self, seq_id: SeqId) -> CoreResult<String> {
            let (d, toks) = self
                .per_seq
                .get(&seq_id.0)
                .ok_or(CoreError::Config("unknown seq in real backend"))?;
            Ok(Self::digest_for("tenant-a:dom-1", *d, toks))
        }
    }

    #[test]
    fn real_depth_session_backend_separates_provenance_and_rolls_back_on_failure() {
        let mut ctrl = DepthSessionController::new(sample_controller_config()).unwrap();
        ctrl.register_session(SeqId(10), 1).unwrap();
        ctrl.register_session(SeqId(20), 1).unwrap();

        let ctrl_d1 = ControlVector {
            step_index: 0,
            action: ActionKind::EmitToken,
            target_loop_passes: Some(1),
            writeback_gate_scale: 0.0,
            confidence: 0.95,
        };

        // Legacy scalar path explicitly carries ScalarSimulatorReference provenance.
        let sim_out = ctrl.step_with_control(SeqId(10), 7, &ctrl_d1, 5).unwrap();
        assert_eq!(
            sim_out.provenance,
            DepthExecutionProvenance::ScalarSimulatorReference
        );

        // Real backend path explicitly carries RealSessionBackend provenance.
        let mut backend = MockRealSessionBackend::new();
        let real_out = ctrl
            .step_with_real_backend(SeqId(20), 7, &ctrl_d1, 5, &mut backend)
            .unwrap();
        assert_eq!(
            real_out.provenance,
            DepthExecutionProvenance::RealSessionBackend
        );
        assert_eq!(real_out.visited_layers, 24);
        assert_ne!(sim_out.state_digest, real_out.state_digest);

        // Mixing simulator and real backend on either session MUST fail closed!
        assert_eq!(
            ctrl.step_with_real_backend(SeqId(10), 8, &ctrl_d1, 5, &mut backend)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );
        assert_eq!(
            ctrl.step_with_control(SeqId(20), 8, &ctrl_d1, 5)
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );

        // Failed real backend step or replay leaves depth lock & digest untouched.
        let saved_digest = ctrl.session_state_digest(SeqId(20)).unwrap();
        backend.fail_next_step = true;
        assert!(
            ctrl.step_with_real_backend(SeqId(20), 9, &ctrl_d1, 5, &mut backend)
                .is_err()
        );
        assert_eq!(ctrl.session_state_digest(SeqId(20)).unwrap(), saved_digest);

        backend.fail_next_replay = true;
        assert!(
            ctrl.switch_depth_with_real_backend(SeqId(20), 3, &mut backend)
                .is_err()
        );
        assert_eq!(ctrl.session_depth(SeqId(20)), Some(1));
        assert_eq!(ctrl.session_state_digest(SeqId(20)).unwrap(), saved_digest);

        // Successful cold replay via real backend advances depth to 3 (48 visits/step).
        let rep = ctrl
            .switch_depth_with_real_backend(SeqId(20), 3, &mut backend)
            .unwrap();
        assert_eq!(rep.provenance, DepthExecutionProvenance::RealSessionBackend);
        assert_eq!(rep.new_depth, 3);
        assert_eq!(rep.replayed_tokens, 1);
        let ctrl_d3 = ControlVector {
            target_loop_passes: Some(3),
            ..ctrl_d1
        };
        let d3_out = ctrl
            .step_with_real_backend(SeqId(20), 9, &ctrl_d3, 10, &mut backend)
            .unwrap();
        assert_eq!(d3_out.visited_layers, 48);
    }
}
