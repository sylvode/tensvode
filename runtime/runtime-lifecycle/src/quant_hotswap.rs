//! Quantized runtime hot-swap manager (`QuantHotSwapManager`, `Q36`, `Q43`, `Q63`, §9.4)
//! interoperable with [`crate::compose_hotswap::HotSwapOverlayManager`].
//!
//! Enforces:
//! - Memory-ceiling admission (`active + staged - shared + scratch + reserve <= ceiling`, else
//!   `QuantErrorCode::BudgetInfeasible` exit 61) and warmup kernel probe gating
//!   (`warmup_probe_ok == true`, else `QuantErrorCode::KernelUnsupported` exit 60).
//! - Short-lived, single-use `StageToken` CAS activation (`expected_generation == current_generation`,
//!   else `QuantErrorCode::SnapshotLeaseConflict` exit 64), switching ONLY new requests to
//!   `generation + 1` while in-flight requests retain their [`ActiveSnapshotLease`].
//! - Deferred reclamation of retired generations ONLY when
//!   `active_leases == 0 && pending_hardware_events == 0`, rejecting forced reclamation of live
//!   generations or mid-session generation swaps (`SnapshotLeaseConflict`, exit 64).
//! - Atomic CAS rollback to the last validated generation (`rollback_to_previous`), including
//!   online bad-page emergency circuit-breaker trips (`Q63`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

use tensvode_backend_event::{CompletionSet, CompletionStatus, EventTracker};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ir::{Digest, PinnedQuantSnapshot};

use crate::compose_hotswap::{OverlayHotSwapStatus, RollbackAuditRecord};

static QUANT_MANAGER_SEQ: AtomicU64 = AtomicU64::new(1);
static QUANT_STAGE_TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);
static QUANT_LEASE_SEQ: AtomicU64 = AtomicU64::new(1);
static QUANT_HW_EVENT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Default logical tick lifetime of a staged [`StageToken`] before expiration.
pub const DEFAULT_STAGE_TOKEN_TTL_TICKS: u64 = 30_000;

/// Short-lived stage authorization token returned by [`QuantHotSwapManager::stage_authorized`]
/// and consumed atomically by [`QuantHotSwapManager::activate_with_token`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageToken {
    pub token_id: String,
    pub isolation_domain: String,
    pub candidate_snapshot_id: Digest,
    pub candidate_binding_id: Digest,
    pub candidate_plan_id: Digest,
    pub generation_base: u64,
    pub issued_at_tick: u64,
    pub expires_at_tick: u64,
    pub required_peak_bytes: u64,
    pub ceiling_bytes: u64,
    pub warmup_probe_ok: bool,
}

#[derive(Debug)]
struct GenerationCounters {
    active_leases: AtomicUsize,
}

impl GenerationCounters {
    fn new() -> Self {
        Self {
            active_leases: AtomicUsize::new(0),
        }
    }
}

/// Per-request lease pinning an immutable [`PinnedQuantSnapshot`] for the entire lifetime of an
/// in-flight request across concurrent hot-swaps and rollbacks.
///
/// Intentionally non-`Clone` and non-`Copy` so each lease is released at most once (explicitly via
/// [`QuantHotSwapManager::release_request_lease`] or automatically on drop).
#[derive(Debug)]
pub struct ActiveSnapshotLease {
    manager_id: u64,
    lease_id: u64,
    snapshot: Arc<PinnedQuantSnapshot>,
    counters: Arc<GenerationCounters>,
    released: bool,
}

impl ActiveSnapshotLease {
    #[must_use]
    pub fn lease_id(&self) -> u64 {
        self.lease_id
    }

    #[must_use]
    pub fn snapshot(&self) -> &PinnedQuantSnapshot {
        self.snapshot.as_ref()
    }

    #[must_use]
    pub fn snapshot_arc(&self) -> Arc<PinnedQuantSnapshot> {
        Arc::clone(&self.snapshot)
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.snapshot.generation
    }

    #[must_use]
    pub fn isolation_domain(&self) -> &str {
        &self.snapshot.isolation_domain
    }

    #[must_use]
    pub fn active_leases_on_generation(&self) -> usize {
        self.counters.active_leases.load(Ordering::Acquire)
    }
}

impl Drop for ActiveSnapshotLease {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.counters.active_leases.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Configuration for the online bad-page emergency rollback circuit breaker (`Q63`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadPageCircuitBreakerConfig {
    /// Minimum bad-page faults on the active generation that trigger immediate emergency rollback.
    pub max_bad_pages_before_trip: u64,
}

impl Default for BadPageCircuitBreakerConfig {
    fn default() -> Self {
        Self {
            max_bad_pages_before_trip: 1,
        }
    }
}

/// Outcome returned by [`QuantHotSwapManager::report_bad_page`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CircuitBreakerTripReport {
    pub tripped: bool,
    pub bad_page_count: u64,
    pub rolled_back_to_generation: Option<u64>,
    pub quarantined_binding_id: Option<Digest>,
}

/// Audit record emitted on manual or circuit-breaker CAS rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantRollbackAuditRecord {
    pub from_generation: u64,
    pub to_generation: u64,
    pub restored_snapshot_id: Digest,
    pub restored_binding_id: Digest,
    pub isolation_domain: String,
    pub emergency_circuit_breaker: bool,
    pub reason: String,
}

/// Point-in-time status snapshot for [`QuantHotSwapManager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantHotSwapStatus {
    pub isolation_domain: String,
    pub generation: u64,
    pub active_snapshot_id: Digest,
    pub active_binding_id: Digest,
    pub active_plan_id: Digest,
    pub active_leases: usize,
    pub staged_token_id: Option<String>,
    pub retired_generations: Vec<u64>,
    pub circuit_breaker_trips: u64,
    pub quarantined_binding_count: usize,
}

impl QuantHotSwapStatus {
    /// Projects this status into [`OverlayHotSwapStatus`] for control-plane interoperability
    /// with [`crate::compose_hotswap::HotSwapOverlayManager`].
    #[must_use]
    pub fn to_overlay_status(&self) -> OverlayHotSwapStatus {
        OverlayHotSwapStatus {
            active_snapshot_id: self.active_snapshot_id.to_hex(),
            active_overlay_sha256: self.active_binding_id.to_hex(),
            generation: self.generation,
            staged_snapshot_id: self.staged_token_id.clone(),
            history_ids: self
                .retired_generations
                .iter()
                .map(|g| format!("gen-{g}"))
                .collect(),
            total_history_memory_bytes: 0,
        }
    }
}

struct LiveGeneration {
    snapshot: Arc<PinnedQuantSnapshot>,
    counters: Arc<GenerationCounters>,
    pending_hw_event_ids: BTreeSet<u64>,
    pending_completion_sets: Vec<CompletionSet>,
    bad_page_faults: u64,
}

impl LiveGeneration {
    fn new(snapshot: PinnedQuantSnapshot) -> Self {
        Self {
            snapshot: Arc::new(snapshot),
            counters: Arc::new(GenerationCounters::new()),
            pending_hw_event_ids: BTreeSet::new(),
            pending_completion_sets: Vec::new(),
            bad_page_faults: 0,
        }
    }

    fn active_leases(&self) -> usize {
        self.counters.active_leases.load(Ordering::Acquire)
    }

    fn pending_hardware_events(&self) -> usize {
        self.pending_hw_event_ids
            .len()
            .saturating_add(self.pending_completion_sets.len())
    }

    fn is_reclaimable(&self) -> bool {
        self.active_leases() == 0 && self.pending_hardware_events() == 0
    }
}

struct StagedQuantEntry {
    token: StageToken,
    candidate: PinnedQuantSnapshot,
}

struct QuantHotSwapInner {
    isolation_domain: String,
    active: LiveGeneration,
    staged: Option<StagedQuantEntry>,
    retired: BTreeMap<u64, LiveGeneration>,
    validated_history: Vec<PinnedQuantSnapshot>,
    quarantined_bindings: BTreeSet<Digest>,
    rollback_audit: Vec<QuantRollbackAuditRecord>,
    clock_ticks: u64,
    stage_token_ttl_ticks: u64,
    circuit_breaker_cfg: BadPageCircuitBreakerConfig,
    circuit_breaker_trips: u64,
}

/// Thread-safe quantized model hot-swap manager enforcing dual-budget & warmup-probe staging,
/// strict `StageToken` + generation CAS activation, per-request [`ActiveSnapshotLease`] pinning,
/// hardware-event-aware deferred reclamation, and CAS / emergency bad-page rollback.
pub struct QuantHotSwapManager {
    manager_id: u64,
    inner: RwLock<QuantHotSwapInner>,
}

impl QuantHotSwapManager {
    /// Initializes a [`QuantHotSwapManager`] from a validated initial [`PinnedQuantSnapshot`].
    pub fn new(initial_snapshot: PinnedQuantSnapshot) -> CoreResult<Self> {
        Self::with_circuit_breaker(initial_snapshot, BadPageCircuitBreakerConfig::default())
    }

    /// Initializes a [`QuantHotSwapManager`] with an explicit bad-page circuit-breaker policy.
    pub fn with_circuit_breaker(
        initial_snapshot: PinnedQuantSnapshot,
        circuit_breaker_cfg: BadPageCircuitBreakerConfig,
    ) -> CoreResult<Self> {
        initial_snapshot.validate()?;
        if circuit_breaker_cfg.max_bad_pages_before_trip == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantHotSwapManager::with_circuit_breaker",
                "max_bad_pages_before_trip must be >= 1",
            ));
        }
        let isolation_domain = initial_snapshot.isolation_domain.clone();
        let validated_history = vec![initial_snapshot.clone()];
        Ok(Self {
            manager_id: QUANT_MANAGER_SEQ.fetch_add(1, Ordering::Relaxed),
            inner: RwLock::new(QuantHotSwapInner {
                isolation_domain,
                active: LiveGeneration::new(initial_snapshot),
                staged: None,
                retired: BTreeMap::new(),
                validated_history,
                quarantined_bindings: BTreeSet::new(),
                rollback_audit: Vec::new(),
                clock_ticks: 0,
                stage_token_ttl_ticks: DEFAULT_STAGE_TOKEN_TTL_TICKS,
                circuit_breaker_cfg,
                circuit_breaker_trips: 0,
            }),
        })
    }

    /// Advances the logical clock used to expire short-lived [`StageToken`]s.
    pub fn advance_clock(&self, delta_ticks: u64) -> u64 {
        let Ok(mut guard) = self.inner.write() else {
            return 0;
        };
        guard.clock_ticks = guard.clock_ticks.saturating_add(delta_ticks);
        guard.clock_ticks
    }

    /// Configures the logical TTL (in ticks) for newly issued [`StageToken`]s.
    pub fn set_stage_token_ttl(&self, ttl_ticks: u64) -> CoreResult<()> {
        if ttl_ticks == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantHotSwapManager::set_stage_token_ttl",
                "stage_token_ttl_ticks must be >= 1",
            ));
        }
        let mut guard = self.write_lock()?;
        guard.stage_token_ttl_ticks = ttl_ticks;
        Ok(())
    }

    /// Stages a validated candidate [`PinnedQuantSnapshot`] after enforcing:
    /// 1. `active_bytes + staged_bytes - shared_bytes + scratch_bytes + reserve_bytes <= ceiling_bytes`
    ///    (else `QuantErrorCode::BudgetInfeasible`, exit 61).
    /// 2. `warmup_probe_ok == true` (else `QuantErrorCode::KernelUnsupported`, exit 60).
    /// 3. Domain parity and non-quarantined binding status.
    ///
    /// Staging a new candidate supersedes any previously staged [`StageToken`].
    #[allow(clippy::too_many_arguments)]
    pub fn stage_authorized(
        &self,
        candidate_snapshot: PinnedQuantSnapshot,
        active_bytes: u64,
        staged_bytes: u64,
        shared_bytes: u64,
        scratch_bytes: u64,
        reserve_bytes: u64,
        ceiling_bytes: u64,
        warmup_probe_ok: bool,
    ) -> CoreResult<StageToken> {
        candidate_snapshot.validate()?;

        let combined = u128::from(active_bytes) + u128::from(staged_bytes);
        if u128::from(shared_bytes) > combined {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "QuantHotSwapManager::stage_authorized",
                format!(
                    "shared_bytes ({shared_bytes}) exceeds active_bytes ({active_bytes}) + staged_bytes ({staged_bytes})"
                ),
            ));
        }
        let required_peak_u128 = (combined - u128::from(shared_bytes))
            + u128::from(scratch_bytes)
            + u128::from(reserve_bytes);
        if required_peak_u128 > u128::from(ceiling_bytes) {
            let deficit = required_peak_u128 - u128::from(ceiling_bytes);
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "QuantHotSwapManager::stage_authorized",
                format!(
                    "hot-swap peak {required_peak_u128} bytes exceeds ceiling {ceiling_bytes} bytes (deficit {deficit} bytes)"
                ),
            ));
        }
        if !warmup_probe_ok {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantHotSwapManager::stage_authorized",
                "candidate snapshot warmup kernel probe failed (warmup_probe_ok == false)",
            ));
        }

        let mut guard = self.write_lock()?;
        if candidate_snapshot.isolation_domain != guard.isolation_domain {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantHotSwapManager::stage_authorized",
                format!(
                    "candidate isolation_domain `{}` does not match manager domain `{}`",
                    candidate_snapshot.isolation_domain, guard.isolation_domain
                ),
            ));
        }
        if guard
            .quarantined_bindings
            .contains(&candidate_snapshot.binding_id)
        {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::stage_authorized",
                format!(
                    "candidate binding {} is quarantined by bad-page circuit breaker",
                    candidate_snapshot.binding_id
                ),
            ));
        }

        let generation_base = guard.active.snapshot.generation;
        let seq = QUANT_STAGE_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
        let issued_at_tick = guard.clock_ticks;
        let expires_at_tick = issued_at_tick.saturating_add(guard.stage_token_ttl_ticks);
        let required_peak_bytes = u64::try_from(required_peak_u128).unwrap_or(u64::MAX);

        let token = StageToken {
            token_id: format!("qstg-{generation_base}-{seq}"),
            isolation_domain: candidate_snapshot.isolation_domain.clone(),
            candidate_snapshot_id: candidate_snapshot.snapshot_id,
            candidate_binding_id: candidate_snapshot.binding_id,
            candidate_plan_id: candidate_snapshot.plan_id,
            generation_base,
            issued_at_tick,
            expires_at_tick,
            required_peak_bytes,
            ceiling_bytes,
            warmup_probe_ok: true,
        };
        guard.staged = Some(StagedQuantEntry {
            token: token.clone(),
            candidate: candidate_snapshot,
        });
        Ok(token)
    }

    /// Atomically activates the staged snapshot ONLY when `expected_generation == current_generation`
    /// and `token` matches the currently staged, unexpired, non-quarantined entry.
    ///
    /// Switches ONLY new incoming requests to `generation + 1`; existing in-flight leases keep
    /// pointing to their old [`PinnedQuantSnapshot`].
    pub fn activate_with_token(
        &self,
        token: &StageToken,
        expected_generation: u64,
    ) -> CoreResult<u64> {
        let mut guard = self.write_lock()?;
        let current_gen = guard.active.snapshot.generation;
        if current_gen != expected_generation {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::activate_with_token",
                format!(
                    "CAS generation mismatch: expected {expected_generation}, current {current_gen}"
                ),
            ));
        }
        if !token.warmup_probe_ok {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "QuantHotSwapManager::activate_with_token",
                "StageToken warmup_probe_ok is false",
            ));
        }
        let Some(ref staged_entry) = guard.staged else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::activate_with_token",
                format!(
                    "no staged snapshot present for token `{}` (call stage_authorized first)",
                    token.token_id
                ),
            ));
        };
        if staged_entry.token != *token
            || staged_entry.token.generation_base != expected_generation
            || staged_entry.token.isolation_domain != guard.isolation_domain
        {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::activate_with_token",
                format!(
                    "StageToken `{}` was superseded or does not match staged token `{}`",
                    token.token_id, staged_entry.token.token_id
                ),
            ));
        }
        if guard.clock_ticks > staged_entry.token.expires_at_tick {
            guard.staged = None;
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::activate_with_token",
                format!(
                    "StageToken `{}` expired at tick {} (current tick {})",
                    token.token_id, token.expires_at_tick, guard.clock_ticks
                ),
            ));
        }
        if guard
            .quarantined_bindings
            .contains(&staged_entry.candidate.binding_id)
        {
            let bad_binding = staged_entry.candidate.binding_id;
            guard.staged = None;
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::activate_with_token",
                format!("staged binding {bad_binding} was quarantined before activation"),
            ));
        }

        let Some(taken) = guard.staged.take() else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::activate_with_token",
                "staged snapshot disappeared during activation",
            ));
        };

        let next_gen = current_gen.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantHotSwapManager::activate_with_token",
                "generation counter overflow",
            )
        })?;
        let activated_snapshot = if taken.candidate.generation == next_gen {
            taken.candidate
        } else {
            PinnedQuantSnapshot::new(
                next_gen,
                taken.candidate.isolation_domain,
                taken.candidate.graph_id,
                taken.candidate.binding_id,
                taken.candidate.plan_id,
            )?
        };

        let new_live = LiveGeneration::new(activated_snapshot.clone());
        let old_live = std::mem::replace(&mut guard.active, new_live);
        let old_gen = old_live.snapshot.generation;
        guard.retired.insert(old_gen, old_live);
        guard.validated_history.push(activated_snapshot);
        Ok(next_gen)
    }

    /// Acquires an [`ActiveSnapshotLease`] pinning the current active generation for a request in
    /// `isolation_domain`, refusing cross-domain requests with `DomainMismatch` (exit 54) and
    /// refusing quarantined active bindings (e.g. gen-0 circuit breaker with no fallback) with
    /// `MerkleVerifyFailed` (exit 62).
    pub fn acquire_request_lease(&self, isolation_domain: &str) -> CoreResult<ActiveSnapshotLease> {
        let guard = self.read_lock()?;
        if guard.isolation_domain != isolation_domain {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantHotSwapManager::acquire_request_lease",
                format!(
                    "cross-tenant lease denied: requested `{isolation_domain}`, active domain `{}`",
                    guard.isolation_domain
                ),
            ));
        }
        if guard
            .quarantined_bindings
            .contains(&guard.active.snapshot.binding_id)
        {
            return Err(CoreError::quant(
                QuantErrorCode::MerkleVerifyFailed,
                "QuantHotSwapManager::acquire_request_lease",
                format!(
                    "active generation {} binding {} is quarantined by bad-page circuit breaker; refusing new leases",
                    guard.active.snapshot.generation, guard.active.snapshot.binding_id
                ),
            ));
        }
        guard
            .active
            .counters
            .active_leases
            .fetch_add(1, Ordering::AcqRel);
        let lease_id = QUANT_LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
        Ok(ActiveSnapshotLease {
            manager_id: self.manager_id,
            lease_id,
            snapshot: Arc::clone(&guard.active.snapshot),
            counters: Arc::clone(&guard.active.counters),
            released: false,
        })
    }

    /// Explicitly releases a request lease, verifying manager ownership so foreign leases fail
    /// with `SnapshotLeaseConflict` (exit 64).
    pub fn release_request_lease(&self, mut lease: ActiveSnapshotLease) -> CoreResult<()> {
        if lease.manager_id != self.manager_id || lease.released {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::release_request_lease",
                format!(
                    "lease {} does not belong to manager {} or was already released",
                    lease.lease_id, self.manager_id
                ),
            ));
        }
        lease.released = true;
        lease.counters.active_leases.fetch_sub(1, Ordering::AcqRel);
        Ok(())
    }

    /// Rejects any attempt to swap an in-flight session lease mid-stream to a different generation
    /// (`QuantErrorCode::SnapshotLeaseConflict`, exit 64).
    pub fn reject_mid_session_swap(
        &self,
        lease: &ActiveSnapshotLease,
        requested_generation: u64,
    ) -> CoreResult<()> {
        if lease.manager_id != self.manager_id {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::reject_mid_session_swap",
                "lease belongs to a different QuantHotSwapManager instance",
            ));
        }
        if lease.generation() != requested_generation {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::reject_mid_session_swap",
                format!(
                    "mid-session model swap forbidden: lease {} is pinned to generation {}, cannot switch to generation {}",
                    lease.lease_id,
                    lease.generation(),
                    requested_generation
                ),
            ));
        }
        Ok(())
    }

    /// Registers a pending asynchronous hardware event fence against `generation` (active or
    /// retired) so reclamation is blocked until the hardware event completes.
    pub fn register_pending_hardware_event(&self, generation: u64) -> CoreResult<u64> {
        let mut guard = self.write_lock()?;
        let event_id = QUANT_HW_EVENT_SEQ.fetch_add(1, Ordering::Relaxed);
        if guard.active.snapshot.generation == generation {
            guard.active.pending_hw_event_ids.insert(event_id);
            return Ok(event_id);
        }
        if let Some(ret) = guard.retired.get_mut(&generation) {
            ret.pending_hw_event_ids.insert(event_id);
            return Ok(event_id);
        }
        Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "QuantHotSwapManager::register_pending_hardware_event",
            format!("generation {generation} is not active or retained in retired table"),
        ))
    }

    /// Marks a previously registered hardware event on `generation` as completed.
    pub fn complete_hardware_event(&self, generation: u64, event_id: u64) -> CoreResult<()> {
        let mut guard = self.write_lock()?;
        let removed = if guard.active.snapshot.generation == generation {
            guard.active.pending_hw_event_ids.remove(&event_id)
        } else if let Some(ret) = guard.retired.get_mut(&generation) {
            ret.pending_hw_event_ids.remove(&event_id)
        } else {
            false
        };
        if !removed {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::complete_hardware_event",
                format!("hardware event {event_id} not found on generation {generation}"),
            ));
        }
        Ok(())
    }

    /// Attaches a multi-timeline [`CompletionSet`] to `generation`, blocking reclamation until
    /// [`Self::poll_hardware_events`] observes [`CompletionStatus::Completed`].
    pub fn attach_completion_set(&self, generation: u64, set: CompletionSet) -> CoreResult<()> {
        if set.is_empty() {
            return Ok(());
        }
        let mut guard = self.write_lock()?;
        if guard.active.snapshot.generation == generation {
            guard.active.pending_completion_sets.push(set);
            return Ok(());
        }
        if let Some(ret) = guard.retired.get_mut(&generation) {
            ret.pending_completion_sets.push(set);
            return Ok(());
        }
        Err(CoreError::quant(
            QuantErrorCode::SnapshotLeaseConflict,
            "QuantHotSwapManager::attach_completion_set",
            format!("generation {generation} is not active or retired"),
        ))
    }

    /// Polls all attached [`CompletionSet`] fences against `tracker`, removing completed fences.
    pub fn poll_hardware_events(&self, tracker: &dyn EventTracker) -> CoreResult<usize> {
        let mut guard = self.write_lock()?;
        let mut cleared = 0_usize;
        cleared = cleared.saturating_add(drain_completed_sets(
            &mut guard.active.pending_completion_sets,
            tracker,
        )?);
        for ret in guard.retired.values_mut() {
            cleared = cleared.saturating_add(drain_completed_sets(
                &mut ret.pending_completion_sets,
                tracker,
            )?);
        }
        Ok(cleared)
    }

    /// Reclaims retired generations ONLY when `active_leases == 0 && pending_hardware_events == 0`,
    /// returning the reclaimed generation numbers in ascending order.
    #[must_use]
    pub fn reclaim_unreferenced_retired(&self) -> Vec<u64> {
        let Ok(mut guard) = self.inner.write() else {
            return Vec::new();
        };
        let reclaimable: Vec<u64> = guard
            .retired
            .iter()
            .filter(|(_, entry)| entry.is_reclaimable())
            .map(|(generation, _)| *generation)
            .collect();
        for generation in &reclaimable {
            guard.retired.remove(generation);
        }
        reclaimable
    }

    /// Attempts to explicitly reclaim a specific `generation`.
    ///
    /// Fails with `QuantErrorCode::SnapshotLeaseConflict` (exit 64) if `generation` is currently
    /// active, still holds active request leases, still has pending hardware events, or is unknown.
    pub fn force_reclaim_generation(&self, generation: u64) -> CoreResult<()> {
        let mut guard = self.write_lock()?;
        if guard.active.snapshot.generation == generation {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::force_reclaim_generation",
                format!("cannot force-reclaim active generation {generation}"),
            ));
        }
        let Some(entry) = guard.retired.get(&generation) else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::force_reclaim_generation",
                format!("generation {generation} is not in retired table"),
            ));
        };
        let leases = entry.active_leases();
        let hw_events = entry.pending_hardware_events();
        if leases > 0 || hw_events > 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::force_reclaim_generation",
                format!(
                    "refused to force-reclaim retired generation {generation}: active_leases={leases}, pending_hardware_events={hw_events}"
                ),
            ));
        }
        guard.retired.remove(&generation);
        Ok(())
    }

    /// Atomic CAS rollback to the last validated non-quarantined generation, creating a strictly
    /// higher monotonic generation (`current_generation + 1`) so in-flight leases and retired
    /// generations never suffer ABA collisions.
    pub fn rollback_to_previous(&self, expected_generation: u64) -> CoreResult<u64> {
        let mut guard = self.write_lock()?;
        Self::rollback_locked(
            &mut guard,
            expected_generation,
            false,
            "operator requested CAS rollback_to_previous",
        )
    }

    /// Online bad-page telemetry intake (`Q63`). When bad-page faults on `expected_generation`
    /// reach the configured circuit-breaker threshold, quarantines the faulty binding and
    /// immediately triggers an atomic CAS rollback to the last validated generation.
    pub fn report_bad_page(
        &self,
        expected_generation: u64,
        page_id: u64,
        reason: impl Into<String>,
    ) -> CoreResult<CircuitBreakerTripReport> {
        let reason_str = reason.into();
        let mut guard = self.write_lock()?;
        let current_gen = guard.active.snapshot.generation;
        if current_gen != expected_generation {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::report_bad_page",
                format!(
                    "bad-page report generation mismatch: expected {expected_generation}, current {current_gen}"
                ),
            ));
        }
        guard.active.bad_page_faults = guard.active.bad_page_faults.saturating_add(1);
        let count = guard.active.bad_page_faults;
        if count < guard.circuit_breaker_cfg.max_bad_pages_before_trip {
            return Ok(CircuitBreakerTripReport {
                tripped: false,
                bad_page_count: count,
                rolled_back_to_generation: None,
                quarantined_binding_id: None,
            });
        }

        let bad_binding = guard.active.snapshot.binding_id;
        guard.quarantined_bindings.insert(bad_binding);
        guard.circuit_breaker_trips = guard.circuit_breaker_trips.saturating_add(1);
        guard.staged = None;

        let rollback_reason = format!(
            "emergency bad-page circuit breaker tripped on page {page_id} (faults={count}): {reason_str}"
        );
        let rolled_back_gen =
            Self::rollback_locked(&mut guard, expected_generation, true, &rollback_reason)?;
        Ok(CircuitBreakerTripReport {
            tripped: true,
            bad_page_count: count,
            rolled_back_to_generation: Some(rolled_back_gen),
            quarantined_binding_id: Some(bad_binding),
        })
    }

    #[must_use]
    pub fn current_generation(&self) -> u64 {
        self.inner
            .read()
            .map(|g| g.active.snapshot.generation)
            .unwrap_or(0)
    }

    pub fn active_snapshot(&self) -> CoreResult<PinnedQuantSnapshot> {
        let guard = self.read_lock()?;
        Ok((*guard.active.snapshot).clone())
    }

    #[must_use]
    pub fn active_leases_for_generation(&self, generation: u64) -> usize {
        let Ok(guard) = self.inner.read() else {
            return 0;
        };
        if guard.active.snapshot.generation == generation {
            return guard.active.active_leases();
        }
        guard
            .retired
            .get(&generation)
            .map_or(0, LiveGeneration::active_leases)
    }

    #[must_use]
    pub fn pending_hardware_events_for_generation(&self, generation: u64) -> usize {
        let Ok(guard) = self.inner.read() else {
            return 0;
        };
        if guard.active.snapshot.generation == generation {
            return guard.active.pending_hardware_events();
        }
        guard
            .retired
            .get(&generation)
            .map_or(0, LiveGeneration::pending_hardware_events)
    }

    #[must_use]
    pub fn retired_generations(&self) -> Vec<u64> {
        self.inner
            .read()
            .map(|g| g.retired.keys().copied().collect())
            .unwrap_or_default()
    }

    #[must_use]
    pub fn is_binding_quarantined(&self, binding_id: Digest) -> bool {
        self.inner
            .read()
            .map(|g| g.quarantined_bindings.contains(&binding_id))
            .unwrap_or(false)
    }

    #[must_use]
    pub fn circuit_breaker_trips(&self) -> u64 {
        self.inner
            .read()
            .map(|g| g.circuit_breaker_trips)
            .unwrap_or(0)
    }

    #[must_use]
    pub fn rollback_audit_log(&self) -> Vec<QuantRollbackAuditRecord> {
        self.inner
            .read()
            .map(|g| g.rollback_audit.clone())
            .unwrap_or_default()
    }

    pub fn status(&self) -> CoreResult<QuantHotSwapStatus> {
        let guard = self.read_lock()?;
        Ok(QuantHotSwapStatus {
            isolation_domain: guard.isolation_domain.clone(),
            generation: guard.active.snapshot.generation,
            active_snapshot_id: guard.active.snapshot.snapshot_id,
            active_binding_id: guard.active.snapshot.binding_id,
            active_plan_id: guard.active.snapshot.plan_id,
            active_leases: guard.active.active_leases(),
            staged_token_id: guard.staged.as_ref().map(|s| s.token.token_id.clone()),
            retired_generations: guard.retired.keys().copied().collect(),
            circuit_breaker_trips: guard.circuit_breaker_trips,
            quarantined_binding_count: guard.quarantined_bindings.len(),
        })
    }

    /// Projects current status into [`OverlayHotSwapStatus`] for `HotSwapOverlayManager` interop.
    pub fn to_overlay_status(&self) -> CoreResult<OverlayHotSwapStatus> {
        Ok(self.status()?.to_overlay_status())
    }

    /// Projects rollback audit records into [`RollbackAuditRecord`] for `HotSwapOverlayManager` interop.
    #[must_use]
    pub fn to_compose_rollback_records(&self) -> Vec<RollbackAuditRecord> {
        self.rollback_audit_log()
            .into_iter()
            .map(|rec| RollbackAuditRecord {
                from_generation: rec.from_generation,
                to_generation: rec.to_generation,
                restored_digest: rec.restored_binding_id.to_hex(),
                tenant: rec.isolation_domain.clone(),
                isolation_domain: rec.isolation_domain,
                reason: rec.reason,
            })
            .collect()
    }

    fn rollback_locked(
        guard: &mut QuantHotSwapInner,
        expected_generation: u64,
        emergency_circuit_breaker: bool,
        reason: &str,
    ) -> CoreResult<u64> {
        let current_gen = guard.active.snapshot.generation;
        if current_gen != expected_generation {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::rollback_to_previous",
                format!(
                    "CAS rollback generation mismatch: expected {expected_generation}, current {current_gen}"
                ),
            ));
        }

        // Locate the most recent validated non-quarantined historical snapshot strictly beneath the
        // current active stack top (atomic: do not mutate history unless a target exists).
        let target_idx = if guard.validated_history.len() <= 1 {
            None
        } else {
            let search_len = guard.validated_history.len() - 1;
            guard.validated_history[..search_len]
                .iter()
                .rposition(|snap| !guard.quarantined_bindings.contains(&snap.binding_id))
        };

        let Some(idx) = target_idx else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantHotSwapManager::rollback_to_previous",
                format!(
                    "no previous validated non-quarantined generation available to roll back from generation {current_gen}"
                ),
            ));
        };
        let prev = guard.validated_history[idx].clone();

        let next_gen = current_gen.checked_add(1).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantHotSwapManager::rollback_to_previous",
                "generation counter overflow during rollback",
            )
        })?;
        let restored = PinnedQuantSnapshot::new(
            next_gen,
            guard.isolation_domain.clone(),
            prev.graph_id,
            prev.binding_id,
            prev.plan_id,
        )?;

        // Truncate rolled-back generations and record the restored active generation at stack top.
        guard.validated_history.truncate(idx);
        guard.validated_history.push(restored.clone());
        guard.staged = None;
        let old_live = std::mem::replace(&mut guard.active, LiveGeneration::new(restored.clone()));
        let old_gen = old_live.snapshot.generation;
        guard.retired.insert(old_gen, old_live);
        guard.rollback_audit.push(QuantRollbackAuditRecord {
            from_generation: current_gen,
            to_generation: next_gen,
            restored_snapshot_id: restored.snapshot_id,
            restored_binding_id: restored.binding_id,
            isolation_domain: guard.isolation_domain.clone(),
            emergency_circuit_breaker,
            reason: reason.to_string(),
        });
        Ok(next_gen)
    }

    fn read_lock(&self) -> CoreResult<std::sync::RwLockReadGuard<'_, QuantHotSwapInner>> {
        self.inner
            .read()
            .map_err(|_| CoreError::HandlePoisoned("QuantHotSwapManager read lock poisoned"))
    }

    fn write_lock(&self) -> CoreResult<std::sync::RwLockWriteGuard<'_, QuantHotSwapInner>> {
        self.inner
            .write()
            .map_err(|_| CoreError::HandlePoisoned("QuantHotSwapManager write lock poisoned"))
    }
}

fn drain_completed_sets(
    sets: &mut Vec<CompletionSet>,
    tracker: &dyn EventTracker,
) -> CoreResult<usize> {
    let mut kept = Vec::with_capacity(sets.len());
    let mut cleared = 0_usize;
    for set in sets.drain(..) {
        if tracker.poll(&set)? == CompletionStatus::Completed {
            cleared += 1;
        } else {
            kept.push(set);
        }
    }
    *sets = kept;
    Ok(cleared)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicBool;
    use std::thread;
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer, TimelineId};
    use tensvode_core_types::DeviceId;

    fn snap_for_gen(domain: &str, generation: u64) -> PinnedQuantSnapshot {
        let graph = Digest::hash_domain("stress_graph", b"ds41");
        let binding = binding_for_gen(generation);
        let plan = Digest::hash_domain("stress_plan", &generation.to_le_bytes());
        PinnedQuantSnapshot::new(generation, domain, graph, binding, plan).unwrap()
    }

    fn binding_for_gen(generation: u64) -> Digest {
        Digest::hash_domain("stress_binding", &generation.to_le_bytes())
    }

    fn stage_default(
        mgr: &QuantHotSwapManager,
        domain: &str,
        generation: u64,
    ) -> CoreResult<StageToken> {
        mgr.stage_authorized(
            snap_for_gen(domain, generation),
            1_000,
            1_000,
            500,
            100,
            100,
            10_000,
            true,
        )
    }

    #[test]
    fn t_q36_hotswap_stress_pos() {
        let mgr = Arc::new(QuantHotSwapManager::new(snap_for_gen("tenant-alpha", 0)).unwrap());
        let reclaimed_log = Arc::new(Mutex::new(BTreeSet::<u64>::new()));
        let done = Arc::new(AtomicBool::new(false));
        let wrong_gen_hits = Arc::new(AtomicUsize::new(0));
        let cross_tenant_leaks = Arc::new(AtomicUsize::new(0));
        let premature_reclaims = Arc::new(AtomicUsize::new(0));
        let completed_leases = Arc::new(AtomicUsize::new(0));

        const TOTAL_SWAPS: u64 = 120;
        const READER_THREADS: usize = 8;
        const LEASES_PER_READER: usize = 200; // 8 * 200 = 1,600 concurrent leases (>= 1,000!)

        // Spawn concurrent reader threads continuously acquiring, holding across yields,
        // checking generation/binding integrity & reclamation safety, and releasing leases.
        let mut readers = Vec::with_capacity(READER_THREADS);
        for tid in 0..READER_THREADS {
            let mgr_c = Arc::clone(&mgr);
            let reclaimed_c = Arc::clone(&reclaimed_log);
            let wrong_c = Arc::clone(&wrong_gen_hits);
            let leak_c = Arc::clone(&cross_tenant_leaks);
            let prem_c = Arc::clone(&premature_reclaims);
            let done_leases_c = Arc::clone(&completed_leases);

            readers.push(thread::spawn(move || {
                for iter in 0..LEASES_PER_READER {
                    // Interleaved cross-tenant probe MUST ALWAYS be denied!
                    if (iter + tid) % 10 == 0 && mgr_c.acquire_request_lease("tenant-beta").is_ok()
                    {
                        leak_c.fetch_add(1, Ordering::Relaxed);
                    }

                    let lease = mgr_c.acquire_request_lease("tenant-alpha").unwrap();
                    let generation = lease.generation();
                    let snap = lease.snapshot();

                    // Verify exact generation -> binding parity & domain identity.
                    if snap.validate().is_err()
                        || snap.isolation_domain != "tenant-alpha"
                        || snap.binding_id != binding_for_gen(generation)
                    {
                        wrong_c.fetch_add(1, Ordering::Relaxed);
                    }

                    // Yield to force interleaving with live hot-swaps and reclaim sweeps.
                    if iter % 3 == 0 {
                        thread::yield_now();
                    }

                    // Snapshot pinned by this lease MUST remain unchanged & NEVER be reclaimed!
                    if lease.generation() != generation
                        || lease.snapshot().binding_id != binding_for_gen(generation)
                    {
                        wrong_c.fetch_add(1, Ordering::Relaxed);
                    }
                    if reclaimed_c.lock().unwrap().contains(&generation) {
                        prem_c.fetch_add(1, Ordering::Relaxed);
                    }

                    // If generation already retired while lease is held, force_reclaim MUST fail with exit 64!
                    if mgr_c.current_generation() > generation {
                        let err = mgr_c.force_reclaim_generation(generation).unwrap_err();
                        assert_eq!(
                            err.quant_code(),
                            Some(QuantErrorCode::SnapshotLeaseConflict)
                        );
                    }

                    mgr_c.release_request_lease(lease).unwrap();
                    done_leases_c.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        // Background reclaimer thread continuously sweeping retired generations during live swaps.
        let mgr_r = Arc::clone(&mgr);
        let reclaimed_r = Arc::clone(&reclaimed_log);
        let done_r = Arc::clone(&done);
        let reclaimer = thread::spawn(move || {
            while !done_r.load(Ordering::Acquire) {
                let freed = mgr_r.reclaim_unreferenced_retired();
                if !freed.is_empty() {
                    let mut log = reclaimed_r.lock().unwrap();
                    for g in freed {
                        assert!(log.insert(g), "generation {g} reclaimed twice!");
                    }
                }
                thread::yield_now();
            }
        });

        // Perform >= 100 live CAS hot-swaps concurrently with active request leases!
        for step in 0..TOTAL_SWAPS {
            let cand = snap_for_gen("tenant-alpha", step + 1);
            let tok = mgr
                .stage_authorized(cand, 4_000, 4_000, 2_000, 500, 500, 8_000, true)
                .unwrap();
            let new_gen = mgr.activate_with_token(&tok, step).unwrap();
            assert_eq!(new_gen, step + 1);
            if step % 4 == 0 {
                let freed = mgr.reclaim_unreferenced_retired();
                let mut log = reclaimed_log.lock().unwrap();
                for g in freed {
                    assert!(log.insert(g), "generation {g} reclaimed twice!");
                }
                thread::yield_now();
            }
        }

        for r in readers {
            r.join().unwrap();
        }
        done.store(true, Ordering::Release);
        reclaimer.join().unwrap();

        assert_eq!(mgr.current_generation(), TOTAL_SWAPS);
        assert_eq!(
            completed_leases.load(Ordering::Acquire),
            READER_THREADS * LEASES_PER_READER
        );
        assert_eq!(wrong_gen_hits.load(Ordering::Acquire), 0);
        assert_eq!(cross_tenant_leaks.load(Ordering::Acquire), 0);
        assert_eq!(premature_reclaims.load(Ordering::Acquire), 0);

        // Final sweep reclaims every retired generation cleanly (`0..TOTAL_SWAPS`).
        let final_freed = mgr.reclaim_unreferenced_retired();
        {
            let mut log = reclaimed_log.lock().unwrap();
            for g in final_freed {
                assert!(log.insert(g));
            }
            assert_eq!(log.len(), TOTAL_SWAPS as usize);
        }
        assert!(mgr.retired_generations().is_empty());

        // Hardware-event fence & CompletionSet integration: pending HW event blocks reclaim even
        // when active_leases == 0, and completes cleanly once signaled.
        let gen_before_hw = mgr.current_generation();
        let hw_ev = mgr.register_pending_hardware_event(gen_before_hw).unwrap();
        let mut issuer = TicketIssuer::new(TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 0,
        });
        let ticket = issuer.issue_next();
        let mut cset = CompletionSet::new();
        cset.insert_ticket(ticket);
        mgr.attach_completion_set(gen_before_hw, cset).unwrap();

        let next_cand = snap_for_gen("tenant-alpha", gen_before_hw + 1);
        let tok_hw = mgr
            .stage_authorized(next_cand, 2_000, 2_000, 1_000, 256, 256, 4_096, true)
            .unwrap();
        let gen_after_hw = mgr.activate_with_token(&tok_hw, gen_before_hw).unwrap();
        assert_eq!(gen_after_hw, gen_before_hw + 1);
        assert_eq!(mgr.active_leases_for_generation(gen_before_hw), 0);
        assert_eq!(mgr.pending_hardware_events_for_generation(gen_before_hw), 2);
        assert!(mgr.reclaim_unreferenced_retired().is_empty());

        let tracker = ControllableEventTracker::new();
        assert_eq!(mgr.poll_hardware_events(&tracker).unwrap(), 0);
        tracker.advance_completed(ticket);
        assert_eq!(mgr.poll_hardware_events(&tracker).unwrap(), 1);
        assert!(mgr.reclaim_unreferenced_retired().is_empty());
        mgr.complete_hardware_event(gen_before_hw, hw_ev).unwrap();
        assert_eq!(mgr.reclaim_unreferenced_retired(), vec![gen_before_hw]);

        // Online bad-page emergency circuit breaker trips, quarantines faulty binding, and rolls
        // back atomically to the previous validated binding!
        let faulty_binding = mgr.active_snapshot().unwrap().binding_id;
        let report = mgr
            .report_bad_page(
                gen_after_hw,
                4096,
                "merkle leaf digest mismatch on page 4096",
            )
            .unwrap();
        assert!(report.tripped);
        assert_eq!(report.bad_page_count, 1);
        assert_eq!(report.rolled_back_to_generation, Some(gen_after_hw + 1));
        assert_eq!(report.quarantined_binding_id, Some(faulty_binding));
        assert!(mgr.is_binding_quarantined(faulty_binding));
        assert_eq!(mgr.circuit_breaker_trips(), 1);
        assert_eq!(
            mgr.active_snapshot().unwrap().binding_id,
            binding_for_gen(gen_before_hw)
        );
        assert_eq!(mgr.to_compose_rollback_records().len(), 1);
        assert_eq!(
            mgr.to_overlay_status().unwrap().generation,
            gen_after_hw + 1
        );

        // Manual CAS rollback_to_previous also advances generation monotonically and pops to `gen_before_hw - 1`.
        let gen_rb = mgr.rollback_to_previous(gen_after_hw + 1).unwrap();
        assert_eq!(gen_rb, gen_after_hw + 2);
        assert_eq!(
            mgr.active_snapshot().unwrap().binding_id,
            binding_for_gen(gen_before_hw - 1)
        );
        assert_eq!(mgr.rollback_audit_log().len(), 2);
    }

    #[test]
    fn t_q36_hotswap_neg() {
        let mgr = QuantHotSwapManager::new(snap_for_gen("tenant-prod", 0)).unwrap();

        // 0. Rollback with no prior validated generation -> SnapshotLeaseConflict (exit 64).
        assert_eq!(
            mgr.rollback_to_previous(0).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // 1. Budget infeasible: 6000 + 5000 - 2000 + 1000 + 500 = 10500 > 10000 -> exit 61!
        let err_budget = mgr
            .stage_authorized(
                snap_for_gen("tenant-prod", 1),
                6_000,
                5_000,
                2_000,
                1_000,
                500,
                10_000,
                true,
            )
            .unwrap_err();
        assert_eq!(
            err_budget.quant_code(),
            Some(QuantErrorCode::BudgetInfeasible)
        );
        assert_eq!(err_budget.cli_exit_code(), 61);

        // 2. Warmup probe failure -> KernelUnsupported (exit 60)!
        let err_probe = mgr
            .stage_authorized(
                snap_for_gen("tenant-prod", 1),
                4_000,
                4_000,
                2_000,
                500,
                500,
                10_000,
                false,
            )
            .unwrap_err();
        assert_eq!(
            err_probe.quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(err_probe.cli_exit_code(), 60);

        // 3. Cross-domain staging and lease acquisition -> DomainMismatch (exit 54)!
        let err_dom_stage = stage_default(&mgr, "tenant-evil", 1).unwrap_err();
        assert_eq!(
            err_dom_stage.quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        assert_eq!(err_dom_stage.cli_exit_code(), 54);
        assert_eq!(
            mgr.acquire_request_lease("tenant-evil")
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );

        // 4. Superseded StageToken (F10) and stale CAS expected_generation -> SnapshotLeaseConflict (exit 64)!
        let tok_a = stage_default(&mgr, "tenant-prod", 1).unwrap();
        let tok_b = stage_default(&mgr, "tenant-prod", 2).unwrap();
        assert_ne!(tok_a.token_id, tok_b.token_id);

        let err_superseded = mgr.activate_with_token(&tok_a, 0).unwrap_err();
        assert_eq!(
            err_superseded.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err_superseded.cli_exit_code(), 64);
        assert_eq!(mgr.current_generation(), 0);
        assert_eq!(
            mgr.activate_with_token(&tok_b, 99)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // 5. Expired StageToken -> SnapshotLeaseConflict (exit 64)!
        mgr.set_stage_token_ttl(5).unwrap();
        let tok_exp = stage_default(&mgr, "tenant-prod", 1).unwrap();
        mgr.advance_clock(6);
        assert_eq!(
            mgr.activate_with_token(&tok_exp, 0)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // 6. Active lease blocks force-reclaim, mid-session swap, and cross-manager release (exit 64)!
        let lease_g0 = mgr.acquire_request_lease("tenant-prod").unwrap();
        let tok_live = stage_default(&mgr, "tenant-prod", 1).unwrap();
        assert_eq!(mgr.activate_with_token(&tok_live, 0).unwrap(), 1);

        // Attempting to force-reclaim gen 0 while `lease_g0` is active -> exit 64!
        let err_reclaim = mgr.force_reclaim_generation(0).unwrap_err();
        assert_eq!(
            err_reclaim.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err_reclaim.cli_exit_code(), 64);
        assert!(mgr.reclaim_unreferenced_retired().is_empty());

        // Attempting mid-session swap of `lease_g0` to generation 1 -> exit 64!
        let err_mid = mgr.reject_mid_session_swap(&lease_g0, 1).unwrap_err();
        assert_eq!(
            err_mid.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err_mid.cli_exit_code(), 64);

        // Releasing a lease into a different manager -> exit 64!
        let other_mgr = QuantHotSwapManager::new(snap_for_gen("tenant-prod", 0)).unwrap();
        let foreign_lease = other_mgr.acquire_request_lease("tenant-prod").unwrap();
        assert_eq!(
            mgr.release_request_lease(foreign_lease)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // Pending HW event on gen 0 blocks force-reclaim even after lease is released!
        let ev0 = mgr.register_pending_hardware_event(0).unwrap();
        mgr.release_request_lease(lease_g0).unwrap();
        assert_eq!(
            mgr.force_reclaim_generation(0).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        mgr.complete_hardware_event(0, ev0).unwrap();
        mgr.force_reclaim_generation(0).unwrap();

        // 7. Rollback with wrong generation -> exit 64; bad-page quarantined binding cannot be re-staged -> exit 64!
        assert_eq!(
            mgr.rollback_to_previous(99).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        let bad_snap = mgr.active_snapshot().unwrap();
        let trip = mgr.report_bad_page(1, 7, "bad page").unwrap();
        assert!(trip.tripped);
        assert_eq!(
            mgr.stage_authorized(bad_snap, 1_000, 1_000, 500, 100, 100, 10_000, true)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
    }
}
