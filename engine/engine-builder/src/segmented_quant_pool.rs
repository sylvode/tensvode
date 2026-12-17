//! Three-pool physically separated quantized memory manager (`EngramPagePool`,
//! variable-length `SegmentedQuantPool`, and session-private writable `SessionKvPool`) with
//! atomic 3-projection (`gate/up/down`) `slot_epoch` publish, Merkle verification,
//! in-flight read coalescing (`joined_reads`), cancellation-safe waiter separation,
//! `Demand`-first reserved slots (`Off | ShadowObserve | ActiveOneLayer`), and closed prefetch
//! accounting (`Q35`, `Q57`, `Q63`, `Q72`, `expert.resolve_slots.v1`).

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_pack::{CancelToken, Digest, merkle_4m_leaf_hash};

pub use crate::segmented_engram_kv_pools::{
    EngramPageKey, EngramPageLease, EngramPagePool, SessionKvPool, ThreePoolMemoryManager,
};
pub use crate::two_phase_batch::{
    BatchCoalesceKey, BatchPhase, TwoPhaseBatchCoordinator, TwoPhaseBatchExecutor,
    TwoPhaseBatchRequest, TwoPhaseBatchResult, TwoPhasePreparedLeases,
};

/// Maximum short-read retries before failing with `IoAlignmentOrShortRead` (exit 63).
pub const MAX_POOL_SHORT_READ_RETRIES: usize = 4;

/// Expert projection role in a 3-projection (`gate/up/down`) MoE triple.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantProjRole {
    Gate,
    Up,
    Down,
}

impl QuantProjRole {
    pub const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }
}

/// Canonical 8-tuple addressing key for read-only [`SegmentedQuantPool`] entries (`Q35`, `Q72`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SegmentedSlotKey {
    pub isolation_domain: u64,
    pub snapshot_id: Digest,
    pub binding_id: Digest,
    pub layer: u32,
    pub origin_id: u32,
    pub proj: QuantProjRole,
    pub variant_id: Digest,
    pub part: u32,
}

impl SegmentedSlotKey {
    /// Builds the 3-projection (`Gate`, `Up`, `Down`) keys for a logical expert `(layer, origin_id)`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn triple(
        isolation_domain: u64,
        snapshot_id: Digest,
        binding_id: Digest,
        layer: u32,
        origin_id: u32,
        variant_id: Digest,
        part: u32,
    ) -> [Self; 3] {
        [
            Self {
                isolation_domain,
                snapshot_id,
                binding_id,
                layer,
                origin_id,
                proj: QuantProjRole::Gate,
                variant_id,
                part,
            },
            Self {
                isolation_domain,
                snapshot_id,
                binding_id,
                layer,
                origin_id,
                proj: QuantProjRole::Up,
                variant_id,
                part,
            },
            Self {
                isolation_domain,
                snapshot_id,
                binding_id,
                layer,
                origin_id,
                proj: QuantProjRole::Down,
                variant_id,
                part,
            },
        ]
    }
}

/// Coherent logical expert triple identifier (`Gate + Up + Down` published atomically).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertTripleKey {
    pub isolation_domain: u64,
    pub snapshot_id: Digest,
    pub binding_id: Digest,
    pub layer: u32,
    pub origin_id: u32,
    pub variant_id: Digest,
    pub part: u32,
}

impl ExpertTripleKey {
    #[must_use]
    pub const fn projection_keys(self) -> [SegmentedSlotKey; 3] {
        SegmentedSlotKey::triple(
            self.isolation_domain,
            self.snapshot_id,
            self.binding_id,
            self.layer,
            self.origin_id,
            self.variant_id,
            self.part,
        )
    }
}

/// Strict slot lifecycle state machine (`Free -> Loading -> Verified -> Ready -> Leased -> Evicting`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolSlotState {
    Free,
    Loading { epoch: u64 },
    Verified { epoch: u64 },
    Ready { epoch: u64 },
    Leased { epoch: u64, ref_count: usize },
    Evicting { epoch: u64 },
}

/// Lookahead scheduling mode for [`SegmentedQuantPool`] (`Q57`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolLookaheadMode {
    Off,
    ShadowObserve,
    ActiveOneLayer,
}

/// Physically separated byte ceilings for all three memory domains (`Q35`, `Q72`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreePoolBudgets {
    pub engram_page_pool_bytes: usize,
    pub segmented_quant_pool_bytes: usize,
    pub session_kv_pool_bytes: usize,
    pub max_concurrent_io: usize,
    pub reserved_demand_slots: usize,
    pub lookahead_mode: PoolLookaheadMode,
}

impl ThreePoolBudgets {
    pub fn validate(&self) -> CoreResult<()> {
        if self.engram_page_pool_bytes == 0
            || self.segmented_quant_pool_bytes == 0
            || self.session_kv_pool_bytes == 0
        {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "ThreePoolBudgets::validate",
                "all three memory pool budgets must be positive",
            ));
        }
        if self.max_concurrent_io == 0 || self.reserved_demand_slots == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "ThreePoolBudgets::validate",
                "max_concurrent_io and reserved_demand_slots must be >= 1",
            ));
        }
        if self.reserved_demand_slots > self.max_concurrent_io {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "ThreePoolBudgets::validate",
                "reserved_demand_slots cannot exceed max_concurrent_io",
            ));
        }
        Ok(())
    }
}

/// Backing segment read returned by [`SegmentedBackingStore`] prior to Merkle verification.
#[derive(Clone, Debug)]
pub struct BackingSegmentRead {
    pub shard_id: u64,
    pub leaf_idx: u64,
    pub expected_leaf_digest: Digest,
    pub expected_len: usize,
    pub bytes: Vec<u8>,
}

/// Backing Engram small-page read returned by [`SegmentedBackingStore`] prior to `0x20` leaf check.
#[derive(Clone, Debug)]
pub struct BackingEngramPageRead {
    pub shard_id: u64,
    pub layer_id: u32,
    pub page_idx: u64,
    pub valid_rows: u64,
    pub page_bytes: u64,
    pub expected_leaf_digest: Digest,
    pub bytes: Vec<u8>,
}

/// Storage provider trait backing [`SegmentedQuantPool`] and [`EngramPagePool`].
pub trait SegmentedBackingStore: Send + Sync {
    /// Reads one raw projection payload (may return short bytes on transient I/O faults;
    /// pool retries up to [`MAX_POOL_SHORT_READ_RETRIES`] before raising exit 63).
    fn read_segment(
        &self,
        key: &SegmentedSlotKey,
        attempt: usize,
    ) -> CoreResult<BackingSegmentRead>;

    /// Reads one raw Engram small page (`4 KiB` / `16 KiB`) for `(layer_id, page_idx)`.
    fn read_engram_page(
        &self,
        isolation_domain: u64,
        snapshot_id: Digest,
        layer_id: u32,
        page_idx: u64,
        attempt: usize,
    ) -> CoreResult<BackingEngramPageRead>;
}

/// Closed telemetry and prefetch accounting metrics for [`SegmentedQuantPool`] (`Q57`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentedPoolMetrics {
    pub demand_hits: u64,
    pub demand_misses: u64,
    pub joined_reads: u64,
    pub backing_reads_issued: u64,
    pub shadow_predictions_logged: u64,
    pub prefetched: u64,
    pub consumed: u64,
    pub wasted: u64,
    pub outstanding: u64,
    pub evictions: u64,
    pub stale_epoch_drops: u64,
    pub merkle_failures: u64,
    pub short_read_failures: u64,
}

impl SegmentedPoolMetrics {
    /// Verifies the closed prefetch accounting invariant: `prefetched == consumed + wasted + outstanding`.
    #[must_use]
    pub const fn is_prefetch_accounting_closed(&self) -> bool {
        self.prefetched == self.consumed + self.wasted + self.outstanding
    }
}

/// Verified immutable 3-projection (`gate/up/down`) payload resident in [`SegmentedQuantPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedExpertTriplePayload {
    pub key: ExpertTripleKey,
    pub slot_epoch: u64,
    pub gate: Arc<[u8]>,
    pub up: Arc<[u8]>,
    pub down: Arc<[u8]>,
}

impl VerifiedExpertTriplePayload {
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

struct PoolSlotEntry {
    state: PoolSlotState,
    payload: Option<Arc<VerifiedExpertTriplePayload>>,
    bytes: usize,
    last_touch: u64,
    from_prefetch: bool,
    prefetch_consumed: bool,
}

struct InFlightSignal {
    done: bool,
    result: Option<CoreResult<u64>>,
    promoted_to_demand: bool,
    waiters: usize,
    waiter_cancels: Vec<CancelToken>,
}

impl InFlightSignal {
    fn has_active_waiter(&self) -> bool {
        self.waiter_cancels.iter().any(|tok| !tok.is_cancelled())
    }
}

struct PoolInner {
    budget_bytes: usize,
    used_bytes: usize,
    next_epoch: u64,
    touch_clock: u64,
    max_concurrent_io: usize,
    reserved_demand_slots: usize,
    active_demand_io: usize,
    active_prefetch_io: usize,
    lookahead_mode: PoolLookaheadMode,
    slots: BTreeMap<ExpertTripleKey, PoolSlotEntry>,
    in_flight: BTreeMap<ExpertTripleKey, Arc<(Mutex<InFlightSignal>, Condvar)>>,
    trusted_leaf_digests: BTreeMap<SegmentedSlotKey, Digest>,
    metrics: SegmentedPoolMetrics,
}

/// RAII lease pinning an atomic 3-projection expert triple in [`SegmentedQuantPool`].
///
/// Guarantees exact-once lease release on normal return, error, or panic/cancellation.
pub struct ExpertTripleLease {
    pool: Arc<SegmentedQuantPool>,
    key: ExpertTripleKey,
    payload: Arc<VerifiedExpertTriplePayload>,
    released: bool,
}

impl ExpertTripleLease {
    #[must_use]
    pub fn key(&self) -> ExpertTripleKey {
        self.key
    }

    #[must_use]
    pub fn payload(&self) -> &VerifiedExpertTriplePayload {
        &self.payload
    }

    #[must_use]
    pub fn slot_epoch(&self) -> u64 {
        self.payload.slot_epoch
    }
}

impl Drop for ExpertTripleLease {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.pool.release_lease(&self.key);
        }
    }
}

/// Read-only variable-length `SegmentedQuantPool` implementing `expert.resolve_slots.v1`
/// (`Q35`, `Q57`, `Q72`).
pub struct SegmentedQuantPool {
    inner: Mutex<PoolInner>,
    io_cv: Condvar,
}

impl SegmentedQuantPool {
    /// Creates a new read-only `SegmentedQuantPool` bounded by `budgets`.
    pub fn new(budgets: ThreePoolBudgets) -> CoreResult<Arc<Self>> {
        budgets.validate()?;
        Ok(Arc::new(Self {
            inner: Mutex::new(PoolInner {
                budget_bytes: budgets.segmented_quant_pool_bytes,
                used_bytes: 0,
                next_epoch: 1,
                touch_clock: 1,
                max_concurrent_io: budgets.max_concurrent_io,
                reserved_demand_slots: budgets.reserved_demand_slots,
                active_demand_io: 0,
                active_prefetch_io: 0,
                lookahead_mode: budgets.lookahead_mode,
                slots: BTreeMap::new(),
                in_flight: BTreeMap::new(),
                trusted_leaf_digests: BTreeMap::new(),
                metrics: SegmentedPoolMetrics::default(),
            }),
            io_cv: Condvar::new(),
        }))
    }

    /// Registers a manifest-authenticated expected Merkle leaf digest for `key` so the pool
    /// never trusts digest assertions returned by an untrusted backing store (`A3-C5`).
    pub fn register_trusted_leaf_digest(&self, key: SegmentedSlotKey, expected_digest: Digest) {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.trusted_leaf_digests.insert(key, expected_digest);
    }

    fn trusted_triple_digests(&self, key: ExpertTripleKey) -> [Option<Digest>; 3] {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let pkeys = key.projection_keys();
        [
            g.trusted_leaf_digests.get(&pkeys[0]).copied(),
            g.trusted_leaf_digests.get(&pkeys[1]).copied(),
            g.trusted_leaf_digests.get(&pkeys[2]).copied(),
        ]
    }

    /// Snapshot of current metrics (including closed prefetch accounting).
    #[must_use]
    pub fn metrics(&self) -> SegmentedPoolMetrics {
        match self.inner.lock() {
            Ok(g) => g.metrics,
            Err(p) => p.into_inner().metrics,
        }
    }

    /// Current occupied byte count inside `SegmentedQuantPool`.
    #[must_use]
    pub fn used_bytes(&self) -> usize {
        match self.inner.lock() {
            Ok(g) => g.used_bytes,
            Err(p) => p.into_inner().used_bytes,
        }
    }

    /// Current count of actively leased slots (must return to `0` after all leases drop).
    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.slots
            .values()
            .filter_map(|e| match e.state {
                PoolSlotState::Leased { ref_count, .. } => Some(ref_count),
                _ => None,
            })
            .sum()
    }

    /// Inspects the lifecycle state of `key` (`PoolSlotState::Free` if absent).
    #[must_use]
    pub fn slot_state(&self, key: &ExpertTripleKey) -> PoolSlotState {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.slots.get(key).map_or(PoolSlotState::Free, |e| e.state)
    }

    /// Attempts explicit eviction of `key`; strictly refuses if the slot is currently `Leased`
    /// (`SnapshotLeaseConflict`, exit 64).
    pub fn try_evict_slot(&self, key: &ExpertTripleKey) -> CoreResult<bool> {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let Some(entry) = g.slots.get(key) else {
            return Ok(false);
        };
        match entry.state {
            PoolSlotState::Leased { ref_count, .. } if ref_count > 0 => {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "SegmentedQuantPool::try_evict_slot",
                    format!(
                        "refused eviction of actively leased expert (layer={}, origin_id={}, refs={ref_count})",
                        key.layer, key.origin_id
                    ),
                ));
            }
            PoolSlotState::Loading { .. } | PoolSlotState::Verified { .. } => {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "SegmentedQuantPool::try_evict_slot",
                    "cannot evict slot while Loading/Verified transition is active",
                ));
            }
            _ => {}
        }
        if let Some(mut removed) = g.slots.remove(key) {
            let epoch = match removed.state {
                PoolSlotState::Ready { epoch } | PoolSlotState::Evicting { epoch } => epoch,
                _ => 0,
            };
            removed.state = PoolSlotState::Evicting { epoch };
            g.used_bytes = g.used_bytes.saturating_sub(removed.bytes);
            g.metrics.evictions += 1;
            if removed.from_prefetch && !removed.prefetch_consumed {
                g.metrics.outstanding = g.metrics.outstanding.saturating_sub(1);
                g.metrics.wasted += 1;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Rejects stale late async publish attempts whose `stale_epoch` is older than the slot's
    /// current epoch (`SnapshotLeaseConflict`, exit 64), incrementing `stale_epoch_drops`.
    pub fn reject_stale_epoch_publish(
        &self,
        key: &ExpertTripleKey,
        stale_epoch: u64,
    ) -> CoreResult<()> {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let current_epoch = g.slots.get(key).map_or(g.next_epoch, |e| match e.state {
            PoolSlotState::Loading { epoch }
            | PoolSlotState::Verified { epoch }
            | PoolSlotState::Ready { epoch }
            | PoolSlotState::Leased { epoch, .. }
            | PoolSlotState::Evicting { epoch } => epoch,
            PoolSlotState::Free => 0,
        });
        if stale_epoch < current_epoch {
            g.metrics.stale_epoch_drops += 1;
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "SegmentedQuantPool::reject_stale_epoch_publish",
                format!(
                    "stale async I/O epoch {stale_epoch} < current slot_epoch {current_epoch}; late overwrite blocked"
                ),
            ));
        }
        Ok(())
    }

    /// Resolves and leases an atomic 3-projection (`gate/up/down`) expert triple for `Demand`
    /// execution (`expert.resolve_slots.v1`).
    ///
    /// - Coalesces concurrent requests on the same key (`joined_reads += 1`).
    /// - Waiter cancellation returns `Cancelled` cleanly without aborting sibling waiters!
    /// - Never exposes a half-loaded expert (all 3 projections must pass Merkle + length check).
    pub fn resolve_demand_lease(
        self: &Arc<Self>,
        key: ExpertTripleKey,
        store: &dyn SegmentedBackingStore,
        cancel: &CancelToken,
    ) -> CoreResult<ExpertTripleLease> {
        cancel.check("expert.resolve_slots.v1")?;
        loop {
            let join_target: Option<Arc<(Mutex<InFlightSignal>, Condvar)>> = {
                let mut g = match self.inner.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                let hit_lease = if let Some(entry) = g.slots.get_mut(&key) {
                    match entry.state {
                        PoolSlotState::Ready { epoch } => {
                            if let Some(payload) = entry.payload.clone() {
                                entry.state = PoolSlotState::Leased {
                                    epoch,
                                    ref_count: 1,
                                };
                                let consumed_prefetch =
                                    entry.from_prefetch && !entry.prefetch_consumed;
                                if consumed_prefetch {
                                    entry.prefetch_consumed = true;
                                }
                                Some((payload, consumed_prefetch))
                            } else {
                                None
                            }
                        }
                        PoolSlotState::Leased { epoch, ref_count } => {
                            if let Some(payload) = entry.payload.clone() {
                                entry.state = PoolSlotState::Leased {
                                    epoch,
                                    ref_count: ref_count + 1,
                                };
                                Some((payload, false))
                            } else {
                                None
                            }
                        }
                        PoolSlotState::Loading { .. }
                        | PoolSlotState::Verified { .. }
                        | PoolSlotState::Free
                        | PoolSlotState::Evicting { .. } => None,
                    }
                } else {
                    None
                };
                if let Some((payload, consumed_prefetch)) = hit_lease {
                    g.touch_clock += 1;
                    let touch = g.touch_clock;
                    if let Some(entry) = g.slots.get_mut(&key) {
                        entry.last_touch = touch;
                    }
                    g.metrics.demand_hits += 1;
                    if consumed_prefetch {
                        g.metrics.outstanding = g.metrics.outstanding.saturating_sub(1);
                        g.metrics.consumed += 1;
                    }
                    return Ok(ExpertTripleLease {
                        pool: Arc::clone(self),
                        key,
                        payload,
                        released: false,
                    });
                }

                if let Some(sig) = g.in_flight.get(&key).cloned() {
                    g.metrics.joined_reads += 1;
                    if let Ok(mut sg) = sig.0.lock() {
                        sg.promoted_to_demand = true;
                        sg.waiters += 1;
                        sg.waiter_cancels.push(cancel.clone());
                    }
                    Some(sig)
                } else {
                    // Acquire demand I/O slot (demand ALWAYS has reserved slots!).
                    while g.active_demand_io + g.active_prefetch_io >= g.max_concurrent_io {
                        if cancel.is_cancelled() {
                            return Err(CoreError::Cancelled("expert.resolve_slots.v1"));
                        }
                        let (next_g, _) = match self.io_cv.wait_timeout(g, Duration::from_millis(2))
                        {
                            Ok(res) => res,
                            Err(p) => p.into_inner(),
                        };
                        g = next_g;
                    }
                    g.active_demand_io += 1;
                    g.metrics.demand_misses += 1;
                    let epoch = g.next_epoch;
                    g.next_epoch += 1;
                    let sig = Arc::new((
                        Mutex::new(InFlightSignal {
                            done: false,
                            result: None,
                            promoted_to_demand: true,
                            waiters: 0,
                            waiter_cancels: Vec::new(),
                        }),
                        Condvar::new(),
                    ));
                    let touch = g.touch_clock;
                    g.slots.insert(
                        key,
                        PoolSlotEntry {
                            state: PoolSlotState::Loading { epoch },
                            payload: None,
                            bytes: 0,
                            last_touch: touch,
                            from_prefetch: false,
                            prefetch_consumed: false,
                        },
                    );
                    g.in_flight.insert(key, Arc::clone(&sig));
                    drop(g);
                    // Execute atomic 3-projection read + Merkle verify OUTSIDE pool lock!
                    return self.load_and_publish_leader(key, epoch, false, store, sig, cancel);
                }
            };

            if let Some(sig) = join_target {
                let wait_res = wait_in_flight_cancellable(&sig, cancel);
                wait_res?;
                // Loop back and acquire lease from the now-Ready slot (or retry if evicted).
            }
        }
    }

    /// Submits a speculative lookahead prefetch respecting `PoolLookaheadMode` (`Off | ShadowObserve |
    /// ActiveOneLayer`) and `Demand`-first reserved I/O slots (`Q57`).
    ///
    /// Returns `Ok(true)` if speculative I/O ran and published the triple, `Ok(false)` if skipped
    /// (mode `Off` / `ShadowObserve`, already resident/in-flight, or demand-reserved capacity full).
    pub fn submit_lookahead_prefetch(
        self: &Arc<Self>,
        key: ExpertTripleKey,
        store: &dyn SegmentedBackingStore,
        cancel: &CancelToken,
    ) -> CoreResult<bool> {
        cancel.check("SegmentedQuantPool::submit_lookahead_prefetch")?;
        let (epoch, sig) = {
            let mut g = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            match g.lookahead_mode {
                PoolLookaheadMode::Off => return Ok(false),
                PoolLookaheadMode::ShadowObserve => {
                    g.metrics.shadow_predictions_logged += 1;
                    return Ok(false);
                }
                PoolLookaheadMode::ActiveOneLayer => {}
            }
            if g.slots.contains_key(&key) || g.in_flight.contains_key(&key) {
                return Ok(false);
            }
            let prefetch_cap = g.max_concurrent_io.saturating_sub(g.reserved_demand_slots);
            if prefetch_cap == 0
                || g.active_prefetch_io >= prefetch_cap
                || g.active_demand_io + g.active_prefetch_io >= g.max_concurrent_io
            {
                return Ok(false);
            }
            g.active_prefetch_io += 1;
            g.metrics.prefetched += 1;
            g.metrics.outstanding += 1;
            let epoch = g.next_epoch;
            g.next_epoch += 1;
            let sig = Arc::new((
                Mutex::new(InFlightSignal {
                    done: false,
                    result: None,
                    promoted_to_demand: false,
                    waiters: 0,
                    waiter_cancels: Vec::new(),
                }),
                Condvar::new(),
            ));
            let touch = g.touch_clock;
            g.slots.insert(
                key,
                PoolSlotEntry {
                    state: PoolSlotState::Loading { epoch },
                    payload: None,
                    bytes: 0,
                    last_touch: touch,
                    from_prefetch: true,
                    prefetch_consumed: false,
                },
            );
            g.in_flight.insert(key, Arc::clone(&sig));
            (epoch, sig)
        };

        // Run off-lock atomic 3-projection read + Merkle verification.
        let trusted_digests = self.trusted_triple_digests(key);
        let load_res =
            read_and_verify_triple(key, epoch, store, &trusted_digests, cancel, Some(&sig));
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.active_prefetch_io = g.active_prefetch_io.saturating_sub(1);
        g.metrics.backing_reads_issued += 3;
        g.in_flight.remove(&key);
        self.io_cv.notify_all();

        let publish_res = match load_res {
            Ok(payload) => {
                let bytes = payload.total_bytes();
                if let Err(err) = ensure_budget_locked(&mut g, bytes, Some(&key)) {
                    g.slots.remove(&key);
                    g.metrics.outstanding = g.metrics.outstanding.saturating_sub(1);
                    g.metrics.wasted += 1;
                    Err(err)
                } else {
                    let valid_epoch = g.slots.get(&key).is_some_and(|e| {
                        matches!(e.state, PoolSlotState::Loading { epoch: cur } if cur == epoch)
                    });
                    if !valid_epoch {
                        g.metrics.stale_epoch_drops += 1;
                        g.metrics.outstanding = g.metrics.outstanding.saturating_sub(1);
                        g.metrics.wasted += 1;
                        Err(CoreError::quant(
                            QuantErrorCode::SnapshotLeaseConflict,
                            "SegmentedQuantPool::submit_lookahead_prefetch",
                            "stale epoch discarded before publish",
                        ))
                    } else {
                        g.touch_clock += 1;
                        let touch = g.touch_clock;
                        if let Some(slot) = g.slots.get_mut(&key) {
                            slot.state = PoolSlotState::Verified { epoch };
                            slot.payload = Some(Arc::new(payload));
                            slot.bytes = bytes;
                            slot.last_touch = touch;
                            slot.state = PoolSlotState::Ready { epoch };
                        }
                        g.used_bytes += bytes;
                        Ok(epoch)
                    }
                }
            }
            Err(err) => {
                record_io_error_metric(&mut g.metrics, &err);
                g.slots.remove(&key);
                g.metrics.outstanding = g.metrics.outstanding.saturating_sub(1);
                g.metrics.wasted += 1;
                Err(err)
            }
        };

        notify_in_flight(&sig, publish_res.clone());
        match publish_res {
            Ok(_) => Ok(true),
            Err(err) => Err(err),
        }
    }

    fn load_and_publish_leader(
        self: &Arc<Self>,
        key: ExpertTripleKey,
        epoch: u64,
        from_prefetch: bool,
        store: &dyn SegmentedBackingStore,
        sig: Arc<(Mutex<InFlightSignal>, Condvar)>,
        cancel: &CancelToken,
    ) -> CoreResult<ExpertTripleLease> {
        let trusted_digests = self.trusted_triple_digests(key);
        let load_res =
            read_and_verify_triple(key, epoch, store, &trusted_digests, cancel, Some(&sig));
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.active_demand_io = g.active_demand_io.saturating_sub(1);
        g.metrics.backing_reads_issued += 3;
        g.in_flight.remove(&key);
        self.io_cv.notify_all();

        let payload = match load_res {
            Ok(p) => p,
            Err(err) => {
                record_io_error_metric(&mut g.metrics, &err);
                g.slots.remove(&key);
                notify_in_flight(&sig, Err(err.clone()));
                return Err(err);
            }
        };
        let bytes = payload.total_bytes();
        if let Err(err) = ensure_budget_locked(&mut g, bytes, Some(&key)) {
            g.slots.remove(&key);
            notify_in_flight(&sig, Err(err.clone()));
            return Err(err);
        }

        let valid_epoch = g.slots.get(&key).is_some_and(
            |e| matches!(e.state, PoolSlotState::Loading { epoch: cur } if cur == epoch),
        );
        if !valid_epoch {
            g.metrics.stale_epoch_drops += 1;
            let err = CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "expert.resolve_slots.v1",
                "stale slot_epoch discarded before atomic 3-projection publish",
            );
            notify_in_flight(&sig, Err(err.clone()));
            return Err(err);
        }

        let leader_cancelled = cancel.is_cancelled();
        let arc_payload = Arc::new(payload);
        g.touch_clock += 1;
        let touch = g.touch_clock;
        if let Some(slot) = g.slots.get_mut(&key) {
            slot.state = PoolSlotState::Verified { epoch };
            slot.payload = Some(Arc::clone(&arc_payload));
            slot.bytes = bytes;
            slot.last_touch = touch;
            slot.from_prefetch = from_prefetch;
            slot.prefetch_consumed = false;
            slot.state = if leader_cancelled {
                PoolSlotState::Ready { epoch }
            } else {
                PoolSlotState::Leased {
                    epoch,
                    ref_count: 1,
                }
            };
        }
        g.used_bytes += bytes;
        notify_in_flight(&sig, Ok(epoch));

        if leader_cancelled {
            return Err(CoreError::Cancelled("expert.resolve_slots.v1"));
        }

        Ok(ExpertTripleLease {
            pool: Arc::clone(self),
            key,
            payload: arc_payload,
            released: false,
        })
    }

    fn release_lease(&self, key: &ExpertTripleKey) {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(slot) = g.slots.get_mut(key)
            && let PoolSlotState::Leased { epoch, ref_count } = slot.state
        {
            if ref_count <= 1 {
                slot.state = PoolSlotState::Ready { epoch };
            } else {
                slot.state = PoolSlotState::Leased {
                    epoch,
                    ref_count: ref_count - 1,
                };
            }
        }
    }
}

fn wait_in_flight_cancellable(
    sig: &Arc<(Mutex<InFlightSignal>, Condvar)>,
    cancel: &CancelToken,
) -> CoreResult<u64> {
    let mut guard = match sig.0.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    loop {
        if cancel.is_cancelled() {
            // Cancellation-safe waiter separation: decrement ONLY our waiter count and return
            // immediately without disturbing sibling waiters or the leader load!
            guard.waiters = guard.waiters.saturating_sub(1);
            return Err(CoreError::Cancelled("expert.resolve_slots.v1"));
        }
        if guard.done {
            guard.waiters = guard.waiters.saturating_sub(1);
            return guard.result.clone().unwrap_or_else(|| {
                Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "expert.resolve_slots.v1",
                    "in-flight signal finished without result",
                ))
            });
        }
        let (next_g, _) = match sig.1.wait_timeout(guard, Duration::from_millis(2)) {
            Ok(res) => res,
            Err(p) => p.into_inner(),
        };
        guard = next_g;
    }
}

fn notify_in_flight(sig: &Arc<(Mutex<InFlightSignal>, Condvar)>, res: CoreResult<u64>) {
    let mut g = match sig.0.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };
    g.done = true;
    g.result = Some(res);
    sig.1.notify_all();
}

fn ensure_budget_locked(
    g: &mut PoolInner,
    needed_bytes: usize,
    skip_key: Option<&ExpertTripleKey>,
) -> CoreResult<()> {
    if needed_bytes > g.budget_bytes {
        return Err(CoreError::quant(
            QuantErrorCode::BudgetInfeasible,
            "SegmentedQuantPool::ensure_budget_locked",
            format!(
                "expert triple size ({needed_bytes} B) exceeds SegmentedQuantPool budget ({} B)",
                g.budget_bytes
            ),
        ));
    }
    while g.used_bytes + needed_bytes > g.budget_bytes {
        // Pick LRU `Ready` (unleased!) victim; NEVER evict `Leased`, `Loading`, or `Verified`.
        let victim = g
            .slots
            .iter()
            .filter(|(k, e)| skip_key != Some(*k) && matches!(e.state, PoolSlotState::Ready { .. }))
            .min_by_key(|(_, e)| e.last_touch)
            .map(|(k, _)| *k);
        let Some(vkey) = victim else {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "SegmentedQuantPool::ensure_budget_locked",
                format!(
                    "pool budget exhausted ({} + {} > {} B) with all resident slots actively Leased",
                    g.used_bytes, needed_bytes, g.budget_bytes
                ),
            ));
        };
        if let Some(removed) = g.slots.remove(&vkey) {
            g.used_bytes = g.used_bytes.saturating_sub(removed.bytes);
            g.metrics.evictions += 1;
            if removed.from_prefetch && !removed.prefetch_consumed {
                g.metrics.outstanding = g.metrics.outstanding.saturating_sub(1);
                g.metrics.wasted += 1;
            }
        }
    }
    Ok(())
}

fn should_abort_shared_io(
    leader_cancel: &CancelToken,
    sig: Option<&Arc<(Mutex<InFlightSignal>, Condvar)>>,
) -> bool {
    if !leader_cancel.is_cancelled() {
        return false;
    }
    match sig {
        Some(s) => match s.0.lock() {
            Ok(g) => !g.has_active_waiter(),
            Err(p) => !p.into_inner().has_active_waiter(),
        },
        None => true,
    }
}

fn read_verified_one_segment(
    key: &SegmentedSlotKey,
    store: &dyn SegmentedBackingStore,
    trusted_digest: Option<Digest>,
    cancel: &CancelToken,
    sig: Option<&Arc<(Mutex<InFlightSignal>, Condvar)>>,
) -> CoreResult<Vec<u8>> {
    for attempt in 0..MAX_POOL_SHORT_READ_RETRIES {
        if should_abort_shared_io(cancel, sig) {
            return Err(CoreError::Cancelled("expert.resolve_slots.v1"));
        }
        let read = store.read_segment(key, attempt)?;
        if read.bytes.len() == read.expected_len {
            let expected = trusted_digest.unwrap_or(read.expected_leaf_digest);
            if let Some(td) = trusted_digest
                && read.expected_leaf_digest != td
            {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "expert.resolve_slots.v1",
                    format!(
                        "backing store spoofed leaf digest for layer={} origin_id={} proj={}",
                        key.layer,
                        key.origin_id,
                        key.proj.as_str()
                    ),
                ));
            }
            let actual = merkle_4m_leaf_hash(read.shard_id, read.leaf_idx, &read.bytes);
            if actual != expected {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "expert.resolve_slots.v1",
                    format!(
                        "Merkle 4 MiB leaf verification failed for layer={} origin_id={} proj={}",
                        key.layer,
                        key.origin_id,
                        key.proj.as_str()
                    ),
                ));
            }
            return Ok(read.bytes);
        }
    }
    Err(CoreError::quant(
        QuantErrorCode::IoAlignmentOrShortRead,
        "expert.resolve_slots.v1",
        format!(
            "exhausted {MAX_POOL_SHORT_READ_RETRIES} short-read retries for layer={} origin_id={} proj={}",
            key.layer,
            key.origin_id,
            key.proj.as_str()
        ),
    ))
}

fn read_and_verify_triple(
    key: ExpertTripleKey,
    epoch: u64,
    store: &dyn SegmentedBackingStore,
    trusted_digests: &[Option<Digest>; 3],
    cancel: &CancelToken,
    sig: Option<&Arc<(Mutex<InFlightSignal>, Condvar)>>,
) -> CoreResult<VerifiedExpertTriplePayload> {
    let [k_gate, k_up, k_down] = key.projection_keys();
    let gate = read_verified_one_segment(&k_gate, store, trusted_digests[0], cancel, sig)?;
    let up = read_verified_one_segment(&k_up, store, trusted_digests[1], cancel, sig)?;
    let down = read_verified_one_segment(&k_down, store, trusted_digests[2], cancel, sig)?;
    Ok(VerifiedExpertTriplePayload {
        key,
        slot_epoch: epoch,
        gate: Arc::from(gate.into_boxed_slice()),
        up: Arc::from(up.into_boxed_slice()),
        down: Arc::from(down.into_boxed_slice()),
    })
}

fn record_io_error_metric(metrics: &mut SegmentedPoolMetrics, err: &CoreError) {
    match err.quant_code() {
        Some(QuantErrorCode::MerkleVerifyFailed) => metrics.merkle_failures += 1,
        Some(QuantErrorCode::IoAlignmentOrShortRead) => metrics.short_read_failures += 1,
        _ => {}
    }
}
