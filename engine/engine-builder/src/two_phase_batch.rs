//! Two-Phase Off-Lock Batching Coordinator (`TwoPhaseBatchCoordinator`, `Q63`) wrapping
//! [`crate::metal_batch_coord::MetalBatchCoordinator`].
//!
//! - **Phase A (Off-Lock)**: performs deduplicated Engram page gathers + Merkle verification and
//!   expert triple loads + Merkle verification and acquires RAII leases strictly **OUTSIDE**
//!   `gpu_busy`.
//! - **Phase B (Strict-Key GPU Execution)**: enters `MetalBatchCoordinator` and coalesces ONLY
//!   requests sharing an identical 6-tuple [`BatchCoalesceKey`]:
//!   `(isolation_domain, generation, binding_id, plan_id, phase, adapter_digest)`.
//! - Guarantees exact-once RAII lease release on normal return, error, or cancellation.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_pack::{CancelToken, Digest};

use crate::metal_batch_coord::{MetalBatchCoordinator, MetalBatchExecutor};
use crate::segmented_quant_pool::{
    EngramPageKey, EngramPageLease, EngramPagePool, ExpertTripleKey, ExpertTripleLease,
    SegmentedBackingStore, SegmentedQuantPool,
};

/// Execution phase component of [`BatchCoalesceKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchPhase {
    Prefill,
    Decode,
    Verify,
}

/// Authoritative 6-tuple coalescing boundary for Phase B GPU batching (`Q63`).
///
/// Requests are eligible to execute in the same GPU batch ONLY when all 6 fields match exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchCoalesceKey {
    pub isolation_domain: u64,
    pub generation: u64,
    pub binding_id: Digest,
    pub plan_id: Digest,
    pub phase: BatchPhase,
    pub adapter_digest: Digest,
}

/// Request submitted to [`TwoPhaseBatchCoordinator`] specifying Phase A I/O dependencies and
/// Phase B coalescing identity.
#[derive(Clone, Debug)]
pub struct TwoPhaseBatchRequest<P> {
    pub coalesce_key: BatchCoalesceKey,
    pub required_experts: Vec<ExpertTripleKey>,
    pub required_engram_pages: Vec<EngramPageKey>,
    pub payload: P,
}

/// RAII container holding all verified expert & Engram leases acquired during Phase A.
///
/// Dropping this struct releases every lease exactly once via `Drop`.
pub struct TwoPhasePreparedLeases {
    pub expert_leases: Vec<ExpertTripleLease>,
    pub engram_leases: Vec<EngramPageLease>,
}

/// Result returned from a two-phase request along with telemetry for verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwoPhaseBatchResult<Out> {
    pub output: Out,
    pub coalesced_batch_size: usize,
    pub deduplicated_experts_loaded: usize,
    pub deduplicated_engram_pages_loaded: usize,
    pub phase_a_observed_gpu_busy: bool,
}

/// Executor trait for Phase B GPU batch execution over pre-leased, key-homogeneous items.
pub trait TwoPhaseBatchExecutor: Send + 'static {
    type Payload: Send + 'static;
    type Output: Send + 'static;

    /// Executes a key-homogeneous GPU batch (`all items share identical coalesce_key`).
    ///
    /// Every item's `TwoPhasePreparedLeases` is pinned for the entire duration of this call
    /// and released immediately after Phase B returns (even on error!).
    fn exec_homogeneous_batch(
        coalesce_key: BatchCoalesceKey,
        sessions: &mut [&mut Self],
        payloads: &[&Self::Payload],
        leases: &[&TwoPhasePreparedLeases],
    ) -> CoreResult<Vec<Self::Output>>;
}

struct CoordinatorHooks {
    gpu_busy_flag: Arc<AtomicBool>,
    phase_a_gpu_overlap_count: Arc<AtomicUsize>,
    max_homogeneous_batch_seen: Arc<AtomicUsize>,
    dispatched_batches: Arc<AtomicUsize>,
}

struct PhaseBSlot<E: TwoPhaseBatchExecutor> {
    session: E,
    hooks: Arc<CoordinatorHooks>,
}

struct PhaseBReq<E: TwoPhaseBatchExecutor> {
    coalesce_key: BatchCoalesceKey,
    payload: E::Payload,
    leases: TwoPhasePreparedLeases,
    cancel: CancelToken,
    phase_a_observed_gpu_busy: bool,
}

struct PhaseBOut<Out> {
    outcome: CoreResult<TwoPhaseBatchResult<Out>>,
}

struct GpuFlagReset<'a> {
    flag: &'a AtomicBool,
}

impl Drop for GpuFlagReset<'_> {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

impl<E: TwoPhaseBatchExecutor> MetalBatchExecutor for PhaseBSlot<E> {
    type PrefillReq = PhaseBReq<E>;
    type DecodeReq = PhaseBReq<E>;
    type DecodeOut = PhaseBOut<E::Output>;

    fn exec_prefill_batch(
        sessions: &mut [&mut Self],
        reqs: &[Self::PrefillReq],
    ) -> Result<(), String> {
        let _ = Self::exec_decode_batch(sessions, reqs)?;
        Ok(())
    }

    fn exec_decode_batch(
        sessions: &mut [&mut Self],
        reqs: &[Self::DecodeReq],
    ) -> Result<Vec<Self::DecodeOut>, String> {
        if sessions.len() != reqs.len() {
            return Err("PhaseBSlot sessions/reqs length mismatch".to_string());
        }
        if sessions.is_empty() {
            return Ok(Vec::new());
        }
        let hooks = Arc::clone(&sessions[0].hooks);
        hooks.gpu_busy_flag.store(true, Ordering::Release);
        let _flag_guard = GpuFlagReset {
            flag: &hooks.gpu_busy_flag,
        };

        // Partition drained requests strictly by 6-tuple `BatchCoalesceKey` so heterogeneous
        // tenants / generations / bindings / plans / phases / adapters NEVER mix in one batch.
        // Crucially, isolate per-request cancellation so cancelling one request NEVER kills
        // sibling requests or other tenants in the same drained wave!
        let mut results: Vec<Option<PhaseBOut<E::Output>>> =
            (0..reqs.len()).map(|_| None).collect();
        let mut groups: BTreeMap<BatchCoalesceKey, Vec<usize>> = BTreeMap::new();
        for (idx, req) in reqs.iter().enumerate() {
            if req.cancel.is_cancelled() {
                results[idx] = Some(PhaseBOut {
                    outcome: Err(CoreError::Cancelled("TwoPhaseBatchCoordinator::phase_b")),
                });
                continue;
            }
            groups.entry(req.coalesce_key).or_default().push(idx);
        }

        for (key, indices) in groups {
            hooks.dispatched_batches.fetch_add(1, Ordering::AcqRel);
            hooks
                .max_homogeneous_batch_seen
                .fetch_max(indices.len(), Ordering::AcqRel);

            let mut indexed_sessions: Vec<(usize, &mut Self)> = Vec::new();
            let mut rem_indices = indices.clone();
            rem_indices.sort_unstable();
            let index_set: BTreeSet<usize> = rem_indices.iter().copied().collect();

            for (i, slot) in sessions.iter_mut().enumerate() {
                if index_set.contains(&i) {
                    indexed_sessions.push((i, *slot));
                }
            }
            let orig_indices: Vec<usize> = indexed_sessions.iter().map(|(i, _)| *i).collect();
            let sub_payloads: Vec<&E::Payload> =
                orig_indices.iter().map(|&i| &reqs[i].payload).collect();
            let sub_leases: Vec<&TwoPhasePreparedLeases> =
                orig_indices.iter().map(|&i| &reqs[i].leases).collect();
            let mut sub_sessions: Vec<&mut E> = indexed_sessions
                .iter_mut()
                .map(|(_, s)| &mut s.session)
                .collect();

            let group_size = sub_sessions.len();
            match E::exec_homogeneous_batch(key, &mut sub_sessions, &sub_payloads, &sub_leases) {
                Ok(group_outs) if group_outs.len() == group_size => {
                    for (orig_idx, out) in orig_indices.into_iter().zip(group_outs) {
                        let req = &reqs[orig_idx];
                        results[orig_idx] = Some(PhaseBOut {
                            outcome: Ok(TwoPhaseBatchResult {
                                output: out,
                                coalesced_batch_size: group_size,
                                deduplicated_experts_loaded: req.leases.expert_leases.len(),
                                deduplicated_engram_pages_loaded: req.leases.engram_leases.len(),
                                phase_a_observed_gpu_busy: req.phase_a_observed_gpu_busy,
                            }),
                        });
                    }
                }
                Ok(group_outs) => {
                    let err = CoreError::quant(
                        QuantErrorCode::BlockGeometry,
                        "TwoPhaseBatchCoordinator::phase_b",
                        format!(
                            "exec_homogeneous_batch returned {} outputs for {} sessions",
                            group_outs.len(),
                            group_size
                        ),
                    );
                    for orig_idx in orig_indices {
                        results[orig_idx] = Some(PhaseBOut {
                            outcome: Err(err.clone()),
                        });
                    }
                }
                Err(err) => {
                    // Fail ONLY this homogeneous tenant/key group; preserve exact CoreError and
                    // keep every other group/tenant in the wave unaffected.
                    for orig_idx in orig_indices {
                        results[orig_idx] = Some(PhaseBOut {
                            outcome: Err(err.clone()),
                        });
                    }
                }
            }
        }

        let mut ordered = Vec::with_capacity(results.len());
        for opt in results {
            let item = opt.ok_or_else(|| "missing Phase B batch output slot".to_string())?;
            ordered.push(item);
        }
        Ok(ordered)
    }
}

/// Two-Phase Off-Lock Batching Coordinator (`Q63`) decoupling off-lock SSD I/O + Merkle verify
/// (Phase A) from strict-key coalesced GPU execution via [`MetalBatchCoordinator`] (Phase B).
pub struct TwoPhaseBatchCoordinator<E: TwoPhaseBatchExecutor> {
    metal_coord: MetalBatchCoordinator<PhaseBSlot<E>>,
    expert_pool: Arc<SegmentedQuantPool>,
    engram_pool: Arc<EngramPagePool>,
    hooks: Arc<CoordinatorHooks>,
    _marker: PhantomData<E>,
}

impl<E: TwoPhaseBatchExecutor> TwoPhaseBatchCoordinator<E> {
    #[must_use]
    pub fn new(
        max_slots: usize,
        decode_wait: Duration,
        prefill_wait: Duration,
        expert_pool: Arc<SegmentedQuantPool>,
        engram_pool: Arc<EngramPagePool>,
    ) -> Self {
        Self {
            metal_coord: MetalBatchCoordinator::with_config(
                max_slots,
                decode_wait,
                prefill_wait,
                true,
                true,
            ),
            expert_pool,
            engram_pool,
            hooks: Arc::new(CoordinatorHooks {
                gpu_busy_flag: Arc::new(AtomicBool::new(false)),
                phase_a_gpu_overlap_count: Arc::new(AtomicUsize::new(0)),
                max_homogeneous_batch_seen: Arc::new(AtomicUsize::new(0)),
                dispatched_batches: Arc::new(AtomicUsize::new(0)),
            }),
            _marker: PhantomData,
        }
    }

    #[must_use]
    pub fn max_homogeneous_batch_seen(&self) -> usize {
        self.hooks
            .max_homogeneous_batch_seen
            .load(Ordering::Acquire)
    }

    #[must_use]
    pub fn dispatched_batches(&self) -> usize {
        self.hooks.dispatched_batches.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn phase_a_gpu_overlap_count(&self) -> usize {
        self.hooks.phase_a_gpu_overlap_count.load(Ordering::Acquire)
    }

    /// Executes one full two-phase request (`Phase A` off-lock I/O + Merkle verification + lease
    /// acquisition -> `Phase B` strict-key coalesced GPU batch via `MetalBatchCoordinator`).
    ///
    /// Returns `(session, result)` unconditionally so the caller NEVER leaks a session or a pool
    /// lease on error or cancellation.
    pub fn submit(
        &self,
        session: E,
        req: TwoPhaseBatchRequest<E::Payload>,
        store: &dyn SegmentedBackingStore,
        cancel: &CancelToken,
    ) -> (E, CoreResult<TwoPhaseBatchResult<E::Output>>) {
        // ---- Phase A: Off-Lock parallel deduplicated I/O + Merkle verification + lease acquire ----
        if cancel.is_cancelled() {
            return (
                session,
                Err(CoreError::Cancelled("TwoPhaseBatchCoordinator::phase_a")),
            );
        }
        let observed_gpu_busy = self.hooks.gpu_busy_flag.load(Ordering::Acquire);
        if observed_gpu_busy {
            self.hooks
                .phase_a_gpu_overlap_count
                .fetch_add(1, Ordering::AcqRel);
        }

        // Validate isolation domain consistency between BatchCoalesceKey and requested resources!
        for ek in &req.required_experts {
            if ek.isolation_domain != req.coalesce_key.isolation_domain
                || ek.binding_id != req.coalesce_key.binding_id
            {
                return (
                    session,
                    Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "TwoPhaseBatchCoordinator::phase_a",
                        "requested expert isolation_domain or binding_id disagrees with BatchCoalesceKey",
                    )),
                );
            }
        }
        for pk in &req.required_engram_pages {
            if pk.isolation_domain != req.coalesce_key.isolation_domain {
                return (
                    session,
                    Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "TwoPhaseBatchCoordinator::phase_a",
                        "requested Engram page isolation_domain disagrees with BatchCoalesceKey",
                    )),
                );
            }
        }

        // Deduplicate required experts & Engram pages before loading.
        let unique_experts: BTreeSet<ExpertTripleKey> = req.required_experts.into_iter().collect();
        let unique_engrams: BTreeSet<EngramPageKey> =
            req.required_engram_pages.into_iter().collect();

        let mut expert_leases = Vec::with_capacity(unique_experts.len());
        for ek in unique_experts {
            match self.expert_pool.resolve_demand_lease(ek, store, cancel) {
                Ok(lease) => expert_leases.push(lease),
                Err(err) => {
                    // Dropping `expert_leases` releases every already-acquired lease exactly once!
                    drop(expert_leases);
                    return (session, Err(err));
                }
            }
        }

        let mut engram_leases = Vec::with_capacity(unique_engrams.len());
        for pk in unique_engrams {
            match self.engram_pool.acquire_page(pk, store, cancel) {
                Ok(lease) => engram_leases.push(lease),
                Err(err) => {
                    drop(engram_leases);
                    drop(expert_leases);
                    return (session, Err(err));
                }
            }
        }

        let observed_after = self.hooks.gpu_busy_flag.load(Ordering::Acquire);
        if observed_after && !observed_gpu_busy {
            self.hooks
                .phase_a_gpu_overlap_count
                .fetch_add(1, Ordering::AcqRel);
        }

        if cancel.is_cancelled() {
            drop(engram_leases);
            drop(expert_leases);
            return (
                session,
                Err(CoreError::Cancelled(
                    "TwoPhaseBatchCoordinator::pre_phase_b",
                )),
            );
        }

        let prepared = TwoPhasePreparedLeases {
            expert_leases,
            engram_leases,
        };

        // ---- Phase B: Strict-key GPU execution via MetalBatchCoordinator ----
        let _sess_guard = self.metal_coord.enter_session();
        let _dec_guard = if req.coalesce_key.phase == BatchPhase::Prefill {
            None
        } else {
            Some(self.metal_coord.enter_decode())
        };
        let wrapped = PhaseBSlot {
            session,
            hooks: Arc::clone(&self.hooks),
        };
        let pb_req = PhaseBReq {
            coalesce_key: req.coalesce_key,
            payload: req.payload,
            leases: prepared,
            cancel: cancel.clone(),
            phase_a_observed_gpu_busy: observed_gpu_busy || observed_after,
        };
        // `pb_req` (and its RAII `leases`) is owned by `MetalBatchCoordinator` for the exact
        // duration of Phase B and dropped unconditionally inside `execute_batch` upon return!
        let (returned_slot, res) = self.metal_coord.submit_decode(wrapped, pb_req);
        let mapped = match res {
            Ok(out) => out.outcome,
            Err(msg) => {
                if msg.contains("cancelled") {
                    Err(CoreError::Cancelled("TwoPhaseBatchCoordinator::phase_b"))
                } else {
                    Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "TwoPhaseBatchCoordinator::phase_b",
                        msg,
                    ))
                }
            }
        };
        (returned_slot.session, mapped)
    }
}
