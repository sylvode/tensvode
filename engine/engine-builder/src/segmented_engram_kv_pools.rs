//! Physically separated read-only [`EngramPagePool`] (`0x20` small-page Merkle verification)
//! and session-private writable [`SessionKvPool`], bundled with [`crate::segmented_quant_pool::SegmentedQuantPool`]
//! inside [`ThreePoolMemoryManager`] (`Q35`, `Q72`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_pack::{
    CancelToken, Digest, ENGRAM_ROW_BYTES, EngramPageGeometry, engram_small_page_leaf_hash,
};

use crate::segmented_quant_pool::{
    MAX_POOL_SHORT_READ_RETRIES, SegmentedBackingStore, SegmentedQuantPool, ThreePoolBudgets,
};

/// Addressing key for the physically separated read-only [`EngramPagePool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngramPageKey {
    pub isolation_domain: u64,
    pub snapshot_id: Digest,
    pub layer_id: u32,
    pub page_idx: u64,
}

struct EngramPageSlot {
    bytes: Arc<[u8]>,
    leases: usize,
    last_touch: u64,
}

struct EngramInFlight {
    done: bool,
    result: Option<CoreResult<()>>,
    waiter_cancels: Vec<CancelToken>,
}

impl EngramInFlight {
    fn has_active_waiter(&self) -> bool {
        self.waiter_cancels.iter().any(|tok| !tok.is_cancelled())
    }
}

struct EngramPoolInner {
    budget_bytes: usize,
    used_bytes: usize,
    clock: u64,
    pages: BTreeMap<EngramPageKey, EngramPageSlot>,
    in_flight: BTreeMap<EngramPageKey, Arc<(Mutex<EngramInFlight>, Condvar)>>,
    trusted_page_digests: BTreeMap<EngramPageKey, Digest>,
    coalesced_joins: u64,
}

/// RAII lease pinning a verified Engram small page (`4 KiB` / `16 KiB`) inside [`EngramPagePool`].
pub struct EngramPageLease {
    pool: Arc<EngramPagePool>,
    key: EngramPageKey,
    bytes: Arc<[u8]>,
    released: bool,
}

impl EngramPageLease {
    #[must_use]
    pub fn key(&self) -> EngramPageKey {
        self.key
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for EngramPageLease {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.pool.release_page(&self.key);
        }
    }
}

/// Physically separated read-only Engram small-page pool with `0x20` Merkle verification (`Q35`, `Q72`).
pub struct EngramPagePool {
    inner: Mutex<EngramPoolInner>,
}

impl EngramPagePool {
    pub fn new(budget_bytes: usize) -> CoreResult<Arc<Self>> {
        if budget_bytes == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "EngramPagePool::new",
                "engram_page_pool_bytes must be > 0",
            ));
        }
        Ok(Arc::new(Self {
            inner: Mutex::new(EngramPoolInner {
                budget_bytes,
                used_bytes: 0,
                clock: 1,
                pages: BTreeMap::new(),
                in_flight: BTreeMap::new(),
                trusted_page_digests: BTreeMap::new(),
                coalesced_joins: 0,
            }),
        }))
    }

    /// Registers a manifest-authenticated expected `0x20` small-page Merkle leaf digest (`A3-C5`).
    pub fn register_trusted_page_digest(&self, key: EngramPageKey, expected_digest: Digest) {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.trusted_page_digests.insert(key, expected_digest);
    }

    #[must_use]
    pub fn coalesced_joins(&self) -> u64 {
        match self.inner.lock() {
            Ok(g) => g.coalesced_joins,
            Err(p) => p.into_inner().coalesced_joins,
        }
    }

    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        let g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        g.pages.values().map(|p| p.leases).sum()
    }

    #[must_use]
    pub fn used_bytes(&self) -> usize {
        match self.inner.lock() {
            Ok(g) => g.used_bytes,
            Err(p) => p.into_inner().used_bytes,
        }
    }

    /// Gathers and verifies deduplicated Engram small pages covering `row_ids`, returning one
    /// RAII [`EngramPageLease`] per unique page.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_verified_pages(
        self: &Arc<Self>,
        isolation_domain: u64,
        snapshot_id: Digest,
        layer_id: u32,
        row_ids: &[u64],
        geom: EngramPageGeometry,
        store: &dyn SegmentedBackingStore,
        cancel: &CancelToken,
    ) -> CoreResult<Vec<EngramPageLease>> {
        let mut unique_pages = BTreeSet::new();
        for &r in row_ids {
            if r >= geom.row_count {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "EngramPagePool::gather_verified_pages",
                    format!("row_id {r} >= row_count {}", geom.row_count),
                ));
            }
            unique_pages.insert(r / geom.rows_per_page);
        }
        let mut leases = Vec::with_capacity(unique_pages.len());
        for page_idx in unique_pages {
            leases.push(self.acquire_page(
                EngramPageKey {
                    isolation_domain,
                    snapshot_id,
                    layer_id,
                    page_idx,
                },
                store,
                cancel,
            )?);
        }
        Ok(leases)
    }

    /// Acquires a verified RAII lease on a single Engram small page with in-flight single-flight
    /// read coalescing, leader-cancel-safe waiter isolation, and optional manifest-trusted digest
    /// anchoring (tamper -> exit 62, exhausted short read -> exit 63).
    pub fn acquire_page(
        self: &Arc<Self>,
        key: EngramPageKey,
        store: &dyn SegmentedBackingStore,
        cancel: &CancelToken,
    ) -> CoreResult<EngramPageLease> {
        cancel.check("EngramPagePool::acquire_page")?;
        loop {
            let (join_target, leader_sig, trusted_digest) = {
                let mut g = match self.inner.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                let next_clock = g.clock + 1;
                if let Some(slot) = g.pages.get_mut(&key) {
                    slot.leases += 1;
                    slot.last_touch = next_clock;
                    let bytes = Arc::clone(&slot.bytes);
                    g.clock = next_clock;
                    return Ok(EngramPageLease {
                        pool: Arc::clone(self),
                        key,
                        bytes,
                        released: false,
                    });
                }
                if let Some(sig) = g.in_flight.get(&key).cloned() {
                    g.coalesced_joins = g.coalesced_joins.saturating_add(1);
                    if let Ok(mut sg) = sig.0.lock() {
                        sg.waiter_cancels.push(cancel.clone());
                    }
                    (Some(sig), None, None)
                } else {
                    let sig = Arc::new((
                        Mutex::new(EngramInFlight {
                            done: false,
                            result: None,
                            waiter_cancels: Vec::new(),
                        }),
                        Condvar::new(),
                    ));
                    g.in_flight.insert(key, Arc::clone(&sig));
                    let td = g.trusted_page_digests.get(&key).copied();
                    (None, Some(sig), td)
                }
            };

            if let Some(sig) = join_target {
                let mut sg = match sig.0.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                loop {
                    if cancel.is_cancelled() {
                        return Err(CoreError::Cancelled("EngramPagePool::acquire_page"));
                    }
                    if sg.done {
                        let res = sg.result.clone().unwrap_or(Ok(()));
                        res?;
                        break;
                    }
                    let (next_sg, _) = match sig.1.wait_timeout(sg, Duration::from_millis(2)) {
                        Ok(r) => r,
                        Err(p) => p.into_inner(),
                    };
                    sg = next_sg;
                }
                continue;
            }

            let sig = match leader_sig {
                Some(s) => s,
                None => continue,
            };

            let load_res: CoreResult<Vec<u8>> = (|| {
                for attempt in 0..MAX_POOL_SHORT_READ_RETRIES {
                    if cancel.is_cancelled() {
                        let has_waiter = match sig.0.lock() {
                            Ok(sg) => sg.has_active_waiter(),
                            Err(p) => p.into_inner().has_active_waiter(),
                        };
                        if !has_waiter {
                            return Err(CoreError::Cancelled("EngramPagePool::acquire_page"));
                        }
                    }
                    let read = store.read_engram_page(
                        key.isolation_domain,
                        key.snapshot_id,
                        key.layer_id,
                        key.page_idx,
                        attempt,
                    )?;
                    if read.bytes.len() as u64 == read.page_bytes {
                        let valid_end = (read.valid_rows as usize) * (ENGRAM_ROW_BYTES as usize);
                        if valid_end > read.bytes.len()
                            || read.bytes[valid_end..].iter().any(|&b| b != 0)
                        {
                            return Err(CoreError::quant(
                                QuantErrorCode::MerkleVerifyFailed,
                                "EngramPagePool::acquire_page",
                                "non-zero tail padding detected in Engram small page",
                            ));
                        }
                        let expected = trusted_digest.unwrap_or(read.expected_leaf_digest);
                        if let Some(td) = trusted_digest
                            && read.expected_leaf_digest != td
                        {
                            return Err(CoreError::quant(
                                QuantErrorCode::MerkleVerifyFailed,
                                "EngramPagePool::acquire_page",
                                format!(
                                    "backing store spoofed Engram leaf digest for layer={} page={}",
                                    read.layer_id, read.page_idx
                                ),
                            ));
                        }
                        let actual = engram_small_page_leaf_hash(
                            read.shard_id,
                            u64::from(read.layer_id),
                            read.page_idx,
                            read.valid_rows,
                            &read.bytes,
                        );
                        if actual != expected {
                            return Err(CoreError::quant(
                                QuantErrorCode::MerkleVerifyFailed,
                                "EngramPagePool::acquire_page",
                                format!(
                                    "Engram small-page Merkle verification failed for layer={} page={}",
                                    read.layer_id, read.page_idx
                                ),
                            ));
                        }
                        return Ok(read.bytes);
                    }
                }
                Err(CoreError::quant(
                    QuantErrorCode::IoAlignmentOrShortRead,
                    "EngramPagePool::acquire_page",
                    format!(
                        "exhausted {MAX_POOL_SHORT_READ_RETRIES} short-read retries for Engram page {}",
                        key.page_idx
                    ),
                ))
            })();

            let notify_and_remove = |pool_g: &mut EngramPoolInner, res: CoreResult<()>| {
                pool_g.in_flight.remove(&key);
                let mut sg = match sig.0.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                sg.done = true;
                sg.result = Some(res);
                sig.1.notify_all();
            };

            let bytes = match load_res {
                Ok(b) => b,
                Err(err) => {
                    let mut g = match self.inner.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    notify_and_remove(&mut g, Err(err.clone()));
                    return Err(err);
                }
            };

            let arc_bytes: Arc<[u8]> = Arc::from(bytes.into_boxed_slice());
            let len = arc_bytes.len();
            let leader_cancelled = cancel.is_cancelled();
            let mut g = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let next_clock = g.clock + 1;
            if let Some(existing) = g.pages.get_mut(&key) {
                existing.last_touch = next_clock;
                let maybe_bytes = if leader_cancelled {
                    None
                } else {
                    existing.leases += 1;
                    Some(Arc::clone(&existing.bytes))
                };
                g.clock = next_clock;
                notify_and_remove(&mut g, Ok(()));
                return match maybe_bytes {
                    Some(bytes) => Ok(EngramPageLease {
                        pool: Arc::clone(self),
                        key,
                        bytes,
                        released: false,
                    }),
                    None => Err(CoreError::Cancelled("EngramPagePool::acquire_page")),
                };
            }
            if len > g.budget_bytes {
                let err = CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "EngramPagePool::acquire_page",
                    "single Engram page exceeds EngramPagePool budget",
                );
                notify_and_remove(&mut g, Err(err.clone()));
                return Err(err);
            }
            while g.used_bytes + len > g.budget_bytes {
                let victim = g
                    .pages
                    .iter()
                    .filter(|(_, p)| p.leases == 0)
                    .min_by_key(|(_, p)| p.last_touch)
                    .map(|(k, _)| *k);
                let Some(vk) = victim else {
                    let err = CoreError::quant(
                        QuantErrorCode::BudgetInfeasible,
                        "EngramPagePool::acquire_page",
                        "EngramPagePool exhausted with all pages actively leased",
                    );
                    notify_and_remove(&mut g, Err(err.clone()));
                    return Err(err);
                };
                if let Some(rem) = g.pages.remove(&vk) {
                    g.used_bytes = g.used_bytes.saturating_sub(rem.bytes.len());
                }
            }
            g.clock = next_clock;
            g.used_bytes += len;
            g.pages.insert(
                key,
                EngramPageSlot {
                    bytes: Arc::clone(&arc_bytes),
                    leases: usize::from(!leader_cancelled),
                    last_touch: next_clock,
                },
            );
            notify_and_remove(&mut g, Ok(()));
            if leader_cancelled {
                return Err(CoreError::Cancelled("EngramPagePool::acquire_page"));
            }
            return Ok(EngramPageLease {
                pool: Arc::clone(self),
                key,
                bytes: arc_bytes,
                released: false,
            });
        }
    }

    fn release_page(&self, key: &EngramPageKey) {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(slot) = g.pages.get_mut(key) {
            slot.leases = slot.leases.saturating_sub(1);
        }
    }
}

/// Physically separated session-private writable KV budget pool (`Q35`, `Q72`).
///
/// Strictly isolated from both read-only weight/Engram pools and across `(isolation_domain, session_id)`.
pub struct SessionKvPool {
    budget_bytes: usize,
    inner: Mutex<SessionKvInner>,
}

struct SessionKvInner {
    used_bytes: usize,
    allocations: BTreeMap<(u64, u64), VecDeque<Vec<u8>>>,
}

impl SessionKvPool {
    pub fn new(budget_bytes: usize) -> CoreResult<Arc<Self>> {
        if budget_bytes == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "SessionKvPool::new",
                "session_kv_pool_bytes must be > 0",
            ));
        }
        Ok(Arc::new(Self {
            budget_bytes,
            inner: Mutex::new(SessionKvInner {
                used_bytes: 0,
                allocations: BTreeMap::new(),
            }),
        }))
    }

    /// Allocates a writable KV page strictly owned by `(isolation_domain, session_id)`.
    pub fn allocate_session_page(
        &self,
        isolation_domain: u64,
        session_id: u64,
        page_bytes: usize,
    ) -> CoreResult<()> {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if g.used_bytes + page_bytes > self.budget_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "SessionKvPool::allocate_session_page",
                format!(
                    "session KV allocation ({} + {page_bytes} > {} B) exceeded private KV budget",
                    g.used_bytes, self.budget_bytes
                ),
            ));
        }
        g.used_bytes += page_bytes;
        g.allocations
            .entry((isolation_domain, session_id))
            .or_default()
            .push_back(vec![0_u8; page_bytes]);
        Ok(())
    }

    /// Releases all KV pages owned by `(isolation_domain, session_id)` without touching any other tenant/session.
    pub fn release_session(&self, isolation_domain: u64, session_id: u64) -> usize {
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut freed = 0_usize;
        if let Some(pages) = g.allocations.remove(&(isolation_domain, session_id)) {
            for p in pages {
                freed += p.len();
            }
            g.used_bytes = g.used_bytes.saturating_sub(freed);
        }
        freed
    }

    #[must_use]
    pub fn used_bytes(&self) -> usize {
        match self.inner.lock() {
            Ok(g) => g.used_bytes,
            Err(p) => p.into_inner().used_bytes,
        }
    }
}

/// Bundle holding all three physically separated memory pools (`Q35`, `Q72`).
pub struct ThreePoolMemoryManager {
    pub engram_pool: Arc<EngramPagePool>,
    pub expert_pool: Arc<SegmentedQuantPool>,
    pub kv_pool: Arc<SessionKvPool>,
    pub budgets: ThreePoolBudgets,
}

impl ThreePoolMemoryManager {
    pub fn new(budgets: ThreePoolBudgets) -> CoreResult<Self> {
        budgets.validate()?;
        Ok(Self {
            engram_pool: EngramPagePool::new(budgets.engram_page_pool_bytes)?,
            expert_pool: SegmentedQuantPool::new(budgets)?,
            kv_pool: SessionKvPool::new(budgets.session_kv_pool_bytes)?,
            budgets,
        })
    }
}
