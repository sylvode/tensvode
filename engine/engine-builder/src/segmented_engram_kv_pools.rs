//! Physically separated read-only [`EngramPagePool`] (`0x20` small-page Merkle verification)
//! and session-private writable [`SessionKvPool`], bundled with [`crate::segmented_quant_pool::SegmentedQuantPool`]
//! inside [`ThreePoolMemoryManager`] (`Q35`, `Q72`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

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

struct EngramPoolInner {
    budget_bytes: usize,
    used_bytes: usize,
    clock: u64,
    pages: BTreeMap<EngramPageKey, EngramPageSlot>,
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
            }),
        }))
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

    /// Acquires a verified RAII lease on a single Engram small page (tamper -> exit 62,
    /// exhausted short read -> exit 63).
    pub fn acquire_page(
        self: &Arc<Self>,
        key: EngramPageKey,
        store: &dyn SegmentedBackingStore,
        cancel: &CancelToken,
    ) -> CoreResult<EngramPageLease> {
        cancel.check("EngramPagePool::acquire_page")?;
        {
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
        }

        let mut verified_bytes: Option<Vec<u8>> = None;
        for attempt in 0..MAX_POOL_SHORT_READ_RETRIES {
            cancel.check("EngramPagePool::acquire_page")?;
            let read = store.read_engram_page(
                key.isolation_domain,
                key.snapshot_id,
                key.layer_id,
                key.page_idx,
                attempt,
            )?;
            if read.bytes.len() as u64 == read.page_bytes {
                let valid_end = (read.valid_rows as usize) * (ENGRAM_ROW_BYTES as usize);
                if valid_end > read.bytes.len() || read.bytes[valid_end..].iter().any(|&b| b != 0) {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "EngramPagePool::acquire_page",
                        "non-zero tail padding detected in Engram small page",
                    ));
                }
                let actual = engram_small_page_leaf_hash(
                    read.shard_id,
                    u64::from(read.layer_id),
                    read.page_idx,
                    read.valid_rows,
                    &read.bytes,
                );
                if actual != read.expected_leaf_digest {
                    return Err(CoreError::quant(
                        QuantErrorCode::MerkleVerifyFailed,
                        "EngramPagePool::acquire_page",
                        format!(
                            "Engram small-page Merkle verification failed for layer={} page={}",
                            read.layer_id, read.page_idx
                        ),
                    ));
                }
                verified_bytes = Some(read.bytes);
                break;
            }
        }
        let bytes = verified_bytes.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::IoAlignmentOrShortRead,
                "EngramPagePool::acquire_page",
                format!(
                    "exhausted {MAX_POOL_SHORT_READ_RETRIES} short-read retries for Engram page {}",
                    key.page_idx
                ),
            )
        })?;

        let arc_bytes: Arc<[u8]> = Arc::from(bytes.into_boxed_slice());
        let len = arc_bytes.len();
        let mut g = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let next_clock = g.clock + 1;
        if let Some(existing) = g.pages.get_mut(&key) {
            existing.leases += 1;
            existing.last_touch = next_clock;
            let bytes = Arc::clone(&existing.bytes);
            g.clock = next_clock;
            return Ok(EngramPageLease {
                pool: Arc::clone(self),
                key,
                bytes,
                released: false,
            });
        }
        if len > g.budget_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "EngramPagePool::acquire_page",
                "single Engram page exceeds EngramPagePool budget",
            ));
        }
        while g.used_bytes + len > g.budget_bytes {
            let victim = g
                .pages
                .iter()
                .filter(|(_, p)| p.leases == 0)
                .min_by_key(|(_, p)| p.last_touch)
                .map(|(k, _)| *k);
            let Some(vk) = victim else {
                return Err(CoreError::quant(
                    QuantErrorCode::BudgetInfeasible,
                    "EngramPagePool::acquire_page",
                    "EngramPagePool exhausted with all pages actively leased",
                ));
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
                leases: 1,
                last_touch: next_clock,
            },
        );
        Ok(EngramPageLease {
            pool: Arc::clone(self),
            key,
            bytes: arc_bytes,
            released: false,
        })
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
