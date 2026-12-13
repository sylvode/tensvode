//! `tensvode-kv-arena` — Physical KV page pool, copy-on-write public-to-private transition,
//! active lease reference counts, and zeroize-before-cross-domain-reuse enforcement.

use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, PageId};

pub mod sparse_pool;
pub use sparse_pool::{
    DEFAULT_SLOT_BYTES, DEFAULT_WARMUP_MAX_BLOCKS_PER_LAYER, GlobalSparseKvPool,
    LRU_CHUNK_CAPACITY, PREFILL_TAIL_WARMUP_WINDOW, PrefillTailWarmupTracker, SlotState,
    SparseHistoryBlock, SparseLayerPlan, WarmupSummary,
};

#[derive(Clone, Debug)]
pub struct PhysicalKvPage {
    pub id: PageId,
    pub domain: IsolationDomainId,
    pub page_tokens_cap: usize,
    pub valid_tokens: usize,
    pub k_data: Vec<f32>,
    pub v_data: Vec<f32>,
    pub active_leases: usize,
}

#[derive(Debug)]
pub struct KvPageArena {
    page_tokens_cap: usize,
    kv_hidden_stride: usize,
    pages: HashMap<PageId, PhysicalKvPage>,
    free_ids: Vec<PageId>,
}

impl KvPageArena {
    #[must_use]
    pub fn new(total_pages: usize, page_tokens_cap: usize, kv_hidden_stride: usize) -> Self {
        let mut free_ids = Vec::with_capacity(total_pages);
        for i in (0..total_pages).rev() {
            free_ids.push(PageId(i as u32));
        }
        Self {
            page_tokens_cap,
            kv_hidden_stride,
            pages: HashMap::with_capacity(total_pages),
            free_ids,
        }
    }

    pub fn allocate_zeroed(&mut self, domain: IsolationDomainId) -> CoreResult<PageId> {
        let pid = self
            .free_ids
            .pop()
            .ok_or(CoreError::ResourceExhausted("KV page arena exhausted"))?;
        let elems = self.page_tokens_cap * self.kv_hidden_stride;
        self.pages.insert(
            pid,
            PhysicalKvPage {
                id: pid,
                domain,
                page_tokens_cap: self.page_tokens_cap,
                valid_tokens: 0,
                k_data: vec![0.0; elems],
                v_data: vec![0.0; elems],
                active_leases: 1,
            },
        );
        Ok(pid)
    }

    /// Copy-on-write fork: copies `[0..copy_tokens)` into a fresh private tenant page
    /// (with remaining tail zero-initialized) and sets domain to `private_domain`.
    pub fn cow_fork_to_private(
        &mut self,
        src_page: PageId,
        copy_tokens: usize,
        private_domain: IsolationDomainId,
    ) -> CoreResult<PageId> {
        if private_domain.is_public() {
            return Err(CoreError::Config(
                "CoW fork destination must be a private tenant domain",
            ));
        }
        let (src_k, src_v) = {
            let src = self
                .pages
                .get(&src_page)
                .ok_or(CoreError::InvalidLayout("CoW source PageId not found"))?;
            if copy_tokens > src.valid_tokens {
                return Err(CoreError::InvalidLayout(
                    "CoW copy_tokens exceeds source valid_tokens",
                ));
            }
            let copy_elems = copy_tokens * self.kv_hidden_stride;
            (
                src.k_data[..copy_elems].to_vec(),
                src.v_data[..copy_elems].to_vec(),
            )
        };
        let dst_id = self.allocate_zeroed(private_domain)?;
        if let Some(dst) = self.pages.get_mut(&dst_id) {
            dst.k_data[..src_k.len()].copy_from_slice(&src_k);
            dst.v_data[..src_v.len()].copy_from_slice(&src_v);
            dst.valid_tokens = copy_tokens;
        }
        Ok(dst_id)
    }

    pub fn acquire_lease(&mut self, page_id: PageId) -> CoreResult<()> {
        let p = self
            .pages
            .get_mut(&page_id)
            .ok_or(CoreError::InvalidLayout("acquire_lease on unknown PageId"))?;
        p.active_leases += 1;
        Ok(())
    }

    pub fn release_lease(&mut self, page_id: PageId) -> CoreResult<usize> {
        let p = self
            .pages
            .get_mut(&page_id)
            .ok_or(CoreError::InvalidLayout("release_lease on unknown PageId"))?;
        p.active_leases = p.active_leases.saturating_sub(1);
        Ok(p.active_leases)
    }

    #[must_use]
    pub fn active_leases(&self, page_id: PageId) -> usize {
        self.pages.get(&page_id).map_or(0, |p| p.active_leases)
    }

    pub fn free_and_zeroize(&mut self, page_id: PageId) -> CoreResult<()> {
        let Some(mut page) = self.pages.remove(&page_id) else {
            return Err(CoreError::InvalidLayout(
                "free_and_zeroize on unallocated PageId",
            ));
        };
        if page.active_leases != 0 {
            self.pages.insert(page_id, page);
            return Err(CoreError::InvalidLayout(
                "cannot free KV page while active_leases > 0",
            ));
        }
        page.k_data.fill(0.0);
        page.v_data.fill(0.0);
        self.free_ids.push(page_id);
        Ok(())
    }

    #[must_use]
    pub fn get(&self, page_id: PageId) -> Option<&PhysicalKvPage> {
        self.pages.get(&page_id)
    }

    #[must_use]
    pub fn get_mut(&mut self, page_id: PageId) -> Option<&mut PhysicalKvPage> {
        self.pages.get_mut(&page_id)
    }

    #[must_use]
    pub const fn page_tokens_cap(&self) -> usize {
        self.page_tokens_cap
    }
}
