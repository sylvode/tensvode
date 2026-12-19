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

/// Generational physical page handle preventing ABA reuse aliasing (D13A).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PageHandle {
    pub id: PageId,
    pub generation: u64,
}

#[derive(Clone, Debug)]
pub struct PhysicalKvPage {
    pub id: PageId,
    pub generation: u64,
    pub domain: IsolationDomainId,
    pub shareable: bool,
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
    generations: HashMap<PageId, u64>,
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
            generations: HashMap::with_capacity(total_pages),
            free_ids,
        }
    }

    pub fn allocate_zeroed(&mut self, domain: IsolationDomainId) -> CoreResult<PageId> {
        Ok(self.allocate_zeroed_handle(domain)?.id)
    }

    /// Allocates a zero-initialized physical page with a freshly bumped generation token (D13A).
    pub fn allocate_zeroed_handle(&mut self, domain: IsolationDomainId) -> CoreResult<PageHandle> {
        let pid = self
            .free_ids
            .pop()
            .ok_or(CoreError::ResourceExhausted("KV page arena exhausted"))?;
        let gen_entry = self.generations.entry(pid).or_insert(0);
        *gen_entry = gen_entry
            .checked_add(1)
            .ok_or(CoreError::ResourceExhausted(
                "KV page generation counter overflow",
            ))?;
        let generation = *gen_entry;
        let elems = self
            .page_tokens_cap
            .checked_mul(self.kv_hidden_stride)
            .ok_or(CoreError::InvalidLayout("KV page element count overflow"))?;
        self.pages.insert(
            pid,
            PhysicalKvPage {
                id: pid,
                generation,
                domain,
                shareable: domain.is_public(),
                page_tokens_cap: self.page_tokens_cap,
                valid_tokens: 0,
                k_data: vec![0.0; elems],
                v_data: vec![0.0; elems],
                active_leases: 1,
            },
        );
        Ok(PageHandle {
            id: pid,
            generation,
        })
    }

    #[must_use]
    pub fn page_generation(&self, page_id: PageId) -> Option<u64> {
        self.pages.get(&page_id).map(|p| p.generation)
    }

    pub fn get_checked(&self, handle: PageHandle) -> CoreResult<&PhysicalKvPage> {
        let page = self.pages.get(&handle.id).ok_or(CoreError::InvalidLayout(
            "KV PageHandle refers to unallocated page",
        ))?;
        if page.generation != handle.generation {
            return Err(CoreError::InvalidLayout(
                "stale KV PageHandle generation mismatch",
            ));
        }
        Ok(page)
    }

    pub fn get_mut_checked(&mut self, handle: PageHandle) -> CoreResult<&mut PhysicalKvPage> {
        let page = self
            .pages
            .get_mut(&handle.id)
            .ok_or(CoreError::InvalidLayout(
                "KV PageHandle refers to unallocated page",
            ))?;
        if page.generation != handle.generation {
            return Err(CoreError::InvalidLayout(
                "stale KV PageHandle generation mismatch",
            ));
        }
        Ok(page)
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
            dst.shareable = false;
        }
        Ok(dst_id)
    }

    /// Generation-checked copy-on-write fork into a non-shareable private tenant page (D13A).
    pub fn cow_fork_to_private_checked(
        &mut self,
        src: PageHandle,
        copy_tokens: usize,
        private_domain: IsolationDomainId,
    ) -> CoreResult<PageHandle> {
        if private_domain.is_public() {
            return Err(CoreError::Config(
                "CoW fork destination must be a private tenant domain",
            ));
        }
        let (src_k, src_v) = {
            let page = self.get_checked(src)?;
            if copy_tokens > page.valid_tokens || copy_tokens > page.page_tokens_cap {
                return Err(CoreError::InvalidLayout(
                    "CoW copy_tokens exceeds source valid_tokens or capacity",
                ));
            }
            let copy_elems = copy_tokens
                .checked_mul(self.kv_hidden_stride)
                .ok_or(CoreError::InvalidLayout("CoW copy element count overflow"))?;
            (
                page.k_data[..copy_elems].to_vec(),
                page.v_data[..copy_elems].to_vec(),
            )
        };
        let dst_handle = self.allocate_zeroed_handle(private_domain)?;
        if let Some(dst) = self.pages.get_mut(&dst_handle.id) {
            dst.k_data[..src_k.len()].copy_from_slice(&src_k);
            dst.v_data[..src_v.len()].copy_from_slice(&src_v);
            dst.valid_tokens = copy_tokens;
            dst.shareable = false;
        }
        Ok(dst_handle)
    }

    pub fn acquire_lease_checked(&mut self, handle: PageHandle) -> CoreResult<()> {
        let p = self.get_mut_checked(handle)?;
        p.active_leases = p
            .active_leases
            .checked_add(1)
            .ok_or(CoreError::ResourceExhausted("KV active_leases overflow"))?;
        Ok(())
    }

    pub fn release_lease_checked(&mut self, handle: PageHandle) -> CoreResult<usize> {
        let p = self.get_mut_checked(handle)?;
        if p.active_leases == 0 {
            return Err(CoreError::InvalidLayout(
                "release_lease_checked underflow: active_leases is already 0",
            ));
        }
        p.active_leases -= 1;
        Ok(p.active_leases)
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
        let gen_entry = self.generations.entry(page_id).or_insert(page.generation);
        *gen_entry = gen_entry.saturating_add(1);
        self.free_ids.push(page_id);
        Ok(())
    }

    /// Generation-checked free-and-zeroize rejecting stale handles, double frees, and pages with
    /// active leases (D13A).
    pub fn free_and_zeroize_checked(&mut self, handle: PageHandle) -> CoreResult<()> {
        let _ = self.get_checked(handle)?;
        self.free_and_zeroize(handle.id)
    }

    /// Truncates a tail page and permanently marks it non-shareable so it can never be downgraded
    /// into a public prefix cache entry (D13B).
    pub fn mark_private_tail_non_shareable(
        &mut self,
        handle: PageHandle,
        truncated_valid_tokens: usize,
    ) -> CoreResult<()> {
        let stride = self.kv_hidden_stride;
        let page = self.get_mut_checked(handle)?;
        if truncated_valid_tokens > page.page_tokens_cap {
            return Err(CoreError::InvalidLayout(
                "truncated_valid_tokens exceeds page_tokens_cap",
            ));
        }
        let zero_from = truncated_valid_tokens * stride;
        page.k_data[zero_from..].fill(0.0);
        page.v_data[zero_from..].fill(0.0);
        page.valid_tokens = truncated_valid_tokens;
        page.shareable = false;
        Ok(())
    }

    /// Pre-publication gate verifying generational identity, domain ownership, shareability,
    /// device completion event, and hybrid model checkpoint readiness (D13A/D13B).
    pub fn assert_publishable_prefix_page(
        &self,
        handle: PageHandle,
        expected_domain: IsolationDomainId,
        device_sync_complete: bool,
        checkpoint_ready: bool,
    ) -> CoreResult<()> {
        let page = self.get_checked(handle)?;
        if page.domain != expected_domain {
            return Err(CoreError::InvalidLayout(
                "KV page domain mismatch during prefix publication",
            ));
        }
        if !page.shareable {
            return Err(CoreError::InvalidLayout(
                "non-shareable private tail page cannot be published as shared prefix",
            ));
        }
        if !device_sync_complete {
            return Err(CoreError::InvalidLayout(
                "cannot publish KV page before device write completion event",
            ));
        }
        if !checkpoint_ready {
            return Err(CoreError::InvalidLayout(
                "cannot publish hybrid prefix page without matching recurrent checkpoint",
            ));
        }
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

/// Validates restored prefix length against the prompt length invariant: for any non-empty prompt,
/// restored prefix length MUST be `<= prompt_len - 1` so at least one token remains to produce
/// next-token logits (D13A/D13C).
pub fn checked_restore_prefix_len(prompt_len: usize, matched_len: usize) -> CoreResult<usize> {
    if prompt_len == 0 {
        return if matched_len == 0 {
            Ok(0)
        } else {
            Err(CoreError::InvalidLayout(
                "cannot restore non-zero prefix for an empty prompt",
            ))
        };
    }
    Ok(matched_len.min(prompt_len - 1))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod d13_tests {
    use super::*;
    use std::num::NonZeroU64;

    #[test]
    fn d13_generation_token_prevents_stale_handle_double_free_and_cross_domain_leak() {
        let mut arena = KvPageArena::new(2, 4, 2);
        let pub_dom = IsolationDomainId::authorized_public();
        let priv_dom = IsolationDomainId::private_tenant(NonZeroU64::new(7).unwrap());

        let h1 = arena.allocate_zeroed_handle(pub_dom).unwrap();
        {
            let p = arena.get_mut_checked(h1).unwrap();
            p.k_data.fill(3.5);
            p.v_data.fill(-2.25);
            p.valid_tokens = 3;
        }

        // Active lease blocks free
        assert!(arena.free_and_zeroize_checked(h1).is_err());
        assert_eq!(arena.release_lease_checked(h1).unwrap(), 0);
        // Underflow release rejected
        assert!(arena.release_lease_checked(h1).is_err());

        // Free and zeroize succeeds once leases == 0
        arena.free_and_zeroize_checked(h1).unwrap();
        // Double free rejected
        assert!(arena.free_and_zeroize_checked(h1).is_err());

        // Re-allocate same physical PageId into private tenant domain
        let h2 = arena.allocate_zeroed_handle(priv_dom).unwrap();
        assert_eq!(h2.id, h1.id);
        assert!(h2.generation > h1.generation);

        // Stale handle h1 MUST NOT access new page h2
        assert!(arena.get_checked(h1).is_err());
        assert!(arena.free_and_zeroize_checked(h1).is_err());

        // Reused page MUST be completely zeroed (no cross-domain leak)
        let p2 = arena.get_checked(h2).unwrap();
        assert!(p2.k_data.iter().all(|&x| x == 0.0));
        assert!(p2.v_data.iter().all(|&x| x == 0.0));
        assert!(!p2.shareable);
    }

    #[test]
    fn d13_cow_fork_private_tail_publish_gate_and_restore_len_invariant() {
        let mut arena = KvPageArena::new(3, 4, 2);
        let pub_dom = IsolationDomainId::authorized_public();
        let priv_dom = IsolationDomainId::private_tenant(NonZeroU64::new(99).unwrap());

        let src = arena.allocate_zeroed_handle(pub_dom).unwrap();
        {
            let p = arena.get_mut_checked(src).unwrap();
            for i in 0..6 {
                p.k_data[i] = (i + 1) as f32;
                p.v_data[i] = -((i + 1) as f32);
            }
            p.valid_tokens = 3;
        }

        // Publish gate enforces device sync and hybrid checkpoint readiness
        assert!(
            arena
                .assert_publishable_prefix_page(src, pub_dom, false, true)
                .is_err()
        );
        assert!(
            arena
                .assert_publishable_prefix_page(src, pub_dom, true, false)
                .is_err()
        );
        assert!(
            arena
                .assert_publishable_prefix_page(src, pub_dom, true, true)
                .is_ok()
        );

        // Out-of-bounds copy_tokens rejected
        assert!(arena.cow_fork_to_private_checked(src, 4, priv_dom).is_err());
        // Public destination rejected
        assert!(arena.cow_fork_to_private_checked(src, 2, pub_dom).is_err());

        // Valid CoW fork copies [0..2) and leaves tail zeroed & non-shareable
        let dst = arena.cow_fork_to_private_checked(src, 2, priv_dom).unwrap();
        let dp = arena.get_checked(dst).unwrap();
        assert_eq!(dp.valid_tokens, 2);
        assert_eq!(&dp.k_data[..4], &[1.0, 2.0, 3.0, 4.0]);
        assert!(dp.k_data[4..].iter().all(|&x| x == 0.0));
        assert!(!dp.shareable);
        // Private tail cannot be published as shared prefix
        assert!(
            arena
                .assert_publishable_prefix_page(dst, priv_dom, true, true)
                .is_err()
        );

        // Truncated public page becomes permanently non-shareable and tail zeroed
        arena.mark_private_tail_non_shareable(src, 1).unwrap();
        assert!(
            arena
                .assert_publishable_prefix_page(src, pub_dom, true, true)
                .is_err()
        );
        assert!(
            arena.get_checked(src).unwrap().k_data[2..]
                .iter()
                .all(|&x| x == 0.0)
        );

        // Restore prefix length invariant: <= prompt_len - 1 for non-empty prompts
        assert_eq!(checked_restore_prefix_len(5, 5).unwrap(), 4);
        assert_eq!(checked_restore_prefix_len(5, 2).unwrap(), 2);
        assert_eq!(checked_restore_prefix_len(0, 0).unwrap(), 0);
        assert!(checked_restore_prefix_len(0, 1).is_err());
    }
}
