//! `tensvode-kv-scheduler` — Coordinates KV arena allocation, radix prefix matching,
//! `PrivateTainted` gating, subtree-closure eviction into `DeferredMemoryPool`,
//! sparse layer scheduling with prefill tail warm-up tracking, and non-prefix RAG
//! selective recomputation planning.

pub mod blend_planner;

pub use blend_planner::{
    CacheBlendConfig, CacheBlendPlan, CacheBlendPlanner, RagChunkCacheStatus, RecomputeBlendChunk,
    ReusableBlendChunk,
};

use tensvode_backend_event::{EventTracker, TimelineId};
use tensvode_backend_memory::DeferredMemoryPool;
use tensvode_core_error::CoreResult;
use tensvode_core_types::{IsolationDomainId, PageId, TokenId};
use tensvode_kv_arena::KvPageArena;
pub use tensvode_kv_arena::{
    GlobalSparseKvPool, PrefillTailWarmupTracker, SlotState, SparseHistoryBlock, SparseLayerPlan,
    WarmupSummary,
};
use tensvode_kv_core::{CacheIsolationKey, PageShareEligibility, PublishedNodeRecord};
use tensvode_kv_eviction::evict_subtree_closure;
use tensvode_kv_index::ExactPrefixIndex;
use tensvode_kv_radix::{HybridRadixTree, NodeId, PrefixMatchOutcome};

#[derive(Debug)]
pub struct KvCacheScheduler {
    pub arena: KvPageArena,
    pub radix: HybridRadixTree,
    pub exact_index: ExactPrefixIndex,
    pub memory_pool: DeferredMemoryPool,
}

impl KvCacheScheduler {
    #[must_use]
    pub fn new(
        total_pages: usize,
        page_tokens_cap: usize,
        kv_hidden_stride: usize,
        has_recurrent: bool,
    ) -> Self {
        Self {
            arena: KvPageArena::new(total_pages, page_tokens_cap, kv_hidden_stride),
            radix: HybridRadixTree::new(page_tokens_cap, has_recurrent),
            exact_index: ExactPrefixIndex::new(),
            memory_pool: DeferredMemoryPool::new(),
        }
    }

    pub fn allocate_staging_page(&mut self, domain: IsolationDomainId) -> CoreResult<PageId> {
        self.arena.allocate_zeroed(domain)
    }

    pub fn match_prompt(
        &mut self,
        key: &CacheIsolationKey,
        prompt_tokens: &[TokenId],
        queue: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<PrefixMatchOutcome> {
        self.radix
            .match_prefix_for_prompt(key, prompt_tokens, queue, tracker)
    }

    pub fn publish_committed_page(
        &mut self,
        parent: Option<NodeId>,
        key: CacheIsolationKey,
        record: PublishedNodeRecord,
    ) -> CoreResult<Option<NodeId>> {
        if record.eligibility == PageShareEligibility::PrivateTainted {
            return Ok(None);
        }
        let pid = record.page_id;
        let toks = record.tokens.clone();
        let nid = self.radix.publish_node(parent, key.clone(), record)?;
        self.exact_index.insert(key, toks, pid);
        Ok(Some(nid))
    }

    pub fn evict_subtree(&mut self, root_node: NodeId) -> CoreResult<Vec<PageId>> {
        let arena_ref = &self.arena;
        let freed = evict_subtree_closure(&mut self.radix, root_node, |pid| {
            arena_ref.active_leases(pid)
        })?;
        for &pid in &freed {
            self.exact_index.remove_page(pid);
            self.arena.free_and_zeroize(pid)?;
        }
        Ok(freed)
    }
}

/// Coordinates global sparse KV slot planning, prefill tail warm-up tracking,
/// O(1) session history invalidation, and cross-domain zeroization enforcement.
#[derive(Debug)]
pub struct SparseLayerScheduleCoordinator {
    pool: GlobalSparseKvPool,
    warmup_tracker: PrefillTailWarmupTracker,
    prompt_len: usize,
}

impl SparseLayerScheduleCoordinator {
    /// Creates a new sparse layer schedule coordinator with default 4 KiB slots.
    pub fn new(
        total_slots: usize,
        max_inflight_layer_blocks: usize,
        pinned_budget: usize,
        prompt_len: usize,
    ) -> CoreResult<Self> {
        let pool = GlobalSparseKvPool::new(total_slots, max_inflight_layer_blocks, pinned_budget)?;
        Ok(Self {
            pool,
            warmup_tracker: PrefillTailWarmupTracker::with_default_cap(prompt_len),
            prompt_len,
        })
    }

    /// Creates a new sparse layer schedule coordinator with a custom physical slot byte size.
    pub fn with_slot_bytes(
        total_slots: usize,
        max_inflight_layer_blocks: usize,
        pinned_budget: usize,
        slot_bytes: usize,
        prompt_len: usize,
    ) -> CoreResult<Self> {
        let pool = GlobalSparseKvPool::with_slot_bytes(
            total_slots,
            max_inflight_layer_blocks,
            pinned_budget,
            slot_bytes,
        )?;
        Ok(Self {
            pool,
            warmup_tracker: PrefillTailWarmupTracker::with_default_cap(prompt_len),
            prompt_len,
        })
    }

    /// Records a historical sparse block selected by a prefill token at `token_pos` for `layer_idx`.
    ///
    /// Tokens outside the trailing prefill warm-up window are ignored by the underlying tracker.
    pub fn record_prefill_tail_block(
        &mut self,
        layer_idx: u16,
        mut block: SparseHistoryBlock,
        token_pos: usize,
    ) {
        block.layer_idx = layer_idx;
        self.warmup_tracker.record_token_blocks(token_pos, &[block]);
    }

    /// Drains all recorded prefill tail warm-up blocks, pre-populates the global sparse KV pool
    /// (capped at `max_blocks_per_layer` per layer), marks warmed slots resident, and returns
    /// the generated [`SparseLayerPlan`] batches.
    pub fn drain_prefill_warmup_plan(
        &mut self,
        max_blocks_per_layer: usize,
    ) -> Vec<SparseLayerPlan> {
        let all_lists = self.warmup_tracker.emit_all_warmup_lists();
        self.warmup_tracker = PrefillTailWarmupTracker::with_default_cap(self.prompt_len);

        let batch_cap = self.pool.max_inflight_layer_blocks();
        if max_blocks_per_layer == 0 || batch_cap == 0 {
            return Vec::new();
        }

        let mut plans = Vec::new();
        for (_layer_idx, mut blocks) in all_lists {
            blocks.truncate(max_blocks_per_layer);
            for chunk in blocks.chunks(batch_cap) {
                match self.pool.plan_sparse_layer(chunk) {
                    Ok(plan) => {
                        let slot_ids: Vec<usize> = plan
                            .block_table
                            .iter()
                            .map(|&(_, slot_id)| slot_id)
                            .collect();
                        let _ = self.pool.complete_layer_inflight(&slot_ids);
                        plans.push(plan);
                    }
                    Err(_) => break,
                }
            }
        }
        plans
    }

    /// Plans a decode layer's sparse block table via the global exact-LRU sparse KV pool.
    pub fn plan_decode_layer(
        &mut self,
        requested_blocks: &[SparseHistoryBlock],
    ) -> CoreResult<SparseLayerPlan> {
        self.pool.plan_sparse_layer(requested_blocks)
    }

    /// Marks all in-flight slots from a completed decode layer plan as resident.
    pub fn complete_decode_layer(&mut self, plan: &SparseLayerPlan) -> CoreResult<()> {
        let slot_ids: Vec<usize> = plan
            .block_table
            .iter()
            .map(|&(_, slot_id)| slot_id)
            .collect();
        self.pool.complete_layer_inflight(&slot_ids)
    }

    /// Performs O(1) logical invalidation of all cached sparse blocks belonging to `history_id`.
    pub fn invalidate_session_history(&mut self, history_id: u64) -> u64 {
        self.pool.invalidate_history(history_id)
    }

    /// Returns the total number of mandatory cross-domain physical slot zeroizations performed.
    #[must_use]
    pub const fn cross_domain_zeroize_count(&self) -> u64 {
        self.pool.cross_domain_zeroize_count()
    }

    /// Returns the current logical generation for `history_id`.
    #[must_use]
    pub fn current_history_generation(&self, history_id: u64) -> u64 {
        self.pool.current_generation(history_id)
    }

    /// Resets the prefill tail warm-up tracker for a new prompt length.
    pub fn reset_prefill_window(&mut self, prompt_len: usize) {
        self.prompt_len = prompt_len;
        self.warmup_tracker = PrefillTailWarmupTracker::with_default_cap(prompt_len);
    }

    /// Returns an immutable reference to the underlying [`GlobalSparseKvPool`].
    #[must_use]
    pub const fn pool(&self) -> &GlobalSparseKvPool {
        &self.pool
    }

    /// Returns a mutable reference to the underlying [`GlobalSparseKvPool`].
    pub fn pool_mut(&mut self) -> &mut GlobalSparseKvPool {
        &mut self.pool
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn private_domain(id: u64) -> IsolationDomainId {
        IsolationDomainId::try_private(id).unwrap()
    }

    fn make_block(
        domain: IsolationDomainId,
        history_id: u64,
        generation: u64,
        layer_idx: u16,
        block_idx: u32,
    ) -> SparseHistoryBlock {
        SparseHistoryBlock {
            domain,
            history_id,
            generation,
            layer_idx,
            block_idx,
        }
    }

    #[test]
    fn sparse_coordinator_enforces_multi_tenant_isolation_and_zeroization() {
        let dom_a = private_domain(101);
        let dom_b = private_domain(202);
        let mut coord = SparseLayerScheduleCoordinator::with_slot_bytes(4, 2, 0, 128, 64).unwrap();

        let batch_a1 = [make_block(dom_a, 1, 0, 0, 0), make_block(dom_a, 1, 0, 0, 1)];
        let plan_a1 = coord.plan_decode_layer(&batch_a1).unwrap();
        for &(_, slot_id) in &plan_a1.block_table {
            coord
                .pool_mut()
                .write_slot_payload(slot_id, &[0xCC; 128])
                .unwrap();
        }
        coord.complete_decode_layer(&plan_a1).unwrap();

        let batch_a2 = [make_block(dom_a, 1, 0, 0, 2), make_block(dom_a, 1, 0, 0, 3)];
        let plan_a2 = coord.plan_decode_layer(&batch_a2).unwrap();
        for &(_, slot_id) in &plan_a2.block_table {
            coord
                .pool_mut()
                .write_slot_payload(slot_id, &[0xDD; 128])
                .unwrap();
        }
        coord.complete_decode_layer(&plan_a2).unwrap();
        assert_eq!(coord.cross_domain_zeroize_count(), 0);

        // Tenant B requests the same history/layer/block indices: must never hit Tenant A,
        // and reclaiming Tenant A's physical slots must zeroize their payloads.
        let batch_b = [make_block(dom_b, 1, 0, 0, 0), make_block(dom_b, 1, 0, 0, 1)];
        let plan_b = coord.plan_decode_layer(&batch_b).unwrap();
        assert_eq!(plan_b.hit_count, 0);
        assert_eq!(plan_b.miss_count, 2);
        assert_eq!(plan_b.zeroized_reclaims, 2);
        assert_eq!(coord.cross_domain_zeroize_count(), 2);
        for &(_, slot_id) in &plan_b.block_table {
            let payload = coord.pool().slot_payload(slot_id).unwrap();
            assert!(
                payload.iter().all(|&byte| byte == 0),
                "reclaimed cross-domain slot must be zeroized"
            );
        }
        coord.complete_decode_layer(&plan_b).unwrap();
    }

    #[test]
    fn sparse_coordinator_prefill_warmup_plan_warms_decode_step1() {
        let dom = private_domain(303);
        let prompt_len = 1024;
        let mut coord =
            SparseLayerScheduleCoordinator::with_slot_bytes(16, 4, 0, 64, prompt_len).unwrap();

        // Out-of-window token (pos 100 < 1024 - 512) must be ignored.
        coord.record_prefill_tail_block(0, make_block(dom, 7, 0, 0, 99), 100);

        // In-window tokens select 6 blocks on layer 0 and 2 blocks on layer 1.
        for i in 0..6u32 {
            coord.record_prefill_tail_block(0, make_block(dom, 7, 0, 0, i), 900 + i as usize);
        }
        coord.record_prefill_tail_block(1, make_block(dom, 7, 0, 1, 10), 1020);
        coord.record_prefill_tail_block(1, make_block(dom, 7, 0, 1, 11), 1021);

        // Drain with max_blocks_per_layer = 4: layer 0 keeps the 4 most recent (blocks 5,4,3,2).
        let warmup_plans = coord.drain_prefill_warmup_plan(4);
        assert_eq!(warmup_plans.len(), 2);
        assert_eq!(warmup_plans[0].miss_count, 4);
        assert_eq!(warmup_plans[1].miss_count, 2);

        // Second drain without new recordings must be empty.
        assert!(coord.drain_prefill_warmup_plan(4).is_empty());

        // Decode Step-1 requesting the top-4 recent layer-0 blocks hits 100%.
        let decode_step1 = [
            make_block(dom, 7, 0, 0, 5),
            make_block(dom, 7, 0, 0, 4),
            make_block(dom, 7, 0, 0, 3),
            make_block(dom, 7, 0, 0, 2),
        ];
        let step1_plan = coord.plan_decode_layer(&decode_step1).unwrap();
        assert_eq!(step1_plan.hit_count, 4);
        assert_eq!(step1_plan.miss_count, 0);
        coord.complete_decode_layer(&step1_plan).unwrap();

        // Out-of-window block 99 was not warmed.
        assert!(
            coord
                .pool()
                .lookup_live_slot(&make_block(dom, 7, 0, 0, 99))
                .is_none()
        );
    }

    #[test]
    fn sparse_coordinator_o1_history_invalidation() {
        let dom = private_domain(404);
        let mut coord = SparseLayerScheduleCoordinator::with_slot_bytes(8, 4, 0, 64, 128).unwrap();

        let hist1: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom, 10, 0, 0, i)).collect();
        let p1 = coord.plan_decode_layer(&hist1).unwrap();
        coord.complete_decode_layer(&p1).unwrap();

        let hist2: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom, 20, 0, 0, i)).collect();
        let p2 = coord.plan_decode_layer(&hist2).unwrap();
        coord.complete_decode_layer(&p2).unwrap();

        // Invalidate history 20 in O(1); old-generation blocks immediately miss.
        let new_gen = coord.invalidate_session_history(20);
        assert_eq!(new_gen, 1);
        assert_eq!(coord.current_history_generation(20), 1);

        // Requesting new history 30 preferentially reclaims stale history 20 slots,
        // leaving colder live history 10 resident.
        let hist3: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom, 30, 0, 0, i)).collect();
        let p3 = coord.plan_decode_layer(&hist3).unwrap();
        assert_eq!(p3.miss_count, 4);
        coord.complete_decode_layer(&p3).unwrap();

        let p1_again = coord.plan_decode_layer(&hist1).unwrap();
        assert_eq!(p1_again.hit_count, 4);
        assert_eq!(p1_again.miss_count, 0);
        coord.complete_decode_layer(&p1_again).unwrap();
    }
}
