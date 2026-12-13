//! Global sparse KV slot pool with 256-slot descriptor chunk exact LRU,
//! three-phase sparse layer planner (`Resolve / Access / Emit`),
//! prefill tail warm-up tracking, and mandatory cross-domain zeroization.

use std::collections::{HashMap, HashSet, VecDeque};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;

/// Number of descriptor entries per LRU chunk.
pub const LRU_CHUNK_CAPACITY: usize = 256;

/// Default physical payload size per sparse KV slot (4 KiB).
pub const DEFAULT_SLOT_BYTES: usize = 4096;

/// Trailing prefill token window used for Decode Step-1 warm-up tracking.
pub const PREFILL_TAIL_WARMUP_WINDOW: usize = 512;

/// Default maximum number of warm-up blocks retained per layer.
pub const DEFAULT_WARMUP_MAX_BLOCKS_PER_LAYER: usize = 2_048;

/// Self-contained domain-safe identifier for a sparse historical KV block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SparseHistoryBlock {
    pub domain: IsolationDomainId,
    pub history_id: u64,
    pub generation: u64,
    pub layer_idx: u16,
    pub block_idx: u32,
}

/// Lifecycle state of a physical slot inside [`GlobalSparseKvPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    Free,
    Resident,
    InFlightRead,
    Pinned,
}

/// Result emitted by [`GlobalSparseKvPool::plan_sparse_layer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseLayerPlan {
    pub block_table: Vec<(SparseHistoryBlock, usize)>,
    pub miss_fetches: Vec<(SparseHistoryBlock, usize)>,
    pub hit_count: usize,
    pub miss_count: usize,
    pub zeroized_reclaims: usize,
}

/// Summary returned by [`PrefillTailWarmupTracker::prepopulate_pool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmupSummary {
    pub layers_warmed: usize,
    pub blocks_considered: usize,
    pub blocks_fetched: usize,
    pub blocks_already_resident: usize,
    pub zeroized_reclaims: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LruLocation {
    chunk_id: u64,
    entry_idx: usize,
}

#[derive(Debug)]
struct LruChunk {
    id: u64,
    entries: Vec<Option<usize>>,
    live_count: usize,
    head: usize,
}

impl LruChunk {
    fn new(id: u64) -> Self {
        Self {
            id,
            entries: Vec::with_capacity(LRU_CHUNK_CAPACITY),
            live_count: 0,
            head: 0,
        }
    }

    fn is_full(&self) -> bool {
        self.entries.len() >= LRU_CHUNK_CAPACITY
    }

    fn advance_head(&mut self) {
        while self.head < self.entries.len() && self.entries[self.head].is_none() {
            self.head += 1;
        }
    }
}

#[derive(Debug)]
struct PhysicalSparseSlot {
    payload: Vec<u8>,
    state: SlotState,
    inflight_refs: u32,
    owner: Option<SparseHistoryBlock>,
    last_domain: Option<IsolationDomainId>,
    lru_loc: Option<LruLocation>,
}

/// Global exact-LRU sparse KV pool backed by 256-slot cold-to-hot descriptor chunks.
///
/// Physical slots are shared across all layers and requests rather than statically
/// partitioned per layer. Reclaiming a slot across isolation domains (including
/// public-to-private or private-to-public transitions) always zeroizes the physical
/// slot buffer before reassignment.
#[derive(Debug)]
pub struct GlobalSparseKvPool {
    slot_bytes: usize,
    max_inflight_layer_blocks: usize,
    pinned_budget: usize,
    pinned_count: usize,
    slots: Vec<PhysicalSparseSlot>,
    free_slots: Vec<usize>,
    block_index: HashMap<SparseHistoryBlock, usize>,
    history_generations: HashMap<u64, u64>,
    has_potential_stale_slots: bool,
    chunks: VecDeque<LruChunk>,
    base_chunk_id: u64,
    total_lru_live: usize,
    total_lru_entries: usize,
    compaction_count: u64,
    cross_domain_zeroize_count: u64,
}

impl GlobalSparseKvPool {
    /// Creates a new global sparse KV pool with [`DEFAULT_SLOT_BYTES`] (4 KiB) per slot.
    ///
    /// Enforces the two-layer in-flight capacity guard:
    /// `total_slots >= 2 * max_inflight_layer_blocks + pinned_budget`.
    pub fn new(
        total_slots: usize,
        max_inflight_layer_blocks: usize,
        pinned_budget: usize,
    ) -> CoreResult<Self> {
        Self::with_slot_bytes(
            total_slots,
            max_inflight_layer_blocks,
            pinned_budget,
            DEFAULT_SLOT_BYTES,
        )
    }

    /// Creates a new global sparse KV pool with a custom physical byte size per slot.
    ///
    /// Enforces `total_slots >= 2 * max_inflight_layer_blocks + pinned_budget` and
    /// `slot_bytes > 0`.
    pub fn with_slot_bytes(
        total_slots: usize,
        max_inflight_layer_blocks: usize,
        pinned_budget: usize,
        slot_bytes: usize,
    ) -> CoreResult<Self> {
        if slot_bytes == 0 {
            return Err(CoreError::Config("sparse KV slot_bytes must be > 0"));
        }
        let min_required = max_inflight_layer_blocks
            .checked_mul(2)
            .and_then(|v| v.checked_add(pinned_budget))
            .ok_or(CoreError::Config(
                "sparse KV pool capacity calculation overflowed",
            ))?;
        if total_slots == 0 || total_slots < min_required {
            return Err(CoreError::Config(
                "total_slots must be >= 2 * max_inflight_layer_blocks + pinned_budget",
            ));
        }

        let mut slots = Vec::with_capacity(total_slots);
        let mut free_slots = Vec::with_capacity(total_slots);
        for slot_id in 0..total_slots {
            slots.push(PhysicalSparseSlot {
                payload: vec![0u8; slot_bytes],
                state: SlotState::Free,
                inflight_refs: 0,
                owner: None,
                last_domain: None,
                lru_loc: None,
            });
            free_slots.push(total_slots - 1 - slot_id);
        }

        Ok(Self {
            slot_bytes,
            max_inflight_layer_blocks,
            pinned_budget,
            pinned_count: 0,
            slots,
            free_slots,
            block_index: HashMap::with_capacity(total_slots),
            history_generations: HashMap::new(),
            has_potential_stale_slots: false,
            chunks: VecDeque::new(),
            base_chunk_id: 0,
            total_lru_live: 0,
            total_lru_entries: 0,
            compaction_count: 0,
            cross_domain_zeroize_count: 0,
        })
    }

    /// Total number of physical slots managed by this pool.
    #[must_use]
    pub fn total_slots(&self) -> usize {
        self.slots.len()
    }

    /// Payload size in bytes of each physical slot.
    #[must_use]
    pub const fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Maximum unique blocks allowed in a single planned sparse layer.
    #[must_use]
    pub const fn max_inflight_layer_blocks(&self) -> usize {
        self.max_inflight_layer_blocks
    }

    /// Maximum number of slots that may be pinned simultaneously.
    #[must_use]
    pub const fn pinned_budget(&self) -> usize {
        self.pinned_budget
    }

    /// Current number of pinned slots.
    #[must_use]
    pub const fn pinned_count(&self) -> usize {
        self.pinned_count
    }

    /// Number of currently unallocated free slots.
    #[must_use]
    pub fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    /// Total number of cross-domain physical slot zeroizations performed.
    #[must_use]
    pub const fn cross_domain_zeroize_count(&self) -> u64 {
        self.cross_domain_zeroize_count
    }

    /// Number of 256-slot LRU descriptor chunks currently allocated.
    #[must_use]
    pub fn lru_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Number of chunk compactions performed so far.
    #[must_use]
    pub const fn compaction_count(&self) -> u64 {
        self.compaction_count
    }

    /// Returns the current logical generation for `history_id` (defaults to `0`).
    #[must_use]
    pub fn current_generation(&self, history_id: u64) -> u64 {
        self.history_generations
            .get(&history_id)
            .copied()
            .unwrap_or(0)
    }

    /// Performs O(1) logical invalidation of all cached blocks belonging to `history_id`.
    ///
    /// Bumping the generation immediately causes any resident blocks from earlier
    /// generations of `history_id` to miss and marks them for preferential reclamation
    /// without scanning the pool.
    pub fn invalidate_history(&mut self, history_id: u64) -> u64 {
        let entry = self.history_generations.entry(history_id).or_insert(0);
        *entry = entry.saturating_add(1);
        self.has_potential_stale_slots = true;
        *entry
    }

    /// Looks up a live (non-stale) block in the pool without modifying LRU order.
    #[must_use]
    pub fn lookup_live_slot(&self, block: &SparseHistoryBlock) -> Option<usize> {
        if !self.is_block_current(block) {
            return None;
        }
        let &slot_id = self.block_index.get(block)?;
        let slot = self.slots.get(slot_id)?;
        if slot.owner == Some(*block) && slot.state != SlotState::Free {
            Some(slot_id)
        } else {
            None
        }
    }

    /// Returns the lifecycle state of `slot_id`.
    #[must_use]
    pub fn slot_state(&self, slot_id: usize) -> Option<SlotState> {
        self.slots.get(slot_id).map(|s| s.state)
    }

    /// Returns the current owner of `slot_id`, if any.
    #[must_use]
    pub fn slot_owner(&self, slot_id: usize) -> Option<SparseHistoryBlock> {
        self.slots.get(slot_id).and_then(|s| s.owner)
    }

    /// Returns an immutable view of a physical slot's payload bytes.
    #[must_use]
    pub fn slot_payload(&self, slot_id: usize) -> Option<&[u8]> {
        self.slots.get(slot_id).map(|s| s.payload.as_slice())
    }

    /// Returns a mutable view of a physical slot's payload bytes.
    #[must_use]
    pub fn slot_payload_mut(&mut self, slot_id: usize) -> Option<&mut [u8]> {
        self.slots
            .get_mut(slot_id)
            .map(|s| s.payload.as_mut_slice())
    }

    /// Writes `data` into the beginning of `slot_id`'s payload buffer.
    pub fn write_slot_payload(&mut self, slot_id: usize, data: &[u8]) -> CoreResult<()> {
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or(CoreError::InvalidLayout("sparse KV slot_id out of bounds"))?;
        if data.len() > slot.payload.len() {
            return Err(CoreError::InvalidLayout(
                "payload write exceeds sparse KV slot_bytes",
            ));
        }
        slot.payload[..data.len()].copy_from_slice(data);
        Ok(())
    }

    /// Pins a resident slot so it cannot be evicted, respecting `pinned_budget`.
    pub fn pin_slot(&mut self, slot_id: usize) -> CoreResult<()> {
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or(CoreError::InvalidLayout("pin_slot on invalid slot_id"))?;
        match slot.state {
            SlotState::Pinned => Ok(()),
            SlotState::Resident | SlotState::InFlightRead => {
                if self.pinned_count >= self.pinned_budget {
                    return Err(CoreError::ResourceExhausted(
                        "sparse KV pool pinned_budget exhausted",
                    ));
                }
                slot.state = SlotState::Pinned;
                slot.inflight_refs = 0;
                self.pinned_count += 1;
                Ok(())
            }
            SlotState::Free => Err(CoreError::InvalidLayout("cannot pin a free sparse KV slot")),
        }
    }

    /// Unpins a previously pinned slot, returning it to [`SlotState::Resident`].
    pub fn unpin_slot(&mut self, slot_id: usize) -> CoreResult<()> {
        let slot = self
            .slots
            .get_mut(slot_id)
            .ok_or(CoreError::InvalidLayout("unpin_slot on invalid slot_id"))?;
        if slot.state != SlotState::Pinned {
            return Err(CoreError::InvalidLayout("slot is not pinned"));
        }
        slot.state = SlotState::Resident;
        self.pinned_count = self.pinned_count.saturating_sub(1);
        Ok(())
    }

    /// Marks all in-flight slots from a completed sparse layer as [`SlotState::Resident`].
    pub fn complete_layer_inflight(&mut self, slot_ids: &[usize]) -> CoreResult<()> {
        for &slot_id in slot_ids {
            let slot = self.slots.get_mut(slot_id).ok_or(CoreError::InvalidLayout(
                "complete_layer_inflight on invalid slot_id",
            ))?;
            if slot.state == SlotState::InFlightRead {
                slot.inflight_refs = slot.inflight_refs.saturating_sub(1);
                if slot.inflight_refs == 0 {
                    slot.state = SlotState::Resident;
                }
            }
        }
        Ok(())
    }

    /// Returns the exact cold-to-hot order of all slots currently tracked in the LRU chunks.
    #[must_use]
    pub fn lru_order_cold_to_hot(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.total_lru_live);
        for chunk in &self.chunks {
            for &entry in &chunk.entries[chunk.head..] {
                if let Some(slot_id) = entry {
                    order.push(slot_id);
                }
            }
        }
        order
    }

    /// Executes the three-phase sparse layer planner (`Resolve -> Access -> Emit`).
    ///
    /// - **Resolve**: Deduplicates `requested_blocks` while preserving first-seen order.
    ///   Blocks from different `IsolationDomainId`s are never merged.
    /// - **Access**: Promotes hits to the hot end of the 256-slot chunk LRU and marks
    ///   them in-flight; claims free, stale, or coldest evictable slots for misses,
    ///   explicitly zeroizing physical payloads on any cross-domain transition.
    /// - **Emit**: Produces [`SparseLayerPlan`] with the resolved `block_table`,
    ///   `miss_fetches`, hit/miss counts, and `zeroized_reclaims`.
    pub fn plan_sparse_layer(
        &mut self,
        requested_blocks: &[SparseHistoryBlock],
    ) -> CoreResult<SparseLayerPlan> {
        // Resolve phase: deduplicate strictly by full SparseHistoryBlock (domain included).
        let mut seen = HashSet::with_capacity(requested_blocks.len());
        let mut unique_blocks = Vec::with_capacity(requested_blocks.len());
        for &block in requested_blocks {
            if seen.insert(block) {
                unique_blocks.push(block);
            }
        }

        if unique_blocks.len() > self.max_inflight_layer_blocks {
            return Err(CoreError::ResourceExhausted(
                "unique requested sparse blocks exceed max_inflight_layer_blocks",
            ));
        }

        // Pre-classify hits and misses so we can verify capacity before mutating state.
        let mut hit_indices = Vec::with_capacity(unique_blocks.len());
        let mut hit_slot_set = HashSet::new();
        let mut miss_indices = Vec::new();
        for (idx, block) in unique_blocks.iter().enumerate() {
            if let Some(slot_id) = self.lookup_live_slot(block) {
                hit_indices.push((idx, slot_id));
                hit_slot_set.insert(slot_id);
            } else {
                miss_indices.push(idx);
            }
        }

        if !miss_indices.is_empty() {
            let evictable_resident = self
                .slots
                .iter()
                .enumerate()
                .filter(|(id, s)| s.state == SlotState::Resident && !hit_slot_set.contains(id))
                .count();
            if self.free_slots.len() + evictable_resident < miss_indices.len() {
                return Err(CoreError::ResourceExhausted(
                    "insufficient evictable sparse KV slots for planned layer",
                ));
            }
        }

        // Access phase: first promote and pin in-flight all hits so misses cannot evict them.
        let mut resolved_slots = vec![0usize; unique_blocks.len()];
        for &(idx, slot_id) in &hit_indices {
            self.promote_hot(slot_id);
            if let Some(slot) = self.slots.get_mut(slot_id) {
                match slot.state {
                    SlotState::Resident => {
                        slot.state = SlotState::InFlightRead;
                        slot.inflight_refs = 1;
                    }
                    SlotState::InFlightRead => {
                        slot.inflight_refs = slot.inflight_refs.saturating_add(1);
                    }
                    SlotState::Pinned | SlotState::Free => {}
                }
            }
            resolved_slots[idx] = slot_id;
        }

        // Access phase: claim slots for misses (free -> stale -> coldest resident LRU).
        let mut miss_fetches = Vec::with_capacity(miss_indices.len());
        let mut zeroized_reclaims = 0usize;
        for &idx in &miss_indices {
            let block = unique_blocks[idx];
            let (slot_id, zeroized) = self.claim_slot_for_block(block)?;
            if zeroized {
                zeroized_reclaims += 1;
            }
            resolved_slots[idx] = slot_id;
            miss_fetches.push((block, slot_id));
        }

        self.maybe_compact_chunks();

        // Emit phase: build the resolved block table and metrics.
        let mut block_table = Vec::with_capacity(unique_blocks.len());
        for (block, slot_id) in unique_blocks.into_iter().zip(resolved_slots) {
            block_table.push((block, slot_id));
        }

        Ok(SparseLayerPlan {
            block_table,
            miss_fetches,
            hit_count: hit_indices.len(),
            miss_count: miss_indices.len(),
            zeroized_reclaims,
        })
    }

    #[inline]
    fn is_block_current(&self, block: &SparseHistoryBlock) -> bool {
        block.generation == self.current_generation(block.history_id)
    }

    #[inline]
    fn is_slot_stale(&self, slot: &PhysicalSparseSlot) -> bool {
        slot.owner
            .is_some_and(|owner| !self.is_block_current(&owner))
    }

    #[inline]
    const fn requires_cross_domain_zeroize(
        old_domain: IsolationDomainId,
        new_domain: IsolationDomainId,
    ) -> bool {
        old_domain.raw() != new_domain.raw() || old_domain.is_public() != new_domain.is_public()
    }

    fn claim_slot_for_block(&mut self, block: SparseHistoryBlock) -> CoreResult<(usize, bool)> {
        let slot_id = if let Some(free_id) = self.free_slots.pop() {
            free_id
        } else if let Some(stale_id) = self.find_stale_resident_slot() {
            self.remove_from_lru(stale_id);
            stale_id
        } else if let Some(cold_id) = self.find_coldest_resident_slot() {
            self.remove_from_lru(cold_id);
            cold_id
        } else {
            return Err(CoreError::ResourceExhausted(
                "no evictable sparse KV slot available",
            ));
        };

        // Detach previous owner mapping from the O(1) index if still pointing to this slot.
        if let Some(old_owner) = self.slots[slot_id].owner {
            if self.block_index.get(&old_owner) == Some(&slot_id) {
                self.block_index.remove(&old_owner);
            }
        }

        // Mandatory cross-domain security redline: zeroize payload on domain change.
        let mut zeroized = false;
        if let Some(old_domain) = self.slots[slot_id].last_domain {
            if Self::requires_cross_domain_zeroize(old_domain, block.domain) {
                self.slots[slot_id].payload.fill(0);
                self.cross_domain_zeroize_count += 1;
                zeroized = true;
            }
        }

        let slot = &mut self.slots[slot_id];
        slot.owner = Some(block);
        slot.last_domain = Some(block.domain);
        slot.state = SlotState::InFlightRead;
        slot.inflight_refs = 1;

        if self.is_block_current(&block) {
            self.block_index.insert(block, slot_id);
        }

        self.push_hot(slot_id);
        Ok((slot_id, zeroized))
    }

    fn find_stale_resident_slot(&mut self) -> Option<usize> {
        if !self.has_potential_stale_slots {
            return None;
        }
        let mut any_stale_remaining = false;
        for chunk in &self.chunks {
            for &entry in &chunk.entries[chunk.head..] {
                let Some(slot_id) = entry else {
                    continue;
                };
                let slot = &self.slots[slot_id];
                if self.is_slot_stale(slot) {
                    if slot.state == SlotState::Resident {
                        return Some(slot_id);
                    }
                    any_stale_remaining = true;
                }
            }
        }
        if !any_stale_remaining {
            self.has_potential_stale_slots = false;
        }
        None
    }

    fn find_coldest_resident_slot(&mut self) -> Option<usize> {
        for chunk in &mut self.chunks {
            chunk.advance_head();
            for &entry in &chunk.entries[chunk.head..] {
                let Some(slot_id) = entry else {
                    continue;
                };
                if self.slots[slot_id].state == SlotState::Resident {
                    return Some(slot_id);
                }
            }
        }
        None
    }

    fn push_hot(&mut self, slot_id: usize) {
        let need_new_chunk = self.chunks.back().is_none_or(LruChunk::is_full);
        if need_new_chunk {
            let next_id = self.base_chunk_id + self.chunks.len() as u64;
            self.chunks.push_back(LruChunk::new(next_id));
        }

        if let Some(back) = self.chunks.back_mut() {
            let entry_idx = back.entries.len();
            back.entries.push(Some(slot_id));
            back.live_count += 1;
            let chunk_id = back.id;
            self.slots[slot_id].lru_loc = Some(LruLocation {
                chunk_id,
                entry_idx,
            });
            self.total_lru_live += 1;
            self.total_lru_entries += 1;
        }
    }

    fn remove_from_lru(&mut self, slot_id: usize) {
        let Some(loc) = self.slots[slot_id].lru_loc.take() else {
            return;
        };
        if loc.chunk_id < self.base_chunk_id {
            return;
        }
        let deque_idx = (loc.chunk_id - self.base_chunk_id) as usize;
        if let Some(chunk) = self.chunks.get_mut(deque_idx) {
            if let Some(entry) = chunk.entries.get_mut(loc.entry_idx) {
                if entry.take().is_some() {
                    chunk.live_count = chunk.live_count.saturating_sub(1);
                    self.total_lru_live = self.total_lru_live.saturating_sub(1);
                    if loc.entry_idx == chunk.head {
                        chunk.advance_head();
                    }
                }
            }
        }

        while self.chunks.front().is_some_and(|c| c.live_count == 0) {
            if let Some(popped) = self.chunks.pop_front() {
                self.total_lru_entries =
                    self.total_lru_entries.saturating_sub(popped.entries.len());
                self.base_chunk_id = self.base_chunk_id.saturating_add(1);
            }
        }
    }

    fn promote_hot(&mut self, slot_id: usize) {
        self.remove_from_lru(slot_id);
        self.push_hot(slot_id);
    }

    fn maybe_compact_chunks(&mut self) {
        let tombstones = self.total_lru_entries.saturating_sub(self.total_lru_live);
        if self.chunks.len() > 2
            && self.total_lru_entries >= LRU_CHUNK_CAPACITY * 2
            && tombstones > self.total_lru_live
        {
            self.compact_chunks();
        }
    }

    /// Compacts all live descriptors into dense 256-slot chunks while preserving exact
    /// cold-to-hot LRU ordering.
    pub fn compact_chunks(&mut self) {
        let mut new_chunks: VecDeque<LruChunk> = VecDeque::new();
        let mut next_chunk_id: u64 = 0;
        let mut total_live = 0usize;

        for chunk in &self.chunks {
            for &entry in &chunk.entries[chunk.head..] {
                let Some(slot_id) = entry else {
                    continue;
                };
                if new_chunks.back().is_none_or(LruChunk::is_full) {
                    new_chunks.push_back(LruChunk::new(next_chunk_id));
                    next_chunk_id += 1;
                }
                if let Some(back) = new_chunks.back_mut() {
                    let entry_idx = back.entries.len();
                    back.entries.push(Some(slot_id));
                    back.live_count += 1;
                    self.slots[slot_id].lru_loc = Some(LruLocation {
                        chunk_id: back.id,
                        entry_idx,
                    });
                    total_live += 1;
                }
            }
        }

        self.chunks = new_chunks;
        self.base_chunk_id = 0;
        self.total_lru_live = total_live;
        self.total_lru_entries = total_live;
        self.compaction_count += 1;
    }
}

/// Tracks historical sparse blocks selected by the trailing `min(prompt_len, 512)`
/// prefill tokens per layer and emits a prioritized warm-up fetch list for Decode Step-1.
#[derive(Debug)]
pub struct PrefillTailWarmupTracker {
    prompt_len: usize,
    tail_start_pos: usize,
    max_blocks_per_layer: usize,
    per_layer: HashMap<u16, HashMap<SparseHistoryBlock, usize>>,
}

impl PrefillTailWarmupTracker {
    /// Creates a new tracker for a prompt of `prompt_len` tokens with a per-layer cap.
    #[must_use]
    pub fn new(prompt_len: usize, max_blocks_per_layer: usize) -> Self {
        Self {
            prompt_len,
            tail_start_pos: prompt_len.saturating_sub(PREFILL_TAIL_WARMUP_WINDOW),
            max_blocks_per_layer,
            per_layer: HashMap::new(),
        }
    }

    /// Creates a new tracker using [`DEFAULT_WARMUP_MAX_BLOCKS_PER_LAYER`] (2,048).
    #[must_use]
    pub fn with_default_cap(prompt_len: usize) -> Self {
        Self::new(prompt_len, DEFAULT_WARMUP_MAX_BLOCKS_PER_LAYER)
    }

    /// Inclusive start token index of the tracked prefill tail window.
    #[must_use]
    pub const fn tail_window_start(&self) -> usize {
        self.tail_start_pos
    }

    /// Number of trailing prefill tokens tracked (`min(prompt_len, 512)`).
    #[must_use]
    pub const fn tail_window_len(&self) -> usize {
        self.prompt_len.saturating_sub(self.tail_start_pos)
    }

    /// Maximum number of warm-up blocks emitted per layer.
    #[must_use]
    pub const fn max_blocks_per_layer(&self) -> usize {
        self.max_blocks_per_layer
    }

    /// Records the historical blocks selected by a prefill token at `token_pos`.
    ///
    /// Tokens outside `[tail_window_start(), prompt_len)` are ignored.
    pub fn record_token_blocks(
        &mut self,
        token_pos: usize,
        selected_blocks: &[SparseHistoryBlock],
    ) {
        if token_pos < self.tail_start_pos || token_pos >= self.prompt_len {
            return;
        }
        for &block in selected_blocks {
            let layer_map = self.per_layer.entry(block.layer_idx).or_default();
            layer_map
                .entry(block)
                .and_modify(|max_pos| {
                    if token_pos > *max_pos {
                        *max_pos = token_pos;
                    }
                })
                .or_insert(token_pos);
        }
    }

    /// Emits the prioritized warm-up fetch list for `layer_idx`, ordered by highest
    /// observed prefill token position descending and capped at `max_blocks_per_layer`.
    #[must_use]
    pub fn emit_warmup_list_for_layer(&self, layer_idx: u16) -> Vec<SparseHistoryBlock> {
        let Some(layer_map) = self.per_layer.get(&layer_idx) else {
            return Vec::new();
        };
        let mut items: Vec<(SparseHistoryBlock, usize)> =
            layer_map.iter().map(|(&b, &pos)| (b, pos)).collect();
        items.sort_unstable_by(|(b1, p1), (b2, p2)| p2.cmp(p1).then_with(|| b1.cmp(b2)));
        items.truncate(self.max_blocks_per_layer);
        items.into_iter().map(|(b, _)| b).collect()
    }

    /// Emits prioritized warm-up fetch lists for all tracked layers in ascending layer order.
    #[must_use]
    pub fn emit_all_warmup_lists(&self) -> Vec<(u16, Vec<SparseHistoryBlock>)> {
        let mut layers: Vec<u16> = self.per_layer.keys().copied().collect();
        layers.sort_unstable();
        layers
            .into_iter()
            .map(|layer_idx| (layer_idx, self.emit_warmup_list_for_layer(layer_idx)))
            .collect()
    }

    /// Pre-populates `pool` with the tracked warm-up blocks prior to Decode Step-1.
    ///
    /// Batches each layer's warm-up list into chunks of `pool.max_inflight_layer_blocks()`
    /// and marks warmed slots as [`SlotState::Resident`].
    pub fn prepopulate_pool(&self, pool: &mut GlobalSparseKvPool) -> CoreResult<WarmupSummary> {
        let batch_cap = pool.max_inflight_layer_blocks();
        if batch_cap == 0 {
            return Err(CoreError::Config(
                "cannot prepopulate pool with max_inflight_layer_blocks == 0",
            ));
        }

        let mut summary = WarmupSummary::default();
        for (_layer_idx, blocks) in self.emit_all_warmup_lists() {
            if blocks.is_empty() {
                continue;
            }
            summary.layers_warmed += 1;
            summary.blocks_considered += blocks.len();
            for chunk in blocks.chunks(batch_cap) {
                let plan = pool.plan_sparse_layer(chunk)?;
                summary.blocks_fetched += plan.miss_count;
                summary.blocks_already_resident += plan.hit_count;
                summary.zeroized_reclaims += plan.zeroized_reclaims;
                let slot_ids: Vec<usize> = plan.block_table.iter().map(|&(_, id)| id).collect();
                pool.complete_layer_inflight(&slot_ids)?;
            }
        }
        Ok(summary)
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
    fn exact_lru_across_chunk_boundary_with_compaction() {
        let dom = private_domain(10);
        // 320 slots crosses the 256-slot descriptor chunk boundary.
        let mut pool = GlobalSparseKvPool::with_slot_bytes(320, 64, 0, 64).unwrap();

        // Populate 320 unique blocks in batches of 64.
        let mut all_blocks = Vec::with_capacity(320);
        for i in 0..320u32 {
            all_blocks.push(make_block(dom, 1, 0, 0, i));
        }
        for chunk in all_blocks.chunks(64) {
            let plan = pool.plan_sparse_layer(chunk).unwrap();
            assert_eq!(plan.hit_count, 0);
            assert_eq!(plan.miss_count, 64);
            let slots: Vec<usize> = plan.block_table.iter().map(|&(_, s)| s).collect();
            pool.complete_layer_inflight(&slots).unwrap();
        }
        assert_eq!(pool.free_slot_count(), 0);
        assert_eq!(pool.lru_chunk_count(), 2);

        // Promote the coldest 10 blocks (0..10) multiple times to create tombstones and
        // trigger chunk compaction while keeping exact LRU order.
        for _round in 0..40 {
            let batch: Vec<SparseHistoryBlock> =
                (0..10u32).map(|i| make_block(dom, 1, 0, 0, i)).collect();
            let plan = pool.plan_sparse_layer(&batch).unwrap();
            assert_eq!(plan.hit_count, 10);
            assert_eq!(plan.miss_count, 0);
            let slots: Vec<usize> = plan.block_table.iter().map(|&(_, s)| s).collect();
            pool.complete_layer_inflight(&slots).unwrap();
        }
        assert!(
            pool.compaction_count() >= 1,
            "expected at least one 256-slot chunk compaction"
        );

        // Now blocks 10..15 must be the coldest 5 blocks, while 0..10 are at the hot end.
        let fresh: Vec<SparseHistoryBlock> = (1000..1005u32)
            .map(|i| make_block(dom, 1, 0, 0, i))
            .collect();
        let plan = pool.plan_sparse_layer(&fresh).unwrap();
        assert_eq!(plan.miss_count, 5);
        let slots: Vec<usize> = plan.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&slots).unwrap();

        // Blocks 10..15 should have been evicted.
        for i in 10..15u32 {
            assert!(
                pool.lookup_live_slot(&make_block(dom, 1, 0, 0, i))
                    .is_none(),
                "expected block {i} to be evicted as coldest"
            );
        }
        // Promoted blocks 0..10 and block 15 must still be resident.
        for i in 0..10u32 {
            assert!(
                pool.lookup_live_slot(&make_block(dom, 1, 0, 0, i))
                    .is_some(),
                "expected promoted block {i} to remain resident"
            );
        }
        assert!(
            pool.lookup_live_slot(&make_block(dom, 1, 0, 0, 15))
                .is_some()
        );
    }

    #[test]
    fn o1_invalidate_history_misses_and_reclaims_stale_preferentially() {
        let dom = private_domain(77);
        let mut pool = GlobalSparseKvPool::with_slot_bytes(8, 4, 0, 64).unwrap();

        // Fill slots 0..4 with history 1 (colder), slots 4..8 with history 2 (hotter).
        let hist1: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom, 1, 0, 0, i)).collect();
        let p1 = pool.plan_sparse_layer(&hist1).unwrap();
        let s1: Vec<usize> = p1.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s1).unwrap();

        let hist2: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom, 2, 0, 0, i)).collect();
        let p2 = pool.plan_sparse_layer(&hist2).unwrap();
        let s2: Vec<usize> = p2.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s2).unwrap();

        // Invalidate history 2 (which is at the HOT end of the LRU).
        let new_gen = pool.invalidate_history(2);
        assert_eq!(new_gen, 1);

        // All old generation-0 blocks of history 2 immediately miss.
        for b in &hist2 {
            assert!(pool.lookup_live_slot(b).is_none());
        }

        // Request 4 brand-new blocks of history 3: they MUST preferentially reclaim the
        // stale history 2 slots instead of evicting the colder live history 1 slots!
        let hist3: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom, 3, 0, 0, i)).collect();
        let p3 = pool.plan_sparse_layer(&hist3).unwrap();
        assert_eq!(p3.hit_count, 0);
        assert_eq!(p3.miss_count, 4);
        let s3: Vec<usize> = p3.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s3).unwrap();

        // Every live block of history 1 must still be resident and hit.
        for b in &hist1 {
            assert!(
                pool.lookup_live_slot(b).is_some(),
                "live colder history 1 block should not be evicted while stale blocks exist"
            );
        }
    }

    #[test]
    fn cross_domain_slot_reuse_zeroizes_payload_and_counts() {
        let dom_100 = private_domain(100);
        let dom_200 = private_domain(200);
        let dom_pub = IsolationDomainId::authorized_public();

        let mut pool = GlobalSparseKvPool::with_slot_bytes(4, 2, 0, 128).unwrap();

        // Populate all 4 slots with domain 100 and fill payloads with sensitive non-zero bytes.
        let d100_a = [
            make_block(dom_100, 1, 0, 0, 0),
            make_block(dom_100, 1, 0, 0, 1),
        ];
        let p1 = pool.plan_sparse_layer(&d100_a).unwrap();
        for &(_, slot_id) in &p1.block_table {
            pool.write_slot_payload(slot_id, &[0xAB; 128]).unwrap();
        }
        let s1: Vec<usize> = p1.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s1).unwrap();

        let d100_b = [
            make_block(dom_100, 1, 0, 0, 2),
            make_block(dom_100, 1, 0, 0, 3),
        ];
        let p2 = pool.plan_sparse_layer(&d100_b).unwrap();
        for &(_, slot_id) in &p2.block_table {
            pool.write_slot_payload(slot_id, &[0xCD; 128]).unwrap();
        }
        let s2: Vec<usize> = p2.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s2).unwrap();
        assert_eq!(pool.cross_domain_zeroize_count(), 0);

        // Reclaim 2 slots for domain 200 -> MUST zeroize both slots and increment counter.
        let d200 = [
            make_block(dom_200, 2, 0, 0, 0),
            make_block(dom_200, 2, 0, 0, 1),
        ];
        let p3 = pool.plan_sparse_layer(&d200).unwrap();
        assert_eq!(p3.zeroized_reclaims, 2);
        assert_eq!(pool.cross_domain_zeroize_count(), 2);
        for &(_, slot_id) in &p3.block_table {
            let buf = pool.slot_payload(slot_id).unwrap();
            assert!(
                buf.iter().all(|&b| b == 0),
                "reclaimed cross-domain slot must be completely zeroized"
            );
            pool.write_slot_payload(slot_id, &[0xEF; 128]).unwrap();
        }
        let s3: Vec<usize> = p3.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s3).unwrap();

        // Public -> private and private -> public transitions must also zeroize.
        let dpub = [
            make_block(dom_pub, 3, 0, 0, 0),
            make_block(dom_pub, 3, 0, 0, 1),
        ];
        let p4 = pool.plan_sparse_layer(&dpub).unwrap();
        assert_eq!(p4.zeroized_reclaims, 2);
        assert_eq!(pool.cross_domain_zeroize_count(), 4);
        for &(_, slot_id) in &p4.block_table {
            assert!(pool.slot_payload(slot_id).unwrap().iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn sparse_planner_deduplicates_and_enforces_two_layer_guard() {
        // Under-provisioned pool must be rejected by the 2-layer in-flight capacity guard.
        let err = GlobalSparseKvPool::new(15, 8, 0).unwrap_err();
        assert!(matches!(err, CoreError::Config(_)));
        let err_pinned = GlobalSparseKvPool::new(19, 8, 4).unwrap_err();
        assert!(matches!(err_pinned, CoreError::Config(_)));

        // Valid pool: 2 * 4 + 2 = 10 slots.
        let mut pool = GlobalSparseKvPool::with_slot_bytes(10, 4, 2, 64).unwrap();
        let dom_a = private_domain(1);
        let dom_b = private_domain(2);

        // Speculative tokens request duplicates within dom_a plus an identical block_idx
        // in dom_b (which MUST NOT be merged across private domains).
        let b_a0 = make_block(dom_a, 10, 0, 0, 0);
        let b_a1 = make_block(dom_a, 10, 0, 0, 1);
        let b_b0 = make_block(dom_b, 10, 0, 0, 0);

        let requested = [b_a0, b_a1, b_a0, b_a1, b_b0, b_b0];
        let plan = pool.plan_sparse_layer(&requested).unwrap();
        assert_eq!(plan.block_table.len(), 3);
        assert_eq!(plan.miss_fetches.len(), 3);
        assert_eq!(plan.hit_count, 0);
        assert_eq!(plan.miss_count, 3);

        // Verify dom_a and dom_b received distinct physical slots.
        let slot_a0 = plan.block_table[0].1;
        let slot_b0 = plan.block_table[2].1;
        assert_ne!(slot_a0, slot_b0);

        // Exceeding max_inflight_layer_blocks (4) after deduplication must fail cleanly.
        let too_many: Vec<SparseHistoryBlock> =
            (0..5u32).map(|i| make_block(dom_a, 10, 0, 1, i)).collect();
        let over_err = pool.plan_sparse_layer(&too_many).unwrap_err();
        assert!(matches!(over_err, CoreError::ResourceExhausted(_)));

        // Second overlapping in-flight layer (4 blocks) succeeds because of 2-layer guard.
        let layer1: Vec<SparseHistoryBlock> =
            (0..4u32).map(|i| make_block(dom_a, 10, 0, 1, i)).collect();
        let plan1 = pool.plan_sparse_layer(&layer1).unwrap();
        assert_eq!(plan1.miss_count, 4);

        // Complete both layers so all slots return to Resident.
        let s0: Vec<usize> = plan.block_table.iter().map(|&(_, s)| s).collect();
        let s1: Vec<usize> = plan1.block_table.iter().map(|&(_, s)| s).collect();
        pool.complete_layer_inflight(&s0).unwrap();
        pool.complete_layer_inflight(&s1).unwrap();
    }

    #[test]
    fn prefill_tail_warmup_tracks_last_512_tokens_and_boosts_decode_step_1_hits() {
        let dom = private_domain(55);
        let prompt_len = 1_200usize;
        let mut tracker = PrefillTailWarmupTracker::new(prompt_len, 2_048);
        assert_eq!(tracker.tail_window_len(), 512);
        assert_eq!(tracker.tail_window_start(), 688);

        // Early prefill tokens (pos < 688) select blocks 0..100 -> must be ignored.
        for pos in 0..688usize {
            let blk = make_block(dom, 9, 0, 0, (pos % 100) as u32);
            tracker.record_token_blocks(pos, &[blk]);
        }
        assert!(tracker.emit_warmup_list_for_layer(0).is_empty());

        // Trailing 512 prefill tokens (pos 688..1200) select blocks 500..532.
        for pos in 688..1_200usize {
            let blk = make_block(dom, 9, 0, 0, 500 + ((pos - 688) % 32) as u32);
            tracker.record_token_blocks(pos, &[blk]);
        }

        let warmup_list = tracker.emit_warmup_list_for_layer(0);
        assert_eq!(warmup_list.len(), 32);
        // None of the early prefill blocks (0..100) should appear.
        assert!(warmup_list.iter().all(|b| b.block_idx >= 500));

        // Compare Decode Step-1 hit rate without warm-up vs. with warm-up.
        let decode_step1_blocks: Vec<SparseHistoryBlock> = (500..532u32)
            .map(|idx| make_block(dom, 9, 0, 0, idx))
            .collect();

        let mut cold_pool = GlobalSparseKvPool::with_slot_bytes(128, 32, 0, 64).unwrap();
        let cold_plan = cold_pool.plan_sparse_layer(&decode_step1_blocks).unwrap();
        assert_eq!(cold_plan.hit_count, 0);
        assert_eq!(cold_plan.miss_count, 32);

        let mut warm_pool = GlobalSparseKvPool::with_slot_bytes(128, 32, 0, 64).unwrap();
        let summary = tracker.prepopulate_pool(&mut warm_pool).unwrap();
        assert_eq!(summary.layers_warmed, 1);
        assert_eq!(summary.blocks_fetched, 32);

        let warm_plan = warm_pool.plan_sparse_layer(&decode_step1_blocks).unwrap();
        assert_eq!(warm_plan.hit_count, 32);
        assert_eq!(warm_plan.miss_count, 0);
    }
}
