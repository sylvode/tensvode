//! `tensvode-cuda-planner` — Selects optimal eager stream or bucketed `CapturedGraphInstance`
//! replay path (`batch in {1, 2, 4, 8, 16, 32}`) by SM generation, shape bucket, and graph lease health.

use std::collections::{BTreeMap, VecDeque};
use tensvode_core_error::CoreResult;
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_core_types::AllocationId;
use tensvode_cuda_device::CudaDeviceProfile;
use tensvode_cuda_graph::{CapturedGraphInstance, CompletionSet, GraphState};
use tensvode_cuda_kernels::{CudaPipelineStrategy, select_pipeline_strategy};

#[derive(Debug)]
pub struct CudaExecutionPlan {
    pub bucket_batch_size: usize,
    pub strategy: CudaPipelineStrategy,
    pub captured_graph: CapturedGraphInstance,
}

#[must_use]
pub fn plan_decode_bucket(
    profile: &CudaDeviceProfile,
    active_batch: usize,
    pinned_buffers: Vec<AllocationId>,
) -> CudaExecutionPlan {
    let bucket = active_batch.max(1).next_power_of_two().clamp(1, 32);
    CudaExecutionPlan {
        bucket_batch_size: bucket,
        strategy: select_pipeline_strategy(profile),
        captured_graph: CapturedGraphInstance::new(profile.descriptor.id, pinned_buffers),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaDispatchRoute {
    ReplayCapturedGraph { bucket_batch: usize },
    EagerComputeStream { reason: &'static str },
}

/// Manages captured CUDA Graph instances keyed by power-of-two decode batch bucket `{1, 2, 4, 8, 16, 32}`
/// and automatically routes ragged prefill or invalidated buckets to eager stream execution.
#[derive(Debug)]
pub struct CudaBucketGraphPlanner {
    strategy: CudaPipelineStrategy,
    max_graph_batch: usize,
    buckets: BTreeMap<usize, CapturedGraphInstance>,
}

impl CudaBucketGraphPlanner {
    #[must_use]
    pub fn new(profile: &CudaDeviceProfile, max_graph_batch: usize) -> Self {
        Self {
            strategy: select_pipeline_strategy(profile),
            max_graph_batch: max_graph_batch.clamp(1, 64),
            buckets: BTreeMap::new(),
        }
    }

    #[must_use]
    pub const fn pipeline_strategy(&self) -> CudaPipelineStrategy {
        self.strategy
    }

    pub fn register_captured_bucket(
        &mut self,
        profile: &CudaDeviceProfile,
        bucket_batch: usize,
        pinned_allocations: Vec<AllocationId>,
    ) {
        let b = bucket_batch.max(1).next_power_of_two();
        self.buckets.insert(
            b,
            CapturedGraphInstance::new(profile.descriptor.id, pinned_allocations),
        );
    }

    pub fn invalidate_all_buckets(&self) {
        for g in self.buckets.values() {
            let _ = g.try_invalidate_and_drain();
        }
    }

    #[must_use]
    pub fn select_route(
        &self,
        ragged: &RaggedBatchDesc,
        is_decode_only: bool,
    ) -> CudaDispatchRoute {
        if !is_decode_only || ragged.max_seqlen_in_batch > 1 {
            return CudaDispatchRoute::EagerComputeStream {
                reason: "variable-length prefill or multi-token step executes on eager compute stream",
            };
        }
        let bsz = ragged.batch_size();
        if bsz == 0 || bsz > self.max_graph_batch {
            return CudaDispatchRoute::EagerComputeStream {
                reason: "batch size exceeds captured CUDA Graph bucket ceiling",
            };
        }
        let bucket = bsz.next_power_of_two();
        match self.buckets.get(&bucket) {
            Some(graph) if graph.state() == GraphState::Open => {
                CudaDispatchRoute::ReplayCapturedGraph {
                    bucket_batch: bucket,
                }
            }
            Some(_) => CudaDispatchRoute::EagerComputeStream {
                reason: "target bucket graph is Draining/Invalidated; safe fallback to eager stream",
            },
            None => CudaDispatchRoute::EagerComputeStream {
                reason: "bucket not yet captured",
            },
        }
    }

    #[must_use]
    pub fn bucket_graph(&self, bucket_batch: usize) -> Option<&CapturedGraphInstance> {
        self.buckets.get(&bucket_batch)
    }
}

/// Multi-dimensional CUDA Graph compatibility key (`Audit Section 4.4` / `T12`).
///
/// Captures only shape/topology/kernel-selection variables that alter the static graph;
/// dynamic positions and KV addresses flow through fixed-address parameter buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CudaGraphCacheKey {
    pub batch_bucket: usize,
    pub prev_slot_mask: u64,
    pub active_slot_mask: u64,
    pub max_kv_span_bucket: usize,
    pub mla_chunk_blocks: u16,
    pub quant_profile_tag: u16,
}

impl CudaGraphCacheKey {
    #[must_use]
    pub fn bucketize(
        batch_size: usize,
        prev_slot_mask: u64,
        active_slot_mask: u64,
        max_kv_span: usize,
        mla_chunk_blocks: u16,
        quant_profile_tag: u16,
    ) -> Self {
        let batch_bucket = batch_size.max(1).next_power_of_two().clamp(1, 64);
        let max_kv_span_bucket = max_kv_span.max(64).next_power_of_two();
        Self {
            batch_bucket,
            prev_slot_mask,
            active_slot_mask,
            max_kv_span_bucket,
            mla_chunk_blocks,
            quant_profile_tag,
        }
    }
}

/// Telemetry counters for `BoundedCudaGraphCache`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaGraphCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub captures: u64,
    pub evictions: u64,
    pub eager_fallbacks: u64,
    pub draining_retired: usize,
    pub active_entries: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiKeyGraphRoute {
    ReplayGraph(CudaGraphCacheKey),
    EagerFallback { reason: &'static str },
}

/// Bounded LRU CUDA Graph cache with safe in-flight launch draining on eviction and
/// deterministic `force_disable` (`TV_CUDA_GRAPH_DISABLE=1`) eager-parity override (`T12`).
#[derive(Debug)]
pub struct BoundedCudaGraphCache {
    max_entries: usize,
    force_disable: bool,
    entries: BTreeMap<CudaGraphCacheKey, CapturedGraphInstance>,
    lru_order: VecDeque<CudaGraphCacheKey>,
    draining_retired: Vec<CapturedGraphInstance>,
    stats: CudaGraphCacheStats,
}

impl BoundedCudaGraphCache {
    #[must_use]
    pub fn new(max_entries: usize, force_disable: bool) -> Self {
        let env_disable = std::env::var("TV_CUDA_GRAPH_DISABLE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        Self {
            max_entries: max_entries.max(1),
            force_disable: force_disable || env_disable,
            entries: BTreeMap::new(),
            lru_order: VecDeque::new(),
            draining_retired: Vec::new(),
            stats: CudaGraphCacheStats::default(),
        }
    }

    pub fn set_force_disable(&mut self, disable: bool) {
        self.force_disable = disable;
    }

    fn touch_lru(&mut self, key: CudaGraphCacheKey) {
        self.lru_order.retain(|k| *k != key);
        self.lru_order.push_back(key);
    }

    /// Selects replay vs eager fallback for `key` without destroying any in-flight graph.
    pub fn lookup_or_route(&mut self, key: CudaGraphCacheKey) -> MultiKeyGraphRoute {
        if self.force_disable {
            self.stats.eager_fallbacks += 1;
            return MultiKeyGraphRoute::EagerFallback {
                reason: "graph replay disabled by force_disable / TV_CUDA_GRAPH_DISABLE",
            };
        }
        if let Some(graph) = self.entries.get(&key) {
            if graph.state() == GraphState::Open {
                self.touch_lru(key);
                self.stats.hits += 1;
                return MultiKeyGraphRoute::ReplayGraph(key);
            }
            self.stats.eager_fallbacks += 1;
            return MultiKeyGraphRoute::EagerFallback {
                reason: "cached graph is Draining/Invalidated",
            };
        }
        self.stats.misses += 1;
        self.stats.eager_fallbacks += 1;
        MultiKeyGraphRoute::EagerFallback {
            reason: "graph key not captured yet",
        }
    }

    /// Inserts a newly captured graph, safely evicting the least-recently-used entry if at capacity.
    ///
    /// Evicted graphs with active in-flight launch permits are NEVER destroyed early: they move
    /// into `draining_retired` (`GraphState::Draining`) until `poll_reclaim_retired()` confirms
    /// all in-flight tickets have completed (`Audit Section 4.4` / `T12`).
    pub fn insert_captured(
        &mut self,
        key: CudaGraphCacheKey,
        graph: CapturedGraphInstance,
    ) -> CoreResult<Vec<(Vec<AllocationId>, CompletionSet)>> {
        let mut reclaimed = self.poll_reclaim_retired()?;
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            if let Some(evict_key) = self.lru_order.pop_front() {
                if let Some(old_graph) = self.entries.remove(&evict_key) {
                    self.stats.evictions += 1;
                    match old_graph.try_invalidate_and_drain()? {
                        Some(done) => reclaimed.push(done),
                        None => self.draining_retired.push(old_graph),
                    }
                }
            }
        }
        if let Some(replaced) = self.entries.insert(key, graph) {
            match replaced.try_invalidate_and_drain()? {
                Some(done) => reclaimed.push(done),
                None => self.draining_retired.push(replaced),
            }
        }
        self.touch_lru(key);
        self.stats.captures += 1;
        Ok(reclaimed)
    }

    /// Attempts to finalize and reclaim all graphs waiting in `draining_retired`.
    pub fn poll_reclaim_retired(&mut self) -> CoreResult<Vec<(Vec<AllocationId>, CompletionSet)>> {
        let mut reclaimed = Vec::new();
        let mut still_draining = Vec::new();
        for g in self.draining_retired.drain(..) {
            match g.try_invalidate_and_drain()? {
                Some(done) => reclaimed.push(done),
                None => still_draining.push(g),
            }
        }
        self.draining_retired = still_draining;
        Ok(reclaimed)
    }

    #[must_use]
    pub fn get(&self, key: &CudaGraphCacheKey) -> Option<&CapturedGraphInstance> {
        self.entries.get(key)
    }

    #[must_use]
    pub fn stats(&self) -> CudaGraphCacheStats {
        CudaGraphCacheStats {
            draining_retired: self.draining_retired.len(),
            active_entries: self.entries.len(),
            ..self.stats
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::DeviceId;
    use tensvode_cuda_device::SmVersion;

    #[test]
    fn routes_decode_to_open_graph_bucket_and_falls_back_on_prefill_or_invalidation() {
        let prof = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 40);
        let mut planner = CudaBucketGraphPlanner::new(&prof, 16);
        planner.register_captured_bucket(&prof, 4, vec![AllocationId(100)]);

        let decode3 = RaggedBatchDesc::from_seqlens(&[1, 1, 1]).unwrap();
        assert_eq!(
            planner.select_route(&decode3, true),
            CudaDispatchRoute::ReplayCapturedGraph { bucket_batch: 4 }
        );

        let prefill = RaggedBatchDesc::from_seqlens(&[12, 8]).unwrap();
        assert!(matches!(
            planner.select_route(&prefill, false),
            CudaDispatchRoute::EagerComputeStream { .. }
        ));

        planner.invalidate_all_buckets();
        assert!(matches!(
            planner.select_route(&decode3, true),
            CudaDispatchRoute::EagerComputeStream { .. }
        ));
    }

    #[test]
    fn t12_multidimensional_graph_cache_isolates_shapes_and_drains_in_flight_evictions() {
        use tensvode_cuda_graph::{TicketIssuer, TimelineId};

        let dev = DeviceId(0);
        let tl = TimelineId {
            device: dev,
            generation: 1,
            queue: 0,
        };
        let mut issuer = TicketIssuer::new(tl);
        let mut cache = BoundedCudaGraphCache::new(2, false);

        // Same batch_bucket=4, different KV span / MLA chunk config -> distinct cache keys!
        let k1 = CudaGraphCacheKey::bucketize(4, 0b1111, 0b1111, 512, 4, 1);
        let k2 = CudaGraphCacheKey::bucketize(4, 0b1111, 0b1111, 4096, 8, 1);
        let k3 = CudaGraphCacheKey::bucketize(4, 0b0011, 0b1111, 4096, 8, 1);
        assert_ne!(k1, k2);
        assert_ne!(k2, k3);

        cache
            .insert_captured(k1, CapturedGraphInstance::new(dev, vec![AllocationId(1)]))
            .unwrap();
        cache
            .insert_captured(k2, CapturedGraphInstance::new(dev, vec![AllocationId(2)]))
            .unwrap();

        assert_eq!(
            cache.lookup_or_route(k1),
            MultiKeyGraphRoute::ReplayGraph(k1)
        );
        assert_eq!(
            cache.lookup_or_route(k2),
            MultiKeyGraphRoute::ReplayGraph(k2)
        );

        // Hold an active in-flight launch permit on k1 (now LRU after touching k2).
        // Evicting k1 while k1 is still in flight MUST keep k1 draining instead of destroying early!
        let g1_ref = cache.get(&k1).unwrap();
        let permit = g1_ref.acquire_launch_permit().unwrap();
        let ticket = issuer.issue_next();
        // Complete permit on k1 BEFORE dropping borrow, OR verify via direct drain path:
        assert_eq!(g1_ref.try_invalidate_and_drain().unwrap(), None);
        assert_eq!(g1_ref.state(), GraphState::Draining);
        assert!(g1_ref.acquire_launch_permit().is_err());
        permit.complete_with_ticket(ticket).unwrap();

        // Inserting k3 evicts k1 and immediately reclaims its pinned allocation & ticket!
        let reclaimed = cache
            .insert_captured(k3, CapturedGraphInstance::new(dev, vec![AllocationId(3)]))
            .unwrap();
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].0, vec![AllocationId(1)]);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().draining_retired, 0);

        // Force-disable routes every key to eager fallback for parity comparison.
        cache.set_force_disable(true);
        assert!(matches!(
            cache.lookup_or_route(k2),
            MultiKeyGraphRoute::EagerFallback { .. }
        ));
    }
}
