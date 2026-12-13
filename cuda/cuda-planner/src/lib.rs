//! `tensvode-cuda-planner` — Selects optimal eager stream or bucketed `CapturedGraphInstance`
//! replay path (`batch in {1, 2, 4, 8, 16, 32}`) by SM generation, shape bucket, and graph lease health.

use std::collections::BTreeMap;
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_core_types::AllocationId;
use tensvode_cuda_device::CudaDeviceProfile;
use tensvode_cuda_graph::{CapturedGraphInstance, GraphState};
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
}
