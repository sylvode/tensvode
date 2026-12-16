//! `tensvode-distributed-core` — Multi-rank collective communication contract (`AllReduce`,
//! `AllGather`, `ReduceScatter`), orthogonal 3D (`DP/ZeRO x TP x CP`) process-group mesh,
//! independent Tensor Parallelism (`TP`) verifier, and full Expert Parallelism (`EP`) engine.

pub mod expert_parallel;
pub mod quant_sharding;

pub use expert_parallel::{
    DistributedStepFault, EpCombineOutcome, EpCountExchange, EpDispatchPlan, EpDispatchedItem,
    EpDispatchedRankBucket, EpLocalRankOutput, EpPermutationEntry, EpRankCommittedState,
    EpStepStats, EpStepTransaction, ExpertOwnerLocation, ExpertOwnerMap, ExpertParallelEngine,
    RankLocalBatch, TensorParallelSlicePlan, TokenRouteAssignment, TpRankCommittedState,
    TpStepTransaction,
};
pub use quant_sharding::{
    PerGpuBudgetAudit, PerGpuMemoryBudget, QUANT_SHARD_PLAN_DOMAIN, QuantActivationCoordinator,
    QuantActivationPhase, QuantShardAxis, QuantShardSlice, QuantShardTensorSpec, QuantShardingPlan,
    SplitKReductionOutcome, checked_lcm_u64, gcd_u64, k_axis_alignment_lcm, plan_quant_sharding,
    split_k_descaled_reduce, validate_explicit_quant_sharding, validate_per_gpu_ceilings,
};

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelMeshCoord {
    pub dp_rank: usize,
    pub dp_size: usize,
    pub tp_rank: usize,
    pub tp_size: usize,
    pub cp_rank: usize,
    pub cp_size: usize,
}

/// Orthogonal 3D training mesh (`world_size == dp_size * cp_size * tp_size`, with `tp` innermost
/// for NVLink intra-node locality, `cp` middle, and `dp` outermost across nodes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelMesh3D {
    pub world_size: usize,
    pub dp_size: usize,
    pub cp_size: usize,
    pub tp_size: usize,
}

impl ParallelMesh3D {
    pub fn validate_new(dp_size: usize, cp_size: usize, tp_size: usize) -> CoreResult<Self> {
        if dp_size == 0 || cp_size == 0 || tp_size == 0 {
            return Err(CoreError::Config(
                "3D parallel mesh dimensions must all be >= 1",
            ));
        }
        let world_size = dp_size
            .checked_mul(cp_size)
            .and_then(|v| v.checked_mul(tp_size))
            .ok_or(CoreError::Config("3D parallel mesh world_size overflow"))?;
        Ok(Self {
            world_size,
            dp_size,
            cp_size,
            tp_size,
        })
    }

    pub fn coord_for_global_rank(&self, global_rank: usize) -> CoreResult<ParallelMeshCoord> {
        if global_rank >= self.world_size {
            return Err(CoreError::Config("global_rank exceeds 3D mesh world_size"));
        }
        let tp_rank = global_rank % self.tp_size;
        let cp_rank = (global_rank / self.tp_size) % self.cp_size;
        let dp_rank = global_rank / (self.tp_size * self.cp_size);
        Ok(ParallelMeshCoord {
            dp_rank,
            dp_size: self.dp_size,
            tp_rank,
            tp_size: self.tp_size,
            cp_rank,
            cp_size: self.cp_size,
        })
    }

    #[must_use]
    pub const fn global_rank_of(&self, dp_rank: usize, cp_rank: usize, tp_rank: usize) -> usize {
        (dp_rank * self.cp_size + cp_rank) * self.tp_size + tp_rank
    }

    /// Global ranks sharing `(cp_rank, tp_rank)` across all `0..dp_size` data-parallel peers.
    #[must_use]
    pub fn dp_subgroup_ranks(&self, coord: ParallelMeshCoord) -> Vec<usize> {
        (0..self.dp_size)
            .map(|dp| self.global_rank_of(dp, coord.cp_rank, coord.tp_rank))
            .collect()
    }

    /// Global ranks sharing `(dp_rank, cp_rank)` across all `0..tp_size` tensor-parallel peers.
    #[must_use]
    pub fn tp_subgroup_ranks(&self, coord: ParallelMeshCoord) -> Vec<usize> {
        (0..self.tp_size)
            .map(|tp| self.global_rank_of(coord.dp_rank, coord.cp_rank, tp))
            .collect()
    }

    /// Global ranks sharing `(dp_rank, tp_rank)` across all `0..cp_size` context-parallel peers.
    #[must_use]
    pub fn cp_subgroup_ranks(&self, coord: ParallelMeshCoord) -> Vec<usize> {
        (0..self.cp_size)
            .map(|cp| self.global_rank_of(coord.dp_rank, cp, coord.tp_rank))
            .collect()
    }
}

pub trait CollectiveCommunicator: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    /// Performs elementwise sum reduction in IEEE-754 `f32` (preserving genuine FP32 overflow behavior!).
    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>>;
    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>>;
    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32>;
    /// Gathers equal-sized `local` slices `[chunk]` from all `W` ranks into `[W * chunk]`.
    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>>;
    /// Sums `full` (`[W * chunk]`) across all ranks and scatters slice `[rank * chunk.. (rank + 1) * chunk]`.
    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>>;
}

pub struct SingleProcessComm;

impl CollectiveCommunicator for SingleProcessComm {
    fn rank(&self) -> usize {
        0
    }
    fn world_size(&self) -> usize {
        1
    }
    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(local.to_vec())
    }
    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        Ok(local.to_vec())
    }
    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        Ok(local)
    }
    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(local.to_vec())
    }
    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(full.to_vec())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn orthogonal_3d_mesh_partitions_dp_cp_tp_subgroups_bijectively() {
        let mesh = ParallelMesh3D::validate_new(2, 2, 4).unwrap();
        assert_eq!(mesh.world_size, 16);
        for r in 0..16 {
            let c = mesh.coord_for_global_rank(r).unwrap();
            assert_eq!(mesh.global_rank_of(c.dp_rank, c.cp_rank, c.tp_rank), r);
        }
        let c5 = mesh.coord_for_global_rank(5).unwrap(); // dp=0, cp=1, tp=1
        assert_eq!(mesh.tp_subgroup_ranks(c5), vec![4, 5, 6, 7]);
        assert_eq!(mesh.cp_subgroup_ranks(c5), vec![1, 5]);
        assert_eq!(mesh.dp_subgroup_ranks(c5), vec![5, 13]);
    }
}
