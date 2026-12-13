//! `tensvode-distributed-zero` — ZeRO-1/2 optimizer state & gradient shard ownership, padded
//! `ReduceScatter(SUM)` gradient partitioning with post-scatter finiteness voting, and `AllGather`
//! master-weight synchronization.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

#[must_use]
pub const fn owns_param_shard(param_idx: usize, dp_rank: usize, dp_size: usize) -> bool {
    if dp_size <= 1 {
        true
    } else {
        (param_idx % dp_size) == dp_rank
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroStage {
    /// ZeRO-1: shard optimizer moments across DP ranks; all-reduce grads or reduce-scatter grads to shard owners.
    Stage1OptimizerState,
    /// ZeRO-2: shard BOTH gradients (immediately after backward via `ReduceScatter(SUM)`) AND FP32 optimizer states!
    Stage2GradsAndOptimizer,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ZeroGradShard {
    pub original_numel: usize,
    pub padded_chunk_len: usize,
    pub local_grad_shard: Vec<f32>,
    pub global_all_finite: bool,
}

/// Pads `full_local_grad` up to `world_size * chunk_len`, executes `ReduceScatter(SUM)` across `dp_comm`,
/// and runs unanimous post-reduction finiteness voting (`all_reduce_min_u32`) so `3e38 + 3e38 -> Inf`
/// on ANY shard is unanimously caught across ALL ZeRO ranks!
pub fn zero2_reduce_scatter_grad_guarded(
    full_local_grad: &[f32],
    already_globally_normalized: bool,
    dp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<ZeroGradShard> {
    let w = dp_comm.world_size().max(1);
    let orig_len = full_local_grad.len();
    if orig_len == 0 {
        return Err(CoreError::InvalidLayout(
            "cannot reduce-scatter empty gradient tensor",
        ));
    }
    let chunk = orig_len.div_ceil(w);
    let padded_total = chunk * w;
    let mut padded = vec![0.0_f32; padded_total];
    padded[..orig_len].copy_from_slice(full_local_grad);

    let mut local_shard = dp_comm.reduce_scatter_sum_f32(&padded)?;
    if !already_globally_normalized && w > 1 {
        let inv_w = 1.0_f32 / (w as f32);
        for v in &mut local_shard {
            *v *= inv_w;
        }
    }

    let local_finite = local_shard.iter().all(|x| x.is_finite());
    let unanimous = dp_comm.all_reduce_min_u32(u32::from(local_finite))? == 1;

    Ok(ZeroGradShard {
        original_numel: orig_len,
        padded_chunk_len: chunk,
        local_grad_shard: local_shard,
        global_all_finite: unanimous,
    })
}

/// Reconstructs the full `[original_numel]` updated parameter tensor across all ZeRO ranks via
/// `AllGather` after each rank updates its owned `[padded_chunk_len]` master-weight slice!
pub fn zero_all_gather_updated_param(
    local_weight_shard: &[f32],
    original_numel: usize,
    dp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<Vec<f32>> {
    let gathered = dp_comm.all_gather_f32(local_weight_shard)?;
    if gathered.len() < original_numel {
        return Err(CoreError::InvalidLayout(
            "gathered ZeRO weight buffer shorter than original_numel",
        ));
    }
    Ok(gathered[..original_numel].to_vec())
}

/// Computes global squared L2 gradient norm across ZeRO-2 sharded gradients without double-counting
/// tail padding elements (`idx >= original_numel`).
pub fn zero_global_grad_norm_f64(
    shard: &ZeroGradShard,
    dp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<f64> {
    let rank = dp_comm.rank();
    let global_offset = rank * shard.padded_chunk_len;
    let mut local_sq = 0.0_f64;
    for (i, &g) in shard.local_grad_shard.iter().enumerate() {
        if global_offset + i < shard.original_numel {
            let g64 = f64::from(g);
            local_sq += g64 * g64;
        }
    }
    let total_sq = dp_comm.all_reduce_sum_f64(&[local_sq])?[0];
    Ok(total_sq.sqrt())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    struct TwoRankLoopback {
        rank: usize,
        bar: Arc<Barrier>,
        slots_f32: Arc<Mutex<[Vec<f32>; 2]>>,
        slots_f64: Arc<Mutex<[f64; 2]>>,
        slots_u32: Arc<Mutex<[u32; 2]>>,
    }

    impl CollectiveCommunicator for TwoRankLoopback {
        fn rank(&self) -> usize {
            self.rank
        }
        fn world_size(&self) -> usize {
            2
        }
        fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            self.slots_f32.lock().unwrap()[self.rank] = local.to_vec();
            self.bar.wait();
            let g = self.slots_f32.lock().unwrap();
            let out = g[0].iter().zip(g[1].iter()).map(|(a, b)| a + b).collect();
            drop(g);
            self.bar.wait();
            Ok(out)
        }
        fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
            self.slots_f64.lock().unwrap()[self.rank] = local[0];
            self.bar.wait();
            let g = self.slots_f64.lock().unwrap();
            let s = g[0] + g[1];
            drop(g);
            self.bar.wait();
            Ok(vec![s])
        }
        fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
            self.slots_u32.lock().unwrap()[self.rank] = local;
            self.bar.wait();
            let m = *self.slots_u32.lock().unwrap().iter().min().unwrap();
            self.bar.wait();
            Ok(m)
        }
        fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            self.slots_f32.lock().unwrap()[self.rank] = local.to_vec();
            self.bar.wait();
            let g = self.slots_f32.lock().unwrap();
            let mut out = g[0].clone();
            out.extend_from_slice(&g[1]);
            drop(g);
            self.bar.wait();
            Ok(out)
        }
        fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
            let sum = self.all_reduce_sum_f32(full)?;
            let chunk = full.len() / 2;
            Ok(sum[self.rank * chunk..(self.rank + 1) * chunk].to_vec())
        }
    }

    #[test]
    fn zero2_reduce_scatter_orthogonal_norm_and_allgather_match_full_replica_update() {
        let bar = Arc::new(Barrier::new(2));
        let sf32 = Arc::new(Mutex::new([Vec::new(), Vec::new()]));
        let sf64 = Arc::new(Mutex::new([0.0_f64; 2]));
        let su32 = Arc::new(Mutex::new([1_u32; 2]));

        let mut handles = Vec::new();
        for rank in 0..2 {
            let comm = TwoRankLoopback {
                rank,
                bar: Arc::clone(&bar),
                slots_f32: Arc::clone(&sf32),
                slots_f64: Arc::clone(&sf64),
                slots_u32: Arc::clone(&su32),
            };
            handles.push(thread::spawn(move || {
                // Non-even 5-element tensor (padded to 2 * 3 = 6)
                let g_local = [1.0_f32, 2.0, 3.0, 4.0, 5.0];
                let shard = zero2_reduce_scatter_grad_guarded(&g_local, true, &comm).unwrap();
                assert!(shard.global_all_finite);
                let gnorm = zero_global_grad_norm_f64(&shard, &comm).unwrap();
                // Summed grad = [2, 4, 6, 8, 10], sq_sum = 4+16+36+64+100 = 220
                assert!((gnorm * gnorm - 220.0).abs() < 1e-6);

                let full_w = [10.0_f32, 20.0, 30.0, 40.0, 50.0, 0.0];
                let mut my_w = full_w[rank * 3..(rank + 1) * 3].to_vec();
                for (w, &g) in my_w.iter_mut().zip(shard.local_grad_shard.iter()) {
                    *w -= 0.5 * g;
                }
                zero_all_gather_updated_param(&my_w, 5, &comm).unwrap()
            }));
        }

        let r0 = handles.remove(0).join().unwrap();
        let r1 = handles.remove(0).join().unwrap();
        assert_eq!(r0, vec![9.0, 18.0, 27.0, 36.0, 45.0]);
        assert_eq!(r0, r1);
    }
}
