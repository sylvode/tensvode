//! `tensvode-optimizer-clip` — Orthogonal `shard_groups` 3D-parallel global L2 gradient norm
//! single-counting reduction & clipping.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_optimizer_core::{SHARD_AXIS_DP_ZERO, SHARD_AXIS_TP, ShardedParamGrad};

/// Callback reducing a scalar FP64 sum across a specified orthogonal parallel axis (`SHARD_AXIS_DP_ZERO` or `SHARD_AXIS_TP`).
pub trait OrthogonalAxisReducer {
    fn all_reduce_axis_sum_f64(&self, axis_flag: u8, local_val: f64) -> CoreResult<f64>;
}

/// Single-process / local no-op axis reducer (`world_size == 1` on all axes).
pub struct SingleRankAxisReducer;

impl OrthogonalAxisReducer for SingleRankAxisReducer {
    fn all_reduce_axis_sum_f64(&self, _axis_flag: u8, local_val: f64) -> CoreResult<f64> {
        Ok(local_val)
    }
}

/// Computes exact global L2 gradient norm `||g||_2` WITHOUT double-counting replicated parameters:
/// - Parameters with `SHARD_AXIS_TP` are summed across `TP`.
/// - Parameters with `SHARD_AXIS_DP_ZERO` are summed across `DP_ZERO`.
/// - Parameters replicated on an axis (`bit == 0`, including `CP`-replicated or `TP`-replicated RMSNorm!)
///   are NEVER summed across that axis!
pub fn compute_orthogonal_global_grad_norm(
    params: &[ShardedParamGrad],
    reducer: &dyn OrthogonalAxisReducer,
) -> CoreResult<f64> {
    // Bucket local squared norms by exact `(dp_zero_sharded, tp_sharded)` membership so we do at most 4 scalar reductions!
    let mut bucket_rep_both = 0.0_f64;
    let mut bucket_tp_only = 0.0_f64;
    let mut bucket_dpz_only = 0.0_f64;
    let mut bucket_tp_and_dpz = 0.0_f64;

    for p in params {
        if p.grads.iter().any(|g| !g.is_finite()) {
            return Ok(f64::INFINITY);
        }
        let sq = p.local_grad_sq_norm_f64();
        let is_tp = (p.shard_groups & SHARD_AXIS_TP) != 0;
        let is_dpz = (p.shard_groups & SHARD_AXIS_DP_ZERO) != 0;
        match (is_dpz, is_tp) {
            (false, false) => bucket_rep_both += sq,
            (false, true) => bucket_tp_only += sq,
            (true, false) => bucket_dpz_only += sq,
            (true, true) => bucket_tp_and_dpz += sq,
        }
    }

    let global_tp_only = if bucket_tp_only > 0.0 {
        reducer.all_reduce_axis_sum_f64(SHARD_AXIS_TP, bucket_tp_only)?
    } else {
        let _ = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_TP, 0.0)?;
        0.0
    };

    let global_dpz_only = if bucket_dpz_only > 0.0 {
        reducer.all_reduce_axis_sum_f64(SHARD_AXIS_DP_ZERO, bucket_dpz_only)?
    } else {
        let _ = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_DP_ZERO, 0.0)?;
        0.0
    };

    let step_tp_both = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_TP, bucket_tp_and_dpz)?;
    let global_tp_and_dpz = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_DP_ZERO, step_tp_both)?;

    let total_sq = bucket_rep_both + global_tp_only + global_dpz_only + global_tp_and_dpz;
    if !total_sq.is_finite() || total_sq < 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok(total_sq.sqrt())
}

/// Scales all parameter gradients in-place if `global_norm > max_norm` (`max_norm > 0`),
/// returning `(global_norm, clip_coef)`. Returns `Err(NumericalFault)` if `global_norm` is non-finite.
pub fn clip_grad_norm_orthogonal(
    params: &mut [ShardedParamGrad],
    max_norm: f64,
    reducer: &dyn OrthogonalAxisReducer,
) -> CoreResult<(f64, f64)> {
    let global_norm = compute_orthogonal_global_grad_norm(params, reducer)?;
    if !global_norm.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite global gradient norm detected after reduction",
        ));
    }
    if max_norm <= 0.0 || global_norm <= max_norm {
        return Ok((global_norm, 1.0));
    }
    let coef = max_norm / (global_norm + 1e-12);
    let coef_f32 = coef as f32;
    for p in params {
        for g in &mut p.grads {
            *g *= coef_f32;
        }
    }
    Ok((global_norm, coef))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::ParamId;
    use tensvode_optimizer_core::SHARD_AXIS_REPLICATED;

    struct MockTp2Reducer {
        peer_tp_sq: f64,
    }

    impl OrthogonalAxisReducer for MockTp2Reducer {
        fn all_reduce_axis_sum_f64(&self, axis_flag: u8, local_val: f64) -> CoreResult<f64> {
            if axis_flag == SHARD_AXIS_TP {
                Ok(local_val + self.peer_tp_sq)
            } else {
                Ok(local_val)
            }
        }
    }

    #[test]
    fn tp_sharded_3_4_plus_replicated_rmsnorm_2_equals_sqrt_29_not_sqrt_33() {
        // Orthogonal 3D-parallel norm single-counting invariant:
        // Rank 0 holds TP-sharded linear grad with norm 3 (sq=9) + TP-replicated RMSNorm grad with norm 2 (sq=4).
        // Rank 1 holds TP-sharded linear grad with norm 4 (sq=16) + TP-replicated RMSNorm grad with norm 2 (sq=4).
        // True global norm MUST be sqrt(3^2 + 4^2 + 2^2) = sqrt(29), NEVER sqrt(33)!
        let rank0_params = vec![
            ShardedParamGrad {
                param_id: ParamId(0),
                shard_groups: SHARD_AXIS_TP,
                weight_decay: true,
                master_weights: vec![1.0],
                grads: vec![3.0],
            },
            ShardedParamGrad {
                param_id: ParamId(1),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: vec![1.0],
                grads: vec![2.0],
            },
        ];
        // Peer TP rank contributes 4.0^2 = 16.0 on the TP-sharded bucket (and 0 on TP_AND_DPZ):
        struct ExactTp2Peer;
        impl OrthogonalAxisReducer for ExactTp2Peer {
            fn all_reduce_axis_sum_f64(&self, axis_flag: u8, local_val: f64) -> CoreResult<f64> {
                if axis_flag == SHARD_AXIS_TP && local_val > 0.0 {
                    Ok(local_val + 16.0) // 9.0 + 16.0 = 25.0
                } else {
                    Ok(local_val)
                }
            }
        }
        let _ = MockTp2Reducer { peer_tp_sq: 16.0 };
        let norm = compute_orthogonal_global_grad_norm(&rank0_params, &ExactTp2Peer).unwrap();
        let expected = 29.0_f64.sqrt();
        assert!(
            (norm - expected).abs() < 1e-12,
            "expected sqrt(29) = {expected}, got {norm}"
        );
    }
}
