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

/// Structured per-step distributed gradient clipping trace record (D20B).
#[derive(Clone, Debug, PartialEq)]
pub struct GradClipStepRecord {
    pub comm_seq: u64,
    pub global_norm: f64,
    pub clip_coef: f64,
    pub committed: bool,
    pub rejection_reason: Option<String>,
}

/// Computes exact global L2 gradient norm `||g||_2` WITHOUT double-counting replicated parameters
/// and WITHOUT dropping non-zero peer contributions when the local rank holds `0.0` (D20A):
/// - First synchronizes a non-finite indicator across both `TP` and `DP_ZERO` in a fixed order so
///   every rank agrees on NaN/Inf abort with zero collective hangs.
/// - Parameters with `SHARD_AXIS_TP` are summed across `TP` (always consuming the reduced result!).
/// - Parameters with `SHARD_AXIS_DP_ZERO` are summed across `DP_ZERO` (always consuming the reduced result!).
/// - Parameters replicated on an axis (`bit == 0`) are NEVER summed across that axis.
pub fn compute_orthogonal_global_grad_norm(
    params: &[ShardedParamGrad],
    reducer: &dyn OrthogonalAxisReducer,
) -> CoreResult<f64> {
    let mut local_non_finite = 0.0_f64;
    let mut bucket_rep_both = 0.0_f64;
    let mut bucket_tp_only = 0.0_f64;
    let mut bucket_dpz_only = 0.0_f64;
    let mut bucket_tp_and_dpz = 0.0_f64;

    for p in params {
        if p.grads.iter().any(|g| !g.is_finite()) {
            local_non_finite = 1.0;
            continue;
        }
        let sq = p.local_grad_sq_norm_f64();
        if !sq.is_finite() {
            local_non_finite = 1.0;
            continue;
        }
        let is_tp = (p.shard_groups & SHARD_AXIS_TP) != 0;
        let is_dpz = (p.shard_groups & SHARD_AXIS_DP_ZERO) != 0;
        match (is_dpz, is_tp) {
            (false, false) => bucket_rep_both += sq,
            (false, true) => bucket_tp_only += sq,
            (true, false) => bucket_dpz_only += sq,
            (true, true) => bucket_tp_and_dpz += sq,
        }
    }

    // Fixed collective order across ALL ranks:
    // 1) Synchronize non-finite flag across TP then DP_ZERO (no early return before collectives!).
    let nf_tp = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_TP, local_non_finite)?;
    let nf_global = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_DP_ZERO, nf_tp)?;

    // 2) Always reduce and USE the returned global values even when local bucket == 0.0!
    let global_tp_only = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_TP, bucket_tp_only)?;
    let global_dpz_only = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_DP_ZERO, bucket_dpz_only)?;
    let step_tp_both = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_TP, bucket_tp_and_dpz)?;
    let global_tp_and_dpz = reducer.all_reduce_axis_sum_f64(SHARD_AXIS_DP_ZERO, step_tp_both)?;

    if !nf_global.is_finite() || nf_global > 0.0 {
        return Ok(f64::INFINITY);
    }

    let total_sq = bucket_rep_both + global_tp_only + global_dpz_only + global_tp_and_dpz;
    if !total_sq.is_finite() || total_sq < 0.0 {
        return Ok(f64::INFINITY);
    }
    Ok(total_sq.sqrt())
}

/// Scales all parameter gradients in-place if `global_norm > max_norm` (`max_norm > 0`),
/// returning `(global_norm, clip_coef)`. Rejects non-finite `max_norm` or non-finite `global_norm`
/// without mutating any gradient (D20A).
pub fn clip_grad_norm_orthogonal(
    params: &mut [ShardedParamGrad],
    max_norm: f64,
    reducer: &dyn OrthogonalAxisReducer,
) -> CoreResult<(f64, f64)> {
    if !max_norm.is_finite() || max_norm < 0.0 {
        return Err(CoreError::Config(
            "clip_grad_norm_orthogonal requires finite max_norm >= 0",
        ));
    }
    let global_norm = compute_orthogonal_global_grad_norm(params, reducer)?;
    if !global_norm.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite global gradient norm detected after reduction",
        ));
    }
    if max_norm <= 0.0 || global_norm <= max_norm {
        return Ok((global_norm, 1.0));
    }
    let coef = max_norm / global_norm;
    let coef_f32 = coef as f32;
    for p in params {
        for g in &mut p.grads {
            *g *= coef_f32;
        }
    }
    Ok((global_norm, coef))
}

/// Audited wrapper emitting a [`GradClipStepRecord`] for trainer-loop integration (D20B).
pub fn clip_grad_norm_orthogonal_recorded(
    params: &mut [ShardedParamGrad],
    max_norm: f64,
    comm_seq: u64,
    reducer: &dyn OrthogonalAxisReducer,
) -> CoreResult<GradClipStepRecord> {
    match clip_grad_norm_orthogonal(params, max_norm, reducer) {
        Ok((global_norm, clip_coef)) => Ok(GradClipStepRecord {
            comm_seq,
            global_norm,
            clip_coef,
            committed: true,
            rejection_reason: None,
        }),
        Err(err) => Ok(GradClipStepRecord {
            comm_seq,
            global_norm: f64::INFINITY,
            clip_coef: 0.0,
            committed: false,
            rejection_reason: Some(err.to_string()),
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use tensvode_core_types::ParamId;
    use tensvode_optimizer_core::SHARD_AXIS_REPLICATED;

    /// Deterministic sequence-aware 2-rank TP peer reducer simulating exact per-call peer values.
    struct SeqTp2PeerReducer {
        peer_calls: Vec<(u8, f64)>,
        cursor: Cell<usize>,
    }

    impl SeqTp2PeerReducer {
        fn new(peer_calls: Vec<(u8, f64)>) -> Self {
            Self {
                peer_calls,
                cursor: Cell::new(0),
            }
        }
    }

    impl OrthogonalAxisReducer for SeqTp2PeerReducer {
        fn all_reduce_axis_sum_f64(&self, axis_flag: u8, local_val: f64) -> CoreResult<f64> {
            let idx = self.cursor.get();
            self.cursor.set(idx + 1);
            let (exp_axis, peer_val) = self.peer_calls[idx];
            assert_eq!(axis_flag, exp_axis);
            Ok(local_val + peer_val)
        }
    }

    #[test]
    fn tp_sharded_3_4_plus_replicated_rmsnorm_2_equals_sqrt_29_not_sqrt_33() {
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
        // Collective order: (TP nf, DPZ nf, TP_only, DPZ_only, TP_both, DPZ_both)
        let peer = SeqTp2PeerReducer::new(vec![
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 16.0), // rank 1 contributes 4^2 = 16
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
        ]);
        let norm = compute_orthogonal_global_grad_norm(&rank0_params, &peer).unwrap();
        let expected = 29.0_f64.sqrt();
        assert!((norm - expected).abs() < 1e-12);
    }

    #[test]
    fn d20_zero_local_shard_0_plus_peer_4_plus_replicated_2_equals_sqrt_20_on_both_ranks() {
        // Exact D20C case: Rank 0 holds shard=0.0, Rank 1 holds shard=4.0, both hold replicated=2.0.
        // With max_norm=3.0: BOTH ranks MUST observe global_norm=sqrt(20), coef=3/sqrt(20),
        // and replicated grad clipped to 2 * 3 / sqrt(20) ~= 1.341640786!
        let mut r0 = vec![
            ShardedParamGrad {
                param_id: ParamId(0),
                shard_groups: SHARD_AXIS_TP,
                weight_decay: true,
                master_weights: vec![1.0],
                grads: vec![0.0],
            },
            ShardedParamGrad {
                param_id: ParamId(1),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: vec![1.0],
                grads: vec![2.0],
            },
        ];
        let mut r1 = vec![
            ShardedParamGrad {
                param_id: ParamId(0),
                shard_groups: SHARD_AXIS_TP,
                weight_decay: true,
                master_weights: vec![1.0],
                grads: vec![4.0],
            },
            ShardedParamGrad {
                param_id: ParamId(1),
                shard_groups: SHARD_AXIS_REPLICATED,
                weight_decay: false,
                master_weights: vec![1.0],
                grads: vec![2.0],
            },
        ];
        let peer_for_r0 = SeqTp2PeerReducer::new(vec![
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 16.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
        ]);
        let peer_for_r1 = SeqTp2PeerReducer::new(vec![
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
        ]);

        let (n0, c0) = clip_grad_norm_orthogonal(&mut r0, 3.0, &peer_for_r0).unwrap();
        let (n1, c1) = clip_grad_norm_orthogonal(&mut r1, 3.0, &peer_for_r1).unwrap();
        let exp_norm = 20.0_f64.sqrt();
        let exp_coef = 3.0 / exp_norm;
        assert!((n0 - exp_norm).abs() < 1e-12);
        assert!((n1 - exp_norm).abs() < 1e-12);
        assert!((c0 - exp_coef).abs() < 1e-12);
        assert!((c1 - exp_coef).abs() < 1e-12);
        assert!((r0[1].grads[0] - 1.3416408_f32).abs() < 1e-5);
        assert_eq!(r0[1].grads[0].to_bits(), r1[1].grads[0].to_bits());

        // Single-sided NaN on peer rank -> rank 0 MUST abort without mutating grads!
        let mut r0_clean = vec![ShardedParamGrad {
            param_id: ParamId(1),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: false,
            master_weights: vec![1.0],
            grads: vec![2.0],
        }];
        let peer_nan = SeqTp2PeerReducer::new(vec![
            (SHARD_AXIS_TP, 1.0), // peer reports non-finite!
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
            (SHARD_AXIS_TP, 0.0),
            (SHARD_AXIS_DP_ZERO, 0.0),
        ]);
        let rec = clip_grad_norm_orthogonal_recorded(&mut r0_clean, 3.0, 42, &peer_nan).unwrap();
        assert!(!rec.committed);
        assert_eq!(r0_clean[0].grads[0], 2.0);
        // Non-finite max_norm rejected
        assert!(
            clip_grad_norm_orthogonal(&mut r0_clean, f64::NAN, &SingleRankAxisReducer).is_err()
        );
    }
}
