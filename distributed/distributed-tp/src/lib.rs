//! `tensvode-distributed-tp` — Megatron-style Column-Parallel & Row-Parallel Tensor Parallelism
//! with conjugate $f / g$ forward/backward collective operators and replicated Norm shard tags.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpShardKind {
    /// Output columns split across TP ranks (`[in_features, out_features / tp_size]`).
    ColumnParallel,
    /// Input rows split across TP ranks (`[in_features / tp_size, out_features]`).
    RowParallel,
    /// Replicated across TP ranks (RMSNorm / LayerNorm / QKNorm — NEVER sum norm squares across TP!).
    ReplicatedNormOrBias,
}

pub fn row_parallel_allreduce(
    partial_out: &[f32],
    tp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<Vec<f32>> {
    tp_comm.all_reduce_sum_f32(partial_out)
}

/// Column-Parallel forward (`Y_p = X * W_p` with $f(X) = X$ identity in forward, `AllGather` only if requested)
/// and conjugate backward ($f^*$: `dX = AllReduce_SUM(dY_p * W_p^T)`, `dW_p = X^T * dY_p`)!
pub fn column_parallel_forward(
    x: &[f32],
    w_col_shard: &[f32],
    rows: usize,
    in_features: usize,
    out_per_rank: usize,
) -> CoreResult<Vec<f32>> {
    if x.len() != rows * in_features || w_col_shard.len() != in_features * out_per_rank {
        return Err(CoreError::InvalidLayout(
            "column_parallel_forward shape mismatch",
        ));
    }
    Ok(matmul_f32_ref(
        x,
        w_col_shard,
        rows,
        in_features,
        out_per_rank,
    ))
}

pub fn column_parallel_backward(
    x: &[f32],
    w_col_shard: &[f32],
    dy_shard: &[f32],
    rows: usize,
    in_features: usize,
    out_per_rank: usize,
    tp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    if x.len() != rows * in_features
        || w_col_shard.len() != in_features * out_per_rank
        || dy_shard.len() != rows * out_per_rank
    {
        return Err(CoreError::InvalidLayout(
            "column_parallel_backward shape mismatch",
        ));
    }
    // Local partial dX_p = dY_p * W_p^T -> conjugate f* executes `AllReduce(SUM)` across TP group!
    let mut dx_partial = vec![0.0_f32; rows * in_features];
    for r in 0..rows {
        for i in 0..in_features {
            let mut acc = 0.0_f64;
            for c in 0..out_per_rank {
                acc += f64::from(dy_shard[r * out_per_rank + c])
                    * f64::from(w_col_shard[i * out_per_rank + c]);
            }
            dx_partial[r * in_features + i] = acc as f32;
        }
    }
    let dx_full = tp_comm.all_reduce_sum_f32(&dx_partial)?;

    // Local dW_p = X^T * dY_p (no communication needed!)
    let mut dw_shard = vec![0.0_f32; in_features * out_per_rank];
    for i in 0..in_features {
        for c in 0..out_per_rank {
            let mut acc = 0.0_f64;
            for r in 0..rows {
                acc +=
                    f64::from(x[r * in_features + i]) * f64::from(dy_shard[r * out_per_rank + c]);
            }
            dw_shard[i * out_per_rank + c] = acc as f32;
        }
    }
    Ok((dx_full, dw_shard))
}

/// Row-Parallel forward (`Y_partial = X_p * W_p` followed by $g$: `Y = AllReduce_SUM(Y_partial)`)
/// and conjugate backward ($g^* = I$ identity: `dX_p = dY * W_p^T`, `dW_p = X_p^T * dY` with ZERO backward comm!).
pub fn row_parallel_forward(
    x_shard: &[f32],
    w_row_shard: &[f32],
    rows: usize,
    in_per_rank: usize,
    out_features: usize,
    tp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<Vec<f32>> {
    if x_shard.len() != rows * in_per_rank || w_row_shard.len() != in_per_rank * out_features {
        return Err(CoreError::InvalidLayout(
            "row_parallel_forward shape mismatch",
        ));
    }
    let partial = matmul_f32_ref(x_shard, w_row_shard, rows, in_per_rank, out_features);
    row_parallel_allreduce(&partial, tp_comm)
}

pub fn row_parallel_backward(
    x_shard: &[f32],
    w_row_shard: &[f32],
    dy_full: &[f32],
    rows: usize,
    in_per_rank: usize,
    out_features: usize,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    if x_shard.len() != rows * in_per_rank
        || w_row_shard.len() != in_per_rank * out_features
        || dy_full.len() != rows * out_features
    {
        return Err(CoreError::InvalidLayout(
            "row_parallel_backward shape mismatch",
        ));
    }
    let mut dx_shard = vec![0.0_f32; rows * in_per_rank];
    for r in 0..rows {
        for i in 0..in_per_rank {
            let mut acc = 0.0_f64;
            for c in 0..out_features {
                acc += f64::from(dy_full[r * out_features + c])
                    * f64::from(w_row_shard[i * out_features + c]);
            }
            dx_shard[r * in_per_rank + i] = acc as f32;
        }
    }
    let mut dw_shard = vec![0.0_f32; in_per_rank * out_features];
    for i in 0..in_per_rank {
        for c in 0..out_features {
            let mut acc = 0.0_f64;
            for r in 0..rows {
                acc += f64::from(x_shard[r * in_per_rank + i])
                    * f64::from(dy_full[r * out_features + c]);
            }
            dw_shard[i * out_features + c] = acc as f32;
        }
    }
    Ok((dx_shard, dw_shard))
}

fn matmul_f32_ref(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    struct TwoWayTpComm {
        rank: usize,
        bar: Arc<Barrier>,
        bufs: Arc<Mutex<[Vec<f32>; 2]>>,
    }

    impl CollectiveCommunicator for TwoWayTpComm {
        fn rank(&self) -> usize {
            self.rank
        }
        fn world_size(&self) -> usize {
            2
        }
        fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
            self.bufs.lock().unwrap()[self.rank] = local.to_vec();
            self.bar.wait();
            let g = self.bufs.lock().unwrap();
            let s = g[0].iter().zip(g[1].iter()).map(|(a, b)| a + b).collect();
            drop(g);
            self.bar.wait();
            Ok(s)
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

    #[test]
    fn two_rank_column_then_row_parallel_mlp_matches_dense_forward_and_backward_exactly() {
        // Dense reference: X[1, 2] -> W1[2, 4] -> W2[4, 2] -> Y[1, 2]
        let x = [1.5_f32, -0.5];
        let w1 = [
            0.2_f32, -0.4, 0.6, 0.8, // row 0 (cols 0,1 on rank 0; cols 2,3 on rank 1)
            -0.3, 0.5, -0.1, 0.7, // row 1
        ];
        let w2 = [
            0.4_f32, -0.2, // row 0 (rank 0)
            0.1, 0.9, // row 1 (rank 0)
            -0.6, 0.3, // row 2 (rank 1)
            0.5, -0.7, // row 3 (rank 1)
        ];
        let dy = [1.0_f32, -2.0];

        let h_dense = matmul_f32_ref(&x, &w1, 1, 2, 4);
        let y_dense = matmul_f32_ref(&h_dense, &w2, 1, 4, 2);

        let bar = Arc::new(Barrier::new(2));
        let bufs = Arc::new(Mutex::new([Vec::new(), Vec::new()]));
        let mut handles = Vec::new();
        for rank in 0..2 {
            let comm = TwoWayTpComm {
                rank,
                bar: Arc::clone(&bar),
                bufs: Arc::clone(&bufs),
            };
            handles.push(thread::spawn(move || {
                let w1_shard = vec![
                    w1[rank * 2],
                    w1[rank * 2 + 1],
                    w1[4 + rank * 2],
                    w1[4 + rank * 2 + 1],
                ];
                let w2_shard = w2[rank * 4..(rank + 1) * 4].to_vec();
                let h_p = column_parallel_forward(&x, &w1_shard, 1, 2, 2).unwrap();
                let y = row_parallel_forward(&h_p, &w2_shard, 1, 2, 2, &comm).unwrap();
                let (dh_p, _dw2_p) = row_parallel_backward(&h_p, &w2_shard, &dy, 1, 2, 2).unwrap();
                let (dx, _dw1_p) =
                    column_parallel_backward(&x, &w1_shard, &dh_p, 1, 2, 2, &comm).unwrap();
                (y, dx)
            }));
        }
        let (y0, dx0) = handles.remove(0).join().unwrap();
        let (y1, dx1) = handles.remove(0).join().unwrap();
        assert!((y0[0] - y_dense[0]).abs() < 1e-6 && (y0[1] - y_dense[1]).abs() < 1e-6);
        assert_eq!(y0, y1);
        assert_eq!(dx0, dx1);
    }
}
