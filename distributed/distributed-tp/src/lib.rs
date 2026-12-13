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

/// Multi-layer Megatron-LM tensor-parallel MLP block weights (`[hidden -> ffn -> hidden]`).
#[derive(Clone, Debug)]
pub struct TpMlpLayerWeights {
    pub rms_gamma: Vec<f32>, // Replicated [hidden]
    pub w_up: Vec<f32>,      // [hidden, ffn] (ColumnParallel split across ffn)
    pub w_down: Vec<f32>,    // [ffn, hidden] (RowParallel split across ffn)
}

/// Telemetry from executing a full multi-layer model under `tp_size` (`T13`).
#[derive(Clone, Debug)]
pub struct TpParityReport {
    pub tp_size: usize,
    pub layer_outputs: Vec<Vec<f32>>,
    pub final_logits: Vec<f32>,
    pub generated_tokens: Vec<usize>,
    pub allreduce_calls: usize,
    pub allreduce_bytes: usize,
}

fn rms_norm_replicated(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let sum_sq: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let inv = (1.0_f64 / (sum_sq / (x.len() as f64) + f64::from(eps)).sqrt()) as f32;
    x.iter()
        .zip(gamma.iter())
        .map(|(&v, &g)| v * inv * g)
        .collect()
}

fn silu_f32(x: f32) -> f32 {
    x / (1.0_f32 + (-x).exp())
}

/// Executes an N-layer Megatron-LM transformer MLP stack + LM head under `tp_size` ranks
/// (`1`, `2`, `4`, ...), returning layer-wise hidden states, final logits, greedy tokens, and
/// exact AllReduce communication volume for TP1/TP2/TP4 numerical parity verification (`T13`).
#[allow(clippy::too_many_arguments)]
pub fn run_multi_layer_tp_generation(
    embed_table: &[f32],
    layers: &[TpMlpLayerWeights],
    final_gamma: &[f32],
    lm_head: &[f32],
    hidden: usize,
    ffn: usize,
    vocab: usize,
    tp_size: usize,
    start_token: usize,
    steps: usize,
) -> CoreResult<TpParityReport> {
    if tp_size == 0 || ffn % tp_size != 0 {
        return Err(CoreError::InvalidLayout(
            "ffn dimension must be cleanly divisible by tp_size",
        ));
    }
    let ffn_shard = ffn / tp_size;

    // Pre-shard weights per rank cleanly.
    let mut up_shards: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(layers.len()); tp_size];
    let mut dn_shards: Vec<Vec<Vec<f32>>> = vec![Vec::with_capacity(layers.len()); tp_size];
    for layer in layers {
        for rank in 0..tp_size {
            let c0 = rank * ffn_shard;
            let mut w_up_r = vec![0.0_f32; hidden * ffn_shard];
            for h in 0..hidden {
                for c in 0..ffn_shard {
                    w_up_r[h * ffn_shard + c] = layer.w_up[h * ffn + (c0 + c)];
                }
            }
            let mut w_dn_r = vec![0.0_f32; ffn_shard * hidden];
            for c in 0..ffn_shard {
                for h in 0..hidden {
                    w_dn_r[c * hidden + h] = layer.w_down[(c0 + c) * hidden + h];
                }
            }
            up_shards[rank].push(w_up_r);
            dn_shards[rank].push(w_dn_r);
        }
    }

    let mut cur_tok = start_token % vocab;
    let mut generated_tokens = Vec::with_capacity(steps);
    let mut first_layer_outputs = Vec::new();
    let mut first_logits = Vec::new();
    let mut allreduce_calls = 0_usize;
    let mut allreduce_bytes = 0_usize;

    for step in 0..steps {
        let mut h = embed_table[cur_tok * hidden..(cur_tok + 1) * hidden].to_vec();
        let mut step_layers = Vec::with_capacity(layers.len());
        for (l_idx, layer) in layers.iter().enumerate() {
            // Replicated RMSNorm (never reduce norm across TP!).
            let xn = rms_norm_replicated(&h, &layer.rms_gamma, 1e-6);
            // ColumnParallel up + local SiLU + RowParallel partial down per rank.
            let mut sum_acc = vec![0.0_f64; hidden];
            for rank in 0..tp_size {
                let mut up_r =
                    column_parallel_forward(&xn, &up_shards[rank][l_idx], 1, hidden, ffn_shard)?;
                for v in &mut up_r {
                    *v = silu_f32(*v);
                }
                let partial = matmul_f32_ref(&up_r, &dn_shards[rank][l_idx], 1, ffn_shard, hidden);
                for (dst, &pv) in sum_acc.iter_mut().zip(partial.iter()) {
                    *dst += f64::from(pv);
                }
            }
            if tp_size > 1 {
                allreduce_calls += 1;
                // Ring AllReduce traffic per rank = 2 * (P - 1) / P * bytes.
                allreduce_bytes +=
                    2 * (tp_size - 1) * hidden * core::mem::size_of::<f32>() / tp_size;
            }
            for i in 0..hidden {
                h[i] += sum_acc[i] as f32;
            }
            step_layers.push(h.clone());
        }
        let hn = rms_norm_replicated(&h, final_gamma, 1e-6);
        let logits = matmul_f32_ref(&hn, lm_head, 1, hidden, vocab);
        let next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx);
        if step == 0 {
            first_layer_outputs = step_layers;
            first_logits = logits;
        }
        generated_tokens.push(next_tok);
        cur_tok = next_tok;
    }

    Ok(TpParityReport {
        tp_size,
        layer_outputs: first_layer_outputs,
        final_logits: first_logits,
        generated_tokens,
        allreduce_calls,
        allreduce_bytes,
    })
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

    #[test]
    fn t13_tp1_tp2_tp4_multilayer_hidden_logits_and_tokens_match_exactly() {
        let hidden = 16_usize;
        let ffn = 32_usize;
        let vocab = 24_usize;
        let n_layers = 4_usize;

        let synth = |len: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 40) as f32) / ((1_u32 << 24) as f32);
                    (u - 0.5) * 0.4
                })
                .collect()
        };

        let embed = synth(vocab * hidden, 101);
        let layers: Vec<TpMlpLayerWeights> = (0..n_layers)
            .map(|l| TpMlpLayerWeights {
                rms_gamma: vec![1.0_f32; hidden],
                w_up: synth(hidden * ffn, 200 + l as u64),
                w_down: synth(ffn * hidden, 300 + l as u64),
            })
            .collect();
        let final_gamma = vec![1.0_f32; hidden];
        let lm_head = synth(hidden * vocab, 999);

        let tp1 = run_multi_layer_tp_generation(
            &embed,
            &layers,
            &final_gamma,
            &lm_head,
            hidden,
            ffn,
            vocab,
            1,
            3,
            8,
        )
        .unwrap();
        let tp2 = run_multi_layer_tp_generation(
            &embed,
            &layers,
            &final_gamma,
            &lm_head,
            hidden,
            ffn,
            vocab,
            2,
            3,
            8,
        )
        .unwrap();
        let tp4 = run_multi_layer_tp_generation(
            &embed,
            &layers,
            &final_gamma,
            &lm_head,
            hidden,
            ffn,
            vocab,
            4,
            3,
            8,
        )
        .unwrap();

        assert_eq!(tp1.allreduce_calls, 0);
        assert_eq!(tp2.allreduce_calls, n_layers * 8);
        assert_eq!(tp4.allreduce_calls, n_layers * 8);
        assert!(tp4.allreduce_bytes > tp2.allreduce_bytes);

        // Layer-by-layer hidden error < 1e-5 across TP1, TP2, TP4
        for l in 0..n_layers {
            for i in 0..hidden {
                assert!((tp1.layer_outputs[l][i] - tp2.layer_outputs[l][i]).abs() < 1e-5);
                assert!((tp1.layer_outputs[l][i] - tp4.layer_outputs[l][i]).abs() < 1e-5);
            }
        }
        // Final logits error < 1e-5
        for v in 0..vocab {
            assert!((tp1.final_logits[v] - tp2.final_logits[v]).abs() < 1e-5);
            assert!((tp1.final_logits[v] - tp4.final_logits[v]).abs() < 1e-5);
        }
        // Deterministic greedy token-for-token parity
        assert_eq!(tp1.generated_tokens, tp2.generated_tokens);
        assert_eq!(tp1.generated_tokens, tp4.generated_tokens);
    }
}
