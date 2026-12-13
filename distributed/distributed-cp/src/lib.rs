//! `tensvode-distributed-cp` — Sequence-dimension Context Parallelism (`CP`) with exact online
//! FlashAttention Log-Sum-Exp (`LSE`) Ring Attention KV circulation and global valid-token
//! denominator aggregation.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

#[must_use]
pub fn slice_sequence_for_cp<T: Clone>(seq: &[T], cp_rank: usize, cp_size: usize) -> Vec<T> {
    if cp_size <= 1 || seq.is_empty() {
        return seq.to_vec();
    }
    let chunk = seq.len().div_ceil(cp_size);
    let start = (cp_rank * chunk).min(seq.len());
    let end = (start + chunk).min(seq.len());
    seq[start..end].to_vec()
}

/// Evaluates Context-Parallel Ring Attention across `cp_size` sequence chunks (`q_chunks`, `k_chunks`, `v_chunks`),
/// circulating `(K_step, V_step)` around all `cp_size` ring hops and merging block attention outputs
/// via exact online `(running_max, running_exp_sum, running_acc)` LSE rescaling!
pub fn ring_attention_causal_forward(
    q_chunks: &[Vec<f32>],
    k_chunks: &[Vec<f32>],
    v_chunks: &[Vec<f32>],
    head_dim: usize,
) -> CoreResult<Vec<Vec<f32>>> {
    let cp_size = q_chunks.len();
    if cp_size == 0 || head_dim == 0 || k_chunks.len() != cp_size || v_chunks.len() != cp_size {
        return Err(CoreError::InvalidLayout(
            "ring_attention_causal_forward invalid chunk array dimensions",
        ));
    }

    let mut chunk_lens = Vec::with_capacity(cp_size);
    let mut chunk_starts = Vec::with_capacity(cp_size);
    let mut offset = 0_usize;
    for r in 0..cp_size {
        if q_chunks[r].len() % head_dim != 0
            || q_chunks[r].len() != k_chunks[r].len()
            || q_chunks[r].len() != v_chunks[r].len()
        {
            return Err(CoreError::InvalidLayout(
                "Q/K/V chunk length mismatch or not divisible by head_dim",
            ));
        }
        let len = q_chunks[r].len() / head_dim;
        chunk_starts.push(offset);
        chunk_lens.push(len);
        offset += len;
    }

    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut rank_outputs = Vec::with_capacity(cp_size);

    for my_rank in 0..cp_size {
        let q_len = chunk_lens[my_rank];
        let q_global_base = chunk_starts[my_rank];
        let my_q = &q_chunks[my_rank];

        let mut m_run = vec![f64::NEG_INFINITY; q_len];
        let mut l_run = vec![0.0_f64; q_len];
        let mut o_run = vec![0.0_f64; q_len * head_dim];

        // Ring pass `hop = 0..cp_size`: receive KV block from `src_rank = (my_rank + cp_size - hop) % cp_size`
        for hop in 0..cp_size {
            let src_rank = (my_rank + cp_size - hop) % cp_size;
            let kv_len = chunk_lens[src_rank];
            let kv_global_base = chunk_starts[src_rank];
            // Causal short-circuit: if the entire incoming KV block lies strictly in the future, skip compute!
            if kv_global_base > q_global_base + q_len.saturating_sub(1) {
                continue;
            }
            let k_blk = &k_chunks[src_rank];
            let v_blk = &v_chunks[src_rank];

            for qi in 0..q_len {
                let g_q = q_global_base + qi;
                let q_row = &my_q[qi * head_dim..(qi + 1) * head_dim];
                for ki in 0..kv_len {
                    let g_k = kv_global_base + ki;
                    if g_k > g_q {
                        continue;
                    }
                    let k_row = &k_blk[ki * head_dim..(ki + 1) * head_dim];
                    let v_row = &v_blk[ki * head_dim..(ki + 1) * head_dim];
                    let score = q_row
                        .iter()
                        .zip(k_row.iter())
                        .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
                        .sum::<f64>()
                        * scale;

                    let m_prev = m_run[qi];
                    let m_new = m_prev.max(score);
                    let alpha = if m_prev.is_finite() {
                        (m_prev - m_new).exp()
                    } else {
                        0.0
                    };
                    let beta = (score - m_new).exp();
                    m_run[qi] = m_new;
                    l_run[qi] = l_run[qi] * alpha + beta;

                    let o_slice = &mut o_run[qi * head_dim..(qi + 1) * head_dim];
                    for d in 0..head_dim {
                        o_slice[d] = o_slice[d] * alpha + beta * f64::from(v_row[d]);
                    }
                }
            }
        }

        let mut out_f32 = vec![0.0_f32; q_len * head_dim];
        for qi in 0..q_len {
            let denom = l_run[qi].max(1e-30);
            for d in 0..head_dim {
                out_f32[qi * head_dim + d] = (o_run[qi * head_dim + d] / denom) as f32;
            }
        }
        rank_outputs.push(out_f32);
    }

    Ok(rank_outputs)
}

/// Sums `local_valid_tokens` across the Context-Parallel subgroup so sequence-sharded cross-entropy
/// uses the exact global valid token denominator $D_{\text{CP}}$!
pub fn reduce_cp_valid_denominator(
    local_valid_tokens: usize,
    cp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<usize> {
    let sum = cp_comm.all_reduce_sum_f64(&[local_valid_tokens as f64])?[0];
    Ok(sum.round() as usize)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn three_rank_ring_attention_matches_single_rank_full_causal_attention_to_1e6() {
        let head_dim = 4_usize;
        // 6 tokens x 4 head_dim = 24 floats
        let q_full: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.13).sin()).collect();
        let k_full: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.29).cos()).collect();
        let v_full: Vec<f32> = (0..24).map(|i| ((i as f32) - 12.0) * 0.1).collect();

        // Single-rank reference (`cp_size = 1`)
        let single = ring_attention_causal_forward(
            std::slice::from_ref(&q_full),
            std::slice::from_ref(&k_full),
            std::slice::from_ref(&v_full),
            head_dim,
        )
        .unwrap();

        // 3-rank Context-Parallel Ring Attention (`2 tokens` per rank)
        let q_cp: Vec<Vec<f32>> = (0..3)
            .map(|r| slice_sequence_for_cp(&q_full, r, 3))
            .collect();
        let k_cp: Vec<Vec<f32>> = (0..3)
            .map(|r| slice_sequence_for_cp(&k_full, r, 3))
            .collect();
        let v_cp: Vec<Vec<f32>> = (0..3)
            .map(|r| slice_sequence_for_cp(&v_full, r, 3))
            .collect();
        let ring_chunks = ring_attention_causal_forward(&q_cp, &k_cp, &v_cp, head_dim).unwrap();
        let stitched: Vec<f32> = ring_chunks.into_iter().flatten().collect();

        assert_eq!(stitched.len(), single[0].len());
        for (a, b) in stitched.iter().zip(single[0].iter()) {
            assert!((a - b).abs() < 1e-6, "ring={a} vs single={b}");
        }
    }
}
