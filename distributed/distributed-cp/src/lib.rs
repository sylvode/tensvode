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

/// Row-wise Context-Parallel partition metadata (D19A).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpRowPartition {
    pub total_rows: usize,
    pub row_width: usize,
    pub cp_rank: usize,
    pub cp_size: usize,
    pub row_start: usize,
    pub row_end: usize,
    pub scalar_start: usize,
    pub scalar_end: usize,
}

/// Computes exact balanced row-wise boundary `b(r) = r * (n / p) + min(r, n % p)` and scalar
/// offsets for rank `cp_rank` of `cp_size` ranks, allowing empty slices when `cp_size > num_rows`
/// and checking all bounds & multiplications for overflow (D19A).
pub fn cp_row_partition_checked(
    num_rows: usize,
    row_width: usize,
    cp_rank: usize,
    cp_size: usize,
) -> CoreResult<CpRowPartition> {
    if cp_size == 0 || row_width == 0 {
        return Err(CoreError::InvalidLayout(
            "cp_row_partition_checked requires cp_size > 0 and row_width > 0",
        ));
    }
    if cp_rank >= cp_size {
        return Err(CoreError::InvalidLayout(
            "cp_row_partition_checked cp_rank out of bounds",
        ));
    }
    let base = num_rows / cp_size;
    let rem = num_rows % cp_size;
    let boundary = |r: usize| -> CoreResult<usize> {
        r.checked_mul(base)
            .and_then(|v| v.checked_add(r.min(rem)))
            .ok_or(CoreError::InvalidLayout("CP row boundary overflow"))
    };
    let row_start = boundary(cp_rank)?;
    let row_end = boundary(cp_rank + 1)?;
    let scalar_start = row_start
        .checked_mul(row_width)
        .ok_or(CoreError::InvalidLayout("CP scalar_start overflow"))?;
    let scalar_end = row_end
        .checked_mul(row_width)
        .ok_or(CoreError::InvalidLayout("CP scalar_end overflow"))?;
    Ok(CpRowPartition {
        total_rows: num_rows,
        row_width,
        cp_rank,
        cp_size,
        row_start,
        row_end,
        scalar_start,
        scalar_end,
    })
}

/// Slices a row-major `[num_rows, row_width]` flat sequence across `cp_size` CP ranks without
/// splitting any row mid-width (`5x4 / 3 -> 8, 8, 4` scalars) (D19A).
pub fn slice_rows_for_cp_checked<T: Clone>(
    rows_flat: &[T],
    num_rows: usize,
    row_width: usize,
    cp_rank: usize,
    cp_size: usize,
) -> CoreResult<(Vec<T>, CpRowPartition)> {
    let expected_len = num_rows
        .checked_mul(row_width)
        .ok_or(CoreError::InvalidLayout("CP flat buffer length overflow"))?;
    if rows_flat.len() != expected_len {
        return Err(CoreError::InvalidLayout(
            "slice_rows_for_cp_checked buffer length != num_rows * row_width",
        ));
    }
    let part = cp_row_partition_checked(num_rows, row_width, cp_rank, cp_size)?;
    Ok((rows_flat[part.scalar_start..part.scalar_end].to_vec(), part))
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
        if !q_chunks[r].iter().all(|x| x.is_finite())
            || !k_chunks[r].iter().all(|x| x.is_finite())
            || !v_chunks[r].iter().all(|x| x.is_finite())
        {
            return Err(CoreError::NumericalFault(
                "ring_attention_causal_forward received non-finite Q/K/V",
            ));
        }
        let len = q_chunks[r].len() / head_dim;
        chunk_starts.push(offset);
        chunk_lens.push(len);
        offset = offset.checked_add(len).ok_or(CoreError::InvalidLayout(
            "CP total sequence length overflow",
        ))?;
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
    let reduced = cp_comm.all_reduce_sum_f64(&[local_valid_tokens as f64])?;
    let Some(&sum) = reduced.first() else {
        return Err(CoreError::NumericalFault(
            "reduce_cp_valid_denominator received empty collective output",
        ));
    };
    if !sum.is_finite() || sum < 0.0 || sum > (usize::MAX as f64) {
        return Err(CoreError::NumericalFault(
            "reduce_cp_valid_denominator received non-finite, negative, or overflowing sum",
        ));
    }
    let rounded = sum.round();
    if (sum - rounded).abs() > 1e-6 {
        return Err(CoreError::NumericalFault(
            "reduce_cp_valid_denominator received non-integer token count",
        ));
    }
    Ok(rounded as usize)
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

    #[test]
    fn d19_row_partition_5x4_over_3_yields_8_8_4_empty_ranks_and_future_invariance() {
        let num_rows = 5_usize;
        let head_dim = 4_usize;
        let q: Vec<f32> = (0..num_rows * head_dim)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let k: Vec<f32> = (0..num_rows * head_dim)
            .map(|i| ((i as f32) * 0.23).cos())
            .collect();
        let v: Vec<f32> = (0..num_rows * head_dim)
            .map(|i| ((i as f32) - 10.0) * 0.15)
            .collect();

        // 5x4 across 3 ranks -> exact scalar sizes 8, 8, 4!
        let mut q_chunks = Vec::new();
        let mut k_chunks = Vec::new();
        let mut v_chunks = Vec::new();
        let mut lens = Vec::new();
        for r in 0..3 {
            let (qc, p) = slice_rows_for_cp_checked(&q, num_rows, head_dim, r, 3).unwrap();
            let (kc, _) = slice_rows_for_cp_checked(&k, num_rows, head_dim, r, 3).unwrap();
            let (vc, _) = slice_rows_for_cp_checked(&v, num_rows, head_dim, r, 3).unwrap();
            lens.push(qc.len());
            assert_eq!(qc.len(), (p.row_end - p.row_start) * head_dim);
            q_chunks.push(qc);
            k_chunks.push(kc);
            v_chunks.push(vc);
        }
        assert_eq!(lens, vec![8, 8, 4]);

        let single = ring_attention_causal_forward(
            std::slice::from_ref(&q),
            std::slice::from_ref(&k),
            std::slice::from_ref(&v),
            head_dim,
        )
        .unwrap();
        let ring =
            ring_attention_causal_forward(&q_chunks, &k_chunks, &v_chunks, head_dim).unwrap();
        let stitched: Vec<f32> = ring.into_iter().flatten().collect();
        for (&a, &b) in stitched.iter().zip(single[0].iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // Future-value perturbation on row 4 MUST NOT alter rows 0..4!
        let mut v_pert = v.clone();
        for x in &mut v_pert[16..20] {
            *x += 999.0;
        }
        let v_pert_chunks: Vec<Vec<f32>> = (0..3)
            .map(|r| {
                slice_rows_for_cp_checked(&v_pert, num_rows, head_dim, r, 3)
                    .unwrap()
                    .0
            })
            .collect();
        let ring_pert =
            ring_attention_causal_forward(&q_chunks, &k_chunks, &v_pert_chunks, head_dim).unwrap();
        let stitched_pert: Vec<f32> = ring_pert.into_iter().flatten().collect();
        for i in 0..16 {
            assert_eq!(stitched[i].to_bits(), stitched_pert[i].to_bits());
        }

        // More ranks than rows (cp_size = 7 > num_rows = 5): trailing ranks get empty slices
        let q7: Vec<Vec<f32>> = (0..7)
            .map(|r| {
                slice_rows_for_cp_checked(&q, num_rows, head_dim, r, 7)
                    .unwrap()
                    .0
            })
            .collect();
        assert_eq!(q7[5].len(), 0);
        assert_eq!(q7[6].len(), 0);
        let k7: Vec<Vec<f32>> = (0..7)
            .map(|r| {
                slice_rows_for_cp_checked(&k, num_rows, head_dim, r, 7)
                    .unwrap()
                    .0
            })
            .collect();
        let v7: Vec<Vec<f32>> = (0..7)
            .map(|r| {
                slice_rows_for_cp_checked(&v, num_rows, head_dim, r, 7)
                    .unwrap()
                    .0
            })
            .collect();
        let ring7 = ring_attention_causal_forward(&q7, &k7, &v7, head_dim).unwrap();
        assert_eq!(ring7[5].len(), 0);
        assert_eq!(ring7[6].len(), 0);

        // Out-of-bounds rank and overflow rejected
        assert!(cp_row_partition_checked(5, 4, 3, 3).is_err());
        assert!(cp_row_partition_checked(usize::MAX, 4, 0, 2).is_err());
    }

    #[test]
    fn reduce_cp_valid_denominator_validates_sum_and_rejects_faults() {
        struct FixedF64Comm(Vec<f64>);
        impl CollectiveCommunicator for FixedF64Comm {
            fn rank(&self) -> usize {
                0
            }
            fn world_size(&self) -> usize {
                2
            }
            fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
                Ok(local.to_vec())
            }
            fn all_reduce_sum_f64(&self, _local: &[f64]) -> CoreResult<Vec<f64>> {
                Ok(self.0.clone())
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

        let ok_comm = FixedF64Comm(vec![1024.0]);
        assert_eq!(reduce_cp_valid_denominator(512, &ok_comm).unwrap(), 1024);

        // Negative controls: NaN, Inf, negative, fractional, empty MUST fail closed
        assert!(reduce_cp_valid_denominator(10, &FixedF64Comm(vec![f64::NAN])).is_err());
        assert!(reduce_cp_valid_denominator(10, &FixedF64Comm(vec![f64::INFINITY])).is_err());
        assert!(reduce_cp_valid_denominator(10, &FixedF64Comm(vec![-1.0])).is_err());
        assert!(reduce_cp_valid_denominator(10, &FixedF64Comm(vec![12.5])).is_err());
        assert!(reduce_cp_valid_denominator(10, &FixedF64Comm(vec![])).is_err());
    }
}
