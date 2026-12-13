//! `tensvode-trainer-loss` — Two-class distributed loss reduction contracts:
//! 1. **Additive Token/Sample Losses**: Global valid-denominator `(S_global, D_global)` reduction
//!    with `Zero-Denominator Bypass` (`D_global == 0`).
//! 2. **Cross-Sample Contrastive InfoNCE**: Differentiable `AllGather` forward + **`ReduceScatter`**
//!    backward so cross-rank negative gradients flow back to every peer rank identically to single-card!

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;

#[derive(Clone, Debug, PartialEq)]
pub enum GlobalAdditiveLossOutcome {
    ZeroDenominatorBypass,
    Active {
        global_loss: f64,
        global_valid_tokens: usize,
        local_logits_grad: Vec<f32>,
    },
}

/// Computes exact global-denominator cross-entropy loss `S_global / D_global` and local logits
/// gradient scaled by `1 / D_global` across unbalanced ranks!
pub fn compute_global_additive_ce_with_grad(
    local_logits: &[f32],
    local_targets: &[Option<usize>],
    vocab_size: usize,
    dp_cp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<GlobalAdditiveLossOutcome> {
    if vocab_size == 0 || local_logits.len() != local_targets.len() * vocab_size {
        return Err(CoreError::InvalidLayout(
            "compute_global_additive_ce_with_grad shape mismatch",
        ));
    }
    let mut s_local = 0.0_f64;
    let mut d_local = 0_usize;
    let mut probs_rows: Vec<Option<(usize, Vec<f64>)>> = Vec::with_capacity(local_targets.len());

    for (r, tgt_opt) in local_targets.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            probs_rows.push(None);
            continue;
        };
        if tgt >= vocab_size {
            return Err(CoreError::InvalidLayout("target index exceeds vocab_size"));
        }
        let slice = &local_logits[r * vocab_size..(r + 1) * vocab_size];
        let max_l = slice
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = slice
            .iter()
            .map(|&v| (f64::from(v) - max_l).exp())
            .collect();
        let sum_e: f64 = exps.iter().sum();
        let lse = max_l + sum_e.ln();
        s_local += lse - f64::from(slice[tgt]);
        d_local += 1;
        let probs: Vec<f64> = exps.into_iter().map(|e| e / sum_e).collect();
        probs_rows.push(Some((tgt, probs)));
    }

    let reduced = dp_cp_comm.all_reduce_sum_f64(&[s_local, d_local as f64])?;
    let s_global = reduced[0];
    let d_global = reduced[1].round() as usize;

    if d_global == 0 {
        return Ok(GlobalAdditiveLossOutcome::ZeroDenominatorBypass);
    }

    let inv_d = 1.0 / (d_global as f64);
    let mut grad = vec![0.0_f32; local_logits.len()];
    for (r, row_opt) in probs_rows.into_iter().enumerate() {
        if let Some((tgt, probs)) = row_opt {
            for c in 0..vocab_size {
                let ind = if c == tgt { 1.0 } else { 0.0 };
                grad[r * vocab_size + c] = ((probs[c] - ind) * inv_d) as f32;
            }
        }
    }

    Ok(GlobalAdditiveLossOutcome::Active {
        global_loss: s_global * inv_d,
        global_valid_tokens: d_global,
        local_logits_grad: grad,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContrastiveGradOutcome {
    pub global_loss: f64,
    pub grad_local_queries: Vec<f32>,
    pub grad_local_keys: Vec<f32>,
}

/// Differentiable Cross-Rank Contrastive InfoNCE:
/// - Forward: `AllGather`s `keys` (`[B_local, D]`) from all `W` DP ranks into `K_all` (`[W*B_local, D]`).
///   Each local query `q_i` (`global_i = rank * B_local + i`) contrasts against ALL `W * B_local` keys
///   with positive target `pos_j = global_i`, weighted by `1 / (W * B_local)`.
/// - Backward:
///   - `dQ_local[i]` is computed directly from row `i`'s softmax probabilities over `K_all`.
///   - `dK_all_from_this_rank` (`[W*B_local, D]`) accumulates gradients onto ALL ranks' keys from this rank's queries,
///     and **`dp_comm.reduce_scatter_sum_f32(&dK_all_from_this_rank)`** routes every peer rank's negative-key
///     gradient contributions back to the owning rank!
pub fn compute_global_infonce_with_grad(
    local_queries: &[f32],
    local_keys: &[f32],
    local_batch: usize,
    embed_dim: usize,
    temperature: f64,
    dp_comm: &dyn CollectiveCommunicator,
) -> CoreResult<ContrastiveGradOutcome> {
    if local_batch == 0
        || embed_dim == 0
        || temperature <= 0.0
        || local_queries.len() != local_batch * embed_dim
        || local_keys.len() != local_batch * embed_dim
    {
        return Err(CoreError::InvalidLayout(
            "invalid inputs to compute_global_infonce_with_grad",
        ));
    }

    let k_all = dp_comm.all_gather_f32(local_keys)?;
    let w = dp_comm.world_size();
    let global_batch = w * local_batch;
    let inv_temp = 1.0 / temperature;
    let inv_n_global = 1.0 / (global_batch as f64);

    let mut local_loss_sum = 0.0_f64;
    let mut grad_q = vec![0.0_f32; local_batch * embed_dim];
    let mut grad_k_all_contrib = vec![0.0_f64; global_batch * embed_dim];

    for i in 0..local_batch {
        let global_pos = dp_comm.rank() * local_batch + i;
        let q_row = &local_queries[i * embed_dim..(i + 1) * embed_dim];

        let mut logits = Vec::with_capacity(global_batch);
        let mut max_l = f64::NEG_INFINITY;
        for j in 0..global_batch {
            let k_row = &k_all[j * embed_dim..(j + 1) * embed_dim];
            let mut dot = 0.0_f64;
            for d in 0..embed_dim {
                dot += f64::from(q_row[d]) * f64::from(k_row[d]);
            }
            let s = dot * inv_temp;
            if s > max_l {
                max_l = s;
            }
            logits.push(s);
        }

        let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
        let sum_e: f64 = exps.iter().sum();
        let lse = max_l + sum_e.ln();
        local_loss_sum += lse - logits[global_pos];

        let scale = inv_n_global * inv_temp;
        for j in 0..global_batch {
            let prob = exps[j] / sum_e;
            let coeff = (prob - if j == global_pos { 1.0 } else { 0.0 }) * scale;
            let k_row = &k_all[j * embed_dim..(j + 1) * embed_dim];
            for d in 0..embed_dim {
                grad_q[i * embed_dim + d] += (coeff * f64::from(k_row[d])) as f32;
                grad_k_all_contrib[j * embed_dim + d] += coeff * f64::from(q_row[d]);
            }
        }
    }

    let global_loss_vec = dp_comm.all_reduce_sum_f64(&[local_loss_sum * inv_n_global])?;
    let grad_k_all_f32: Vec<f32> = grad_k_all_contrib.into_iter().map(|v| v as f32).collect();
    // Differentiable cross-rank backward via ReduceScatter!
    let grad_k_local = dp_comm.reduce_scatter_sum_f32(&grad_k_all_f32)?;

    Ok(ContrastiveGradOutcome {
        global_loss: global_loss_vec[0],
        grad_local_queries: grad_q,
        grad_local_keys: grad_k_local,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::thread;
    use tensvode_distributed_ccl::InProcessRankComm;
    use tensvode_distributed_core::SingleProcessComm;

    #[test]
    fn imbalanced_additive_ce_and_zero_denominator_match_single_card() {
        // Single-card merged batch of 4 tokens: row 0 valid, rows 1..3 valid (total 4 valid)
        // vs 2-rank split where Rank 0 has ONLY 1 valid token (+ 1 masked) and Rank 1 has 3 valid tokens!
        let logits_all: Vec<f32> = vec![
            1.2, -0.4, 0.3, // tok 0 (valid, target 0)
            9.9, 9.9, 9.9, // tok 1 (MASKED on rank 0!)
            -0.5, 1.5, 0.2, // tok 2 (valid on rank 1, target 1)
            0.1, -0.2, 0.8, // tok 3 (valid on rank 1, target 2)
        ];
        let targets_all = vec![Some(0), None, Some(1), Some(2)];
        let single =
            compute_global_additive_ce_with_grad(&logits_all, &targets_all, 3, &SingleProcessComm)
                .unwrap();

        let comms = InProcessRankComm::create_world(2);
        let l0 = logits_all[..6].to_vec();
        let t0 = targets_all[..2].to_vec();
        let l1 = logits_all[6..].to_vec();
        let t1 = targets_all[2..].to_vec();

        let c0 = comms[0].clone();
        let c1 = comms[1].clone();
        let h0 =
            thread::spawn(move || compute_global_additive_ce_with_grad(&l0, &t0, 3, &c0).unwrap());
        let h1 =
            thread::spawn(move || compute_global_additive_ce_with_grad(&l1, &t1, 3, &c1).unwrap());
        let r0 = h0.join().unwrap();
        let r1 = h1.join().unwrap();

        let (
            GlobalAdditiveLossOutcome::Active {
                global_loss: ls,
                local_logits_grad: gs,
                ..
            },
            GlobalAdditiveLossOutcome::Active {
                global_loss: l_r0,
                local_logits_grad: g_r0,
                ..
            },
            GlobalAdditiveLossOutcome::Active {
                global_loss: l_r1,
                local_logits_grad: g_r1,
                ..
            },
        ) = (single, r0, r1)
        else {
            panic!("expected Active outcomes");
        };

        assert!((ls - l_r0).abs() < 1e-12 && (ls - l_r1).abs() < 1e-12);
        for (a, b) in gs[..6].iter().zip(g_r0.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (a, b) in gs[6..].iter().zip(g_r1.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        // All-masked batch across both ranks -> ZeroDenominatorBypass!
        let comms_z = InProcessRankComm::create_world(2);
        let cz0 = comms_z[0].clone();
        let cz1 = comms_z[1].clone();
        let hz0 = thread::spawn(move || {
            compute_global_additive_ce_with_grad(&[1.0, 2.0], &[None], 2, &cz0).unwrap()
        });
        let hz1 = thread::spawn(move || {
            compute_global_additive_ce_with_grad(&[3.0, 4.0], &[None], 2, &cz1).unwrap()
        });
        assert_eq!(
            hz0.join().unwrap(),
            GlobalAdditiveLossOutcome::ZeroDenominatorBypass
        );
        assert_eq!(
            hz1.join().unwrap(),
            GlobalAdditiveLossOutcome::ZeroDenominatorBypass
        );
    }

    #[test]
    fn cross_rank_infonce_allgather_reducescatter_matches_single_card_merged_batch() {
        // Merged batch B = 4, D = 3 vs 2-rank DP with B_local = 2 each!
        let q_all: Vec<f32> = vec![
            0.8, -0.2, 0.5, // sample 0 (rank 0)
            -0.3, 0.9, 0.1, // sample 1 (rank 0)
            0.4, 0.4, -0.7, // sample 2 (rank 1)
            -0.6, -0.1, 0.8, // sample 3 (rank 1)
        ];
        let k_all: Vec<f32> = vec![
            0.7, -0.1, 0.6, // key 0 (rank 0)
            -0.2, 0.8, 0.2, // key 1 (rank 0)
            0.5, 0.3, -0.6, // key 2 (rank 1)
            -0.5, -0.2, 0.7, // key 3 (rank 1)
        ];
        let temp = 0.07;

        let single =
            compute_global_infonce_with_grad(&q_all, &k_all, 4, 3, temp, &SingleProcessComm)
                .unwrap();

        let comms = InProcessRankComm::create_world(2);
        let q0 = q_all[..6].to_vec();
        let k0 = k_all[..6].to_vec();
        let q1 = q_all[6..].to_vec();
        let k1 = k_all[6..].to_vec();
        let c0 = comms[0].clone();
        let c1 = comms[1].clone();

        let h0 = thread::spawn(move || {
            compute_global_infonce_with_grad(&q0, &k0, 2, 3, temp, &c0).unwrap()
        });
        let h1 = thread::spawn(move || {
            compute_global_infonce_with_grad(&q1, &k1, 2, 3, temp, &c1).unwrap()
        });
        let r0 = h0.join().unwrap();
        let r1 = h1.join().unwrap();

        assert!((single.global_loss - r0.global_loss).abs() < 1e-12);
        assert!((single.global_loss - r1.global_loss).abs() < 1e-12);

        // Verify BOTH dQ and ReduceScattered dK match single-card merged batch!
        for (a, b) in single.grad_local_queries[..6]
            .iter()
            .zip(r0.grad_local_queries.iter())
        {
            assert!((a - b).abs() < 1e-5, "dQ rank0 mismatch: {a} vs {b}");
        }
        for (a, b) in single.grad_local_queries[6..]
            .iter()
            .zip(r1.grad_local_queries.iter())
        {
            assert!((a - b).abs() < 1e-5, "dQ rank1 mismatch: {a} vs {b}");
        }
        for (a, b) in single.grad_local_keys[..6]
            .iter()
            .zip(r0.grad_local_keys.iter())
        {
            assert!(
                (a - b).abs() < 1e-5,
                "dK rank0 ReduceScatter mismatch: {a} vs {b}"
            );
        }
        for (a, b) in single.grad_local_keys[6..]
            .iter()
            .zip(r1.grad_local_keys.iter())
        {
            assert!(
                (a - b).abs() < 1e-5,
                "dK rank1 ReduceScatter mismatch: {a} vs {b}"
            );
        }
    }
}
