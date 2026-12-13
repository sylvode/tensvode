//! `tensvode-autodiff-recurrent` — Differentiable BPTT linear-recurrent scan (`h_t = decay * h_{t-1} + u_t`)
//! and chunked truncated/full BPTT state carrier for hybrid GQA + recurrent training.

use tensvode_autodiff_tape::{AutodiffTape, TapeOp, VarId};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentScanOutput {
    /// Flattened `[seq_len, dim]` trajectory tensor on `AutodiffTape`.
    pub trajectory_var: VarId,
    pub seq_len: usize,
    pub dim: usize,
}

/// Differentiable linear recurrent scan $h_t = d \odot h_{t-1} + u_t$ over `t = 0..seq_len`.
pub fn var_linear_recurrent_scan(
    tape: &mut AutodiffTape,
    h0: VarId,
    u: VarId,
    decay: VarId,
    seq_len: usize,
    dim: usize,
) -> CoreResult<VarId> {
    let nh = tape.node(h0)?;
    let nu = tape.node(u)?;
    let nd = tape.node(decay)?;
    if dim == 0
        || nh.values.len() != dim
        || nd.values.len() != dim
        || nu.values.len() != seq_len * dim
    {
        return Err(CoreError::InvalidLayout(
            "var_linear_recurrent_scan shape mismatch",
        ));
    }
    let mut cur = nh.values.clone();
    let mut out = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        for (c, cur_val) in cur.iter_mut().enumerate() {
            *cur_val = nd.values[c] * (*cur_val) + nu.values[t * dim + c];
        }
        out.extend_from_slice(&cur);
    }
    let req = nh.requires_grad || nu.requires_grad || nd.requires_grad;
    Ok(tape.push_node(
        out,
        req,
        TapeOp::LinearRecurrentScan {
            h0,
            u,
            decay,
            seq_len,
            dim,
        },
    ))
}

/// Multi-chunk recurrent BPTT runner: splits `u` (`[total_seq_len, dim]`) into chunks of `chunk_len`
/// and optionally detaches `h_{chunk_end}` (`detach_between_chunks == true` for TBPTT, `false` for exact full BPTT).
pub fn var_chunked_recurrent_bptt(
    tape: &mut AutodiffTape,
    initial_h0: &[f64],
    u_chunks: &[Vec<f64>],
    decay: VarId,
    dim: usize,
    detach_between_chunks: bool,
) -> CoreResult<(Vec<VarId>, Vec<f64>)> {
    if dim == 0 || initial_h0.len() != dim {
        return Err(CoreError::InvalidLayout("invalid initial_h0 dim"));
    }
    let mut chunk_vars = Vec::with_capacity(u_chunks.len());
    let mut h_prev_vals = initial_h0.to_vec();
    let mut h_prev_var = tape.leaf(h_prev_vals.clone(), !detach_between_chunks);

    for chunk in u_chunks {
        if chunk.is_empty() || chunk.len() % dim != 0 {
            return Err(CoreError::InvalidLayout(
                "u_chunk length not divisible by dim",
            ));
        }
        let step_len = chunk.len() / dim;
        let u_var = tape.leaf(chunk.clone(), true);
        let traj = var_linear_recurrent_scan(tape, h_prev_var, u_var, decay, step_len, dim)?;
        chunk_vars.push(traj);

        let traj_vals = &tape.node(traj)?.values;
        h_prev_vals = traj_vals[(step_len - 1) * dim..step_len * dim].to_vec();
        // When `detach_between_chunks` is true, start next chunk from a non-differentiable leaf boundary;
        // otherwise extract final state via linear projection `E_last * traj` so gradients flow across chunks!
        if detach_between_chunks {
            h_prev_var = tape.leaf(h_prev_vals.clone(), false);
        } else {
            let mut selector = vec![0.0_f64; step_len];
            selector[step_len - 1] = 1.0;
            let sel_var = tape.leaf(selector, false);
            // `[1, step_len] x [step_len, dim] -> [1, dim]`
            let sel_vals = h_prev_vals.clone();
            let req = tape.node(traj)?.requires_grad;
            h_prev_var = tape.push_node(
                sel_vals,
                req,
                TapeOp::MatMul {
                    a: sel_var,
                    b: traj,
                    m: 1,
                    k: step_len,
                    n: dim,
                },
            );
        }
    }
    Ok((chunk_vars, h_prev_vals))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_autodiff_grad::backward;

    #[test]
    fn bptt_recurrent_scan_matches_central_finite_differences_and_multi_chunk_full_bptt() {
        let h0_v = [0.4_f64, -0.3];
        let u_v = [0.5_f64, -0.2, 0.1, 0.8, -0.6, 0.3]; // seq_len = 3, dim = 2
        let d_v = [0.85_f64, 0.65];

        let mut tape = AutodiffTape::new();
        let h0 = tape.leaf(h0_v.to_vec(), true);
        let u = tape.leaf(u_v.to_vec(), true);
        let decay = tape.leaf(d_v.to_vec(), true);
        let traj = var_linear_recurrent_scan(&mut tape, h0, u, decay, 3, 2).unwrap();
        let sq = tape.push_node(
            tape.node(traj)
                .unwrap()
                .values
                .iter()
                .map(|x| x * x)
                .collect(),
            true,
            TapeOp::Mul { a: traj, b: traj },
        );
        let loss = tape.push_node(
            vec![tape.node(sq).unwrap().values.iter().sum()],
            true,
            TapeOp::SumAll { a: sq },
        );
        let grads = backward(&tape, loss).unwrap();

        // Central finite difference verification on `decay[0]`
        let eps = 1e-6_f64;
        let eval_loss = |d0: f64| -> f64 {
            let mut t = AutodiffTape::new();
            let h = t.leaf(h0_v.to_vec(), false);
            let uv = t.leaf(u_v.to_vec(), false);
            let dv = t.leaf(vec![d0, d_v[1]], false);
            let tr = var_linear_recurrent_scan(&mut t, h, uv, dv, 3, 2).unwrap();
            t.node(tr).unwrap().values.iter().map(|x| x * x).sum()
        };
        let fd_d0 = (eval_loss(d_v[0] + eps) - eval_loss(d_v[0] - eps)) / (2.0 * eps);
        let ad_d0 = grads.get(decay).unwrap()[0];
        assert!((ad_d0 - fd_d0).abs() < 1e-7);

        // Multi-chunk full BPTT (chunks of len 2 + len 1) MUST yield identical decay gradients!
        let mut ctape = AutodiffTape::new();
        let cdecay = ctape.leaf(d_v.to_vec(), true);
        let chunks = vec![u_v[0..4].to_vec(), u_v[4..6].to_vec()];
        let (cvars, _) =
            var_chunked_recurrent_bptt(&mut ctape, &h0_v, &chunks, cdecay, 2, false).unwrap();
        let s0_sq = ctape.push_node(
            ctape
                .node(cvars[0])
                .unwrap()
                .values
                .iter()
                .map(|x| x * x)
                .collect(),
            true,
            TapeOp::Mul {
                a: cvars[0],
                b: cvars[0],
            },
        );
        let s1_sq = ctape.push_node(
            ctape
                .node(cvars[1])
                .unwrap()
                .values
                .iter()
                .map(|x| x * x)
                .collect(),
            true,
            TapeOp::Mul {
                a: cvars[1],
                b: cvars[1],
            },
        );
        let l0 = ctape.push_node(
            vec![ctape.node(s0_sq).unwrap().values.iter().sum()],
            true,
            TapeOp::SumAll { a: s0_sq },
        );
        let l1 = ctape.push_node(
            vec![ctape.node(s1_sq).unwrap().values.iter().sum()],
            true,
            TapeOp::SumAll { a: s1_sq },
        );
        let total_l = ctape.push_node(
            vec![ctape.node(l0).unwrap().values[0] + ctape.node(l1).unwrap().values[0]],
            true,
            TapeOp::Add { a: l0, b: l1 },
        );
        let cgrads = backward(&ctape, total_l).unwrap();
        assert!((cgrads.get(cdecay).unwrap()[0] - ad_d0).abs() < 1e-11);
    }
}
