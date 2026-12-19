//! `tensvode-autodiff-grad` — Exact reverse-topological backward engine for all `TapeOp`s
//! and multi-root MoE VJP operators (`B1.05`).

pub mod moe_vjp;
pub use moe_vjp::{
    LoadBalanceAuxResult, MoeRoutingFwdBwd, MoeSharedBranchNormPolicy, MoeSharedLayerBackward,
    ReluSqExpertFwdBwd, SwiGluExpertFwdBwd, check_routing_stability, gather_rows_fwd_bwd,
    guard_non_empty_target_update, load_balance_aux_loss_and_grad, moe_layer_with_shared_fwd_bwd,
    moe_topk_softmax_fwd_bwd, relu_sq_expert_fwd_bwd, scatter_add_rows_fwd_bwd,
    select_topk_softmax_renorm, swiglu_expert_fwd_bwd,
};

use tensvode_autodiff_tape::{AutodiffTape, TapeOp, VarId};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug)]
pub struct GradStore {
    grads: Vec<Option<Vec<f64>>>,
}

impl GradStore {
    #[must_use]
    pub fn get(&self, id: VarId) -> Option<&[f64]> {
        self.grads.get(id.0).and_then(|o| o.as_deref())
    }

    #[must_use]
    pub fn get_f32(&self, id: VarId) -> Option<Vec<f32>> {
        self.get(id).map(|s| s.iter().map(|&v| v as f32).collect())
    }
}

fn accum(grads: &mut [Option<Vec<f64>>], id: VarId, delta: &[f64]) {
    match &mut grads[id.0] {
        Some(existing) => {
            for (dst, &d) in existing.iter_mut().zip(delta.iter()) {
                *dst += d;
            }
        }
        slot @ None => {
            *slot = Some(delta.to_vec());
        }
    }
}

pub fn backward(tape: &AutodiffTape, loss_id: VarId) -> CoreResult<GradStore> {
    let n_nodes = tape.len();
    if loss_id.0 >= n_nodes {
        return Err(CoreError::InvalidLayout("loss VarId out of bounds"));
    }
    let loss_node = tape.node(loss_id)?;
    if loss_node.values.len() != 1 {
        return Err(CoreError::InvalidLayout(
            "backward requires scalar loss VarId of len 1",
        ));
    }
    multi_root_vjp(tape, &[(loss_id, vec![1.0_f64])])
}

/// Multi-root vector-Jacobian product (VJP) across arbitrary `(root_var, upstream_cotangent)` pairs.
pub fn multi_root_vjp(tape: &AutodiffTape, roots: &[(VarId, Vec<f64>)]) -> CoreResult<GradStore> {
    let n_nodes = tape.len();
    if roots.is_empty() {
        return Err(CoreError::InvalidLayout(
            "multi_root_vjp requires >= 1 root",
        ));
    }
    let mut grads: Vec<Option<Vec<f64>>> = vec![None; n_nodes];
    let mut max_root_idx = 0_usize;
    for (root_id, cotangent) in roots {
        if root_id.0 >= n_nodes {
            return Err(CoreError::InvalidLayout("root VarId out of bounds"));
        }
        let node = tape.node(*root_id)?;
        if node.values.len() != cotangent.len() {
            return Err(CoreError::InvalidLayout(
                "root cotangent length must match node value length",
            ));
        }
        if cotangent.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault("non-finite root cotangent"));
        }
        accum(&mut grads, *root_id, cotangent);
        if root_id.0 > max_root_idx {
            max_root_idx = root_id.0;
        }
    }

    let nodes = tape.nodes();
    for idx in (0..=max_root_idx).rev() {
        let Some(g_out) = grads[idx].clone() else {
            continue;
        };
        if !nodes[idx].requires_grad {
            continue;
        }
        match &nodes[idx].op {
            TapeOp::Leaf => {}
            TapeOp::Add { a, b } => {
                if nodes[a.0].requires_grad {
                    accum(&mut grads, *a, &g_out);
                }
                if nodes[b.0].requires_grad {
                    accum(&mut grads, *b, &g_out);
                }
            }
            TapeOp::Mul { a, b } => {
                if nodes[a.0].requires_grad {
                    let ga: Vec<f64> = g_out
                        .iter()
                        .zip(nodes[b.0].values.iter())
                        .map(|(&go, &bv)| go * bv)
                        .collect();
                    accum(&mut grads, *a, &ga);
                }
                if nodes[b.0].requires_grad {
                    let gb: Vec<f64> = g_out
                        .iter()
                        .zip(nodes[a.0].values.iter())
                        .map(|(&go, &av)| go * av)
                        .collect();
                    accum(&mut grads, *b, &gb);
                }
            }
            TapeOp::Scale { a, factor } => {
                if nodes[a.0].requires_grad {
                    let ga: Vec<f64> = g_out.iter().map(|&go| go * (*factor)).collect();
                    accum(&mut grads, *a, &ga);
                }
            }
            TapeOp::SumAll { a } => {
                if nodes[a.0].requires_grad {
                    let ga = vec![g_out[0]; nodes[a.0].values.len()];
                    accum(&mut grads, *a, &ga);
                }
            }
            TapeOp::MatMul { a, b, m, k, n } => {
                let av = &nodes[a.0].values;
                let bv = &nodes[b.0].values;
                if nodes[a.0].requires_grad {
                    // dA[m, k] = dC[m, n] * B^T[n, k]
                    let mut da = vec![0.0_f64; (*m) * (*k)];
                    for r in 0..*m {
                        for p in 0..*k {
                            let mut sum = 0.0_f64;
                            for c in 0..*n {
                                sum += g_out[r * (*n) + c] * bv[p * (*n) + c];
                            }
                            da[r * (*k) + p] = sum;
                        }
                    }
                    accum(&mut grads, *a, &da);
                }
                if nodes[b.0].requires_grad {
                    // dB[k, n] = A^T[k, m] * dC[m, n]
                    let mut db = vec![0.0_f64; (*k) * (*n)];
                    for p in 0..*k {
                        for c in 0..*n {
                            let mut sum = 0.0_f64;
                            for r in 0..*m {
                                sum += av[r * (*k) + p] * g_out[r * (*n) + c];
                            }
                            db[p * (*n) + c] = sum;
                        }
                    }
                    accum(&mut grads, *b, &db);
                }
            }
            TapeOp::RmsNorm { x, w, eps, hidden } => {
                let xv = &nodes[x.0].values;
                let wv = &nodes[w.0].values;
                let h = *hidden;
                let rows = xv.len() / h;
                let mut dx = vec![0.0_f64; xv.len()];
                let mut dw = vec![0.0_f64; h];

                for r in 0..rows {
                    let x_row = &xv[r * h..(r + 1) * h];
                    let g_row = &g_out[r * h..(r + 1) * h];
                    let ms = x_row.iter().map(|&v| v * v).sum::<f64>() / (h as f64);
                    let inv_rms = 1.0 / (ms + *eps).sqrt();
                    let inv_rms3 = inv_rms * inv_rms * inv_rms;

                    let mut dot_gxw = 0.0_f64;
                    for c in 0..h {
                        dw[c] += g_row[c] * x_row[c] * inv_rms;
                        dot_gxw += g_row[c] * wv[c] * x_row[c];
                    }
                    for c in 0..h {
                        dx[r * h + c] =
                            g_row[c] * wv[c] * inv_rms - x_row[c] * inv_rms3 * dot_gxw / (h as f64);
                    }
                }
                if nodes[x.0].requires_grad {
                    accum(&mut grads, *x, &dx);
                }
                if nodes[w.0].requires_grad {
                    accum(&mut grads, *w, &dw);
                }
            }
            TapeOp::SwiGlu { gate, up } => {
                let gv = &nodes[gate.0].values;
                let uv = &nodes[up.0].values;
                let mut dg = vec![0.0_f64; gv.len()];
                let mut du = vec![0.0_f64; uv.len()];
                for i in 0..gv.len() {
                    let g = gv[i];
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let silu = g * sig;
                    // d/dg (g * sig) = sig * (1 + g * (1 - sig))
                    let dsilu = sig * (1.0 + g * (1.0 - sig));
                    dg[i] = g_out[i] * uv[i] * dsilu;
                    du[i] = g_out[i] * silu;
                }
                if nodes[gate.0].requires_grad {
                    accum(&mut grads, *gate, &dg);
                }
                if nodes[up.0].requires_grad {
                    accum(&mut grads, *up, &du);
                }
            }
            TapeOp::LinearRecurrentScan {
                h0,
                u,
                decay,
                seq_len,
                dim,
            } => {
                let h0v = &nodes[h0.0].values;
                let _uv = &nodes[u.0].values;
                let dv = &nodes[decay.0].values;
                let out_states = &nodes[idx].values;
                let mut dh_next = vec![0.0_f64; *dim];
                let mut du = vec![0.0_f64; (*seq_len) * (*dim)];
                let mut d_decay = vec![0.0_f64; *dim];

                for t in (0..*seq_len).rev() {
                    let prev_h = if t == 0 {
                        h0v.as_slice()
                    } else {
                        &out_states[(t - 1) * (*dim)..t * (*dim)]
                    };
                    for c in 0..*dim {
                        let dh_total = g_out[t * (*dim) + c] + dh_next[c];
                        du[t * (*dim) + c] = dh_total;
                        d_decay[c] += dh_total * prev_h[c];
                        dh_next[c] = dh_total * dv[c];
                    }
                }
                if nodes[h0.0].requires_grad {
                    accum(&mut grads, *h0, &dh_next);
                }
                if nodes[u.0].requires_grad {
                    accum(&mut grads, *u, &du);
                }
                if nodes[decay.0].requires_grad {
                    accum(&mut grads, *decay, &d_decay);
                }
            }
            TapeOp::MeanCrossEntropy {
                logits,
                targets,
                vocab,
                inv_global_denom,
            } => {
                if nodes[logits.0].requires_grad {
                    let lv = &nodes[logits.0].values;
                    let scale = g_out[0] * (*inv_global_denom);
                    let mut dl = vec![0.0_f64; lv.len()];
                    for (row, tgt_opt) in targets.iter().enumerate() {
                        let Some(tgt) = *tgt_opt else {
                            continue;
                        };
                        let slice = &lv[row * (*vocab)..(row + 1) * (*vocab)];
                        let max_l = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let sum_exp: f64 = slice.iter().map(|&x| (x - max_l).exp()).sum();
                        let log_z = sum_exp.ln();
                        for c in 0..*vocab {
                            let prob = ((slice[c] - max_l) - log_z).exp();
                            let indicator = if c == tgt { 1.0 } else { 0.0 };
                            dl[row * (*vocab) + c] = scale * (prob - indicator);
                        }
                    }
                    accum(&mut grads, *logits, &dl);
                }
            }
        }
    }

    Ok(GradStore { grads })
}
