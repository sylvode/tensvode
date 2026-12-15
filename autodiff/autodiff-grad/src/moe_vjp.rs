//! Exact FP64 analytical Vector-Jacobian Products (VJP) for sparse MoE routing,
//! SwiGLU & ReLU-squared experts, gather/scatter dispatch, shared-branch alias aggregation,
//! and stop-grad load-balance auxiliary loss (`B1.05`).

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

/// Result of softmax-renormalized top-k MoE routing forward + backward for a batch of tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRoutingFwdBwd {
    /// Selected original expert IDs per token: `[tokens][top_k]`.
    pub selected_experts: Vec<Vec<usize>>,
    /// Renormalized softmax routing weights over selected experts: `[tokens][top_k]`.
    pub routing_weights: Vec<Vec<f64>>,
    /// Minimum logit margin between rank-(k-1) and rank-k allowed experts across tokens.
    pub min_boundary_margin: f64,
    /// Weighted routed outputs `y[t] = sum_i w_{t,i} F_{t,i}`: flattened `[tokens, hidden]`.
    pub output: Vec<f64>,
    /// Analytical gradient `dF_{t,i} = w_{t,i} * g_t`: `[tokens][top_k][hidden]`.
    pub d_expert_outputs: Vec<Vec<Vec<f64>>>,
    /// Analytical gradient `dz_{t,e}` over all `num_experts`: flattened `[tokens, num_experts]`.
    /// Note: for `top_k == 1`, `w_0 == 1` and `F_0 == y`, so `dz_{t,e} == 0.0` identically!
    pub d_router_logits: Vec<f64>,
}

/// Selects deterministic top-k expert indices from `logits` restricted to `allowed_mask`.
/// Ties break deterministically by ascending original expert ID.
/// Returns `(selected_ids, renormalized_weights, boundary_margin)`.
pub fn select_topk_softmax_renorm(
    logits: &[f64],
    allowed_mask: &[bool],
    top_k: usize,
) -> CoreResult<(Vec<usize>, Vec<f64>, f64)> {
    let e = logits.len();
    if e == 0 || allowed_mask.len() != e || top_k == 0 {
        return Err(CoreError::InvalidLayout("invalid MoE routing dimensions"));
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite router logits"));
    }
    let mut active: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .filter(|(idx, _)| allowed_mask[*idx])
        .map(|(idx, &val)| (idx, val))
        .collect();
    if active.len() < top_k {
        return Err(CoreError::InvalidLayout(
            "fewer allowed experts than requested top_k",
        ));
    }
    // Descending logit, ties broken by ascending original expert ID.
    active.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let boundary_margin = if active.len() > top_k {
        active[top_k - 1].1 - active[top_k].1
    } else {
        f64::INFINITY
    };

    let selected: Vec<(usize, f64)> = active[..top_k].to_vec();
    let max_z = selected
        .iter()
        .map(|(_, z)| *z)
        .fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = selected.iter().map(|(_, z)| (*z - max_z).exp()).collect();
    let sum_e: f64 = exps.iter().sum();
    if !sum_e.is_finite() || sum_e <= 0.0 {
        return Err(CoreError::NumericalFault("degenerate routing softmax sum"));
    }
    let ids = selected.iter().map(|(id, _)| *id).collect();
    let weights = exps.into_iter().map(|v| v / sum_e).collect();
    Ok((ids, weights, boundary_margin))
}

/// Checks that two router logit perturbations (`z_plus`, `z_minus`) select the exact same
/// ordered top-k experts, rejecting finite-difference checks that cross a discrete routing jump!
pub fn check_routing_stability(
    z_plus: &[f64],
    z_minus: &[f64],
    allowed_mask: &[bool],
    top_k: usize,
) -> CoreResult<()> {
    let (ids_p, _, _) = select_topk_softmax_renorm(z_plus, allowed_mask, top_k)?;
    let (ids_m, _, _) = select_topk_softmax_renorm(z_minus, allowed_mask, top_k)?;
    if ids_p != ids_m {
        return Err(CoreError::NumericalFault(
            "discrete routing selection jump detected across finite-difference perturbation",
        ));
    }
    Ok(())
}

/// Forward + exact VJP backward for softmax-renormalized top-k MoE routing:
/// - `router_logits`: `[tokens, num_experts]`
/// - `allowed_mask`: `[num_experts]`
/// - `all_expert_outputs`: `[tokens][num_experts][hidden]` (or indexed by original expert ID)
/// - `upstream_grad`: `[tokens, hidden]`
///
/// Exact formulas for fixed selected set:
/// - `dF_i = w_i * g`
/// - `dz_i = w_i * <g, F_i - y>` (for `k == 1`, `F_0 - y == 0` -> exact `0.0`!)
#[allow(clippy::too_many_arguments)]
pub fn moe_topk_softmax_fwd_bwd(
    router_logits: &[f64],
    allowed_mask: &[bool],
    all_expert_outputs: &[Vec<Vec<f64>>],
    upstream_grad: &[f64],
    tokens: usize,
    num_experts: usize,
    hidden: usize,
    top_k: usize,
) -> CoreResult<MoeRoutingFwdBwd> {
    if tokens == 0
        || num_experts == 0
        || hidden == 0
        || top_k == 0
        || router_logits.len() != tokens * num_experts
        || allowed_mask.len() != num_experts
        || all_expert_outputs.len() != tokens
        || upstream_grad.len() != tokens * hidden
    {
        return Err(CoreError::InvalidLayout(
            "moe_topk_softmax_fwd_bwd shape mismatch",
        ));
    }
    if upstream_grad.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault("non-finite upstream_grad"));
    }

    let mut selected_experts = Vec::with_capacity(tokens);
    let mut routing_weights = Vec::with_capacity(tokens);
    let mut min_margin = f64::INFINITY;
    let mut output = vec![0.0_f64; tokens * hidden];
    let mut d_expert_outputs = Vec::with_capacity(tokens);
    let mut d_router_logits = vec![0.0_f64; tokens * num_experts];

    for t in 0..tokens {
        if all_expert_outputs[t].len() != num_experts {
            return Err(CoreError::InvalidLayout(
                "expert output table expert-count mismatch",
            ));
        }
        let z_row = &router_logits[t * num_experts..(t + 1) * num_experts];
        let g_row = &upstream_grad[t * hidden..(t + 1) * hidden];
        let (ids, weights, margin) = select_topk_softmax_renorm(z_row, allowed_mask, top_k)?;
        if margin < min_margin {
            min_margin = margin;
        }

        // Forward: y_t = sum_{i in top_k} w_i * F_{t, id_i}
        let y_row = &mut output[t * hidden..(t + 1) * hidden];
        for (&eid, &w) in ids.iter().zip(weights.iter()) {
            let f_e = &all_expert_outputs[t][eid];
            if f_e.len() != hidden {
                return Err(CoreError::InvalidLayout("expert output hidden mismatch"));
            }
            for h in 0..hidden {
                y_row[h] += w * f_e[h];
            }
        }

        // Backward: dF_i = w_i * g, dz_{id_i} = w_i * <g, F_i - y>
        let mut d_exp_tok = Vec::with_capacity(top_k);
        for (&eid, &w) in ids.iter().zip(weights.iter()) {
            let f_e = &all_expert_outputs[t][eid];
            let df: Vec<f64> = g_row.iter().map(|&gv| w * gv).collect();
            d_exp_tok.push(df);

            if top_k == 1 {
                // Exact mathematical zero: for top-1, w_0 == 1.0 and F_0 == y.
                d_router_logits[t * num_experts + eid] = 0.0;
            } else {
                let mut dot = 0.0_f64;
                for h in 0..hidden {
                    dot += g_row[h] * (f_e[h] - y_row[h]);
                }
                d_router_logits[t * num_experts + eid] = w * dot;
            }
        }

        selected_experts.push(ids);
        routing_weights.push(weights);
        d_expert_outputs.push(d_exp_tok);
    }

    Ok(MoeRoutingFwdBwd {
        selected_experts,
        routing_weights,
        min_boundary_margin: min_margin,
        output,
        d_expert_outputs,
        d_router_logits,
    })
}

/// Forward + VJP backward output for a SwiGLU expert block `y = (silu(x W_g) * (x W_u)) W_d`.
#[derive(Clone, Debug, PartialEq)]
pub struct SwiGluExpertFwdBwd {
    pub output: Vec<f64>,
    pub d_x: Vec<f64>,
    pub d_w_gate: Vec<f64>,
    pub d_w_up: Vec<f64>,
    pub d_w_down: Vec<f64>,
}

/// Computes exact FP64 forward + backward VJP for a SwiGLU FFN expert:
/// `x: [tokens, d_in]`, `w_gate: [d_in, d_ff]`, `w_up: [d_in, d_ff]`, `w_down: [d_ff, d_out]`,
/// `d_out: [tokens, d_out]`.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_expert_fwd_bwd(
    x: &[f64],
    w_gate: &[f64],
    w_up: &[f64],
    w_down: &[f64],
    d_out: &[f64],
    tokens: usize,
    d_in: usize,
    d_ff: usize,
    d_out_dim: usize,
) -> CoreResult<SwiGluExpertFwdBwd> {
    if tokens == 0
        || d_in == 0
        || d_ff == 0
        || d_out_dim == 0
        || x.len() != tokens * d_in
        || w_gate.len() != d_in * d_ff
        || w_up.len() != d_in * d_ff
        || w_down.len() != d_ff * d_out_dim
        || d_out.len() != tokens * d_out_dim
    {
        return Err(CoreError::InvalidLayout(
            "swiglu_expert_fwd_bwd shape mismatch",
        ));
    }

    let mut gate_pre = vec![0.0_f64; tokens * d_ff];
    let mut up_pre = vec![0.0_f64; tokens * d_ff];
    let mut act = vec![0.0_f64; tokens * d_ff];
    let mut output = vec![0.0_f64; tokens * d_out_dim];

    for t in 0..tokens {
        for f in 0..d_ff {
            let mut g_val = 0.0_f64;
            let mut u_val = 0.0_f64;
            for i in 0..d_in {
                let xv = x[t * d_in + i];
                g_val += xv * w_gate[i * d_ff + f];
                u_val += xv * w_up[i * d_ff + f];
            }
            gate_pre[t * d_ff + f] = g_val;
            up_pre[t * d_ff + f] = u_val;
            let sig = 1.0 / (1.0 + (-g_val).exp());
            act[t * d_ff + f] = (g_val * sig) * u_val;
        }
        for o in 0..d_out_dim {
            let mut s = 0.0_f64;
            for f in 0..d_ff {
                s += act[t * d_ff + f] * w_down[f * d_out_dim + o];
            }
            output[t * d_out_dim + o] = s;
        }
    }

    let mut d_w_down = vec![0.0_f64; d_ff * d_out_dim];
    let mut d_act = vec![0.0_f64; tokens * d_ff];
    for t in 0..tokens {
        for f in 0..d_ff {
            let a = act[t * d_ff + f];
            let mut da = 0.0_f64;
            for o in 0..d_out_dim {
                let go = d_out[t * d_out_dim + o];
                d_w_down[f * d_out_dim + o] += a * go;
                da += go * w_down[f * d_out_dim + o];
            }
            d_act[t * d_ff + f] = da;
        }
    }

    let mut d_gate_pre = vec![0.0_f64; tokens * d_ff];
    let mut d_up_pre = vec![0.0_f64; tokens * d_ff];
    for idx in 0..tokens * d_ff {
        let g = gate_pre[idx];
        let u = up_pre[idx];
        let sig = 1.0 / (1.0 + (-g).exp());
        let silu = g * sig;
        let dsilu = sig * (1.0 + g * (1.0 - sig));
        d_gate_pre[idx] = d_act[idx] * u * dsilu;
        d_up_pre[idx] = d_act[idx] * silu;
    }

    let mut d_x = vec![0.0_f64; tokens * d_in];
    let mut d_w_gate = vec![0.0_f64; d_in * d_ff];
    let mut d_w_up = vec![0.0_f64; d_in * d_ff];
    for t in 0..tokens {
        for i in 0..d_in {
            let xv = x[t * d_in + i];
            let mut dx_i = 0.0_f64;
            for f in 0..d_ff {
                let dg = d_gate_pre[t * d_ff + f];
                let du = d_up_pre[t * d_ff + f];
                d_w_gate[i * d_ff + f] += xv * dg;
                d_w_up[i * d_ff + f] += xv * du;
                dx_i += dg * w_gate[i * d_ff + f] + du * w_up[i * d_ff + f];
            }
            d_x[t * d_in + i] = dx_i;
        }
    }

    Ok(SwiGluExpertFwdBwd {
        output,
        d_x,
        d_w_gate,
        d_w_up,
        d_w_down,
    })
}

/// Forward + VJP backward output for a ReLU-squared expert block `y = (relu(x W_u)^2) W_d`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReluSqExpertFwdBwd {
    pub output: Vec<f64>,
    pub d_x: Vec<f64>,
    pub d_w_up: Vec<f64>,
    pub d_w_down: Vec<f64>,
}

/// Computes exact FP64 forward + backward VJP for a ReLU-squared FFN expert:
/// `x: [tokens, d_in]`, `w_up: [d_in, d_ff]`, `w_down: [d_ff, d_out]`, `d_out: [tokens, d_out]`.
#[allow(clippy::too_many_arguments)]
pub fn relu_sq_expert_fwd_bwd(
    x: &[f64],
    w_up: &[f64],
    w_down: &[f64],
    d_out: &[f64],
    tokens: usize,
    d_in: usize,
    d_ff: usize,
    d_out_dim: usize,
) -> CoreResult<ReluSqExpertFwdBwd> {
    if tokens == 0
        || d_in == 0
        || d_ff == 0
        || d_out_dim == 0
        || x.len() != tokens * d_in
        || w_up.len() != d_in * d_ff
        || w_down.len() != d_ff * d_out_dim
        || d_out.len() != tokens * d_out_dim
    {
        return Err(CoreError::InvalidLayout(
            "relu_sq_expert_fwd_bwd shape mismatch",
        ));
    }

    let mut up_pre = vec![0.0_f64; tokens * d_ff];
    let mut act = vec![0.0_f64; tokens * d_ff];
    let mut output = vec![0.0_f64; tokens * d_out_dim];

    for t in 0..tokens {
        for f in 0..d_ff {
            let mut u_val = 0.0_f64;
            for i in 0..d_in {
                u_val += x[t * d_in + i] * w_up[i * d_ff + f];
            }
            up_pre[t * d_ff + f] = u_val;
            let r = u_val.max(0.0);
            act[t * d_ff + f] = r * r;
        }
        for o in 0..d_out_dim {
            let mut s = 0.0_f64;
            for f in 0..d_ff {
                s += act[t * d_ff + f] * w_down[f * d_out_dim + o];
            }
            output[t * d_out_dim + o] = s;
        }
    }

    let mut d_w_down = vec![0.0_f64; d_ff * d_out_dim];
    let mut d_up_pre = vec![0.0_f64; tokens * d_ff];
    for t in 0..tokens {
        for f in 0..d_ff {
            let a = act[t * d_ff + f];
            let mut da = 0.0_f64;
            for o in 0..d_out_dim {
                let go = d_out[t * d_out_dim + o];
                d_w_down[f * d_out_dim + o] += a * go;
                da += go * w_down[f * d_out_dim + o];
            }
            let r = up_pre[t * d_ff + f].max(0.0);
            d_up_pre[t * d_ff + f] = da * (2.0 * r);
        }
    }

    let mut d_x = vec![0.0_f64; tokens * d_in];
    let mut d_w_up = vec![0.0_f64; d_in * d_ff];
    for t in 0..tokens {
        for i in 0..d_in {
            let xv = x[t * d_in + i];
            let mut dx_i = 0.0_f64;
            for f in 0..d_ff {
                let du = d_up_pre[t * d_ff + f];
                d_w_up[i * d_ff + f] += xv * du;
                dx_i += du * w_up[i * d_ff + f];
            }
            d_x[t * d_in + i] = dx_i;
        }
    }

    Ok(ReluSqExpertFwdBwd {
        output,
        d_x,
        d_w_up,
        d_w_down,
    })
}

/// Forward + VJP backward for row gather: `out[i] = table[indices[i]]`.
/// Backward scatters-adds `d_out[i]` into `d_table[indices[i]]`.
pub fn gather_rows_fwd_bwd(
    table: &[f64],
    num_rows: usize,
    width: usize,
    indices: &[usize],
    d_out: &[f64],
) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    if num_rows == 0
        || width == 0
        || table.len() != num_rows * width
        || d_out.len() != indices.len() * width
    {
        return Err(CoreError::InvalidLayout(
            "gather_rows_fwd_bwd shape mismatch",
        ));
    }
    let mut out = vec![0.0_f64; indices.len() * width];
    let mut d_table = vec![0.0_f64; num_rows * width];
    for (i, &row_idx) in indices.iter().enumerate() {
        if row_idx >= num_rows {
            return Err(CoreError::InvalidLayout("gather index out of bounds"));
        }
        for c in 0..width {
            out[i * width + c] = table[row_idx * width + c];
            d_table[row_idx * width + c] += d_out[i * width + c];
        }
    }
    Ok((out, d_table))
}

/// Forward + VJP backward for weighted scatter-add:
/// `out[dst_indices[i]] += weights[i] * src[i]`.
/// Returns `(out, d_src, d_weights)`.
pub fn scatter_add_rows_fwd_bwd(
    src: &[f64],
    weights: &[f64],
    dst_indices: &[usize],
    num_dst_rows: usize,
    width: usize,
    d_out: &[f64],
) -> CoreResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = dst_indices.len();
    if num_dst_rows == 0
        || width == 0
        || src.len() != n * width
        || weights.len() != n
        || d_out.len() != num_dst_rows * width
    {
        return Err(CoreError::InvalidLayout(
            "scatter_add_rows_fwd_bwd shape mismatch",
        ));
    }
    let mut out = vec![0.0_f64; num_dst_rows * width];
    let mut d_src = vec![0.0_f64; n * width];
    let mut d_weights = vec![0.0_f64; n];
    for i in 0..n {
        let dst = dst_indices[i];
        if dst >= num_dst_rows {
            return Err(CoreError::InvalidLayout("scatter dst index out of bounds"));
        }
        let w = weights[i];
        let mut dw = 0.0_f64;
        for c in 0..width {
            let sv = src[i * width + c];
            let go = d_out[dst * width + c];
            out[dst * width + c] += w * sv;
            d_src[i * width + c] = w * go;
            dw += go * sv;
        }
        d_weights[i] = dw;
    }
    Ok((out, d_src, d_weights))
}

/// Load-balance auxiliary loss + exact gradient w.r.t. router logits (`[tokens, num_experts]`).
/// Discrete selection frequency `f_e` is strictly STOP-GRAD; gradients flow ONLY through
/// the continuous legal-expert softmax probabilities `P_e`.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadBalanceAuxResult {
    pub loss: f64,
    pub d_router_logits: Vec<f64>,
    pub discrete_frequencies: Vec<f64>,
    pub mean_router_probs: Vec<f64>,
}

pub fn load_balance_aux_loss_and_grad(
    router_logits: &[f64],
    allowed_mask: &[bool],
    valid_token_mask: &[bool],
    tokens: usize,
    num_experts: usize,
    top_k: usize,
    alpha: f64,
) -> CoreResult<LoadBalanceAuxResult> {
    if tokens == 0
        || num_experts == 0
        || top_k == 0
        || router_logits.len() != tokens * num_experts
        || allowed_mask.len() != num_experts
        || valid_token_mask.len() != tokens
        || !alpha.is_finite()
        || alpha < 0.0
    {
        return Err(CoreError::InvalidLayout(
            "invalid inputs to load_balance_aux_loss_and_grad",
        ));
    }
    let active_experts: Vec<usize> = allowed_mask
        .iter()
        .enumerate()
        .filter_map(|(idx, &ok)| ok.then_some(idx))
        .collect();
    let e_active = active_experts.len();
    if e_active < top_k {
        return Err(CoreError::InvalidLayout(
            "fewer allowed experts than top_k in load-balance aux loss",
        ));
    }
    let valid_count = valid_token_mask.iter().filter(|&&v| v).count();
    if valid_count == 0 {
        return Ok(LoadBalanceAuxResult {
            loss: 0.0,
            d_router_logits: vec![0.0_f64; tokens * num_experts],
            discrete_frequencies: vec![0.0_f64; num_experts],
            mean_router_probs: vec![0.0_f64; num_experts],
        });
    }

    let mut counts = vec![0_usize; num_experts];
    let mut probs_per_tok = vec![vec![0.0_f64; num_experts]; tokens];
    let mut mean_probs = vec![0.0_f64; num_experts];

    for t in 0..tokens {
        if !valid_token_mask[t] {
            continue;
        }
        let z_row = &router_logits[t * num_experts..(t + 1) * num_experts];
        let (sel_ids, _, _) = select_topk_softmax_renorm(z_row, allowed_mask, top_k)?;
        for eid in sel_ids {
            counts[eid] += 1;
        }
        let max_z = active_experts
            .iter()
            .map(|&e| z_row[e])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut sum_e = 0.0_f64;
        for &e in &active_experts {
            let ex = (z_row[e] - max_z).exp();
            probs_per_tok[t][e] = ex;
            sum_e += ex;
        }
        for &e in &active_experts {
            probs_per_tok[t][e] /= sum_e;
            mean_probs[e] += probs_per_tok[t][e] / (valid_count as f64);
        }
    }

    let denom_slots = (valid_count * top_k) as f64;
    let freqs: Vec<f64> = counts.iter().map(|&c| (c as f64) / denom_slots).collect();

    // L_aux = alpha * E_active * sum_{e in active} stop_grad(f_e) * P_e
    let scale = alpha * (e_active as f64);
    let mut loss = 0.0_f64;
    let mut c_e = vec![0.0_f64; num_experts];
    for &e in &active_experts {
        c_e[e] = scale * freqs[e];
        loss += c_e[e] * mean_probs[e];
    }

    // Softmax VJP at each valid token: dL/dz_{t,e} = (1/N_valid) * p_{t,e} * (c_e - sum_j p_{t,j} c_j)
    let inv_n = 1.0 / (valid_count as f64);
    let mut d_router_logits = vec![0.0_f64; tokens * num_experts];
    for t in 0..tokens {
        if !valid_token_mask[t] {
            continue;
        }
        let p_row = &probs_per_tok[t];
        let mut mean_c = 0.0_f64;
        for &e in &active_experts {
            mean_c += p_row[e] * c_e[e];
        }
        for &e in &active_experts {
            d_router_logits[t * num_experts + e] = inv_n * p_row[e] * (c_e[e] - mean_c);
        }
    }

    Ok(LoadBalanceAuxResult {
        loss,
        d_router_logits,
        discrete_frequencies: freqs,
        mean_router_probs: mean_probs,
    })
}

/// Configuration for aggregating routed + shared MoE branch gradients with explicit normalization audit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeSharedBranchNormPolicy {
    pub already_globally_normalized: bool,
    pub divide_by_world_size: bool,
    pub world_size: usize,
    pub shared_branch_scale: f64,
    pub require_shared_grad_when_active: bool,
}

/// Aggregated result of a routed + shared MoE layer backward pass with alias accumulation.
#[derive(Clone, Debug, PartialEq)]
pub struct MoeSharedLayerBackward {
    pub y_total: Vec<f64>,
    pub d_x_total: Vec<f64>,
    pub d_router_logits: Vec<f64>,
    pub shared_grad_norm: f64,
    pub alias_param_grads: BTreeMap<ParamId, Vec<f64>>,
    pub should_update: bool,
}

/// Runs routed + shared branch forward/backward with explicit guard rails:
/// - Rejects double-averaging (`already_globally_normalized && divide_by_world_size && world_size > 1`)
/// - Rejects empty target mask (`valid_count == 0` -> returns `should_update = false` with zero grads)
/// - Verifies shared branch receives non-zero gradient when shared branch is active and upstream grad is non-zero
/// - Accumulates alias-shared parameter gradients into canonical `ParamId`s without double-averaging.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_with_shared_fwd_bwd(
    x: &[f64],
    router_logits: &[f64],
    allowed_mask: &[bool],
    valid_token_mask: &[bool],
    expert_weights: &[(ParamId, Vec<f64>, Vec<f64>)], // per-expert (canonical_pid, w_up[d,f], w_down[f,d])
    shared_param_id: ParamId,
    shared_w_up: &[f64],
    shared_w_down: &[f64],
    upstream_grad: &[f64],
    tokens: usize,
    hidden: usize,
    d_ff: usize,
    top_k: usize,
    policy: MoeSharedBranchNormPolicy,
) -> CoreResult<MoeSharedLayerBackward> {
    if policy.world_size == 0 {
        return Err(CoreError::Config("world_size must be >= 1"));
    }
    if policy.already_globally_normalized && policy.divide_by_world_size && policy.world_size > 1 {
        return Err(CoreError::Config(
            "double averaging detected: already_globally_normalized with divide_by_world_size",
        ));
    }
    let num_experts = expert_weights.len();
    if tokens == 0
        || hidden == 0
        || d_ff == 0
        || num_experts == 0
        || x.len() != tokens * hidden
        || router_logits.len() != tokens * num_experts
        || allowed_mask.len() != num_experts
        || valid_token_mask.len() != tokens
        || upstream_grad.len() != tokens * hidden
    {
        return Err(CoreError::InvalidLayout(
            "moe_layer_with_shared_fwd_bwd shape mismatch",
        ));
    }

    let valid_count = valid_token_mask.iter().filter(|&&v| v).count();
    if valid_count == 0 {
        return Ok(MoeSharedLayerBackward {
            y_total: vec![0.0_f64; tokens * hidden],
            d_x_total: vec![0.0_f64; tokens * hidden],
            d_router_logits: vec![0.0_f64; tokens * num_experts],
            shared_grad_norm: 0.0,
            alias_param_grads: BTreeMap::new(),
            should_update: false,
        });
    }

    // Mask upstream grad on invalid tokens and apply single normalization factor if needed.
    let norm_scale = if !policy.already_globally_normalized && policy.divide_by_world_size {
        1.0 / (policy.world_size as f64)
    } else {
        1.0
    };
    let mut masked_g = vec![0.0_f64; tokens * hidden];
    for t in 0..tokens {
        if valid_token_mask[t] {
            for h in 0..hidden {
                masked_g[t * hidden + h] = upstream_grad[t * hidden + h] * norm_scale;
            }
        }
    }

    // 1. Evaluate all experts (ReLU^2 FFN) to build expert output table for routed branch.
    let mut all_exp_outs = vec![vec![vec![0.0_f64; hidden]; num_experts]; tokens];
    for (eid, (_, w_up, w_down)) in expert_weights.iter().enumerate() {
        let zero_g = vec![0.0_f64; tokens * hidden];
        let fwd = relu_sq_expert_fwd_bwd(x, w_up, w_down, &zero_g, tokens, hidden, d_ff, hidden)?;
        for t in 0..tokens {
            all_exp_outs[t][eid] = fwd.output[t * hidden..(t + 1) * hidden].to_vec();
        }
    }

    // 2. Routed softmax top-k forward + backward.
    let routed = moe_topk_softmax_fwd_bwd(
        router_logits,
        allowed_mask,
        &all_exp_outs,
        &masked_g,
        tokens,
        num_experts,
        hidden,
        top_k,
    )?;

    // 3. Backprop through selected experts into x and alias-canonical expert weights.
    let mut d_x_total = vec![0.0_f64; tokens * hidden];
    let mut alias_grads: BTreeMap<ParamId, Vec<f64>> = BTreeMap::new();
    for t in 0..tokens {
        if !valid_token_mask[t] {
            continue;
        }
        let x_tok = &x[t * hidden..(t + 1) * hidden];
        for (slot_idx, &eid) in routed.selected_experts[t].iter().enumerate() {
            let (canon_pid, ref w_up, ref w_down) = expert_weights[eid];
            let df = &routed.d_expert_outputs[t][slot_idx];
            let bwd = relu_sq_expert_fwd_bwd(x_tok, w_up, w_down, df, 1, hidden, d_ff, hidden)?;
            for h in 0..hidden {
                d_x_total[t * hidden + h] += bwd.d_x[h];
            }
            let entry = alias_grads
                .entry(canon_pid)
                .or_insert_with(|| vec![0.0_f64; w_up.len() + w_down.len()]);
            for (dst, &v) in entry.iter_mut().zip(bwd.d_w_up.iter().chain(&bwd.d_w_down)) {
                *dst += v;
            }
        }
    }

    // 4. Shared branch forward + backward (accumulated into shared_param_id and d_x_total!).
    let shared_g: Vec<f64> = masked_g
        .iter()
        .map(|&v| v * policy.shared_branch_scale)
        .collect();
    let shared_bwd = relu_sq_expert_fwd_bwd(
        x,
        shared_w_up,
        shared_w_down,
        &shared_g,
        tokens,
        hidden,
        d_ff,
        hidden,
    )?;

    let mut y_total = vec![0.0_f64; tokens * hidden];
    for idx in 0..tokens * hidden {
        y_total[idx] = routed.output[idx] + policy.shared_branch_scale * shared_bwd.output[idx];
        d_x_total[idx] += shared_bwd.d_x[idx];
    }

    let shared_grad_norm = shared_bwd
        .d_w_up
        .iter()
        .chain(&shared_bwd.d_w_down)
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    let upstream_norm = masked_g.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if policy.require_shared_grad_when_active
        && policy.shared_branch_scale.abs() > 0.0
        && upstream_norm > 0.0
        && shared_grad_norm == 0.0
    {
        return Err(CoreError::NumericalFault(
            "missing shared branch gradient on active shared MoE path",
        ));
    }

    let sh_entry = alias_grads
        .entry(shared_param_id)
        .or_insert_with(|| vec![0.0_f64; shared_w_up.len() + shared_w_down.len()]);
    for (dst, &v) in sh_entry
        .iter_mut()
        .zip(shared_bwd.d_w_up.iter().chain(&shared_bwd.d_w_down))
    {
        *dst += v;
    }

    Ok(MoeSharedLayerBackward {
        y_total,
        d_x_total,
        d_router_logits: routed.d_router_logits,
        shared_grad_norm,
        alias_param_grads: alias_grads,
        should_update: true,
    })
}

/// Verifies that an optimizer update is never attempted when `should_update == false`.
pub fn guard_non_empty_target_update(bwd: &MoeSharedLayerBackward) -> CoreResult<()> {
    if !bwd.should_update {
        return Err(CoreError::Config(
            "refusing parameter update for empty valid target batch",
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::multi_root_vjp;
    use tensvode_autodiff_tape::{AutodiffTape, TapeOp};

    fn assert_close_fd(analytical: f64, numerical: f64, label: &str) {
        let tol = 1e-6 + 1e-4 * numerical.abs();
        let err = (analytical - numerical).abs();
        assert!(
            err <= tol,
            "{label}: analytical={analytical} numerical={numerical} err={err} tol={tol}"
        );
    }

    #[test]
    fn t_b1_05_pos() {
        let eps = 1e-6_f64;

        // 1. Softmax-renormalized top-k MoE routing VJP (k=2 over E=4 with mask)
        let z = vec![1.2_f64, -0.3, 0.7, 2.1];
        let allowed = [true, false, true, true]; // expert 1 masked out!
        let exp_outs = vec![vec![
            vec![0.5, -0.4, 0.8],
            vec![9.9, 9.9, 9.9], // masked expert must never contribute
            vec![-0.2, 0.9, 0.3],
            vec![0.7, 0.1, -0.6],
        ]];
        let g = vec![0.6_f64, -0.8, 0.5];
        let res = moe_topk_softmax_fwd_bwd(&z, &allowed, &exp_outs, &g, 1, 4, 3, 2).unwrap();
        assert_eq!(res.selected_experts[0], vec![3, 0]);
        // Central FD on router logits
        let eval_route = |zv: &[f64], eo: &[Vec<Vec<f64>>]| -> f64 {
            let r = moe_topk_softmax_fwd_bwd(zv, &allowed, eo, &g, 1, 4, 3, 2).unwrap();
            r.output.iter().zip(&g).map(|(&y, &gv)| y * gv).sum()
        };
        for e in 0..4 {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[e] += eps;
            zm[e] -= eps;
            check_routing_stability(&zp, &zm, &allowed, 2).unwrap();
            let fd = (eval_route(&zp, &exp_outs) - eval_route(&zm, &exp_outs)) / (2.0 * eps);
            assert_close_fd(res.d_router_logits[e], fd, &format!("route dz[{e}]"));
        }
        // Central FD on selected expert outputs F_i
        for (slot, &eid) in res.selected_experts[0].iter().enumerate() {
            for h in 0..3 {
                let mut ep = exp_outs.clone();
                let mut em = exp_outs.clone();
                ep[0][eid][h] += eps;
                em[0][eid][h] -= eps;
                let fd = (eval_route(&z, &ep) - eval_route(&z, &em)) / (2.0 * eps);
                assert_close_fd(
                    res.d_expert_outputs[0][slot][h],
                    fd,
                    &format!("route dF[{slot}][{h}]"),
                );
            }
        }

        // 2. Top-1 routing MUST produce EXACT 0.0 task gradient on router logits!
        let res_k1 = moe_topk_softmax_fwd_bwd(&z, &allowed, &exp_outs, &g, 1, 4, 3, 1).unwrap();
        assert_eq!(res_k1.selected_experts[0], vec![3]);
        assert!(res_k1.d_router_logits.iter().all(|&dz| dz == 0.0));

        // 3. SwiGLU expert VJP vs central FD
        let x = vec![0.4_f64, -0.7, 0.9, -0.2]; // [2, 2]
        let wg = vec![0.3, -0.5, 0.2, 0.6, -0.4, 0.1]; // [2, 3]
        let wu = vec![-0.2, 0.4, 0.7, 0.1, -0.3, 0.5]; // [2, 3]
        let wd = vec![0.5, -0.1, 0.2, 0.8, -0.6, 0.3]; // [3, 2]
        let dout = vec![0.7, -0.4, 0.3, 0.9]; // [2, 2]
        let swi = swiglu_expert_fwd_bwd(&x, &wg, &wu, &wd, &dout, 2, 2, 3, 2).unwrap();
        let eval_swi = |xv: &[f64], wgv: &[f64], wuv: &[f64], wdv: &[f64]| -> f64 {
            let r = swiglu_expert_fwd_bwd(xv, wgv, wuv, wdv, &dout, 2, 2, 3, 2).unwrap();
            r.output.iter().zip(&dout).map(|(&a, &b)| a * b).sum()
        };
        for i in 0..x.len() {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_swi(&xp, &wg, &wu, &wd) - eval_swi(&xm, &wg, &wu, &wd)) / (2.0 * eps);
            assert_close_fd(swi.d_x[i], fd, &format!("swiglu dx[{i}]"));
        }
        for i in 0..wg.len() {
            let (mut gp, mut gm) = (wg.clone(), wg.clone());
            gp[i] += eps;
            gm[i] -= eps;
            let fd = (eval_swi(&x, &gp, &wu, &wd) - eval_swi(&x, &gm, &wu, &wd)) / (2.0 * eps);
            assert_close_fd(swi.d_w_gate[i], fd, &format!("swiglu dw_gate[{i}]"));
        }
        for i in 0..wu.len() {
            let (mut up, mut um) = (wu.clone(), wu.clone());
            up[i] += eps;
            um[i] -= eps;
            let fd = (eval_swi(&x, &wg, &up, &wd) - eval_swi(&x, &wg, &um, &wd)) / (2.0 * eps);
            assert_close_fd(swi.d_w_up[i], fd, &format!("swiglu dw_up[{i}]"));
        }
        for i in 0..wd.len() {
            let (mut dp, mut dm) = (wd.clone(), wd.clone());
            dp[i] += eps;
            dm[i] -= eps;
            let fd = (eval_swi(&x, &wg, &wu, &dp) - eval_swi(&x, &wg, &wu, &dm)) / (2.0 * eps);
            assert_close_fd(swi.d_w_down[i], fd, &format!("swiglu dw_down[{i}]"));
        }

        // 4. ReLU^2 expert VJP vs central FD (away from 0 hinge)
        let x_pos = vec![0.8_f64, 0.5, 0.6, 0.9];
        let wu_pos = vec![0.5, 0.3, 0.4, 0.6, 0.2, 0.7];
        let rsq = relu_sq_expert_fwd_bwd(&x_pos, &wu_pos, &wd, &dout, 2, 2, 3, 2).unwrap();
        let eval_rsq = |xv: &[f64], wuv: &[f64], wdv: &[f64]| -> f64 {
            let r = relu_sq_expert_fwd_bwd(xv, wuv, wdv, &dout, 2, 2, 3, 2).unwrap();
            r.output.iter().zip(&dout).map(|(&a, &b)| a * b).sum()
        };
        for i in 0..x_pos.len() {
            let (mut xp, mut xm) = (x_pos.clone(), x_pos.clone());
            xp[i] += eps;
            xm[i] -= eps;
            let fd = (eval_rsq(&xp, &wu_pos, &wd) - eval_rsq(&xm, &wu_pos, &wd)) / (2.0 * eps);
            assert_close_fd(rsq.d_x[i], fd, &format!("relusq dx[{i}]"));
        }
        for i in 0..wu_pos.len() {
            let (mut up, mut um) = (wu_pos.clone(), wu_pos.clone());
            up[i] += eps;
            um[i] -= eps;
            let fd = (eval_rsq(&x_pos, &up, &wd) - eval_rsq(&x_pos, &um, &wd)) / (2.0 * eps);
            assert_close_fd(rsq.d_w_up[i], fd, &format!("relusq dw_up[{i}]"));
        }

        // 5. Gather + Scatter-add VJP vs central FD
        let tbl = vec![0.3, -0.5, 0.8, 0.2, -0.4, 0.7]; // [3, 2]
        let g_idx = [2, 0, 2];
        let g_dout = vec![0.4, 0.1, -0.3, 0.6, 0.2, -0.5];
        let (_, d_tbl) = gather_rows_fwd_bwd(&tbl, 3, 2, &g_idx, &g_dout).unwrap();
        for i in 0..tbl.len() {
            let (mut tp, mut tm) = (tbl.clone(), tbl.clone());
            tp[i] += eps;
            tm[i] -= eps;
            let (op, _) = gather_rows_fwd_bwd(&tp, 3, 2, &g_idx, &g_dout).unwrap();
            let (om, _) = gather_rows_fwd_bwd(&tm, 3, 2, &g_idx, &g_dout).unwrap();
            let lp: f64 = op.iter().zip(&g_dout).map(|(a, b)| a * b).sum();
            let lm: f64 = om.iter().zip(&g_dout).map(|(a, b)| a * b).sum();
            assert_close_fd(d_tbl[i], (lp - lm) / (2.0 * eps), &format!("gather[{i}]"));
        }

        let sc_src = vec![0.5, -0.3, 0.8, 0.4, -0.2, 0.6]; // [3, 2]
        let sc_w = vec![0.6, 0.4, 0.75];
        let sc_dst = [1, 0, 1];
        let sc_dout = vec![0.9, -0.5, 0.3, 0.7]; // [2, 2]
        let (_, d_sc_src, d_sc_w) =
            scatter_add_rows_fwd_bwd(&sc_src, &sc_w, &sc_dst, 2, 2, &sc_dout).unwrap();
        for i in 0..sc_w.len() {
            let (mut wp, mut wm) = (sc_w.clone(), sc_w.clone());
            wp[i] += eps;
            wm[i] -= eps;
            let (op, _, _) =
                scatter_add_rows_fwd_bwd(&sc_src, &wp, &sc_dst, 2, 2, &sc_dout).unwrap();
            let (om, _, _) =
                scatter_add_rows_fwd_bwd(&sc_src, &wm, &sc_dst, 2, 2, &sc_dout).unwrap();
            let lp: f64 = op.iter().zip(&sc_dout).map(|(a, b)| a * b).sum();
            let lm: f64 = om.iter().zip(&sc_dout).map(|(a, b)| a * b).sum();
            assert_close_fd(
                d_sc_w[i],
                (lp - lm) / (2.0 * eps),
                &format!("scatter w[{i}]"),
            );
        }
        assert_eq!(d_sc_src.len(), sc_src.len());

        // 6. Load-balance aux loss VJP (stop-grad on f_e, grad through P_e) vs FD
        let lb_z = vec![1.5, 0.1, -0.4, 0.8, -0.9, 1.8, 0.4, -0.2]; // [2, 4]
        let lb_allowed = [true, true, true, false];
        let lb_valid = [true, true];
        let lb =
            load_balance_aux_loss_and_grad(&lb_z, &lb_allowed, &lb_valid, 2, 4, 2, 0.05).unwrap();
        for i in 0..lb_z.len() {
            let (mut zp, mut zm) = (lb_z.clone(), lb_z.clone());
            zp[i] += eps;
            zm[i] -= eps;
            // Verify routing does not flip across eps so discrete f_e stays fixed
            let t = i / 4;
            check_routing_stability(
                &zp[t * 4..(t + 1) * 4],
                &zm[t * 4..(t + 1) * 4],
                &lb_allowed,
                2,
            )
            .unwrap();
            let lp = load_balance_aux_loss_and_grad(&zp, &lb_allowed, &lb_valid, 2, 4, 2, 0.05)
                .unwrap()
                .loss;
            let lm = load_balance_aux_loss_and_grad(&zm, &lb_allowed, &lb_valid, 2, 4, 2, 0.05)
                .unwrap()
                .loss;
            assert_close_fd(
                lb.d_router_logits[i],
                (lp - lm) / (2.0 * eps),
                &format!("lb[{i}]"),
            );
        }

        // 7. Full routed + shared branch + alias aggregation backward vs FD
        let exp_list = vec![
            (
                ParamId(100),
                vec![0.4, 0.5, 0.3, 0.6],
                vec![0.2, 0.5, 0.4, -0.3],
            ),
            (
                ParamId(100),
                vec![0.4, 0.5, 0.3, 0.6],
                vec![0.2, 0.5, 0.4, -0.3],
            ), // aliased!
            (
                ParamId(101),
                vec![0.6, 0.2, 0.5, 0.4],
                vec![-0.1, 0.7, 0.3, 0.5],
            ),
        ];
        let sh_up = vec![0.5, 0.3, 0.4, 0.7];
        let sh_dn = vec![0.3, -0.2, 0.6, 0.4];
        let layer_z = vec![1.4, 0.9, -0.5];
        let layer_x = vec![0.7, 0.8];
        let layer_g = vec![0.5, -0.9];
        let pol = MoeSharedBranchNormPolicy {
            already_globally_normalized: true,
            divide_by_world_size: false,
            world_size: 2,
            shared_branch_scale: 1.0,
            require_shared_grad_when_active: true,
        };
        let mb = moe_layer_with_shared_fwd_bwd(
            &layer_x,
            &layer_z,
            &[true, true, true],
            &[true],
            &exp_list,
            ParamId(200),
            &sh_up,
            &sh_dn,
            &layer_g,
            1,
            2,
            2,
            2,
            pol,
        )
        .unwrap();
        assert!(mb.should_update);
        assert!(mb.shared_grad_norm > 0.0);
        // Check d_x_total (routed + shared combined) via FD
        for i in 0..2 {
            let (mut xp, mut xm) = (layer_x.clone(), layer_x.clone());
            xp[i] += eps;
            xm[i] -= eps;
            let yp = moe_layer_with_shared_fwd_bwd(
                &xp,
                &layer_z,
                &[true, true, true],
                &[true],
                &exp_list,
                ParamId(200),
                &sh_up,
                &sh_dn,
                &layer_g,
                1,
                2,
                2,
                2,
                pol,
            )
            .unwrap()
            .y_total;
            let ym = moe_layer_with_shared_fwd_bwd(
                &xm,
                &layer_z,
                &[true, true, true],
                &[true],
                &exp_list,
                ParamId(200),
                &sh_up,
                &sh_dn,
                &layer_g,
                1,
                2,
                2,
                2,
                pol,
            )
            .unwrap()
            .y_total;
            let lp: f64 = yp.iter().zip(&layer_g).map(|(a, b)| a * b).sum();
            let lm: f64 = ym.iter().zip(&layer_g).map(|(a, b)| a * b).sum();
            assert_close_fd(
                mb.d_x_total[i],
                (lp - lm) / (2.0 * eps),
                &format!("shared_moe dx[{i}]"),
            );
        }

        // 8. Multi-root VJP over AutodiffTape
        let mut tape = AutodiffTape::new();
        let vx = tape.leaf(vec![1.5, -2.0], true);
        let vy = tape.push_node(vec![3.0, -4.0], true, TapeOp::Scale { a: vx, factor: 2.0 });
        let vz = tape.push_node(
            vec![-4.5, 6.0],
            true,
            TapeOp::Scale {
                a: vx,
                factor: -3.0,
            },
        );
        let gs = multi_root_vjp(&tape, &[(vy, vec![1.0, 2.0]), (vz, vec![0.5, -1.0])]).unwrap();
        // dL/dx = 2.0 * [1.0, 2.0] + (-3.0) * [0.5, -1.0] = [0.5, 7.0]
        assert_close_fd(gs.get(vx).unwrap()[0], 0.5, "multi_root[0]");
        assert_close_fd(gs.get(vx).unwrap()[1], 7.0, "multi_root[1]");
    }

    #[test]
    fn t_b1_05_neg() {
        let exp_list = vec![
            (
                ParamId(100),
                vec![0.4, 0.5, 0.3, 0.6],
                vec![0.2, 0.5, 0.4, -0.3],
            ),
            (
                ParamId(101),
                vec![0.6, 0.2, 0.5, 0.4],
                vec![-0.1, 0.7, 0.3, 0.5],
            ),
        ];
        // 1. Reject double averaging (already_globally_normalized + divide_by_world_size)
        let bad_norm = MoeSharedBranchNormPolicy {
            already_globally_normalized: true,
            divide_by_world_size: true,
            world_size: 4,
            shared_branch_scale: 1.0,
            require_shared_grad_when_active: true,
        };
        assert!(
            moe_layer_with_shared_fwd_bwd(
                &[0.5, 0.6],
                &[1.0, 0.2],
                &[true, true],
                &[true],
                &exp_list,
                ParamId(200),
                &[0.5; 4],
                &[0.5; 4],
                &[1.0, 1.0],
                1,
                2,
                2,
                1,
                bad_norm,
            )
            .is_err()
        );

        // 2. Reject missing shared branch gradient when shared path is active (dead zero shared branch)
        let strict_shared = MoeSharedBranchNormPolicy {
            already_globally_normalized: true,
            divide_by_world_size: false,
            world_size: 1,
            shared_branch_scale: 1.0,
            require_shared_grad_when_active: true,
        };
        assert!(
            moe_layer_with_shared_fwd_bwd(
                &[0.5, 0.6],
                &[1.0, 0.2],
                &[true, true],
                &[true],
                &exp_list,
                ParamId(200),
                &[-1.0; 4],
                &[0.5; 4],
                &[1.0, 1.0],
                1,
                2,
                2,
                1,
                strict_shared,
            )
            .is_err()
        );

        // 3. Empty valid target mask produces should_update=false & guard rejects update!
        let empty = moe_layer_with_shared_fwd_bwd(
            &[0.5, 0.6],
            &[1.0, 0.2],
            &[true, true],
            &[false],
            &exp_list,
            ParamId(200),
            &[0.5; 4],
            &[0.5; 4],
            &[1.0, 1.0],
            1,
            2,
            2,
            1,
            strict_shared,
        )
        .unwrap();
        assert!(!empty.should_update);
        assert!(guard_non_empty_target_update(&empty).is_err());

        // 4. Routing jump detection rejects perturbation crossing top-k selection tie!
        let z_plus = [1.0 + 1e-4, 1.0, 0.0];
        let z_minus = [1.0 - 1e-4, 1.0, 0.0];
        assert!(check_routing_stability(&z_plus, &z_minus, &[true, true, true], 1).is_err());
    }
}
