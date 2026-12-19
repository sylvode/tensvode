//! `tensvode-autodiff-nn` — Differentiable neural network blocks (RMSNorm, SwiGLU, CrossEntropy).

use tensvode_autodiff_tape::{AutodiffTape, TapeOp, VarId};
use tensvode_core_error::{CoreError, CoreResult};

pub fn var_rmsnorm(
    tape: &mut AutodiffTape,
    x: VarId,
    w: VarId,
    eps: f64,
    hidden: usize,
) -> CoreResult<VarId> {
    let nx = tape.node(x)?;
    let nw = tape.node(w)?;
    if hidden == 0 || nx.values.len() % hidden != 0 || nw.values.len() != hidden {
        return Err(CoreError::InvalidLayout("var_rmsnorm dimension mismatch"));
    }
    let rows = nx.values.len() / hidden;
    let mut out = vec![0.0_f64; nx.values.len()];
    for r in 0..rows {
        let slice = &nx.values[r * hidden..(r + 1) * hidden];
        let ms = slice.iter().map(|&v| v * v).sum::<f64>() / (hidden as f64);
        let inv_rms = 1.0 / (ms + eps).sqrt();
        for c in 0..hidden {
            out[r * hidden + c] = slice[c] * inv_rms * nw.values[c];
        }
    }
    let req = nx.requires_grad || nw.requires_grad;
    Ok(tape.push_node(out, req, TapeOp::RmsNorm { x, w, eps, hidden }))
}

pub fn var_swiglu(tape: &mut AutodiffTape, gate: VarId, up: VarId) -> CoreResult<VarId> {
    let ng = tape.node(gate)?;
    let nu = tape.node(up)?;
    if ng.values.len() != nu.values.len() {
        return Err(CoreError::InvalidLayout("var_swiglu length mismatch"));
    }
    let vals: Vec<f64> = ng
        .values
        .iter()
        .zip(nu.values.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let req = ng.requires_grad || nu.requires_grad;
    Ok(tape.push_node(vals, req, TapeOp::SwiGlu { gate, up }))
}

/// Fused log-sum-exp cross-entropy weighted by `1 / global_valid_tokens`.
pub fn var_global_cross_entropy(
    tape: &mut AutodiffTape,
    logits: VarId,
    targets: Vec<Option<usize>>,
    vocab: usize,
    global_valid_tokens: usize,
) -> CoreResult<VarId> {
    let nl = tape.node(logits)?;
    if vocab == 0 || nl.values.len() != targets.len() * vocab {
        return Err(CoreError::InvalidLayout(
            "var_global_cross_entropy shape mismatch",
        ));
    }
    let inv_denom = if global_valid_tokens == 0 {
        0.0
    } else {
        1.0 / (global_valid_tokens as f64)
    };
    let mut nll_sum = 0.0_f64;
    for (row, tgt_opt) in targets.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            continue;
        };
        if tgt >= vocab {
            return Err(CoreError::InvalidLayout("target token exceeds vocab"));
        }
        let slice = &nl.values[row * vocab..(row + 1) * vocab];
        if slice.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite logit in var_global_cross_entropy",
            ));
        }
        let max_l = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = slice.iter().map(|&x| (x - max_l).exp()).sum();
        let log_z = sum_exp.ln();
        nll_sum += log_z - (slice[tgt] - max_l);
    }
    let loss = nll_sum * inv_denom;
    let req = nl.requires_grad;
    Ok(tape.push_node(
        vec![loss],
        req,
        TapeOp::MeanCrossEntropy {
            logits,
            targets,
            vocab,
            inv_global_denom: inv_denom,
        },
    ))
}
