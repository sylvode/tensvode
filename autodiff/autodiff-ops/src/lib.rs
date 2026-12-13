//! `tensvode-autodiff-ops` — Differentiable tensor algebra primitives recording onto `AutodiffTape`.

use tensvode_autodiff_tape::{AutodiffTape, TapeOp, VarId};
use tensvode_core_error::{CoreError, CoreResult};

pub fn var_add(tape: &mut AutodiffTape, a: VarId, b: VarId) -> CoreResult<VarId> {
    let na = tape.node(a)?;
    let nb = tape.node(b)?;
    if na.values.len() != nb.values.len() {
        return Err(CoreError::InvalidLayout("var_add length mismatch"));
    }
    let vals: Vec<f64> = na
        .values
        .iter()
        .zip(nb.values.iter())
        .map(|(&x, &y)| x + y)
        .collect();
    let req = na.requires_grad || nb.requires_grad;
    Ok(tape.push_node(vals, req, TapeOp::Add { a, b }))
}

pub fn var_mul(tape: &mut AutodiffTape, a: VarId, b: VarId) -> CoreResult<VarId> {
    let na = tape.node(a)?;
    let nb = tape.node(b)?;
    if na.values.len() != nb.values.len() {
        return Err(CoreError::InvalidLayout("var_mul length mismatch"));
    }
    let vals: Vec<f64> = na
        .values
        .iter()
        .zip(nb.values.iter())
        .map(|(&x, &y)| x * y)
        .collect();
    let req = na.requires_grad || nb.requires_grad;
    Ok(tape.push_node(vals, req, TapeOp::Mul { a, b }))
}

pub fn var_scale(tape: &mut AutodiffTape, a: VarId, factor: f64) -> CoreResult<VarId> {
    let na = tape.node(a)?;
    let vals: Vec<f64> = na.values.iter().map(|&x| x * factor).collect();
    let req = na.requires_grad;
    Ok(tape.push_node(vals, req, TapeOp::Scale { a, factor }))
}

pub fn var_sum_all(tape: &mut AutodiffTape, a: VarId) -> CoreResult<VarId> {
    let na = tape.node(a)?;
    let s: f64 = na.values.iter().sum();
    let req = na.requires_grad;
    Ok(tape.push_node(vec![s], req, TapeOp::SumAll { a }))
}

pub fn var_matmul(
    tape: &mut AutodiffTape,
    a: VarId,
    b: VarId,
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<VarId> {
    let na = tape.node(a)?;
    let nb = tape.node(b)?;
    if na.values.len() != m * k || nb.values.len() != k * n {
        return Err(CoreError::InvalidLayout("var_matmul shape mismatch"));
    }
    let mut out = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0_f64;
            for p in 0..k {
                sum += na.values[r * k + p] * nb.values[p * n + c];
            }
            out[r * n + c] = sum;
        }
    }
    let req = na.requires_grad || nb.requires_grad;
    Ok(tape.push_node(out, req, TapeOp::MatMul { a, b, m, k, n }))
}
