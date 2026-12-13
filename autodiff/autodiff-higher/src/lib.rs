//! `tensvode-autodiff-higher` — AMP Loss-Scale root VJP injection, immediate non-finite gradient
//! scanning (keeping AMP state decoupled from inference graphs), and directional/HVP probes.

use tensvode_autodiff_grad::{GradStore, backward};
use tensvode_autodiff_tape::{AutodiffTape, TapeOp, VarId};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug, PartialEq)]
pub struct ScaledBackwardReport {
    pub loss_scale: f64,
    pub all_finite: bool,
    pub nan_grad_elements: usize,
    pub inf_grad_elements: usize,
    pub first_fault_var: Option<VarId>,
    pub unscaled_leaf_grads: Vec<(VarId, Vec<f64>)>,
}

/// Injects `loss_scale` at the scalar loss root of `AutodiffTape` (without polluting forward ops),
/// executes reverse-mode AD, immediately detects `NaN` / `Inf` across all trainable leaf gradients,
/// and unscales by `1.0 / loss_scale` when clean.
pub fn backward_with_loss_scale(
    tape: &mut AutodiffTape,
    loss_id: VarId,
    loss_scale: f64,
) -> CoreResult<(GradStore, ScaledBackwardReport)> {
    if !loss_scale.is_finite() || loss_scale <= 0.0 {
        return Err(CoreError::Config(
            "loss_scale must be finite and strictly positive",
        ));
    }
    let loss_node = tape.node(loss_id)?;
    if loss_node.values.len() != 1 {
        return Err(CoreError::InvalidLayout(
            "backward_with_loss_scale requires scalar loss VarId",
        ));
    }
    let scaled_loss_val = loss_node.values[0] * loss_scale;
    let req = loss_node.requires_grad;
    let scaled_loss_id = tape.push_node(
        vec![scaled_loss_val],
        req,
        TapeOp::Scale {
            a: loss_id,
            factor: loss_scale,
        },
    );

    let store = backward(tape, scaled_loss_id)?;
    let inv_scale = 1.0 / loss_scale;
    let mut nan_count = 0_usize;
    let mut inf_count = 0_usize;
    let mut first_fault = None;
    let mut unscaled_leaves = Vec::new();

    for (idx, node) in tape.nodes().iter().enumerate() {
        if !node.requires_grad || !matches!(node.op, TapeOp::Leaf) {
            continue;
        }
        let vid = VarId(idx);
        if let Some(raw_g) = store.get(vid) {
            let mut clean_vec = Vec::with_capacity(raw_g.len());
            for &gv in raw_g {
                let unscaled = gv * inv_scale;
                if gv.is_nan() || unscaled.is_nan() {
                    nan_count += 1;
                    if first_fault.is_none() {
                        first_fault = Some(vid);
                    }
                } else if gv.is_infinite() || unscaled.is_infinite() {
                    inf_count += 1;
                    if first_fault.is_none() {
                        first_fault = Some(vid);
                    }
                }
                clean_vec.push(unscaled);
            }
            unscaled_leaves.push((vid, clean_vec));
        }
    }

    let all_finite = nan_count == 0 && inf_count == 0;
    Ok((
        store,
        ScaledBackwardReport {
            loss_scale,
            all_finite,
            nan_grad_elements: nan_count,
            inf_grad_elements: inf_count,
            first_fault_var: first_fault,
            unscaled_leaf_grads: unscaled_leaves,
        },
    ))
}

/// Central finite-difference directional derivative $D_v f(x) \approx \frac{f(x + \epsilon v) - f(x - \epsilon v)}{2\epsilon}$.
#[must_use]
pub fn directional_derivative_fd<F>(x: &[f64], direction: &[f64], eps: f64, f: F) -> f64
where
    F: Fn(&[f64]) -> f64,
{
    let xp: Vec<f64> = x
        .iter()
        .zip(direction.iter())
        .map(|(&a, &d)| a + eps * d)
        .collect();
    let xm: Vec<f64> = x
        .iter()
        .zip(direction.iter())
        .map(|(&a, &d)| a - eps * d)
        .collect();
    (f(&xp) - f(&xm)) / (2.0 * eps)
}

/// Central finite-difference Hessian-vector product $H(x) v \approx \frac{\nabla f(x + \epsilon v) - \nabla f(x - \epsilon v)}{2\epsilon}$.
pub fn hessian_vector_product_fd<G>(
    x: &[f64],
    direction: &[f64],
    eps: f64,
    grad_fn: G,
) -> CoreResult<Vec<f64>>
where
    G: Fn(&[f64]) -> CoreResult<Vec<f64>>,
{
    if x.len() != direction.len() || eps <= 0.0 {
        return Err(CoreError::InvalidLayout("invalid HVP input dimensions"));
    }
    let xp: Vec<f64> = x
        .iter()
        .zip(direction.iter())
        .map(|(&a, &d)| a + eps * d)
        .collect();
    let xm: Vec<f64> = x
        .iter()
        .zip(direction.iter())
        .map(|(&a, &d)| a - eps * d)
        .collect();
    let gp = grad_fn(&xp)?;
    let gm = grad_fn(&xm)?;
    Ok(gp
        .iter()
        .zip(gm.iter())
        .map(|(&p, &m)| (p - m) / (2.0 * eps))
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn loss_scaled_backward_recovers_exact_unscaled_gradients_and_detects_overflow() {
        let mut tape = AutodiffTape::new();
        let w = tape.leaf(vec![3.0, -4.0], true);
        let sq = tape.push_node(vec![9.0, 16.0], true, TapeOp::Mul { a: w, b: w });
        let loss = tape.push_node(vec![25.0], true, TapeOp::SumAll { a: sq });

        let (_, rep) = backward_with_loss_scale(&mut tape, loss, 1024.0).unwrap();
        assert!(rep.all_finite);
        assert_eq!(rep.unscaled_leaf_grads.len(), 1);
        let g = &rep.unscaled_leaf_grads[0].1;
        assert!((g[0] - 6.0).abs() < 1e-12);
        assert!((g[1] + 8.0).abs() < 1e-12);

        // Overflow detection when `loss_scale * local_derivative` overflows IEEE-754 f64 to Inf!
        let mut ov_tape = AutodiffTape::new();
        let w_big = ov_tape.leaf(vec![1.0], true);
        let scaled_node = ov_tape.push_node(
            vec![1.0e308],
            true,
            TapeOp::Scale {
                a: w_big,
                factor: 1.0e308,
            },
        );
        let (_, ov_rep) = backward_with_loss_scale(&mut ov_tape, scaled_node, 1024.0).unwrap();
        assert!(!ov_rep.all_finite);
        assert_eq!(ov_rep.first_fault_var, Some(w_big));
    }
}
