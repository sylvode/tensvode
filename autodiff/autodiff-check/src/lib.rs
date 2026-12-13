//! `tensvode-autodiff-check` — Central finite-difference Jacobian checker validating every
//! analytical backward rule in `autodiff-grad`.

use tensvode_core_error::{CoreError, CoreResult};

/// Verifies `analytical_grad` matches central finite-difference `(f(x + h) - f(x - h)) / (2h)`
/// within `max_abs_tol`.
pub fn verify_central_finite_diff<F>(
    x: &[f64],
    analytical_grad: &[f64],
    step_h: f64,
    max_abs_tol: f64,
    eval_scalar_loss: F,
) -> CoreResult<f64>
where
    F: Fn(&[f64]) -> CoreResult<f64>,
{
    if x.len() != analytical_grad.len() {
        return Err(CoreError::InvalidLayout("gradient check length mismatch"));
    }
    let mut work = x.to_vec();
    let mut worst_err = 0.0_f64;
    for i in 0..x.len() {
        let orig = work[i];
        work[i] = orig + step_h;
        let fp = eval_scalar_loss(&work)?;
        work[i] = orig - step_h;
        let fm = eval_scalar_loss(&work)?;
        work[i] = orig;
        let num_g = (fp - fm) / (2.0 * step_h);
        let err = (analytical_grad[i] - num_g).abs();
        if err > worst_err {
            worst_err = err;
        }
        if err > max_abs_tol {
            return Err(CoreError::NumericalFault(
                "analytical backward gradient diverged from central finite difference",
            ));
        }
    }
    Ok(worst_err)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_autodiff_core::{
        AutodiffTape, backward, var_global_cross_entropy, var_linear_recurrent_scan, var_matmul,
        var_rmsnorm, var_swiglu,
    };

    #[test]
    fn matmul_rmsnorm_swiglu_recurrent_and_ce_match_central_finite_differences() {
        // Composite hybrid network: RMSNorm -> SwiGLU -> LinearRecurrentScan -> MatMul -> CrossEntropy!
        let x_init = vec![0.4, -0.3, 0.7, 0.2, -0.5, 0.8]; // [2, 3]
        let w_norm = vec![1.1, 0.9, 1.2];
        let w_up = vec![0.3, -0.2, 0.5, 0.1, -0.4, 0.6]; // [2, 3]
        let h0 = vec![0.1, -0.1, 0.2];
        let decay = vec![0.85, 0.70, 0.90];
        let w_cls = vec![
            0.2, -0.3, 0.4, 0.1, // row 0
            -0.5, 0.2, 0.1, 0.3, // row 1
            0.3, 0.4, -0.2, -0.1, // row 2
        ]; // [3, 4]
        let targets = vec![Some(2_usize), Some(0_usize)];

        let run_graph = |x_in: &[f64], dec_in: &[f64]| -> CoreResult<(f64, Vec<f64>, Vec<f64>)> {
            let mut tape = AutodiffTape::new();
            let vx = tape.leaf(x_in.to_vec(), true);
            let vw = tape.leaf(w_norm.clone(), true);
            let vup = tape.leaf(w_up.clone(), true);
            let vh0 = tape.leaf(h0.clone(), true);
            let vdec = tape.leaf(dec_in.to_vec(), true);
            let vwcls = tape.leaf(w_cls.clone(), true);

            let normed = var_rmsnorm(&mut tape, vx, vw, 1e-5, 3)?;
            let act = var_swiglu(&mut tape, normed, vup)?;
            let rec = var_linear_recurrent_scan(&mut tape, vh0, act, vdec, 2, 3)?;
            let logits = var_matmul(&mut tape, rec, vwcls, 2, 3, 4)?;
            let loss = var_global_cross_entropy(&mut tape, logits, targets.clone(), 4, 2)?;
            let loss_val = tape.node(loss)?.values[0];
            let gs = backward(&tape, loss)?;
            Ok((
                loss_val,
                gs.get(vx).unwrap().to_vec(),
                gs.get(vdec).unwrap().to_vec(),
            ))
        };

        let (_, gx, gdec) = run_graph(&x_init, &decay).unwrap();
        let err_x = verify_central_finite_diff(&x_init, &gx, 1e-6, 1e-6, |cand_x| {
            Ok(run_graph(cand_x, &decay)?.0)
        })
        .unwrap();
        let err_dec = verify_central_finite_diff(&decay, &gdec, 1e-6, 1e-6, |cand_d| {
            Ok(run_graph(&x_init, cand_d)?.0)
        })
        .unwrap();
        assert!(err_x < 1e-7);
        assert!(err_dec < 1e-7);
    }
}
