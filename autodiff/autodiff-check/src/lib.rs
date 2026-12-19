//! `tensvode-autodiff-check` — Central finite-difference Jacobian checker and directional
//! VJP inner-product verifier validating analytical backward rules (`D14A` / `D14B`).
//!
//! Enforces strict finiteness on inputs, gradients, step size, tolerance, and function evaluations,
//! divides by the actual representable perturbation `effective_dx = (x + h) - (x - h)`, and fails
//! closed whenever step collapse (`effective_dx <= 0.0`) or non-finite values occur.

use tensvode_core_error::{CoreError, CoreResult};

/// Outcome classification for one finite-difference coordinate or directional check (`D14A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradCheckStatus {
    Pass,
    Fail,
    InvalidInput,
    StepCollapsed,
}

/// Per-coordinate finite-difference diagnostic record (`D14A` / `D14B`).
#[derive(Clone, Debug, PartialEq)]
pub struct GradCheckCoordReport {
    pub coord: usize,
    pub nominal_h: f64,
    pub effective_dx: f64,
    pub analytic_grad: f64,
    pub numeric_grad: Option<f64>,
    pub abs_err: Option<f64>,
    pub rel_err: Option<f64>,
    pub status: GradCheckStatus,
    pub reason: Option<&'static str>,
}

/// Complete diagnostic report returned by [`verify_central_finite_diff_detailed`] (`D14A`).
#[derive(Clone, Debug, PartialEq)]
pub struct GradCheckReport {
    pub status: GradCheckStatus,
    pub worst_abs_err: Option<f64>,
    pub worst_rel_err: Option<f64>,
    pub coords: Vec<GradCheckCoordReport>,
}

/// Detailed directional derivative vs multi-root VJP inner-product diagnostic (`D14B`).
#[derive(Clone, Debug, PartialEq)]
pub struct DirectionalVjpReport {
    pub status: GradCheckStatus,
    pub nominal_h: f64,
    pub effective_step_norm: f64,
    pub analytic_directional: f64,
    pub numeric_directional: Option<f64>,
    pub abs_err: Option<f64>,
    pub rel_err: Option<f64>,
    pub reason: Option<&'static str>,
}

/// Evaluates detailed per-coordinate central finite-difference diagnostics without swallowing
/// non-finite gradients, invalid tolerances, or step collapse (`(x + h) == (x - h)`).
pub fn verify_central_finite_diff_detailed<F>(
    x: &[f64],
    analytical_grad: &[f64],
    step_h: f64,
    max_abs_tol: f64,
    eval_scalar_loss: F,
) -> CoreResult<GradCheckReport>
where
    F: Fn(&[f64]) -> CoreResult<f64>,
{
    if x.len() != analytical_grad.len() {
        return Err(CoreError::InvalidLayout("gradient check length mismatch"));
    }
    if !step_h.is_finite() || step_h <= 0.0 {
        return Err(CoreError::Config(
            "central finite-difference step_h must be finite and strictly positive",
        ));
    }
    if !max_abs_tol.is_finite() || max_abs_tol < 0.0 {
        return Err(CoreError::Config(
            "central finite-difference max_abs_tol must be finite and non-negative",
        ));
    }
    for &xi in x {
        if !xi.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite input coordinate x in verify_central_finite_diff",
            ));
        }
    }
    for &gi in analytical_grad {
        if !gi.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite analytical gradient in verify_central_finite_diff",
            ));
        }
    }

    let mut work = x.to_vec();
    let mut coords = Vec::with_capacity(x.len());
    let mut worst_abs = 0.0_f64;
    let mut worst_rel = 0.0_f64;
    let mut overall = GradCheckStatus::Pass;

    for i in 0..x.len() {
        let orig = work[i];
        let xp = orig + step_h;
        let xm = orig - step_h;
        let effective_dx = xp - xm;
        if !xp.is_finite() || !xm.is_finite() || !effective_dx.is_finite() || effective_dx <= 0.0 {
            overall = GradCheckStatus::StepCollapsed;
            coords.push(GradCheckCoordReport {
                coord: i,
                nominal_h: step_h,
                effective_dx,
                analytic_grad: analytical_grad[i],
                numeric_grad: None,
                abs_err: None,
                rel_err: None,
                status: GradCheckStatus::StepCollapsed,
                reason: Some(
                    "perturbation step collapsed in IEEE-754 arithmetic ((x + h) - (x - h) <= 0)",
                ),
            });
            continue;
        }

        work[i] = xp;
        let fp = eval_scalar_loss(&work)?;
        work[i] = xm;
        let fm = eval_scalar_loss(&work)?;
        work[i] = orig;

        if !fp.is_finite() || !fm.is_finite() {
            overall = GradCheckStatus::InvalidInput;
            coords.push(GradCheckCoordReport {
                coord: i,
                nominal_h: step_h,
                effective_dx,
                analytic_grad: analytical_grad[i],
                numeric_grad: None,
                abs_err: None,
                rel_err: None,
                status: GradCheckStatus::InvalidInput,
                reason: Some("non-finite scalar loss evaluation at perturbed coordinate"),
            });
            continue;
        }

        let num_g = (fp - fm) / effective_dx;
        let abs_err = (analytical_grad[i] - num_g).abs();
        let rel_err = abs_err / analytical_grad[i].abs().max(num_g.abs()).max(1.0);
        if !num_g.is_finite() || !abs_err.is_finite() || !rel_err.is_finite() {
            overall = GradCheckStatus::InvalidInput;
            coords.push(GradCheckCoordReport {
                coord: i,
                nominal_h: step_h,
                effective_dx,
                analytic_grad: analytical_grad[i],
                numeric_grad: Some(num_g),
                abs_err: Some(abs_err),
                rel_err: Some(rel_err),
                status: GradCheckStatus::InvalidInput,
                reason: Some("non-finite finite-difference slope or error"),
            });
            continue;
        }

        if abs_err > worst_abs {
            worst_abs = abs_err;
        }
        if rel_err > worst_rel {
            worst_rel = rel_err;
        }

        let status = if abs_err <= max_abs_tol {
            GradCheckStatus::Pass
        } else {
            if overall == GradCheckStatus::Pass {
                overall = GradCheckStatus::Fail;
            }
            GradCheckStatus::Fail
        };
        coords.push(GradCheckCoordReport {
            coord: i,
            nominal_h: step_h,
            effective_dx,
            analytic_grad: analytical_grad[i],
            numeric_grad: Some(num_g),
            abs_err: Some(abs_err),
            rel_err: Some(rel_err),
            status,
            reason: if status == GradCheckStatus::Fail {
                Some("analytical backward gradient exceeded max_abs_tol")
            } else {
                None
            },
        });
    }

    let valid_metrics = overall == GradCheckStatus::Pass || overall == GradCheckStatus::Fail;
    Ok(GradCheckReport {
        status: overall,
        worst_abs_err: valid_metrics.then_some(worst_abs),
        worst_rel_err: valid_metrics.then_some(worst_rel),
        coords,
    })
}

/// Verifies `analytical_grad` matches central finite-difference `(f(x + h) - f(x - h)) / effective_dx`
/// within `max_abs_tol` (`D14A`). Rejects non-finite inputs/gradients, invalid `step_h`/`max_abs_tol`,
/// and floating-point step collapse (`(x + h) == (x - h)`).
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
    let report = verify_central_finite_diff_detailed(
        x,
        analytical_grad,
        step_h,
        max_abs_tol,
        eval_scalar_loss,
    )?;
    match report.status {
        GradCheckStatus::Pass => Ok(report.worst_abs_err.unwrap_or(0.0)),
        GradCheckStatus::StepCollapsed => Err(CoreError::NumericalFault(
            "central finite-difference perturbation collapsed ((x + h) == (x - h)); result inconclusive",
        )),
        GradCheckStatus::InvalidInput => Err(CoreError::NumericalFault(
            "non-finite scalar evaluation or slope during central finite-difference check",
        )),
        GradCheckStatus::Fail => Err(CoreError::NumericalFault(
            "analytical backward gradient diverged from central finite difference",
        )),
    }
}

/// Compares an independent directional finite difference along `direction` against the VJP
/// inner product `<analytical_grad, direction>` (`D14B`).
pub fn verify_directional_vjp_inner_product<F>(
    x: &[f64],
    analytical_grad: &[f64],
    direction: &[f64],
    step_h: f64,
    max_abs_tol: f64,
    eval_scalar_loss: F,
) -> CoreResult<DirectionalVjpReport>
where
    F: Fn(&[f64]) -> CoreResult<f64>,
{
    if x.len() != analytical_grad.len() || x.len() != direction.len() || x.is_empty() {
        return Err(CoreError::InvalidLayout(
            "directional VJP check requires matching non-empty x, analytical_grad, and direction",
        ));
    }
    if !step_h.is_finite() || step_h <= 0.0 || !max_abs_tol.is_finite() || max_abs_tol < 0.0 {
        return Err(CoreError::Config("invalid step_h or max_abs_tol"));
    }
    if x.iter()
        .chain(analytical_grad.iter())
        .chain(direction.iter())
        .any(|v| !v.is_finite())
    {
        return Err(CoreError::NumericalFault(
            "non-finite input, gradient, or direction in directional VJP check",
        ));
    }

    let mut xp = Vec::with_capacity(x.len());
    let mut xm = Vec::with_capacity(x.len());
    let mut eff_sq = 0.0_f64;
    let mut dir_sq = 0.0_f64;
    let mut analytic_dir = 0.0_f64;
    for i in 0..x.len() {
        let p = x[i] + step_h * direction[i];
        let m = x[i] - step_h * direction[i];
        if !p.is_finite() || !m.is_finite() {
            return Ok(DirectionalVjpReport {
                status: GradCheckStatus::StepCollapsed,
                nominal_h: step_h,
                effective_step_norm: 0.0,
                analytic_directional: 0.0,
                numeric_directional: None,
                abs_err: None,
                rel_err: None,
                reason: Some("directional perturbation overflowed to non-finite"),
            });
        }
        let d = p - m;
        eff_sq += d * d;
        dir_sq += direction[i] * direction[i];
        analytic_dir += analytical_grad[i] * direction[i];
        xp.push(p);
        xm.push(m);
    }
    let dir_norm = dir_sq.sqrt();
    let eff_norm = eff_sq.sqrt();
    if dir_norm == 0.0 || eff_norm == 0.0 || !eff_norm.is_finite() {
        return Ok(DirectionalVjpReport {
            status: GradCheckStatus::StepCollapsed,
            nominal_h: step_h,
            effective_step_norm: eff_norm,
            analytic_directional: analytic_dir,
            numeric_directional: None,
            abs_err: None,
            rel_err: None,
            reason: Some("directional perturbation collapsed to zero effective displacement"),
        });
    }

    let fp = eval_scalar_loss(&xp)?;
    let fm = eval_scalar_loss(&xm)?;
    if !fp.is_finite() || !fm.is_finite() {
        return Ok(DirectionalVjpReport {
            status: GradCheckStatus::InvalidInput,
            nominal_h: step_h,
            effective_step_norm: eff_norm,
            analytic_directional: analytic_dir,
            numeric_directional: None,
            abs_err: None,
            rel_err: None,
            reason: Some("non-finite loss in directional finite difference"),
        });
    }

    let effective_2h = eff_norm / dir_norm;
    let num_dir = (fp - fm) / effective_2h;
    let abs_err = (analytic_dir - num_dir).abs();
    let rel_err = abs_err / analytic_dir.abs().max(num_dir.abs()).max(1.0);
    let status = if abs_err.is_finite() && abs_err <= max_abs_tol {
        GradCheckStatus::Pass
    } else {
        GradCheckStatus::Fail
    };
    Ok(DirectionalVjpReport {
        status,
        nominal_h: step_h,
        effective_step_norm: eff_norm,
        analytic_directional: analytic_dir,
        numeric_directional: Some(num_dir),
        abs_err: Some(abs_err),
        rel_err: Some(rel_err),
        reason: if status == GradCheckStatus::Fail {
            Some("directional derivative diverged from VJP inner product")
        } else {
            None
        },
    })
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
        let x_init = vec![0.4, -0.3, 0.7, 0.2, -0.5, 0.8];
        let w_norm = vec![1.1, 0.9, 1.2];
        let w_up = vec![0.3, -0.2, 0.5, 0.1, -0.4, 0.6];
        let h0 = vec![0.1, -0.1, 0.2];
        let decay = vec![0.85, 0.70, 0.90];
        let w_cls = vec![
            0.2, -0.3, 0.4, 0.1, // row 0
            -0.5, 0.2, 0.1, 0.3, // row 1
            0.3, 0.4, -0.2, -0.1, // row 2
        ];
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

        // D14B: directional finite difference matches VJP inner product across multiple step sizes.
        let dir = vec![0.5, -0.4, 0.3, -0.2, 0.6, -0.1];
        for h in [1e-5, 1e-6, 1e-7] {
            let dv = verify_directional_vjp_inner_product(&x_init, &gx, &dir, h, 1e-6, |cand_x| {
                Ok(run_graph(cand_x, &decay)?.0)
            })
            .unwrap();
            assert_eq!(dv.status, GradCheckStatus::Pass);
            assert!(dv.abs_err.unwrap() < 1e-6);
        }
    }

    #[test]
    fn d14_rejects_nan_grad_zero_step_and_2pow54_step_collapse_counterexamples() {
        let linear = |xs: &[f64]| Ok(xs[0]);

        // 1. True derivative 1.0 passes; wrong derivative 0.0 fails.
        assert!(verify_central_finite_diff(&[1.5], &[1.0], 1e-6, 1e-6, linear).is_ok());
        assert!(verify_central_finite_diff(&[1.5], &[0.0], 1e-6, 1e-6, linear).is_err());

        // 2. Analytic gradient NaN MUST fail (old bug returned Ok(0.0)).
        assert!(verify_central_finite_diff(&[1.5], &[f64::NAN], 1e-6, 1e-6, linear).is_err());
        assert!(verify_central_finite_diff(&[1.5], &[f64::INFINITY], 1e-6, 1e-6, linear).is_err());

        // 3. x = 2^54 with h = 1e-6 collapses (x+h == x-h == x); wrong grad 0 MUST NOT return Ok(0.0).
        let x_big = (1_u64 << 54) as f64;
        let det =
            verify_central_finite_diff_detailed(&[x_big], &[0.0], 1e-6, 1e-6, linear).unwrap();
        assert_eq!(det.status, GradCheckStatus::StepCollapsed);
        assert_eq!(det.coords[0].effective_dx, 0.0);
        assert!(verify_central_finite_diff(&[x_big], &[0.0], 1e-6, 1e-6, linear).is_err());

        // 4. Zero/negative step_h and negative/NaN tolerance rejected.
        assert!(verify_central_finite_diff(&[1.0], &[1.0], 0.0, 1e-6, linear).is_err());
        assert!(verify_central_finite_diff(&[1.0], &[1.0], -1e-6, 1e-6, linear).is_err());
        assert!(verify_central_finite_diff(&[1.0], &[1.0], 1e-6, -1e-6, linear).is_err());
        assert!(verify_central_finite_diff(&[1.0], &[1.0], 1e-6, f64::NAN, linear).is_err());
    }

    #[test]
    fn d04_autodiff_ce_and_backward_preserve_ln2_and_half_grad_at_2pow53_and_2pow54() {
        for shift in [(1_u64 << 53) as f64, (1_u64 << 54) as f64] {
            let mut tape = AutodiffTape::new();
            let v_logits = tape.leaf(vec![shift, shift], true);
            let loss_id =
                var_global_cross_entropy(&mut tape, v_logits, vec![Some(0)], 2, 1).unwrap();
            let loss_val = tape.node(loss_id).unwrap().values[0];
            let gs = backward(&tape, loss_id).unwrap();
            let grad = gs.get(v_logits).unwrap();
            assert!((loss_val - std::f64::consts::LN_2).abs() < 1e-14);
            assert!((grad[0] - (-0.5)).abs() < 1e-14);
            assert!((grad[1] - 0.5).abs() < 1e-14);
        }
    }
}
