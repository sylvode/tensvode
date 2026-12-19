// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tensvode-distillation-kl` — Temperature-scaled Forward KL, Reverse KL, JSD, and Top-K +
//! residual-tail-bucket sparse KL with exact analytical student logit gradients.

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KlDirection {
    ForwardKl,
    ReverseKl,
    JensenShannon,
}

pub fn temperature_scaled_kl_f64(
    teacher_logits: &[f32],
    student_logits: &[f32],
    temperature: f64,
) -> CoreResult<f64> {
    let (loss, _) = distill_kl_loss_and_grad(
        teacher_logits,
        student_logits,
        temperature,
        KlDirection::ForwardKl,
    )?;
    Ok(loss)
}

/// Computes $T^2 \cdot D(p_T^{(T)} \| p_S^{(T)})$ AND exact analytical gradient $\frac{\partial L}{\partial z_S}$
/// across `ForwardKl` (mode-covering), `ReverseKl` (mode-seeking for small models), and `JensenShannon`.
pub fn distill_kl_loss_and_grad(
    teacher_logits: &[f32],
    student_logits: &[f32],
    temperature: f64,
    direction: KlDirection,
) -> CoreResult<(f64, Vec<f64>)> {
    let v = teacher_logits.len();
    if v == 0
        || v != student_logits.len()
        || !temperature.is_finite()
        || temperature <= 0.0
        || teacher_logits.iter().any(|x| !x.is_finite())
        || student_logits.iter().any(|x| !x.is_finite())
    {
        return Err(CoreError::InvalidLayout(
            "invalid inputs to distill_kl_loss_and_grad",
        ));
    }
    let (log_pt, pt) = log_softmax_temp(teacher_logits, temperature)?;
    let (log_ps, ps) = log_softmax_temp(student_logits, temperature)?;
    let t2 = temperature * temperature;
    if !t2.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite temperature^2 in distill_kl_loss_and_grad",
        ));
    }

    match direction {
        KlDirection::ForwardKl => {
            let mut kl = 0.0_f64;
            let mut grad = Vec::with_capacity(v);
            for i in 0..v {
                if pt[i] > 0.0 {
                    kl += pt[i] * (log_pt[i] - log_ps[i]);
                }
                // d/dz_i [ T^2 * sum_j p_T(j) (log p_T(j) - log p_S(j)) ] = T * (p_S(i) - p_T(i))
                grad.push(temperature * (ps[i] - pt[i]));
            }
            Ok((kl * t2, grad))
        }
        KlDirection::ReverseKl => {
            // L = T^2 * sum_j p_S(j) * (log p_S(j) - log p_T(j))
            let mut rkl = 0.0_f64;
            let mut diffs = Vec::with_capacity(v);
            for i in 0..v {
                let diff = log_ps[i] - log_pt[i];
                diffs.push(diff);
                if ps[i] > 0.0 {
                    rkl += ps[i] * diff;
                }
            }
            // Jacobian of softmax: d/dz_i [T^2 * E_{p_S}[Delta]] = T * p_S(i) * (Delta_i - E_{p_S}[Delta])
            let grad: Vec<f64> = (0..v)
                .map(|i| temperature * ps[i] * (diffs[i] - rkl))
                .collect();
            Ok((rkl * t2, grad))
        }
        KlDirection::JensenShannon => {
            // JSD = 0.5 * KL(p_T || M) + 0.5 * KL(p_S || M), M = 0.5 * (p_T + p_S)
            let mut jsd = 0.0_f64;
            let mut log_ratio_sm = Vec::with_capacity(v);
            for i in 0..v {
                let m = (0.5 * (pt[i] + ps[i])).max(1e-300);
                let log_m = m.ln();
                if pt[i] > 0.0 {
                    jsd += 0.5 * pt[i] * (log_pt[i] - log_m);
                }
                let r_sm = log_ps[i] - log_m;
                log_ratio_sm.push(r_sm);
                if ps[i] > 0.0 {
                    jsd += 0.5 * ps[i] * r_sm;
                }
            }
            // d/dp_S(j) [JSD] = 0.5 * log(p_S(j) / M(j)) -> softmax VJP: 0.5 * T * p_S(i) * (r_i - E_{p_S}[r])
            let mean_r: f64 = ps.iter().zip(log_ratio_sm.iter()).map(|(p, r)| p * r).sum();
            let grad: Vec<f64> = (0..v)
                .map(|i| 0.5 * temperature * ps[i] * (log_ratio_sm[i] - mean_r))
                .collect();
            Ok((jsd * t2, grad))
        }
    }
}

/// Forward KL after pooling non-Top-K tokens into one tail event.
/// Evaluate the tail mass in log space, including when its complement rounds to 1.
pub fn sparse_topk_residual_kl_and_grad(
    topk_indices: &[usize],
    topk_teacher_probs: &[f64],
    student_logits: &[f32],
    temperature: f64,
) -> CoreResult<(f64, Vec<f64>)> {
    let v = student_logits.len();
    if topk_indices.len() != topk_teacher_probs.len()
        || v == 0
        || topk_indices.len() > v
        || !temperature.is_finite()
        || temperature <= 0.0
        || student_logits.iter().any(|x| !x.is_finite())
    {
        return Err(CoreError::InvalidLayout("invalid sparse KL inputs"));
    }
    let mut is_topk = vec![false; v];
    let mut p_sum = 0.0;
    for (&i, &p) in topk_indices.iter().zip(topk_teacher_probs) {
        if i >= v || is_topk[i] || !(0.0..=1.0).contains(&p) {
            return Err(CoreError::InvalidLayout(
                "invalid teacher token or probability",
            ));
        }
        is_topk[i] = true;
        p_sum += p;
    }
    // Accommodate roundoff when reconstructing probabilities from f32 log targets.
    const MASS_EPS: f64 = 1e-6;
    let full = topk_indices.len() == v;
    if p_sum > 1.0 + MASS_EPS || (full && (p_sum - 1.0).abs() > MASS_EPS) {
        return Err(CoreError::InvalidLayout(
            "inconsistent teacher probability mass",
        ));
    }
    let normalizer = if full || p_sum > 1.0 { p_sum } else { 1.0 };
    let p_tail = 1.0 - p_sum / normalizer;
    let max_z = student_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let centered: Vec<f64> = student_logits
        .iter()
        .map(|&x| (f64::from(x) - f64::from(max_z)) / temperature)
        .collect();
    let log_z = centered.iter().map(|x| x.exp()).sum::<f64>().ln();
    let mut kl = 0.0;
    let mut grad: Vec<f64> = centered.iter().map(|&x| (x - log_z).exp()).collect();
    for (&i, &p) in topk_indices.iter().zip(topk_teacher_probs) {
        let target = p / normalizer;
        if target > 0.0 {
            kl += target * (target.ln() - (centered[i] - log_z));
        }
        grad[i] -= target;
    }
    if p_tail > 0.0 {
        let tail = (0..v).filter(|&i| !is_topk[i]);
        let max_tail = tail
            .clone()
            .map(|i| student_logits[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let shifted = |i: usize| (f64::from(student_logits[i]) - f64::from(max_tail)) / temperature;
        let tail_norm = tail.clone().map(|i| shifted(i).exp()).sum::<f64>().ln();
        let log_q_tail = (f64::from(max_tail) - f64::from(max_z)) / temperature + tail_norm - log_z;
        kl += p_tail * (p_tail.ln() - log_q_tail);
        // Use a conditional softmax over tail logits without dividing by a tiny mass.
        for i in tail {
            grad[i] -= p_tail * (shifted(i) - tail_norm).exp();
        }
    }
    for g in &mut grad {
        *g *= temperature;
    }
    let loss = kl * temperature * temperature;
    if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
        return Err(CoreError::InvalidLayout("non-finite sparse KL result"));
    }
    Ok((loss, grad))
}

/// Vocabulary-chunked KL + exact analytical student logit gradient (`A4.03`).
/// Synchronizes `(max, sum_exp)` globally across all vocab chunks in Pass 1 to obtain exact
/// global `logsumexp`, then accumulates KL & gradients chunk-by-chunk in Pass 2 without
/// materializing full-vocabulary softmax buffers. Applies `T^2` to loss and `T` to grad ONCE.
pub fn chunked_vocab_kl_loss_and_grad(
    teacher_logits: &[f32],
    student_logits: &[f32],
    temperature: f64,
    chunk_size: usize,
    direction: KlDirection,
) -> CoreResult<(f64, Vec<f64>)> {
    let v = teacher_logits.len();
    if v == 0
        || v != student_logits.len()
        || chunk_size == 0
        || !temperature.is_finite()
        || temperature <= 0.0
        || teacher_logits.iter().any(|x| !x.is_finite())
        || student_logits.iter().any(|x| !x.is_finite())
    {
        return Err(CoreError::InvalidLayout(
            "invalid inputs to chunked_vocab_kl_loss_and_grad",
        ));
    }

    let (max_t, log_z_t) =
        chunked_global_shifted_logsumexp(teacher_logits, temperature, chunk_size)?;
    let (max_s, log_z_s) =
        chunked_global_shifted_logsumexp(student_logits, temperature, chunk_size)?;
    let t2 = temperature * temperature;
    if !t2.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite temperature^2 in chunked_vocab_kl_loss_and_grad",
        ));
    }

    match direction {
        KlDirection::ForwardKl => {
            let mut kl = 0.0_f64;
            let mut grad = vec![0.0_f64; v];
            for start in (0..v).step_by(chunk_size) {
                let end = (start + chunk_size).min(v);
                for i in start..end {
                    let log_pt = (f64::from(teacher_logits[i]) - max_t) / temperature - log_z_t;
                    let log_ps = (f64::from(student_logits[i]) - max_s) / temperature - log_z_s;
                    let pt = log_pt.exp();
                    let ps = log_ps.exp();
                    if pt > 0.0 {
                        kl += pt * (log_pt - log_ps);
                    }
                    grad[i] = temperature * (ps - pt);
                }
            }
            let loss = kl * t2;
            if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite chunked ForwardKl result",
                ));
            }
            Ok((loss, grad))
        }
        KlDirection::ReverseKl => {
            let mut rkl = 0.0_f64;
            for start in (0..v).step_by(chunk_size) {
                let end = (start + chunk_size).min(v);
                for i in start..end {
                    let log_pt = (f64::from(teacher_logits[i]) - max_t) / temperature - log_z_t;
                    let log_ps = (f64::from(student_logits[i]) - max_s) / temperature - log_z_s;
                    let ps = log_ps.exp();
                    if ps > 0.0 {
                        rkl += ps * (log_ps - log_pt);
                    }
                }
            }
            let mut grad = vec![0.0_f64; v];
            for start in (0..v).step_by(chunk_size) {
                let end = (start + chunk_size).min(v);
                for i in start..end {
                    let log_pt = (f64::from(teacher_logits[i]) - max_t) / temperature - log_z_t;
                    let log_ps = (f64::from(student_logits[i]) - max_s) / temperature - log_z_s;
                    let ps = log_ps.exp();
                    grad[i] = temperature * ps * ((log_ps - log_pt) - rkl);
                }
            }
            let loss = rkl * t2;
            if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                return Err(CoreError::NumericalFault(
                    "non-finite chunked ReverseKl result",
                ));
            }
            Ok((loss, grad))
        }
        KlDirection::JensenShannon => {
            let mut jsd = 0.0_f64;
            let mut mean_r = 0.0_f64;
            for start in (0..v).step_by(chunk_size) {
                let end = (start + chunk_size).min(v);
                for i in start..end {
                    let log_pt = (f64::from(teacher_logits[i]) - max_t) / temperature - log_z_t;
                    let log_ps = (f64::from(student_logits[i]) - max_s) / temperature - log_z_s;
                    let pt = log_pt.exp();
                    let ps = log_ps.exp();
                    let m = (0.5 * (pt + ps)).max(1e-300);
                    let log_m = m.ln();
                    if pt > 0.0 {
                        jsd += 0.5 * pt * (log_pt - log_m);
                    }
                    let r_sm = log_ps - log_m;
                    if ps > 0.0 {
                        jsd += 0.5 * ps * r_sm;
                    }
                    mean_r += ps * r_sm;
                }
            }
            let mut grad = vec![0.0_f64; v];
            for start in (0..v).step_by(chunk_size) {
                let end = (start + chunk_size).min(v);
                for i in start..end {
                    let log_pt = (f64::from(teacher_logits[i]) - max_t) / temperature - log_z_t;
                    let log_ps = (f64::from(student_logits[i]) - max_s) / temperature - log_z_s;
                    let pt = log_pt.exp();
                    let ps = log_ps.exp();
                    let m = (0.5 * (pt + ps)).max(1e-300);
                    let r_sm = log_ps - m.ln();
                    grad[i] = 0.5 * temperature * ps * (r_sm - mean_r);
                }
            }
            let loss = jsd * t2;
            if !loss.is_finite() || grad.iter().any(|g| !g.is_finite()) {
                return Err(CoreError::NumericalFault("non-finite chunked JSD result"));
            }
            Ok((loss, grad))
        }
    }
}

/// Online two-pass globally synchronized shifted log-normalizer `(global_max, log_z_shifted)`
/// across arbitrary vocab chunks (`D04A`). Subtracts `global_max` BEFORE temperature division
/// and never adds `global_max` back into `log_z`, preserving shift invariance at `2^53`/`2^54`.
fn chunked_global_shifted_logsumexp(
    logits: &[f32],
    temperature: f64,
    chunk_size: usize,
) -> CoreResult<(f64, f64)> {
    let mut global_max = f64::NEG_INFINITY;
    let mut chunk_stats: Vec<(f64, f64)> = Vec::new();
    for chunk in logits.chunks(chunk_size) {
        let mut c_max = f64::NEG_INFINITY;
        for &x in chunk {
            let v = f64::from(x);
            if v > c_max {
                c_max = v;
            }
        }
        let mut c_sum = 0.0_f64;
        for &x in chunk {
            let scaled = (f64::from(x) - c_max) / temperature;
            if !scaled.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite temperature-scaled shifted logit in chunked_global_shifted_logsumexp",
                ));
            }
            c_sum += scaled.exp();
        }
        if c_max > global_max {
            global_max = c_max;
        }
        chunk_stats.push((c_max, c_sum));
    }
    let mut global_sum = 0.0_f64;
    for (c_max, c_sum) in chunk_stats {
        let shift = (c_max - global_max) / temperature;
        if !shift.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite chunk shift in chunked_global_shifted_logsumexp",
            ));
        }
        global_sum += c_sum * shift.exp();
    }
    if !global_sum.is_finite() || global_sum <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-finite global chunked logsumexp",
        ));
    }
    Ok((global_max, global_sum.ln()))
}

/// Validates that temperature scaling `T^2` on loss and `T` on gradient was applied EXACTLY ONCE
/// and that BOTH observed and reference values are strictly finite (`D14B` / `D04A`).
pub fn verify_single_temperature_scaling(
    observed_loss: f64,
    observed_grad: &[f64],
    teacher_logits: &[f32],
    student_logits: &[f32],
    temperature: f64,
) -> CoreResult<()> {
    if !observed_loss.is_finite() || observed_grad.iter().any(|g| !g.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite observed loss or gradient in verify_single_temperature_scaling",
        ));
    }
    let (ref_loss, ref_grad) = distill_kl_loss_and_grad(
        teacher_logits,
        student_logits,
        temperature,
        KlDirection::ForwardKl,
    )?;
    if !ref_loss.is_finite() || ref_grad.iter().any(|g| !g.is_finite()) {
        return Err(CoreError::NumericalFault(
            "non-finite reference loss or gradient in verify_single_temperature_scaling",
        ));
    }
    if observed_grad.len() != ref_grad.len() {
        return Err(CoreError::InvalidLayout(
            "temperature scaling check grad length mismatch",
        ));
    }
    let loss_tol = 1e-6 + 1e-5 * ref_loss.abs();
    if (observed_loss - ref_loss).abs() > loss_tol {
        return Err(CoreError::NumericalFault(
            "temperature^2 scaling mismatch (possible double temperature scaling)",
        ));
    }
    for (&og, &rg) in observed_grad.iter().zip(&ref_grad) {
        let g_tol = 1e-6 + 1e-5 * rg.abs();
        if (og - rg).abs() > g_tol {
            return Err(CoreError::NumericalFault(
                "gradient temperature scaling mismatch (possible double temperature scaling)",
            ));
        }
    }
    Ok(())
}

/// Shifted log-softmax `(log_p, p)` subtracting `max_z` BEFORE temperature division and never
/// adding `max_z` back into `log_z` (`D04A`).
pub fn log_softmax_temp(logits: &[f32], temperature: f64) -> CoreResult<(Vec<f64>, Vec<f64>)> {
    if logits.is_empty()
        || !temperature.is_finite()
        || temperature <= 0.0
        || logits.iter().any(|x| !x.is_finite())
    {
        return Err(CoreError::InvalidLayout(
            "invalid logits or temperature in log_softmax_temp",
        ));
    }
    let max_z = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut shifted = Vec::with_capacity(logits.len());
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        let s = (f64::from(v) - max_z) / temperature;
        if !s.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite temperature-scaled shifted logit in log_softmax_temp",
            ));
        }
        shifted.push(s);
        sum_exp += s.exp();
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-finite log_softmax_temp partition sum",
        ));
    }
    let log_z = sum_exp.ln();
    let log_p: Vec<f64> = shifted.iter().map(|&s| s - log_z).collect();
    let p: Vec<f64> = log_p.iter().map(|&lp| lp.exp()).collect();
    Ok((log_p, p))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn forward_reverse_jsd_and_sparse_topk_kl_gradients_match_central_finite_differences() {
        let t_logits = [2.4_f32, -0.8, 1.1, -1.9];
        let s_logits = [1.2_f32, 0.3, 0.5, -0.7];
        let temp = 2.0_f64;
        let eps = 1e-4_f32;

        for dir in [
            KlDirection::ForwardKl,
            KlDirection::ReverseKl,
            KlDirection::JensenShannon,
        ] {
            let (_loss, grad) = distill_kl_loss_and_grad(&t_logits, &s_logits, temp, dir).unwrap();
            let mut sp = s_logits;
            sp[0] += eps;
            let (lp, _) = distill_kl_loss_and_grad(&t_logits, &sp, temp, dir).unwrap();
            let mut sm = s_logits;
            sm[0] -= eps;
            let (lm, _) = distill_kl_loss_and_grad(&t_logits, &sm, temp, dir).unwrap();
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!(
                (grad[0] - fd).abs() < 1e-4,
                "dir={dir:?} grad={} fd={fd}",
                grad[0]
            );
        }

        // Sparse Top-2 + residual bucket gradient check (both top-k slot 0 and tail slot 3!)
        let (_, g_sp) =
            sparse_topk_residual_kl_and_grad(&[0, 2], &[0.55, 0.30], &s_logits, temp).unwrap();
        for check_idx in [0_usize, 3_usize] {
            let mut sp = s_logits;
            sp[check_idx] += eps;
            let (lp, _) =
                sparse_topk_residual_kl_and_grad(&[0, 2], &[0.55, 0.30], &sp, temp).unwrap();
            let mut sm = s_logits;
            sm[check_idx] -= eps;
            let (lm, _) =
                sparse_topk_residual_kl_and_grad(&[0, 2], &[0.55, 0.30], &sm, temp).unwrap();
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!((g_sp[check_idx] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn one_tail_matches_dense_when_top_mass_rounds_to_one() {
        for delta in [5.0, 50.0, 1000.0] {
            for temp in [0.5, 1.0, 2.0] {
                let logits = [delta, 0.0];
                let (ld, gd) =
                    distill_kl_loss_and_grad(&[0., 0.], &logits, temp, KlDirection::ForwardKl)
                        .unwrap();
                let (ls, gs) =
                    sparse_topk_residual_kl_and_grad(&[0], &[0.5], &logits, temp).unwrap();
                assert!((ls - ld).abs() < 1e-10);
                assert!(gs.iter().zip(gd).all(|(s, d)| (s - d).abs() < 1e-12));
            }
        }
    }

    #[test]
    fn tail_gradient_survives_underflow_and_is_shift_invariant() {
        let logits = [1000.0, 0.0, 2.0, 1.0];
        let loss = |z: &[f32]| sparse_topk_residual_kl_and_grad(&[0], &[0.75], z, 1.0).unwrap();
        let (base, g) = loss(&logits);
        let (shifted, gs) = loss(&logits.map(|x| x + 10.0));
        assert_eq!(base, shifted);
        assert_eq!(g, gs);
        assert!(g.iter().sum::<f64>().abs() < 1e-12);
        for i in 0..logits.len() {
            let mut l = logits;
            let mut r = logits;
            l[i] -= 1.0 / 1024.0;
            r[i] += 1.0 / 1024.0;
            let fd = (loss(&r).0 - loss(&l).0) * 512.;
            assert!((fd - g[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn sparse_teacher_validation_and_full_vocabulary() {
        let loss = sparse_topk_residual_kl_and_grad;
        for prob in [f64::INFINITY, f64::NAN, -0.1, 1.2] {
            assert!(loss(&[0], &[prob], &[0., 0.], 1.).is_err());
        }
        assert!(loss(&[0], &[0.5], &[0., 0.], f64::NAN).is_err());
        assert!(loss(&[0], &[0.5], &[0., f32::INFINITY], 1.).is_err());
        assert!(loss(&[0, 1], &[0.7, 0.4], &[0., 0., 0.], 1.).is_err());
        assert!(loss(&[0, 1], &[0.3, 0.1], &[0., 0.], 1.).is_err());
        assert!(loss(&[0, 0], &[0.5, 0.5], &[0., 0.], 1.).is_err());
        let (l, g) = loss(&[0, 1], &[0.5, 0.5], &[0., 0.], 1.).unwrap();
        assert!(l.abs() < 1e-12 && g.iter().all(|x| x.abs() < 1e-12));
    }

    #[test]
    fn t_a4_03_pos() {
        let t_logits = [3.2_f32, -1.5, 2.4, 0.7, -0.8, 1.9, -2.1, 0.3, 1.1];
        let s_logits = [0.8_f32, 0.2, -0.4, 1.5, -0.3, 0.9, 0.1, -1.2, 0.6];
        let temp = 2.5_f64;

        // 1. Chunked vocab KL matches dense FP64 oracle across all 3 directions and odd chunk sizes!
        for dir in [
            KlDirection::ForwardKl,
            KlDirection::ReverseKl,
            KlDirection::JensenShannon,
        ] {
            let (ref_l, ref_g) = distill_kl_loss_and_grad(&t_logits, &s_logits, temp, dir).unwrap();
            for chunk_size in [1_usize, 2, 4, 9, 16] {
                let (ch_l, ch_g) =
                    chunked_vocab_kl_loss_and_grad(&t_logits, &s_logits, temp, chunk_size, dir)
                        .unwrap();
                assert!((ch_l - ref_l).abs() < 1e-11, "dir={dir:?} cs={chunk_size}");
                for (a, b) in ch_g.iter().zip(&ref_g) {
                    assert!((a - b).abs() < 1e-11);
                }
            }
        }

        // 2. Temperature^2 applied exactly once verified against oracle!
        let (ch_l, ch_g) =
            chunked_vocab_kl_loss_and_grad(&t_logits, &s_logits, temp, 3, KlDirection::ForwardKl)
                .unwrap();
        verify_single_temperature_scaling(ch_l, &ch_g, &t_logits, &s_logits, temp).unwrap();

        // 3. Single-tail sparse KL equals dense FP64 KL & gradient identically!
        let (_, pt) = log_softmax_temp(&t_logits, temp).unwrap();
        let top_ids: Vec<usize> = (0..t_logits.len() - 1).collect();
        let top_probs: Vec<f64> = top_ids.iter().map(|&i| pt[i]).collect();
        let (sp_l, sp_g) =
            sparse_topk_residual_kl_and_grad(&top_ids, &top_probs, &s_logits, temp).unwrap();
        assert!((sp_l - ch_l).abs() < 1e-10);
        for (a, b) in sp_g.iter().zip(&ch_g) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn t_a4_03_neg() {
        let t_logits = [2.5_f32, 0.3, -1.1, 0.8];
        let s_logits = [0.2_f32, 1.4, 0.1, -0.5];
        let temp = 2.0_f64;
        let (l, g) =
            chunked_vocab_kl_loss_and_grad(&t_logits, &s_logits, temp, 2, KlDirection::ForwardKl)
                .unwrap();

        // Double temperature scaling (multiplying loss by T^2 again or grad by T again) MUST be rejected!
        assert!(
            verify_single_temperature_scaling(l * temp * temp, &g, &t_logits, &s_logits, temp)
                .is_err()
        );
        let double_g: Vec<f64> = g.iter().map(|&v| v * temp).collect();
        assert!(
            verify_single_temperature_scaling(l, &double_g, &t_logits, &s_logits, temp).is_err()
        );

        // Zero chunk size or invalid temperature rejected
        assert!(
            chunked_vocab_kl_loss_and_grad(&t_logits, &s_logits, temp, 0, KlDirection::ForwardKl)
                .is_err()
        );
        assert!(
            chunked_vocab_kl_loss_and_grad(&t_logits, &s_logits, 0.0, 2, KlDirection::ForwardKl)
                .is_err()
        );
        // D14B: NaN observed loss or grad MUST be rejected by verify_single_temperature_scaling!
        assert!(
            verify_single_temperature_scaling(f64::NAN, &g, &t_logits, &s_logits, temp).is_err()
        );
        let mut nan_g = g.clone();
        nan_g[0] = f64::NAN;
        assert!(verify_single_temperature_scaling(l, &nan_g, &t_logits, &s_logits, temp).is_err());
    }

    #[test]
    fn d04_shifted_2pow53_and_2pow54_logits_preserve_half_probs_zero_kl_and_zero_grad() {
        let s54 = (1_u64 << 54) as f32;
        let s53 = (1_u64 << 53) as f32;
        for shift in [s53, s54] {
            let student = [shift, shift];
            let teacher = [0.0_f32, 0.0_f32];
            let (log_p, p) = log_softmax_temp(&student, 1.0).unwrap();
            assert!((p[0] - 0.5).abs() < 1e-14 && (p[1] - 0.5).abs() < 1e-14);
            assert!(((p[0] + p[1]) - 1.0).abs() < 1e-14);
            assert!((-log_p[0] - std::f64::consts::LN_2).abs() < 1e-14);

            for dir in [
                KlDirection::ForwardKl,
                KlDirection::ReverseKl,
                KlDirection::JensenShannon,
            ] {
                let (l_full, g_full) =
                    distill_kl_loss_and_grad(&teacher, &student, 1.0, dir).unwrap();
                let (l_chunk, g_chunk) =
                    chunked_vocab_kl_loss_and_grad(&teacher, &student, 1.0, 1, dir).unwrap();
                assert!(l_full.abs() < 1e-14 && l_chunk.abs() < 1e-14);
                assert!(g_full.iter().all(|g| g.abs() < 1e-14));
                assert!(g_chunk.iter().all(|g| g.abs() < 1e-14));
            }
        }
    }
}
