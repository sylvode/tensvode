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
    if v == 0 || v != student_logits.len() || !temperature.is_finite() || temperature <= 0.0 {
        return Err(CoreError::InvalidLayout(
            "invalid inputs to distill_kl_loss_and_grad",
        ));
    }
    let (log_pt, pt) = log_softmax_temp(teacher_logits, temperature);
    let (log_ps, ps) = log_softmax_temp(student_logits, temperature);
    let t2 = temperature * temperature;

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

/// Exact sparse Top-K + residual-tail-bucket KL divergence:
/// Given `topk_indices` and `topk_probs` ($\sum_{k} p_k \le 1$), treats all remaining $V - K$ tokens
/// as a single pooled tail event with teacher mass $p_{\text{tail}} = \max(0, 1 - \sum_k p_k)$ and student mass
/// $q_{\text{tail}} = \max(10^{-300}, 1 - \sum_k q_k)$ so probability conservation is 100% exact!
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
        || temperature <= 0.0
    {
        return Err(CoreError::InvalidLayout(
            "invalid inputs to sparse_topk_residual_kl_and_grad",
        ));
    }
    let (log_qs, qs) = log_softmax_temp(student_logits, temperature);
    let mut is_topk = vec![false; v];
    let mut p_top_sum = 0.0_f64;
    let mut q_top_sum = 0.0_f64;
    let mut kl = 0.0_f64;

    for (&idx, &pt) in topk_indices.iter().zip(topk_teacher_probs.iter()) {
        if idx >= v || is_topk[idx] || pt < 0.0 {
            return Err(CoreError::InvalidLayout(
                "duplicate or out-of-range topk index",
            ));
        }
        is_topk[idx] = true;
        p_top_sum += pt;
        q_top_sum += qs[idx];
        if pt > 0.0 {
            kl += pt * (pt.ln() - log_qs[idx]);
        }
    }

    let p_tail = (1.0 - p_top_sum).max(0.0);
    let q_tail = (1.0 - q_top_sum).max(1e-15);
    if p_tail > 0.0 {
        kl += p_tail * (p_tail / q_tail).ln();
    }

    // Exact gradient wrt student_logits:
    // For i in TopK: T * (q_i - p_i)
    // For i in Tail: T * q_i * (1 - p_tail / q_tail) = T * (q_i - p_tail * (q_i / q_tail))
    let mut grad = vec![0.0_f64; v];
    for i in 0..v {
        if !is_topk[i] {
            grad[i] = temperature * qs[i] * (1.0 - p_tail / q_tail);
        }
    }
    for (&idx, &pt) in topk_indices.iter().zip(topk_teacher_probs.iter()) {
        grad[idx] = temperature * (qs[idx] - pt);
    }

    Ok((kl * temperature * temperature, grad))
}

fn log_softmax_temp(logits: &[f32], temperature: f64) -> (Vec<f64>, Vec<f64>) {
    let inv_t = 1.0 / temperature;
    let max_l = logits
        .iter()
        .map(|&v| f64::from(v) * inv_t)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = logits
        .iter()
        .map(|&v| (f64::from(v) * inv_t - max_l).exp())
        .sum();
    let lse = max_l + sum_exp.ln();
    let log_p: Vec<f64> = logits.iter().map(|&v| f64::from(v) * inv_t - lse).collect();
    let p: Vec<f64> = log_p.iter().map(|&lp| lp.exp()).collect();
    (log_p, p)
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
}
