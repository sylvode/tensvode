//! `tensvode-distillation-online` — Co-resident in-process `TeacherPredictor` online distillation
//! driver running read-only `no_grad` teacher forwards and mixing KL + Hard-CE + Feature losses.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distillation_core::{
    DistillationConfig, LayerTapSpec, TeacherPrediction, TeacherPredictor,
};

#[must_use]
pub fn combine_distill_and_hard_loss(
    kl_loss: f64,
    hard_ce_loss: f64,
    cfg: &DistillationConfig,
) -> f64 {
    cfg.alpha_kl * kl_loss + cfg.alpha_hard_ce * hard_ce_loss
}

#[derive(Clone, Debug, PartialEq)]
pub struct OnlineDistillStepResult {
    pub total_loss: f64,
    pub kl_loss: f64,
    pub hard_ce_loss: f64,
    pub feature_mse_loss: f64,
    /// Combined analytical gradient w.r.t. flattened `[step_len, vocab_size]` student logits!
    pub d_student_logits: Vec<f64>,
}

/// Evaluates `&dyn TeacherPredictor` in read-only `no_grad` mode on `payload`, then computes the exact
/// combined online distillation objective + student logit gradients against `student_logits` and `hard_targets`!
pub fn run_online_distillation_step(
    teacher: &dyn TeacherPredictor,
    payload: &[u8],
    tap_spec: &LayerTapSpec,
    student_logits: &[f32],
    student_final_hidden: Option<&[f32]>,
    hard_targets: &[Option<usize>],
    cfg: &DistillationConfig,
) -> CoreResult<OnlineDistillStepResult> {
    cfg.validate()?;
    let TeacherPrediction {
        step_len,
        vocab_size,
        logits: teacher_logits,
        taps,
    } = teacher.predict_no_grad(payload, tap_spec)?;

    if step_len == 0
        || vocab_size == 0
        || teacher_logits.len() != step_len * vocab_size
        || student_logits.len() != step_len * vocab_size
        || hard_targets.len() != step_len
    {
        return Err(CoreError::InvalidLayout(
            "online distillation teacher/student logit or target shape mismatch",
        ));
    }

    let valid_positions = hard_targets.iter().filter(|t| t.is_some()).count();
    let inv_valid = if valid_positions > 0 {
        1.0 / (valid_positions as f64)
    } else {
        0.0
    };

    let t = cfg.temperature;
    let inv_t = 1.0 / t;
    let t2 = t * t;
    let mut kl_sum = 0.0_f64;
    let mut ce_sum = 0.0_f64;
    let mut d_student_logits = vec![0.0_f64; step_len * vocab_size];

    for (pos, tgt_opt) in hard_targets.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            continue;
        };
        if tgt >= vocab_size {
            return Err(CoreError::InvalidLayout("hard target exceeds vocab_size"));
        }
        let t_row = &teacher_logits[pos * vocab_size..(pos + 1) * vocab_size];
        let s_row = &student_logits[pos * vocab_size..(pos + 1) * vocab_size];

        let (log_pt, pt) = row_log_softmax(t_row, inv_t);
        let (log_ps_t, ps_t) = row_log_softmax(s_row, inv_t);
        let (log_ps_1, ps_1) = row_log_softmax(s_row, 1.0);

        for v in 0..vocab_size {
            if pt[v] > 0.0 {
                kl_sum += pt[v] * (log_pt[v] - log_ps_t[v]) * t2;
            }
            let g_kl = t * (ps_t[v] - pt[v]);
            let ind = if v == tgt { 1.0 } else { 0.0 };
            let g_ce = ps_1[v] - ind;
            d_student_logits[pos * vocab_size + v] =
                inv_valid * (cfg.alpha_kl * g_kl + cfg.alpha_hard_ce * g_ce);
        }
        ce_sum -= log_ps_1[tgt];
    }

    let kl_loss = kl_sum * inv_valid;
    let hard_ce_loss = ce_sum * inv_valid;
    let feature_mse_loss = match (taps.final_norm_hidden.as_deref(), student_final_hidden) {
        (Some(th), Some(sh)) if !th.is_empty() && th.len() == sh.len() => {
            th.iter()
                .zip(sh.iter())
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / (th.len() as f64)
        }
        _ => 0.0,
    };

    let total_loss = cfg.alpha_kl * kl_loss
        + cfg.alpha_hard_ce * hard_ce_loss
        + cfg.alpha_feature * feature_mse_loss;

    Ok(OnlineDistillStepResult {
        total_loss,
        kl_loss,
        hard_ce_loss,
        feature_mse_loss,
        d_student_logits,
    })
}

fn row_log_softmax(row: &[f32], inv_temp: f64) -> (Vec<f64>, Vec<f64>) {
    let max_v = row
        .iter()
        .map(|&x| f64::from(x) * inv_temp)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = row
        .iter()
        .map(|&x| (f64::from(x) * inv_temp - max_v).exp())
        .sum();
    let lse = max_v + sum_exp.ln();
    let lp: Vec<f64> = row.iter().map(|&x| f64::from(x) * inv_temp - lse).collect();
    let p: Vec<f64> = lp.iter().map(|&v| v.exp()).collect();
    (lp, p)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tensvode_distillation_core::HiddenTapBuffer;

    struct MockTeacher;
    impl TeacherPredictor for MockTeacher {
        fn teacher_arch_id(&self) -> &str {
            "mock-teacher-v1"
        }
        fn predict_no_grad(
            &self,
            _payload: &[u8],
            _tap_spec: &LayerTapSpec,
        ) -> CoreResult<TeacherPrediction> {
            Ok(TeacherPrediction {
                step_len: 2,
                vocab_size: 3,
                logits: vec![3.0, 0.5, -1.0, 0.1, 2.8, -0.5],
                taps: HiddenTapBuffer {
                    final_norm_hidden: Some(vec![0.5, -0.5, 0.25, 0.75]),
                    layer_activations: BTreeMap::new(),
                },
            })
        }
    }

    #[test]
    fn online_distillation_combines_teacher_kl_hard_ce_and_tap_feature_alignment() {
        let cfg = DistillationConfig {
            temperature: 2.0,
            alpha_kl: 0.6,
            alpha_hard_ce: 0.3,
            alpha_feature: 0.1,
        };
        let tap_spec = LayerTapSpec {
            capture_final_norm: true,
            capture_layers: vec![],
            max_capture_floats: 128,
        };
        let mut s_logits = vec![0.0_f32; 6];
        let s_hidden = vec![0.4_f32, -0.4, 0.2, 0.8];
        let targets = [Some(0_usize), Some(1_usize)];

        let step0 = run_online_distillation_step(
            &MockTeacher,
            b"ALERT",
            &tap_spec,
            &s_logits,
            Some(&s_hidden),
            &targets,
            &cfg,
        )
        .unwrap();

        for (s, &g) in s_logits.iter_mut().zip(step0.d_student_logits.iter()) {
            *s -= (0.5 * g) as f32;
        }
        let step1 = run_online_distillation_step(
            &MockTeacher,
            b"ALERT",
            &tap_spec,
            &s_logits,
            Some(&s_hidden),
            &targets,
            &cfg,
        )
        .unwrap();
        assert!(step1.total_loss < step0.total_loss);
    }
}
