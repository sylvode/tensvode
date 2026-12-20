//! `tensvode-distillation-online` — Co-resident in-process `TeacherPredictor` online distillation
//! driver with decoupled `hard_mask` / `teacher_mask` / `feature_mask`, per-objective global
//! valid denominators across ranks, and strict zero-denominator state preservation (`A4.03`).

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

/// Whether an objective channel is required for a batch or may be skipped when its global valid count is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectiveRequirement {
    Required,
    Optional,
}

/// Decoupled per-position masks and objective requirements for online distillation (`A4.03`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecoupledObjectiveMasks {
    /// Positions where teacher KD targets are valid (completely independent of `hard_mask`!).
    pub teacher_mask: Vec<bool>,
    /// Positions where hard CE labels are valid (`hard_targets[pos]` MUST be `Some` where true).
    pub hard_mask: Vec<bool>,
    /// Positions where intermediate feature alignment is valid.
    pub feature_mask: Vec<bool>,
    pub kl_requirement: ObjectiveRequirement,
    pub hard_ce_requirement: ObjectiveRequirement,
    pub feature_requirement: ObjectiveRequirement,
}

/// Valid sample/token counts contributed by peer data-parallel ranks for each objective.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankObjectiveCounts {
    pub teacher_valid: usize,
    pub hard_valid: usize,
    pub feature_valid: usize,
}

/// Detailed result of [`run_online_distillation_step_masked`] carrying per-objective global
/// denominators, skipped optional objectives, feature gradients, and zero-denominator flag.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskedOnlineDistillResult {
    pub base: OnlineDistillStepResult,
    pub d_student_hidden: Vec<f64>,
    pub global_teacher_count: usize,
    pub global_hard_count: usize,
    pub global_feature_count: usize,
    pub skipped_optional_objectives: Vec<&'static str>,
    /// True iff ALL active objective global denominators are 0 -> caller MUST make ZERO state mutations!
    pub zero_denominator_noop: bool,
}

/// Mutable optimizer/LR/scaler/step/param state snapshot used to verify zero-denominator immutability.
#[derive(Clone, Debug, PartialEq)]
pub struct DistillStepStateSnapshot {
    pub global_step: u64,
    pub optimizer_step: u64,
    pub lr: f64,
    pub loss_scale: f64,
    pub student_logits: Vec<f32>,
}

/// Evaluates `&dyn TeacherPredictor` in read-only `no_grad` mode on `payload`, then computes the exact
/// combined online distillation objective + student logit gradients with decoupled `hard_mask` and
/// `teacher_mask`: pure KD (all `hard_targets == None`) produces exact non-zero KL loss & gradients!
pub fn run_online_distillation_step(
    teacher: &dyn TeacherPredictor,
    payload: &[u8],
    tap_spec: &LayerTapSpec,
    student_logits: &[f32],
    student_final_hidden: Option<&[f32]>,
    hard_targets: &[Option<usize>],
    cfg: &DistillationConfig,
) -> CoreResult<OnlineDistillStepResult> {
    let step_len = hard_targets.len();
    let masks = DecoupledObjectiveMasks {
        teacher_mask: vec![cfg.alpha_kl > 0.0; step_len],
        hard_mask: hard_targets.iter().map(Option::is_some).collect(),
        feature_mask: vec![cfg.alpha_feature > 0.0; step_len],
        kl_requirement: if cfg.alpha_kl > 0.0 {
            ObjectiveRequirement::Required
        } else {
            ObjectiveRequirement::Optional
        },
        hard_ce_requirement: ObjectiveRequirement::Optional,
        feature_requirement: if cfg.alpha_feature > 0.0 {
            ObjectiveRequirement::Required
        } else {
            ObjectiveRequirement::Optional
        },
    };
    let res = run_online_distillation_step_masked(
        teacher,
        payload,
        tap_spec,
        student_logits,
        student_final_hidden,
        hard_targets,
        &masks,
        &[],
        cfg,
    )?;
    Ok(res.base)
}

/// Full decoupled-mask online distillation step with cross-rank global denominators:
/// - Computes `L_j = sum_j / global_count_j` independently for KL, Hard-CE, and Feature objectives.
/// - Skips `Optional` objectives whose global count is 0.
/// - Rejects the batch if any `Required` objective has global count 0 or missing target buffer.
/// - If ALL global denominators are 0, returns `zero_denominator_noop = true` with zero gradients!
#[allow(clippy::too_many_arguments)]
pub fn run_online_distillation_step_masked(
    teacher: &dyn TeacherPredictor,
    payload: &[u8],
    tap_spec: &LayerTapSpec,
    student_logits: &[f32],
    student_final_hidden: Option<&[f32]>,
    hard_targets: &[Option<usize>],
    masks: &DecoupledObjectiveMasks,
    peer_rank_counts: &[RankObjectiveCounts],
    cfg: &DistillationConfig,
) -> CoreResult<MaskedOnlineDistillResult> {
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
        || masks.teacher_mask.len() != step_len
        || masks.hard_mask.len() != step_len
        || masks.feature_mask.len() != step_len
    {
        return Err(CoreError::InvalidLayout(
            "online distillation teacher/student logit, target, or mask shape mismatch",
        ));
    }
    if teacher_logits.iter().any(|v| !v.is_finite())
        || student_logits.iter().any(|v| !v.is_finite())
    {
        return Err(CoreError::NumericalFault(
            "non-finite teacher or student logits in online distillation",
        ));
    }

    // Validate hard_mask consistency with hard_targets
    for pos in 0..step_len {
        if masks.hard_mask[pos] {
            let Some(tgt) = hard_targets[pos] else {
                return Err(CoreError::InvalidLayout(
                    "hard_mask is true at position with missing hard_target",
                ));
            };
            if tgt >= vocab_size {
                return Err(CoreError::InvalidLayout("hard target exceeds vocab_size"));
            }
        }
    }

    // Compute local and global valid counts per objective independently.
    let local_teacher = if cfg.alpha_kl > 0.0 {
        masks.teacher_mask.iter().filter(|&&m| m).count()
    } else {
        0
    };
    let local_hard = if cfg.alpha_hard_ce > 0.0 {
        masks.hard_mask.iter().filter(|&&m| m).count()
    } else {
        0
    };
    let local_feature = if cfg.alpha_feature > 0.0 {
        masks.feature_mask.iter().filter(|&&m| m).count()
    } else {
        0
    };

    let global_teacher_count = local_teacher
        + peer_rank_counts
            .iter()
            .map(|c| c.teacher_valid)
            .sum::<usize>();
    let global_hard_count =
        local_hard + peer_rank_counts.iter().map(|c| c.hard_valid).sum::<usize>();
    let global_feature_count = local_feature
        + peer_rank_counts
            .iter()
            .map(|c| c.feature_valid)
            .sum::<usize>();

    let mut skipped_optional = Vec::new();
    if cfg.alpha_kl > 0.0 && global_teacher_count == 0 {
        if masks.kl_requirement == ObjectiveRequirement::Required {
            return Err(CoreError::InvalidLayout(
                "required teacher KL objective has zero global valid count",
            ));
        }
        skipped_optional.push("kl");
    }
    if cfg.alpha_hard_ce > 0.0 && global_hard_count == 0 {
        if masks.hard_ce_requirement == ObjectiveRequirement::Required {
            return Err(CoreError::InvalidLayout(
                "required hard CE objective has zero global valid count",
            ));
        }
        skipped_optional.push("hard_ce");
    }
    if cfg.alpha_feature > 0.0 && global_feature_count == 0 {
        if masks.feature_requirement == ObjectiveRequirement::Required {
            return Err(CoreError::InvalidLayout(
                "required feature alignment objective has zero global valid count",
            ));
        }
        skipped_optional.push("feature");
    }

    // Validate hidden feature targets explicitly whenever feature objective is active!
    let feature_pair: Option<(&[f32], &[f32], usize)> =
        if cfg.alpha_feature > 0.0 && global_feature_count > 0 {
            match (taps.final_norm_hidden.as_deref(), student_final_hidden) {
                (Some(th), Some(sh))
                    if !th.is_empty() && th.len() == sh.len() && th.len() % step_len == 0 =>
                {
                    if th.iter().any(|v| !v.is_finite()) || sh.iter().any(|v| !v.is_finite()) {
                        return Err(CoreError::NumericalFault(
                            "non-finite hidden features in online distillation",
                        ));
                    }
                    Some((th, sh, th.len() / step_len))
                }
                _ => {
                    if masks.feature_requirement == ObjectiveRequirement::Required {
                        return Err(CoreError::InvalidLayout(
                            "missing or mismatched hidden feature targets for active feature loss",
                        ));
                    }
                    skipped_optional.push("feature_missing_buffer");
                    None
                }
            }
        } else {
            None
        };

    let any_active = (cfg.alpha_kl > 0.0 && global_teacher_count > 0)
        || (cfg.alpha_hard_ce > 0.0 && global_hard_count > 0)
        || feature_pair.is_some();

    let hidden_len = student_final_hidden.map_or(0, <[f32]>::len);
    if !any_active {
        return Ok(MaskedOnlineDistillResult {
            base: OnlineDistillStepResult {
                total_loss: 0.0,
                kl_loss: 0.0,
                hard_ce_loss: 0.0,
                feature_mse_loss: 0.0,
                d_student_logits: vec![0.0_f64; step_len * vocab_size],
            },
            d_student_hidden: vec![0.0_f64; hidden_len],
            global_teacher_count,
            global_hard_count,
            global_feature_count,
            skipped_optional_objectives: skipped_optional,
            zero_denominator_noop: true,
        });
    }

    let t = cfg.temperature;
    let inv_t = 1.0 / t;
    let t2 = t * t;
    let inv_kl = if global_teacher_count > 0 {
        1.0 / (global_teacher_count as f64)
    } else {
        0.0
    };
    let inv_hard = if global_hard_count > 0 {
        1.0 / (global_hard_count as f64)
    } else {
        0.0
    };

    let mut kl_sum = 0.0_f64;
    let mut ce_sum = 0.0_f64;
    let mut d_student_logits = vec![0.0_f64; step_len * vocab_size];

    for pos in 0..step_len {
        let do_kl = cfg.alpha_kl > 0.0 && masks.teacher_mask[pos] && global_teacher_count > 0;
        let do_hard = cfg.alpha_hard_ce > 0.0 && masks.hard_mask[pos] && global_hard_count > 0;
        if !do_kl && !do_hard {
            continue;
        }
        let s_row = &student_logits[pos * vocab_size..(pos + 1) * vocab_size];

        if do_kl {
            let t_row = &teacher_logits[pos * vocab_size..(pos + 1) * vocab_size];
            let (log_pt, pt) = row_log_softmax(t_row, inv_t);
            let (log_ps_t, ps_t) = row_log_softmax(s_row, inv_t);
            for v in 0..vocab_size {
                if pt[v] > 0.0 {
                    // Temperature^2 applied EXACTLY ONCE here; grad gets T once!
                    kl_sum += pt[v] * (log_pt[v] - log_ps_t[v]) * t2;
                }
                let g_kl = t * (ps_t[v] - pt[v]);
                d_student_logits[pos * vocab_size + v] += inv_kl * cfg.alpha_kl * g_kl;
            }
        }

        if do_hard {
            let Some(tgt) = hard_targets[pos] else {
                return Err(CoreError::InvalidLayout(
                    "hard_mask true without hard_target",
                ));
            };
            let (log_ps_1, ps_1) = row_log_softmax(s_row, 1.0);
            for v in 0..vocab_size {
                let ind = if v == tgt { 1.0 } else { 0.0 };
                let g_ce = ps_1[v] - ind;
                d_student_logits[pos * vocab_size + v] += inv_hard * cfg.alpha_hard_ce * g_ce;
            }
            ce_sum -= log_ps_1[tgt];
        }
    }

    let kl_loss = kl_sum * inv_kl;
    let hard_ce_loss = ce_sum * inv_hard;

    let mut d_student_hidden = vec![0.0_f64; hidden_len];
    let feature_mse_loss = if let Some((th, sh, dim)) = feature_pair {
        let denom = (global_feature_count * dim) as f64;
        let inv_f = 1.0 / denom;
        let mut sq_sum = 0.0_f64;
        for (pos, &active) in masks.feature_mask.iter().enumerate() {
            if !active {
                continue;
            }
            for c in 0..dim {
                let idx = pos * dim + c;
                let diff = f64::from(sh[idx]) - f64::from(th[idx]);
                sq_sum += diff * diff;
                d_student_hidden[idx] = cfg.alpha_feature * 2.0 * inv_f * diff;
            }
        }
        sq_sum * inv_f
    } else {
        0.0
    };

    let total_loss = cfg.alpha_kl * kl_loss
        + cfg.alpha_hard_ce * hard_ce_loss
        + cfg.alpha_feature * feature_mse_loss;

    Ok(MaskedOnlineDistillResult {
        base: OnlineDistillStepResult {
            total_loss,
            kl_loss,
            hard_ce_loss,
            feature_mse_loss,
            d_student_logits,
        },
        d_student_hidden,
        global_teacher_count,
        global_hard_count,
        global_feature_count,
        skipped_optional_objectives: skipped_optional,
        zero_denominator_noop: false,
    })
}

/// Applies one student update step ONLY when `result.zero_denominator_noop == false`.
/// When all denominators are 0, makes ZERO mutations to optimizer step, LR, scaler, global step, or params!
pub fn apply_masked_distill_step_or_noop(
    result: &MaskedOnlineDistillResult,
    state: &mut DistillStepStateSnapshot,
    next_lr: f64,
) -> CoreResult<bool> {
    if result.zero_denominator_noop {
        return Ok(false);
    }
    if state.student_logits.len() != result.base.d_student_logits.len() {
        return Err(CoreError::InvalidLayout(
            "state student_logits length mismatch",
        ));
    }
    for (w, &g) in state
        .student_logits
        .iter_mut()
        .zip(&result.base.d_student_logits)
    {
        *w -= (state.lr * g) as f32;
    }
    state.global_step += 1;
    state.optimizer_step += 1;
    state.lr = next_lr;
    Ok(true)
}

/// Rejects any state mutation that occurred during a `zero_denominator_noop` step!
pub fn verify_zero_denom_no_mutation(
    result: &MaskedOnlineDistillResult,
    before: &DistillStepStateSnapshot,
    after: &DistillStepStateSnapshot,
) -> CoreResult<()> {
    if result.zero_denominator_noop && before != after {
        return Err(CoreError::NumericalFault(
            "zero-denominator step illegally mutated optimizer, LR, step, scaler, or params",
        ));
    }
    Ok(())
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
    let log_sum_shifted = sum_exp.ln();
    let lp: Vec<f64> = row
        .iter()
        .map(|&x| (f64::from(x) * inv_temp - max_v) - log_sum_shifted)
        .collect();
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

    #[test]
    fn t_a4_03_pos() {
        let tap_spec = LayerTapSpec {
            capture_final_norm: false,
            capture_layers: vec![],
            max_capture_floats: 64,
        };
        // 1. Pure KD with NO hard labels (`hard_targets = [None, None]`) MUST produce exact
        //    non-zero KL loss and non-zero gradients matching central finite differences!
        let pure_kd_cfg = DistillationConfig {
            temperature: 2.0,
            alpha_kl: 1.0,
            alpha_hard_ce: 0.0,
            alpha_feature: 0.0,
        };
        let s_logits = vec![0.2_f32, -0.4, 0.7, -0.1, 0.5, 0.3];
        let res = run_online_distillation_step(
            &MockTeacher,
            b"PURE_KD",
            &tap_spec,
            &s_logits,
            None,
            &[None, None],
            &pure_kd_cfg,
        )
        .unwrap();
        assert!(res.kl_loss > 0.1, "pure KD loss must be non-zero");
        assert_eq!(res.hard_ce_loss, 0.0);
        assert!(res.d_student_logits.iter().any(|&g| g.abs() > 1e-3));

        // Central FD verification of pure KD gradient (proves T^2 applied exactly once!)
        let eps = 1e-4_f32;
        for i in 0..s_logits.len() {
            let (mut sp, mut sm) = (s_logits.clone(), s_logits.clone());
            sp[i] += eps;
            sm[i] -= eps;
            let lp = run_online_distillation_step(
                &MockTeacher,
                b"PURE_KD",
                &tap_spec,
                &sp,
                None,
                &[None, None],
                &pure_kd_cfg,
            )
            .unwrap()
            .total_loss;
            let lm = run_online_distillation_step(
                &MockTeacher,
                b"PURE_KD",
                &tap_spec,
                &sm,
                None,
                &[None, None],
                &pure_kd_cfg,
            )
            .unwrap()
            .total_loss;
            let fd = (lp - lm) / (2.0 * f64::from(eps));
            assert!((res.d_student_logits[i] - fd).abs() < 1e-3, "idx={i}");
        }

        // 2. Decoupled masks + cross-rank global valid counts + optional objective skip!
        let mixed_cfg = DistillationConfig {
            temperature: 2.0,
            alpha_kl: 0.7,
            alpha_hard_ce: 0.3,
            alpha_feature: 0.0,
        };
        let masks = DecoupledObjectiveMasks {
            teacher_mask: vec![true, true],
            hard_mask: vec![false, false], // optional hard CE skipped cleanly!
            feature_mask: vec![false, false],
            kl_requirement: ObjectiveRequirement::Required,
            hard_ce_requirement: ObjectiveRequirement::Optional,
            feature_requirement: ObjectiveRequirement::Optional,
        };
        let peer_counts = [RankObjectiveCounts {
            teacher_valid: 2, // global_teacher_count = 2 + 2 = 4!
            hard_valid: 0,
            feature_valid: 0,
        }];
        let masked_res = run_online_distillation_step_masked(
            &MockTeacher,
            b"MIX",
            &tap_spec,
            &s_logits,
            None,
            &[None, None],
            &masks,
            &peer_counts,
            &mixed_cfg,
        )
        .unwrap();
        assert_eq!(masked_res.global_teacher_count, 4);
        assert_eq!(masked_res.global_hard_count, 0);
        assert!(masked_res.skipped_optional_objectives.contains(&"hard_ce"));
        assert!(!masked_res.zero_denominator_noop);
        // Because global_teacher_count = 4 (2x local=2), local contribution is half of single-rank KL!
        assert!((masked_res.base.kl_loss - 0.5 * res.kl_loss).abs() < 1e-10);
    }

    #[test]
    fn t_a4_03_neg() {
        let tap_spec = LayerTapSpec {
            capture_final_norm: true,
            capture_layers: vec![],
            max_capture_floats: 64,
        };
        let s_logits = vec![0.1_f32; 6];
        let cfg = DistillationConfig {
            temperature: 2.0,
            alpha_kl: 0.5,
            alpha_hard_ce: 0.5,
            alpha_feature: 0.0,
        };

        // 1. Missing required objective target (global_hard_count == 0 when Required) MUST be rejected!
        let req_missing = DecoupledObjectiveMasks {
            teacher_mask: vec![true, true],
            hard_mask: vec![false, false],
            feature_mask: vec![false, false],
            kl_requirement: ObjectiveRequirement::Required,
            hard_ce_requirement: ObjectiveRequirement::Required,
            feature_requirement: ObjectiveRequirement::Optional,
        };
        assert!(
            run_online_distillation_step_masked(
                &MockTeacher,
                b"REQ",
                &tap_spec,
                &s_logits,
                None,
                &[None, None],
                &req_missing,
                &[],
                &cfg,
            )
            .is_err()
        );

        // 2. Missing hidden feature buffer when alpha_feature > 0.0 & Required MUST be rejected (not silent 0)!
        let feat_cfg = DistillationConfig {
            temperature: 2.0,
            alpha_kl: 0.5,
            alpha_hard_ce: 0.0,
            alpha_feature: 0.5,
        };
        assert!(
            run_online_distillation_step(
                &MockTeacher,
                b"FEAT",
                &tap_spec,
                &s_logits,
                None, // missing student hidden!
                &[None, None],
                &feat_cfg,
            )
            .is_err()
        );

        // 3. All denominators == 0 -> zero_denominator_noop == true, ZERO state mutations,
        //    and verify_zero_denom_no_mutation rejects any illegal mutation!
        let all_zero_masks = DecoupledObjectiveMasks {
            teacher_mask: vec![false, false],
            hard_mask: vec![false, false],
            feature_mask: vec![false, false],
            kl_requirement: ObjectiveRequirement::Optional,
            hard_ce_requirement: ObjectiveRequirement::Optional,
            feature_requirement: ObjectiveRequirement::Optional,
        };
        let noop_res = run_online_distillation_step_masked(
            &MockTeacher,
            b"EMPTY",
            &tap_spec,
            &s_logits,
            None,
            &[None, None],
            &all_zero_masks,
            &[],
            &cfg,
        )
        .unwrap();
        assert!(noop_res.zero_denominator_noop);
        assert!(noop_res.base.d_student_logits.iter().all(|&g| g == 0.0));

        let before = DistillStepStateSnapshot {
            global_step: 10,
            optimizer_step: 10,
            lr: 1e-3,
            loss_scale: 65_536.0,
            student_logits: s_logits.clone(),
        };
        let mut after = before.clone();
        let mutated = apply_masked_distill_step_or_noop(&noop_res, &mut after, 9e-4).unwrap();
        assert!(!mutated);
        verify_zero_denom_no_mutation(&noop_res, &before, &after).unwrap();

        // Simulate illegal mutation on a zero-denom step -> rejected!
        let mut bad_after = before.clone();
        bad_after.global_step += 1;
        assert!(verify_zero_denom_no_mutation(&noop_res, &before, &bad_after).is_err());
    }
}
