//! Executed step counters, genuine algorithmic/structural ablation arms (`M0..M6`),
//! multi-seed ablation runner (`TV-09`), and full resumable training checkpoint I/O (`TV-21`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use tensvode_core_config::{DocValue, parse_json_doc};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distributed_core::SingleProcessComm;
use tensvode_model_ir::{EntryMode, sha256_hex};
use tensvode_trainer_checkpoint::CheckpointTopology;
use tensvode_trainer_eval::{
    AblationArm, AblationArmRecord, BudgetComparisonView, DataExposureSpec, InitProvenance,
    ModularAblationEvaluator,
};
use tensvode_trainer_loop::modular_loop::{
    ActiveSubnetConfig, ModularStage, ModularStepGradients, ModularSupernetTrainer,
};
use tensvode_trainer_loop::recovery_loop::{
    softmax_probs_f64, try_real_softmax_kl, weights_sha256_hex,
};

use crate::modular_ablation::{
    ModularCalibrationBatches, VerifiedHandoffBundle, init_trainer_from_handoff,
};
use crate::recover_cli::doc_as_u64;
use crate::recover_model_io::write_bytes_atomic;
use crate::rsi_json::write_escaped_str;

pub const TVMODW01_ARTIFACT_PURPOSE: &str = "inference_or_warm_start_only";
pub const RESUME_CKPT_ARTIFACT_PURPOSE: &str = "full_resumable_training_checkpoint";
pub const EVAL_TIER_COMPACT_SUPERNET: &str = "compact_supernet_validation";
pub const EVAL_TIER_FULL_MODEL: &str = "full_model_eval";

/// Counts exact floating-point operations executed in ONE modular training step from actual
/// executed sample count, active subnets, updated parameter elements, frozen-teacher KD passes,
/// structural low-rank bridge projections, and budget-router regularization (`TV-09`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn count_modular_step_flops(
    samples_executed: usize,
    dim: usize,
    num_experts: usize,
    subnets: &[ActiveSubnetConfig],
    updated_param_elems: usize,
    has_frozen_teacher_kd: bool,
    bridge_rank: Option<usize>,
    has_budget_router: bool,
) -> u64 {
    let s = samples_executed as u64;
    let d = dim as u64;
    let e_tot = num_experts as u64;
    let teacher_fwd_per_sample = d.saturating_mul(3 + 2 * e_tot) + 3 * e_tot;
    let mut subnets_per_sample = 0_u64;
    for sub in subnets {
        let k_e = sub.expert_ids.len() as u64;
        let fwd = d.saturating_mul(3 + 2 * k_e) + 3 * k_e;
        let mse = 3 * d;
        let bwd = d.saturating_mul(6 + 5 * k_e) + 4 * k_e;
        subnets_per_sample = subnets_per_sample.saturating_add(fwd + mse + bwd);
    }
    let kd_per_sample = if has_frozen_teacher_kd {
        let frozen_fwd = d.saturating_mul(3 + 2 * e_tot) + 3 * e_tot;
        let mut kd_sub = 0_u64;
        for sub in subnets {
            let k_e = sub.expert_ids.len() as u64;
            let kl_ops = 12 * d;
            let bwd = d.saturating_mul(5 + 4 * k_e) + 4 * k_e;
            kd_sub = kd_sub.saturating_add(kl_ops + bwd);
        }
        frozen_fwd.saturating_add(kd_sub)
    } else {
        0
    };
    let bridge_per_sample = if let Some(rank) = bridge_rank {
        let r = rank as u64;
        let sub_cnt = subnets.len() as u64;
        sub_cnt.saturating_mul(4 * d * r + 4 * d)
    } else {
        0
    };
    let router_reg_per_sample = if has_budget_router { 8 * e_tot } else { 0 };
    let opt_flops = (updated_param_elems as u64).saturating_mul(12);
    s.saturating_mul(
        teacher_fwd_per_sample
            + subnets_per_sample
            + kd_per_sample
            + bridge_per_sample
            + router_reg_per_sample,
    )
    .saturating_add(opt_flops)
}

/// Counts exact token-elements executed in ONE modular training step from actual executed samples.
#[must_use]
pub fn count_modular_step_tokens(samples_executed: usize, dim: usize) -> u64 {
    (samples_executed as u64).saturating_mul((dim as u64).max(1))
}

/// Computes canonical SHA-256 digest of a frozen [`ModularCalibrationBatches`] split (`TV-09`).
#[must_use]
pub fn calibration_batches_digest(batches: &ModularCalibrationBatches) -> String {
    let mut buf = Vec::new();
    let push_split = |dst: &mut Vec<u8>, tag: &[u8], list: &[(Vec<f32>, Vec<f32>)]| {
        dst.extend_from_slice(tag);
        dst.extend_from_slice(&(list.len() as u32).to_le_bytes());
        for (x, y) in list {
            dst.extend_from_slice(&(x.len() as u32).to_le_bytes());
            for &v in x {
                dst.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            dst.extend_from_slice(&(y.len() as u32).to_le_bytes());
            for &v in y {
                dst.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    };
    push_split(&mut buf, b"TR:", &batches.train_samples);
    push_split(&mut buf, b"EV:", &batches.eval_samples);
    push_split(&mut buf, b"PR:", &batches.protected_samples);
    sha256_hex(&buf)
}

/// Per-seed measured outcome inside one independent ablation arm (`TV-09`).
#[derive(Clone, Debug)]
pub struct MeasuredArmSeedRun {
    pub seed: u64,
    pub steps_executed: usize,
    pub actual_tokens_consumed: u64,
    pub actual_compute_flops: u64,
    pub full_loss: f64,
    pub subnet_loss: f64,
    pub unseen_loss: f64,
    pub protected_loss: f64,
    pub kd_kl_loss: Option<f64>,
    pub structural_bridge_grad_l2: Option<f64>,
    pub router_budget_penalty: Option<f64>,
    pub weights_sha256: String,
}

/// Measured outcome of ONE independent multi-seed ablation arm run (`TV-09`).
#[derive(Clone, Debug)]
pub struct MeasuredAblationArm {
    pub arm: AblationArm,
    pub status: String, // "measured" | "missing" | "missing_prerequisites" | "not_measured_budget_exhausted"
    pub seed_count: usize,
    pub seed_runs: Vec<MeasuredArmSeedRun>,
    pub uses_frozen_teacher_kd: bool,
    pub structural_bridge_rank: Option<usize>,
    pub budget_router_enabled: bool,
    pub full_loss: Option<f64>,
    pub subnet_loss: Option<f64>,
    pub unseen_loss: Option<f64>,
    pub protected_loss: Option<f64>,
    pub kd_kl_loss: Option<f64>,
    pub actual_tokens_consumed: u64,
    pub actual_compute_flops: u64,
    pub steps_executed: usize,
    pub elapsed_ms: f64,
    pub weight_bytes: u64,
    pub weights_sha256: Option<String>,
    pub record: Option<AblationArmRecord>,
}

/// Result of running the independent multi-seed modular ablation suite (`TV-09`).
#[derive(Clone, Debug)]
pub struct IndependentAblationOutcome {
    pub ablation_seeds: Vec<u64>,
    pub eval_split_digest: String,
    pub arms: Vec<MeasuredAblationArm>,
    pub ranking_status: String, // "ranked" | "refused_incomplete_arms"
    pub matched_compute_view_status: String,
    pub best_ablation_arm: Option<AblationArm>,
    pub verdicts_count: usize,
}

pub fn parse_ablation_arm_name(raw: &str) -> CoreResult<AblationArm> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "m0" | "m0_post_hoc_prune" | "m0posthocprune" => Ok(AblationArm::M0PostHocPrune),
        "m1" | "m1_random_grouping" | "m1randomgrouping" => Ok(AblationArm::M1RandomGrouping),
        "m2" | "m2_a_evidence_grouping" | "m2aevidencegrouping" => {
            Ok(AblationArm::M2AEvidenceGrouping)
        }
        "m3" | "m3_subnet_sampling" | "m3subnetsampling" => Ok(AblationArm::M3SubnetSampling),
        "m4" | "m4_frozen_teacher_kd" | "m4frozenteacherkd" => Ok(AblationArm::M4FrozenTeacherKd),
        "m5a" | "m5a_bridge" | "m5abridge" => Ok(AblationArm::M5aBridge),
        "m5b" | "m5b_budget_router" | "m5bbudgetrouter" => Ok(AblationArm::M5bBudgetRouter),
        "m6" | "m6_combined" | "m6combined" => Ok(AblationArm::M6Combined),
        "dense" | "dense_reference" | "densereference" => Ok(AblationArm::DenseReference),
        _ => Err(CoreError::Config(
            "unknown ablation arm name in modular recipe",
        )),
    }
}

fn eval_batch_mse(
    trainer: &ModularSupernetTrainer,
    active_experts: &[usize],
    samples: &[(Vec<f32>, Vec<f32>)],
) -> CoreResult<f64> {
    let mut sum = 0.0_f64;
    for (x, y) in samples {
        let pred = trainer.eval_subnet_output(active_experts, x)?;
        let mse: f64 = pred
            .iter()
            .zip(y.iter())
            .map(|(&p, &t)| {
                let d = f64::from(p) - f64::from(t);
                d * d
            })
            .sum::<f64>()
            / (pred.len().max(1) as f64);
        sum += mse;
    }
    Ok(sum / (samples.len().max(1) as f64))
}

fn add_grad_into(map: &mut BTreeMap<ParamId, Vec<f32>>, pid: ParamId, delta: &[f32]) {
    let entry = map.entry(pid).or_insert_with(|| vec![0.0_f32; delta.len()]);
    for (dst, &v) in entry.iter_mut().zip(delta.iter()) {
        *dst += v;
    }
}

fn softmax_over_subset_f64(router_logits: &[f32], expert_ids: &[usize]) -> CoreResult<Vec<f64>> {
    let mut max_z = f64::NEG_INFINITY;
    for &e in expert_ids {
        let z = *router_logits
            .get(e)
            .ok_or(CoreError::InvalidLayout("router expert_id out of bounds"))?;
        max_z = max_z.max(f64::from(z));
    }
    let exps: Vec<f64> = expert_ids
        .iter()
        .map(|&e| (f64::from(router_logits[e]) - max_z).exp())
        .collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-18);
    Ok(exps.into_iter().map(|v| v / sum).collect())
}

/// Accumulates genuine frozen-teacher forward softmax-KL distillation gradients
/// (`KL(P_teacher || P_student)`) onto `sg.raw_grads` for `M4FrozenTeacherKd`, `M5aBridge`,
/// `M5bBudgetRouter`, and `M6Combined` (`TV-09`). Returns mean batch KL divergence.
fn accumulate_frozen_teacher_kd_grads(
    student: &ModularSupernetTrainer,
    frozen_teacher: &ModularSupernetTrainer,
    train_refs: &[(&[f32], &[f32])],
    arm_subnets: &[ActiveSubnetConfig],
    full_experts: &[usize],
    sg: &mut ModularStepGradients,
) -> CoreResult<f64> {
    let dim = student.params.get(&ParamId(0)).map_or(0, Vec::len);
    let kd_temp = 1.0_f32;
    let kd_alpha = 0.50_f64;
    let inv_batch = 1.0_f64 / (train_refs.len().max(1) as f64);
    let mut kl_total = 0.0_f64;
    let mut kl_terms = 0_usize;

    let router = student
        .params
        .get(&ParamId(1))
        .ok_or(CoreError::InvalidLayout("missing student router"))?;

    for &(x, _) in train_refs {
        let t_logits = frozen_teacher.eval_subnet_output(full_experts, x)?;
        let p_t = softmax_probs_f64(&t_logits, kd_temp)?;
        for sub in arm_subnets {
            let s_logits = student.eval_subnet_output(&sub.expert_ids, x)?;
            let kl = try_real_softmax_kl(&t_logits, &s_logits, kd_temp)?;
            kl_total += kl;
            kl_terms += 1;

            let p_s = softmax_probs_f64(&s_logits, kd_temp)?;
            let coeff = kd_alpha * sub.loss_weight * inv_batch / f64::from(kd_temp);
            let d_z: Vec<f32> = p_s
                .iter()
                .zip(&p_t)
                .map(|(&ps, &pt)| (coeff * (ps - pt)) as f32)
                .collect();

            let g_stem: Vec<f32> = d_z.iter().zip(x).map(|(&g, &xi)| g * xi).collect();
            let g_bridge: Vec<f32> = g_stem.iter().map(|&v| 0.5 * v).collect();
            sg.local_hit_params.insert(ParamId(0));
            sg.local_hit_params.insert(ParamId(2));
            add_grad_into(&mut sg.raw_grads, ParamId(0), &g_stem);
            add_grad_into(&mut sg.raw_grads, ParamId(2), &g_bridge);

            let rw = softmax_over_subset_f64(router, &sub.expert_ids)?;
            sg.local_hit_params.insert(ParamId(1));
            let mut upstream = Vec::with_capacity(sub.expert_ids.len());
            for (&eid, &w) in sub.expert_ids.iter().zip(&rw) {
                let ep = ParamId(10 + eid as u32);
                sg.local_hit_params.insert(ep);
                let ep_w = student
                    .params
                    .get(&ep)
                    .ok_or(CoreError::InvalidLayout("missing expert param"))?;
                let mut d_exp = vec![0.0_f32; dim];
                let mut g_i = 0.0_f64;
                for i in 0..dim {
                    d_exp[i] = (w as f32) * d_z[i] * x[i];
                    g_i += f64::from(d_z[i]) * f64::from(ep_w[i]) * f64::from(x[i]);
                }
                add_grad_into(&mut sg.raw_grads, ep, &d_exp);
                upstream.push(g_i);
            }
            let dot: f64 = rw.iter().zip(&upstream).map(|(&w, &g)| w * g).sum();
            let mut d_router = vec![0.0_f32; student.num_experts];
            for ((&eid, &w), &g_i) in sub.expert_ids.iter().zip(&rw).zip(&upstream) {
                d_router[eid] += (w * (g_i - dot)) as f32;
            }
            add_grad_into(&mut sg.raw_grads, ParamId(1), &d_router);
        }
    }
    Ok(kl_total / (kl_terms.max(1) as f64))
}

/// Deterministic orthonormal low-rank residual bridge subspace (`rank x dim`) for `M5aBridge`/`M6Combined`.
fn build_low_rank_bridge_basis(dim: usize, rank: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(rank);
    let mut st = seed ^ 0x4D35_4142_5249_4447_u64;
    for r in 0..rank {
        let mut v = Vec::with_capacity(dim);
        for d in 0..dim {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 40) as f64) / f64::from(1_u32 << 24);
            let base = if d == (r % dim) { 1.0 } else { 0.0 };
            v.push(base * 0.5 + (u * 2.0 - 1.0) * 0.5);
        }
        // Modified Gram-Schmidt orthogonalization.
        for prev in &basis {
            let dot: f64 = v.iter().zip(prev).map(|(a, b)| a * b).sum();
            for (vi, &pi) in v.iter_mut().zip(prev) {
                *vi -= dot * pi;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for vi in &mut v {
            *vi /= norm;
        }
        basis.push(v);
    }
    basis
        .into_iter()
        .map(|row| row.into_iter().map(|x| x as f32).collect())
        .collect()
}

/// Accumulates structural low-rank cross-subnet residual bridge gradients directly onto `ParamId(2)`
/// (`Bridge`), decoupling `Bridge` structurally from `0.5 * g_stem` for `M5aBridge` & `M6Combined`.
fn accumulate_structural_bridge_grads(
    student: &ModularSupernetTrainer,
    train_refs: &[(&[f32], &[f32])],
    arm_subnets: &[ActiveSubnetConfig],
    full_experts: &[usize],
    basis: &[Vec<f32>],
    sg: &mut ModularStepGradients,
) -> CoreResult<f64> {
    let dim = student.params.get(&ParamId(0)).map_or(0, Vec::len);
    let inv_batch = 1.0_f64 / (train_refs.len().max(1) as f64);
    let bridge_lambda = 0.65_f64;
    let mut g_bridge_struct = vec![0.0_f32; dim];

    for &(x, _) in train_refs {
        let z_full = student.eval_subnet_output(full_experts, x)?;
        for sub in arm_subnets {
            if sub.expert_ids.len() >= student.num_experts {
                continue;
            }
            let z_sub = student.eval_subnet_output(&sub.expert_ids, x)?;
            let res: Vec<f64> = z_sub
                .iter()
                .zip(&z_full)
                .map(|(&s, &f)| f64::from(s) - f64::from(f))
                .collect();
            let mut proj = vec![0.0_f64; dim];
            for row in basis {
                let h: f64 = row.iter().zip(&res).map(|(&u, &r)| f64::from(u) * r).sum();
                for (dst, &u) in proj.iter_mut().zip(row) {
                    *dst += h * f64::from(u);
                }
            }
            let scale = bridge_lambda * sub.loss_weight * inv_batch;
            for i in 0..dim {
                g_bridge_struct[i] += (scale * proj[i] * f64::from(x[i])) as f32;
            }
        }
    }
    let l2 = g_bridge_struct
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    sg.local_hit_params.insert(ParamId(2));
    add_grad_into(&mut sg.raw_grads, ParamId(2), &g_bridge_struct);
    Ok(l2)
}

/// Accumulates budget-aware dynamic router regularization gradients directly onto `ParamId(1)`
/// (`Router`) via the exact Softmax Jacobian for `M5bBudgetRouter` & `M6Combined` (`TV-09`).
fn accumulate_budget_router_grads(
    student: &ModularSupernetTrainer,
    full_experts: &[usize],
    sg: &mut ModularStepGradients,
) -> CoreResult<f64> {
    let router = student
        .params
        .get(&ParamId(1))
        .ok_or(CoreError::InvalidLayout("missing router param"))?;
    let probs = softmax_over_subset_f64(router, full_experts)?;
    let n = student.num_experts;
    // Budget-aware target distribution preferring lower-cost experts while preventing collapse.
    let raw_weights: Vec<f64> = (0..n).map(|e| 1.0 / (1.0 + 0.35 * (e as f64))).collect();
    let w_sum: f64 = raw_weights.iter().sum::<f64>().max(1e-12);
    let target: Vec<f64> = raw_weights.into_iter().map(|w| w / w_sum).collect();

    let lambda_budget = 0.45_f64;
    let mut penalty = 0.0_f64;
    let mut d_p = Vec::with_capacity(n);
    for e in 0..n {
        let diff = probs[e] - target[e];
        penalty += lambda_budget * diff * diff;
        d_p.push(2.0 * lambda_budget * diff);
    }
    let dot: f64 = probs.iter().zip(&d_p).map(|(&p, &g)| p * g).sum();
    let mut d_router = vec![0.0_f32; n];
    for e in 0..n {
        d_router[e] = (probs[e] * (d_p[e] - dot)) as f32;
    }
    sg.local_hit_params.insert(ParamId(1));
    add_grad_into(&mut sg.raw_grads, ParamId(1), &d_router);
    Ok(penalty)
}

/// Runs EACH configured ablation arm (`M0..M6`) independently across `ablation_seeds` (`>= 2` seeds)
/// on the exact same frozen `batches` split, counting ACTUAL executed tokens and FLOPs directly
/// inside the step loop (`TV-09`).
#[allow(clippy::too_many_arguments)]
pub fn run_independent_ablation_suite(
    handoff: &VerifiedHandoffBundle,
    supernet_sha256: &str,
    num_experts: usize,
    dim: usize,
    ablation_seeds: &[u64],
    topo: CheckpointTopology,
    batches: &ModularCalibrationBatches,
    active_subnets: &[ActiveSubnetConfig],
    unseen_local_ids: &[usize],
    steps_adapt: usize,
    steps_joint: usize,
    budget_unique_tokens: u64,
    budget_total_flops: u64,
    configured_arms: &[AblationArm],
    missing_arms: &BTreeSet<AblationArm>,
) -> CoreResult<IndependentAblationOutcome> {
    if configured_arms.is_empty() {
        return Err(CoreError::Config(
            "ablation suite requires >= 1 configured arm",
        ));
    }
    if ablation_seeds.len() < 2 {
        return Err(CoreError::Config(
            "ablation suite requires >= 2 distinct ablation_seeds per arm (TV-09)",
        ));
    }
    let mut unique_seeds = BTreeSet::new();
    for &sd in ablation_seeds {
        if !unique_seeds.insert(sd) {
            return Err(CoreError::Config(
                "duplicate seed in modular ablation_seeds",
            ));
        }
    }

    let eval_split_digest = calibration_batches_digest(batches);
    let init_prov = match handoff.manifest.entry_mode {
        EntryMode::WarmStart => InitProvenance::WarmStart {
            parent_digest: handoff.manifest.parent_digest.clone(),
        },
        EntryMode::NativeInit => InitProvenance::NativeInit {
            init_seed: ablation_seeds[0],
        },
    };
    let full_experts: Vec<usize> = (0..num_experts).collect();
    let comm = SingleProcessComm;
    let train_refs: Vec<(&[f32], &[f32])> = batches
        .train_samples
        .iter()
        .map(|(x, y)| (x.as_slice(), y.as_slice()))
        .collect();
    let step_tokens = count_modular_step_tokens(train_refs.len(), dim);
    let bridge_rank_default = (dim / 2).clamp(2, 8);

    let mut measured_list = Vec::with_capacity(configured_arms.len());
    let mut completed_arms: BTreeSet<AblationArm> = BTreeSet::new();
    let mut any_incomplete = false;

    for (arm_idx, &arm) in configured_arms.iter().enumerate() {
        let uses_frozen_teacher_kd = matches!(
            arm,
            AblationArm::M4FrozenTeacherKd
                | AblationArm::M5aBridge
                | AblationArm::M5bBudgetRouter
                | AblationArm::M6Combined
        );
        let structural_bridge_rank =
            if matches!(arm, AblationArm::M5aBridge | AblationArm::M6Combined) {
                Some(bridge_rank_default)
            } else {
                None
            };
        let budget_router_enabled =
            matches!(arm, AblationArm::M5bBudgetRouter | AblationArm::M6Combined);

        if missing_arms.contains(&arm) {
            any_incomplete = true;
            measured_list.push(MeasuredAblationArm {
                arm,
                status: "missing".to_string(),
                seed_count: 0,
                seed_runs: Vec::new(),
                uses_frozen_teacher_kd,
                structural_bridge_rank,
                budget_router_enabled,
                full_loss: None,
                subnet_loss: None,
                unseen_loss: None,
                protected_loss: None,
                kd_kl_loss: None,
                actual_tokens_consumed: 0,
                actual_compute_flops: 0,
                steps_executed: 0,
                elapsed_ms: 0.0,
                weight_bytes: 0,
                weights_sha256: None,
                record: None,
            });
            continue;
        }
        if arm == AblationArm::M6Combined
            && (!completed_arms.contains(&AblationArm::M5aBridge)
                || !completed_arms.contains(&AblationArm::M5bBudgetRouter))
        {
            any_incomplete = true;
            measured_list.push(MeasuredAblationArm {
                arm,
                status: "missing_prerequisites".to_string(),
                seed_count: 0,
                seed_runs: Vec::new(),
                uses_frozen_teacher_kd,
                structural_bridge_rank,
                budget_router_enabled,
                full_loss: None,
                subnet_loss: None,
                unseen_loss: None,
                protected_loss: None,
                kd_kl_loss: None,
                actual_tokens_consumed: 0,
                actual_compute_flops: 0,
                steps_executed: 0,
                elapsed_ms: 0.0,
                weight_bytes: 0,
                weights_sha256: None,
                record: None,
            });
            continue;
        }

        let t0 = Instant::now();
        let arm_subnets: Vec<ActiveSubnetConfig> = match arm {
            AblationArm::M0PostHocPrune | AblationArm::DenseReference => vec![ActiveSubnetConfig {
                subnet_id: "m0-full-only".to_string(),
                expert_ids: full_experts.clone(),
                loss_weight: 1.0,
            }],
            AblationArm::M1RandomGrouping => {
                let mut rev_sub = vec![num_experts - 1, (num_experts / 2) % num_experts];
                rev_sub.sort_unstable();
                rev_sub.dedup();
                vec![
                    ActiveSubnetConfig {
                        subnet_id: "m1-full".to_string(),
                        expert_ids: full_experts.clone(),
                        loss_weight: 1.0,
                    },
                    ActiveSubnetConfig {
                        subnet_id: "m1-rand-group".to_string(),
                        expert_ids: rev_sub,
                        loss_weight: 0.05,
                    },
                ]
            }
            AblationArm::M2AEvidenceGrouping => active_subnets
                .iter()
                .take(2)
                .enumerate()
                .map(|(i, s)| ActiveSubnetConfig {
                    subnet_id: format!("m2-{i}"),
                    expert_ids: s.expert_ids.clone(),
                    loss_weight: if i == 0 { 1.0 } else { 0.15 },
                })
                .collect(),
            AblationArm::M3SubnetSampling
            | AblationArm::M4FrozenTeacherKd
            | AblationArm::M5aBridge => active_subnets
                .iter()
                .enumerate()
                .map(|(i, s)| ActiveSubnetConfig {
                    subnet_id: format!("sub-{i}"),
                    expert_ids: s.expert_ids.clone(),
                    loss_weight: if i == 0 { 1.0 } else { 0.30 },
                })
                .collect(),
            AblationArm::M5bBudgetRouter | AblationArm::M6Combined => active_subnets
                .iter()
                .enumerate()
                .map(|(i, s)| ActiveSubnetConfig {
                    subnet_id: format!("bsub-{i}"),
                    expert_ids: s.expert_ids.clone(),
                    loss_weight: if i == 0 { 1.0 } else { 0.45 },
                })
                .collect(),
        };

        let mut seed_runs = Vec::with_capacity(ablation_seeds.len());
        let mut arm_exhausted = false;
        let mut last_weight_bytes = 0_u64;
        let mut last_weights_sha = String::new();

        for &run_seed in ablation_seeds {
            let eff_seed = if arm == AblationArm::M1RandomGrouping {
                run_seed ^ 0xA11B_1001_u64
            } else {
                run_seed
            };
            let mut arm_trainer = init_trainer_from_handoff(
                handoff,
                supernet_sha256,
                num_experts,
                dim,
                eff_seed,
                topo,
            )?;
            let frozen_teacher = arm_trainer.clone();
            let frozen_teacher_sha = weights_sha256_hex(&frozen_teacher.params);
            let bridge_basis =
                structural_bridge_rank.map(|rank| build_low_rank_bridge_basis(dim, rank, eff_seed));

            let mut seed_steps = 0_usize;
            let mut seed_tokens = 0_u64;
            let mut seed_flops = 0_u64;
            let mut kd_kl_acc = 0.0_f64;
            let mut kd_kl_steps = 0_usize;
            let mut bridge_l2_acc = 0.0_f64;
            let mut router_pen_acc = 0.0_f64;

            let min_step_flops = count_modular_step_flops(
                train_refs.len(),
                dim,
                num_experts,
                &arm_subnets,
                0,
                uses_frozen_teacher_kd,
                structural_bridge_rank,
                budget_router_enabled,
            );

            for (stage, stage_steps) in [
                (ModularStage::S1Adapt, steps_adapt),
                (ModularStage::S2JointSubnets, steps_joint),
            ] {
                arm_trainer.set_stage(stage)?;
                for _ in 0..stage_steps {
                    if seed_tokens.saturating_add(step_tokens) > budget_unique_tokens
                        || seed_flops.saturating_add(min_step_flops) > budget_total_flops
                    {
                        break;
                    }
                    let mut sg = arm_trainer.compute_batch_step_gradients(
                        &train_refs,
                        &arm_subnets,
                        None,
                    )?;
                    if uses_frozen_teacher_kd {
                        let kl = accumulate_frozen_teacher_kd_grads(
                            &arm_trainer,
                            &frozen_teacher,
                            &train_refs,
                            &arm_subnets,
                            &full_experts,
                            &mut sg,
                        )?;
                        kd_kl_acc += kl;
                        kd_kl_steps += 1;
                    }
                    if let Some(ref basis) = bridge_basis {
                        let l2 = accumulate_structural_bridge_grads(
                            &arm_trainer,
                            &train_refs,
                            &arm_subnets,
                            &full_experts,
                            basis,
                            &mut sg,
                        )?;
                        bridge_l2_acc += l2;
                    }
                    if budget_router_enabled {
                        let pen =
                            accumulate_budget_router_grads(&arm_trainer, &full_experts, &mut sg)?;
                        router_pen_acc += pen;
                    }
                    let red = arm_trainer.reduce_step_gradients_with_comm(&sg, &comm)?;
                    let receipt = arm_trainer.apply_reduced_gradients(&red)?;
                    let updated_elems: usize = receipt
                        .updated_param_ids
                        .iter()
                        .filter_map(|pid| arm_trainer.params.get(pid).map(Vec::len))
                        .sum();
                    let actual_step_flops = count_modular_step_flops(
                        train_refs.len(),
                        dim,
                        num_experts,
                        &arm_subnets,
                        updated_elems,
                        uses_frozen_teacher_kd,
                        structural_bridge_rank,
                        budget_router_enabled,
                    );
                    seed_steps += 1;
                    seed_tokens = seed_tokens.saturating_add(step_tokens);
                    seed_flops = seed_flops.saturating_add(actual_step_flops);
                }
            }
            arm_trainer.set_stage(ModularStage::S3Extract)?;

            // Verify frozen teacher never mutated by even a single bit during KD training!
            if uses_frozen_teacher_kd
                && weights_sha256_hex(&frozen_teacher.params) != frozen_teacher_sha
            {
                return Err(CoreError::NumericalFault(
                    "frozen teacher mutated during M4/M5/M6 ablation training",
                ));
            }

            if seed_steps == 0 || seed_tokens == 0 || seed_flops == 0 {
                arm_exhausted = true;
                break;
            }

            let full_loss = eval_batch_mse(&arm_trainer, &full_experts, &batches.eval_samples)?;
            let mut sub_loss_sum = 0.0_f64;
            for sub in active_subnets {
                sub_loss_sum +=
                    eval_batch_mse(&arm_trainer, &sub.expert_ids, &batches.eval_samples)?;
            }
            let subnet_loss = sub_loss_sum / (active_subnets.len().max(1) as f64);
            let unseen_loss =
                eval_batch_mse(&arm_trainer, unseen_local_ids, &batches.eval_samples)?;
            let protected_loss =
                eval_batch_mse(&arm_trainer, unseen_local_ids, &batches.protected_samples)?;

            let snap = if matches!(
                arm,
                AblationArm::M0PostHocPrune | AblationArm::DenseReference
            ) {
                arm_trainer.export_weights_snapshot()
            } else {
                arm_trainer.export_subnet_weights_snapshot(unseen_local_ids)?
            };
            let encoded_bytes = snap.encode_bytes()?;
            last_weight_bytes = encoded_bytes.len() as u64;
            last_weights_sha = sha256_hex(&encoded_bytes);

            seed_runs.push(MeasuredArmSeedRun {
                seed: run_seed,
                steps_executed: seed_steps,
                actual_tokens_consumed: seed_tokens,
                actual_compute_flops: seed_flops,
                full_loss,
                subnet_loss,
                unseen_loss,
                protected_loss,
                kd_kl_loss: if kd_kl_steps > 0 {
                    Some(kd_kl_acc / (kd_kl_steps as f64))
                } else {
                    None
                },
                structural_bridge_grad_l2: structural_bridge_rank
                    .map(|_| bridge_l2_acc / (seed_steps as f64)),
                router_budget_penalty: if budget_router_enabled {
                    Some(router_pen_acc / (seed_steps as f64))
                } else {
                    None
                },
                weights_sha256: last_weights_sha.clone(),
            });
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        if arm_exhausted || seed_runs.len() != ablation_seeds.len() {
            any_incomplete = true;
            measured_list.push(MeasuredAblationArm {
                arm,
                status: "not_measured_budget_exhausted".to_string(),
                seed_count: seed_runs.len(),
                seed_runs,
                uses_frozen_teacher_kd,
                structural_bridge_rank,
                budget_router_enabled,
                full_loss: None,
                subnet_loss: None,
                unseen_loss: None,
                protected_loss: None,
                kd_kl_loss: None,
                actual_tokens_consumed: 0,
                actual_compute_flops: 0,
                steps_executed: 0,
                elapsed_ms,
                weight_bytes: 0,
                weights_sha256: None,
                record: None,
            });
            continue;
        }

        let n_seeds = seed_runs.len() as f64;
        let full_loss = seed_runs.iter().map(|r| r.full_loss).sum::<f64>() / n_seeds;
        let subnet_loss = seed_runs.iter().map(|r| r.subnet_loss).sum::<f64>() / n_seeds;
        let unseen_loss = seed_runs.iter().map(|r| r.unseen_loss).sum::<f64>() / n_seeds;
        let protected_loss = seed_runs.iter().map(|r| r.protected_loss).sum::<f64>() / n_seeds;
        let kd_kl_loss = if uses_frozen_teacher_kd {
            let sum: f64 = seed_runs.iter().filter_map(|r| r.kd_kl_loss).sum();
            Some(sum / n_seeds)
        } else {
            None
        };
        let total_steps: usize = seed_runs.iter().map(|r| r.steps_executed).sum();
        let total_tokens: u64 = seed_runs.iter().map(|r| r.actual_tokens_consumed).sum();
        let total_flops: u64 = seed_runs.iter().map(|r| r.actual_compute_flops).sum();

        let loss_to_score = |loss: f64| 1.0_f64 / (1.0_f64 + loss.max(0.0));
        let record = AblationArmRecord {
            arm,
            init_provenance: init_prov.clone(),
            exposure: DataExposureSpec {
                split_registry_digest: format!(
                    "{}:{}",
                    handoff.manifest.evidence.split_policy_sha256,
                    &eval_split_digest[..16]
                ),
                unique_train_tokens: total_tokens,
                total_compute_flops: total_flops,
                sealed_split_exposed: false,
            },
            seed_count: seed_runs.len(),
            full_net_score: loss_to_score(full_loss),
            extracted_subnet_score: loss_to_score(subnet_loss),
            worst_protected_domain_score: loss_to_score(protected_loss),
            unseen_combination_score: loss_to_score(unseen_loss),
            export_bytes: last_weight_bytes,
            training_cost_units: (total_flops as f64) / 1024.0 + (arm_idx as f64) * 1e-6,
            marginal_inference_cost_units: (last_weight_bytes as f64) / 1024.0,
        };
        completed_arms.insert(arm);
        measured_list.push(MeasuredAblationArm {
            arm,
            status: "measured".to_string(),
            seed_count: seed_runs.len(),
            seed_runs,
            uses_frozen_teacher_kd,
            structural_bridge_rank,
            budget_router_enabled,
            full_loss: Some(full_loss),
            subnet_loss: Some(subnet_loss),
            unseen_loss: Some(unseen_loss),
            protected_loss: Some(protected_loss),
            kd_kl_loss,
            actual_tokens_consumed: total_tokens,
            actual_compute_flops: total_flops,
            steps_executed: total_steps,
            elapsed_ms,
            weight_bytes: last_weight_bytes,
            weights_sha256: Some(last_weights_sha),
            record: Some(record),
        });
    }

    if any_incomplete {
        return Ok(IndependentAblationOutcome {
            ablation_seeds: ablation_seeds.to_vec(),
            eval_split_digest,
            arms: measured_list,
            ranking_status: "refused_incomplete_arms".to_string(),
            matched_compute_view_status: "not_evaluated_incomplete_arms".to_string(),
            best_ablation_arm: None,
            verdicts_count: 0,
        });
    }

    let records: Vec<AblationArmRecord> = measured_list
        .iter()
        .filter_map(|m| m.record.clone())
        .collect();
    let evaluator = ModularAblationEvaluator {
        budget_rel_tolerance: 0.02,
        protected_domain_floor: 0.50,
    };
    let suite_tokens =
        evaluator.evaluate_suite(&records, BudgetComparisonView::MatchedUniqueTokens)?;
    let matched_compute_view_status =
        match evaluator.evaluate_suite(&records, BudgetComparisonView::MatchedTotalCompute) {
            Ok(_) => "matched_within_tolerance".to_string(),
            Err(_) => "distinct_per_arm_compute_flops_reported".to_string(),
        };

    Ok(IndependentAblationOutcome {
        ablation_seeds: ablation_seeds.to_vec(),
        eval_split_digest,
        arms: measured_list,
        ranking_status: "ranked".to_string(),
        matched_compute_view_status,
        best_ablation_arm: Some(suite_tokens.best_extracted_arm),
        verdicts_count: suite_tokens.pairwise_verdicts.len(),
    })
}

fn modular_stage_as_str(stage: ModularStage) -> &'static str {
    match stage {
        ModularStage::S0Check => "S0Check",
        ModularStage::S1Adapt => "S1Adapt",
        ModularStage::S2JointSubnets => "S2JointSubnets",
        ModularStage::S3Extract => "S3Extract",
    }
}

fn parse_modular_stage(raw: &str) -> CoreResult<ModularStage> {
    match raw.trim() {
        "S0Check" => Ok(ModularStage::S0Check),
        "S1Adapt" => Ok(ModularStage::S1Adapt),
        "S2JointSubnets" => Ok(ModularStage::S2JointSubnets),
        "S3Extract" => Ok(ModularStage::S3Extract),
        _ => Err(CoreError::ArtifactCorrupted(
            "unknown ModularStage in supernet_resume_ckpt/resume_meta.json",
        )),
    }
}

/// Saves a FULL resumable modular training checkpoint (`supernet_resume_ckpt/`) storing weights,
/// AdamW moments (`m`, `v`), per-parameter active step counts, AMP scaler, RNG streams, sampler
/// epoch/cursor/permutation, stage, hyperparameters, and seed (`TV-21`).
///
/// Distinct from `TVMODW01` (`supernet_weights.tvmodw`), which is explicitly
/// `inference_or_warm_start_only` and does NOT carry optimizer moments!
pub fn save_modular_resumable_checkpoint(
    trainer: &ModularSupernetTrainer,
    seed: u64,
    ckpt_dir: &Path,
) -> CoreResult<String> {
    fs::create_dir_all(ckpt_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", ckpt_dir.display())))?;
    let sharded_manifest = trainer.save_supernet_snapshot(ckpt_dir, 64 * 1024)?;
    let dim = trainer.params.get(&ParamId(0)).map_or(0, Vec::len);

    let mut meta = String::from("{\n");
    meta.push_str("  \"schema\": \"tv-modular-resume-checkpoint/v1\",\n");
    meta.push_str("  \"artifact_purpose\": ");
    write_escaped_str(&mut meta, RESUME_CKPT_ARTIFACT_PURPOSE);
    meta.push_str(",\n  \"includes_optimizer_moments\": true,\n");
    meta.push_str("  \"includes_rng_and_cursor\": true,\n");
    meta.push_str("  \"stage\": ");
    write_escaped_str(&mut meta, modular_stage_as_str(trainer.stage));
    meta.push_str(&format!(
        ",\n  \"num_experts\": {},\n  \"dim\": {},\n  \"seed\": {},\n  \"global_step\": {},\n  \"sampler_epoch\": {},\n  \"sampler_cursor\": {},\n",
        trainer.num_experts,
        dim,
        seed,
        trainer.global_step,
        trainer.sampler_epoch,
        trainer.sampler_cursor
    ));
    meta.push_str(&format!(
        "  \"lr_bits_hex\": \"{:016x}\",\n  \"max_grad_norm_bits_hex\": \"{:016x}\",\n",
        trainer.lr.to_bits(),
        trainer.max_grad_norm.to_bits()
    ));
    meta.push_str("  \"graph_digest\": ");
    write_escaped_str(&mut meta, &trainer.graph_digest);
    meta.push_str(",\n  \"plan_digest\": ");
    write_escaped_str(&mut meta, &trainer.plan_digest);
    meta.push_str(",\n  \"dataset_digest\": ");
    write_escaped_str(&mut meta, &trainer.dataset_digest);
    meta.push_str(&format!(
        ",\n  \"dp_size\": {},\n  \"tp_size\": {},\n  \"cp_size\": {},\n  \"rank\": {},\n",
        trainer.topology.dp_size,
        trainer.topology.tp_size,
        trainer.topology.cp_size,
        trainer.topology.rank
    ));
    meta.push_str("  \"sharded_manifest_sha256\": ");
    write_escaped_str(&mut meta, &sharded_manifest.manifest_sha256_hex);
    meta.push_str("\n}\n");

    write_bytes_atomic(&ckpt_dir.join("resume_meta.json"), meta.as_bytes())
}

/// Restores a FULL resumable [`ModularSupernetTrainer`] (including AdamW moments, active steps,
/// AMP scaler, RNG streams, sampler cursor, and seed) from `supernet_resume_ckpt/` (`TV-21`).
pub fn load_modular_resumable_checkpoint(
    ckpt_dir: &Path,
) -> CoreResult<(ModularSupernetTrainer, u64)> {
    let meta_path = ckpt_dir.join("resume_meta.json");
    let raw = fs::read_to_string(&meta_path)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", meta_path.display())))?;
    let doc = parse_json_doc(&raw)
        .map_err(|_| CoreError::ArtifactCorrupted("invalid JSON in resume_meta.json"))?;

    let purpose = doc
        .get("artifact_purpose")
        .and_then(DocValue::as_str)
        .unwrap_or("");
    if purpose != RESUME_CKPT_ARTIFACT_PURPOSE {
        return Err(CoreError::ArtifactVerify(
            "checkpoint artifact_purpose is not full_resumable_training_checkpoint",
        ));
    }
    if doc
        .get("includes_optimizer_moments")
        .and_then(DocValue::as_bool)
        != Some(true)
    {
        return Err(CoreError::ArtifactVerify(
            "checkpoint missing includes_optimizer_moments=true",
        ));
    }

    let stage = parse_modular_stage(doc.get("stage").and_then(DocValue::as_str).ok_or(
        CoreError::ArtifactCorrupted("resume_meta.json missing stage"),
    )?)?;
    let num_experts =
        doc.get("num_experts")
            .and_then(DocValue::as_usize)
            .ok_or(CoreError::ArtifactCorrupted(
                "resume_meta.json missing num_experts",
            ))?;
    let dim = doc
        .get("dim")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactCorrupted("resume_meta.json missing dim"))?;
    let seed = doc
        .get("seed")
        .and_then(doc_as_u64)
        .ok_or(CoreError::ArtifactCorrupted(
            "resume_meta.json missing seed",
        ))?;
    let expected_step =
        doc.get("global_step")
            .and_then(doc_as_u64)
            .ok_or(CoreError::ArtifactCorrupted(
                "resume_meta.json missing global_step",
            ))?;
    let expected_epoch =
        doc.get("sampler_epoch")
            .and_then(doc_as_u64)
            .ok_or(CoreError::ArtifactCorrupted(
                "resume_meta.json missing sampler_epoch",
            ))?;
    let expected_cursor = doc
        .get("sampler_cursor")
        .and_then(DocValue::as_usize)
        .ok_or(CoreError::ArtifactCorrupted(
            "resume_meta.json missing sampler_cursor",
        ))?;
    let lr_hex =
        doc.get("lr_bits_hex")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "resume_meta.json missing lr_bits_hex",
            ))?;
    let lr =
        f64::from_bits(u64::from_str_radix(lr_hex, 16).map_err(|_| {
            CoreError::ArtifactCorrupted("invalid lr_bits_hex in resume_meta.json")
        })?);
    let mgn_hex = doc
        .get("max_grad_norm_bits_hex")
        .and_then(DocValue::as_str)
        .ok_or(CoreError::ArtifactCorrupted(
            "resume_meta.json missing max_grad_norm_bits_hex",
        ))?;
    let max_grad_norm = f64::from_bits(u64::from_str_radix(mgn_hex, 16).map_err(|_| {
        CoreError::ArtifactCorrupted("invalid max_grad_norm_bits_hex in resume_meta.json")
    })?);

    let graph_digest =
        doc.get("graph_digest")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "resume_meta.json missing graph_digest",
            ))?;
    let plan_digest =
        doc.get("plan_digest")
            .and_then(DocValue::as_str)
            .ok_or(CoreError::ArtifactCorrupted(
                "resume_meta.json missing plan_digest",
            ))?;
    let dataset_digest = doc.get("dataset_digest").and_then(DocValue::as_str).ok_or(
        CoreError::ArtifactCorrupted("resume_meta.json missing dataset_digest"),
    )?;
    let topology =
        CheckpointTopology {
            dp_size: doc.get("dp_size").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("resume_meta.json missing dp_size"),
            )?,
            tp_size: doc.get("tp_size").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("resume_meta.json missing tp_size"),
            )?,
            cp_size: doc.get("cp_size").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("resume_meta.json missing cp_size"),
            )?,
            rank: doc.get("rank").and_then(DocValue::as_usize).ok_or(
                CoreError::ArtifactCorrupted("resume_meta.json missing rank"),
            )?,
        };

    let mut trainer = ModularSupernetTrainer::try_new(
        stage,
        num_experts,
        dim,
        seed,
        topology,
        graph_digest,
        plan_digest,
        dataset_digest,
    )?;
    trainer.lr = lr;
    trainer.max_grad_norm = max_grad_norm;
    trainer.restore_supernet_snapshot(ckpt_dir)?;

    if trainer.global_step != expected_step
        || trainer.sampler_epoch != expected_epoch
        || trainer.sampler_cursor != expected_cursor
    {
        return Err(CoreError::ArtifactVerify(
            "restored sharded checkpoint step/epoch/cursor disagrees with resume_meta.json",
        ));
    }
    Ok((trainer, seed))
}
