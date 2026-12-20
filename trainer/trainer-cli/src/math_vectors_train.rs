//! Compiled Rust training/distill/autodiff/optimizer/distributed kernel vector emitter
//! covering canonical directions `D04, D06, D14, D15, D16, D18, D19, D20`.
//!
//! Invoked via `tv-train emit-math-vectors [--out <path>]` and merged by `tv bench math emit-vectors`
//! so `V04` cross-verifies all 24 canonical `D01..D24` production Rust symbols against independent
//! Python `Decimal`/rational/analytic oracles.

use std::fs;
use std::path::Path;

use serde_json::{Value, json};
use tensvode_autodiff_check::{verify_central_finite_diff, verify_central_finite_diff_detailed};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;
use tensvode_distillation_feature::repr_health::{
    ReprHealthConfig, ReprSiteKind, SiteCaptureInput, centered_rank_cap,
    evaluate_paired_repr_health,
};
use tensvode_distillation_kl::{KlDirection, distill_kl_loss_and_grad, log_softmax_temp};
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_distributed_cp::{
    cp_row_partition_checked, reduce_cp_valid_denominator, ring_attention_causal_forward,
    slice_rows_for_cp_checked,
};
use tensvode_optimizer_adamw::{AdamWConfig, compute_adamw_param_candidate};
use tensvode_optimizer_clip::{OrthogonalAxisReducer, compute_orthogonal_global_grad_norm};
use tensvode_optimizer_core::{SHARD_AXIS_DP_ZERO, SHARD_AXIS_TP, ShardedParamGrad};
use tensvode_quant_recovery::correction_fit_svd_or_power_iter;
use tensvode_trainer_eval::modular_ablation::{
    GroupEvalSample, GroupSplitRole, evaluate_group_disjoint_paired_bootstrap,
};

struct TwoRankSumComm(f64);
impl CollectiveCommunicator for TwoRankSumComm {
    fn rank(&self) -> usize {
        0
    }
    fn world_size(&self) -> usize {
        2
    }
    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(local.to_vec())
    }
    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        Ok(vec![local.first().copied().unwrap_or(0.0) + self.0])
    }
    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        Ok(local)
    }
    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(local.to_vec())
    }
    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        Ok(full.to_vec())
    }
}

struct TwoRankTpReducer {
    peer_tp_sq: f64,
    tp_call_idx: std::sync::atomic::AtomicUsize,
}
impl OrthogonalAxisReducer for TwoRankTpReducer {
    fn all_reduce_axis_sum_f64(&self, axis_flag: u8, local_val: f64) -> CoreResult<f64> {
        if axis_flag == SHARD_AXIS_TP {
            let idx = self
                .tp_call_idx
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // TP call 0 = non-finite flag sync (peer=0.0); TP call 1 = tp_only sq sum (peer=peer_tp_sq).
            if idx == 1 {
                return Ok(local_val + self.peer_tp_sq);
            }
        }
        Ok(local_val)
    }
}

/// Emits compiled Rust production outputs for canonical training-plane directions
/// `D04, D06, D14, D15, D16, D18, D19, D20`.
pub fn emit_train_plane_vectors_json() -> CoreResult<Value> {
    // ------------------------------------------------------------------
    // D04: info.log_softmax_kl_ce (distillation-kl log_softmax_temp + KL loss/grad)
    // ------------------------------------------------------------------
    let teacher_logits = vec![2.5_f32, 0.5, -1.0, 1.25];
    let student_logits = vec![1.0_f32, 1.5, -0.5, 0.75];
    let temp = 2.0_f64;
    let (t_log_p, t_p) = log_softmax_temp(&teacher_logits, temp)?;
    let (kl_loss, kl_grad) = distill_kl_loss_and_grad(
        &teacher_logits,
        &student_logits,
        temp,
        KlDirection::ForwardKl,
    )?;

    // ------------------------------------------------------------------
    // D06: quant.low_rank_correction_fit (canonical 127/128/129 rank-1 residual=2.0)
    // ------------------------------------------------------------------
    let mat_d06: Vec<f32> = vec![
        127.0, 128.0, 129.0, //
        128.0, 129.0, 127.0, //
        129.0, 127.0, 128.0,
    ];
    let parent_dig = tensvode_quant_recovery::Digest::hash_raw(b"d06_parent");
    let coord_dig = tensvode_quant_recovery::Digest::hash_raw(b"d06_coord");
    let corr_fit = correction_fit_svd_or_power_iter(
        &mat_d06,
        3,
        3,
        1,
        parent_dig,
        coord_dig,
        None,
        &tensvode_quant_recovery::CancelToken::new(),
    )?;
    let corr_stats = corr_fit.evaluate_residual(&mat_d06, None)?;

    // ------------------------------------------------------------------
    // D14: autodiff.central_finite_diff_check (pass + NaN grad + 2^54 h=1e-6 underflow)
    // ------------------------------------------------------------------
    let x_ok = [1.5_f64, -2.0, 0.75];
    let g_ok = [3.0_f64, -4.0, 1.5]; // grad of sum(x_i^2) = 2*x_i
    let d14_pass = verify_central_finite_diff_detailed(&x_ok, &g_ok, 1e-5, 1e-6, |v| {
        Ok(v.iter().map(|z| z * z).sum::<f64>())
    })?;
    let d14_nan_rejected =
        verify_central_finite_diff_detailed(&x_ok, &[3.0, f64::NAN, 1.5], 1e-5, 1e-6, |v| {
            Ok(v.iter().map(|z| z * z).sum::<f64>())
        })
        .is_err();
    let big = (1_u64 << 54) as f64;
    let d14_underflow_rejected =
        verify_central_finite_diff(&[big], &[1.0], 1e-6, 1e-3, |v| Ok(v[0])).is_err();

    // ------------------------------------------------------------------
    // D15: optimizer.adamw_atomic_step (exact step + 1e20 overflow rollback)
    // ------------------------------------------------------------------
    let adam_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let w_in = vec![1.0_f32, -2.0, 0.5];
    let g_in = vec![0.2_f32, -0.4, 0.1];
    let lr = 1e-3_f64;
    let staged =
        compute_adamw_param_candidate(&adam_cfg, ParamId(1), &w_in, &g_in, None, 1, lr, true)?;
    let w_next = staged.next_weights;
    let d15_overflow_rejected = compute_adamw_param_candidate(
        &adam_cfg,
        ParamId(1),
        &w_in,
        &[1.0e21_f32, 0.0, 0.0],
        None,
        1,
        lr,
        true,
    )
    .is_err();

    // ------------------------------------------------------------------
    // D16: distill.repr_health_eval (centered rank cap + paired health)
    // ------------------------------------------------------------------
    let rank_cap_4x8 = centered_rank_cap(4, 8);
    let rank_cap_1x8 = centered_rank_cap(1, 8);
    let acts = vec![
        vec![1.0_f32, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0],
    ];
    let site_in = SiteCaptureInput {
        site: ReprSiteKind::LayerOut,
        layer_index: 6,
        activations: &acts,
        gradients: None,
        probe_labels: Some(&[0, 0, 1, 1]),
        causal_intervention_delta: Some(0.15),
    };
    let health_reports = evaluate_paired_repr_health(
        &[site_in],
        &[true, true, true, true],
        ReprHealthConfig::default(),
    )?;

    // ------------------------------------------------------------------
    // D18: trainer_eval.paired_generalization_gate (group-disjoint bootstrap)
    // ------------------------------------------------------------------
    let mut samples = Vec::new();
    for g in 0..8_usize {
        samples.push(GroupEvalSample {
            group_id: format!("blind-grp-{g}"),
            template_family: format!("fam-blind-{g}"),
            trajectory_id: format!("traj-{g}"),
            seed: 42,
            role: GroupSplitRole::BlindHoldout,
            is_protected_domain: g < 2,
            baseline_score: 0.70,
            candidate_score: 0.85,
        });
    }
    let d18_rep =
        evaluate_group_disjoint_paired_bootstrap(&samples, false, 0.05, 0.02, 4, 200, 1_048_576)?;
    // Negative control: blind_used_for_selection=true MUST fail closed!
    let d18_leak_rejected =
        evaluate_group_disjoint_paired_bootstrap(&samples, true, 0.05, 0.02, 4, 200, 1_048_576)
            .is_err();

    // ------------------------------------------------------------------
    // D19: distributed_cp.row_partition (5x4/3 -> 8,8,4 + ring causal + valid denom)
    // ------------------------------------------------------------------
    let mut cp_lens = Vec::new();
    for r in 0..3 {
        let part = cp_row_partition_checked(5, 4, r, 3)?;
        cp_lens.push(part.scalar_end - part.scalar_start);
    }
    let q_5x4: Vec<f32> = (0..20).map(|i| ((i as f32) * 0.17).sin()).collect();
    let k_5x4: Vec<f32> = (0..20).map(|i| ((i as f32) * 0.23).cos()).collect();
    let v_5x4: Vec<f32> = (0..20).map(|i| ((i as f32) - 10.0) * 0.1).collect();
    let single_attn = ring_attention_causal_forward(
        std::slice::from_ref(&q_5x4),
        std::slice::from_ref(&k_5x4),
        std::slice::from_ref(&v_5x4),
        4,
    )?;
    let q_chunks: Vec<Vec<f32>> = (0..3)
        .map(|r| Ok(slice_rows_for_cp_checked(&q_5x4, 5, 4, r, 3)?.0))
        .collect::<CoreResult<Vec<_>>>()?;
    let k_chunks: Vec<Vec<f32>> = (0..3)
        .map(|r| Ok(slice_rows_for_cp_checked(&k_5x4, 5, 4, r, 3)?.0))
        .collect::<CoreResult<Vec<_>>>()?;
    let v_chunks: Vec<Vec<f32>> = (0..3)
        .map(|r| Ok(slice_rows_for_cp_checked(&v_5x4, 5, 4, r, 3)?.0))
        .collect::<CoreResult<Vec<_>>>()?;
    let ring_attn = ring_attention_causal_forward(&q_chunks, &k_chunks, &v_chunks, 4)?;
    let stitched: Vec<f32> = ring_attn.into_iter().flatten().collect();
    let ring_max_diff = single_attn[0]
        .iter()
        .zip(stitched.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let cp_denom = reduce_cp_valid_denominator(512, &TwoRankSumComm(384.0))?;

    // ------------------------------------------------------------------
    // D20: optimizer.orthogonal_grad_clip (sharded [0,2]+[2,2] + rep [2,2] -> sqrt(20))
    // ------------------------------------------------------------------
    let sharded_local = ShardedParamGrad {
        param_id: ParamId(1),
        shard_groups: SHARD_AXIS_TP,
        weight_decay: false,
        master_weights: vec![1.0, 1.0],
        grads: vec![0.0, 2.0], // local sq = 4; peer TP rank holds [2,2] -> sq = 8 -> TP total = 12
    };
    let replicated_param = ShardedParamGrad {
        param_id: ParamId(2),
        shard_groups: 0, // replicated on both axes -> counted ONCE (sq = 8), NOT doubled!
        weight_decay: false,
        master_weights: vec![1.0, 1.0],
        grads: vec![2.0, 2.0],
    };
    let dpz_zero_param = ShardedParamGrad {
        param_id: ParamId(3),
        shard_groups: SHARD_AXIS_DP_ZERO,
        weight_decay: false,
        master_weights: vec![1.0],
        grads: vec![0.0],
    };
    let d20_norm = compute_orthogonal_global_grad_norm(
        &[sharded_local, replicated_param, dpz_zero_param],
        &TwoRankTpReducer {
            peer_tp_sq: 8.0,
            tp_call_idx: std::sync::atomic::AtomicUsize::new(0),
        },
    )?;

    Ok(json!({
        "D04": {
            "op": "info.log_softmax_kl_ce",
            "symbol": "distillation/distillation-kl/src/lib.rs::{log_softmax_temp,distill_kl_loss_and_grad}",
            "teacher_logits": teacher_logits,
            "student_logits": student_logits,
            "temperature": temp,
            "teacher_log_probs": t_log_p,
            "teacher_probs": t_p,
            "kl_loss": kl_loss,
            "kl_grad": kl_grad,
        },
        "D06": {
            "op": "quant.low_rank_correction_fit",
            "symbol": "quant/quant-recovery/src/correction.rs::correction_fit_svd_or_power_iter",
            "matrix": mat_d06,
            "rows": 3,
            "cols": 3,
            "rank": 1,
            "target_frobenius_norm": corr_stats.target_frobenius_norm,
            "frobenius_err": corr_stats.frobenius_err,
            "factor_a_len": corr_fit.a.len(),
            "factor_b_len": corr_fit.b.len(),
        },
        "D14": {
            "op": "autodiff.central_finite_diff_check",
            "symbol": "autodiff/autodiff-check/src/lib.rs::verify_central_finite_diff_detailed",
            "pass_worst_abs_err": d14_pass.worst_abs_err,
            "pass_checked_dims": d14_pass.coords.len(),
            "nan_grad_rejected": d14_nan_rejected,
            "underflow_2p54_h1e6_rejected": d14_underflow_rejected,
        },
        "D15": {
            "op": "optimizer.adamw_atomic_step",
            "symbol": "optimizer/optimizer-adamw/src/lib.rs::compute_adamw_param_candidate",
            "weights_in": w_in,
            "grads_in": g_in,
            "lr": lr,
            "beta1": adam_cfg.beta1,
            "beta2": adam_cfg.beta2,
            "eps": adam_cfg.eps,
            "weight_decay": adam_cfg.weight_decay,
            "weights_out": w_next,
            "overflow_1e20_rejected": d15_overflow_rejected,
        },
        "D16": {
            "op": "distill.repr_health_eval",
            "symbol": "distillation/distillation-feature/src/repr_health.rs::{centered_rank_cap,evaluate_paired_repr_health}",
            "rank_cap_4x8": rank_cap_4x8,
            "rank_cap_1x8": rank_cap_1x8,
            "effective_rank": health_reports[0].effective_rank,
            "dead_channel_ratio": health_reports[0].dead_channel_ratio,
            "valid_token_count": health_reports[0].valid_token_count,
        },
        "D18": {
            "op": "trainer_eval.paired_generalization_gate",
            "symbol": "trainer/trainer-eval/src/modular_ablation.rs::evaluate_group_disjoint_paired_bootstrap",
            "verdict": format!("{:?}", d18_rep.verdict),
            "mean_delta": d18_rep.mean_delta,
            "blind_groups": d18_rep.group_count,
            "leakage_rejected": d18_leak_rejected,
        },
        "D19": {
            "op": "distributed_cp.row_partition",
            "symbol": "distributed/distributed-cp/src/lib.rs::{cp_row_partition_checked,ring_attention_causal_forward,reduce_cp_valid_denominator}",
            "partition_5x4_3_lens": cp_lens,
            "ring_vs_single_max_diff": ring_max_diff,
            "reduced_valid_denominator": cp_denom,
        },
        "D20": {
            "op": "optimizer.orthogonal_grad_clip",
            "symbol": "optimizer/optimizer-clip/src/lib.rs::compute_orthogonal_global_grad_norm",
            "sharded_rank0": [0.0_f64, 2.0],
            "sharded_rank1": [2.0_f64, 2.0],
            "replicated_once": [2.0_f64, 2.0],
            "global_l2_norm": d20_norm,
        },
    }))
}

pub fn execute_tv_train_emit_math_vectors(args: &[String]) -> CoreResult<String> {
    let mut out_path: Option<&str> = None;
    let mut i = 2_usize;
    while i < args.len() {
        if args[i] == "--out" {
            out_path = args.get(i + 1).map(String::as_str);
            i += 2;
        } else {
            return Err(CoreError::Config(
                "unknown flag for `tv-train emit-math-vectors`; expected `--out <path>`",
            ));
        }
    }
    let val = emit_train_plane_vectors_json()?;
    let rendered = serde_json::to_string_pretty(&val)
        .map_err(|_| CoreError::Config("serialize train math vectors"))?;
    if let Some(p) = out_path {
        let path = Path::new(p);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| CoreError::IoError(format!("create parent dir: {e}")))?;
        }
        fs::write(path, format!("{rendered}\n"))
            .map_err(|e| CoreError::IoError(format!("write train math vectors: {e}")))?;
    }
    Ok(rendered)
}
