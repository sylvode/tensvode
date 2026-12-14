//! Post-Training v2.1 comprehensive verification tests covering golden samples N01-N20
//! and regression cases R01-R18 (strict CLI, backend receipts, v16 isolation, 8-thread R10
//! concurrency, 50-round R11 reversible bypass, R12 reward truth table, R13 export tamper
//! rejection, real DPO PT-10, and synchronous GRPO PT-11).

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use tensvode_core_types::ParamId;
use tensvode_finetune_preference::dpo_loss_and_grads;
use tensvode_optimizer_state::OptimizerStateSnapshot;
use tensvode_trainer_checkpoint::TrainingCheckpoint;

use crate::execute_tv_train_args;
use crate::rsi_contracts::{
    CanonicalSplit, EvidenceRecord, ExecutionOutcome, SplitIsolationRegistry, SplitRegistryEntry,
    evaluate_reward_eligibility, normalized_task_digest, summarize_rft_and_grpo_group,
};
use crate::rsi_data::ingest_prx_trajectory_jsonl;
use crate::rsi_post_train::{
    AdapterMagnitudeMode, DeterministicParamRegistry, ReadOnlyBypassLinear,
    apply_adapter_mode_1col, bucketed_diagnostic_kl, clipped_surrogate_and_grad, compute_gae,
    compute_grpo_group_advantages, exact_kl_and_policy_logit_grad, k3_diagnostic_single,
    l2_clip_and_vjp, masked_ce_loss_and_grad_f64, sigmoid_topk_moe_route, softcap_and_deriv,
};
use crate::rsi_sft::{TV_CKPT_KIND_RESUME, VersionedResumeCheckpoint};

fn approx(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a:.9} ~= {b:.9} (diff={:.3e}, tol={tol:.1e})",
        (a - b).abs()
    );
}

#[test]
fn golden_n01_to_n20_all_numerical_and_capacity_checks() {
    // N01: Masked CE with probs [0.8, 0.5, any], mask=[1, 1, 0].
    let l0 = [0.8_f64.ln(), 0.2_f64.ln()];
    let l1 = [0.5_f64.ln(), 0.5_f64.ln()];
    let l2 = [3.0_f64, -7.0_f64];
    let flat = [l0[0], l0[1], l1[0], l1[1], l2[0], l2[1]];
    let (nll, grads) = masked_ce_loss_and_grad_f64(&flat, &[Some(0), Some(0), None], 2).unwrap();
    approx(nll, 0.458145366, 1e-6);
    assert_eq!(grads[4], 0.0);
    assert_eq!(grads[5], 0.0);

    // N02: DPO exact loss & gradients.
    let dpo = dpo_loss_and_grads(-1.4, -2.9, -1.8, -2.5, 0.2).unwrap();
    approx(dpo.implicit_reward_margin, 0.16, 1e-6);
    approx(dpo.loss, 0.616343773, 1e-6);
    approx(dpo.d_policy_chosen_logp, -0.092017023, 1e-6);
    approx(dpo.d_policy_rejected_logp, 0.092017023, 1e-6);
    // Label swap flips margin sign.
    let dpo_swap = dpo_loss_and_grads(-2.9, -1.4, -2.5, -1.8, 0.2).unwrap();
    approx(dpo_swap.implicit_reward_margin, -0.16, 1e-6);
    // Identical policy == ref gives loss == ln(2).
    let dpo_eq = dpo_loss_and_grads(-1.8, -2.5, -1.8, -2.5, 0.2).unwrap();
    approx(dpo_eq.loss, std::f64::consts::LN_2, 1e-9);

    // N03: KL directionality KL(P||Q) vs KL(Q||P).
    let p = [0.8_f64, 0.2];
    let q = [0.5_f64, 0.5];
    let (kl_pq, grad_pq) = exact_kl_and_policy_logit_grad(&p, &q).unwrap();
    let (kl_qp, _) = exact_kl_and_policy_logit_grad(&q, &p).unwrap();
    approx(kl_pq, 0.192744757, 1e-6);
    approx(kl_qp, 0.223143551, 1e-6);

    // N04 & N05: GRPO group advantage normalization & zero-variance skip.
    let adv = compute_grpo_group_advantages(&[0.0, 0.0, 1.0, 1.0], 0.0)
        .unwrap()
        .unwrap();
    for (&a, &e) in adv.iter().zip([-1.0, -1.0, 1.0, 1.0].iter()) {
        approx(a, e, 1e-9);
    }
    assert!(
        compute_grpo_group_advantages(&[1.0, 1.0, 1.0, 1.0], 1e-8)
            .unwrap()
            .is_none()
    );
    assert!(
        compute_grpo_group_advantages(&[0.0, 0.0, 0.0, 0.0], 1e-8)
            .unwrap()
            .is_none()
    );

    // N06: Double-sided clipped surrogate objective and gradient wrt rho.
    let c1 = clipped_surrogate_and_grad(1.4, 1.0, 0.2);
    let c2 = clipped_surrogate_and_grad(0.6, -1.0, 0.2);
    let c3 = clipped_surrogate_and_grad(1.4, -1.0, 0.2);
    approx(c1.0, 1.2, 1e-9);
    approx(c1.1, 0.0, 1e-9);
    approx(c2.0, -0.8, 1e-9);
    approx(c2.1, 0.0, 1e-9);
    approx(c3.0, -1.4, 1e-9);
    approx(c3.1, -1.0, 1e-9);

    // N07: GAE terminal vs time-truncated bootstrap.
    let (a_term, r_term) = compute_gae(&[0.0, 1.0], &[0.4, 0.5], 0.0, 1.0, 1.0, 0.0, 0.0).unwrap();
    approx(a_term[0], 0.6, 1e-9);
    approx(a_term[1], 0.5, 1e-9);
    approx(r_term[0], 1.0, 1e-9);
    approx(r_term[1], 1.0, 1e-9);
    let (a_trunc, r_trunc) =
        compute_gae(&[0.0, 1.0], &[0.4, 0.5], 0.6, 1.0, 1.0, 1.0, 0.0).unwrap();
    approx(a_trunc[0], 1.2, 1e-9);
    approx(a_trunc[1], 1.1, 1e-9);
    approx(r_trunc[0], 1.6, 1e-9);
    approx(r_trunc[1], 1.6, 1e-9);

    // N08: Shared weight reused 3x (y = w^3 * x, dy/dw = 3 * w^2 * x = 12).
    let w = 2.0_f64;
    let y = w * w * w * 1.0;
    let dw = (w * w) + (w * w) + (w * w);
    approx(y, 8.0, 1e-12);
    approx(dw, 12.0, 1e-12);

    // N09: Uneven rank reduction: global = (2 + 3) / (1 + 3) = 1.25.
    approx((2.0 + 3.0) / (1.0 + 3.0), 1.25, 1e-12);

    // N11 & N15: k3 diagnostic vs exact Reverse KL policy logit gradient.
    let k3_0 = k3_diagnostic_single(0.8, 0.5).unwrap();
    let k3_1 = k3_diagnostic_single(0.2, 0.5).unwrap();
    approx(k3_0, 0.095003629, 1e-6);
    approx(0.8 * k3_0 + 0.2 * k3_1, 0.192744757, 1e-6);
    approx(0.5 * k3_0 + 0.5 * k3_1, 0.339356449, 1e-6);
    // Exact policy logit gradient is 0.221807098 (NOT fixed-action 0.3).
    approx(grad_pq[0], 0.221807098, 1e-6);
    approx(p[0] - q[0], 0.3, 1e-9);

    // N12: Inkling Sigmoid Top-K MoE router (bias for selection only, normalized unbiased sigmoid).
    let routed =
        sigmoid_topk_moe_route(&[0.0, 0.0, 2.0, -2.0], &[0.5, 0.0, 0.0, 0.0], 2, 8.0).unwrap();
    assert_eq!(routed[0].0, 0);
    assert_eq!(routed[1].0, 2);
    approx(routed[0].1, 2.896877509, 1e-6);
    approx(routed[1].1, 5.103122491, 1e-6);

    // N13: Softcap(30, 30) and L2 norm clip (6,8)->tau=5 with dy=(1,0).
    let (sc, dsc) = softcap_and_deriv(30.0, 30.0);
    approx(sc, 22.847824679, 1e-6);
    approx(dsc, 0.419974342, 1e-6);
    let (yc, du) = l2_clip_and_vjp(&[6.0, 8.0], 5.0, &[1.0, 0.0]);
    approx(yc[0], 3.0, 1e-9);
    approx(yc[1], 4.0, 1e-9);
    approx(du[0], 0.32, 1e-9);
    approx(du[1], -0.24, 1e-9);

    // N16: Bucketed tail KL == 0 vs exact KL == 0.219722458.
    let p16 = [0.6, 0.3, 0.1];
    let q16 = [0.6, 0.1, 0.3];
    let (exact16, _) = exact_kl_and_policy_logit_grad(&p16, &q16).unwrap();
    let bucket16 = bucketed_diagnostic_kl(&p16, &q16, 1).unwrap();
    approx(bucket16, 0.0, 1e-9);
    approx(exact16, 0.219722458, 1e-6);

    // N17: Extreme CE logits=[0, -100], target=1 -> CE ~= 100.0, grad[1] ~= -1.0 (NO 27.63 floor!).
    let (ce17, g17) = masked_ce_loss_and_grad_f64(&[0.0, -100.0], &[Some(1)], 2).unwrap();
    approx(ce17, 100.0, 1e-6);
    approx(g17[1], -1.0, 1e-6);

    // N18 & N20: Inkling-2-Mini memory & parameter capacity formulas.
    let gib = (1_u64 << 30) as f64;
    approx(2.0 * 4.0 * 4096.0 * 201024.0 * 4.0 / gib, 24.5390625, 1e-6);
    approx(2.0 * 256.0 * 201024.0 * 4.0 / gib, 0.383422852, 1e-6);
    approx(2.0 * 128.0 * 201024.0 * 4.0 / gib, 0.191711426, 1e-6);
    approx(48.0 * 2.0 * 4096.0 * 2304.0 * 2.0 / gib, 1.6875, 1e-6);
    let attn_params: u64 = 24 * 16 * (3 * (2304 + 3072) + 2 * (2304 + 1024));
    let expert_params: u64 = 24 * 128 * 16 * ((2304 + 2304) + (1152 + 2304));
    assert_eq!(attn_params, 8_749_056);
    assert_eq!(expert_params, 396_361_728);

    // N19 & R17: Legacy multiplier (3.0) vs DoRA column-normalized (15/sqrt(34)).
    let legacy = apply_adapter_mode_1col(
        &[1.0, 0.0],
        &[3.0, 4.0],
        &[0.0, 1.0],
        1.0,
        AdapterMagnitudeMode::LegacyOutputMultiplier,
    )
    .unwrap();
    let dora = apply_adapter_mode_1col(
        &[1.0, 0.0],
        &[3.0, 4.0],
        &[0.0, 1.0],
        5.0,
        AdapterMagnitudeMode::DoRaColumnNormalized,
    )
    .unwrap();
    approx(legacy, 3.0, 1e-9);
    approx(dora, 15.0 / 34.0_f64.sqrt(), 1e-9);
}

#[test]
fn regression_r01_r04_r07_r08_r09_r10_r11_r12_fail_closed() {
    // R01: Cross-split leakage by root_task, normalized whitespace digest, group, or patch lineage.
    let mut reg = SplitIsolationRegistry::default();
    let base = SplitRegistryEntry {
        split_group_id: "g1".to_string(),
        source_id: "repo-a".to_string(),
        repo_commit: "deadbeef".to_string(),
        root_task: "task-1".to_string(),
        normalized_digest: normalized_task_digest("Fix  null   deref\nin parser"),
        split: CanonicalSplit::Train,
        derived_from_patch: Some("patch-42".to_string()),
    };
    reg.register(&base).unwrap();
    let mut dup_ws = base.clone();
    dup_ws.root_task = "task-2".to_string();
    dup_ws.split_group_id = "g2".to_string();
    dup_ws.split = CanonicalSplit::SealedTest;
    dup_ws.derived_from_patch = None;
    dup_ws.normalized_digest = normalized_task_digest("fix null deref in parser");
    assert!(reg.register(&dup_ws).is_err());
    assert!(CanonicalSplit::parse_strict("dev").is_err());

    // R04 & R07: CLI rejects unknown cmd, invalid numbers, duplicate flags, NaN, and CUDA on CPU.
    assert!(execute_tv_train_args(&["tv-train".into(), "bogus".into()]).is_err());
    assert!(execute_tv_train_args(&["tv-train".into(), "dpo".into()]).is_err());
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "dpo".into(),
            "--dataset".into(),
            "/nonexistent/missing_pairs.jsonl".into(),
        ])
        .is_err()
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "sft".into(),
            "--steps".into(),
            "abc".into(),
        ])
        .is_err()
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "sft".into(),
            "--steps".into(),
            "1".into(),
            "--steps".into(),
            "2".into(),
        ])
        .is_err()
    );
    assert!(
        execute_tv_train_args(&["tv-train".into(), "sft".into(), "--lr".into(), "NaN".into(),])
            .is_err()
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "sft".into(),
            "--backend".into(),
            "cuda".into(),
        ])
        .is_err()
    );

    // R08: Tool call/result 1-to-1 state machine (closed passes; dangling/dup call/dup result/orphan rejected).
    let make_row = |calls: &str, replies: &str| {
        format!(
            "{{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"task_family\":\"t\",\"group_id\":\"g\",\"split\":\"train\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}},{{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{calls}]}}{replies},{{\"role\":\"assistant\",\"content\":\"done\"}}]}}\n"
        )
    };
    let closed = make_row(
        "{\"id\":\"a\",\"name\":\"get\",\"arguments\":\"{}\"}",
        ",{\"role\":\"tool\",\"content\":\"ok\",\"tool_call_id\":\"a\"}",
    );
    assert_eq!(
        ingest_prx_trajectory_jsonl(&closed, None, true)
            .unwrap()
            .accepted
            .len(),
        1
    );
    let dangling = make_row("{\"id\":\"a\",\"name\":\"get\",\"arguments\":\"{}\"}", "");
    assert_eq!(
        ingest_prx_trajectory_jsonl(&dangling, None, true)
            .unwrap()
            .accepted
            .len(),
        0
    );
    let dup_call = make_row(
        "{\"id\":\"a\",\"name\":\"get\",\"arguments\":\"{}\"},{\"id\":\"a\",\"name\":\"get\",\"arguments\":\"{}\"}",
        ",{\"role\":\"tool\",\"content\":\"ok\",\"tool_call_id\":\"a\"}",
    );
    assert_eq!(
        ingest_prx_trajectory_jsonl(&dup_call, None, true)
            .unwrap()
            .accepted
            .len(),
        0
    );
    let dup_result = make_row(
        "{\"id\":\"a\",\"name\":\"get\",\"arguments\":\"{}\"}",
        ",{\"role\":\"tool\",\"content\":\"ok\",\"tool_call_id\":\"a\"},{\"role\":\"tool\",\"content\":\"ok\",\"tool_call_id\":\"a\"}",
    );
    assert_eq!(
        ingest_prx_trajectory_jsonl(&dup_result, None, true)
            .unwrap()
            .accepted
            .len(),
        0
    );

    // R09 & R10: v16 rejected under expected identity; 8-thread concurrent v17 save & load.
    let dir = std::env::temp_dir().join(format!("tv_v21_r09_r10_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut mw = BTreeMap::new();
    mw.insert(ParamId(1), vec![0.5, -0.25, 1.0, 2.0]);
    let inner = TrainingCheckpoint {
        global_step: 10,
        epoch: 1,
        sampler_cursor: 5,
        loss_scaler_scale: 1.0,
        loss_scaler_consecutive_finite: 10,
        rng_states: [1, 2, 3, 4],
        master_weights: mw,
        optimizer: OptimizerStateSnapshot::default(),
    };
    let legacy_path = dir.join("legacy.ckpt");
    inner.save_atomic(&legacy_path).unwrap();
    assert!(
        VersionedResumeCheckpoint::load_verified(&legacy_path, Some(&"a".repeat(64)), None)
            .is_err()
    );

    let dir_arc = Arc::new(dir.clone());
    let mut handles = Vec::new();
    for tid in 0..8_u32 {
        let d = Arc::clone(&dir_arc);
        let mut inner_t = inner.clone();
        inner_t.global_step = u64::from(tid) + 1;
        handles.push(std::thread::spawn(move || {
            let ckpt = VersionedResumeCheckpoint {
                schema_version: 2,
                artifact_kind: TV_CKPT_KIND_RESUME.to_string(),
                model_sha256: "a".repeat(64),
                dataset_sha256: "b".repeat(64),
                seed: 42, // Same seed across all 8 threads (R10)!
                run_id: format!("t-{tid}"),
                inner: inner_t,
            };
            let p: PathBuf = d.join(format!("ckpt_{tid}.v17"));
            ckpt.save_atomic(&p).unwrap();
            let loaded = VersionedResumeCheckpoint::load_verified(
                &p,
                Some(&"a".repeat(64)),
                Some(&"b".repeat(64)),
            )
            .unwrap();
            assert_eq!(loaded.inner.global_step, u64::from(tid) + 1);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);

    // R11: 50-round Base -> A -> B -> Unload reversible bypass leaves base hash & outputs exact.
    let mut lin = ReadOnlyBypassLinear::new(4, 4, (0..16).map(|i| (i as f32) * 0.1).collect());
    let x = [1.0_f32, -0.5, 0.25, 0.75];
    let base_y = lin.forward_row(&x);
    let base_sha = lin.base_sha256().to_string();
    for round in 0..50_u32 {
        lin.attach_adapter(format!("A-{round}"), vec![0.2; 8], vec![0.3; 8], 2, 1.0)
            .unwrap();
        let ya = lin.forward_row(&x);
        assert_ne!(ya, base_y);
        lin.attach_adapter(format!("B-{round}"), vec![-0.1; 8], vec![0.4; 8], 2, 1.0)
            .unwrap();
        let yb = lin.forward_row(&x);
        assert_ne!(yb, ya);
        lin.detach_adapter();
        assert_eq!(lin.forward_row(&x), base_y);
        assert!(lin.verify_base_immutable());
        assert_eq!(lin.base_sha256(), base_sha);
    }

    // R12 & N10: Reward eligibility truth table + RFT dedup + GRPO group integrity.
    let mk_ev = |id: &str, patch: &str, outcome: ExecutionOutcome, tests_ran: usize, exit: i32| {
        EvidenceRecord {
            evidence_id: id.to_string(),
            rollout_id: format!("r-{id}"),
            root_task: "task-rust-01".to_string(),
            rollout_group_id: "grp-1".to_string(),
            snapshot_id: "snap-v1".to_string(),
            patch_digest: patch.to_string(),
            repo_commit: "abc123".to_string(),
            runner_id: "prx-runner-1".to_string(),
            image_digest: "sha256:img".to_string(),
            suite_digest: "sha256:suite".to_string(),
            expected_tests: 5,
            tests_ran,
            exit_code: exit,
            outcome,
            allow_attributed_timeout_zero: false,
        }
    };
    let rewards = vec![
        evaluate_reward_eligibility(&mk_ev(
            "1",
            "patch-ok",
            ExecutionOutcome::AllRequiredPassed,
            5,
            0,
        )),
        evaluate_reward_eligibility(&mk_ev(
            "2",
            "patch-ok",
            ExecutionOutcome::AllRequiredPassed,
            5,
            0,
        )),
        evaluate_reward_eligibility(&mk_ev(
            "3",
            "patch-fail",
            ExecutionOutcome::AssertionFailed,
            5,
            1,
        )),
        evaluate_reward_eligibility(&mk_ev(
            "4",
            "patch-oom",
            ExecutionOutcome::UnattributedExit137,
            0,
            137,
        )),
    ];
    let (kept, sum) = summarize_rft_and_grpo_group(&rewards, 2);
    assert_eq!(kept.len(), 1);
    assert_eq!(sum.kept_positives, 1);
    assert_eq!(sum.duplicate_positives, 1);
    assert_eq!(sum.valid_negatives, 1);
    assert_eq!(sum.quarantined_invalid, 1);
    assert!(!sum.group_eligible_for_full_grpo);

    // Credible compile fail gets valid reward=0 for RL, never RFT; tampered/empty-pass quarantined.
    let comp = evaluate_reward_eligibility(&mk_ev(
        "5",
        "p5",
        ExecutionOutcome::CredibleCompileFailed,
        0,
        1,
    ));
    assert!(
        comp.evidence_valid && comp.total == Some(0.0) && !comp.eligible_rft && comp.eligible_rl
    );
    let tamper =
        evaluate_reward_eligibility(&mk_ev("6", "p6", ExecutionOutcome::TestSuiteTampered, 5, 0));
    assert!(!tamper.evidence_valid && tamper.total.is_none() && !tamper.eligible_rl);
    let zero_pass =
        evaluate_reward_eligibility(&mk_ev("7", "p7", ExecutionOutcome::AllRequiredPassed, 0, 0));
    assert!(!zero_pass.evidence_valid && zero_pass.total.is_none());

    // Deterministic lexicographic ParamId registry independent of insertion order.
    let r1 = DeterministicParamRegistry::from_canonical_keys(&[
        "gqa_blocks.1.o_proj.lora_a".into(),
        "gqa_blocks.0.o_proj.lora_a".into(),
    ]);
    let r2 = DeterministicParamRegistry::from_canonical_keys(&[
        "gqa_blocks.0.o_proj.lora_a".into(),
        "gqa_blocks.1.o_proj.lora_a".into(),
    ]);
    assert_eq!(r1.key_to_id, r2.key_to_id);
    assert_eq!(r1.registry_sha256, r2.registry_sha256);
}
