//! Quantization, QLoRA, PPO, GRPO, and checkpoint semantic-binding regression batch tests
//! extracted from `pt_v21_batch_tests.rs`.

use crate::execute_tv_train_args;
use crate::rsi_m5_trainers::{
    PpoRewardSource, RealPpoConfig, load_ppo_rewards_jsonl, run_real_ppo_training,
};
use crate::rsi_sft::VersionedResumeCheckpoint;

use super::{approx, write_synthetic_2layer_hf};

#[test]
fn audit_ed6712b_p0_1_p0_2_p0_3_p1_regressions() {
    let dir = std::env::temp_dir().join(format!("tv_audit_ed6712b_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_dir = dir.join("hf");
    write_synthetic_2layer_hf(&model_dir);
    let m_str = model_dir.to_string_lossy().to_string();

    // =========================================================================
    // P1: Safetensors F32 file dtype receipt (must report F32, NEVER fabricate FP16!)
    // =========================================================================
    let rec = tensvode_engine_sdk::compute_model_identity_receipt(
        Some(&model_dir),
        "hf",
        "cpu",
        None,
        Some("audit-dtype"),
    )
    .unwrap();
    assert_eq!(
        rec.quantization, "F32",
        "F32 safetensors must report F32, got {}",
        rec.quantization
    );

    // =========================================================================
    // P0-1: GRPO explicit rollout_id pairing, order invariance, & negative gates
    // =========================================================================
    let ds_fwd = dir.join("d_fwd.jsonl");
    let ds_rev = dir.join("d_rev.jsonl");
    let ds_single = dir.join("d_single.jsonl");
    let ds_no_rid = dir.join("d_no_rid.jsonl");
    let ds_zero_sup = dir.join("d_zero_sup.jsonl");
    let row_ro1 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"rollout_id\":\"ro-1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"patched\"}]}\n";
    let row_ro2 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro-2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"add test\"},{\"role\":\"assistant\",\"content\":\"added\"}]}\n";
    std::fs::write(&ds_fwd, format!("{row_ro1}{row_ro2}")).unwrap();
    std::fs::write(&ds_rev, format!("{row_ro2}{row_ro1}")).unwrap();
    std::fs::write(&ds_single, row_ro1).unwrap();
    std::fs::write(
        &ds_no_rid,
        concat!(
            "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"patched\"}]}\n",
            "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"add test\"},{\"role\":\"assistant\",\"content\":\"added\"}]}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        &ds_zero_sup,
        format!(
            "{row_ro1}{{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro-2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{{\"role\":\"user\",\"content\":\"add test\"}},{{\"role\":\"assistant\",\"content\":\"\"}}]}}\n"
        ),
    )
    .unwrap();

    let ev_1 = "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"ev-1\",\"rollout_id\":\"ro-1\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p1\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":0,\"timed_out\":false},\"attestation\":{\"outcome\":\"AllRequiredPassed\",\"suite_intact\":true}}\n";
    let ev_2 = "{\"schema_version\":\"tv-evidence-v1\",\"run_id\":\"r1\",\"evidence_id\":\"ev-2\",\"rollout_id\":\"ro-2\",\"root_task\":\"task-1\",\"rollout_group_id\":\"grp-1\",\"snapshot_id\":\"snap-1\",\"patch_digest\":\"p2\",\"repo_commit\":\"c1\",\"runner_id\":\"prx\",\"image_digest\":\"img1\",\"suite_digest\":\"s1\",\"expected_tests\":4,\"tests_ran\":4,\"exit\":{\"code\":1,\"timed_out\":false},\"attestation\":{\"outcome\":\"AssertionFailed\",\"suite_intact\":true}}\n";
    let ev_fwd = dir.join("ev_fwd.jsonl");
    let ev_rev = dir.join("ev_rev.jsonl");
    std::fs::write(&ev_fwd, format!("{ev_1}{ev_2}")).unwrap();
    std::fs::write(&ev_rev, format!("{ev_2}{ev_1}")).unwrap();

    // Order invariance: shuffling dataset AND/OR evidence MUST yield bit-identical loss/KL/delta!
    let run_grpo = |ds: &std::path::Path, ev: &std::path::Path| -> String {
        execute_tv_train_args(&[
            "tv-train".into(),
            "grpo".into(),
            "--model".into(),
            m_str.clone(),
            "--steps".into(),
            "2".into(),
            "--dataset".into(),
            ds.to_string_lossy().to_string(),
            "--evidence".into(),
            ev.to_string_lossy().to_string(),
        ])
        .unwrap()
    };
    let out_ff = run_grpo(&ds_fwd, &ev_fwd);
    let out_rf = run_grpo(&ds_rev, &ev_fwd);
    let out_fr = run_grpo(&ds_fwd, &ev_rev);
    let out_rr = run_grpo(&ds_rev, &ev_rev);
    assert!(out_ff.contains("updated=true"), "{out_ff}");
    assert_eq!(out_ff, out_rf, "dataset reversal altered GRPO update!");
    assert_eq!(out_ff, out_fr, "evidence reversal altered GRPO update!");
    assert_eq!(out_ff, out_rr, "both reversals altered GRPO update!");

    // Missing trajectory (2 rewards vs 1 traj), missing rollout_id match, zero-sup traj -> quarantined!
    for bad_ds in [&ds_single, &ds_no_rid, &ds_zero_sup] {
        let out = run_grpo(bad_ds, &ev_fwd);
        assert!(
            out.contains("updated=false") && out.contains("policy_version=1"),
            "expected quarantined group for {}: {out}",
            bad_ds.display()
        );
    }

    // Contradictory timeout+pass, missing suite_intact, duplicate rollout_id, mixed group, partial tests -> quarantined!
    let ev_timeout = dir.join("ev_timeout.jsonl");
    std::fs::write(
        &ev_timeout,
        format!(
            "{}{ev_2}",
            ev_1.replace("\"timed_out\":false", "\"timed_out\":true")
        ),
    )
    .unwrap();
    let ev_no_intact = dir.join("ev_no_intact.jsonl");
    std::fs::write(
        &ev_no_intact,
        format!("{}{ev_2}", ev_1.replace(",\"suite_intact\":true", "")),
    )
    .unwrap();
    let ev_dup = dir.join("ev_dup.jsonl");
    std::fs::write(
        &ev_dup,
        format!(
            "{ev_1}{}",
            ev_2.replace("\"rollout_id\":\"ro-2\"", "\"rollout_id\":\"ro-1\"")
        ),
    )
    .unwrap();
    let ev_mixed = dir.join("ev_mixed.jsonl");
    std::fs::write(
        &ev_mixed,
        format!(
            "{ev_1}{}",
            ev_2.replace("\"root_task\":\"task-1\"", "\"root_task\":\"task-other\"")
                .replace(
                    "\"rollout_group_id\":\"grp-1\"",
                    "\"rollout_group_id\":\"grp-other\""
                )
        ),
    )
    .unwrap();
    let ev_partial = dir.join("ev_partial.jsonl");
    std::fs::write(
        &ev_partial,
        format!(
            "{}{ev_2}",
            ev_1.replace("\"tests_ran\":4", "\"tests_ran\":1")
        ),
    )
    .unwrap();

    for bad_ev in [&ev_timeout, &ev_no_intact, &ev_dup, &ev_mixed, &ev_partial] {
        let out = run_grpo(&ds_fwd, bad_ev);
        assert!(
            out.contains("updated=false") && out.contains("policy_version=1"),
            "expected quarantined GRPO for {}: {out}",
            bad_ev.display()
        );
    }

    // =========================================================================
    // P0-2: Checkpoint semantic binding (Q->O, layer, alpha, missing param/moment, cross-alg)
    // =========================================================================
    let q_out = dir.join("lora_q");
    let q_ckpt = dir.join("q.ck");
    let q_res = execute_tv_train_args(&[
        "tv-train".into(),
        "lora".into(),
        "--model".into(),
        m_str.clone(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--target-layer".into(),
        "multi".into(),
        "--layers".into(),
        "all".into(),
        "--targets".into(),
        "q".into(),
        "--rank".into(),
        "2".into(),
        "--alpha".into(),
        "8".into(),
        "--steps".into(),
        "2".into(),
        "--strict".into(),
        "--out".into(),
        q_out.to_string_lossy().to_string(),
        "--save-ckpt".into(),
        q_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        q_res.contains("start_step=0 steps_executed=2 end_step=2"),
        "{q_res}"
    );

    // Q -> O swap MUST fail closed BEFORE writing any files to swap_out!
    let swap_out = dir.join("lora_swap_o");
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "lora".into(),
            "--model".into(),
            m_str.clone(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--target-layer".into(),
            "multi".into(),
            "--layers".into(),
            "all".into(),
            "--targets".into(),
            "o".into(),
            "--rank".into(),
            "2".into(),
            "--alpha".into(),
            "8".into(),
            "--steps".into(),
            "4".into(),
            "--strict".into(),
            "--out".into(),
            swap_out.to_string_lossy().to_string(),
            "--resume-ckpt".into(),
            q_ckpt.to_string_lossy().to_string(),
        ])
        .is_err()
    );
    assert!(
        !swap_out.exists(),
        "failed cross-target resume must not write output files"
    );

    // Layer change (all -> last-1) & alpha change (8 -> 16) MUST fail closed!
    for (flag, val) in [("--layers", "last-1"), ("--alpha", "16")] {
        let bad_out = dir.join(format!("lora_bad_{val}"));
        let mut cmd = vec![
            "tv-train".into(),
            "lora".into(),
            "--model".into(),
            m_str.clone(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--target-layer".into(),
            "multi".into(),
            "--layers".into(),
            "all".into(),
            "--targets".into(),
            "q".into(),
            "--rank".into(),
            "2".into(),
            "--alpha".into(),
            "8".into(),
            "--steps".into(),
            "4".into(),
            "--out".into(),
            bad_out.to_string_lossy().to_string(),
            "--resume-ckpt".into(),
            q_ckpt.to_string_lossy().to_string(),
        ];
        let pos = cmd.iter().position(|x| x == flag).unwrap();
        cmd[pos + 1] = val.into();
        assert!(
            execute_tv_train_args(&cmd).is_err(),
            "expected fail for {flag}={val}"
        );
        assert!(!bad_out.exists());
    }

    // Corrupted checkpoint missing optimizer moments MUST fail closed!
    let mut loaded_q = VersionedResumeCheckpoint::load_verified(&q_ckpt, None, None).unwrap();
    loaded_q.inner.optimizer.moments.clear();
    let no_mom_ckpt = dir.join("q_no_mom.ck");
    loaded_q.save_atomic(&no_mom_ckpt).unwrap();
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "lora".into(),
            "--model".into(),
            m_str.clone(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--target-layer".into(),
            "multi".into(),
            "--layers".into(),
            "all".into(),
            "--targets".into(),
            "q".into(),
            "--rank".into(),
            "2".into(),
            "--alpha".into(),
            "8".into(),
            "--steps".into(),
            "4".into(),
            "--out".into(),
            dir.join("lora_nomom").to_string_lossy().to_string(),
            "--resume-ckpt".into(),
            no_mom_ckpt.to_string_lossy().to_string(),
        ])
        .is_err()
    );

    // Positive: matching resume 2 -> 4 succeeds cleanly and reports start_step=2 steps_executed=2 end_step=4!
    let q_resumed_out = dir.join("lora_q_resumed");
    let q_res2 = execute_tv_train_args(&[
        "tv-train".into(),
        "lora".into(),
        "--model".into(),
        m_str.clone(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--target-layer".into(),
        "multi".into(),
        "--layers".into(),
        "all".into(),
        "--targets".into(),
        "q".into(),
        "--rank".into(),
        "2".into(),
        "--alpha".into(),
        "8".into(),
        "--steps".into(),
        "4".into(),
        "--strict".into(),
        "--out".into(),
        q_resumed_out.to_string_lossy().to_string(),
        "--resume-ckpt".into(),
        q_ckpt.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(
        q_res2.contains("start_step=2 steps_executed=2 end_step=4"),
        "{q_res2}"
    );

    // =========================================================================
    // P0-3: Strict demo refusal & honest backend reporting (DDP, SFT, LoRA, Inkling, MoE)
    // =========================================================================
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--model".into(),
            "missing".into()
        ])
        .is_err()
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--dataset".into(),
            "missing".into()
        ])
        .is_err()
    );
    assert!(execute_tv_train_args(&["tv-train".into(), "ddp".into()]).is_err());
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ddp".into(),
            "--strict".into(),
            "--demo".into()
        ])
        .is_err()
    );
    let ddp_demo =
        execute_tv_train_args(&["tv-train".into(), "ddp".into(), "--demo".into()]).unwrap();
    assert!(ddp_demo.contains("mode=demo_unverified"), "{ddp_demo}");

    assert!(execute_tv_train_args(&["tv-train".into(), "sft".into(), "--strict".into()]).is_err());
    assert!(execute_tv_train_args(&["tv-train".into(), "lora".into(), "--strict".into()]).is_err());

    let ink = execute_tv_train_args(&[
        "tv-train".into(),
        "inkling".into(),
        "--steps".into(),
        "2".into(),
    ])
    .unwrap();
    assert!(
        ink.contains("mode=synthetic-cpu-inkling") && ink.contains("actual_backend=cpu"),
        "{ink}"
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "inkling".into(),
            "--backend".into(),
            "cuda".into()
        ])
        .is_err()
    );

    let moe = execute_tv_train_args(&[
        "tv-train".into(),
        "moe".into(),
        "--steps".into(),
        "2".into(),
    ])
    .unwrap();
    assert!(
        moe.contains("mode=synthetic-cpu-moe") && moe.contains("actual_backend=cpu"),
        "{moe}"
    );
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "moe".into(),
            "--backend".into(),
            "cuda".into()
        ])
        .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit_v1_1_p0_4_ppo_and_p1_1_qlora_regressions() {
    let dir = std::env::temp_dir().join(format!("tv_audit_v11_ppo_qlora_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model_dir = dir.join("model");
    write_synthetic_2layer_hf(&model_dir);

    let make_ppo_cfg = |reward_source: PpoRewardSource| RealPpoConfig {
        steps: 2,
        lr: 1e-2,
        clip_delta: 0.2,
        beta_kl: 0.05,
        gamma: 0.99,
        gae_lambda: 0.95,
        freeze_actor: false,
        freeze_critic: false,
        max_seq_len: 64,
        seed: 42,
        run_id: "ppo-v11-test".to_string(),
        use_cuda: false,
        reward_source,
    };

    let line1 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s1\",\"rollout_id\":\"ro1\",\"task_family\":\"tf\",\"group_id\":\"g1\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"fix bug\"},{\"role\":\"assistant\",\"content\":\"ok fixed\"}]}\n";
    let line2 = "{\"schema_version\":\"prx-trajectory-v1\",\"sample_id\":\"s2\",\"rollout_id\":\"ro2\",\"task_family\":\"tf\",\"group_id\":\"g2\",\"split\":\"train\",\"messages\":[{\"role\":\"user\",\"content\":\"check test\"},{\"role\":\"assistant\",\"content\":\"test bad\"}]}\n";
    let ds_fwd = dir.join("ds_fwd.jsonl");
    let ds_rev = dir.join("ds_rev.jsonl");
    std::fs::write(&ds_fwd, format!("{line1}{line2}")).unwrap();
    std::fs::write(&ds_rev, format!("{line2}{line1}")).unwrap();

    let rew_pos = dir.join("rew_pos.jsonl");
    let rew_neg = dir.join("rew_neg.jsonl");
    let rew_rev = dir.join("rew_rev.jsonl");
    let rew_t2_mut = dir.join("rew_t2_mut.jsonl");
    std::fs::write(
        &rew_pos,
        "{\"rollout_id\":\"ro1\",\"reward\":30.0}\n{\"rollout_id\":\"ro2\",\"reward\":30.0}\n",
    )
    .unwrap();
    std::fs::write(
        &rew_neg,
        "{\"rollout_id\":\"ro1\",\"reward\":-30.0}\n{\"rollout_id\":\"ro2\",\"reward\":-30.0}\n",
    )
    .unwrap();
    std::fs::write(
        &rew_rev,
        "{\"rollout_id\":\"ro2\",\"reward\":30.0}\n{\"rollout_id\":\"ro1\",\"reward\":30.0}\n",
    )
    .unwrap();
    std::fs::write(
        &rew_t2_mut,
        "{\"rollout_id\":\"ro1\",\"reward\":30.0}\n{\"rollout_id\":\"ro2\",\"reward\":-99.0}\n",
    )
    .unwrap();

    // 1. Bare `--model --dataset` without `--rewards`/`--evidence`/`--demo` MUST fail closed.
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--model".into(),
            model_dir.to_string_lossy().to_string(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
        ])
        .is_err()
    );

    // 2. Conflicting `--model` + `--trajectory nonexistent` MUST fail closed and write ZERO ckpt!
    let bogus_ckpt = dir.join("must_not_exist.ckpt");
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--model".into(),
            model_dir.to_string_lossy().to_string(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--trajectory".into(),
            dir.join("nonexistent_traj.jsonl")
                .to_string_lossy()
                .to_string(),
            "--save-ckpt".into(),
            bogus_ckpt.to_string_lossy().to_string(),
        ])
        .is_err()
    );
    assert!(!bogus_ckpt.exists());

    // 3. `--strict --demo` MUST fail closed.
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "ppo".into(),
            "--model".into(),
            model_dir.to_string_lossy().to_string(),
            "--dataset".into(),
            ds_fwd.to_string_lossy().to_string(),
            "--strict".into(),
            "--demo".into(),
        ])
        .is_err()
    );

    // 4. Positive (+30) vs Negative (-30) real rewards MUST produce DIFFERENT updates & ckpt bytes!
    let ckpt_pos = dir.join("ppo_pos.ckpt");
    let ckpt_neg = dir.join("ppo_neg.ckpt");
    let out_pos = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--rewards".into(),
        rew_pos.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--save-ckpt".into(),
        ckpt_pos.to_string_lossy().to_string(),
    ])
    .unwrap();
    let out_neg = execute_tv_train_args(&[
        "tv-train".into(),
        "ppo".into(),
        "--model".into(),
        model_dir.to_string_lossy().to_string(),
        "--dataset".into(),
        ds_fwd.to_string_lossy().to_string(),
        "--rewards".into(),
        rew_neg.to_string_lossy().to_string(),
        "--steps".into(),
        "2".into(),
        "--save-ckpt".into(),
        ckpt_neg.to_string_lossy().to_string(),
    ])
    .unwrap();
    assert!(out_pos.contains("reward_source=rewards"), "{out_pos}");
    assert!(out_neg.contains("reward_source=rewards"), "{out_neg}");
    let bytes_pos = std::fs::read(&ckpt_pos).unwrap();
    let bytes_neg = std::fs::read(&ckpt_neg).unwrap();
    assert_ne!(
        bytes_pos, bytes_neg,
        "P0-4 regression: +30 and -30 rewards produced identical PPO checkpoints!"
    );

    // 5. Shuffled dataset & rewards MUST produce BIT-IDENTICAL PPO results (order invariance)!
    let rep_fwd = run_real_ppo_training(
        &model_dir,
        &ds_fwd,
        &make_ppo_cfg(load_ppo_rewards_jsonl(&rew_pos).unwrap()),
        None,
        None,
    )
    .unwrap();
    let rep_rev = run_real_ppo_training(
        &model_dir,
        &ds_rev,
        &make_ppo_cfg(load_ppo_rewards_jsonl(&rew_rev).unwrap()),
        None,
        None,
    )
    .unwrap();
    approx(rep_fwd.actor_loss_final, rep_rev.actor_loss_final, 1e-12);
    approx(rep_fwd.critic_loss_final, rep_rev.critic_loss_final, 1e-12);

    // 6. Per-trajectory GAE isolation: mutating ro2 reward from +30 to -99 MUST leave ro1's
    // initial advantages and returns 100% unchanged (diff == 0.0)!
    let rep_t2_mut = run_real_ppo_training(
        &model_dir,
        &ds_fwd,
        &make_ppo_cfg(load_ppo_rewards_jsonl(&rew_t2_mut).unwrap()),
        None,
        None,
    )
    .unwrap();
    assert!(!rep_fwd.first_traj_init_advantages.is_empty());
    assert_eq!(
        rep_fwd.first_traj_init_advantages,
        rep_t2_mut.first_traj_init_advantages
    );
    assert_eq!(
        rep_fwd.first_traj_init_returns,
        rep_t2_mut.first_traj_init_returns
    );
    let _ = PpoRewardSource::DemoFixedUnverified;

    // 7. P1-1 QLoRA strict fail-closed guard.
    assert!(
        execute_tv_train_args(&[
            "tv-train".into(),
            "qlora".into(),
            "--model".into(),
            "/nonexistent".into(),
            "--dataset".into(),
            "/nonexistent".into(),
            "--backend".into(),
            "cuda".into(),
            "--strict".into(),
        ])
        .is_err()
    );
    let qlora_demo = execute_tv_train_args(&["tv-train".into(), "qlora".into()]).unwrap();
    assert!(
        qlora_demo.contains("mode=demo_unverified") && qlora_demo.contains("actual_backend=cpu"),
        "{qlora_demo}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
