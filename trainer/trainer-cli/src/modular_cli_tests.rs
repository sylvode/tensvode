//! Unit and regression tests for `modular_cli` (`B1.01`, `B1.06`, `B1.09`, `TV-08`, `TV-09`,
//! `TV-21`, `TV-28`).

use super::*;
use crate::modular_ablation::{
    BarrierRankComm, EVAL_TIER_COMPACT_SUPERNET, RESUME_CKPT_ARTIFACT_PURPOSE,
    TVMODW01_ARTIFACT_PURPOSE, load_modular_resumable_checkpoint,
    save_modular_resumable_checkpoint, verify_and_load_handoff_bundle,
};
use crate::recover_cli::test_support::build_valid_handoff_evidence_json;
use crate::recover_cli::{build_and_write_handoff_bundle, run_recovery_experiment};
use crate::recover_model_io::write_valid_test_gguf;
use tensvode_distributed_core::SingleProcessComm;
use tensvode_trainer_loop::modular_loop::{
    ModularStage, ModularSupernetTrainer, ModularWeightsSnapshot,
};

fn setup_verified_handoff(root: &Path) -> PathBuf {
    let student = root.join("student.gguf");
    let teacher = root.join("teacher.gguf");
    write_valid_test_gguf(&student, 31, -0.35, 16, 8).unwrap();
    write_valid_test_gguf(&teacher, 62, 0.45, 16, 8).unwrap();
    let rec_recipe = root.join("recover_recipe.json");
    fs::write(
        &rec_recipe,
        r#"{"token_budget":512,"seeds":[11,23],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0}"#,
    )
    .unwrap();
    let run_dir = root.join("recover_run");
    let rep = run_recovery_experiment(&student, &teacher, &rec_recipe, &run_dir).unwrap();
    let ev_path = root.join("handoff_ev.json");
    fs::write(
        &ev_path,
        build_valid_handoff_evidence_json(
            &rep,
            "selected_weights.tvrec",
            &rep.selected_weights_sha256,
        ),
    )
    .unwrap();
    let handoff_dir = root.join("handoff");
    build_and_write_handoff_bundle(&run_dir, &ev_path, &handoff_dir).unwrap();
    handoff_dir
}

#[test]
fn tv_train_handoff_to_modular_supernet_and_unseen_subnet_e2e() {
    let root = std::env::temp_dir().join(format!("tv_modular_cli_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let handoff_dir = setup_verified_handoff(&root);
    let mod_recipe = root.join("modular_recipe.json");
    fs::write(
        &mod_recipe,
        r#"{"supernet_id":"qwen4-modular-b1","seed":99,"steps_adapt":3,"steps_joint":5,"dim":8}"#,
    )
    .unwrap();
    let mod_out = root.join("modular_out");
    let rep = run_modular_supernet_pipeline(&handoff_dir, &mod_recipe, &mod_out).unwrap();
    assert!(rep.supernet_path.exists());
    assert!(rep.supernet_manifest_path.exists());
    assert!(rep.supernet_weights_path.exists());
    assert!(
        rep.supernet_resume_ckpt_path
            .join("resume_meta.json")
            .exists()
    );
    assert!(rep.unseen_subnet_path.exists());
    assert!(rep.unseen_subnet_weights_path.exists());
    assert!(rep.report_path.exists());
    assert_eq!(rep.eval_tier, EVAL_TIER_COMPACT_SUPERNET);
    assert!(rep.ablation_seeds.len() >= 2);
    assert!(rep.s2_final_full_loss <= rep.s0_full_loss + 1e-6);
    assert_eq!(rep.ablation_ranking_status, "ranked");
    assert!(rep.best_ablation_arm.is_some());

    // Verify canonical SupernetSpec roundtrip reload!
    let reloaded = fs::read_to_string(&rep.supernet_path).unwrap();
    let (spec, _idx) = SupernetSpec::from_json_str(&reloaded).unwrap();
    assert_eq!(spec.canonical_sha256(), rep.supernet_sha256);

    // TV-08 Negative 1: Copying ONLY manifest.json without referenced files MUST fail!
    let manifest_only = root.join("manifest_only_handoff");
    fs::create_dir_all(&manifest_only).unwrap();
    fs::copy(
        handoff_dir.join("manifest.json"),
        manifest_only.join("manifest.json"),
    )
    .unwrap();
    assert!(
        run_modular_supernet_pipeline(&manifest_only, &mod_recipe, &root.join("mo_out")).is_err()
    );

    // TV-08 Negative 2: Tampering bundled selected_weights MUST fail on reload!
    let tampered_dir = root.join("tampered_handoff");
    fs::create_dir_all(tampered_dir.join("weights")).unwrap();
    fs::create_dir_all(tampered_dir.join("evidence")).unwrap();
    for f in [
        "manifest.json",
        "checksums.sha256",
        "weights/selected_weights.tvrec",
        "evidence/recovery_summary.json",
        "evidence/handoff_evidence_source.json",
    ] {
        fs::copy(handoff_dir.join(f), tampered_dir.join(f)).unwrap();
    }
    let mut w_bytes = fs::read(tampered_dir.join("weights/selected_weights.tvrec")).unwrap();
    w_bytes[12] ^= 0xff;
    fs::write(tampered_dir.join("weights/selected_weights.tvrec"), w_bytes).unwrap();
    assert!(
        run_modular_supernet_pipeline(&tampered_dir, &mod_recipe, &root.join("tamp_out")).is_err()
    );

    // TV-28: Multi-rank CPU + ExpertParallelEngine (--world-size 2 --ep-size 2) succeeds with
    // disjoint per-rank expert ownership sets covering ALL experts!
    let dist_out = root.join("modular_dist_out");
    let dist_cli = run_modular_cli(&[
        "tv-train".into(),
        "modular".into(),
        "--handoff".into(),
        handoff_dir.to_string_lossy().to_string(),
        "--recipe".into(),
        mod_recipe.to_string_lossy().to_string(),
        "--out".into(),
        dist_out.to_string_lossy().to_string(),
        "--backend".into(),
        "cpu".into(),
        "--world-size".into(),
        "2".into(),
        "--ep-size".into(),
        "2".into(),
    ])
    .unwrap();
    assert!(dist_cli.contains("world_size=2"), "{dist_cli}");
    assert!(dist_cli.contains("ep_size=2"), "{dist_cli}");
    assert!(dist_cli.contains("ctx_baseline=1048576"), "{dist_cli}");

    let dist_mesh = CudaDistributedMeshConfig {
        world_size: 2,
        dp_size: 2,
        cp_size: 1,
        tp_size: 1,
        ep_size: 2,
        rank: 0,
        nccl_unique_id: None,
        context_baseline_tokens: DEFAULT_CONTEXT_BASELINE_TOKENS,
    };
    let ep_rep = run_modular_supernet_pipeline_distributed(
        &handoff_dir,
        &mod_recipe,
        &root.join("modular_ep_rep"),
        "cpu",
        &dist_mesh,
    )
    .unwrap();
    assert_eq!(ep_rep.ep_rank_expert_ownership.len(), 2);
    let r0_set: BTreeSet<usize> = ep_rep.ep_rank_expert_ownership[0].iter().copied().collect();
    let r1_set: BTreeSet<usize> = ep_rep.ep_rank_expert_ownership[1].iter().copied().collect();
    assert!(!r0_set.is_empty() && !r1_set.is_empty());
    assert!(r0_set.is_disjoint(&r1_set));
    assert_eq!(r0_set.len() + r1_set.len(), 4);
    assert!(ep_rep.ep_routed_tokens_per_rank.iter().all(|&c| c > 0));

    // TV-28 Negative: modular --tp-size 2 and --cp-size 2 MUST fail closed with Unsupported!
    let tp_err = run_modular_cli(&[
        "tv-train".into(),
        "modular".into(),
        "--handoff".into(),
        handoff_dir.to_string_lossy().to_string(),
        "--recipe".into(),
        mod_recipe.to_string_lossy().to_string(),
        "--out".into(),
        root.join("tp_out").to_string_lossy().to_string(),
        "--world-size".into(),
        "2".into(),
        "--tp-size".into(),
        "2".into(),
    ]);
    assert!(
        matches!(tp_err, Err(CoreError::Unsupported(_))),
        "{tp_err:?}"
    );

    let cp_err = run_modular_cli(&[
        "tv-train".into(),
        "modular".into(),
        "--handoff".into(),
        handoff_dir.to_string_lossy().to_string(),
        "--recipe".into(),
        mod_recipe.to_string_lossy().to_string(),
        "--out".into(),
        root.join("cp_out").to_string_lossy().to_string(),
        "--world-size".into(),
        "2".into(),
        "--cp-size".into(),
        "2".into(),
    ]);
    assert!(
        matches!(cp_err, Err(CoreError::Unsupported(_))),
        "{cp_err:?}"
    );

    // Live multi-GPU CUDA+NCCL test: executes real 2-GPU NCCL modular training when >= 2 live
    // NVIDIA GPUs + libnccl.so.2 are present, and MUST fail closed otherwise (and on > available GPUs).
    let (cuda_live, gpu_cnt, nccl_live) = crate::rsi_cuda_ddp::probe_live_cuda_nccl_status();
    let cuda_res = run_modular_cli(&[
        "tv-train".into(),
        "modular".into(),
        "--handoff".into(),
        handoff_dir.to_string_lossy().to_string(),
        "--recipe".into(),
        mod_recipe.to_string_lossy().to_string(),
        "--out".into(),
        root.join("cuda_out").to_string_lossy().to_string(),
        "--backend".into(),
        "cuda".into(),
        "--world-size".into(),
        "2".into(),
        "--ep-size".into(),
        "2".into(),
    ]);
    if cfg!(feature = "cuda") && cuda_live && gpu_cnt >= 2 && nccl_live {
        let cuda_ok = cuda_res.unwrap();
        assert!(cuda_ok.contains("backend=cuda-nccl-modular"), "{cuda_ok}");
        assert!(cuda_ok.contains("world_size=2 ep_size=2"), "{cuda_ok}");
        assert!(cuda_ok.contains("nccl_sync_calls="), "{cuda_ok}");
        assert!(!cuda_ok.contains("nccl_sync_calls=0 "), "{cuda_ok}");
        let over_gpu = run_modular_cli(&[
            "tv-train".into(),
            "modular".into(),
            "--handoff".into(),
            handoff_dir.to_string_lossy().to_string(),
            "--recipe".into(),
            mod_recipe.to_string_lossy().to_string(),
            "--out".into(),
            root.join("cuda_over").to_string_lossy().to_string(),
            "--backend".into(),
            "cuda".into(),
            "--world-size".into(),
            "64".into(),
            "--ep-size".into(),
            "2".into(),
        ]);
        assert!(
            matches!(over_gpu, Err(CoreError::Unsupported(_))),
            "{over_gpu:?}"
        );
    } else {
        assert!(
            matches!(cuda_res, Err(CoreError::Unsupported(_))),
            "{cuda_res:?}"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv09_steps_weights_budget_fresh_reload_and_missing_arm_refusal() {
    let root = std::env::temp_dir().join(format!("tv09_modular_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let handoff_dir = setup_verified_handoff(&root);

    // 1. 1 step vs 10 steps MUST produce DIFFERENT trained weight files & DIFFERENT manifests!
    let r1 = root.join("r1.json");
    let r10 = root.join("r10.json");
    fs::write(
        &r1,
        r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":1,"steps_joint":1,"dim":8,"unique_train_tokens":2048}"#,
    )
    .unwrap();
    fs::write(
        &r10,
        r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":2,"steps_joint":10,"dim":8,"unique_train_tokens":2048}"#,
    )
    .unwrap();
    let out1 = root.join("out1");
    let out10 = root.join("out10");
    let rep1 = run_modular_supernet_pipeline(&handoff_dir, &r1, &out1).unwrap();
    let rep10 = run_modular_supernet_pipeline(&handoff_dir, &r10, &out10).unwrap();

    assert_ne!(rep1.supernet_weights_sha256, rep10.supernet_weights_sha256);
    assert_ne!(
        rep1.unseen_subnet_weights_sha256,
        rep10.unseen_subnet_weights_sha256
    );
    assert_ne!(
        fs::read_to_string(&rep1.supernet_manifest_path).unwrap(),
        fs::read_to_string(&rep10.supernet_manifest_path).unwrap()
    );
    assert_ne!(
        fs::read_to_string(&rep1.unseen_subnet_path).unwrap(),
        fs::read_to_string(&rep10.unseen_subnet_path).unwrap()
    );

    // 2. Fresh reload from output directory reproduces bit-exact supernet & unseen outputs!
    let probe = vec![0.3_f32; 8];
    let (full_a, super_u_a, ext_u_a, sha_s, sha_u) =
        reload_and_eval_modular_outputs(&out10, &probe).unwrap();
    assert_eq!(sha_s, rep10.supernet_weights_sha256);
    assert_eq!(sha_u, rep10.unseen_subnet_weights_sha256);
    assert_eq!(super_u_a, ext_u_a);
    assert_eq!(full_a.len(), 8);

    // 3. Budget of 1 token / 1 FLOP MUST stop at 0 steps & change executed tokens/report!
    let r_tiny = root.join("r_tiny.json");
    fs::write(
        &r_tiny,
        r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":2,"steps_joint":10,"dim":8,"unique_train_tokens":1,"total_compute_flops":1}"#,
    )
    .unwrap();
    let rep_tiny =
        run_modular_supernet_pipeline(&handoff_dir, &r_tiny, &root.join("out_tiny")).unwrap();
    assert!(rep_tiny.budget_exhausted);
    assert_eq!(rep_tiny.actual_tokens_consumed, 0);
    assert_eq!(rep_tiny.steps_adapt_executed, 0);
    assert_eq!(rep_tiny.steps_joint_executed, 0);
    assert_eq!(rep_tiny.ablation_ranking_status, "refused_incomplete_arms");
    assert!(rep_tiny.best_ablation_arm.is_none());

    // 4. Missing arm MUST be reported as `missing` and REFUSE ranking!
    let r_miss = root.join("r_miss.json");
    fs::write(
        &r_miss,
        r#"{"supernet_id":"sn-tv09","seed":77,"steps_adapt":2,"steps_joint":4,"dim":8,"missing_arms":["M3"]}"#,
    )
    .unwrap();
    let rep_miss =
        run_modular_supernet_pipeline(&handoff_dir, &r_miss, &root.join("out_miss")).unwrap();
    assert_eq!(rep_miss.ablation_ranking_status, "refused_incomplete_arms");
    assert!(rep_miss.best_ablation_arm.is_none());
    let m3 = rep_miss
        .measured_arms
        .iter()
        .find(|a| a.arm == AblationArm::M3SubnetSampling)
        .unwrap();
    assert_eq!(m3.status, "missing");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv09_compact_eval_tier_multiseed_real_counters_kd_and_structural_bridge() {
    let root = std::env::temp_dir().join(format!("tv09_multiseed_kd_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let handoff_dir = setup_verified_handoff(&root);

    // Claiming full_model_eval on the compact supernet validator MUST fail closed!
    let r_full_claim = root.join("r_full_claim.json");
    fs::write(
        &r_full_claim,
        r#"{"supernet_id":"sn-tv09-full","eval_tier":"full_model_eval","seed":17,"steps_adapt":2,"steps_joint":3,"dim":8}"#,
    )
    .unwrap();
    assert!(matches!(
        run_modular_supernet_pipeline(&handoff_dir, &r_full_claim, &root.join("out_bad_tier")),
        Err(CoreError::Unsupported(_))
    ));

    // Single seed in ablation_seeds MUST be rejected (TV-09 requires >= 2 seeds per arm)!
    let r_one_seed = root.join("r_one_seed.json");
    fs::write(
        &r_one_seed,
        r#"{"supernet_id":"sn-tv09-1s","seed":17,"ablation_seeds":[17],"steps_adapt":2,"steps_joint":3,"dim":8}"#,
    )
    .unwrap();
    assert!(
        run_modular_supernet_pipeline(&handoff_dir, &r_one_seed, &root.join("out_1s")).is_err()
    );

    // Run full M0..M6 suite with >= 2 seeds on the same frozen train/dev split!
    let r_suite = root.join("r_suite.json");
    fs::write(
        &r_suite,
        r#"{
  "supernet_id": "sn-tv09-suite",
  "eval_tier": "compact_supernet_validation",
  "seed": 17,
  "ablation_seeds": [17, 29],
  "steps_adapt": 2,
  "steps_joint": 4,
  "dim": 8,
  "unique_train_tokens": 4096,
  "ablation_arms": ["M0", "M1", "M2", "M3", "M4", "M5a", "M5b", "M6"]
}"#,
    )
    .unwrap();
    let out_suite = root.join("out_suite");
    let rep = run_modular_supernet_pipeline(&handoff_dir, &r_suite, &out_suite).unwrap();
    assert_eq!(rep.eval_tier, EVAL_TIER_COMPACT_SUPERNET);
    assert_eq!(rep.ablation_seeds, vec![17, 29]);
    assert_eq!(rep.ablation_ranking_status, "ranked");
    assert!(rep.best_ablation_arm.is_some());

    let report_json = fs::read_to_string(&rep.report_path).unwrap();
    assert!(report_json.contains("\"eval_tier\": \"compact_supernet_validation\""));
    assert!(report_json.contains("\"is_full_model_eval\": false"));
    assert!(report_json.contains("\"weights_artifact_purpose\": \"inference_or_warm_start_only\""));
    assert!(
        report_json
            .contains("\"supernet_resume_ckpt_purpose\": \"full_resumable_training_checkpoint\"")
    );

    let sm_json = fs::read_to_string(&rep.supernet_manifest_path).unwrap();
    assert!(sm_json.contains(TVMODW01_ARTIFACT_PURPOSE));
    assert!(sm_json.contains(RESUME_CKPT_ARTIFACT_PURPOSE));
    let sub_json = fs::read_to_string(&rep.unseen_subnet_path).unwrap();
    assert!(sub_json.contains(TVMODW01_ARTIFACT_PURPOSE));

    let find_arm = |arm: AblationArm| {
        rep.measured_arms
            .iter()
            .find(|a| a.arm == arm)
            .cloned()
            .unwrap()
    };
    let m0 = find_arm(AblationArm::M0PostHocPrune);
    let m3 = find_arm(AblationArm::M3SubnetSampling);
    let m4 = find_arm(AblationArm::M4FrozenTeacherKd);
    let m5a = find_arm(AblationArm::M5aBridge);
    let m5b = find_arm(AblationArm::M5bBudgetRouter);
    let m6 = find_arm(AblationArm::M6Combined);

    // Every arm executed >= 2 seeds with distinct per-seed trained weights!
    for arm in [&m0, &m3, &m4, &m5a, &m5b, &m6] {
        assert_eq!(arm.status, "measured");
        assert_eq!(arm.seed_count, 2);
        assert_eq!(arm.seed_runs.len(), 2);
        assert_ne!(
            arm.seed_runs[0].weights_sha256,
            arm.seed_runs[1].weights_sha256
        );
        assert_eq!(
            arm.actual_tokens_consumed,
            arm.seed_runs[0].actual_tokens_consumed + arm.seed_runs[1].actual_tokens_consumed
        );
        assert_eq!(
            arm.actual_compute_flops,
            arm.seed_runs[0].actual_compute_flops + arm.seed_runs[1].actual_compute_flops
        );
    }

    // Real loop-counted FLOPs reflect genuine algorithmic work (not constant formula estimates!):
    assert!(
        m0.actual_compute_flops < m3.actual_compute_flops,
        "M0 ({}) should execute fewer FLOPs than multi-subnet M3 ({})",
        m0.actual_compute_flops,
        m3.actual_compute_flops
    );
    assert!(
        m3.actual_compute_flops < m4.actual_compute_flops,
        "M3 ({}) should execute fewer FLOPs than frozen-teacher-KD M4 ({})",
        m3.actual_compute_flops,
        m4.actual_compute_flops
    );
    assert!(
        m4.actual_compute_flops < m5a.actual_compute_flops,
        "M4 ({}) should execute fewer FLOPs than structural-bridge M5a ({})",
        m4.actual_compute_flops,
        m5a.actual_compute_flops
    );
    assert!(
        m5a.actual_compute_flops < m6.actual_compute_flops,
        "M5a ({}) should execute fewer FLOPs than combined M6 ({})",
        m5a.actual_compute_flops,
        m6.actual_compute_flops
    );

    // Genuine algorithmic/structural distinctions:
    assert!(!m3.uses_frozen_teacher_kd);
    assert!(m3.kd_kl_loss.is_none());
    assert!(m4.uses_frozen_teacher_kd);
    assert!(m4.kd_kl_loss.is_some());
    assert_ne!(
        m3.seed_runs[0].weights_sha256, m4.seed_runs[0].weights_sha256,
        "M4 frozen-teacher KL distillation MUST produce distinct weights from M3"
    );

    assert!(m5a.structural_bridge_rank.is_some());
    assert!(m5a.seed_runs[0].structural_bridge_grad_l2.unwrap() > 0.0);
    assert_ne!(
        m4.seed_runs[0].weights_sha256, m5a.seed_runs[0].weights_sha256,
        "M5a structural low-rank bridge MUST produce distinct weights from M4"
    );

    assert!(m5b.budget_router_enabled);
    assert!(m5b.seed_runs[0].router_budget_penalty.unwrap() >= 0.0);
    assert_ne!(
        m4.seed_runs[0].weights_sha256, m5b.seed_runs[0].weights_sha256,
        "M5b budget-aware router MUST produce distinct weights from M4"
    );

    assert!(m6.uses_frozen_teacher_kd);
    assert!(m6.structural_bridge_rank.is_some());
    assert!(m6.budget_router_enabled);
    assert_ne!(
        m5a.seed_runs[0].weights_sha256,
        m6.seed_runs[0].weights_sha256
    );
    assert_ne!(
        m5b.seed_runs[0].weights_sha256,
        m6.seed_runs[0].weights_sha256
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv21_two_rank_opposing_gradients_match_single_process_combined_batch_and_reload_step() {
    let topo = CheckpointTopology {
        dp_size: 2,
        tp_size: 1,
        cp_size: 1,
        rank: 0,
    };
    let base_trainer = ModularSupernetTrainer::try_new(
        ModularStage::S2JointSubnets,
        4,
        8,
        55,
        topo,
        "g-tv21",
        "p-tv21",
        "d-tv21",
    )
    .unwrap();
    let subnets = vec![
        ActiveSubnetConfig {
            subnet_id: "full".to_string(),
            expert_ids: vec![0, 1, 2, 3],
            loss_weight: 1.0,
        },
        ActiveSubnetConfig {
            subnet_id: "sub01".to_string(),
            expert_ids: vec![0, 1],
            loss_weight: 0.5,
        },
    ];
    let x0 = vec![0.8_f32; 8];
    let y0 = vec![1.5_f32; 8];
    let x1 = vec![0.8_f32; 8];
    let y1 = vec![-2.5_f32; 8];

    // Single-process combined-batch reference (3 steps)
    let mut ref_t = base_trainer.clone();
    let single_comm = SingleProcessComm;
    let combined_batch: Vec<(&[f32], &[f32])> = vec![(&x0, &y0), (&x1, &y1)];
    for _ in 0..3 {
        let sg = ref_t
            .compute_batch_step_gradients(&combined_batch, &subnets, None)
            .unwrap();
        let red = ref_t
            .reduce_step_gradients_with_comm(&sg, &single_comm)
            .unwrap();
        let _ = ref_t.apply_reduced_gradients(&red).unwrap();
    }

    // 2-rank distributed run via BarrierRankComm (each rank sees ONLY its own sample!)
    let comms = BarrierRankComm::create_world(2);
    let rank_trainers: Vec<ModularSupernetTrainer> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (r, comm) in comms.into_iter().enumerate() {
            let mut rt = base_trainer.clone();
            rt.topology.rank = r;
            let (rx, ry) = if r == 0 {
                (x0.clone(), y0.clone())
            } else {
                (x1.clone(), y1.clone())
            };
            let subs = subnets.clone();
            hs.push(s.spawn(move || {
                for _ in 0..3 {
                    let sg = rt
                        .compute_batch_step_gradients(&[(&rx, &ry)], &subs, None)
                        .unwrap();
                    let red = rt.reduce_step_gradients_with_comm(&sg, &comm).unwrap();
                    let _ = rt.apply_reduced_gradients(&red).unwrap();
                }
                rt
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Verify exact parity (`max_diff < 1e-5`) against combined-batch single-process reference!
    let mut max_diff = 0.0_f64;
    for (pid, ref_w) in &ref_t.params {
        let r0_w = &rank_trainers[0].params[pid];
        let r1_w = &rank_trainers[1].params[pid];
        assert_eq!(r0_w, r1_w, "rank 0 and rank 1 diverged on {pid:?}");
        for (&a, &b) in ref_w.iter().zip(r0_w.iter()) {
            max_diff = max_diff.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    assert!(
        max_diff < 1e-5,
        "2-rank reduced-gradient parity failed: max_diff={max_diff}"
    );

    // Negative control: skipping reduction (rank 0 steps on x0 alone) breaks parity!
    let mut no_red_t = base_trainer.clone();
    for _ in 0..3 {
        let sg = no_red_t
            .compute_batch_step_gradients(&[(&x0, &y0)], &subnets, None)
            .unwrap();
        let red = no_red_t
            .reduce_step_gradients_with_comm(&sg, &single_comm)
            .unwrap();
        let _ = no_red_t.apply_reduced_gradients(&red).unwrap();
    }
    let mut no_red_diff = 0.0_f64;
    for (pid, ref_w) in &ref_t.params {
        for (&a, &b) in ref_w.iter().zip(no_red_t.params[pid].iter()) {
            no_red_diff = no_red_diff.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    assert!(
        no_red_diff > 1e-3,
        "unreduced single-shard step should diverge from combined reference, diff={no_red_diff}"
    );

    // TV-21 Separation: save BOTH full resumable checkpoint (`supernet_resume_ckpt/`) AND
    // inference/warm-start-only `TVMODW01` snapshot after step 3, then compare step 4 against
    // UNINTERRUPTED 4-step `ref_t` (NEVER resetting `ref_t`'s optimizer)!
    let root = std::env::temp_dir().join(format!("tv21_resume_vs_tvmodw_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let ckpt_dir = root.join("supernet_resume_ckpt");
    let tvmodw_path = root.join("supernet_weights.tvmodw");

    let _ = save_modular_resumable_checkpoint(&rank_trainers[0], 55, &ckpt_dir).unwrap();
    let _ = rank_trainers[0]
        .export_weights_snapshot()
        .save_to_path(&tvmodw_path)
        .unwrap();

    // Uninterrupted step 4 on reference trainer (retains live AdamW moments!)
    let mut uninterrupted_ref = ref_t;
    let sg_u = uninterrupted_ref
        .compute_batch_step_gradients(&combined_batch, &subnets, None)
        .unwrap();
    let red_u = uninterrupted_ref
        .reduce_step_gradients_with_comm(&sg_u, &single_comm)
        .unwrap();
    let _ = uninterrupted_ref.apply_reduced_gradients(&red_u).unwrap();

    // 1. Reload FULL resumable checkpoint -> take step 4 -> MUST match uninterrupted step 4 (`<= 1e-6`)!
    let (mut resumed_full, restored_seed) = load_modular_resumable_checkpoint(&ckpt_dir).unwrap();
    assert_eq!(restored_seed, 55);
    assert_eq!(resumed_full.global_step, 3);
    assert!(!resumed_full.optimizer.moments.is_empty());
    let sg_f = resumed_full
        .compute_batch_step_gradients(&combined_batch, &subnets, None)
        .unwrap();
    let red_f = resumed_full
        .reduce_step_gradients_with_comm(&sg_f, &single_comm)
        .unwrap();
    let _ = resumed_full.apply_reduced_gradients(&red_f).unwrap();
    assert_eq!(resumed_full.global_step, uninterrupted_ref.global_step);
    assert_eq!(
        resumed_full.sampler_cursor,
        uninterrupted_ref.sampler_cursor
    );

    let mut full_ckpt_diff = 0.0_f64;
    for (pid, wu) in &uninterrupted_ref.params {
        for (&a, &b) in wu.iter().zip(resumed_full.params[pid].iter()) {
            full_ckpt_diff = full_ckpt_diff.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    assert!(
        full_ckpt_diff <= 1e-6,
        "full resumable checkpoint step-4 parity failed against uninterrupted run: diff={full_ckpt_diff}"
    );

    // 2. Reload `TVMODW01` (`inference_or_warm_start_only`): step-3 params are bit-identical for
    //    inference, optimizer moments are reset (warm-start), so step 4 diverges from uninterrupted
    //    AdamW continuation as documented!
    let reloaded_snap = ModularWeightsSnapshot::load_from_path(&tvmodw_path).unwrap();
    let mut warm_start_t = ModularSupernetTrainer::from_weights_snapshot(reloaded_snap).unwrap();
    assert_eq!(warm_start_t.params, rank_trainers[0].params);
    assert!(warm_start_t.optimizer.moments.is_empty());
    let sg_w = warm_start_t
        .compute_batch_step_gradients(&combined_batch, &subnets, None)
        .unwrap();
    let red_w = warm_start_t
        .reduce_step_gradients_with_comm(&sg_w, &single_comm)
        .unwrap();
    let _ = warm_start_t.apply_reduced_gradients(&red_w).unwrap();
    let mut tvmodw_vs_uninterrupted = 0.0_f64;
    for (pid, wu) in &uninterrupted_ref.params {
        for (&a, &b) in wu.iter().zip(warm_start_t.params[pid].iter()) {
            tvmodw_vs_uninterrupted =
                tvmodw_vs_uninterrupted.max((f64::from(a) - f64::from(b)).abs());
        }
    }
    assert!(
        tvmodw_vs_uninterrupted > 1e-5,
        "TVMODW01 warm-start (empty AdamW moments) is expected to differ from uninterrupted step 4; diff={tvmodw_vs_uninterrupted}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv08_consumer_rejects_cross_teacher_swap_and_unverified_license_even_with_valid_checksums() {
    let root = std::env::temp_dir().join(format!("tv08_mod_consumer_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let student = root.join("student.gguf");
    let teacher_a = root.join("teacher_a.gguf");
    let teacher_b = root.join("teacher_b.gguf");
    write_valid_test_gguf(&student, 10, -0.3, 16, 8).unwrap();
    write_valid_test_gguf(&teacher_a, 20, 0.4, 16, 8).unwrap();
    write_valid_test_gguf(&teacher_b, 30, -0.7, 16, 8).unwrap();

    let rec_recipe = root.join("rec.json");
    fs::write(
        &rec_recipe,
        r#"{"token_budget":512,"seeds":[11],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0}"#,
    )
    .unwrap();
    let run_a = root.join("run_a");
    let run_b = root.join("run_b");
    let rep_a = run_recovery_experiment(&student, &teacher_a, &rec_recipe, &run_a).unwrap();
    let rep_b = run_recovery_experiment(&student, &teacher_b, &rec_recipe, &run_b).unwrap();

    let ev_a = root.join("ev_a.json");
    fs::write(
        &ev_a,
        build_valid_handoff_evidence_json(
            &rep_a,
            "selected_weights.tvrec",
            &rep_a.selected_weights_sha256,
        ),
    )
    .unwrap();
    let handoff_a = root.join("handoff_a");
    build_and_write_handoff_bundle(&run_a, &ev_a, &handoff_a).unwrap();
    assert!(verify_and_load_handoff_bundle(&handoff_a, true).is_ok());

    // Simulate an attacker manually forging a handoff bundle whose checksums.sha256 are self-consistent
    // AND manifest/evidence point to Run B's weights SHA while recovery_summary.json belongs to Run A!
    let forged = root.join("forged_ab");
    for sub in ["weights", "evidence"] {
        fs::create_dir_all(forged.join(sub)).unwrap();
    }
    let w_b_bytes = fs::read(run_b.join("selected_weights.tvrec")).unwrap();
    fs::write(forged.join("weights/selected_weights.tvrec"), &w_b_bytes).unwrap();
    let sum_a_bytes = fs::read(handoff_a.join("evidence/recovery_summary.json")).unwrap();
    fs::write(forged.join("evidence/recovery_summary.json"), &sum_a_bytes).unwrap();
    let forged_ev = fs::read_to_string(handoff_a.join("evidence/handoff_evidence_source.json"))
        .unwrap()
        .replace(
            &rep_a.selected_weights_sha256,
            &rep_b.selected_weights_sha256,
        );
    fs::write(
        forged.join("evidence/handoff_evidence_source.json"),
        forged_ev.as_bytes(),
    )
    .unwrap();
    let forged_ev_sha = sha256_hex(forged_ev.as_bytes());
    let orig_ev_sha =
        sha256_hex(&fs::read(handoff_a.join("evidence/handoff_evidence_source.json")).unwrap());
    let forged_manifest = fs::read_to_string(handoff_a.join("manifest.json"))
        .unwrap()
        .replace(
            &rep_a.selected_weights_sha256,
            &rep_b.selected_weights_sha256,
        )
        .replace(&orig_ev_sha, &forged_ev_sha);
    fs::write(forged.join("manifest.json"), forged_manifest.as_bytes()).unwrap();
    let forged_checksums = format!(
        "{}  manifest.json\n{}  weights/selected_weights.tvrec\n{}  evidence/recovery_summary.json\n{}  evidence/handoff_evidence_source.json\n",
        sha256_hex(forged_manifest.as_bytes()),
        sha256_hex(&w_b_bytes),
        sha256_hex(&sum_a_bytes),
        forged_ev_sha
    );
    fs::write(forged.join("checksums.sha256"), forged_checksums).unwrap();
    assert!(
        verify_and_load_handoff_bundle(&forged, true).is_err(),
        "consumer verify_and_load_handoff_bundle MUST reject cross-teacher forged bundle"
    );

    // Simulate a forged bundle whose bundled evidence has `"license_source": "unverified"` even though
    // manifest.json claims `license_training: true` and checksums.sha256 are rewritten!
    let unlic = root.join("forged_unlic");
    for sub in ["weights", "evidence"] {
        fs::create_dir_all(unlic.join(sub)).unwrap();
    }
    let w_a_bytes = fs::read(handoff_a.join("weights/selected_weights.tvrec")).unwrap();
    fs::write(unlic.join("weights/selected_weights.tvrec"), &w_a_bytes).unwrap();
    fs::write(unlic.join("evidence/recovery_summary.json"), &sum_a_bytes).unwrap();
    let bad_lic_ev = fs::read_to_string(handoff_a.join("evidence/handoff_evidence_source.json"))
        .unwrap()
        .replace("\"verified_apache_2_0\"", "\"unverified\"");
    fs::write(
        unlic.join("evidence/handoff_evidence_source.json"),
        bad_lic_ev.as_bytes(),
    )
    .unwrap();
    let bad_lic_ev_sha = sha256_hex(bad_lic_ev.as_bytes());
    let unlic_manifest = fs::read_to_string(handoff_a.join("manifest.json"))
        .unwrap()
        .replace(&orig_ev_sha, &bad_lic_ev_sha);
    fs::write(unlic.join("manifest.json"), unlic_manifest.as_bytes()).unwrap();
    let unlic_checksums = format!(
        "{}  manifest.json\n{}  weights/selected_weights.tvrec\n{}  evidence/recovery_summary.json\n{}  evidence/handoff_evidence_source.json\n",
        sha256_hex(unlic_manifest.as_bytes()),
        sha256_hex(&w_a_bytes),
        sha256_hex(&sum_a_bytes),
        bad_lic_ev_sha
    );
    fs::write(unlic.join("checksums.sha256"), unlic_checksums).unwrap();
    assert!(
        verify_and_load_handoff_bundle(&unlic, true).is_err(),
        "consumer verify_and_load_handoff_bundle MUST reject unverified license evidence"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv28_modular_ep_disjoint_expert_ownership_parity_and_tp_cp_fail_closed() {
    let root = std::env::temp_dir().join(format!("tv28_mod_ep_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let handoff_dir = setup_verified_handoff(&root);
    let recipe = root.join("recipe.json");
    fs::write(
        &recipe,
        r#"{"supernet_id":"sn-tv28","seed":41,"steps_adapt":2,"steps_joint":3,"dim":8,"unique_train_tokens":4096}"#,
    )
    .unwrap();

    let tp_mesh = CudaDistributedMeshConfig {
        world_size: 2,
        rank: 0,
        dp_size: 1,
        cp_size: 1,
        tp_size: 2,
        ep_size: 1,
        context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_unique_id: None,
    };
    assert!(matches!(
        run_modular_supernet_pipeline_distributed(
            &handoff_dir,
            &recipe,
            &root.join("out_tp"),
            "cpu",
            &tp_mesh,
        ),
        Err(CoreError::Unsupported(_))
    ));
    let cp_mesh = CudaDistributedMeshConfig {
        world_size: 2,
        rank: 0,
        dp_size: 1,
        cp_size: 2,
        tp_size: 1,
        ep_size: 1,
        context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_unique_id: None,
    };
    assert!(matches!(
        run_modular_supernet_pipeline_distributed(
            &handoff_dir,
            &recipe,
            &root.join("out_cp"),
            "cpu",
            &cp_mesh,
        ),
        Err(CoreError::Unsupported(_))
    ));

    let ep_mesh = CudaDistributedMeshConfig {
        world_size: 2,
        rank: 0,
        dp_size: 2,
        cp_size: 1,
        tp_size: 1,
        ep_size: 2,
        context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_unique_id: None,
    };
    let dp_mesh = CudaDistributedMeshConfig {
        world_size: 2,
        rank: 0,
        dp_size: 2,
        cp_size: 1,
        tp_size: 1,
        ep_size: 1,
        context_baseline_tokens: crate::rsi_cuda_ddp::DEFAULT_CONTEXT_BASELINE_TOKENS,
        nccl_unique_id: None,
    };
    let out_ep = root.join("out_ep");
    let out_dp = root.join("out_dp");
    let rep_ep =
        run_modular_supernet_pipeline_distributed(&handoff_dir, &recipe, &out_ep, "cpu", &ep_mesh)
            .unwrap();
    let rep_dp =
        run_modular_supernet_pipeline_distributed(&handoff_dir, &recipe, &out_dp, "cpu", &dp_mesh)
            .unwrap();

    assert_eq!(rep_ep.requested_topology, rep_ep.actual_topology);
    assert_eq!(rep_ep.actual_topology.ep_size, 2);
    assert_eq!(rep_dp.requested_topology, rep_dp.actual_topology);
    assert_eq!(rep_dp.actual_topology.dp_size, 2);
    assert_eq!(rep_dp.actual_topology.ep_size, 1);
    assert_eq!(rep_ep.ep_rank_expert_ownership.len(), 2);
    assert!(!rep_ep.ep_rank_expert_ownership[0].is_empty());
    assert!(!rep_ep.ep_rank_expert_ownership[1].is_empty());
    let r0: BTreeSet<usize> = rep_ep.ep_rank_expert_ownership[0].iter().copied().collect();
    let r1: BTreeSet<usize> = rep_ep.ep_rank_expert_ownership[1].iter().copied().collect();
    assert!(
        r0.is_disjoint(&r1),
        "EP rank expert ownership sets MUST be disjoint"
    );
    let union: BTreeSet<usize> = r0.union(&r1).copied().collect();
    let expected_all: BTreeSet<usize> = (0..union.len()).collect();
    assert_eq!(
        union, expected_all,
        "EP rank expert ownership union must cover all experts"
    );
    assert!(union.len() >= 4);
    assert_eq!(rep_ep.ep_routed_tokens_per_rank.len(), 2);
    assert!(rep_ep.ep_routed_tokens_per_rank[0] > 0);
    assert!(rep_ep.ep_routed_tokens_per_rank[1] > 0);

    let probe = vec![0.4_f32; 8];
    let (ep_full, ep_unseen, _, _, _) = reload_and_eval_modular_outputs(&out_ep, &probe).unwrap();
    let (dp_full, dp_unseen, _, _, _) = reload_and_eval_modular_outputs(&out_dp, &probe).unwrap();
    let max_full_diff = ep_full.iter().zip(&dp_full).fold(0.0_f64, |acc, (&a, &b)| {
        acc.max((f64::from(a) - f64::from(b)).abs())
    });
    let max_unseen_diff = ep_unseen
        .iter()
        .zip(&dp_unseen)
        .fold(0.0_f64, |acc, (&a, &b)| {
            acc.max((f64::from(a) - f64::from(b)).abs())
        });
    assert!(
        max_full_diff < 1e-5,
        "EP vs DP combined full parity diff={max_full_diff}"
    );
    assert!(
        max_unseen_diff < 1e-5,
        "EP vs DP combined unseen parity diff={max_unseen_diff}"
    );

    let _ = fs::remove_dir_all(&root);
}
