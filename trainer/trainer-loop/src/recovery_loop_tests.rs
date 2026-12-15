#![allow(clippy::unwrap_used)]

use super::*;

type RecoveryFixture = (
    BTreeMap<ParamId, Vec<f32>>,
    BTreeMap<ParamId, RecoveryTensorRole>,
    BTreeMap<ParamId, Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
);

fn fixture_recovery_problem() -> RecoveryFixture {
    let p_base = ParamId(0);
    let p_stem = ParamId(1);
    let p_down = ParamId(2);
    let p_router = ParamId(3);
    let p_bridge = ParamId(4);

    let teacher = BTreeMap::from([
        (p_base, vec![0.5_f32, -0.3, 0.4, 0.2]),
        (p_stem, vec![0.2_f32, 0.4, -0.1, 0.3]),
        (p_down, vec![0.6_f32, -0.5, 0.7, -0.2]),
        (p_router, vec![0.3_f32, 0.2, -0.4, 0.5]),
        (p_bridge, vec![0.1_f32, -0.2, 0.3, 0.1]),
    ]);
    // Pruned R0 model has damaged down_proj & router weights, intact quantized base/stem
    let r0 = BTreeMap::from([
        (p_base, teacher[&p_base].clone()),
        (p_stem, teacher[&p_stem].clone()),
        (p_down, vec![0.0_f32, 0.0, 0.0, 0.0]),
        (p_router, vec![0.0_f32, 0.0, 0.0, 0.0]),
        (p_bridge, vec![0.0_f32, 0.0, 0.0, 0.0]),
    ]);
    let roles = BTreeMap::from([
        (p_base, RecoveryTensorRole::QuantizedBaseWeight),
        (p_stem, RecoveryTensorRole::FrozenStem),
        (p_down, RecoveryTensorRole::DownProj),
        (p_router, RecoveryTensorRole::RouterCorrection),
        (p_bridge, RecoveryTensorRole::Bridge),
    ]);
    let dev = vec![
        vec![1.0, 0.2, -0.5, 0.8],
        vec![-0.4, 0.9, 0.3, -0.2],
        vec![0.6, -0.7, 0.5, 0.4],
        vec![-0.3, -0.2, 0.9, 0.6],
    ];
    let prot = vec![vec![0.5, 0.5, -0.3, 0.2], vec![-0.2, 0.6, 0.4, -0.5]];
    (r0, roles, teacher, dev, prot)
}

#[test]
fn t_a4_09_pos() {
    let (r0, roles, teacher, dev, prot) = fixture_recovery_problem();
    let trainer = RecoveryTrainer {
        stage: RecoveryStage::R2ExtendedRecovery,
        whitelist: RecoveryWhitelist::r2_extended(false, true, false),
        delivery_format: DeliveryQuantFormat::Int8Symmetric,
        max_protected_loss: 1.0,
        early_stop_patience: 10,
        lr: 0.08,
        max_steps: 40,
    };
    let out = trainer
        .run_recovery_and_reload(&r0, &roles, &teacher, &dev, &prot, 1.0)
        .unwrap();

    assert_eq!(out.selected_stage, RecoveryStage::R2ExtendedRecovery);
    assert!(!out.fell_back_to_r0);
    assert!(out.candidate_delivery_eval.is_reloaded_delivery_eval);
    assert!(out.r0_delivery_eval.is_reloaded_delivery_eval);
    assert_eq!(out.teacher_self_loss, 0.0);
    assert!(
        out.candidate_delivery_eval.dev_kl_to_teacher
            < out.r0_delivery_eval.dev_kl_to_teacher * 0.2
    );
    // Frozen tensors remained byte-identical in delivery format compared to R0 delivery!
    let r0_deliv = repack_and_reload_delivery(&r0, DeliveryQuantFormat::Int8Symmetric).unwrap();
    assert_eq!(
        out.selected_weights[&ParamId(0)],
        r0_deliv.reloaded_weights[&ParamId(0)]
    );
    assert_eq!(
        out.selected_weights[&ParamId(1)],
        r0_deliv.reloaded_weights[&ParamId(1)]
    );
}

#[test]
fn t_a4_09_neg() {
    let (r0, roles, teacher, dev, prot) = fixture_recovery_problem();

    // 1. Degrading recovery (wrong sign / bad update) MUST automatically fall back to R0!
    let bad_trainer = RecoveryTrainer {
        stage: RecoveryStage::R2ExtendedRecovery,
        whitelist: RecoveryWhitelist::r2_extended(false, true, false),
        delivery_format: DeliveryQuantFormat::Int4Block4,
        max_protected_loss: 0.5,
        early_stop_patience: 3,
        lr: 0.25,
        max_steps: 10,
    };
    let out = bad_trainer
        .run_recovery_and_reload(&r0, &roles, &teacher, &dev, &prot, -1.0)
        .unwrap();
    assert_eq!(out.selected_stage, RecoveryStage::R0Unrecovered);
    assert!(out.fell_back_to_r0);
    assert!(out.early_stop_reason.is_some());

    // 2. Float-only evaluation CANNOT substitute for reloaded delivery evaluation!
    assert!(
        select_recovery_candidate_on_delivery(
            &out.r0_delivery_eval,
            &out.candidate_float_eval, // is_reloaded_delivery_eval == false!
            10.0,
            1e-6,
        )
        .is_err()
    );

    // 3. R1 screening rejects unauthorized extended whitelist (e.g. LoRA/bridge)
    let bad_r1 = RecoveryTrainer {
        stage: RecoveryStage::R1ShortScreening,
        whitelist: RecoveryWhitelist::r2_extended(true, true, false),
        delivery_format: DeliveryQuantFormat::Int8Symmetric,
        max_protected_loss: 1.0,
        early_stop_patience: 5,
        lr: 0.05,
        max_steps: 5,
    };
    assert!(
        bad_r1
            .run_recovery_and_reload(&r0, &roles, &teacher, &dev, &prot, 1.0)
            .is_err()
    );
}

type RealKlFixture = (
    BTreeMap<ParamId, Vec<f32>>,
    BTreeMap<ParamId, RecoveryTensorRole>,
    BTreeMap<ParamId, Vec<f32>>,
    RealRecoveryDataset,
);

fn build_real_kl_fixture(teacher_bias_shift: f32, seed: u64) -> RealKlFixture {
    let vocab_size = 4_usize;
    let input_dim = 3_usize;
    let n = vocab_size * input_dim;
    let p_base = ParamId(0);
    let p_down = ParamId(1);
    let p_router = ParamId(2);
    let p_lora = ParamId(3);

    let base_w: Vec<f32> = (0..n).map(|i| 0.15 * ((i as f32) - 5.0) * 0.1).collect();
    let teacher_down: Vec<f32> = (0..n)
        .map(|i| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            sign * (0.35 + 0.04 * (i as f32)) + teacher_bias_shift * ((i / input_dim) as f32)
        })
        .collect();
    let teacher_router: Vec<f32> = (0..n)
        .map(|i| -0.20 + 0.05 * ((i % 5) as f32) - 0.5 * teacher_bias_shift * ((i % 2) as f32))
        .collect();
    let teacher_lora: Vec<f32> = (0..n)
        .map(|i| 0.12 * (((i + 1) % 3) as f32 - 1.0))
        .collect();

    let teacher = BTreeMap::from([
        (p_base, base_w.clone()),
        (p_down, teacher_down),
        (p_router, teacher_router),
        (p_lora, teacher_lora),
    ]);
    let seed_off = ((seed % 11) as f32 - 5.0) * 0.04;
    let r0 = BTreeMap::from([
        (p_base, base_w),
        (p_down, vec![seed_off; n]),
        (p_router, vec![-0.5 * seed_off; n]),
        (p_lora, vec![0.0_f32; n]),
    ]);
    let roles = BTreeMap::from([
        (p_base, RecoveryTensorRole::QuantizedBaseWeight),
        (p_down, RecoveryTensorRole::DownProj),
        (p_router, RecoveryTensorRole::RouterCorrection),
        (p_lora, RecoveryTensorRole::LoraAdapter),
    ]);
    let dataset = RealRecoveryDataset {
        vocab_size,
        input_dim,
        train_split_name: "train".to_string(),
        dev_split_name: "dev".to_string(),
        train_examples: vec![
            RealRecoveryExample {
                example_id: "tr_0".to_string(),
                input: vec![0.9, -0.4, 0.6],
                token_count: 16,
                teacher_logits: None,
            },
            RealRecoveryExample {
                example_id: "tr_1".to_string(),
                input: vec![-0.5, 0.8, 0.3],
                token_count: 20,
                teacher_logits: None,
            },
            RealRecoveryExample {
                example_id: "tr_2".to_string(),
                input: vec![0.4, 0.7, -0.9],
                token_count: 24,
                teacher_logits: None,
            },
            RealRecoveryExample {
                example_id: "tr_3".to_string(),
                input: vec![-0.8, -0.3, 0.5],
                token_count: 18,
                teacher_logits: None,
            },
        ],
        dev_examples: vec![
            RealRecoveryExample {
                example_id: "dev_0".to_string(),
                input: vec![0.7, -0.6, 0.2],
                token_count: 14,
                teacher_logits: None,
            },
            RealRecoveryExample {
                example_id: "dev_1".to_string(),
                input: vec![-0.3, 0.5, -0.8],
                token_count: 16,
                teacher_logits: None,
            },
            RealRecoveryExample {
                example_id: "dev_2".to_string(),
                input: vec![0.2, 0.9, 0.4],
                token_count: 12,
                teacher_logits: None,
            },
        ],
        protected_examples: vec![
            RealRecoveryExample {
                example_id: "prot_0".to_string(),
                input: vec![0.6, 0.4, -0.5],
                token_count: 10,
                teacher_logits: None,
            },
            RealRecoveryExample {
                example_id: "prot_1".to_string(),
                input: vec![-0.7, 0.2, 0.6],
                token_count: 10,
                teacher_logits: None,
            },
        ],
    };
    (r0, roles, teacher, dataset)
}

#[test]
fn tv07_real_softmax_kl_properties_and_grad_matches_finite_diff() {
    let zt = [1.2_f32, -0.4, 0.8, -1.1];
    let zs = [-0.3_f32, 0.9, -0.2, 0.5];
    assert_eq!(real_softmax_kl(&zt, &zt, 1.0), 0.0);
    let kl = real_softmax_kl(&zt, &zs, 1.5);
    assert!(kl > 0.0 && kl.is_finite());

    // Shift invariance of softmax KL w.r.t. constant shifts on teacher and student logits
    let zt_shift: Vec<f32> = zt.iter().map(|&v| v + 4.25).collect();
    let zs_shift: Vec<f32> = zs.iter().map(|&v| v - 7.5).collect();
    assert!((kl - real_softmax_kl(&zt_shift, &zs_shift, 1.5)).abs() < 1e-6);

    // Verify analytical gradient in run_real_recovery_step matches finite differences!
    let (r0, roles, teacher, dataset) = build_real_kl_fixture(0.0, 7);
    let wl = RecoveryWhitelist::r1_screening(true, false);
    let mut after = r0.clone();
    let lr = 1e-2_f32;
    let temp = 1.25_f32;
    let rec = run_real_recovery_step(
        &mut after,
        &roles,
        &wl,
        Some(&teacher),
        &dataset.train_examples,
        dataset.vocab_size,
        dataset.input_dim,
        temp,
        lr,
        1.0,
    )
    .unwrap();
    assert_eq!(rec.tokens_consumed, dataset.train_tokens_per_epoch());
    assert_eq!(rec.updated_param_ids, vec![ParamId(1)]);

    let eps = 1e-3_f32;
    for idx in 0..r0[&ParamId(1)].len() {
        let analytical = f64::from(r0[&ParamId(1)][idx] - after[&ParamId(1)][idx]) / f64::from(lr);
        let mut wp = r0.clone();
        wp.get_mut(&ParamId(1)).unwrap()[idx] += eps;
        let (kl_p, _) = eval_real_recovery_kl(
            &wp,
            Some(&teacher),
            &dataset.train_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temp,
        )
        .unwrap();
        let mut wm = r0.clone();
        wm.get_mut(&ParamId(1)).unwrap()[idx] -= eps;
        let (kl_m, _) = eval_real_recovery_kl(
            &wm,
            Some(&teacher),
            &dataset.train_examples,
            dataset.vocab_size,
            dataset.input_dim,
            temp,
        )
        .unwrap();
        let fd = (kl_p - kl_m) / (2.0 * f64::from(eps));
        assert!(
            (analytical - fd).abs() < 1e-3,
            "param idx {idx} KL grad mismatch: analytical={analytical} fd={fd}"
        );
    }
}

#[test]
fn tv07_perturbing_teacher_changes_probs_grads_weights_and_real_kl() {
    let (r0, roles, teacher_a, dataset) = build_real_kl_fixture(0.0, 42);
    let (_, _, teacher_b, _) = build_real_kl_fixture(0.45, 42);

    // 1. Perturbing teacher changes teacher probabilities!
    let logits_a = eval_logit_projection(
        &teacher_a,
        &dataset.train_examples[0].input,
        dataset.vocab_size,
        dataset.input_dim,
    )
    .unwrap();
    let logits_b = eval_logit_projection(
        &teacher_b,
        &dataset.train_examples[0].input,
        dataset.vocab_size,
        dataset.input_dim,
    )
    .unwrap();
    assert_ne!(
        softmax_probs_f64(&logits_a, 1.0).unwrap(),
        softmax_probs_f64(&logits_b, 1.0).unwrap()
    );

    // 2. Single recovery step produces different gradients and updated student weights!
    let wl = RecoveryWhitelist::r2_extended(true, false, false);
    let mut w_a = r0.clone();
    let mut w_b = r0.clone();
    let step_a = run_real_recovery_step(
        &mut w_a,
        &roles,
        &wl,
        Some(&teacher_a),
        &dataset.train_examples,
        dataset.vocab_size,
        dataset.input_dim,
        1.0,
        0.25,
        1.0,
    )
    .unwrap();
    let step_b = run_real_recovery_step(
        &mut w_b,
        &roles,
        &wl,
        Some(&teacher_b),
        &dataset.train_examples,
        dataset.vocab_size,
        dataset.input_dim,
        1.0,
        0.25,
        1.0,
    )
    .unwrap();
    assert_ne!(step_a.grad_l2_norm.to_bits(), step_b.grad_l2_norm.to_bits());
    assert_ne!(weights_sha256_hex(&w_a), weights_sha256_hex(&w_b));

    // 3. Full run_real_recovery_and_reload reflects teacher perturbation in weights & real dev KL!
    let trainer = RecoveryTrainer {
        stage: RecoveryStage::R2ExtendedRecovery,
        whitelist: wl,
        delivery_format: DeliveryQuantFormat::Int8Symmetric,
        max_protected_loss: 5.0,
        early_stop_patience: 10,
        lr: 0.35,
        max_steps: 25,
    };
    let out_a = trainer
        .run_real_recovery_and_reload(&r0, &roles, Some(&teacher_a), &dataset, 1.0, 1024, 1.0)
        .unwrap();
    let out_b = trainer
        .run_real_recovery_and_reload(&r0, &roles, Some(&teacher_b), &dataset, 1.0, 1024, 1.0)
        .unwrap();

    assert!(
        !out_a.is_synthetic
            && out_a.provenance == RecoveryMeasurementProvenance::RealTeacherStudentKl
    );
    assert!(
        !out_b.is_synthetic
            && out_b.provenance == RecoveryMeasurementProvenance::RealTeacherStudentKl
    );
    assert!(out_a.tokens_processed > 0 && out_a.tokens_processed <= 1024);
    assert!(!out_a.fell_back_to_r0 && !out_b.fell_back_to_r0);
    assert!(
        out_a.candidate_delivery_eval.dev_kl_to_teacher < out_a.r0_delivery_eval.dev_kl_to_teacher
    );
    assert_ne!(
        weights_sha256_hex(&out_a.selected_weights),
        weights_sha256_hex(&out_b.selected_weights)
    );
    assert_ne!(
        out_a.candidate_delivery_eval.dev_kl_to_teacher.to_bits(),
        out_b.candidate_delivery_eval.dev_kl_to_teacher.to_bits()
    );

    // 4. Synthetic demo receipts are explicitly tagged is_synthetic == true and rejected by real selection!
    let (syn_r0, syn_roles, syn_teacher, syn_dev, syn_prot) = fixture_recovery_problem();
    let syn_out = trainer
        .run_synthetic_demo_and_reload(&syn_r0, &syn_roles, &syn_teacher, &syn_dev, &syn_prot, 1.0)
        .unwrap();
    assert!(
        syn_out.is_synthetic && syn_out.provenance == RecoveryMeasurementProvenance::SyntheticDemo
    );
    assert!(
        select_real_recovery_candidate_on_delivery(
            &syn_out.r0_delivery_eval,
            &syn_out.candidate_delivery_eval,
            5.0,
            1e-6
        )
        .is_err()
    );
}

#[test]
fn tv07_seed_order_independence_reversing_seeds_yields_identical_winner_and_weights() {
    let run_for_seed_order = |seeds: &[u64]| -> (String, u64, u64, String, u64, String) {
        let mut records = Vec::new();
        for &seed in seeds {
            let (r0, roles, teacher, dataset) = build_real_kl_fixture(0.0, seed);
            let schemes = [
                (
                    "r0_unrecovered",
                    RecoveryStage::R0Unrecovered,
                    RecoveryWhitelist::r0_empty(),
                    true,
                ),
                (
                    "prune_only",
                    RecoveryStage::R1ShortScreening,
                    RecoveryWhitelist::r1_screening(true, false),
                    false,
                ),
                (
                    "dual_axis",
                    RecoveryStage::R2ExtendedRecovery,
                    RecoveryWhitelist::r2_extended(true, false, false),
                    false,
                ),
            ];
            for &(name, stage, whitelist, is_r0) in &schemes {
                let trainer = RecoveryTrainer {
                    stage,
                    whitelist,
                    delivery_format: DeliveryQuantFormat::Int8Symmetric,
                    max_protected_loss: 5.0,
                    early_stop_patience: 10,
                    lr: 0.30,
                    max_steps: 20,
                };
                let out = trainer
                    .run_real_recovery_and_reload(
                        &r0,
                        &roles,
                        Some(&teacher),
                        &dataset,
                        1.0,
                        1024,
                        1.0,
                    )
                    .unwrap();
                let eval = if is_r0 || out.fell_back_to_r0 {
                    out.r0_delivery_eval
                } else {
                    out.candidate_delivery_eval
                };
                records.push(RecoveryCandidateRecord {
                    scheme_name: name.to_string(),
                    seed,
                    is_r0_baseline: is_r0,
                    eligible: true,
                    fell_back_to_r0: out.fell_back_to_r0,
                    delivery_eval: eval,
                    selected_weights: out.selected_weights,
                });
            }
        }
        let winner = select_best_recovery_candidate_deterministic(&records, true).unwrap();
        let best_dual = select_best_seed_for_scheme_deterministic(&records, "dual_axis").unwrap();
        (
            winner.scheme_name.clone(),
            winner.seed,
            winner.delivery_eval.dev_kl_to_teacher.to_bits(),
            weights_sha256_hex(&winner.selected_weights),
            best_dual.seed,
            weights_sha256_hex(&best_dual.selected_weights),
        )
    };

    let fwd = run_for_seed_order(&[41, 42, 43]);
    let rev = run_for_seed_order(&[43, 42, 41]);
    let perm = run_for_seed_order(&[42, 43, 41]);
    assert_eq!(
        fwd, rev,
        "reversing seeds changed selected winner or weights!"
    );
    assert_eq!(
        fwd, perm,
        "permuting seeds changed selected winner or weights!"
    );
    assert_eq!(fwd.0, "dual_axis");
}

#[test]
fn tv07_train_dev_split_separation_dev_never_differentiated() {
    let (r0, roles, teacher, dataset_a) = build_real_kl_fixture(0.0, 17);

    // 1. Overlapping train/dev example_id or identical input vector MUST be rejected!
    let mut leaked_id = dataset_a.clone();
    leaked_id.dev_examples[0].example_id = leaked_id.train_examples[0].example_id.clone();
    assert!(leaked_id.validate().is_err());

    let mut leaked_input = dataset_a.clone();
    leaked_input.dev_examples[0].input = leaked_input.train_examples[0].input.clone();
    assert!(leaked_input.validate().is_err());

    let mut same_split_name = dataset_a.clone();
    same_split_name.dev_split_name = "train".to_string();
    assert!(same_split_name.validate().is_err());

    // 2. Construct dataset_b with IDENTICAL train_examples & protected_examples,
    //    but COMPLETELY DIFFERENT dev_examples!
    let mut dataset_b = dataset_a.clone();
    dataset_b.dev_examples = vec![
        RealRecoveryExample {
            example_id: "dev_alt_0".to_string(),
            input: vec![-1.2, 0.9, 1.1],
            token_count: 14,
            teacher_logits: None,
        },
        RealRecoveryExample {
            example_id: "dev_alt_1".to_string(),
            input: vec![1.3, -1.1, -0.7],
            token_count: 16,
            teacher_logits: None,
        },
        RealRecoveryExample {
            example_id: "dev_alt_2".to_string(),
            input: vec![0.1, -0.8, 1.4],
            token_count: 12,
            teacher_logits: None,
        },
    ];
    dataset_b.validate().unwrap();

    // With early stopping disabled (patience > max_steps) and monotonic KL drop on both dev splits,
    // final selected weights MUST be 100% BIT-IDENTICAL because ONLY train_examples produce gradients!
    let trainer = RecoveryTrainer {
        stage: RecoveryStage::R2ExtendedRecovery,
        whitelist: RecoveryWhitelist::r2_extended(true, false, false),
        delivery_format: DeliveryQuantFormat::Fp32Reference,
        max_protected_loss: 100.0,
        early_stop_patience: 100,
        lr: 0.25,
        max_steps: 10,
    };
    let out_a = trainer
        .run_real_recovery_and_reload(&r0, &roles, Some(&teacher), &dataset_a, 1.0, 4096, 1.0)
        .unwrap();
    let out_b = trainer
        .run_real_recovery_and_reload(&r0, &roles, Some(&teacher), &dataset_b, 1.0, 4096, 1.0)
        .unwrap();
    assert_eq!(out_a.steps_executed, 10);
    assert_eq!(out_b.steps_executed, 10);
    assert_eq!(
        weights_sha256_hex(&out_a.selected_weights),
        weights_sha256_hex(&out_b.selected_weights),
        "dev_examples leaked into gradient updates!"
    );
    // Meanwhile, dev evaluation metrics strictly reflect the distinct dev splits!
    assert_ne!(
        out_a.candidate_delivery_eval.dev_kl_to_teacher.to_bits(),
        out_b.candidate_delivery_eval.dev_kl_to_teacher.to_bits()
    );
}
