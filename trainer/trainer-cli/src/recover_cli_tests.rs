//! Unit and regression tests for `recover_cli` (`TV-07`, `A4.07`) and `handoff_cli` (`TV-08`, `A4.10`).

use super::*;
use crate::modular_ablation::verify_and_load_handoff_bundle;
use crate::recover_model_io::{
    RECOVERY_SCOPE_FULL_TENSOR, RECOVERY_SCOPE_PROJECTED_SUBSPACE, write_valid_test_gguf,
    write_valid_test_gguf_with_output_patch, write_valid_test_hf_safetensors_dir,
};
use tensvode_model_ir::{AHandoffManifest, validate_handoff};
use test_support::build_valid_handoff_evidence_json;

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("tv_recover_cli_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn t_a4_07_pos() {
    let root = temp_dir("a4_07_pos");
    let student = root.join("student.gguf");
    let teacher = root.join("teacher.gguf");
    write_valid_test_gguf(&student, 101, -0.35, 16, 8).unwrap();
    write_valid_test_gguf(&teacher, 202, 0.45, 16, 8).unwrap();

    let recipe = root.join("recipe.json");
    fs::write(
        &recipe,
        r#"{
  "token_budget": 1024,
  "seeds": [11, 23, 37],
  "schemes": ["r0_unrecovered", "prune_only", "shrink_only", "dual_axis", "random_control", "empty_scheme", "failing_scheme"],
  "train_split": "train",
  "dev_split": "dev",
  "selection_split": "dev",
  "max_protected_loss": 5.0,
  "delivery_format": "int8",
  "lr": 0.45,
  "max_steps": 16
}"#,
    )
    .unwrap();
    let run_out = root.join("run_out");
    let rep = run_recovery_experiment(&student, &teacher, &recipe, &run_out).unwrap();
    assert_eq!(
        rep.provenance,
        RecoveryMeasurementProvenance::RealTeacherStudentKl
    );
    assert!(!rep.is_synthetic);
    assert_eq!(rep.archives.len(), 3 * 7);
    assert!(rep.tokens_processed_total > 0);
    for a in &rep.archives {
        assert!(run_out.join(&a.archive_path).exists());
        assert!(a.is_reloaded_delivery_eval);
        assert!(!a.is_synthetic);
    }
    let fail_cnt = rep
        .archives
        .iter()
        .filter(|a| a.scheme == RecoveryScheme::FailingScheme && a.fell_back_to_r0)
        .count();
    assert_eq!(fail_cnt, 3);
    let empty_cnt = rep
        .archives
        .iter()
        .filter(|a| a.scheme == RecoveryScheme::EmptyScheme && a.fell_back_to_r0)
        .count();
    assert_eq!(empty_cnt, 3);
    assert_ne!(rep.selected_scheme, RecoveryScheme::R0Unrecovered);
    assert_ne!(rep.selected_scheme, RecoveryScheme::FailingScheme);
    assert_ne!(rep.selected_scheme, RecoveryScheme::EmptyScheme);
    assert!((rep.reloaded_delivery_dev_kl - rep.selected_delivery_dev_kl).abs() <= 1e-8);

    // Fresh reload KL recomputation matches exact dev KL!
    let (reloaded_kl, _) =
        reload_and_recompute_recovery_dev_kl(&run_out, &student, &teacher, &recipe).unwrap();
    assert!((reloaded_kl - rep.selected_delivery_dev_kl).abs() <= 1e-8);

    // Now verify strict A->B handoff bundle creation + roundtrip parse + validation!
    let ev_path = root.join("evidence.json");
    fs::write(
        &ev_path,
        build_valid_handoff_evidence_json(
            &rep,
            "selected_weights.tvrec",
            &rep.selected_weights_sha256,
        ),
    )
    .unwrap();
    let handoff_out = root.join("handoff_out");
    let handoff = build_and_write_handoff_bundle(&run_out, &ev_path, &handoff_out).unwrap();
    let raw_manifest = fs::read_to_string(&handoff.manifest_path).unwrap();
    let parsed = AHandoffManifest::from_json_str(&raw_manifest).unwrap();
    let validated = validate_handoff(&parsed, true).unwrap();
    assert_eq!(validated.canonical_sha256, handoff.canonical_sha256);
    assert!(handoff.checksums_path.exists());
    assert!(handoff.bundled_weights_path.exists());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv07_real_teacher_weights_seed_order_and_invalid_model_rejection() {
    let root = temp_dir("tv07_real_teacher");
    let student = root.join("student_hf");
    write_valid_test_hf_safetensors_dir(&student, 11, -0.30, 16, 8).unwrap();

    let teacher_a = root.join("teacher_a.gguf");
    let teacher_b = root.join("teacher_b.gguf");
    write_valid_test_gguf(&teacher_a, 700, 0.55, 16, 8).unwrap();
    write_valid_test_gguf(&teacher_b, 999, -0.75, 16, 8).unwrap();

    let bad_text_model = root.join("not_a_model.gguf");
    fs::write(&bad_text_model, b"hello plain text not a gguf").unwrap();

    let recipe_fwd = root.join("recipe_fwd.json");
    let recipe_rev = root.join("recipe_rev.json");
    fs::write(
        &recipe_fwd,
        r#"{"token_budget":512,"seeds":[11,23],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0,"lr":0.4,"max_steps":12}"#,
    )
    .unwrap();
    fs::write(
        &recipe_rev,
        r#"{"token_budget":512,"seeds":[23,11],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0,"lr":0.4,"max_steps":12}"#,
    )
    .unwrap();

    // 1. Invalid text file MUST fail production recover!
    assert!(
        run_recovery_experiment(
            &student,
            &bad_text_model,
            &recipe_fwd,
            &root.join("bad_out")
        )
        .is_err()
    );
    assert!(
        run_recovery_experiment(
            &bad_text_model,
            &teacher_a,
            &recipe_fwd,
            &root.join("bad_out2")
        )
        .is_err()
    );

    // 2. Two distinct valid teacher GGUFs produce DIFFERENT logits, weights SHA-256, and dev KL!
    let rep_a =
        run_recovery_experiment(&student, &teacher_a, &recipe_fwd, &root.join("out_a")).unwrap();
    let rep_b =
        run_recovery_experiment(&student, &teacher_b, &recipe_fwd, &root.join("out_b")).unwrap();
    assert_ne!(
        rep_a.teacher_dev_logits_sha256,
        rep_b.teacher_dev_logits_sha256
    );
    assert_ne!(rep_a.selected_weights_sha256, rep_b.selected_weights_sha256);
    assert_ne!(
        rep_a.selected_delivery_dev_kl.to_bits(),
        rep_b.selected_delivery_dev_kl.to_bits()
    );

    // 3. Reversing seed order `[11, 23]` vs `[23, 11]` produces IDENTICAL winner, seed, & weight SHA-256!
    let rep_rev =
        run_recovery_experiment(&student, &teacher_a, &recipe_rev, &root.join("out_rev")).unwrap();
    assert_eq!(rep_a.selected_scheme, rep_rev.selected_scheme);
    assert_eq!(rep_a.selected_seed, rep_rev.selected_seed);
    assert_eq!(
        rep_a.selected_weights_sha256,
        rep_rev.selected_weights_sha256
    );
    assert_eq!(
        rep_a.selected_delivery_dev_kl.to_bits(),
        rep_rev.selected_delivery_dev_kl.to_bits()
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv08_strict_handoff_evidence_and_weight_binding() {
    let root = temp_dir("tv08_handoff");
    let student = root.join("student.gguf");
    let teacher = root.join("teacher.gguf");
    write_valid_test_gguf(&student, 10, -0.25, 16, 8).unwrap();
    write_valid_test_gguf(&teacher, 20, 0.55, 16, 8).unwrap();
    let recipe = root.join("recipe.json");
    fs::write(
        &recipe,
        r#"{"token_budget":512,"seeds":[11],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0}"#,
    )
    .unwrap();

    let real_run = root.join("real_run");
    let rep = run_recovery_experiment(&student, &teacher, &recipe, &real_run).unwrap();

    // 1. Empty `{}` evidence MUST be rejected!
    let empty_ev = root.join("empty.json");
    fs::write(&empty_ev, "{}").unwrap();
    assert!(build_and_write_handoff_bundle(&real_run, &empty_ev, &root.join("h_empty")).is_err());

    // 2. Summary-only run without selected_weights file MUST be rejected!
    let summary_only = root.join("summary_only");
    fs::create_dir_all(&summary_only).unwrap();
    fs::copy(
        real_run.join("recovery_summary.json"),
        summary_only.join("recovery_summary.json"),
    )
    .unwrap();
    let valid_ev = root.join("valid_ev.json");
    fs::write(
        &valid_ev,
        build_valid_handoff_evidence_json(
            &rep,
            "selected_weights.tvrec",
            &rep.selected_weights_sha256,
        ),
    )
    .unwrap();
    assert!(
        build_and_write_handoff_bundle(&summary_only, &valid_ev, &root.join("h_noweight")).is_err()
    );

    // 3. Synthetic `--demo` run MUST be rejected from `real_measured` / `research_ready`!
    let demo_run = root.join("demo_run");
    let demo_rep = run_recovery_experiment_demo(&student, &teacher, &recipe, &demo_run).unwrap();
    assert!(demo_rep.is_synthetic);
    let demo_ev = root.join("demo_ev.json");
    fs::write(
        &demo_ev,
        build_valid_handoff_evidence_json(
            &demo_rep,
            "selected_weights.tvrec",
            &demo_rep.selected_weights_sha256,
        ),
    )
    .unwrap();
    assert!(build_and_write_handoff_bundle(&demo_run, &demo_ev, &root.join("h_demo")).is_err());

    // 4. Modifying selected_weights without matching recovery_summary.json MUST fail EVEN IF
    //    evidence supplies the modified SHA-256 (TV-08); only a genuinely new coherent run produces
    //    a distinct valid handoff manifest digest!
    let h1 = build_and_write_handoff_bundle(&real_run, &valid_ev, &root.join("h1")).unwrap();
    let mut alt_snap =
        SelectedRecoveryWeightsSnapshot::load_from_path(&real_run.join("selected_weights.tvrec"))
            .unwrap();
    alt_snap.params.get_mut(&ParamId(1)).unwrap()[0] += 0.25;
    let alt_sha = alt_snap
        .save_atomic(&real_run.join("selected_weights.tvrec"))
        .unwrap();
    assert_ne!(alt_sha, rep.selected_weights_sha256);
    // Stale evidence SHA -> rejected!
    assert!(build_and_write_handoff_bundle(&real_run, &valid_ev, &root.join("h_stale")).is_err());
    // Updated evidence SHA alone (disagreeing with recovery_summary.json) -> ALSO rejected!
    let alt_ev = root.join("alt_ev.json");
    fs::write(
        &alt_ev,
        build_valid_handoff_evidence_json(&rep, "selected_weights.tvrec", &alt_sha),
    )
    .unwrap();
    assert!(build_and_write_handoff_bundle(&real_run, &alt_ev, &root.join("h_mismatch")).is_err());

    // A genuinely distinct coherent run (teacher B) produces a valid bundle with a DIFFERENT digest.
    let teacher_b = root.join("teacher_b.gguf");
    write_valid_test_gguf(&teacher_b, 99, -0.65, 16, 8).unwrap();
    let run_b = root.join("run_b");
    let rep_b = run_recovery_experiment(&student, &teacher_b, &recipe, &run_b).unwrap();
    let ev_b = root.join("ev_b.json");
    fs::write(
        &ev_b,
        build_valid_handoff_evidence_json(
            &rep_b,
            "selected_weights.tvrec",
            &rep_b.selected_weights_sha256,
        ),
    )
    .unwrap();
    let h2 = build_and_write_handoff_bundle(&run_b, &ev_b, &root.join("h2")).unwrap();
    assert_ne!(h1.canonical_sha256, h2.canonical_sha256);

    // 5. Cross-teacher swap (Run A summary + Run B weights + evidence supplying B's weights SHA)
    //    MUST be rejected at BOTH producer (`handoff`) AND consumer (`verify_and_load_handoff_bundle`)!
    let run_a_clean = root.join("run_a_clean");
    let rep_a = run_recovery_experiment(&student, &teacher, &recipe, &run_a_clean).unwrap();
    let cross_dir = root.join("cross_run_ab");
    fs::create_dir_all(&cross_dir).unwrap();
    fs::copy(
        run_a_clean.join("recovery_summary.json"),
        cross_dir.join("recovery_summary.json"),
    )
    .unwrap();
    fs::copy(
        run_b.join("selected_weights.tvrec"),
        cross_dir.join("selected_weights.tvrec"),
    )
    .unwrap();
    let cross_ev = root.join("cross_ev.json");
    fs::write(
        &cross_ev,
        build_valid_handoff_evidence_json(
            &rep_a,
            "selected_weights.tvrec",
            &rep_b.selected_weights_sha256,
        ),
    )
    .unwrap();
    assert!(
        build_and_write_handoff_bundle(&cross_dir, &cross_ev, &root.join("h_cross")).is_err(),
        "cross-teacher Run A summary + Run B weights MUST be rejected by handoff producer"
    );
    // Even if an attacker rewrites recovery_summary.json's selected_weights_sha256 to B's hash,
    // internal SelectedRecoveryWeightsSnapshot.teacher_sha256 still disagrees with Run A's teacher!
    let forged_summary = fs::read_to_string(run_a_clean.join("recovery_summary.json"))
        .unwrap()
        .replace(
            &rep_a.selected_weights_sha256,
            &rep_b.selected_weights_sha256,
        );
    fs::write(cross_dir.join("recovery_summary.json"), &forged_summary).unwrap();
    assert!(
        build_and_write_handoff_bundle(&cross_dir, &cross_ev, &root.join("h_cross_forged"))
            .is_err(),
        "forged summary hash pointing at Run B weights MUST still fail teacher_sha256 cross-check"
    );

    // 6. Consumer-side verification: valid handoff succeeds, tampered license/weights/teacher fails!
    let ev_a_clean = root.join("ev_a_clean.json");
    fs::write(
        &ev_a_clean,
        build_valid_handoff_evidence_json(
            &rep_a,
            "selected_weights.tvrec",
            &rep_a.selected_weights_sha256,
        ),
    )
    .unwrap();
    let h_clean_dir = root.join("h_clean");
    let _ = build_and_write_handoff_bundle(&run_a_clean, &ev_a_clean, &h_clean_dir).unwrap();
    let verified = verify_and_load_handoff_bundle(&h_clean_dir, true).unwrap();
    assert!(verified.manifest.identity.license_training);
    assert!(verified.manifest.identity.license_redistribution);

    // 7. Missing or unverified license fields MUST block promotion to research_ready/real_measured,
    //    and NEVER default license_training or license_redistribution to true!
    let base_a = build_valid_handoff_evidence_json(
        &rep_a,
        "selected_weights.tvrec",
        &rep_a.selected_weights_sha256,
    );
    for (tag, bad_ev_json) in [
        (
            "missing_train_bool",
            base_a.replace("  \"license_training\": true,\n", ""),
        ),
        (
            "missing_redist_bool",
            base_a.replace(",\n  \"license_redistribution\": true", ""),
        ),
        (
            "unverified_source",
            base_a.replace("\"verified_apache_2_0\"", "\"unverified\""),
        ),
        (
            "unknown_source_caps",
            base_a.replace("\"verified_apache_2_0\"", "\"UNKNOWN\""),
        ),
        (
            "empty_source",
            base_a.replace("\"verified_apache_2_0\"", "\"\""),
        ),
        (
            "train_false",
            base_a.replace("\"license_training\": true", "\"license_training\": false"),
        ),
    ] {
        let p = root.join(format!("ev_{tag}.json"));
        fs::write(&p, bad_ev_json).unwrap();
        assert!(
            build_and_write_handoff_bundle(&run_a_clean, &p, &root.join(format!("h_{tag}")))
                .is_err(),
            "license defect `{tag}` MUST block promotion to research_ready/real_measured"
        );
    }

    // In non-production simulation_only/fixture mode with missing license booleans, both license
    // flags MUST default to false (unknown), NEVER true!
    let draft_ev_json = base_a
        .replace("\"research_ready\"", "\"simulation_only\"")
        .replace("\"real_measured\"", "\"fixture\"")
        .replace("\"verified_apache_2_0\"", "\"unverified\"")
        .replace(
            "  \"license_training\": true,\n",
            "  \"production_mode\": false,\n",
        )
        .replace(",\n  \"license_redistribution\": true", "");
    let draft_ev_path = root.join("ev_draft_unknown_lic.json");
    fs::write(&draft_ev_path, draft_ev_json).unwrap();
    let draft_bundle = build_and_write_handoff_bundle(
        &run_a_clean,
        &draft_ev_path,
        &root.join("h_draft_unknown_lic"),
    )
    .unwrap();
    assert!(!draft_bundle.manifest.identity.license_training);
    assert!(!draft_bundle.manifest.identity.license_redistribution);
    assert_eq!(
        draft_bundle
            .manifest
            .evidence
            .dev_metrics
            .get("license_authorization")
            .map(String::as_str),
        Some("unknown")
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_tv07_full_tensor_mutation_outside_12x8_stride_and_projection_scope_label() {
    let root = temp_dir("tv07_full_tensor_64x64");
    let vocab = 64_usize;
    let dim = 64_usize;
    let total_out = vocab * dim; // 4,096 elements (exact TV-07 audit counterexample shape!)

    // Compute the exact set of 256 strided indices that the old 12x8 sampler would touch.
    let mut old_strided = BTreeSet::new();
    for i in 0..256_usize {
        let idx = (i * (total_out - 1)) / 255;
        old_strided.insert(idx);
    }
    // Also exclude the first 12*8=96 indices to be strictly outside ANY 12x8 block or 256-stride.
    for i in 0..96 {
        old_strided.insert(i);
    }

    let student = root.join("student_64x64.gguf");
    let teacher_a = root.join("teacher_a_64x64.gguf");
    let teacher_c = root.join("teacher_c_unsampled_mut.gguf");
    let teacher_single = root.join("teacher_single_elem_mut.gguf");

    write_valid_test_gguf(&student, 111, -0.25, vocab, dim).unwrap();
    write_valid_test_gguf(&teacher_a, 222, 0.35, vocab, dim).unwrap();
    // Mutate ONLY elements strictly outside the old 12x8 / 256-stride set!
    let mut mutated_count = 0_usize;
    write_valid_test_gguf_with_output_patch(&teacher_c, 222, 0.35, vocab, dim, |w| {
        for (idx, val) in w.iter_mut().enumerate() {
            if !old_strided.contains(&idx) {
                *val += 0.45 * if (idx % 3) == 0 { 1.0 } else { -0.7 };
                mutated_count += 1;
            }
        }
    })
    .unwrap();
    assert!(mutated_count >= 3_700, "mutated_count={mutated_count}");

    // Also test mutating literally ONE single element strictly outside any stride (index 2049)!
    assert!(!old_strided.contains(&2049));
    write_valid_test_gguf_with_output_patch(&teacher_single, 222, 0.35, vocab, dim, |w| {
        w[2049] += 1.25;
    })
    .unwrap();

    let recipe_full = root.join("recipe_full.json");
    fs::write(
        &recipe_full,
        r#"{"token_budget":512,"seeds":[11],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0,"lr":0.45,"max_steps":4}"#,
    )
    .unwrap();

    let out_a = root.join("out_a");
    let out_c = root.join("out_c");
    let out_single = root.join("out_single");
    let rep_a = run_recovery_experiment(&student, &teacher_a, &recipe_full, &out_a).unwrap();
    let rep_c = run_recovery_experiment(&student, &teacher_c, &recipe_full, &out_c).unwrap();
    let rep_single =
        run_recovery_experiment(&student, &teacher_single, &recipe_full, &out_single).unwrap();

    // Verify full-tensor scope labeling and ZERO unsampled weight elements!
    assert_eq!(rep_a.recovery_scope, RECOVERY_SCOPE_FULL_TENSOR);
    assert_eq!(rep_a.unsampled_weight_elements, 0);
    assert_eq!(rep_a.eval_vocab_size, 64);
    assert_eq!(rep_a.eval_hidden_dim, 64);
    let summary_a_json = fs::read_to_string(&rep_a.summary_path).unwrap();
    assert!(summary_a_json.contains("\"recovery_scope\": \"full_tensor_sequence_recovery\""));
    assert!(summary_a_json.contains("\"unsampled_weight_elements\": 0"));

    // Exact counterexample assertion: mutating ONLY elements outside any 12x8/256 stride MUST
    // change teacher dev logits SHA-256, dev KL, AND trained student parameter bits!
    assert_ne!(
        rep_a.teacher_dev_logits_sha256,
        rep_c.teacher_dev_logits_sha256
    );
    assert_ne!(
        rep_a.selected_delivery_dev_kl.to_bits(),
        rep_c.selected_delivery_dev_kl.to_bits()
    );
    let snap_a =
        SelectedRecoveryWeightsSnapshot::load_from_path(&rep_a.selected_weights_path).unwrap();
    let snap_c =
        SelectedRecoveryWeightsSnapshot::load_from_path(&rep_c.selected_weights_path).unwrap();
    assert_ne!(
        snap_a.params, snap_c.params,
        "trained student parameter bits MUST change when non-strided teacher output.weight elements change"
    );

    // Even a SINGLE element mutation at index 2049 MUST change logits, KL, and trained params!
    assert_ne!(
        rep_a.teacher_dev_logits_sha256,
        rep_single.teacher_dev_logits_sha256
    );
    assert_ne!(
        rep_a.selected_delivery_dev_kl.to_bits(),
        rep_single.selected_delivery_dev_kl.to_bits()
    );
    let snap_single =
        SelectedRecoveryWeightsSnapshot::load_from_path(&rep_single.selected_weights_path).unwrap();
    assert_ne!(snap_a.params, snap_single.params);

    // Explicit `projection_experiment: true` MUST label `"projected_subspace_experiment"` and
    // accurately report non-zero `unsampled_weight_elements`!
    let recipe_proj = root.join("recipe_proj.json");
    fs::write(
        &recipe_proj,
        r#"{"token_budget":512,"seeds":[11],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0,"projection_experiment":true,"proj_vocab":12,"student_dim":8,"max_steps":4}"#,
    )
    .unwrap();
    let rep_proj =
        run_recovery_experiment(&student, &teacher_a, &recipe_proj, &root.join("out_proj"))
            .unwrap();
    assert_eq!(rep_proj.recovery_scope, RECOVERY_SCOPE_PROJECTED_SUBSPACE);
    assert!(rep_proj.unsampled_weight_elements > 0);
    assert_eq!(rep_proj.eval_vocab_size, 12);
    assert_eq!(rep_proj.eval_hidden_dim, 8);
    let summary_proj_json = fs::read_to_string(&rep_proj.summary_path).unwrap();
    assert!(summary_proj_json.contains("\"recovery_scope\": \"projected_subspace_experiment\""));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn t_a4_07_neg() {
    let root = temp_dir("a4_07_neg");
    let student = root.join("student.gguf");
    let teacher = root.join("teacher.gguf");
    write_valid_test_gguf(&student, 1, -0.2, 16, 8).unwrap();
    write_valid_test_gguf(&teacher, 2, 0.3, 16, 8).unwrap();

    // 1. Train-as-val selection MUST be rejected!
    let bad_train_val = root.join("train_as_val.json");
    fs::write(
        &bad_train_val,
        r#"{"token_budget":512,"seeds":[1,2],"train_split":"train","dev_split":"train","selection_split":"train"}"#,
    )
    .unwrap();
    assert!(run_recovery_experiment(&student, &teacher, &bad_train_val, &root.join("o1")).is_err());

    // 2. Sealed/blind split selection MUST be rejected!
    let bad_sealed = root.join("sealed.json");
    fs::write(
        &bad_sealed,
        r#"{"token_budget":512,"seeds":[1,2],"train_split":"train","dev_split":"sealed_test","selection_split":"sealed_test"}"#,
    )
    .unwrap();
    assert!(run_recovery_experiment(&student, &teacher, &bad_sealed, &root.join("o2")).is_err());

    // 3. Handoff referencing sealed data_role or revoked artifact MUST be rejected!
    let ok_recipe = root.join("ok.json");
    fs::write(
        &ok_recipe,
        r#"{"token_budget":512,"seeds":[11],"schemes":["r0_unrecovered","dual_axis","random_control"],"max_protected_loss":5.0}"#,
    )
    .unwrap();
    let run_ok = root.join("run_ok");
    let rep = run_recovery_experiment(&student, &teacher, &ok_recipe, &run_ok).unwrap();

    let bad_ev = root.join("bad_ev.json");
    let base_json = build_valid_handoff_evidence_json(
        &rep,
        "selected_weights.tvrec",
        &rep.selected_weights_sha256,
    );
    fs::write(&bad_ev, base_json.replace("\"dev\"", "\"sealed\"")).unwrap();
    assert!(build_and_write_handoff_bundle(&run_ok, &bad_ev, &root.join("h_bad")).is_err());

    let revoked_ev = root.join("revoked_ev.json");
    fs::write(
        &revoked_ev,
        base_json.replace(
            "\"license_source\":",
            "\"revoked_artifacts\": [\"art-compromised\"],\n  \"license_source\":",
        ),
    )
    .unwrap();
    assert!(build_and_write_handoff_bundle(&run_ok, &revoked_ev, &root.join("h_rev")).is_err());

    let _ = fs::remove_dir_all(&root);
}
