//! Unit and regression tests for `recover_cli` (`TV-07`, `A4.07`) and `handoff_cli` (`TV-08`, `A4.10`).

use super::*;
use crate::recover_model_io::{write_valid_test_gguf, write_valid_test_hf_safetensors_dir};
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

    // 4. Modifying selected_weights without updating evidence fails; updating both changes manifest digest!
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
    // Updated evidence SHA -> succeeds with DIFFERENT handoff manifest digest!
    let alt_ev = root.join("alt_ev.json");
    fs::write(
        &alt_ev,
        build_valid_handoff_evidence_json(&rep, "selected_weights.tvrec", &alt_sha),
    )
    .unwrap();
    let h2 = build_and_write_handoff_bundle(&real_run, &alt_ev, &root.join("h2")).unwrap();
    assert_ne!(h1.canonical_sha256, h2.canonical_sha256);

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
