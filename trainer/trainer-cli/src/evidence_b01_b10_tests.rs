#![allow(clippy::unwrap_used)]

use super::*;
use crate::rsi_contracts::normalized_task_digest;

fn mk_registry(secret: &[u8]) -> SignedSplitRegistry {
    let entries = vec![
        SplitRegistryEntry {
            split_group_id: "grp-tr-1".to_string(),
            source_id: "repo-a".to_string(),
            repo_commit: "abc123".to_string(),
            root_task: "task-1".to_string(),
            normalized_digest: normalized_task_digest("fix rust parser"),
            split: CanonicalSplit::Train,
            derived_from_patch: None,
        },
        SplitRegistryEntry {
            split_group_id: "grp-val-1".to_string(),
            source_id: "repo-b".to_string(),
            repo_commit: "def456".to_string(),
            root_task: "task-val".to_string(),
            normalized_digest: normalized_task_digest("validate json"),
            split: CanonicalSplit::Validation,
            derived_from_patch: None,
        },
        SplitRegistryEntry {
            split_group_id: "grp-sealed-1".to_string(),
            source_id: "repo-c".to_string(),
            repo_commit: "789abc".to_string(),
            root_task: "task-sealed".to_string(),
            normalized_digest: normalized_task_digest("blind holdout task"),
            split: CanonicalSplit::SealedTest,
            derived_from_patch: None,
        },
    ];
    SignedSplitRegistry::build_signed(&entries, secret).unwrap()
}

fn mk_evidence(
    rollout_id: &str,
    root_task: &str,
    group: &str,
    split: &str,
    outcome: &str,
    exit_code: i32,
    repo_clean: bool,
) -> PrxTvEvidenceRow {
    PrxTvEvidenceRow {
        schema_version: SCHEMA_EVIDENCE_V1.to_string(),
        evidence_id: format!("ev-{rollout_id}"),
        tenant: "t1".to_string(),
        run_id: "run-1".to_string(),
        root_task: root_task.to_string(),
        split_group_id: group.to_string(),
        rollout_id: rollout_id.to_string(),
        rollout_group_id: group.to_string(),
        attempt: 0,
        sample_id: format!("samp-{rollout_id}"),
        snapshot_id: "snap-001".to_string(),
        split: split.to_string(),
        patch_digest: sha256_hex(rollout_id.as_bytes()),
        repo_commit: "70ab8dc".to_string(),
        runner_id: "runner-1".to_string(),
        image_digest: "img-sha".to_string(),
        suite_digest: "suite-sha".to_string(),
        repo_clean,
        suite_intact: true,
        exit_code,
        signal: None,
        oom_attributed: false,
        expected_tests: 4,
        tests_ran: 4,
        outcome: outcome.to_string(),
    }
}

#[test]
fn t_b2_01_pos() {
    let secret = b"prx-tv-split-secret";
    let reg = mk_registry(secret);
    let base = std::env::temp_dir().join(format!("tv_b201_pos_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);

    let ev_pos = mk_evidence(
        "r-pos",
        "task-1",
        "grp-tr-1",
        "train",
        "all_required_passed",
        0,
        true,
    );
    let ev_neg = mk_evidence(
        "r-neg",
        "task-1",
        "grp-tr-1",
        "train",
        "assertion_failed",
        1,
        true,
    );
    let ev_sealed = mk_evidence(
        "r-seal",
        "task-sealed",
        "grp-sealed-1",
        "sealed_test",
        "all_required_passed",
        0,
        true,
    );
    let json_pos = ev_pos.to_canonical_json();
    let reparsed = parse_prx_tv_evidence_json_strict(&json_pos).unwrap();
    assert_eq!(reparsed, ev_pos);
    assert_eq!(reparsed.to_canonical_json(), json_pos);

    let rollouts = vec![
        RolloutExportCandidate {
            key: ev_pos.join_key(),
            split_group_id: "grp-tr-1".to_string(),
            prompt: "fix parser".to_string(),
            completion: "patch ok".to_string(),
        },
        RolloutExportCandidate {
            key: ev_neg.join_key(),
            split_group_id: "grp-tr-1".to_string(),
            prompt: "fix parser".to_string(),
            completion: "patch fail".to_string(),
        },
        RolloutExportCandidate {
            key: ev_sealed.join_key(),
            split_group_id: "grp-sealed-1".to_string(),
            prompt: "secret blind".to_string(),
            completion: "secret answer".to_string(),
        },
    ];
    let rcpt = export_run_isolated_rft_positives(
        &base,
        "run-1",
        &rollouts,
        &[ev_pos, ev_neg.clone(), ev_sealed],
        &reg,
        secret,
    )
    .unwrap();
    assert_eq!(rcpt.exported_rows, 1);
    assert_eq!(rcpt.negatives_excluded, 1);
    assert_eq!(rcpt.quarantined_sealed, 1);
    let written = fs::read_to_string(base.join("run-1/positives.jsonl")).unwrap();
    assert!(!written.contains("secret blind"));
    assert_eq!(written.lines().count(), 1);

    let mut ev_neg_r2 = ev_neg;
    ev_neg_r2.run_id = "run-2".to_string();
    let roll_r2 = vec![RolloutExportCandidate {
        key: ev_neg_r2.join_key(),
        split_group_id: "grp-tr-1".to_string(),
        prompt: "fix parser".to_string(),
        completion: "patch fail".to_string(),
    }];
    let rcpt2 =
        export_run_isolated_rft_positives(&base, "run-2", &roll_r2, &[ev_neg_r2], &reg, secret)
            .unwrap();
    assert_eq!(rcpt2.exported_rows, 0);
    let man2 = fs::read_to_string(base.join("run-2/export_manifest.json")).unwrap();
    assert!(man2.contains("\"rows\":0"));
    assert!(
        fs::read_to_string(base.join("run-2/positives.jsonl"))
            .unwrap()
            .is_empty()
    );

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_b2_01_neg() {
    let secret = b"prx-tv-split-secret";
    let reg = mk_registry(secret);

    let dirty = mk_evidence(
        "r-dirty",
        "task-1",
        "grp-tr-1",
        "train",
        "all_required_passed",
        0,
        false,
    );
    let rew_dirty = evaluate_prx_tv_evidence(&dirty);
    assert!(!rew_dirty.evidence_valid);
    assert_eq!(rew_dirty.total, None);
    assert!(!rew_dirty.eligible_rft);

    let mut sig9 = mk_evidence(
        "r-137",
        "task-1",
        "grp-tr-1",
        "train",
        "assertion_failed",
        137,
        true,
    );
    sig9.signal = Some(9);
    sig9.oom_attributed = false;
    let rew_137 = evaluate_prx_tv_evidence(&sig9);
    assert!(!rew_137.evidence_valid);
    assert_eq!(rew_137.total, None);

    let valid_json = dirty.to_canonical_json();
    let unknown_field = valid_json.replacen('{', r#"{"sneaky_extra":1,"#, 1);
    assert!(parse_prx_tv_evidence_json_strict(&unknown_field).is_err());
    let dup_key = valid_json.replacen('{', r#"{"tenant":"t1","#, 1);
    assert!(parse_prx_tv_evidence_json_strict(&dup_key).is_err());
    let missing_snap = valid_json.replace("\"snapshot_id\":\"snap-001\",", "");
    assert!(parse_prx_tv_evidence_json_strict(&missing_snap).is_err());

    assert!(
        reg.lookup_verified("unregistered-root", "grp-tr-1", "train")
            .is_err()
    );
    let base = std::env::temp_dir().join(format!("tv_b201_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(base.join("run-dup")).unwrap();
    assert!(export_run_isolated_rft_positives(&base, "run-dup", &[], &[], &reg, secret).is_err());
    let _ = fs::remove_dir_all(&base);
}

#[test]
fn t_a4_01_pos() {
    let secret = b"a401-secret";
    let reg = mk_registry(secret);
    let s1 = A4DecisionStep {
        step_id: "s1".to_string(),
        episode_id: "ep1".to_string(),
        root_task: "task-1".to_string(),
        split_group_id: "grp-tr-1".to_string(),
        split: "train".to_string(),
        prompt_text: "state 1".to_string(),
        candidate_actions: vec!["edit_fn_a".to_string(), "run_cargo_test".to_string()],
        chosen_index: 1,
        outcome_reward: 1.0,
        next_step_id: Some("s2".to_string()),
    };
    let s2 = A4DecisionStep {
        step_id: "s2".to_string(),
        episode_id: "ep1".to_string(),
        root_task: "task-1".to_string(),
        split_group_id: "grp-tr-1".to_string(),
        split: "train".to_string(),
        prompt_text: "state 2".to_string(),
        candidate_actions: vec!["finish".to_string(), "retry".to_string()],
        chosen_index: 0,
        outcome_reward: 1.0,
        next_step_id: None,
    };
    let ds_fwd =
        join_and_canonicalize_decision_dataset(&[s1.clone(), s2.clone()], &reg, secret, 16)
            .unwrap();
    let ds_rev =
        join_and_canonicalize_decision_dataset(&[s2, s1.clone()], &reg, secret, 16).unwrap();
    assert_eq!(ds_fwd.dataset_digest, ds_rev.dataset_digest);
    assert_eq!(ds_fwd.rows[0].next_step_id.as_deref(), Some("s2"));
    assert!(ds_fwd.rows[0].next_prompt_digest.is_some());

    let mut s1_perm = s1;
    s1_perm.candidate_actions.swap(0, 1);
    s1_perm.chosen_index = 0;
    s1_perm.next_step_id = None;
    let ds_p = join_and_canonicalize_decision_dataset(&[s1_perm], &reg, secret, 16).unwrap();
    assert_eq!(
        ds_p.rows[0].chosen_embedding,
        ds_fwd.rows[0].chosen_embedding
    );
}

#[test]
fn t_a4_01_neg() {
    let secret = b"a401-secret";
    let reg = mk_registry(secret);
    let s_tr = A4DecisionStep {
        step_id: "s1".to_string(),
        episode_id: "ep1".to_string(),
        root_task: "task-1".to_string(),
        split_group_id: "grp-tr-1".to_string(),
        split: "train".to_string(),
        prompt_text: "state 1".to_string(),
        candidate_actions: vec!["a".to_string()],
        chosen_index: 0,
        outcome_reward: 1.0,
        next_step_id: Some("s_val".to_string()),
    };
    let s_val = A4DecisionStep {
        step_id: "s_val".to_string(),
        episode_id: "ep1".to_string(),
        root_task: "task-val".to_string(),
        split_group_id: "grp-val-1".to_string(),
        split: "validation".to_string(),
        prompt_text: "state val".to_string(),
        candidate_actions: vec!["b".to_string()],
        chosen_index: 0,
        outcome_reward: 1.0,
        next_step_id: None,
    };
    assert!(
        join_and_canonicalize_decision_dataset(&[s_tr.clone(), s_val], &reg, secret, 8).is_err()
    );
    assert!(join_and_canonicalize_decision_dataset(&[s_tr], &reg, secret, 8).is_err());

    let s_sealed = A4DecisionStep {
        step_id: "s_seal".to_string(),
        episode_id: "ep_s".to_string(),
        root_task: "task-sealed".to_string(),
        split_group_id: "grp-sealed-1".to_string(),
        split: "sealed_test".to_string(),
        prompt_text: "blind".to_string(),
        candidate_actions: vec!["a".to_string()],
        chosen_index: 0,
        outcome_reward: 1.0,
        next_step_id: None,
    };
    assert!(join_and_canonicalize_decision_dataset(&[s_sealed], &reg, secret, 8).is_err());
}

fn build_20_cluster_195_row_b08_counterexample() -> (Vec<ExpectedTrialKey>, Vec<ObservedTrialRow>) {
    let mut expected = Vec::new();
    let mut observed = Vec::new();
    let mut add_cluster = |proj: &str, rows: usize, pos_gains: usize| {
        for i in 0..rows {
            let root = format!("{proj}-task-{i}");
            let cand_ok = i < pos_gains;
            for (arm, ok) in [("control", false), ("candidate", cand_ok)] {
                expected.push(ExpectedTrialKey {
                    project: proj.to_string(),
                    root_task: root.clone(),
                    seed: 42,
                    arm: arm.to_string(),
                });
                observed.push(ObservedTrialRow {
                    project: proj.to_string(),
                    root_task: root.clone(),
                    seed: 42,
                    arm: arm.to_string(),
                    success: Some(ok),
                    status: "completed".to_string(),
                    evidence_ref: format!("ev://{proj}/{i}/{arm}"),
                    evidence_sha256: None,
                    runner: "runner-bot".to_string(),
                    proposer: "autopilot-bot".to_string(),
                    sealed_leak_marker: false,
                });
            }
        }
    };
    add_cluster("p00", 100, 50);
    add_cluster("p01", 20, 4);
    for c in 2..17 {
        add_cluster(&format!("p{c:02}"), 4, 0);
    }
    for c in 17..20 {
        add_cluster(&format!("p{c:02}"), 5, 0);
    }
    (expected, observed)
}

#[test]
fn t_b2_06_pos() {
    let (expected, observed) = build_20_cluster_195_row_b08_counterexample();
    let rep = evaluate_independent_review(
        &expected,
        &observed,
        "independent-verifier",
        10_000,
        42,
        5.0,
        20,
    )
    .unwrap();
    assert_eq!(rep.project_clusters, 20);
    assert_eq!(rep.total_paired_rows, 195);
    assert!(
        (rep.row_weighted_delta_pp - 27.69230769).abs() < 0.01,
        "row_weighted_delta_pp={}",
        rep.row_weighted_delta_pp
    );
    assert!(
        (rep.project_equal_weight_delta_pp - 3.50).abs() < 1e-6,
        "project_equal_weight_delta_pp={}",
        rep.project_equal_weight_delta_pp
    );
    assert!(rep.project_equal_weight_ci95_low_pp <= rep.project_equal_weight_delta_pp);
    assert!(rep.project_equal_weight_delta_pp <= rep.project_equal_weight_ci95_high_pp);
    assert!(!rep.meets_gain_threshold);
    assert_eq!(rep.verdict, "UNVERIFIED_STATS_ONLY");
}

#[test]
fn t_b2_06_neg() {
    let (expected, observed) = build_20_cluster_195_row_b08_counterexample();

    assert!(
        evaluate_independent_review(
            &expected,
            &observed[1..],
            "independent-verifier",
            1000,
            42,
            0.0,
            1
        )
        .is_err()
    );
    let mut dup = observed.clone();
    dup.push(observed[0].clone());
    assert!(
        evaluate_independent_review(&expected, &dup, "independent-verifier", 1000, 42, 0.0, 1)
            .is_err()
    );
    assert!(
        evaluate_independent_review(&expected, &observed, "runner-bot", 1000, 42, 0.0, 1).is_err()
    );
    assert!(
        evaluate_independent_review(&expected, &observed, "autopilot-bot", 1000, 42, 0.0, 1)
            .is_err()
    );
    let mut leak = observed.clone();
    leak[0].sealed_leak_marker = true;
    assert!(
        evaluate_independent_review(&expected, &leak, "independent-verifier", 1000, 42, 0.0, 1)
            .is_err()
    );
    let mut skipped = observed.clone();
    skipped[0].status = "skipped".to_string();
    assert!(
        evaluate_independent_review(
            &expected,
            &skipped,
            "independent-verifier",
            1000,
            42,
            0.0,
            1
        )
        .is_err()
    );
    let mut no_ev = observed.clone();
    no_ev[0].evidence_ref.clear();
    assert!(
        evaluate_independent_review(&expected, &no_ev, "independent-verifier", 1000, 42, 0.0, 1)
            .is_err()
    );

    // TV-11: pending / invalidated / running / failed statuses & missing runner/proposer rejected!
    for bad_st in [
        "pending",
        "invalidated",
        "running",
        "failed",
        "cancelled",
        "unknown",
    ] {
        let mut r = observed.clone();
        r[0].status = bad_st.to_string();
        assert!(
            evaluate_independent_review(&expected, &r, "independent-verifier", 500, 42, 0.0, 1)
                .is_err(),
            "status `{bad_st}` MUST be rejected"
        );
    }
    let mut no_runner = observed.clone();
    no_runner[0].runner.clear();
    assert!(
        evaluate_independent_review(
            &expected,
            &no_runner,
            "independent-verifier",
            500,
            42,
            0.0,
            1
        )
        .is_err()
    );
    let mut no_proposer = observed;
    no_proposer[0].proposer.clear();
    assert!(
        evaluate_independent_review(
            &expected,
            &no_proposer,
            "independent-verifier",
            500,
            42,
            0.0,
            1
        )
        .is_err()
    );
}

#[test]
fn t_tv11_disk_evidence_verification_and_cli_rejection() {
    let dir = std::env::temp_dir().join(format!("tv11_review_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let mut expected = Vec::new();
    let mut verified_rows = Vec::new();
    let mut inline_rows = Vec::new();
    let mut expected_jsonl = String::new();
    let mut verified_jsonl = String::new();
    for c in 0..4_usize {
        let proj = format!("proj-{c}");
        for i in 0..3_usize {
            let root = format!("{proj}-task-{i}");
            for (arm, ok) in [("control", false), ("candidate", true)] {
                expected.push(ExpectedTrialKey {
                    project: proj.clone(),
                    root_task: root.clone(),
                    seed: 7,
                    arm: arm.to_string(),
                });
                let rel = format!("{proj}_{i}_{arm}.json");
                let payload = format!(
                    "{{\"project\":\"{proj}\",\"root_task\":\"{root}\",\"seed\":7,\"arm\":\"{arm}\",\"status\":\"completed\",\"runner\":\"runner-a\",\"proposer\":\"proposer-a\",\"ok\":{ok}}}\n"
                );
                fs::write(dir.join(&rel), &payload).unwrap();
                let digest = sha256_hex(payload.as_bytes());
                expected_jsonl.push_str(&format!(
                    "{{\"project\":\"{proj}\",\"root_task\":\"{root}\",\"seed\":7,\"arm\":\"{arm}\"}}\n"
                ));
                verified_jsonl.push_str(&format!(
                    "{{\"project\":\"{proj}\",\"root_task\":\"{root}\",\"seed\":7,\"arm\":\"{arm}\",\"success\":{ok},\"status\":\"completed\",\"evidence_ref\":\"{rel}\",\"evidence_sha256\":\"{digest}\",\"runner\":\"runner-a\",\"proposer\":\"proposer-a\"}}\n"
                ));
                verified_rows.push(ObservedTrialRow {
                    project: proj.clone(),
                    root_task: root.clone(),
                    seed: 7,
                    arm: arm.to_string(),
                    success: Some(ok),
                    status: "completed".to_string(),
                    evidence_ref: rel,
                    evidence_sha256: Some(digest),
                    runner: "runner-a".to_string(),
                    proposer: "proposer-a".to_string(),
                    sealed_leak_marker: false,
                });
                inline_rows.push(ObservedTrialRow {
                    project: proj.clone(),
                    root_task: root.clone(),
                    seed: 7,
                    arm: arm.to_string(),
                    success: Some(ok),
                    status: "completed".to_string(),
                    evidence_ref: format!("ev://{proj}/{i}/{arm}"),
                    evidence_sha256: None,
                    runner: "runner-a".to_string(),
                    proposer: "proposer-a".to_string(),
                    sealed_leak_marker: false,
                });
            }
        }
    }

    // 1. Inline-only without disk evidence MUST emit UNVERIFIED_STATS_ONLY (NEVER CONFIRMED_GAIN)!
    let inline_rep = evaluate_independent_review_with_evidence(
        &expected,
        &inline_rows,
        "independent-reviewer",
        1000,
        42,
        10.0,
        4,
        None,
    )
    .unwrap();
    assert!(!inline_rep.evidence_verified_on_disk);
    assert!(!inline_rep.meets_gain_threshold);
    assert_eq!(inline_rep.verdict, "UNVERIFIED_STATS_ONLY");
    assert!((inline_rep.project_equal_weight_delta_pp - 100.0).abs() < 1e-6);

    // 2. Complete verified on-disk evidence + SHA-256 -> emits CONFIRMED_GAIN!
    let ok_rep = evaluate_independent_review_with_evidence(
        &expected,
        &verified_rows,
        "independent-reviewer",
        1000,
        42,
        10.0,
        4,
        Some(&dir),
    )
    .unwrap();
    assert!(ok_rep.evidence_verified_on_disk);
    assert!(ok_rep.meets_gain_threshold);
    assert_eq!(ok_rep.verdict, "CONFIRMED_GAIN");
    assert!((ok_rep.row_weighted_delta_pp - 100.0).abs() < 1e-6);
    assert!((ok_rep.project_equal_weight_delta_pp - 100.0).abs() < 1e-6);

    // 3. Nonexistent evidence file on disk -> rejected (both with evidence_root and direct path)!
    let mut missing_file = verified_rows.clone();
    missing_file[0].evidence_ref = "does_not_exist.json".to_string();
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &missing_file,
            "independent-reviewer",
            500,
            42,
            0.0,
            1,
            Some(&dir),
        )
        .is_err()
    );
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &missing_file,
            "independent-reviewer",
            500,
            42,
            0.0,
            1,
            None,
        )
        .is_err()
    );

    // 4. Wrong evidence SHA-256 -> rejected!
    let mut wrong_sha = verified_rows;
    wrong_sha[0].evidence_sha256 = Some("0".repeat(64));
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &wrong_sha,
            "independent-reviewer",
            500,
            42,
            0.0,
            1,
            Some(&dir),
        )
        .is_err()
    );

    // 5. CLI end-to-end: verified JSONL + `--evidence-root` succeeds with CONFIRMED_GAIN;
    //    omitting `status` or setting `"pending"` fails closed!
    let exp_p = dir.join("expected.jsonl");
    let rows_p = dir.join("rows.jsonl");
    fs::write(&exp_p, &expected_jsonl).unwrap();
    fs::write(&rows_p, &verified_jsonl).unwrap();
    let cli_ok = run_review_stats_cli(&[
        "tv-train".into(),
        "review-stats".into(),
        "--expected".into(),
        exp_p.to_string_lossy().to_string(),
        "--rows".into(),
        rows_p.to_string_lossy().to_string(),
        "--reviewer".into(),
        "independent-reviewer".into(),
        "--evidence-root".into(),
        dir.to_string_lossy().to_string(),
        "--iterations".into(),
        "500".into(),
    ])
    .unwrap();
    assert!(
        cli_ok.contains("\"verdict\":\"CONFIRMED_GAIN\""),
        "{cli_ok}"
    );

    let pending_p = dir.join("rows_pending.jsonl");
    fs::write(
        &pending_p,
        verified_jsonl.replacen("\"completed\"", "\"pending\"", 1),
    )
    .unwrap();
    assert!(
        run_review_stats_cli(&[
            "tv-train".into(),
            "review-stats".into(),
            "--expected".into(),
            exp_p.to_string_lossy().to_string(),
            "--rows".into(),
            pending_p.to_string_lossy().to_string(),
            "--reviewer".into(),
            "independent-reviewer".into(),
            "--evidence-root".into(),
            dir.to_string_lossy().to_string(),
        ])
        .is_err()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t_tv11_per_trial_content_parsing_empty_json_flip_fail_closed_and_shared_jsonl() {
    let dir = std::env::temp_dir().join(format!("tv11_content_parse_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    // 3 project clusters x 2 arms = 6 rows (exact TV-11 audit regression shape!).
    let mut expected = Vec::new();
    let mut base_rows = Vec::new();
    for j in 0..3_usize {
        let proj = format!("P{j}");
        for arm in ["control", "candidate"] {
            let ok = arm == "candidate";
            expected.push(ExpectedTrialKey {
                project: proj.clone(),
                root_task: "root".to_string(),
                seed: 42,
                arm: arm.to_string(),
            });
            base_rows.push(ObservedTrialRow {
                project: proj.clone(),
                root_task: "root".to_string(),
                seed: 42,
                arm: arm.to_string(),
                success: Some(ok),
                status: "completed".to_string(),
                evidence_ref: String::new(),
                evidence_sha256: None,
                runner: "run".to_string(),
                proposer: "author".to_string(),
                sealed_leak_marker: false,
            });
        }
    }

    // (a) 6 rows referencing a shared `{}` empty JSON file with matching SHA-256 ->
    //     MUST downgrade to UNVERIFIED_STATS_ONLY, NEVER CONFIRMED_GAIN!
    let empty_file = dir.join("empty.json");
    fs::write(&empty_file, "{}").unwrap();
    let empty_sha = sha256_hex(b"{}");
    let empty_rows: Vec<ObservedTrialRow> = base_rows
        .iter()
        .map(|r| {
            let mut c = r.clone();
            c.evidence_ref = "empty.json".to_string();
            c.evidence_sha256 = Some(empty_sha.clone());
            c
        })
        .collect();
    let rep_empty = evaluate_independent_review_with_evidence(
        &expected,
        &empty_rows,
        "judge",
        1000,
        42,
        0.0,
        3,
        Some(&dir),
    )
    .unwrap();
    assert_eq!(rep_empty.verdict, "UNVERIFIED_STATS_ONLY");
    assert!(!rep_empty.evidence_verified_on_disk);
    assert!(!rep_empty.meets_gain_threshold);

    // (b) Complete per-trial evidence files succeed with CONFIRMED_GAIN, while keeping evidence
    //     intact and flipping inline `success` MUST fail closed!
    let mut per_file_rows = Vec::new();
    for (idx, r) in base_rows.iter().enumerate() {
        let fname = format!("r{idx}.json");
        let rec_json = format!(
            "{{\"project\":\"{}\",\"root_task\":\"{}\",\"seed\":{},\"arm\":\"{}\",\"success\":{},\"status\":\"completed\",\"runner\":\"{}\",\"proposer\":\"{}\"}}\n",
            r.project,
            r.root_task,
            r.seed,
            r.arm,
            r.success.unwrap(),
            r.runner,
            r.proposer
        );
        fs::write(dir.join(&fname), &rec_json).unwrap();
        let mut c = r.clone();
        c.evidence_ref = fname;
        c.evidence_sha256 = Some(sha256_hex(rec_json.as_bytes()));
        per_file_rows.push(c);
    }
    let rep_per_file = evaluate_independent_review_with_evidence(
        &expected,
        &per_file_rows,
        "judge",
        1000,
        42,
        0.0,
        3,
        Some(&dir),
    )
    .unwrap();
    assert_eq!(rep_per_file.verdict, "CONFIRMED_GAIN");
    assert!(rep_per_file.evidence_verified_on_disk);
    assert!(rep_per_file.meets_gain_threshold);

    // Flip inline `success` without modifying on-disk evidence -> MUST fail closed!
    let flipped_rows: Vec<ObservedTrialRow> = per_file_rows
        .iter()
        .map(|r| {
            let mut c = r.clone();
            c.success = Some(!r.success.unwrap());
            c
        })
        .collect();
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &flipped_rows,
            "judge",
            1000,
            42,
            0.0,
            3,
            Some(&dir),
        )
        .is_err(),
        "flipping inline success against intact on-disk evidence MUST fail closed"
    );

    // Runner mismatch / proposer mismatch against on-disk evidence -> MUST fail closed!
    let mut bad_runner = per_file_rows.clone();
    bad_runner[0].runner = "different-runner".to_string();
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &bad_runner,
            "judge",
            500,
            42,
            0.0,
            3,
            Some(&dir),
        )
        .is_err()
    );
    let mut bad_proposer = per_file_rows;
    bad_proposer[0].proposer = "different-proposer".to_string();
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &bad_proposer,
            "judge",
            500,
            42,
            0.0,
            3,
            Some(&dir),
        )
        .is_err()
    );

    // (c) Shared multi-record JSONL log containing all 6 matching records -> emits CONFIRMED_GAIN!
    let mut shared_jsonl = String::new();
    for r in &base_rows {
        shared_jsonl.push_str(&format!(
            "{{\"project\":\"{}\",\"root_task\":\"{}\",\"seed\":{},\"arm\":\"{}\",\"ok\":{},\"status\":\"completed\",\"runner\":\"{}\",\"proposer\":\"{}\"}}\n",
            r.project,
            r.root_task,
            r.seed,
            r.arm,
            r.success.unwrap(),
            r.runner,
            r.proposer
        ));
    }
    fs::write(dir.join("shared_trials.jsonl"), &shared_jsonl).unwrap();
    let shared_sha = sha256_hex(shared_jsonl.as_bytes());
    let shared_rows: Vec<ObservedTrialRow> = base_rows
        .iter()
        .map(|r| {
            let mut c = r.clone();
            c.evidence_ref = "shared_trials.jsonl".to_string();
            c.evidence_sha256 = Some(shared_sha.clone());
            c
        })
        .collect();
    let rep_shared = evaluate_independent_review_with_evidence(
        &expected,
        &shared_rows,
        "judge",
        1000,
        42,
        0.0,
        3,
        Some(&dir),
    )
    .unwrap();
    assert_eq!(rep_shared.verdict, "CONFIRMED_GAIN");
    assert!(rep_shared.evidence_verified_on_disk);
    assert!(rep_shared.meets_gain_threshold);

    // Shared JSON array log with all 6 matching records -> also emits CONFIRMED_GAIN!
    let array_entries: Vec<String> = base_rows
        .iter()
        .map(|r| {
            format!(
                "{{\"project\":\"{}\",\"root_task\":\"{}\",\"seed\":{},\"arm\":\"{}\",\"success\":{},\"status\":\"completed\",\"runner\":\"{}\",\"proposer\":\"{}\"}}",
                r.project,
                r.root_task,
                r.seed,
                r.arm,
                r.success.unwrap(),
                r.runner,
                r.proposer
            )
        })
        .collect();
    let shared_arr_json = format!("[{}]\n", array_entries.join(","));
    fs::write(dir.join("shared_trials_arr.json"), &shared_arr_json).unwrap();
    let arr_sha = sha256_hex(shared_arr_json.as_bytes());
    let arr_rows: Vec<ObservedTrialRow> = base_rows
        .iter()
        .map(|r| {
            let mut c = r.clone();
            c.evidence_ref = "shared_trials_arr.json".to_string();
            c.evidence_sha256 = Some(arr_sha.clone());
            c
        })
        .collect();
    let rep_arr = evaluate_independent_review_with_evidence(
        &expected,
        &arr_rows,
        "judge",
        1000,
        42,
        0.0,
        3,
        Some(&dir),
    )
    .unwrap();
    assert_eq!(rep_arr.verdict, "CONFIRMED_GAIN");
    assert!(rep_arr.evidence_verified_on_disk);

    // Shared JSONL log where one record's status is `"failed"` -> MUST fail closed!
    let bad_status_jsonl = shared_jsonl.replacen("\"completed\"", "\"failed\"", 1);
    fs::write(dir.join("bad_status.jsonl"), &bad_status_jsonl).unwrap();
    let bad_status_sha = sha256_hex(bad_status_jsonl.as_bytes());
    let bad_status_rows: Vec<ObservedTrialRow> = base_rows
        .iter()
        .map(|r| {
            let mut c = r.clone();
            c.evidence_ref = "bad_status.jsonl".to_string();
            c.evidence_sha256 = Some(bad_status_sha.clone());
            c
        })
        .collect();
    assert!(
        evaluate_independent_review_with_evidence(
            &expected,
            &bad_status_rows,
            "judge",
            500,
            42,
            0.0,
            3,
            Some(&dir),
        )
        .is_err()
    );

    let _ = fs::remove_dir_all(&dir);
}
