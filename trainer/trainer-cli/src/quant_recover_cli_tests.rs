#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use tensvode_core_error::QuantErrorCode;
use tensvode_export_layout::{AlignmentTier, PackageBuilder, SegmentKey, SegmentRole};
use tensvode_quant_recovery::{
    AHandoffManifest, ApprovedVariantEntry, Digest, HANDOFF_SCHEMA_V1, RecoveryComparisonReport,
    verify_standalone_subnet_without_parent,
};

use crate::execute_tv_train_args;
use crate::quant_recover_cmd::{QUANT_RECOVER_WORKER_EVAL_ENV, QUANT_RECOVER_WORKER_PKG_ENV};

fn build_supernet_cli_fixture(supernet_dir: &Path) -> (AHandoffManifest, Vec<(String, Digest)>) {
    let v0_hi = Digest::hash_domain("cli_variant", b"l0_int4");
    let v0_lo = Digest::hash_domain("cli_variant", b"l0_int2");
    let v1_hi = Digest::hash_domain("cli_variant", b"l1_int4");
    let v1_lo = Digest::hash_domain("cli_variant", b"l1_int2");

    let graph_ref = Digest::hash_domain("cli_graph", b"supernet_q41");
    let binding_id = Digest::hash_domain("cli_binding", b"supernet_q41_all4");
    let mut builder = PackageBuilder::new("qwen3_supernet", "rev_q41_cli", graph_ref, binding_id);
    for (pk, vid, bytes) in [
        ("blk.0.w", v0_hi, vec![0x41_u8; 64]),
        ("blk.0.w", v0_lo, vec![0x21_u8; 32]),
        ("blk.1.w", v1_hi, vec![0x42_u8; 64]),
        ("blk.1.w", v1_lo, vec![0x22_u8; 32]),
    ] {
        builder.add_segment(
            SegmentKey::new(pk, vid, SegmentRole::Codes, 0, 0),
            AlignmentTier::Regular64,
            bytes,
        );
        builder.add_segment(
            SegmentKey::new(pk, vid, SegmentRole::Scales, 0, 0),
            AlignmentTier::Regular64,
            0x3800_u16.to_le_bytes().to_vec(),
        );
    }
    let summary = builder.seal(supernet_dir, None).unwrap();

    let mk =
        |pk: &str, vid: Digest, fmt: &str, bpw: u32, lat: u64, bytes: u64| ApprovedVariantEntry {
            param_key_id: pk.to_owned(),
            variant_id: vid,
            format_id: fmt.to_owned(),
            bpw_x100: bpw,
            measured_latency_us: lat,
            measured_bytes: bytes,
            device_fingerprint: "apple_m4_metal_v1".to_owned(),
        };
    let approved_variants = vec![
        mk("blk.0.w", v0_hi, "tv.sym_int4_v1", 450, 120, 66),
        mk("blk.0.w", v0_lo, "tv.sym_int2_v1", 250, 80, 34),
        mk("blk.1.w", v1_hi, "tv.sym_int4_v1", 450, 125, 66),
        mk("blk.1.w", v1_lo, "tv.sym_int2_v1", 250, 82, 34),
    ];

    let combo_hi = vec![
        AHandoffManifest::variant_selector("blk.0.w", v0_hi),
        AHandoffManifest::variant_selector("blk.1.w", v1_hi),
    ];
    let combo_lo = vec![
        AHandoffManifest::variant_selector("blk.0.w", v0_lo),
        AHandoffManifest::variant_selector("blk.1.w", v1_lo),
    ];
    let unseen_combo = vec![
        AHandoffManifest::variant_selector("blk.0.w", v0_hi),
        AHandoffManifest::variant_selector("blk.1.w", v1_lo),
    ];
    let mut unseen_combination_ids = BTreeSet::new();
    unseen_combination_ids.insert(AHandoffManifest::canonical_combination_id(&unseen_combo));
    unseen_combination_ids.insert("unseen_mixed_hi_lo".to_owned());

    let data_roles = BTreeMap::from([
        ("supernet_train".to_owned(), "train_corpus_v1".to_owned()),
        ("budget_select".to_owned(), "dev_select_v1".to_owned()),
    ]);
    let manifest = AHandoffManifest {
        schema: HANDOFF_SCHEMA_V1.to_owned(),
        base_package_digest: summary.root_digest,
        approved_variants,
        allowed_subnet_combinations: vec![combo_hi, combo_lo],
        unseen_combination_ids,
        data_roles,
        surgery_map: BTreeMap::new(),
    };
    let ids = vec![
        ("blk.0.w".to_owned(), v0_hi),
        ("blk.0.w".to_owned(), v0_lo),
        ("blk.1.w".to_owned(), v1_hi),
        ("blk.1.w".to_owned(), v1_lo),
    ];
    (manifest, ids)
}

#[test]
fn t_q39_cli_pos() {
    // Isolated zero-shared-memory child subprocess branch executing the real `--eval-reload-worker` CLI mode!
    if let (Ok(pkg), Ok(ev)) = (
        std::env::var(QUANT_RECOVER_WORKER_PKG_ENV),
        std::env::var(QUANT_RECOVER_WORKER_EVAL_ENV),
    ) {
        let out = execute_tv_train_args(&[
            "tv-train".into(),
            "quant-recover".into(),
            "--eval-reload-worker".into(),
            "--package".into(),
            pkg,
            "--eval-input".into(),
            ev,
        ])
        .unwrap();
        println!("{out}");
        return;
    }

    let dir = std::env::temp_dir().join(format!("tv_q39_cli_pos_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let out_str = dir.to_string_lossy().to_string();

    let summary = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        out_str,
        "--base-source".into(),
        "signed-tvqpack".into(),
        "--eval-split".into(),
        "dev_select_v1".into(),
        "--steps".into(),
        "8".into(),
        "--bits".into(),
        "4".into(),
        "--group-size".into(),
        "4".into(),
        "--timeout-secs".into(),
        "1800".into(),
        "--demo-fixture".into(),
        "--worker-test-filter".into(),
        "quant_recover_cmd::quant_recover_cli_tests::t_q39_cli_pos".into(),
    ])
    .unwrap();

    assert!(
        summary.contains("reload_source=subprocess_disk_tvqpack"),
        "{summary}"
    );
    assert!(summary.contains("base_frozen_verified=true"), "{summary}");

    // Verify all 4 real TVQPACK packages were written and the JSON report reflects zero-drift disk reload!
    for arm_name in ["master", "ptq", "short_ctrl", "full_rec"] {
        assert!(
            dir.join("packages")
                .join(arm_name)
                .join("quant.manifest.json")
                .is_file()
        );
    }
    let report_raw = fs::read(dir.join("quant_recovery_report.json")).unwrap();
    let report: RecoveryComparisonReport = serde_json::from_slice(&report_raw).unwrap();
    assert_eq!(report.arms.len(), 4);
    let parent_pid = std::process::id();
    for rec in report.arms.values() {
        assert_ne!(rec.subprocess_pid, Some(parent_pid));
        assert!(rec.subprocess_pid.unwrap() > 0);
    }
    assert!(
        report.reencoding_loss.unwrap().abs() < 1e-12,
        "zero-drift QAT folding must have ~0.0 disk re-encoding loss, got {:?}",
        report.reencoding_loss
    );
    assert!(
        report.net_reloaded_nll_gain > 0.0 && !report.is_negative_or_no_gain,
        "expected positive reloaded recovery gain: {report:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t_q39_cli_neg() {
    let dir = std::env::temp_dir().join(format!("tv_q39_cli_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let out_str = dir.to_string_lossy().to_string();

    // 1. Bare GGUF direct training refused with LossyNotAuthorized (exit 59).
    let gguf_flag_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        out_str.clone(),
        "--base-source".into(),
        "bare-gguf".into(),
    ])
    .unwrap_err();
    assert_eq!(
        gguf_flag_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(gguf_flag_err.cli_exit_code(), 59);

    let gguf_path_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        out_str.clone(),
        "--base-model".into(),
        "/tmp/model-q4_k_m.gguf".into(),
    ])
    .unwrap_err();
    assert_eq!(
        gguf_path_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(gguf_path_err.cli_exit_code(), 59);

    // 2. In-process FP32 proxy evaluation strictly refused with ClosureIncomplete (exit 58).
    let proxy_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        out_str.clone(),
        "--eval-mode".into(),
        "in-process-proxy".into(),
    ])
    .unwrap_err();
    assert_eq!(
        proxy_err.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(proxy_err.cli_exit_code(), 58);

    // 3. Sealed holdout evaluation split refused with HOLDOUT_EXPOSED (exit 32).
    let holdout_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        out_str.clone(),
        "--eval-split".into(),
        "sealed_holdout".into(),
        "--use-in-process-proxy".into(),
    ])
    .unwrap_err();
    assert!(
        holdout_err
            .to_string()
            .contains("HOLDOUT_EXPOSED (exit 32)"),
        "unexpected holdout error: {holdout_err}"
    );

    // 4. Timeout above hard 30-minute V100 cap (1800s) refused with BudgetInfeasible (exit 61).
    let timeout_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        out_str,
        "--timeout-secs".into(),
        "1801".into(),
    ])
    .unwrap_err();
    assert_eq!(
        timeout_err.quant_code(),
        Some(QuantErrorCode::BudgetInfeasible)
    );
    assert_eq!(timeout_err.cli_exit_code(), 61);

    // 5. Audit-19 T01: Corrupt single .safetensors file MUST fail closed (no silent 4x4 fallback).
    let corrupt_st = dir.join("corrupt.safetensors");
    fs::create_dir_all(&dir).unwrap();
    fs::write(&corrupt_st, b"not-a-valid-safetensors-file").unwrap();
    let corrupt_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        dir.join("out_corrupt").to_string_lossy().to_string(),
        "--base-source".into(),
        "locked-safetensors".into(),
        "--base-model".into(),
        corrupt_st.to_string_lossy().to_string(),
    ])
    .unwrap_err();
    assert_eq!(
        corrupt_err.quant_code(),
        Some(QuantErrorCode::UnknownFormat)
    );

    // 6. Audit-19 T01: Omitting --base-model without explicit --demo-fixture MUST fail closed.
    let missing_base_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        dir.join("out_nobase").to_string_lossy().to_string(),
    ])
    .unwrap_err();
    assert!(
        missing_base_err.to_string().contains("--base-model"),
        "unexpected error: {missing_base_err}"
    );

    // 7. Audit-19 T08: Out-of-range --bits 260 (previously truncated via `as u8` to 4) MUST fail.
    let bad_bits_260 = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        dir.join("out_bits").to_string_lossy().to_string(),
        "--bits".into(),
        "260".into(),
        "--demo-fixture".into(),
    ])
    .unwrap_err();
    assert!(
        bad_bits_260.to_string().contains("invalid --bits"),
        "unexpected error: {bad_bits_260}"
    );
    let bad_bits_0 = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-recover".into(),
        "--out".into(),
        dir.join("out_bits0").to_string_lossy().to_string(),
        "--bits".into(),
        "0".into(),
        "--demo-fixture".into(),
    ])
    .unwrap_err();
    assert!(
        bad_bits_0.to_string().contains("minimum bound")
            || bad_bits_0.to_string().contains("--bits"),
        "unexpected error: {bad_bits_0}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t_q41_cli_pos() {
    let dir = std::env::temp_dir().join(format!("tv_q41_cli_pos_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let supernet_dir = dir.join("supernet_pkg");
    let subnet_dir = dir.join("standalone_subnet");
    let manifest_path = dir.join("handoff_manifest.json");
    let receipt_path = dir.join("handoff_receipt.json");
    let (manifest, ids) = build_supernet_cli_fixture(&supernet_dir);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let train_csv = format!(
        "{},{}",
        AHandoffManifest::variant_selector(&ids[0].0, ids[0].1),
        AHandoffManifest::variant_selector(&ids[2].0, ids[2].1),
    );
    let extract_csv = format!(
        "{},{}",
        AHandoffManifest::variant_selector(&ids[0].0, ids[0].1),
        AHandoffManifest::variant_selector(&ids[3].0, ids[3].1),
    );

    let out = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-handoff".into(),
        "--manifest".into(),
        manifest_path.to_string_lossy().to_string(),
        "--supernet-package".into(),
        supernet_dir.to_string_lossy().to_string(),
        "--out".into(),
        subnet_dir.to_string_lossy().to_string(),
        "--train-combo".into(),
        "train_hi_hi".into(),
        "--train-variants".into(),
        train_csv,
        "--extract-variants".into(),
        extract_csv,
        "--remove-parent".into(),
        "--receipt-out".into(),
        receipt_path.to_string_lossy().to_string(),
    ])
    .unwrap();

    assert!(out.contains("schema=tv-handoff/v1"), "{out}");
    assert!(out.contains("parent_removed=true"), "{out}");
    assert!(out.contains("verified_without_parent=true"), "{out}");
    assert!(!supernet_dir.exists(), "parent supernet must be removed");
    assert!(receipt_path.is_file());

    let (caps, pubkeys) = (BTreeSet::new(), BTreeMap::new());
    let expected = vec![ids[0].clone(), ids[3].clone()];
    let root =
        verify_standalone_subnet_without_parent(&subnet_dir, &expected, &caps, &pubkeys, None)
            .unwrap();
    assert!(out.contains(&root.to_hex()), "{out}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn t_q41_cli_neg() {
    let dir = std::env::temp_dir().join(format!("tv_q41_cli_neg_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let supernet_dir = dir.join("supernet_pkg");
    let manifest_path = dir.join("handoff_manifest.json");
    let (manifest, ids) = build_supernet_cli_fixture(&supernet_dir);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let extract_ok_csv = format!(
        "{},{}",
        AHandoffManifest::variant_selector(&ids[0].0, ids[0].1),
        AHandoffManifest::variant_selector(&ids[3].0, ids[3].1),
    );

    // 1. Unapproved variant during B-side supernet training rejected -> DomainMismatch (exit 54).
    let rogue_vid = Digest::hash_domain("cli_variant", b"unapproved_q1");
    let rogue_csv = format!(
        "{},{}",
        AHandoffManifest::variant_selector("blk.0.w", rogue_vid),
        AHandoffManifest::variant_selector(&ids[2].0, ids[2].1),
    );
    let rogue_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-handoff".into(),
        "--manifest".into(),
        manifest_path.to_string_lossy().to_string(),
        "--supernet-package".into(),
        supernet_dir.to_string_lossy().to_string(),
        "--out".into(),
        dir.join("out_rogue").to_string_lossy().to_string(),
        "--train-combo".into(),
        "rogue_step".into(),
        "--train-variants".into(),
        rogue_csv,
        "--extract-variants".into(),
        extract_ok_csv.clone(),
    ])
    .unwrap_err();
    assert_eq!(rogue_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(rogue_err.cli_exit_code(), 54);

    // 2. Unseen combination leaked into B-side training rejected -> DomainMismatch (exit 54).
    let unseen_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-handoff".into(),
        "--manifest".into(),
        manifest_path.to_string_lossy().to_string(),
        "--supernet-package".into(),
        supernet_dir.to_string_lossy().to_string(),
        "--out".into(),
        dir.join("out_unseen").to_string_lossy().to_string(),
        "--train-combo".into(),
        "unseen_mixed_hi_lo".into(),
        "--train-variants".into(),
        extract_ok_csv.clone(),
        "--extract-variants".into(),
        extract_ok_csv.clone(),
    ])
    .unwrap_err();
    assert_eq!(
        unseen_err.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(unseen_err.cli_exit_code(), 54);

    // 3. Sealed holdout split in manifest data_roles rejected -> HOLDOUT_EXPOSED (exit 32).
    let mut leaked = manifest.clone();
    leaked
        .data_roles
        .insert("eval".to_owned(), "sealed_holdout".to_owned());
    let leaked_path = dir.join("leaked_manifest.json");
    fs::write(&leaked_path, serde_json::to_vec_pretty(&leaked).unwrap()).unwrap();
    let leak_err = execute_tv_train_args(&[
        "tv-train".into(),
        "quant-handoff".into(),
        "--manifest".into(),
        leaked_path.to_string_lossy().to_string(),
        "--supernet-package".into(),
        supernet_dir.to_string_lossy().to_string(),
        "--out".into(),
        dir.join("out_leaked").to_string_lossy().to_string(),
        "--extract-variants".into(),
        extract_ok_csv,
    ])
    .unwrap_err();
    assert!(
        leak_err.to_string().contains("HOLDOUT_EXPOSED (exit 32)"),
        "unexpected leak error: {leak_err}"
    );

    let _ = fs::remove_dir_all(&dir);
}
