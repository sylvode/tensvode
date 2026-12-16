#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::test_fixtures::{
    SubprocEvalOutput, TempDirGuard, assert_lsq_finite_diff_parity, build_supernet_fixture,
    eval_tvqpack_from_disk, make_arm_receipt, matmul_x_wt, pack_sym_int_tvqpack,
    run_q39_subprocess_eval,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use tensvode_core_dtype::f16_to_f32;
use tensvode_quant_calibration::holdout_exposed_exit_code;
use tensvode_quant_codec::{dequantize_sym_int, quantize_sym_int};
use tensvode_quant_ops::correction_apply;
use tensvode_quant_pack::{
    AlignmentTier, PackageBuilder, ParentDependency, SegmentKey, SegmentRole,
};

#[test]
fn t_q37_pos() {
    let cancel = CancelToken::new();

    // 1. Exact zero folding drift across all symmetric bit widths {2, 3, 4, 6, 8},
    //    including canonical Q09 vector [6.9986, 2.5, -2.5], all-zero group, and partial tail group.
    let weights: Vec<f32> = vec![
        6.9986, 2.5, -2.5, 0.125, -1.75, 2.875, -0.05, 4.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        -0.91, 0.44, 0.77,
    ];
    for bits in [2_u8, 3, 4, 6, 8] {
        let cfg = QatGroupConfig {
            bits,
            group_size: 8,
            s_min: 1e-4,
            freeze_discrete_indices: false,
        };
        let (fq, saved) = qat_fake_quant(&weights, &cfg, &cancel).unwrap();
        let sym_enc = quantize_sym_int(&weights, bits, 8).unwrap();
        let sym_dec = dequantize_sym_int(&sym_enc).unwrap();
        let max_abs = fq
            .iter()
            .zip(sym_dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            max_abs, 0.0_f32,
            "folding drift must be exact 0.0 for bits={bits}"
        );
        for (a, b) in fq.iter().zip(sym_dec.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(saved.to_sym_int_tensor().unwrap(), sym_enc);
    }

    // 2. Analytical STE weight gradients + LSQ scale gradients verified via central finite diffs.
    let cfg4 = QatGroupConfig {
        bits: 4,
        group_size: 4,
        s_min: 0.05,
        freeze_discrete_indices: false,
    };
    let w_lsq: Vec<f32> = vec![1.15, -0.45, 2.30, -2.10, 0.33, -0.82, 0.57, -1.95];
    let (fq_lsq, saved_lsq) =
        qat_fake_quant_with_scales(&w_lsq, &[0.25, 0.20], &cfg4, &cancel).unwrap();
    assert_eq!(
        dequantize_sym_int(&saved_lsq.to_sym_int_tensor().unwrap()).unwrap(),
        fq_lsq
    );
    assert_eq!(
        saved_lsq.clip_mask,
        vec![false, false, true, true, false, false, false, true]
    );

    let grad_y: Vec<f32> = vec![0.7, -1.2, 0.5, -0.9, 1.3, 0.4, -0.6, 0.8];
    let grads = qat_ste_backward(&grad_y, &w_lsq, &saved_lsq, &cfg4, 0.01).unwrap();
    for i in 0..w_lsq.len() {
        assert_eq!(
            grads.grad_weights[i],
            if saved_lsq.clip_mask[i] {
                0.0
            } else {
                grad_y[i]
            }
        );
    }
    assert_lsq_finite_diff_parity(&w_lsq, &grad_y, &saved_lsq, &grads, 7.0);

    // Positive lower-bound projection s_new = (s - lr * dS).max(s_min).
    let clamped = qat_ste_backward(&[50.0; 8], &w_lsq, &saved_lsq, &cfg4, 10.0).unwrap();
    for g in 0..2 {
        assert!(clamped.updated_scales[g] >= cfg4.s_min);
        assert!(f16_to_f32(clamped.updated_f16_scales[g]) > 0.0);
    }

    // 3. Frozen discrete indices mode preserves discrete code digest across scale updates.
    let cfg_frozen = QatGroupConfig {
        bits: 4,
        group_size: 4,
        s_min: 1e-3,
        freeze_discrete_indices: true,
    };
    let digest_before = saved_lsq.discrete_codes_digest();
    let fgrads = qat_ste_backward(&grad_y, &w_lsq, &saved_lsq, &cfg_frozen, 0.02).unwrap();
    assert!(fgrads.grad_weights.iter().all(|&g| g == 0.0));
    let (_, saved_after) = qat_fake_quant_with_frozen_codes(
        &saved_lsq.quantized_codes,
        &fgrads.updated_scales,
        &cfg_frozen,
        &cancel,
    )
    .unwrap();
    assert_eq!(saved_after.discrete_codes_digest(), digest_before);

    // 4. Frozen-base QLoRA SHA-256 invariance guard.
    let mut base_segs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    base_segs.insert(
        "blk.0.attn_q.weight".to_owned(),
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    );
    base_segs.insert("blk.0.ffn_down.weight".to_owned(), vec![9, 8, 7, 6, 5, 4]);
    let whitelist: BTreeSet<String> = ["blk.0.attn_q.lora_a", "blk.0.attn_q.scales"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let guard =
        FrozenBaseGuard::from_raw_segments(BaseSourceKind::SignedTvqpack, &base_segs, whitelist)
            .unwrap();
    guard.assert_trainable_param("blk.0.attn_q.lora_a").unwrap();
    guard.verify_base_unchanged(&base_segs).unwrap();
    assert_eq!(TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF, "unsupported");
}

#[test]
fn t_q37_neg() {
    let cancel = CancelToken::new();

    // 1. Bare GGUF direct training ALWAYS refused with LossyNotAuthorized (exit 59).
    let mut base_segs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    base_segs.insert("blk.0.w".to_owned(), vec![10, 20, 30, 40]);
    let whitelist: BTreeSet<String> = ["blk.0.lora_a".to_owned()].into_iter().collect();
    let gguf_err =
        FrozenBaseGuard::from_raw_segments(BaseSourceKind::BareGguf, &base_segs, whitelist.clone())
            .unwrap_err();
    assert_eq!(
        gguf_err.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(gguf_err.cli_exit_code(), 59);

    // 2. Single-bit base mutation caught -> MerkleVerifyFailed (exit 62).
    let guard = FrozenBaseGuard::from_raw_segments(
        BaseSourceKind::LockedSafetensors,
        &base_segs,
        whitelist,
    )
    .unwrap();
    let mut mutated = base_segs.clone();
    mutated.get_mut("blk.0.w").unwrap()[2] ^= 0x01;
    let mut_err = guard.verify_base_unchanged(&mutated).unwrap_err();
    assert_eq!(
        mut_err.quant_code(),
        Some(QuantErrorCode::MerkleVerifyFailed)
    );
    assert_eq!(mut_err.cli_exit_code(), 62);

    // 3. Frozen base param or non-whitelisted param rejected -> DomainMismatch (exit 54).
    assert_eq!(
        guard
            .assert_trainable_param("blk.0.w")
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(
        guard
            .assert_trainable_param("blk.1.unlisted")
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    // 4. Invalid bit width, NaN weight, scale underflow, and cooperative cancellation.
    let bad_cfg = QatGroupConfig {
        bits: 5,
        group_size: 4,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    assert_eq!(
        qat_fake_quant(&[1.0, 2.0, 3.0, 4.0], &bad_cfg, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    let ok_cfg = QatGroupConfig {
        bits: 4,
        group_size: 4,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    assert_eq!(
        qat_fake_quant(&[1.0, f32::NAN, 0.0, 0.0], &ok_cfg, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(
        qat_fake_quant(&[1e-20, 0.0, 0.0, 0.0], &ok_cfg, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert!(matches!(
        qat_fake_quant(&[1.0, 2.0, 3.0, 4.0], &ok_cfg, &cancelled),
        Err(CoreError::Cancelled(_))
    ));
}

#[test]
fn t_q55_fit_pos() {
    let cancel = CancelToken::new();
    let parent_prefix = Digest::hash_domain("test_prefix", b"frozen_base_stage0");
    let coord_domain = Digest::hash_domain("test_coord", b"hadamard_b64_signs_then_h");

    // 1. Full-rank fit on tall (8x6) and wide (6x10) matrices: near-zero residual (< 1e-5)
    //    and exact parity with tensvode_quant_ops::correction_apply and explicit X @ (A @ B)^T.
    for (rows, cols) in [(8_usize, 6_usize), (6_usize, 10_usize)] {
        let e: Vec<f32> = (0..rows * cols)
            .map(|idx| {
                let (i, j) = (idx / cols, idx % cols);
                ((i as f32 + 1.0) * 0.37 - (j as f32 + 0.5) * 0.23).sin()
                    + 0.15 * ((i * 3 + j * 5) as f32).cos()
            })
            .collect();
        let full_rank = rows.min(cols);
        let corr = correction_fit_svd_or_power_iter(
            &e,
            rows,
            cols,
            full_rank,
            parent_prefix,
            coord_domain,
            None,
            &cancel,
        )
        .unwrap();
        assert!(!corr.descriptor.is_business_lora);
        assert_eq!(corr.descriptor.parent_prefix_digest, parent_prefix);
        assert_eq!(corr.descriptor.coord_domain_digest, coord_domain);
        assert!(corr.evaluate_residual(&e, None).unwrap().max_abs_err < 1e-5);

        let corr_repeat = correction_fit_svd_or_power_iter(
            &e,
            rows,
            cols,
            full_rank,
            parent_prefix,
            coord_domain,
            None,
            &cancel,
        )
        .unwrap();
        assert_eq!(corr.a, corr_repeat.a);
        assert_eq!(corr.b, corr_repeat.b);

        let m = 3_usize;
        let x_rot: Vec<f32> = (0..m * cols)
            .map(|t| ((t as f32) * 0.41 - 0.8).cos())
            .collect();
        let delta_y = correction_apply(
            &x_rot,
            m,
            cols,
            rows,
            &corr.descriptor,
            parent_prefix,
            coord_domain,
            &corr.a,
            &corr.b,
            None,
            &cancel,
        )
        .unwrap();
        let ab = corr.reconstruct().unwrap();
        let explicit_ab = matmul_x_wt(&x_rot, m, cols, &ab, rows);
        let explicit_e = matmul_x_wt(&x_rot, m, cols, &e, rows);
        for idx in 0..delta_y.len() {
            assert!((delta_y[idx] - explicit_ab[idx]).abs() < 1e-5);
            assert!((delta_y[idx] - explicit_e[idx]).abs() < 1e-4);
        }
    }

    // 2. Hessian-diagonal weighted fit strictly reduces weighted Frobenius error vs unweighted SVD.
    let e_diag: Vec<f32> = vec![
        2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.1,
    ];
    let h_diag: Vec<f32> = vec![0.1, 100.0, 1.0, 1.0];
    let uw = correction_fit_svd_or_power_iter(
        &e_diag,
        4,
        4,
        1,
        parent_prefix,
        coord_domain,
        None,
        &cancel,
    )
    .unwrap();
    let w = correction_fit_svd_or_power_iter(
        &e_diag,
        4,
        4,
        1,
        parent_prefix,
        coord_domain,
        Some(&h_diag),
        &cancel,
    )
    .unwrap();
    let uw_s = uw.evaluate_residual(&e_diag, Some(&h_diag)).unwrap();
    let w_s = w.evaluate_residual(&e_diag, Some(&h_diag)).unwrap();
    assert!(w_s.weighted_frobenius_err < uw_s.weighted_frobenius_err * 0.2);

    // 3. Large-matrix deflated power-iteration branch (min_dim > 128) recovers exact rank-2 matrix.
    let (big_n, big_k) = (132_usize, 132_usize);
    let mut big_e = vec![0.0_f32; big_n * big_k];
    for i in 0..big_n {
        let (u1, u2) = (((i as f32) * 0.07).sin(), ((i as f32) * 0.13).cos());
        for j in 0..big_k {
            let (v1, v2) = (((j as f32) * 0.05).cos(), ((j as f32) * 0.11).sin());
            big_e[i * big_k + j] = 1.5 * u1 * v1 + 0.6 * u2 * v2;
        }
    }
    let big_corr = correction_fit_svd_or_power_iter(
        &big_e,
        big_n,
        big_k,
        2,
        parent_prefix,
        coord_domain,
        None,
        &cancel,
    )
    .unwrap();
    assert!(
        big_corr
            .evaluate_residual(&big_e, None)
            .unwrap()
            .max_abs_err
            < 1e-4
    );
}

#[test]
fn t_q55_fit_neg() {
    let cancel = CancelToken::new();
    let p1 = Digest::hash_domain("test_prefix", b"p1");
    let p2 = Digest::hash_domain("test_prefix", b"p2");
    let c1 = Digest::hash_domain("test_coord", b"c1");
    let c2 = Digest::hash_domain("test_coord", b"c2");

    let e = vec![1.0_f32, 0.5, -0.25, 0.75];
    let corr = correction_fit_svd_or_power_iter(&e, 2, 2, 1, p1, c1, None, &cancel).unwrap();
    let x = vec![0.5_f32, -0.5];

    // Business LoRA alpha scaling forbidden -> DomainMismatch (exit 54).
    let alpha_err = correction_apply(
        &x,
        1,
        2,
        2,
        &corr.descriptor,
        p1,
        c1,
        &corr.a,
        &corr.b,
        Some(16.0),
        &cancel,
    )
    .unwrap_err();
    assert_eq!(alpha_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(alpha_err.cli_exit_code(), 54);

    // Mismatched parent prefix or coordinate domain -> DomainMismatch (exit 54).
    assert_eq!(
        corr.apply_to_rotated(&x, 1, p2, c1, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(
        corr.apply_to_rotated(&x, 1, p1, c2, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    // Zero prefix, zero domain, excessive rank, non-positive Hessian weights rejected.
    assert_eq!(
        correction_fit_svd_or_power_iter(&e, 2, 2, 1, Digest::zero(), c1, None, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ResidualChainBroken)
    );
    assert_eq!(
        correction_fit_svd_or_power_iter(&e, 2, 2, 1, p1, Digest::zero(), None, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(
        correction_fit_svd_or_power_iter(&e, 2, 2, 3, p1, c1, None, &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    assert_eq!(
        correction_fit_svd_or_power_iter(&e, 2, 2, 1, p1, c1, Some(&[1.0, 0.0]), &cancel)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

#[test]
fn t_q39_pos() {
    let x_eval: Vec<f32> = vec![0.1, 1.0, -0.8, 0.9, 0.1, -0.9, 1.0, -0.7];
    let targets: [usize; 2] = [0, 2];

    // Isolated child subprocess branch: zero shared memory, strictly disk TVQPACK reload.
    if let Ok(pkg_dir) = std::env::var("TV_Q39_SUBPROC_EVAL_PKG") {
        let out = eval_tvqpack_from_disk(Path::new(&pkg_dir), &x_eval, &targets);
        println!("TV_Q39_RESULT={}", serde_json::to_string(&out).unwrap());
        return;
    }

    let tmp = TempDirGuard::new("q39");
    let split_sha = Digest::hash_domain("split_manifest", b"dev_select_v1_clean");
    let cancel = CancelToken::new();

    // Col 0 holds a large outlier (6.0) on small activation (0.1), crushing 2-bit PTQ signal cols.
    let w_master: Vec<f32> = vec![
        6.0, 1.5, -1.4, 1.6, 6.0, -0.4, 0.3, -0.5, 6.0, -1.5, 1.6, -1.4, 6.0, 0.3, -0.2, 0.4,
    ];
    let t_master = quantize_sym_int(&w_master, 8, 4).unwrap();
    let t_ptq = quantize_sym_int(&w_master, 2, 4).unwrap();
    let t_short = quantize_sym_int(&w_master, 3, 4).unwrap();
    let cfg_full = QatGroupConfig {
        bits: 4,
        group_size: 4,
        s_min: 1e-4,
        freeze_discrete_indices: false,
    };
    let (fq_full, saved_full) = qat_fake_quant(&w_master, &cfg_full, &cancel).unwrap();
    let t_full = saved_full.to_sym_int_tensor().unwrap();
    let proxy_full_nll =
        compute_mean_nll_f64(&matmul_x_wt(&x_eval, 2, 4, &fq_full, 4), 4, &targets).unwrap();

    let arm_specs = [
        (RecoveryArmKind::MasterBaseline, "master", &t_master, None),
        (RecoveryArmKind::UnrecoveredPtq, "ptq", &t_ptq, None),
        (
            RecoveryArmKind::ShortBudgetControl,
            "short_ctrl",
            &t_short,
            Some(proxy_full_nll + 0.02),
        ),
        (
            RecoveryArmKind::FullRecovered,
            "full_rec",
            &t_full,
            Some(proxy_full_nll),
        ),
    ];

    let mut raw_outputs: BTreeMap<RecoveryArmKind, (SubprocEvalOutput, Option<f64>)> =
        BTreeMap::new();
    for (arm, dir_name, tensor, proxy_nll) in arm_specs {
        let pkg_dir = tmp.path().join(dir_name);
        let vid = Digest::hash_domain("variant", dir_name.as_bytes());
        let expected_root = pack_sym_int_tvqpack(&pkg_dir, "lm_head.weight", vid, tensor);
        let parsed = run_q39_subprocess_eval(&pkg_dir, expected_root);
        raw_outputs.insert(arm, (parsed, proxy_nll));
    }

    let master_logits = raw_outputs[&RecoveryArmKind::MasterBaseline]
        .0
        .logits
        .clone();
    let mut receipts = Vec::new();
    for arm in RecoveryArmKind::ALL {
        let (out, proxy_nll) = &raw_outputs[&arm];
        let score =
            evaluate_reloaded_logits_vs_master(&master_logits, &out.logits, 4, Some(&targets))
                .unwrap();
        receipts.push(ArmEvalReceipt {
            arm,
            reload_source: ReloadSourceKind::SubprocessDiskTvqpack,
            subprocess_pid: Some(out.pid),
            package_root_digest: out.root_digest,
            dev_select_split_sha256: split_sha,
            proxy_nll: *proxy_nll,
            reloaded_nll: out.nll,
            kl_vs_master: score.kl_div,
            top1_agree: score.top1_agree,
            code_exec_pass_rate: 1.0,
        });
    }

    let report = compare_four_arms(&receipts, "dev_select_v1").unwrap();
    let reenc_loss = report.reencoding_loss.unwrap();
    assert!(reenc_loss.abs() < 1e-12);
    let diff = (report.proxy_training_gain.unwrap() - reenc_loss) - report.net_reloaded_nll_gain;
    assert!(diff.abs() < 1e-12);
    assert!(report.net_reloaded_nll_gain > 0.0 && !report.is_negative_or_no_gain);
    assert!(report.kl_reduction > 0.0);

    // Negative/no-gain recovery outcome preserved honestly without hiding or erroring.
    let mut neg_receipts = receipts;
    let ptq_nll = neg_receipts[1].reloaded_nll;
    neg_receipts[3].proxy_nll = Some(ptq_nll - 0.15);
    neg_receipts[3].reloaded_nll = ptq_nll + 0.05;
    let neg_report = compare_four_arms(&neg_receipts, "dev_select_v1").unwrap();
    assert!(neg_report.is_negative_or_no_gain);
    assert!((neg_report.net_reloaded_nll_gain - (-0.05)).abs() < 1e-12);
    assert!((neg_report.reencoding_loss.unwrap() - 0.20).abs() < 1e-12);
}

#[test]
fn t_q39_neg() {
    let s = Digest::hash_domain("split_manifest", b"dev_select");
    let disk = ReloadSourceKind::SubprocessDiskTvqpack;
    let proxy = ReloadSourceKind::InProcessFakeQuantProxy;

    // 1. In-process fake-quant proxy rejected with ClosureIncomplete (exit 58).
    let proxy_arms = vec![
        make_arm_receipt(RecoveryArmKind::MasterBaseline, disk, Some(1001), s),
        make_arm_receipt(RecoveryArmKind::UnrecoveredPtq, disk, Some(1002), s),
        make_arm_receipt(RecoveryArmKind::ShortBudgetControl, disk, Some(1003), s),
        make_arm_receipt(RecoveryArmKind::FullRecovered, proxy, Some(1004), s),
    ];
    let err = compare_four_arms(&proxy_arms, "dev_select").unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ClosureIncomplete));
    assert_eq!(err.cli_exit_code(), 58);

    // 2. Missing subprocess_pid rejected with ClosureIncomplete (exit 58).
    let no_pid = vec![
        make_arm_receipt(RecoveryArmKind::MasterBaseline, disk, Some(1001), s),
        make_arm_receipt(RecoveryArmKind::UnrecoveredPtq, disk, Some(1002), s),
        make_arm_receipt(RecoveryArmKind::ShortBudgetControl, disk, None, s),
        make_arm_receipt(RecoveryArmKind::FullRecovered, disk, Some(1004), s),
    ];
    assert_eq!(
        compare_four_arms(&no_pid, "dev_select")
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );

    // 3. Sealed holdout leakage blocked with HOLDOUT_EXPOSED (exit 32).
    let good = vec![
        make_arm_receipt(RecoveryArmKind::MasterBaseline, disk, Some(2001), s),
        make_arm_receipt(RecoveryArmKind::UnrecoveredPtq, disk, Some(2002), s),
        make_arm_receipt(RecoveryArmKind::ShortBudgetControl, disk, Some(2003), s),
        make_arm_receipt(RecoveryArmKind::FullRecovered, disk, Some(2004), s),
    ];
    assert_eq!(
        holdout_exposed_exit_code(&compare_four_arms(&good, "sealed_holdout").unwrap_err()),
        Some(32)
    );

    // 4. Mismatched dev_select split digest -> exit 54; missing arm -> exit 58.
    let mut mismatch = good.clone();
    mismatch[2].dev_select_split_sha256 = Digest::hash_domain("split_manifest", b"other");
    assert_eq!(
        compare_four_arms(&mismatch, "dev_select")
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(
        compare_four_arms(&good[..3], "dev_select")
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
}

#[test]
fn t_q41_handoff_pos() {
    let tmp = TempDirGuard::new("q41_pos");
    let supernet_dir = tmp.path().join("supernet_pkg");
    let subnet_dir = tmp.path().join("extracted_subnet_pkg");
    let (manifest, ids) = build_supernet_fixture(&supernet_dir);

    manifest.validate().unwrap();
    assert_ne!(manifest.digest(), Digest::zero());

    // Allowed training sample passes supernet isolation check.
    manifest
        .validate_supernet_training_sample("train_hi_hi", &[ids[0].clone(), ids[2].clone()])
        .unwrap();

    // Extract a parent-free standalone target subnet (unseen mixed approved combination).
    let target_subnet = vec![ids[0].clone(), ids[3].clone()];
    let (caps, pubkeys) = (BTreeSet::new(), BTreeMap::new());
    let extracted = manifest
        .extract_standalone_subnet_package(
            &supernet_dir,
            &target_subnet,
            &subnet_dir,
            &caps,
            &pubkeys,
            None,
        )
        .unwrap();
    assert!(extracted.manifest.parent_dependency.is_none());

    // Delete parent supernet directory completely and verify standalone subnet still passes 100%.
    fs::remove_dir_all(&supernet_dir).unwrap();
    assert!(!supernet_dir.exists());

    let verified_root =
        verify_standalone_subnet_without_parent(&subnet_dir, &target_subnet, &caps, &pubkeys, None)
            .unwrap();
    assert_eq!(verified_root, extracted.root_digest);
}

#[test]
fn t_q41_handoff_neg() {
    let tmp = TempDirGuard::new("q41_neg");
    let supernet_dir = tmp.path().join("supernet_pkg");
    let (manifest, ids) = build_supernet_fixture(&supernet_dir);
    let (caps, pubkeys) = (BTreeSet::new(), BTreeMap::new());

    // 1. Unapproved variant ID rejected during training & extraction -> DomainMismatch (exit 54).
    let rogue = vec![
        (
            "blk.0.w".to_owned(),
            Digest::hash_domain("variant", b"rogue_q1"),
        ),
        ids[2].clone(),
    ];
    let err_unapproved = manifest
        .validate_supernet_training_sample("rogue", &rogue)
        .unwrap_err();
    assert_eq!(
        err_unapproved.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(err_unapproved.cli_exit_code(), 54);
    assert_eq!(
        manifest
            .extract_standalone_subnet_package(
                &supernet_dir,
                &rogue,
                &tmp.path().join("rogue_out"),
                &caps,
                &pubkeys,
                None,
            )
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    // 2. Training on unseen_combination_ids rejected by explicit ID or by canonical selectors.
    let unseen = vec![ids[0].clone(), ids[3].clone()];
    assert_eq!(
        manifest
            .validate_supernet_training_sample("unseen_mixed_hi_lo", &unseen)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    assert_eq!(
        manifest
            .validate_supernet_training_sample("disguised_alias", &unseen)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    // 3. Sealed split in data_roles rejected -> HOLDOUT_EXPOSED (exit 32); bad schema -> exit 50.
    let mut leaked = manifest.clone();
    leaked
        .data_roles
        .insert("eval".to_owned(), "sealed_holdout_v1".to_owned());
    assert_eq!(
        holdout_exposed_exit_code(&leaked.validate().unwrap_err()),
        Some(32)
    );

    let mut bad_schema = manifest.clone();
    bad_schema.schema = "tv-handoff/v99".to_owned();
    assert_eq!(
        bad_schema.validate().unwrap_err().quant_code(),
        Some(QuantErrorCode::UnknownFormat)
    );

    // 4. Delta package with parent_dependency rejected by standalone subnet verifier -> exit 58.
    let delta_dir = tmp.path().join("delta_not_standalone");
    let mut delta_builder = PackageBuilder::new(
        "qwen3_supernet",
        "rev_q41",
        Digest::hash_domain("graph", b"supernet_2layer"),
        Digest::hash_domain("binding", b"delta_child"),
    );
    delta_builder.with_parent_dependency(ParentDependency {
        parent_root_digest: manifest.base_package_digest,
        parent_binding_id: Digest::hash_domain("binding", b"supernet_all4"),
    });
    delta_builder.add_segment(
        SegmentKey::new("blk.0.w", ids[0].1, SegmentRole::Codes, 0, 0),
        AlignmentTier::Regular64,
        vec![0x41_u8; 64],
    );
    delta_builder.seal(&delta_dir, None).unwrap();
    let delta_err = verify_standalone_subnet_without_parent(
        &delta_dir,
        &[ids[0].clone()],
        &caps,
        &pubkeys,
        None,
    )
    .unwrap_err();
    assert_eq!(
        delta_err.quant_code(),
        Some(QuantErrorCode::ClosureIncomplete)
    );
    assert_eq!(delta_err.cli_exit_code(), 58);
}
