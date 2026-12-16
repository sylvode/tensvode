#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::fp16::{f16_to_f32, f32_to_f16_rne};
use crate::tests_fit::{run_q54_neg, run_q54_pos, run_q76_neg, run_q76_pos};
use crate::*;
use std::collections::BTreeMap;

fn sample(id: &str, cluster: &str, domain: &str, tokens: usize) -> SplitSample {
    SplitSample {
        sample_id: id.to_string(),
        source_cluster_id: cluster.to_string(),
        domain: domain.to_string(),
        token_count: tokens,
    }
}

pub(crate) fn deterministic_vec(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 33) as u32) as f64 / (u32::MAX as f64);
        out.push(((bits * 2.0 - 1.0) * 1.75) as f32);
    }
    out
}

#[test]
fn t_fp16_exhaustive_roundtrip_and_sym_int_golden_scale() {
    for bits in 0_u16..=u16::MAX {
        let exp = (bits >> 10) & 0x1F;
        let mant = bits & 0x03FF;
        if exp == 31 && mant != 0 {
            assert!(f16_to_f32(bits).is_nan());
            continue;
        }
        let val = f16_to_f32(bits);
        let rt = f32_to_f16_rne(val);
        assert_eq!(rt, bits, "FP16 roundtrip mismatch at 0x{bits:04x}");
    }
    let s_raw = 6.9986_f32 / 7.0_f32;
    assert_eq!(f32_to_f16_rne(s_raw), 0x3C00);
    assert_eq!(f16_to_f32(0x3C00), 1.0_f32);
}

#[test]
fn t_q20_pos() {
    let mut map_a = BTreeMap::new();
    map_a.insert(
        SplitRole::Train,
        vec![
            sample("tr_2", "repo_b", "code", 2048),
            sample("tr_1", "repo_a", "code", 1024),
        ],
    );
    map_a.insert(
        SplitRole::Calib,
        vec![
            sample("ca_1", "doc_x", "prose", 1024),
            sample("ca_2", "doc_y", "math", 1024),
        ],
    );
    map_a.insert(
        SplitRole::DevSelect,
        vec![sample("dv_1", "sess_m", "chat", 1024)],
    );
    map_a.insert(
        SplitRole::SealedHoldout,
        vec![sample("sh_1", "blind_z", "code", 4096)],
    );

    let mut map_b = map_a.clone();
    map_b.get_mut(&SplitRole::Train).unwrap().reverse();
    let m_a = SplitManifest::build(map_a).unwrap();
    let m_b = SplitManifest::build(map_b).unwrap();
    assert_eq!(m_a.manifest_sha256, m_b.manifest_sha256);
    m_a.validate().unwrap();
    let calib_samples = m_a
        .select_for_calibration("calib_v1", SplitRole::Calib)
        .unwrap();
    assert_eq!(calib_samples.len(), 2);

    // Multi-threaded chunked merge == single-threaded digest bit-for-bit.
    let num_tokens = 257_usize;
    let num_channels = 6_usize;
    let mut acts = deterministic_vec(num_tokens * num_channels, 0x2026_1216);
    for tok in 0..num_tokens {
        acts[tok * num_channels] = if tok % 2 == 0 {
            16_777_216.0_f32
        } else {
            16_777_218.0_f32
        };
    }

    let cancel = CancelToken::new();
    let single = stats_observe_activations(
        "calib_v1",
        SplitRole::Calib,
        &acts,
        num_tokens,
        num_channels,
        &cancel,
    )
    .unwrap();

    let splits = [(0, 31), (31, 100), (100, 179), (179, num_tokens)];
    let chunk_stats: Vec<ChannelObserveStats> = std::thread::scope(|scope| {
        let handles: Vec<_> = splits
            .iter()
            .map(|&(start, end)| {
                let slice = &acts[start * num_channels..end * num_channels];
                let tok = cancel.clone();
                scope.spawn(move || {
                    stats_observe_activations(
                        "calib_v1",
                        SplitRole::Calib,
                        slice,
                        end - start,
                        num_channels,
                        &tok,
                    )
                    .unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let left = chunk_stats[0].merge(&chunk_stats[1]).unwrap();
    let right = chunk_stats[2].merge(&chunk_stats[3]).unwrap();
    let tree_merged = left.merge(&right).unwrap();
    assert_eq!(single.digest, tree_merged.digest);
    for (s_ch, m_ch) in single.channels.iter().zip(tree_merged.channels.iter()) {
        assert_eq!(s_ch.digest(), m_ch.digest());
        assert_eq!(s_ch.count, m_ch.count);
        assert_eq!(s_ch.mean.to_bits(), m_ch.mean.to_bits());
        assert_eq!(s_ch.m2.to_bits(), m_ch.m2.to_bits());
        assert_eq!(s_ch.abs_max.to_bits(), m_ch.abs_max.to_bits());
        assert_eq!(
            s_ch.quantile_abs(0.90).unwrap().to_bits(),
            m_ch.quantile_abs(0.90).unwrap().to_bits()
        );
    }
    let rev_merged = chunk_stats[3]
        .merge(&chunk_stats[1])
        .unwrap()
        .merge(&chunk_stats[2].merge(&chunk_stats[0]).unwrap())
        .unwrap();
    assert_eq!(single.digest, rev_merged.digest);
    assert!((single.channels[0].variance() - 1.0).abs() < 1e-3);

    // Cold-expert p90 conservative prior.
    let mut layer_recs: Vec<ExpertSensitivityRecord> = (0_u32..10)
        .map(|i| ExpertSensitivityRecord {
            layer_idx: 3,
            origin_id: i,
            hit_count: 50 + u64::from(i),
            status: ExpertStatStatus::Sufficient,
            sensitivity: f64::from(i + 1) * 0.1,
        })
        .collect();
    layer_recs.push(ExpertSensitivityRecord {
        layer_idx: 3,
        origin_id: 10,
        hit_count: 0,
        status: ExpertStatStatus::Sufficient,
        sensitivity: 0.0,
    });
    layer_recs.push(ExpertSensitivityRecord {
        layer_idx: 3,
        origin_id: 11,
        hit_count: 3,
        status: ExpertStatStatus::Sufficient,
        sensitivity: 0.001,
    });
    apply_cold_expert_p90_prior(&mut layer_recs, 16).unwrap();
    assert_eq!(layer_recs[10].status, ExpertStatStatus::Insufficient);
    assert_eq!(layer_recs[11].status, ExpertStatStatus::Insufficient);
    assert!((layer_recs[10].sensitivity - 0.9).abs() < 1e-12);
    assert!((layer_recs[11].sensitivity - 0.9).abs() < 1e-12);
    assert_eq!(layer_recs[10].route_stats().hit_count, 0);
    validate_no_zero_loss_cold_experts(&layer_recs, 16).unwrap();
}

#[test]
fn t_q20_neg() {
    for name in [
        "sealed",
        "sealed_holdout",
        "SEALED_V2",
        "holdout_eval",
        "blind_benchmark",
        "test",
        "final_test_set",
    ] {
        assert!(
            is_forbidden_selection_split(name),
            "expected forbidden: {name}"
        );
        let err = guard_calibration_split(name, SplitRole::Calib).unwrap_err();
        assert_eq!(
            holdout_exposed_exit_code(&err),
            Some(HOLDOUT_EXPOSED_EXIT_CODE)
        );
        assert!(matches!(err, CoreError::ArtifactVerify(msg) if msg.contains("HOLDOUT_EXPOSED")));
    }
    assert!(!is_forbidden_selection_split("calib"));
    assert!(!is_forbidden_selection_split("train_v1"));
    assert!(!is_forbidden_selection_split("dev_select"));

    let role_err = guard_calibration_split("calib_clean", SplitRole::SealedHoldout).unwrap_err();
    assert_eq!(holdout_exposed_exit_code(&role_err), Some(32));

    let cancel = CancelToken::new();
    let obs_err = stats_observe_activations(
        "sealed_holdout",
        SplitRole::SealedHoldout,
        &[1.0_f32, 2.0],
        1,
        2,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(holdout_exposed_exit_code(&obs_err), Some(32));

    let mut leaked_holdout = BTreeMap::new();
    leaked_holdout.insert(
        SplitRole::Calib,
        vec![sample("c1", "cluster_dup", "code", 64)],
    );
    leaked_holdout.insert(
        SplitRole::SealedHoldout,
        vec![sample("s1", "cluster_dup", "code", 64)],
    );
    let leak_err = SplitManifest::build(leaked_holdout).unwrap_err();
    assert_eq!(holdout_exposed_exit_code(&leak_err), Some(32));

    let mut leaked_dev = BTreeMap::new();
    leaked_dev.insert(
        SplitRole::Train,
        vec![sample("t1", "shared_repo", "code", 64)],
    );
    leaked_dev.insert(
        SplitRole::DevSelect,
        vec![sample("d1", "shared_repo", "code", 64)],
    );
    let dev_err = SplitManifest::build(leaked_dev).unwrap_err();
    assert_eq!(dev_err.quant_code(), Some(QuantErrorCode::DomainMismatch));

    let mut zero_cold = vec![
        ExpertSensitivityRecord {
            layer_idx: 0,
            origin_id: 0,
            hit_count: 100,
            status: ExpertStatStatus::Sufficient,
            sensitivity: 0.4,
        },
        ExpertSensitivityRecord {
            layer_idx: 0,
            origin_id: 1,
            hit_count: 0,
            status: ExpertStatStatus::Insufficient,
            sensitivity: 0.0,
        },
    ];
    let z_err = validate_no_zero_loss_cold_experts(&zero_cold, 10).unwrap_err();
    assert_eq!(
        z_err.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let min0_err = apply_cold_expert_p90_prior(&mut zero_cold, 0).unwrap_err();
    assert_eq!(min0_err.quant_code(), Some(QuantErrorCode::BlockGeometry));

    let mut all_zero_layer = vec![
        ExpertSensitivityRecord {
            layer_idx: 1,
            origin_id: 0,
            hit_count: 20,
            status: ExpertStatStatus::Sufficient,
            sensitivity: 0.0,
        },
        ExpertSensitivityRecord {
            layer_idx: 1,
            origin_id: 1,
            hit_count: 0,
            status: ExpertStatStatus::Insufficient,
            sensitivity: 0.0,
        },
    ];
    let p90_zero_err = apply_cold_expert_p90_prior(&mut all_zero_layer, 10).unwrap_err();
    assert_eq!(
        p90_zero_err.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

#[test]
fn t_q21_pos() {
    let base = vec![2.0_f32, 1.0, 0.0, -1.0, -2.0, -3.0];
    let ident = stats_score_layer_perturbation(&base, &base, 6).unwrap();
    assert_eq!(ident.kl_div, 0.0);
    assert_eq!(ident.rev_kl, 0.0);
    assert_eq!(ident.delta_nll, 0.0);
    assert_eq!(ident.top1_agree, 1.0);
    assert_eq!(ident.top5_agree, 1.0);
    assert_eq!(ident.mse, 0.0);

    let b2 = vec![1.0_f32, 0.0];
    let c2 = vec![0.0_f32, 0.0];
    let s2 = stats_score_layer_perturbation(&b2, &c2, 2).unwrap();
    let e1 = 1.0_f64.exp();
    let p0 = e1 / (e1 + 1.0);
    let p1 = 1.0 / (e1 + 1.0);
    let expected_kl = p0 * (p0 / 0.5).ln() + p1 * (p1 / 0.5).ln();
    let expected_rev_kl = 0.5 * (0.5 / p0).ln() + 0.5 * (0.5 / p1).ln();
    assert!((s2.kl_div - expected_kl).abs() < 1e-12);
    assert!((s2.rev_kl - expected_rev_kl).abs() < 1e-12);
    assert!((s2.delta_nll - expected_kl).abs() < 1e-12);
    assert!((s2.mse - 0.5).abs() < 1e-12);
    assert_eq!(s2.top1_agree, 1.0);

    let s2_tgt = stats_score_layer_perturbation_with_targets(&b2, &c2, 2, Some(&[0])).unwrap();
    let expected_target_delta = p0.ln() - 0.5_f64.ln();
    assert!((s2_tgt.delta_nll - expected_target_delta).abs() < 1e-12);

    let base_l = vec![3.0_f32, 1.5, 0.2, -0.5, -1.0, -2.0];
    let tiny_noise = vec![3.001_f32, 1.5, 0.2, -0.5, -1.0, -2.0];
    let big_perturb = vec![1.2_f32, 2.8, 0.2, -0.5, -1.0, -2.0];
    let traces: Vec<(u32, &[f32], &[f32])> = vec![
        (0, &base_l, &base_l),
        (1, &base_l, &tiny_noise),
        (2, &base_l, &tiny_noise),
        (3, &base_l, &tiny_noise),
        (4, &base_l, &tiny_noise),
        (5, &base_l, &big_perturb),
        (6, &base_l, &big_perturb),
        (7, &base_l, &big_perturb),
    ];
    let cancel = CancelToken::new();
    let report = score_layer_trace_attribution(&traces, 6, 1e-3, 1e-3, &cancel).unwrap();
    assert_eq!(report.first_exceeded_layer, Some(5));
    assert_eq!(report.layer_scores[5].1.first_exceeded_layer, Some(5));
    assert_eq!(report.layer_scores[5].1.top1_agree, 0.0);
    assert_eq!(report.layer_scores[5].1.top5_agree, 1.0);

    validate_canonical_nk_shape(WeightOrientation::CanonicalNK, 4, 8, 4, 8).unwrap();
    let mut guard = ChannelFoldGuard::unfolded("blk.5.ffn_down", 4).unwrap();
    let mut w = vec![1.0_f32; 8];
    let digest = guard
        .apply_channel_scale_once(&mut w, 2, &[1.0, 2.0, 0.5, 4.0])
        .unwrap();
    assert!(guard.is_folded);
    assert_eq!(guard.fold_digest, Some(digest));
    assert_eq!(w, vec![1.0, 2.0, 0.5, 4.0, 1.0, 2.0, 0.5, 4.0]);
}

#[test]
fn t_q21_neg() {
    let err_orient =
        validate_canonical_nk_shape(WeightOrientation::TransposedKN, 8, 4, 4, 8).unwrap_err();
    assert_eq!(
        err_orient.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );
    let err_swap =
        validate_canonical_nk_shape(WeightOrientation::CanonicalNK, 8, 4, 4, 8).unwrap_err();
    assert_eq!(err_swap.quant_code(), Some(QuantErrorCode::BlockGeometry));

    let mut guard = ChannelFoldGuard::unfolded("blk.5.ffn_down", 4).unwrap();
    let mut w = vec![1.0_f32; 8];
    guard
        .apply_channel_scale_once(&mut w, 2, &[1.0, 2.0, 0.5, 4.0])
        .unwrap();
    let dbl_err = guard
        .apply_channel_scale_once(&mut w, 2, &[1.0, 1.0, 1.0, 1.0])
        .unwrap_err();
    assert_eq!(dbl_err.quant_code(), Some(QuantErrorCode::DomainMismatch));
    assert_eq!(dbl_err.cli_exit_code(), 54);

    let nan_err = stats_score_layer_perturbation(&[f32::NAN, 1.0], &[0.0, 1.0], 2).unwrap_err();
    assert_eq!(
        nan_err.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    let len_err = stats_score_layer_perturbation(&[0.0, 1.0], &[0.0, 1.0, 2.0], 2).unwrap_err();
    assert_eq!(len_err.quant_code(), Some(QuantErrorCode::BlockGeometry));
}

#[test]
fn t_q54_pos() {
    run_q54_pos();
}

#[test]
fn t_q54_neg() {
    run_q54_neg();
}

#[test]
fn t_q76_pos() {
    run_q76_pos();
}

#[test]
fn t_q76_neg() {
    run_q76_neg();
}
