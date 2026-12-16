//! Correction, head reduction, and DeepSeek-V4.1 HC/Router/Engram test bodies
//! (`Q55`, `Q62`, `Q68`, `Q69`, `Q70`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::test_fixtures::*;
use crate::*;
use tensvode_quant_codec::ds_act_quant_ue8m0;
use tensvode_quant_ir::CorrectionDescriptor;

pub(crate) fn run_q55_pos() {
    let cancel = CancelToken::new();
    let (m, n, k, r) = (2, 4, 6, 4);
    let x_rot = synthetic_vec(m * k, 7);
    let w_orig = synthetic_vec(n * k, 13);
    let w_quant = QuantWeightMatrix::encode_sym_int(&w_orig, n, k, 2, 6).unwrap();

    let mut e_mat = vec![0.0_f32; n * k];
    let mut w_row = vec![0.0_f32; k];
    for row in 0..n {
        w_quant.decode_row_into(row, &mut w_row).unwrap();
        for col in 0..k {
            e_mat[row * k + col] = w_orig[row * k + col] - w_row[col];
        }
    }
    let a_mat = vec![
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let prefix = Digest::hash_domain("prefix", b"sym2_base");
    let coord = Digest::hash_domain("coord", b"hadamard_sth_v1");
    let desc = CorrectionDescriptor::new(
        prefix,
        r as u32,
        coord,
        correction_factor_digest(n, r, &a_mat).unwrap(),
        correction_factor_digest(r, k, &e_mat).unwrap(),
    )
    .unwrap();

    let base_y = linear_gemm(&x_rot, m, &w_quant, &cancel).unwrap();
    let delta_y = correction_apply(
        &x_rot, m, k, n, &desc, prefix, coord, &a_mat, &e_mat, None, &cancel,
    )
    .unwrap();
    let bias = [0.5_f32, -0.25, 0.125, 1.0];
    let recovered =
        apply_correction_before_bias(&base_y, &delta_y, m, n, Some(&bias), Epilogue::SiLu).unwrap();
    let orig_y = dense_matmul_ref(&x_rot, &w_orig, m, n, k);
    for tok in 0..m {
        for col in 0..n {
            let want = Epilogue::SiLu.apply(orig_y[tok * n + col] + bias[col]);
            assert!((recovered[tok * n + col] - want).abs() < 1e-5);
        }
    }
}

pub(crate) fn run_q55_neg() {
    let cancel = CancelToken::new();
    let a = vec![1.0_f32, 0.0, 0.0, 1.0];
    let b = vec![0.5_f32, -0.5, 0.25, 0.75];
    let x = vec![1.0_f32, 2.0];
    let prefix = Digest::hash_domain("prefix", b"p1");
    let coord = Digest::hash_domain("coord", b"c1");
    let desc = CorrectionDescriptor::new(
        prefix,
        2,
        coord,
        correction_factor_digest(2, 2, &a).unwrap(),
        correction_factor_digest(2, 2, &b).unwrap(),
    )
    .unwrap();

    assert_eq!(
        correction_apply(
            &x,
            1,
            2,
            2,
            &desc,
            Digest::hash_domain("prefix", b"p2"),
            coord,
            &a,
            &b,
            None,
            &cancel,
        )
        .unwrap_err()
        .cli_exit_code(),
        54
    );
    assert_eq!(
        correction_apply(
            &x,
            1,
            2,
            2,
            &desc,
            prefix,
            Digest::hash_domain("coord", b"c2"),
            &a,
            &b,
            None,
            &cancel,
        )
        .unwrap_err()
        .cli_exit_code(),
        54
    );
    let mut bad_lora = desc.clone();
    bad_lora.is_business_lora = true;
    assert_eq!(
        correction_apply(&x, 1, 2, 2, &bad_lora, prefix, coord, &a, &b, None, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        54
    );
    assert_eq!(
        correction_apply(
            &x,
            1,
            2,
            2,
            &desc,
            prefix,
            coord,
            &a,
            &b,
            Some(16.0),
            &cancel
        )
        .unwrap_err()
        .cli_exit_code(),
        54
    );
}

pub(crate) fn run_q62_pos() {
    let cancel = CancelToken::new();
    let s1 = VocabShardScores {
        global_token_ids: &[42, 100, 101],
        scores: &[3.5, 1.2, f32::NEG_INFINITY],
    };
    let s2 = VocabShardScores {
        global_token_ids: &[7, 19, 88],
        scores: &[3.5, 3.5, 2.0],
    };
    let w_a = head_reduce_candidates(&[s1, s2], &SamplingRequest::GREEDY, &cancel).unwrap();
    let w_b = head_reduce_candidates(&[s2, s1], &SamplingRequest::GREEDY, &cancel).unwrap();
    assert_eq!(
        w_a,
        HeadCandidate {
            token_id: 7,
            score: 3.5
        }
    );
    assert_eq!(w_a, w_b);
}

pub(crate) fn run_q62_neg() {
    let cancel = CancelToken::new();
    let s = [VocabShardScores {
        global_token_ids: &[0, 1],
        scores: &[1.0, 2.0],
    }];
    for req in [
        SamplingRequest {
            temperature: 0.0,
            top_p: 1.0,
            request_logprobs: true,
        },
        SamplingRequest {
            temperature: 0.0,
            top_p: 0.9,
            request_logprobs: false,
        },
        SamplingRequest {
            temperature: 0.7,
            top_p: 1.0,
            request_logprobs: false,
        },
    ] {
        assert_eq!(
            head_reduce_candidates_checked(&s, &req, &cancel).unwrap(),
            HeadReduceOutcome::FullDistributionRequired
        );
        let err = head_reduce_candidates(&s, &req, &cancel).unwrap_err();
        assert_eq!(err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err.cli_exit_code(), 54);
    }
}

pub(crate) fn run_q68_pos() {
    let cancel = CancelToken::new();
    let logits = [2.0_f32, 0.5, 0.5, -1.0, 1.0, 0.0, 0.2, 0.8];
    let bias = [0.0_f32, 0.4, 0.4, 10.0, 0.0, 0.0, 0.0, 0.0];
    let bias_vl = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0];

    let text_out = ds_route_from_logits(
        &logits,
        1,
        8,
        &bias,
        Some(&bias_vl),
        Some(&[false]),
        None,
        3,
        &cancel,
    )
    .unwrap();
    assert_eq!(text_out.topk_orig_ids, vec![3, 0, 1]);
    let s_fn = |z: f64| (z.max(0.0) + (-z.abs()).exp().ln_1p()).sqrt();
    let (s3, s0, s1) = (s_fn(-1.0), s_fn(2.0), s_fn(0.5));
    let denom = s3 + s0 + s1 + 1e-20;
    assert!((text_out.weights[0] - (1.5 * s3 / denom) as f32).abs() < 1e-6);
    assert!((text_out.weights[1] - (1.5 * s0 / denom) as f32).abs() < 1e-6);
    assert!((text_out.weights[2] - (1.5 * s1 / denom) as f32).abs() < 1e-6);

    let img_out = ds_route_from_logits(
        &logits,
        1,
        8,
        &bias,
        Some(&bias_vl),
        Some(&[true]),
        None,
        3,
        &cancel,
    )
    .unwrap();
    assert_eq!(img_out.topk_orig_ids[0], 5);

    let mut g_w = vec![0.0_f32; 32 * 2];
    let mut u_w = vec![0.0_f32; 32 * 2];
    g_w[0] = -20.0;
    g_w[2] = 20.0;
    u_w[0] = 15.0;
    u_w[2] = -15.0;
    let mut d_w = vec![0.0_f32; 2 * 32];
    d_w[0] = 1.0;
    d_w[33] = 1.0;
    let exp = ExpertWeights {
        origin_id: 0,
        gate: Some(QuantWeightMatrix::dense_f32(32, 2, g_w).unwrap()),
        up: QuantWeightMatrix::dense_f32(32, 2, u_w).unwrap(),
        down: QuantWeightMatrix::dense_f32(2, 32, d_w).unwrap(),
    };
    let h = moe_gate_up(
        &[1.0, 0.0],
        1,
        &exp,
        MoeActivation::SiLuGated,
        ActClampSpec::AsymmetricUpperGate {
            limit: DS41_SWIGLU_LIMIT,
        },
        None,
        &cancel,
    )
    .unwrap();
    assert!(
        h[0].abs() < 1e-5,
        "negative gate was illegally lower-clamped: {}",
        h[0]
    );
    let want_h1 = Epilogue::SiLu.apply(10.0) * (-10.0);
    assert!((h[1] - want_h1).abs() < 1e-4);

    // Power-of-two boundary probe: w_i = 0.75 applied BEFORE cast & act_quant vs AFTER down.
    let mut h_probe = vec![0.0_f32; 32];
    h_probe[0] = 448.0;
    h_probe[1] = 0.001_5;
    let d_before = moe_down(
        &h_probe,
        1,
        &[0.75],
        RouteWeightSite::BeforeDownCast,
        DType::BF16,
        Some(ActQuantMode::Fp8E4M3G32Ue8m0),
        &exp.down,
        &cancel,
    )
    .unwrap();
    let d_after = moe_down(
        &h_probe,
        1,
        &[0.75],
        RouteWeightSite::AfterDown,
        DType::BF16,
        Some(ActQuantMode::Fp8E4M3G32Ue8m0),
        &exp.down,
        &cancel,
    )
    .unwrap();
    assert!(d_before.weight_applied);
    assert!(!d_after.weight_applied);
    assert_ne!(d_before.y_bucket[1], d_after.y_bucket[1] * 0.75);
}

pub(crate) fn run_q68_neg() {
    let cancel = CancelToken::new();
    let logits = [1.0_f32; 6];
    let bias = [0.0_f32; 6];
    let mask = [true, true, true, true, true, false];
    let err = ds_route_from_logits(&logits, 1, 6, &bias, None, None, Some(&mask), 6, &cancel)
        .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ProjectionDesync));
    assert_eq!(err.cli_exit_code(), 55);

    assert_eq!(
        ds_route_from_logits(&logits, 1, 6, &bias, None, Some(&[true]), None, 3, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        54
    );
    assert_eq!(
        ds_route(
            &[1.0; 4], 1, 4, &[1.0; 24], 6, &bias, None, None, None, 3, 0.0, &cancel
        )
        .unwrap_err()
        .cli_exit_code(),
        53
    );
}

pub(crate) fn run_q69_hc_pos() {
    let cancel = CancelToken::new();
    let d = 8;
    let params = HcLayerParams {
        fn_w: synthetic_vec(24 * 4 * d, 69)
            .into_iter()
            .map(|v| v * 0.05)
            .collect(),
        hidden_dim: d,
        base: [
            0.1, -0.2, 0.3, -0.4, 0.0, 0.2, -0.1, 0.4, //
            1.2, -0.5, 0.1, 0.3, -0.2, 0.9, 0.4, -0.6, //
            0.3, -0.1, 1.5, 0.2, -0.4, 0.5, -0.3, 1.1,
        ],
        scale: [0.5, 0.75, 1.0],
    };
    let h = synthetic_vec(4 * d, 12);
    let coeffs = ds_hc_compute_coeffs(&h, &params).unwrap();

    for (r, row) in coeffs.comb.iter().enumerate() {
        let row_sum: f32 = row.iter().sum();
        assert!((row_sum - 1.0).abs() < 1e-4, "row {r} sum={row_sum}");
    }
    for c in 0..4 {
        let col_sum: f32 = coeffs.comb.iter().map(|row| row[c]).sum();
        assert!((col_sum - 1.0).abs() < 1e-4, "col {c} sum={col_sum}");
    }
    assert!(coeffs.pre.iter().all(|&p| p > 1e-6 && p <= 1.0 + 1e-5));
    assert!(coeffs.post.iter().all(|&p| (0.0..=2.0).contains(&p)));

    let x_attn_in = hc_pre(&h, &DS41_INIT_PRE_MIX, d).unwrap();
    assert_eq!(x_attn_in, h[0..d]);
    let sub_out = synthetic_vec(d, 33);
    let mixed = ds_hc_mix(&h, &sub_out, 1, &params, &cancel).unwrap();
    let final_pre = hc_pre(&mixed.updated_streams, &mixed.next_pre_mix[0], d).unwrap();
    let dspark_mean = hc_dspark_mean(&mixed.updated_streams, d).unwrap();
    let diff: f32 = final_pre
        .iter()
        .zip(dspark_mean.iter())
        .map(|(a, b)| (a - b).abs())
        .sum();
    assert!(
        diff > 1e-3,
        "final hc_pre must NOT collapse to naive stream mean"
    );

    let asym_comb = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    let streams = [1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 1000.0, 2000.0];
    let shifted = hc_post_comb(&streams, &[0.0, 0.0], &[0.0; 4], &asym_comb, 2).unwrap();
    assert_eq!(
        shifted,
        vec![1000.0, 2000.0, 1.0, 2.0, 10.0, 20.0, 100.0, 200.0]
    );
}

pub(crate) fn run_q69_hc_neg() {
    let asym_comb = [
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    let streams = [1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 1000.0, 2000.0];
    let exact = hc_post_comb(&streams, &[0.0, 0.0], &[0.0; 4], &asym_comb, 2).unwrap();
    let mut transposed = [[0.0_f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            transposed[r][c] = asym_comb[c][r];
        }
    }
    let wrong = hc_post_comb(&streams, &[0.0, 0.0], &[0.0; 4], &transposed, 2).unwrap();
    assert_ne!(exact, wrong);

    let bad_params = HcLayerParams {
        fn_w: vec![0.0_f32; 10],
        hidden_dim: 4,
        base: [0.0; 24],
        scale: [1.0; 3],
    };
    assert_eq!(
        ds_hc_compute_coeffs(&[0.0; 16], &bad_params)
            .unwrap_err()
            .cli_exit_code(),
        52
    );
    assert_eq!(
        hc_pre(&[f32::NAN; 16], &DS41_INIT_PRE_MIX, 4)
            .unwrap_err()
            .cli_exit_code(),
        53
    );
}

pub(crate) fn run_q70_pos() {
    let cancel = CancelToken::new();
    let primes = ds41_engram_primes();
    assert_eq!(primes[0].iter().sum::<u64>(), DS41_ENGRAM_L1_ROWS);
    assert_eq!(primes[1].iter().sum::<u64>(), DS41_ENGRAM_L14_ROWS);
    assert_eq!(primes[0][0], 16_000_057);
    assert_eq!(primes[0][23], 16_000_463);
    assert_eq!(primes[1][0], 16_000_477);
    assert_eq!(primes[1][23], 16_000_889);

    assert_eq!(fold_engram_token_text("abc\u{FFFD}", "<0xE4>"), "<0xE4>");
    assert_eq!(fold_engram_token_text(" ", " "), " ");
    assert_eq!(fold_engram_token_text("  \t\r\n  ", "ws"), " ");
    assert_eq!(fold_engram_token_text("  Café  ", "Cafe"), "cafe");
    assert_eq!(fold_engram_token_text("Cafe\u{0301}", "Cafe"), "cafe");
    assert_eq!(fold_engram_token_text("ＡＢＣ", "ABC"), "abc");

    let (vmap, num_unique) = build_engram_vocab_map(&[
        ("<pad>", "<pad>"),
        (" ", " "),
        ("Café", "Cafe"),
        ("cafe", "cafe"),
        ("hello", "hello"),
        ("world", "world"),
    ]);
    assert_eq!(vmap[2], vmap[3]);
    assert_eq!(num_unique, 5);

    let mut st_batch = NgramHashState::new(vmap[0]);
    let seq_a = [2_u32, 4, 0, 5];
    let seq_b = [4_u32, 2, 0, 5];
    let mask = [true, true, false, true];
    let out_a = engram_lookup_ids(&seq_a, &mask, &vmap, &mut st_batch, &cancel).unwrap();
    let mut st_b = NgramHashState::new(vmap[0]);
    let out_b = engram_lookup_ids(&seq_b, &mask, &vmap, &mut st_b, &cancel).unwrap();
    assert_eq!(out_a.layer1_row_ids[3], out_b.layer1_row_ids[3]);
    assert_eq!(out_a.layer14_row_ids[3], out_b.layer14_row_ids[3]);

    let mut st_stream = NgramHashState::new(vmap[0]);
    for i in 0..seq_a.len() {
        let step =
            engram_lookup_ids(&seq_a[i..=i], &mask[i..=i], &vmap, &mut st_stream, &cancel).unwrap();
        assert_eq!(step.layer1_row_ids[0], out_a.layer1_row_ids[i]);
        assert_eq!(step.layer14_row_ids[0], out_a.layer14_row_ids[i]);
    }
    let offsets = ds41_engram_offsets(&primes);
    for col in 0..DS41_ENGRAM_COLS {
        let r1 = out_a.layer1_row_ids[1][col];
        assert!(r1 >= offsets[0][col] && r1 < offsets[0][col] + primes[0][col]);
    }

    let (s, row_dim, d) = (2, 32, 8);
    let table_cols = DS41_ENGRAM_COLS * row_dim;
    let raw_rows = synthetic_vec(s * table_cols, 70);
    let mut fp8_bytes = Vec::with_capacity(s * table_cols);
    let mut sc_bytes = Vec::with_capacity(s * DS41_ENGRAM_COLS);
    for chunk in raw_rows.as_chunks::<32>().0 {
        let (sb, qb) = ds_act_quant_ue8m0(chunk).unwrap();
        sc_bytes.push(sb);
        fp8_bytes.extend_from_slice(&qb);
    }
    let wkv_raw = synthetic_vec(5 * d * table_cols, 71);
    let wkv = QuantWeightMatrix::encode_ds_fp8_32x32(&wkv_raw, 5 * d, table_cols).unwrap();
    let q_w = synthetic_vec(4 * d, 72);
    let k_w = synthetic_vec(4 * d, 73);
    let mut h1 = synthetic_vec(s * 4 * d, 74);
    let h1_orig = h1.clone();
    let res1 = engram_inject(
        &fp8_bytes,
        &sc_bytes,
        s,
        row_dim,
        &wkv,
        &q_w,
        &k_w,
        &[true, false],
        &mut h1,
        &cancel,
    )
    .unwrap();
    assert_eq!(res1.gates[1], [0.0; 4]);
    assert_eq!(&h1[4 * d..], &h1_orig[4 * d..]);

    let mut h2 = h1_orig;
    for v in &mut h2[d..2 * d] {
        *v *= 100.0;
    }
    let res2 = engram_inject(
        &fp8_bytes,
        &sc_bytes,
        s,
        row_dim,
        &wkv,
        &q_w,
        &k_w,
        &[true, false],
        &mut h2,
        &cancel,
    )
    .unwrap();
    assert_eq!(res1.gates[0][0].to_bits(), res2.gates[0][0].to_bits());
    assert_eq!(res1.gates[0][2].to_bits(), res2.gates[0][2].to_bits());
    assert_eq!(res1.gates[0][3].to_bits(), res2.gates[0][3].to_bits());
}

pub(crate) fn run_q70_neg() {
    let cancel = CancelToken::new();
    assert!(!fold_engram_token_text(" ", " ").is_empty());

    let mut st = NgramHashState::new(0);
    assert_eq!(
        engram_lookup_ids(&[99], &[true], &[0, 1], &mut st, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        52
    );

    let row_dim = 32;
    let table_cols = DS41_ENGRAM_COLS * row_dim;
    let fp8_bytes = vec![0_u8; table_cols];
    let mut bad_scales = vec![127_u8; DS41_ENGRAM_COLS];
    bad_scales[0] = 0xFF;
    let wkv =
        QuantWeightMatrix::dense_f32(5 * 4, table_cols, vec![0.1_f32; 20 * table_cols]).unwrap();
    let mut h = vec![0.5_f32; 4 * 4];
    let err = engram_inject(
        &fp8_bytes,
        &bad_scales,
        1,
        row_dim,
        &wkv,
        &[1.0; 16],
        &[1.0; 16],
        &[true],
        &mut h,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
    assert_eq!(err.cli_exit_code(), 53);
}
