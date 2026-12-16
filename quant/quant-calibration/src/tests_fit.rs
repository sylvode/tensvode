#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tests::deterministic_vec;
use crate::*;
use tensvode_quant_core::DType;
use tensvode_quant_ops::{
    ActClampSpec, DS41_SWIGLU_LIMIT, ExpertWeights, MoeActivation, QuantWeightMatrix,
    RouteWeightSite, moe_down, moe_gate_up,
};

pub(crate) fn run_q54_pos() {
    let cancel = CancelToken::new();

    // 1. Exact dyadic 1x3 analytical closed-form check:
    // H = [[4, 2, 0], [2, 5, 0], [0, 0, 1]], W = [1.375, 2.375, 7.0] at 4-bit (m=7) -> scale=1.0.
    // Col 0: w_0 = 1.375 -> q_0 = 1.0, e_0 = 0.375 (3/8).
    // Analytical compensation for col 1: 2.375 + (2/5) * 0.375 = 2.525 -> rounds to q_1 = 3.0!
    // Exact loss: 4*(3/8)^2 + 4*(3/8)*(-5/8) + 5*(-5/8)^2 = (36 - 60 + 125) / 64 = 1.578125.
    let h_3x3 = vec![4.0_f64, 2.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 1.0];
    let w_1x3 = vec![1.375_f32, 2.375, 7.0];
    let cfg_exact = GptqConfig {
        bits: 4,
        group_size: 3,
        block_size: 1,
        damp_ratio: 0.0,
    };
    let res_exact = gptq_fit_from_hessian(&w_1x3, 1, 3, &h_3x3, 16, &cfg_exact, &cancel).unwrap();
    assert_eq!(res_exact.quantized_w, vec![1.0_f32, 3.0, 7.0]);
    assert!((res_exact.quadratic_loss_tr - 1.578_125).abs() < 1e-12);
    assert!((res_exact.explicit_loss_tr - 1.578_125).abs() < 1e-12);
    let rtn_loss = explicit_quadratic_loss_tr(&w_1x3, &[1.0, 2.0, 7.0], &h_3x3, 1, 3).unwrap();
    assert!(res_exact.explicit_loss_tr < rtn_loss);

    // 2. Correlated activations 4x8: block_size invariance, exact SymInt decode match, beats RTN.
    let rows_n = 4_usize;
    let cols_k = 8_usize;
    let num_samples = 64_usize;
    let raw_x = deterministic_vec(num_samples * cols_k, 0x5401);
    let mut acts = vec![0.0_f32; num_samples * cols_k];
    for s in 0..num_samples {
        // Stationary strongly correlated common factor + independent per-channel noise.
        let common = raw_x[s * cols_k];
        for c in 0..cols_k {
            acts[s * cols_k + c] = 0.9 * common + 0.25 * raw_x[s * cols_k + c];
        }
    }
    let w = deterministic_vec(rows_n * cols_k, 0x5402);

    let cfg_b1 = GptqConfig {
        bits: 4,
        group_size: 8,
        block_size: 1,
        damp_ratio: 0.01,
    };
    let cfg_b4 = GptqConfig {
        block_size: 4,
        ..cfg_b1
    };
    let r1 = gptq_fit_block(&w, rows_n, cols_k, &acts, num_samples, &cfg_b1, &cancel).unwrap();
    let r4 = gptq_fit_block(&w, rows_n, cols_k, &acts, num_samples, &cfg_b4, &cancel).unwrap();
    assert_eq!(r1.quantized_w, r4.quantized_w);
    assert_eq!(r1.encoded_matrix, r4.encoded_matrix);
    assert!((r1.quadratic_loss_tr - r1.explicit_loss_tr).abs() < 1e-10);

    let mut row_buf = vec![0.0_f32; cols_k];
    for r in 0..rows_n {
        r4.encoded_matrix.decode_row_into(r, &mut row_buf).unwrap();
        assert_eq!(&row_buf[..], &r4.quantized_w[r * cols_k..(r + 1) * cols_k]);
    }

    let (h_damped, _) = compute_damped_hessian(&acts, num_samples, cols_k, 0.01, &cancel).unwrap();
    let rtn_mat = QuantWeightMatrix::encode_sym_int(&w, rows_n, cols_k, 4, 8).unwrap();
    let mut rtn_w = vec![0.0_f32; rows_n * cols_k];
    for r in 0..rows_n {
        rtn_mat
            .decode_row_into(r, &mut rtn_w[r * cols_k..(r + 1) * cols_k])
            .unwrap();
    }
    let rtn_loss = explicit_quadratic_loss_tr(&w, &rtn_w, &h_damped, rows_n, cols_k).unwrap();
    assert!(
        r4.explicit_loss_tr < rtn_loss,
        "expected GPTQ loss {} < RTN loss {rtn_loss}",
        r4.explicit_loss_tr
    );
}

pub(crate) fn run_q54_neg() {
    let cancel = CancelToken::new();
    let cfg = GptqConfig {
        bits: 4,
        group_size: 4,
        block_size: 2,
        damp_ratio: 0.01,
    };
    let w = vec![0.5_f32; 8];

    // 1. n == 0 strictly rejected (exit 53) — never silently degrades to RTN.
    let err_n0 = gptq_fit_block(&w, 2, 4, &[], 0, &cfg, &cancel).unwrap_err();
    assert_eq!(
        err_n0.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(err_n0.cli_exit_code(), 53);

    // 2. Zero-energy activations rejected (exit 53).
    let err_zero = gptq_fit_block(&w, 2, 4, &[0.0_f32; 16], 4, &cfg, &cancel).unwrap_err();
    assert_eq!(
        err_zero.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    // 3. Singular un-damped Hessian (duplicate columns, damp_ratio = 0.0) rejected (exit 53).
    let cfg_nodamp = GptqConfig {
        damp_ratio: 0.0,
        ..cfg
    };
    let singular_acts = vec![
        1.0_f32, 1.0, 2.0, -1.0, 2.0, 2.0, -1.0, 0.5, -1.0, -1.0, 0.5, 3.0, 0.5, 0.5, 1.5, -2.0,
    ];
    let err_sing = gptq_fit_block(&w, 2, 4, &singular_acts, 4, &cfg_nodamp, &cancel).unwrap_err();
    assert_eq!(
        err_sing.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(err_sing.cli_exit_code(), 53);

    // 4. NaN / Inf in weights or activations rejected (exit 53).
    let mut nan_w = w.clone();
    nan_w[3] = f32::NAN;
    let good_acts = deterministic_vec(32, 0x5409);
    let err_nan_w = gptq_fit_block(&nan_w, 2, 4, &good_acts, 8, &cfg, &cancel).unwrap_err();
    assert_eq!(
        err_nan_w.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let mut inf_acts = good_acts;
    inf_acts[5] = f32::INFINITY;
    let err_inf_x = gptq_fit_block(&w, 2, 4, &inf_acts, 8, &cfg, &cancel).unwrap_err();
    assert_eq!(
        err_inf_x.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

pub(crate) fn run_q76_pos() {
    let cancel = CancelToken::new();

    // 1. Exact FP64 reverse LDL factorization L * D * L^T == H + ScalarSymInt reverse scan check.
    let h_2x2 = vec![4.0_f64, 2.0, 2.0, 5.0];
    let (l2, d2) = reverse_ldl_factor_f64(&h_2x2, 2).unwrap();
    assert_eq!(l2, vec![1.0, 0.0, 0.5, 1.0]);
    assert_eq!(d2, vec![4.0, 4.0]);

    let h_3x3 = vec![4.0, 2.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 1.0];
    let cfg_sym = LdlqConfig {
        target: LdlqQuantTarget::ScalarSymInt {
            bits: 4,
            group_size: 3,
        },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 3,
        ih4_group_size: 4,
        damp_ratio: 0.0,
        provenance: DownActivationProvenance::StandardLinear,
    };
    let res_sym = ldlq_fit_from_hessian(
        &[2.375_f32, 1.375, 7.0],
        1,
        3,
        &h_3x3,
        16,
        &cfg_sym,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_sym.quantized_w, vec![3.0_f32, 1.0, 7.0]);
    assert!((res_sym.quadratic_loss_tr - res_sym.ldl_diagonal_loss).abs() < 1e-12);

    // 2. Post-clamp & pre-down-weighted w2/down activation capture matches quant-ops bit-for-bit.
    let num_tokens = 12_usize;
    let hidden = 4_usize;
    let inter = 8_usize;
    let w_gate = QuantWeightMatrix::dense_f32(
        inter,
        hidden,
        deterministic_vec(inter * hidden, 0x7601)
            .into_iter()
            .map(|v| v * 8.0)
            .collect(),
    )
    .unwrap();
    let w_up = QuantWeightMatrix::dense_f32(
        inter,
        hidden,
        deterministic_vec(inter * hidden, 0x7602)
            .into_iter()
            .map(|v| v * 8.0)
            .collect(),
    )
    .unwrap();
    let mut id_down = vec![0.0_f32; inter * inter];
    for i in 0..inter {
        id_down[i * inter + i] = 1.0;
    }
    let w_down_id = QuantWeightMatrix::dense_f32(inter, inter, id_down).unwrap();
    let x_in: Vec<f32> = deterministic_vec(num_tokens * hidden, 0x7603)
        .into_iter()
        .map(|v| v * 2.5)
        .collect();
    let route_weights: Vec<f32> = (0..num_tokens).map(|i| 0.25 + 0.05 * (i as f32)).collect();

    let gate_pre = tensvode_quant_ops::linear_gemm(&x_in, num_tokens, &w_gate, &cancel).unwrap();
    let up_pre = tensvode_quant_ops::linear_gemm(&x_in, num_tokens, &w_up, &cancel).unwrap();
    let captured_down_x = capture_down_proj_activations(
        &gate_pre,
        &up_pre,
        &route_weights,
        num_tokens,
        inter,
        DownActivationCaptureSpec::ds41_default(),
    )
    .unwrap();

    let expert_check = ExpertWeights {
        origin_id: 7,
        gate: Some(w_gate),
        up: w_up,
        down: QuantWeightMatrix::dense_f32(hidden, inter, vec![0.0; hidden * inter]).unwrap(),
    };
    let h_ops = moe_gate_up(
        &x_in,
        num_tokens,
        &expert_check,
        MoeActivation::SiLuGated,
        ActClampSpec::AsymmetricUpperGate {
            limit: DS41_SWIGLU_LIMIT,
        },
        None,
        &cancel,
    )
    .unwrap();
    let down_ops = moe_down(
        &h_ops,
        num_tokens,
        &route_weights,
        RouteWeightSite::BeforeDownCast,
        DType::FP32,
        None,
        &w_down_id,
        &cancel,
    )
    .unwrap();
    assert_eq!(captured_down_x, down_ops.y_bucket);

    // 3. Reverse LDLQ for IH-4 SWAR (B_4=6 & B_4=12), dual loss check, FullMatrix != BlockDiagonal digest.
    let w_down_real = deterministic_vec(hidden * inter, 0x7604);
    let cfg_ih4_full = LdlqConfig {
        target: LdlqQuantTarget::Ih4Swar { rate_bits_per_4: 6 },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 8,
        damp_ratio: 0.02,
        provenance: DownActivationProvenance::PostClampPreWeightedDown {
            clamp_limit: DS41_SWIGLU_LIMIT,
        },
    };
    let cfg_ih4_bd = LdlqConfig {
        feedback_mode: LdlqFeedbackMode::BlockDiagonal,
        ..cfg_ih4_full.clone()
    };
    let res_ih4_full = ldlq_fit_pairs(
        &w_down_real,
        hidden,
        inter,
        &captured_down_x,
        num_tokens,
        &cfg_ih4_full,
        &cancel,
    )
    .unwrap();
    let res_ih4_bd = ldlq_fit_pairs(
        &w_down_real,
        hidden,
        inter,
        &captured_down_x,
        num_tokens,
        &cfg_ih4_bd,
        &cancel,
    )
    .unwrap();
    assert_ne!(res_ih4_full.recipe_digest, res_ih4_bd.recipe_digest);
    assert!(
        (res_ih4_full.quadratic_loss_tr - res_ih4_full.explicit_damped_loss.unwrap()).abs()
            < 1e-8 * (1.0 + res_ih4_full.quadratic_loss_tr)
    );
    assert!(
        (res_ih4_full.quadratic_loss_tr - res_ih4_full.ldl_diagonal_loss).abs()
            < 1e-8 * (1.0 + res_ih4_full.quadratic_loss_tr)
    );

    let cfg_ih4_12 = LdlqConfig {
        target: LdlqQuantTarget::Ih4Swar {
            rate_bits_per_4: 12,
        },
        ..cfg_ih4_full
    };
    let res_ih4_12 = ldlq_fit_pairs(
        &w_down_real,
        hidden,
        inter,
        &captured_down_x,
        num_tokens,
        &cfg_ih4_12,
        &cancel,
    )
    .unwrap();
    assert!(res_ih4_12.quadratic_loss_tr < res_ih4_full.quadratic_loss_tr);

    // 4. OutPair (odd rows=3, min-index tie-break, and b=9 preserving u16 index >= 256).
    let cb_tie = vec![[-1.0_f32, -1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, 1.0]];
    let cfg_pair_tie = LdlqConfig {
        target: LdlqQuantTarget::OutPair {
            bits_per_pair: 2,
            codebook: cb_tie,
        },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 4,
        damp_ratio: 0.01,
        provenance: DownActivationProvenance::StandardLinear,
    };
    let w_odd = vec![
        1.0_f32, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0,
    ];
    let x_pair = deterministic_vec(16 * 4, 0x7605);
    let res_pair = ldlq_fit_pairs(&w_odd, 3, 4, &x_pair, 16, &cfg_pair_tie, &cancel).unwrap();
    if let LdlqEncodedPayload::OutPair { indices_u16, .. } = &res_pair.payload {
        assert!(indices_u16.iter().all(|&idx| idx <= 1));
    } else {
        panic!("expected OutPair payload");
    }

    let mut cb_b9 = vec![[10.0_f32, 10.0]; 512];
    cb_b9[417] = [1.0, -1.0];
    let cfg_b9 = LdlqConfig {
        target: LdlqQuantTarget::OutPair {
            bits_per_pair: 9,
            codebook: cb_b9,
        },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 4,
        damp_ratio: 0.01,
        provenance: DownActivationProvenance::StandardLinear,
    };
    let w_b9 = vec![1.0_f32, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let res_b9 = ldlq_fit_pairs(&w_b9, 2, 4, &x_pair, 16, &cfg_b9, &cancel).unwrap();
    if let LdlqEncodedPayload::OutPair { indices_u16, .. } = &res_b9.payload {
        assert_eq!(indices_u16, &[417_u16, 417, 417, 417]);
    } else {
        panic!("expected OutPair b=9 payload");
    }

    // 5. End-to-end sensitivity naturally emerges higher edge-layer (L00/01/38/39) bitrate.
    let vocab_size = 16_usize;
    let baseline_logits = deterministic_vec(4 * vocab_size, 0x7610);
    let perturbation_dir = deterministic_vec(4 * vocab_size, 0x7611);
    let rates_x100: [u32; 9] = [50, 100, 150, 200, 250, 300, 350, 400, 450];
    let num_layers = 40_u32;

    let mut layer_inputs = Vec::with_capacity(num_layers as usize);
    for l in 0..num_layers {
        let jacobian_gain: f32 = if l <= 1 || l >= num_layers - 2 {
            1.45
        } else {
            0.55
        };
        let mut candidates = Vec::with_capacity(rates_x100.len());
        for &rate in &rates_x100 {
            let local_err_std = 2.0_f64.powf(-(f64::from(rate) / 100.0)) as f32;
            let local_mse = f64::from(local_err_std) * f64::from(local_err_std);
            let logits: Vec<f32> = baseline_logits
                .iter()
                .zip(perturbation_dir.iter())
                .map(|(&b, &d)| b + d * local_err_std * jacobian_gain)
                .collect();
            candidates.push(RateCandidateEval {
                rate_bpw_x100: rate,
                payload_bytes: u64::from(rate) * 1000,
                local_mse,
                end_to_end_logits: logits,
            });
        }
        layer_inputs.push(LayerSensitivityInput {
            layer_idx: l,
            candidates,
        });
    }

    let report = collect_end_to_end_layer_sensitivity(
        &baseline_logits,
        vocab_size,
        &layer_inputs,
        6_000_000,
        &cancel,
    )
    .unwrap();
    assert!(report.end_to_end_used_bytes <= 6_000_000);
    assert!(report.edge_mean_bpw_x100 > report.middle_mean_bpw_x100);
    for edge_idx in [0_usize, 1, 38, 39] {
        assert!(
            f64::from(report.end_to_end_allocations[edge_idx].selected_rate_bpw_x100)
                > report.middle_mean_bpw_x100
        );
    }
    for alloc in &report.local_only_allocations {
        assert_eq!(alloc.selected_rate_bpw_x100, 150);
    }
}

pub(crate) fn run_q76_neg() {
    let cancel = CancelToken::new();
    let w = vec![0.5_f32; 8];
    let good_x = deterministic_vec(32, 0x7699);

    let cfg_bad_prov = LdlqConfig {
        target: LdlqQuantTarget::Ih4Swar { rate_bits_per_4: 4 },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 4,
        damp_ratio: 0.01,
        provenance: DownActivationProvenance::UnclampedOrUnweightedDown,
    };
    let err_prov = ldlq_fit_pairs(&w, 2, 4, &good_x, 8, &cfg_bad_prov, &cancel).unwrap_err();
    assert_eq!(err_prov.quant_code(), Some(QuantErrorCode::DomainMismatch));

    let err_noclamp = capture_down_proj_activations(
        &[1.0, 2.0],
        &[1.0, 2.0],
        &[0.5],
        1,
        2,
        DownActivationCaptureSpec {
            clamp: ActClampSpec::None,
            weight_site: RouteWeightSite::BeforeDownCast,
        },
    )
    .unwrap_err();
    assert_eq!(
        err_noclamp.quant_code(),
        Some(QuantErrorCode::DomainMismatch)
    );

    let err_after = capture_down_proj_activations(
        &[1.0, 2.0],
        &[1.0, 2.0],
        &[0.5],
        1,
        2,
        DownActivationCaptureSpec {
            clamp: ActClampSpec::AsymmetricUpperGate {
                limit: DS41_SWIGLU_LIMIT,
            },
            weight_site: RouteWeightSite::AfterDown,
        },
    )
    .unwrap_err();
    assert_eq!(err_after.quant_code(), Some(QuantErrorCode::DomainMismatch));

    let cfg_empty_cb = LdlqConfig {
        target: LdlqQuantTarget::OutPair {
            bits_per_pair: 2,
            codebook: Vec::new(),
        },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 4,
        damp_ratio: 0.01,
        provenance: DownActivationProvenance::StandardLinear,
    };
    let err_cb = ldlq_fit_pairs(&w, 2, 4, &good_x, 8, &cfg_empty_cb, &cancel).unwrap_err();
    assert_eq!(err_cb.quant_code(), Some(QuantErrorCode::CodebookInvalid));
    assert_eq!(err_cb.cli_exit_code(), 57);

    let cfg_b10 = LdlqConfig {
        target: LdlqQuantTarget::OutPair {
            bits_per_pair: 10,
            codebook: vec![[0.0, 0.0]; 1024],
        },
        ..cfg_empty_cb
    };
    let err_b10 = ldlq_fit_pairs(&w, 2, 4, &good_x, 8, &cfg_b10, &cancel).unwrap_err();
    assert_eq!(err_b10.quant_code(), Some(QuantErrorCode::CodebookInvalid));

    let cfg_bad_ih4 = LdlqConfig {
        target: LdlqQuantTarget::Ih4Swar { rate_bits_per_4: 3 },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 4,
        damp_ratio: 0.01,
        provenance: DownActivationProvenance::StandardLinear,
    };
    let err_ih4 = ldlq_fit_pairs(&w, 2, 4, &good_x, 8, &cfg_bad_ih4, &cancel).unwrap_err();
    assert_eq!(err_ih4.quant_code(), Some(QuantErrorCode::UnknownFormat));

    let cfg_valid = LdlqConfig {
        target: LdlqQuantTarget::Ih4Swar { rate_bits_per_4: 4 },
        feedback_mode: LdlqFeedbackMode::FullMatrix,
        block_diag_size: 4,
        ih4_group_size: 4,
        damp_ratio: 0.0,
        provenance: DownActivationProvenance::StandardLinear,
    };
    let err_n0 = ldlq_fit_pairs(&w, 2, 4, &[], 0, &cfg_valid, &cancel).unwrap_err();
    assert_eq!(
        err_n0.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let sing_h = vec![
        1.0_f64, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let err_sing = ldlq_fit_from_hessian(&w, 2, 4, &sing_h, 8, &cfg_valid, &cancel).unwrap_err();
    assert_eq!(
        err_sing.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}
