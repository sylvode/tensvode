//! Core operator positive and negative test bodies (`Q08`, `Q10`, `Q14`–`Q17`, `Q35`–`Q36`, `Q50`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::test_fixtures::*;
use crate::*;
use std::collections::BTreeMap;
use std::sync::Arc;
use tensvode_quant_codec::Ih4Rate;
use tensvode_quant_ir::ParamRole;

pub(crate) fn run_q08_pos() {
    let cat = OpCatalog::builtin();
    assert_eq!(cat.len(), 64);
    assert!(!cat.is_empty());
    cat.validate_complete().unwrap();

    for op_id in ALL_OP_IDS {
        let resolved = cat.resolve_by_name(op_id.as_str()).unwrap();
        assert_eq!(resolved.id(), op_id);
        let meta = cat.meta(op_id).unwrap();
        assert_eq!(meta.name, op_id.as_str());
    }

    let x_port = make_port(DType::FP32, vec![2, 4], QuantDomain::Activation);
    let w_port = make_port(DType::FP32, vec![3, 4], QuantDomain::Weight);
    let inferred = cat
        .infer(
            OpId::LinearGemmV1,
            &[x_port.clone(), w_port.clone()],
            &OpAttrs::new(),
        )
        .unwrap();
    assert_eq!(inferred.outputs[0].shape, vec![2, 3]);
    assert_eq!(inferred.scratch_bytes, 16);

    let x = [1.0_f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5];
    let w = [
        1.0_f32, 0.0, 0.0, 0.0, //
        0.0, 1.0, 1.0, 0.0, //
        1.0, 1.0, 1.0, 1.0,
    ];
    let mut y = [0.0_f32; 6];
    let mut scratch = vec![0_u8; 32];
    let mut call = HostQuantCall {
        shape: CallShape {
            inputs: vec![x_port, w_port],
            outputs: inferred.outputs,
            attrs: OpAttrs::new(),
            max_scratch_bytes: Some(32),
        },
        inputs_f32: vec![&x, &w],
        inputs_bytes: vec![],
        outputs_f32: vec![&mut y],
        outputs_bytes: vec![],
        scratch: &mut scratch,
    };
    let stats = cat
        .execute(OpId::LinearGemmV1, &mut call, &CancelToken::new())
        .unwrap();
    assert_eq!(stats.op_id, OpId::LinearGemmV1);
    assert_eq!(stats.scratch_used_bytes, 16);
    assert_eq!(y, [1.0, 5.0, 10.0, -1.0, 2.5, 1.0]);
}

pub(crate) fn run_q08_neg() {
    let mut cat = OpCatalog::builtin();
    let dup = Arc::clone(cat.get(OpId::LinearGemmV1).unwrap());
    let dup_err = cat.register(dup).unwrap_err();
    assert_eq!(dup_err.quant_code(), Some(QuantErrorCode::UnknownFormat));
    assert_eq!(dup_err.cli_exit_code(), 50);

    let unknown = cat.resolve_by_name("nonexistent.op.v1").unwrap_err();
    assert_eq!(unknown.quant_code(), Some(QuantErrorCode::UnknownFormat));

    let cancel = CancelToken::new();
    cancel.cancel();
    let x_port = make_port(DType::FP32, vec![1, 4], QuantDomain::Activation);
    let w_port = make_port(DType::FP32, vec![2, 4], QuantDomain::Weight);
    let x = [1.0_f32; 4];
    let w = [2.0_f32; 8];
    let mut y = [999.0_f32, -777.0_f32];
    let mut scratch = vec![0_u8; 32];
    let mut call = HostQuantCall {
        shape: CallShape {
            inputs: vec![x_port.clone(), w_port.clone()],
            outputs: vec![],
            attrs: OpAttrs::new(),
            max_scratch_bytes: Some(32),
        },
        inputs_f32: vec![&x, &w],
        inputs_bytes: vec![],
        outputs_f32: vec![&mut y],
        outputs_bytes: vec![],
        scratch: &mut scratch,
    };
    assert!(matches!(
        cat.execute(OpId::LinearGemmV1, &mut call, &cancel)
            .unwrap_err(),
        CoreError::Cancelled(_)
    ));
    assert_eq!(y, [999.0, -777.0]);

    let mut call_oom = HostQuantCall {
        shape: CallShape {
            inputs: vec![x_port, w_port],
            outputs: vec![],
            attrs: OpAttrs::new(),
            max_scratch_bytes: Some(8),
        },
        inputs_f32: vec![&x, &w],
        inputs_bytes: vec![],
        outputs_f32: vec![&mut y],
        outputs_bytes: vec![],
        scratch: &mut scratch,
    };
    let err = cat
        .execute(OpId::LinearGemmV1, &mut call_oom, &CancelToken::new())
        .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    assert_eq!(err.cli_exit_code(), 61);
    assert_eq!(y, [999.0, -777.0]);
}

pub(crate) fn run_q14_pos() {
    let cancel = CancelToken::new();
    let x_act = synthetic_vec(2 * 35, 3);
    for mode in [
        ActQuantMode::Fp8E4M3G32Ue8m0,
        ActQuantMode::Fp4E2M1G32Ue8m0,
        ActQuantMode::Fp4E2M1G16E4M3,
        ActQuantMode::Int8PerRow,
        ActQuantMode::Int8PerGroup(16),
    ] {
        let q = activation_quantize(&x_act, 2, 35, mode, &cancel).unwrap();
        let rec = activation_dequantize(&q, &cancel).unwrap();
        assert_eq!(rec.len(), x_act.len());
        let max_err = x_act
            .iter()
            .zip(rec.iter())
            .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
        let tol = match mode {
            ActQuantMode::Fp4E2M1G32Ue8m0 | ActQuantMode::Fp4E2M1G16E4M3 => 0.65,
            _ => 0.2,
        };
        assert!(max_err < tol, "mode {mode:?} max_err={max_err}");
    }

    let d = dot_grouped(
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[2.0, -1.0, 1.0, 0.5, 2.0],
        &[2.0, 0.5],
        &[3.0, 4.0],
        3,
    )
    .unwrap();
    assert!((d - 42.0).abs() < 1e-6);

    let (m, n, k) = (3, 4, 64);
    let x = synthetic_vec(m * k, 11);
    let w_raw = synthetic_vec(n * k, 29);
    let bias = [0.25_f32, -0.5, 1.0, -0.125];
    let dense = QuantWeightMatrix::dense_f32(n, k, w_raw.clone()).unwrap();
    let ref_y = dense_matmul_ref(&x, &w_raw, m, n, k);

    let y_gemv = linear_gemv(&x[..k], &dense, &cancel).unwrap();
    for (&a, &b) in y_gemv.iter().zip(ref_y[..n].iter()) {
        assert!((a - b).abs() < 1e-5);
    }

    for ep in [
        Epilogue::None,
        Epilogue::SiLu,
        Epilogue::GeLu,
        Epilogue::ReLu2,
    ] {
        let yf = linear_fused(&x, m, &dense, Some(&bias), ep, &cancel).unwrap();
        for tok in 0..m {
            for col in 0..n {
                let expected = ep.apply(ref_y[tok * n + col] + bias[col]);
                assert!((yf[tok * n + col] - expected).abs() < 1e-5);
            }
        }
    }

    let variants: Vec<QuantWeightMatrix> = vec![
        QuantWeightMatrix::encode_sym_int(&w_raw, n, k, 8, 32).unwrap(),
        QuantWeightMatrix::encode_affine_zp(&w_raw, n, k, 8, 32).unwrap(),
        QuantWeightMatrix::encode_affine_bias(&w_raw, n, k, 8, 32).unwrap(),
        QuantWeightMatrix::encode_bin1(&w_raw, n, k, 32).unwrap(),
        QuantWeightMatrix::encode_nf4(&w_raw, n, k).unwrap(),
        QuantWeightMatrix::encode_q4_0(&w_raw, n, k).unwrap(),
        QuantWeightMatrix::encode_q8_0(&w_raw, n, k).unwrap(),
        QuantWeightMatrix::encode_ds_mxfp4(&w_raw, n, k).unwrap(),
        QuantWeightMatrix::encode_ds_fp8_32x32(&w_raw, n, k).unwrap(),
        QuantWeightMatrix::encode_ih4_swar(&w_raw, n, k, Ih4Rate::Bpw40, 32).unwrap(),
        QuantWeightMatrix::encode_out_pair(&w_raw, n, k, 6, 7, 8, &cancel).unwrap(),
    ];
    for mat in &variants {
        let y = linear_gemm(&x, m, mat, &cancel).unwrap();
        assert_eq!(y.len(), m * n);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    let w256 = synthetic_vec(2 * 256, 41);
    let x256 = synthetic_vec(256, 53);
    for mat in [
        QuantWeightMatrix::encode_q4_k(&w256, 2, 256).unwrap(),
        QuantWeightMatrix::encode_q6_k(&w256, 2, 256).unwrap(),
    ] {
        let y = linear_gemv(&x256, &mat, &cancel).unwrap();
        let r = dense_matmul_ref(&x256, &w256, 1, 2, 256);
        for (&a, &b) in y.iter().zip(r.iter()) {
            assert!((a - b).abs() < 1.5, "kquant err a={a} b={b}");
        }
    }

    let src_mxfp4 = QuantWeightMatrix::encode_ds_mxfp4(&w_raw, n, k).unwrap();
    let pk = make_param_key("blk.0.w1", ParamRole::MoeGate, None);
    let parent_id = Digest::hash_domain("parent", b"mxfp4_v1");
    let req = weight_requantize(
        &src_mxfp4,
        Some(parent_id),
        pk,
        RequantTarget::SymInt {
            bits: 4,
            group_size: 32,
        },
        true,
        &cancel,
    )
    .unwrap();
    assert!(req.variant.lossy_reencoded);
    assert_eq!(req.variant.parent_variant_id, Some(parent_id));
    assert!(req.loss.mse >= 0.0 && req.loss.max_abs_err >= 0.0 && req.loss.sqnr_db > 5.0);
}

pub(crate) fn run_q14_neg() {
    let cancel = CancelToken::new();
    let w_raw = synthetic_vec(2 * 32, 9);
    let src = QuantWeightMatrix::encode_ds_mxfp4(&w_raw, 2, 32).unwrap();
    let pk = make_param_key("blk.0.w1", ParamRole::MoeGate, None);

    let err = weight_requantize(
        &src,
        None,
        pk,
        RequantTarget::SymInt {
            bits: 4,
            group_size: 32,
        },
        false,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::LossyNotAuthorized));
    assert_eq!(err.cli_exit_code(), 59);

    assert_eq!(
        activation_quantize(&[1.0, f32::NAN], 1, 2, ActQuantMode::Int8PerRow, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        53
    );
    let bad_i8 = QuantizedActivation {
        mode: ActQuantMode::Int8PerRow,
        rows: 1,
        cols: 2,
        group_size: 2,
        codes: vec![0x80, 0x01],
        scales: ActScales::F32(vec![1.0]),
    };
    assert_eq!(
        activation_dequantize(&bad_i8, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        52
    );

    let eye = QuantWeightMatrix::dense_f32(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let y_once = linear_fused(
        &[1.0, 2.0],
        1,
        &eye,
        Some(&[10.0, 20.0]),
        Epilogue::None,
        &cancel,
    )
    .unwrap();
    assert_eq!(y_once, vec![11.0, 22.0]);
    assert_ne!(y_once, vec![21.0, 42.0]);

    assert_eq!(
        linear_fused(&[1.0, 2.0], 1, &eye, Some(&[10.0]), Epilogue::None, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        52
    );
}

pub(crate) fn run_q15_pos() {
    let cancel = CancelToken::new();
    let x = [1.0_f32, -1.0, 2.0, 0.0];
    let golden = [0.731_059_f32, 0.268_941, 3.523_188, 4.523_188];
    let routes = [TokenRoute {
        token_idx: 0,
        expert_orig_id: 7,
        weight: 1.0,
    }];

    // Dense FP32 truth matches §6 golden vector to < 1e-5.
    let (g_raw, u_raw, d_raw) = micro_expert_raw_weights();
    let dense_exp = ExpertWeights {
        origin_id: 7,
        gate: Some(QuantWeightMatrix::dense_f32(3, 4, g_raw).unwrap()),
        up: QuantWeightMatrix::dense_f32(3, 4, u_raw.clone()).unwrap(),
        down: QuantWeightMatrix::dense_f32(4, 3, d_raw.clone()).unwrap(),
    };
    let y_dense = moe_forward_layer(
        &x,
        1,
        4,
        &routes,
        &map_one_expert(dense_exp),
        None,
        MoeActivation::SiLuGated,
        ActClampSpec::None,
        RouteWeightSite::AfterDown,
        DType::FP32,
        None,
        &cancel,
    )
    .unwrap();
    for (i, (&got, &want)) in y_dense.iter().zip(golden.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "dense dim {i}: got={got}, want={want}"
        );
    }

    // Heterogeneous (2/3/4-bit) and homogeneous (4/4/4-bit) SymInt match golden within FP16 scale error.
    for bits in [(2, 3, 4), (4, 4, 4)] {
        let exp = build_micro_expert(7, bits);
        let experts = map_one_expert(exp);
        let y = moe_forward_layer(
            &x,
            1,
            4,
            &routes,
            &experts,
            None,
            MoeActivation::SiLuGated,
            ActClampSpec::None,
            RouteWeightSite::AfterDown,
            DType::FP32,
            None,
            &cancel,
        )
        .unwrap();
        for (i, (&got, &want)) in y.iter().zip(golden.iter()).enumerate() {
            let tol = 1e-3 * want.abs() + 1e-4;
            assert!(
                (got - want).abs() < tol,
                "bits={bits:?} dim {i}: got={got}, want={want}"
            );
        }
    }

    let mut experts = BTreeMap::new();
    experts.insert(0, build_micro_expert(0, (4, 4, 4)));
    experts.insert(1, build_micro_expert(1, (2, 3, 4)));
    let shared = build_micro_expert(99, (4, 4, 4));
    let two_routes = [
        TokenRoute {
            token_idx: 0,
            expert_orig_id: 1,
            weight: 0.4,
        },
        TokenRoute {
            token_idx: 0,
            expert_orig_id: 0,
            weight: 0.6,
        },
    ];
    let y_with_shared = moe_forward_layer(
        &x,
        1,
        4,
        &two_routes,
        &experts,
        Some(&shared),
        MoeActivation::SiLuGated,
        ActClampSpec::None,
        RouteWeightSite::AfterDown,
        DType::FP32,
        None,
        &cancel,
    )
    .unwrap();
    for (&got, &want) in y_with_shared.iter().zip(golden.iter()) {
        let target = 2.0 * want;
        assert!((got - target).abs() < 1e-3 * target.abs() + 1e-4);
    }

    let two_proj = ExpertWeights {
        origin_id: 5,
        gate: None,
        up: QuantWeightMatrix::dense_f32(3, 4, u_raw).unwrap(),
        down: QuantWeightMatrix::dense_f32(4, 3, d_raw).unwrap(),
    };
    let h_relu2 = moe_gate_up(
        &x,
        1,
        &two_proj,
        MoeActivation::ReLu2TwoProj,
        ActClampSpec::None,
        None,
        &cancel,
    )
    .unwrap();
    assert_eq!(h_relu2, vec![1.0, 0.0, 4.0]);
}

pub(crate) fn run_q15_neg() {
    let cancel = CancelToken::new();
    let x = [1.0_f32, -1.0, 2.0, 0.0];
    let three_proj = build_micro_expert(0, (4, 4, 4));
    let err = moe_gate_up(
        &x,
        1,
        &three_proj,
        MoeActivation::ReLu2TwoProj,
        ActClampSpec::None,
        None,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::ProjectionDesync));
    assert_eq!(err.cli_exit_code(), 55);

    let (_, u_raw, d_raw) = micro_expert_raw_weights();
    let two_proj = ExpertWeights {
        origin_id: 1,
        gate: None,
        up: QuantWeightMatrix::dense_f32(3, 4, u_raw).unwrap(),
        down: QuantWeightMatrix::dense_f32(4, 3, d_raw).unwrap(),
    };
    assert_eq!(
        moe_gate_up(
            &x,
            1,
            &two_proj,
            MoeActivation::SiLuGated,
            ActClampSpec::None,
            None,
            &cancel
        )
        .unwrap_err()
        .cli_exit_code(),
        55
    );

    let experts = map_one_expert(three_proj);
    let routes = [
        TokenRoute {
            token_idx: 0,
            expert_orig_id: 0,
            weight: 0.5,
        },
        TokenRoute {
            token_idx: 0,
            expert_orig_id: 0,
            weight: 0.5,
        },
    ];
    let mut plan = moe_bucket(1, &routes, &experts, &cancel).unwrap();
    plan.inverse_perm = vec![0, 0];
    let dummy_out = vec![MoeDownOutput {
        y_bucket: vec![0.0_f32; 8],
        weight_applied: true,
    }];
    assert_eq!(
        moe_reduce(1, 4, &plan, &dummy_out, None, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        52
    );
}

pub(crate) fn run_q16_pos() {
    let cancel = CancelToken::new();
    let g_raw = synthetic_vec(64 * 32, 1);
    let u_raw = synthetic_vec(64 * 32, 2);
    let d_raw = synthetic_vec(32 * 64, 3);
    let exp64 = ExpertWeights {
        origin_id: 12,
        gate: Some(QuantWeightMatrix::encode_sym_int(&g_raw, 64, 32, 4, 32).unwrap()),
        up: QuantWeightMatrix::encode_sym_int(&u_raw, 64, 32, 4, 32).unwrap(),
        down: QuantWeightMatrix::encode_sym_int(&d_raw, 32, 64, 4, 32).unwrap(),
    };
    let kept_group1: Vec<usize> = (32..64).collect();
    let sel = channel_select(
        Some(&kept_group1),
        &kept_group1,
        &kept_group1,
        &exp64,
        MoeActivation::SiLuGated,
        false,
        &cancel,
    )
    .unwrap();
    assert!(!sel.lossy_reencoded);
    assert_eq!(sel.expert.up.rows(), 32);
    assert_eq!(sel.expert.down.cols(), 32);

    let exp = build_micro_expert(7, (4, 4, 4));
    let kept = [2_usize, 0];
    let pruned = channel_select(
        Some(&kept),
        &kept,
        &kept,
        &exp,
        MoeActivation::SiLuGated,
        true,
        &cancel,
    )
    .unwrap();
    assert!(pruned.lossy_reencoded);
    let x = [1.0_f32, -1.0, 2.0, 0.0];
    let h = moe_gate_up(
        &x,
        1,
        &pruned.expert,
        MoeActivation::SiLuGated,
        ActClampSpec::None,
        None,
        &cancel,
    )
    .unwrap();
    let y = linear_gemv(&h, &pruned.expert.down, &cancel).unwrap();
    assert!((y[0] - 0.731_059).abs() < 3e-3);
    assert!(y[1].abs() < 1e-6);
    assert!((y[2] - 3.523_188).abs() < 4e-3);
    assert!((y[3] - 4.254_247).abs() < 5e-3);
}

pub(crate) fn run_q16_neg() {
    let cancel = CancelToken::new();
    let exp = build_micro_expert(7, (4, 4, 4));

    let err_desync = channel_select(
        Some(&[0, 2]),
        &[2, 0],
        &[2, 0],
        &exp,
        MoeActivation::SiLuGated,
        true,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_desync.quant_code(),
        Some(QuantErrorCode::ProjectionDesync)
    );
    assert_eq!(err_desync.cli_exit_code(), 55);

    let err_down = channel_select(
        Some(&[0, 2]),
        &[0, 2],
        &[0, 1],
        &exp,
        MoeActivation::SiLuGated,
        true,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_down.quant_code(),
        Some(QuantErrorCode::ProjectionDesync)
    );

    let err_lossy = channel_select(
        Some(&[0, 2]),
        &[0, 2],
        &[0, 2],
        &exp,
        MoeActivation::SiLuGated,
        false,
        &cancel,
    )
    .unwrap_err();
    assert_eq!(
        err_lossy.quant_code(),
        Some(QuantErrorCode::LossyNotAuthorized)
    );
    assert_eq!(err_lossy.cli_exit_code(), 59);
}

pub(crate) fn run_q17_alias_pos() {
    let cancel = CancelToken::new();
    let binding = make_tied_binding(Some("tied_vocab"), ParamRole::Embed);
    let raw = synthetic_vec(8 * 16, 15);
    let weight = QuantWeightMatrix::encode_sym_int(&raw, 8, 16, 8, 16).unwrap();

    let emb = alias_project(
        &binding,
        &weight,
        AliasProjectMode::EmbedGather,
        AliasProjectInput::TokenIds(&[5, 2, 5]),
        &cancel,
    )
    .unwrap();
    assert_eq!(emb.len(), 3 * 16);
    assert_eq!(&emb[0..16], &emb[32..48]);

    let hidden = &emb[0..16];
    let logits = alias_project(
        &binding,
        &weight,
        AliasProjectMode::LmHeadGemm,
        AliasProjectInput::HiddenStates {
            data: hidden,
            batch_tokens: 1,
        },
        &cancel,
    )
    .unwrap();
    let self_dot: f32 = hidden.iter().map(|v| v * v).sum();
    assert!((logits[5] - self_dot).abs() < 1e-4);
}

pub(crate) fn run_q17_alias_neg() {
    let cancel = CancelToken::new();
    let weight = QuantWeightMatrix::dense_f32(4, 16, synthetic_vec(64, 19)).unwrap();
    let untied = make_tied_binding(None, ParamRole::Embed);
    assert_eq!(
        alias_project(
            &untied,
            &weight,
            AliasProjectMode::EmbedGather,
            AliasProjectInput::TokenIds(&[0]),
            &cancel,
        )
        .unwrap_err()
        .cli_exit_code(),
        54
    );
    let tied = make_tied_binding(Some("tied_vocab"), ParamRole::Embed);
    assert_eq!(
        alias_project(
            &tied,
            &weight,
            AliasProjectMode::LmHeadGemm,
            AliasProjectInput::TokenIds(&[0]),
            &cancel,
        )
        .unwrap_err()
        .cli_exit_code(),
        54
    );
}

pub(crate) fn run_q35_gather_pos() {
    let cancel = CancelToken::new();
    let raw = synthetic_vec(6 * 32, 23);
    let tbl = QuantWeightMatrix::encode_ds_fp8_32x32(&raw, 6, 32).unwrap();
    let req = [3_u32, 0, 3, 4, 0, 3];
    let (restored, unique_fetches) = table_gather(&req, &tbl, &cancel).unwrap();
    assert_eq!(unique_fetches, 3);
    assert_eq!(restored.len(), 6 * 32);

    let mut check_row = vec![0.0_f32; 32];
    for (i, &rid) in req.iter().enumerate() {
        tbl.decode_row_into(rid as usize, &mut check_row).unwrap();
        assert_eq!(&restored[i * 32..(i + 1) * 32], check_row.as_slice());
    }
}

pub(crate) fn run_q35_gather_neg() {
    let cancel = CancelToken::new();
    let tbl = QuantWeightMatrix::dense_f32(4, 8, synthetic_vec(32, 5)).unwrap();
    let err = table_gather(&[0, 4], &tbl, &cancel).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err.cli_exit_code(), 52);

    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert!(matches!(
        table_gather(&[0, 1], &tbl, &cancelled).unwrap_err(),
        CoreError::Cancelled(_)
    ));
}

pub(crate) fn run_q36_kv_pos() {
    let cancel = CancelToken::new();
    let vals = synthetic_vec(4 * 64, 31);
    for (proto, tol) in [
        (KvStateProtocol::Fp8G32Ue8m0V1, 0.25_f32),
        (KvStateProtocol::Fp4G16E4m3V1, 0.75_f32),
        (KvStateProtocol::Fp4G32Ue8m0V1, 0.75_f32),
        (KvStateProtocol::Int8F16ScaleV1, 0.05_f32),
    ] {
        for role in [KvRole::K, KvRole::V] {
            let page = kv_encode(&vals, proto, role, 2, 128, 4, 64, &cancel).unwrap();
            page.verify_digest().unwrap();
            let decoded = kv_decode(&page, proto, &cancel).unwrap();
            let max_err = vals
                .iter()
                .zip(decoded.iter())
                .fold(0.0_f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_err < tol,
                "proto={proto:?} role={role:?} max_err={max_err}"
            );
        }
    }
}

pub(crate) fn run_q36_kv_neg() {
    let cancel = CancelToken::new();
    let vals = synthetic_vec(2 * 32, 37);
    let mut page = kv_encode(
        &vals,
        KvStateProtocol::Fp8G32Ue8m0V1,
        KvRole::K,
        0,
        0,
        2,
        32,
        &cancel,
    )
    .unwrap();
    assert_eq!(
        kv_decode(&page, KvStateProtocol::Fp4G32Ue8m0V1, &cancel)
            .unwrap_err()
            .cli_exit_code(),
        54
    );
    page.payload[0] ^= 0x01;
    let err = kv_decode(&page, KvStateProtocol::Fp8G32Ue8m0V1, &cancel).unwrap_err();
    assert_eq!(err.quant_code(), Some(QuantErrorCode::MerkleVerifyFailed));
    assert_eq!(err.cli_exit_code(), 62);
}

pub(crate) fn run_q50_rebind_pos() {
    let cancel = CancelToken::new();
    let bind_a = Digest::hash_domain("b", b"bind_a");
    let state_a = Digest::hash_domain("s", b"state_a");
    let lease = KvSlotLease {
        slot_id: 3,
        generation: 10,
        isolation_domain: "tenant-alpha".to_string(),
        binding_id: bind_a,
        state_id: state_a,
        kv_protocol: KvStateProtocol::Fp8G32Ue8m0V1,
        token_prefix: vec![1, 42, 99],
        in_flight_refs: 0,
    };
    let req_exact = KvRebindRequest {
        target_generation: 10,
        isolation_domain: "tenant-alpha".to_string(),
        binding_id: bind_a,
        state_id: state_a,
        kv_protocol: KvStateProtocol::Fp8G32Ue8m0V1,
        token_prefix: vec![1, 42, 99],
    };
    match kv_slot_rebind(&lease, &req_exact, &cancel).unwrap() {
        SlotRebindOutcome::Reuse {
            slot_id,
            matched_prefix_len,
            ..
        } => {
            assert_eq!(slot_id, 3);
            assert_eq!(matched_prefix_len, 3);
        }
        other => panic!("expected Reuse, got {other:?}"),
    }

    let mut req_diff_prefix = req_exact.clone();
    req_diff_prefix.token_prefix = vec![1, 42, 100];
    assert_eq!(
        kv_slot_rebind(&lease, &req_diff_prefix, &cancel).unwrap(),
        SlotRebindOutcome::Invalidate {
            slot_id: 3,
            reason: InvalidateReason::PrefixMismatch,
        }
    );

    let mut req_diff_state = req_exact;
    req_diff_state.state_id = Digest::hash_domain("s", b"state_b");
    assert_eq!(
        kv_slot_rebind(&lease, &req_diff_state, &cancel).unwrap(),
        SlotRebindOutcome::Invalidate {
            slot_id: 3,
            reason: InvalidateReason::StateIdChanged,
        }
    );
}

pub(crate) fn run_q50_rebind_neg() {
    let cancel = CancelToken::new();
    let bind_a = Digest::hash_domain("b", b"bind_a");
    let state_a = Digest::hash_domain("s", b"state_a");
    let lease = KvSlotLease {
        slot_id: 5,
        generation: 1,
        isolation_domain: "tenant-alpha".to_string(),
        binding_id: bind_a,
        state_id: state_a,
        kv_protocol: KvStateProtocol::Fp8G32Ue8m0V1,
        token_prefix: vec![10, 20],
        in_flight_refs: 0,
    };

    let req_other_tenant = KvRebindRequest {
        target_generation: 1,
        isolation_domain: "tenant-beta".to_string(),
        binding_id: bind_a,
        state_id: state_a,
        kv_protocol: KvStateProtocol::Fp8G32Ue8m0V1,
        token_prefix: vec![10, 20],
    };
    let err = kv_slot_rebind(&lease, &req_other_tenant, &cancel).unwrap_err();
    assert_eq!(
        err.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(err.cli_exit_code(), 64);

    let mut active_lease = lease;
    active_lease.in_flight_refs = 2;
    let req_changed = KvRebindRequest {
        target_generation: 1,
        isolation_domain: "tenant-alpha".to_string(),
        binding_id: bind_a,
        state_id: state_a,
        kv_protocol: KvStateProtocol::Fp8G32Ue8m0V1,
        token_prefix: vec![10, 21],
    };
    let err_lease = kv_slot_rebind(&active_lease, &req_changed, &cancel).unwrap_err();
    assert_eq!(
        err_lease.quant_code(),
        Some(QuantErrorCode::SnapshotLeaseConflict)
    );
    assert_eq!(err_lease.cli_exit_code(), 64);
}
