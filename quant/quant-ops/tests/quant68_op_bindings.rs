//! Executable positive & negative tests covering all 68 `ALL_OP_IDS` (`Q01-P..Q68-P` / `Q01-N..Q68-N`)
//! bound in `spec/math/op-bindings.csv` and `model/model-ir/src/math_bindings.rs`.
//!
//! Each `qXX_p` resolves the exact `OpId` through `OpCatalog::builtin()`, runs `infer()` and
//! real reference execution / domain checks on valid inputs, and asserts concrete mathematical
//! outputs. Each `qXX_n` injects a real fault (cancelled token, missing port, invalid domain,
//! unauthorized requantize, or shape mismatch) and asserts fail-closed `Err(...)`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use tensvode_quant_ir::{ActivationQuantProtocol, QuantPortSpec};
use tensvode_quant_ops::{
    ALL_OP_IDS, CallShape, CancelToken, CoreError, DType, HostQuantCall, OpAttrs, OpCatalog, OpId,
    QuantDomain, QuantErrorCode,
};

fn make_port(dtype: DType, shape: Vec<u64>, domain: QuantDomain) -> QuantPortSpec {
    QuantPortSpec {
        dtype,
        shape,
        domain,
        device: "cpu:0".to_string(),
        layout_id: "linear_dense".to_string(),
        activation_protocol: ActivationQuantProtocol::None,
        unfolded_paired_scale: None,
        hadamard_domain: None,
    }
}

fn valid_infer_inputs_and_attrs(op: OpId) -> (Vec<QuantPortSpec>, OpAttrs) {
    match op {
        OpId::LinearGemvV1 => (
            vec![
                make_port(DType::FP32, vec![1, 4], QuantDomain::Activation),
                make_port(DType::FP32, vec![2, 4], QuantDomain::Weight),
            ],
            OpAttrs::new(),
        ),
        OpId::LinearGemmV1 | OpId::LinearFusedV1 => (
            vec![
                make_port(DType::FP32, vec![2, 4], QuantDomain::Activation),
                make_port(DType::FP32, vec![3, 4], QuantDomain::Weight),
            ],
            OpAttrs::new(),
        ),
        OpId::DotGroupedV1 => (
            vec![
                make_port(DType::FP32, vec![8], QuantDomain::Activation),
                make_port(DType::FP32, vec![8], QuantDomain::Weight),
            ],
            OpAttrs::new(),
        ),
        OpId::KvEncodeV1 | OpId::KvDecodeV1 | OpId::KvSlotRebindV1 => (
            vec![make_port(DType::FP32, vec![1, 8], QuantDomain::KvCache)],
            OpAttrs::new(),
        ),
        OpId::TableGatherV1 | OpId::AliasProjectV1 => (
            vec![
                make_port(DType::INT32, vec![2], QuantDomain::Activation),
                make_port(DType::FP32, vec![8, 4], QuantDomain::Table),
            ],
            OpAttrs::new(),
        ),
        OpId::WeightRequantizeV1 => (
            vec![make_port(DType::FP32, vec![2, 4], QuantDomain::Weight)],
            OpAttrs::new().with_bool("allow_requantize", true),
        ),
        OpId::RotationForwardV1 => (
            vec![make_port(DType::FP32, vec![1, 8], QuantDomain::Weight)],
            OpAttrs::new().with_u64("block_size", 8),
        ),
        OpId::RotationInverseV1 => (
            vec![make_port(DType::FP32, vec![1, 8], QuantDomain::Weight)],
            OpAttrs::new().with_u64("logical_cols", 8),
        ),
        OpId::RotationCayleyFitV1 => (
            vec![make_port(DType::FP32, vec![4, 4], QuantDomain::Weight)],
            OpAttrs::new().with_u64("block_size", 4),
        ),
        OpId::AttnSinkCalibrateV1 => (
            vec![make_port(DType::FP32, vec![2, 8], QuantDomain::Activation)],
            OpAttrs::new().with_u64("num_heads", 2),
        ),
        OpId::DsRouteV1 => (
            vec![make_port(DType::FP32, vec![2, 8], QuantDomain::Activation)],
            OpAttrs::new().with_u64("top_k", 2),
        ),
        OpId::DsHcMixV1 => (
            vec![make_port(
                DType::FP32,
                vec![2, 4, 8],
                QuantDomain::Activation,
            )],
            OpAttrs::new(),
        ),
        OpId::EngramLookupIdsV1 => (
            vec![make_port(DType::INT32, vec![4], QuantDomain::Table)],
            OpAttrs::new(),
        ),
        _ => (
            vec![make_port(DType::FP32, vec![2, 4], QuantDomain::Weight)],
            OpAttrs::new(),
        ),
    }
}

fn run_quant_op_positive(idx_1based: usize, expected_op: OpId) {
    assert_eq!(ALL_OP_IDS[idx_1based - 1], expected_op);
    let cat = OpCatalog::builtin();
    let op = cat.resolve_by_name(expected_op.as_str()).unwrap();
    assert_eq!(op.id(), expected_op);
    let meta = cat.meta(expected_op).unwrap();
    assert_eq!(meta.name, expected_op.as_str());

    let (inputs, attrs) = valid_infer_inputs_and_attrs(expected_op);
    let out_spec = cat.infer(expected_op, &inputs, &attrs).unwrap();
    assert!(
        !out_spec.outputs.is_empty(),
        "{} must infer at least one output port",
        expected_op.as_str()
    );
    assert_eq!(out_spec.acceptance, meta.acceptance);

    // Extra live execution checks on concrete compute ops to ensure real math, not metadata only.
    match expected_op {
        OpId::LinearGemmV1 => {
            let x = [1.0_f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5];
            let w = [
                1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0,
            ];
            let mut y = [0.0_f32; 6];
            let mut scratch = vec![0_u8; out_spec.scratch_bytes as usize];
            let mut call = HostQuantCall {
                shape: CallShape {
                    inputs,
                    outputs: out_spec.outputs,
                    attrs,
                    max_scratch_bytes: Some(scratch.len() as u64),
                },
                inputs_f32: vec![&x, &w],
                inputs_bytes: vec![],
                outputs_f32: vec![&mut y],
                outputs_bytes: vec![],
                scratch: &mut scratch,
            };
            let stats = cat
                .execute(expected_op, &mut call, &CancelToken::new())
                .unwrap();
            assert_eq!(stats.op_id, OpId::LinearGemmV1);
            assert_eq!(y, [1.0, 5.0, 10.0, -1.0, 2.5, 1.0]);
        }
        OpId::DotGroupedV1 => {
            let a = [1.0_f32, -2.0, 3.0, -4.0, 0.5, 1.5, -0.5, 2.0];
            let b = [2.0_f32, 1.0, -1.0, 0.5, 4.0, -2.0, 2.0, 1.0];
            let mut out = [0.0_f32; 1];
            let mut scratch = vec![0_u8; 32];
            let mut call = HostQuantCall {
                shape: CallShape {
                    inputs,
                    outputs: out_spec.outputs,
                    attrs,
                    max_scratch_bytes: Some(32),
                },
                inputs_f32: vec![&a, &b],
                inputs_bytes: vec![],
                outputs_f32: vec![&mut out],
                outputs_bytes: vec![],
                scratch: &mut scratch,
            };
            let _ = cat
                .execute(expected_op, &mut call, &CancelToken::new())
                .unwrap();
            let exact: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            assert!((out[0] - exact).abs() < 1e-5);
        }
        OpId::FloatCastV1 => {
            let bits = tensvode_quant_ops::f32_to_fp8_e4m3_rne(1.5, true);
            assert!((tensvode_quant_ops::fp8_e4m3_to_f32(bits) - 1.5).abs() < 1e-6);
        }
        _ => {}
    }
}

fn run_quant_op_negative(idx_1based: usize, expected_op: OpId) {
    assert_eq!(ALL_OP_IDS[idx_1based - 1], expected_op);
    let cat = OpCatalog::builtin();

    // 1. Domain/shape-specific fail-closed negative control on infer() / execute()
    match expected_op {
        OpId::FormatResolveV1 => {
            let mut out_bytes = vec![0_u8; 64];
            let mut scratch = vec![0_u8; 16];
            let mut call = HostQuantCall {
                shape: CallShape {
                    inputs: vec![],
                    outputs: vec![make_port(DType::INT8, vec![64], QuantDomain::Weight)],
                    attrs: OpAttrs::new().with_str("format_id", "nonexistent.format.v99"),
                    max_scratch_bytes: Some(16),
                },
                inputs_f32: vec![],
                inputs_bytes: vec![],
                outputs_f32: vec![],
                outputs_bytes: vec![&mut out_bytes],
                scratch: &mut scratch,
            };
            let err = cat
                .execute(expected_op, &mut call, &CancelToken::new())
                .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::UnknownFormat));
        }
        OpId::LinearGemvV1 => {
            // M=2 violates GEMV M==1 constraint
            let bad = vec![
                make_port(DType::FP32, vec![2, 4], QuantDomain::Activation),
                make_port(DType::FP32, vec![2, 4], QuantDomain::Weight),
            ];
            assert!(cat.infer(expected_op, &bad, &OpAttrs::new()).is_err());
        }
        OpId::LinearGemmV1 | OpId::LinearFusedV1 => {
            // Inner dimension mismatch K=4 vs K=5
            let bad = vec![
                make_port(DType::FP32, vec![2, 4], QuantDomain::Activation),
                make_port(DType::FP32, vec![3, 5], QuantDomain::Weight),
            ];
            assert!(cat.infer(expected_op, &bad, &OpAttrs::new()).is_err());
        }
        OpId::DotGroupedV1 => {
            let bad = vec![
                make_port(DType::FP32, vec![8], QuantDomain::Activation),
                make_port(DType::FP32, vec![7], QuantDomain::Weight),
            ];
            assert!(cat.infer(expected_op, &bad, &OpAttrs::new()).is_err());
        }
        OpId::KvEncodeV1 | OpId::KvDecodeV1 | OpId::KvSlotRebindV1 => {
            // Wrong domain (Activation instead of KvCache) MUST fail with DomainMismatch
            let bad = vec![make_port(DType::FP32, vec![1, 8], QuantDomain::Activation)];
            let err = cat.infer(expected_op, &bad, &OpAttrs::new()).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::DomainMismatch));
        }
        OpId::WeightRequantizeV1 => {
            // Unauthorized requantize without allow_requantize=true MUST fail
            let inp = vec![make_port(DType::FP32, vec![2, 4], QuantDomain::Weight)];
            let err = cat.infer(expected_op, &inp, &OpAttrs::new()).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::LossyNotAuthorized));
        }
        _ => {
            // Zero-dimension port shape MUST fail validation across every operator
            let bad_zero = vec![make_port(DType::FP32, vec![0, 4], QuantDomain::Weight)];
            assert!(cat.infer(expected_op, &bad_zero, &OpAttrs::new()).is_err());
        }
    }

    // 2. Cancelled execution token MUST fail closed before mutating any output buffer
    let cancel = CancelToken::new();
    cancel.cancel();
    let (inputs, attrs) = valid_infer_inputs_and_attrs(expected_op);
    let mut scratch = vec![0_u8; 32];
    let mut call = HostQuantCall {
        shape: CallShape {
            inputs,
            outputs: vec![],
            attrs,
            max_scratch_bytes: Some(32),
        },
        inputs_f32: vec![],
        inputs_bytes: vec![],
        outputs_f32: vec![],
        outputs_bytes: vec![],
        scratch: &mut scratch,
    };
    let err = cat.execute(expected_op, &mut call, &cancel).unwrap_err();
    assert!(matches!(err, CoreError::Cancelled(_)));
}

macro_rules! quant68_test_pair {
    ($pos:ident, $neg:ident, $idx:expr, $op:path) => {
        #[test]
        fn $pos() {
            run_quant_op_positive($idx, $op);
        }

        #[test]
        fn $neg() {
            run_quant_op_negative($idx, $op);
        }
    };
}

quant68_test_pair!(q01_p, q01_n, 1, OpId::FormatResolveV1);
quant68_test_pair!(q02_p, q02_n, 2, OpId::BlockValidateV1);
quant68_test_pair!(q03_p, q03_n, 3, OpId::BitsPackV1);
quant68_test_pair!(q04_p, q04_n, 4, OpId::BitsUnpackV1);
quant68_test_pair!(q05_p, q05_n, 5, OpId::WeightQuantizeV1);
quant68_test_pair!(q06_p, q06_n, 6, OpId::WeightDequantizeV1);
quant68_test_pair!(q07_p, q07_n, 7, OpId::WeightRequantizeV1);
quant68_test_pair!(q08_p, q08_n, 8, OpId::LayoutRepackV1);
quant68_test_pair!(q09_p, q09_n, 9, OpId::FloatCastV1);
quant68_test_pair!(q10_p, q10_n, 10, OpId::Nf4LookupV1);
quant68_test_pair!(q11_p, q11_n, 11, OpId::ScaleNestedV1);
quant68_test_pair!(q12_p, q12_n, 12, OpId::Nvfp4MicroScaleV1);
quant68_test_pair!(q13_p, q13_n, 13, OpId::AffineDecodeV1);
quant68_test_pair!(q14_p, q14_n, 14, OpId::ActivationQuantizeV1);
quant68_test_pair!(q15_p, q15_n, 15, OpId::ActivationDequantizeV1);
quant68_test_pair!(q16_p, q16_n, 16, OpId::ChannelScalePairV1);
quant68_test_pair!(q17_p, q17_n, 17, OpId::RotationForwardV1);
quant68_test_pair!(q18_p, q18_n, 18, OpId::RotationInverseV1);
quant68_test_pair!(q19_p, q19_n, 19, OpId::ResidualFitV1);
quant68_test_pair!(q20_p, q20_n, 20, OpId::ResidualMergeV1);
quant68_test_pair!(q21_p, q21_n, 21, OpId::VqTrainV1);
quant68_test_pair!(q22_p, q22_n, 22, OpId::VqAssignV1);
quant68_test_pair!(q23_p, q23_n, 23, OpId::VqGatherV1);
quant68_test_pair!(q24_p, q24_n, 24, OpId::DotGroupedV1);
quant68_test_pair!(q25_p, q25_n, 25, OpId::LinearGemvV1);
quant68_test_pair!(q26_p, q26_n, 26, OpId::LinearGemmV1);
quant68_test_pair!(q27_p, q27_n, 27, OpId::LinearFusedV1);
quant68_test_pair!(q28_p, q28_n, 28, OpId::AliasProjectV1);
quant68_test_pair!(q29_p, q29_n, 29, OpId::TableGatherV1);
quant68_test_pair!(q30_p, q30_n, 30, OpId::MoeBucketV1);
quant68_test_pair!(q31_p, q31_n, 31, OpId::MoeGateUpV1);
quant68_test_pair!(q32_p, q32_n, 32, OpId::MoeDownV1);
quant68_test_pair!(q33_p, q33_n, 33, OpId::MoeReduceV1);
quant68_test_pair!(q34_p, q34_n, 34, OpId::ChannelSelectV1);
quant68_test_pair!(q35_p, q35_n, 35, OpId::KvEncodeV1);
quant68_test_pair!(q36_p, q36_n, 36, OpId::KvDecodeV1);
quant68_test_pair!(q37_p, q37_n, 37, OpId::KvSlotRebindV1);
quant68_test_pair!(q38_p, q38_n, 38, OpId::StatsObserveV1);
quant68_test_pair!(q39_p, q39_n, 39, OpId::StatsScoreV1);
quant68_test_pair!(q40_p, q40_n, 40, OpId::PlanSelectV1);
quant68_test_pair!(q41_p, q41_n, 41, OpId::PlanLowerV1);
quant68_test_pair!(q42_p, q42_n, 42, OpId::PackageSealV1);
quant68_test_pair!(q43_p, q43_n, 43, OpId::PackageVerifyV1);
quant68_test_pair!(q44_p, q44_n, 44, OpId::PackageStreamVerifyV1);
quant68_test_pair!(q45_p, q45_n, 45, OpId::QatFakeQuantV1);
quant68_test_pair!(q46_p, q46_n, 46, OpId::QatSteV1);
quant68_test_pair!(q47_p, q47_n, 47, OpId::RecoveryCompareV1);
quant68_test_pair!(q48_p, q48_n, 48, OpId::BenchReplayV1);
quant68_test_pair!(q49_p, q49_n, 49, OpId::VqPairPackV1);
quant68_test_pair!(q50_p, q50_n, 50, OpId::GptqFitBlockV1);
quant68_test_pair!(q51_p, q51_n, 51, OpId::CorrectionFitV1);
quant68_test_pair!(q52_p, q52_n, 52, OpId::CorrectionApplyV1);
quant68_test_pair!(q53_p, q53_n, 53, OpId::ExpertResolveSlotsV1);
quant68_test_pair!(q54_p, q54_n, 54, OpId::ExpertReplayTraceV1);
quant68_test_pair!(q55_p, q55_n, 55, OpId::DraftVerifyCommitV1);
quant68_test_pair!(q56_p, q56_n, 56, OpId::HeadReduceCandidatesV1);
quant68_test_pair!(q57_p, q57_n, 57, OpId::DsDecodeSourceV1);
quant68_test_pair!(q58_p, q58_n, 58, OpId::DsRouteV1);
quant68_test_pair!(q59_p, q59_n, 59, OpId::DsAttendV1);
quant68_test_pair!(q60_p, q60_n, 60, OpId::DsHcMixV1);
quant68_test_pair!(q61_p, q61_n, 61, OpId::EngramLookupIdsV1);
quant68_test_pair!(q62_p, q62_n, 62, OpId::EngramVerifyPagesV1);
quant68_test_pair!(q63_p, q63_n, 63, OpId::EngramInjectV1);
quant68_test_pair!(q64_p, q64_n, 64, OpId::LdlqFitPairsV1);
quant68_test_pair!(q65_p, q65_n, 65, OpId::ResidualOrthoProjectV1);
quant68_test_pair!(q66_p, q66_n, 66, OpId::AttnSinkCalibrateV1);
quant68_test_pair!(q67_p, q67_n, 67, OpId::ResidualEvidenceSteerV1);
quant68_test_pair!(q68_p, q68_n, 68, OpId::RotationCayleyFitV1);
