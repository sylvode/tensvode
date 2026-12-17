//! Canonical unit test entry points (`tests::t_q08_pos/neg` through `tests::t_q70_pos/neg`).

use crate::test_cases_core::*;
use crate::test_cases_ds::*;

#[test]
fn t_q08_pos() {
    run_q08_pos();
}

#[test]
fn t_q08_neg() {
    run_q08_neg();
}

#[test]
fn t_q14_pos() {
    run_q14_pos();
}

#[test]
fn t_q14_neg() {
    run_q14_neg();
}

#[test]
fn t_q15_pos() {
    run_q15_pos();
}

#[test]
fn t_q15_neg() {
    run_q15_neg();
}

#[test]
fn t_q16_pos() {
    run_q16_pos();
}

#[test]
fn t_q16_neg() {
    run_q16_neg();
}

#[test]
fn t_q17_alias_pos() {
    run_q17_alias_pos();
}

#[test]
fn t_q17_alias_neg() {
    run_q17_alias_neg();
}

#[test]
fn t_q35_gather_pos() {
    run_q35_gather_pos();
}

#[test]
fn t_q35_gather_neg() {
    run_q35_gather_neg();
}

#[test]
fn t_q36_kv_pos() {
    run_q36_kv_pos();
}

#[test]
fn t_q36_kv_neg() {
    run_q36_kv_neg();
}

#[test]
fn t_q50_rebind_pos() {
    run_q50_rebind_pos();
}

#[test]
fn t_q50_rebind_neg() {
    run_q50_rebind_neg();
}

#[test]
fn t_q55_pos() {
    run_q55_pos();
}

#[test]
fn t_q55_neg() {
    run_q55_neg();
}

#[test]
fn t_q62_pos() {
    run_q62_pos();
}

#[test]
fn t_q62_neg() {
    run_q62_neg();
}

#[test]
fn t_q68_pos() {
    run_q68_pos();
}

#[test]
fn t_q68_neg() {
    run_q68_neg();
}

#[test]
fn t_q69_hc_pos() {
    run_q69_hc_pos();
}

#[test]
fn t_q69_hc_neg() {
    run_q69_hc_neg();
}

#[test]
fn t_q70_pos() {
    run_q70_pos();
}

#[test]
fn t_q70_neg() {
    run_q70_neg();
}

#[test]
#[allow(clippy::unwrap_used)]
fn t_wave3a_engram_unicode_and_catalog_dispatch() {
    // Full Unicode NFKD + StripAccents(Mn) + Lowercase + [ \t\r\n]+ parity checks (A1-C2).
    assert_eq!(crate::fold_engram_token_text("İ", "İ"), "i");
    assert_eq!(crate::fold_engram_token_text("ёй", "ёй"), "еи");
    assert_eq!(crate::fold_engram_token_text("άέή", "άέή"), "αεη");
    assert_eq!(
        crate::fold_engram_token_text("ＡＢＣ　ｶﾞ", "ＡＢＣ　ｶﾞ"),
        "abc カ"
    );
    assert_eq!(
        crate::fold_engram_token_text("  a\t\nb\rc  ", "  a\t\nb\rc  "),
        "a b c"
    );
    // \x0b (vertical tab) is NOT collapsed by Python re.sub(r"[ \t\r\n]+", " ", ...).
    assert_eq!(crate::fold_engram_token_text("a\x0bb", "a\x0bb"), "a\x0bb");

    let cat = crate::OpCatalog::builtin();
    let cancel = crate::CancelToken::new();

    // ResidualFitV1/MergeV1 must pass num_g (not w.len()) into residual_merge_prefix.
    let w = [1.0_f32, -0.5, 0.25, 0.75, -1.25, 0.5, 0.125, -0.25];
    let mut out = [0.0_f32; 8];
    let mut scratch = vec![0_u8; 64];
    let attrs = crate::OpAttrs::new().with_u64("group_size", 4);
    let mut call = crate::HostQuantCall {
        shape: crate::CallShape {
            inputs: vec![tensvode_quant_ir::QuantPortSpec {
                dtype: crate::DType::FP32,
                shape: vec![8],
                domain: crate::QuantDomain::Weight,
                device: "cpu:0".to_string(),
                layout_id: "linear_dense".to_string(),
                activation_protocol: tensvode_quant_ir::ActivationQuantProtocol::None,
                unfolded_paired_scale: None,
                hadamard_domain: None,
            }],
            outputs: vec![],
            attrs,
            max_scratch_bytes: Some(64),
        },
        inputs_f32: vec![&w],
        inputs_bytes: vec![],
        outputs_f32: vec![&mut out],
        outputs_bytes: vec![],
        scratch: &mut scratch,
    };
    cat.execute(crate::OpId::ResidualFitV1, &mut call, &cancel)
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite()));

    // BitsPackV1/BitsUnpackV1 at b=9 preserves >8-bit codes via u16 LE.
    let codes_u16: Vec<u8> = [0_u16, 257, 511, 300]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let mut packed = [0_u8; 5];
    let pack_attrs = crate::OpAttrs::new().with_u64("bits", 9);
    let mut pack_call = crate::HostQuantCall {
        shape: crate::CallShape {
            inputs: vec![tensvode_quant_ir::QuantPortSpec {
                dtype: crate::DType::INT8,
                shape: vec![8],
                domain: crate::QuantDomain::Weight,
                device: "cpu:0".to_string(),
                layout_id: "linear_dense".to_string(),
                activation_protocol: tensvode_quant_ir::ActivationQuantProtocol::None,
                unfolded_paired_scale: None,
                hadamard_domain: None,
            }],
            outputs: vec![],
            attrs: pack_attrs,
            max_scratch_bytes: Some(64),
        },
        inputs_f32: vec![],
        inputs_bytes: vec![&codes_u16],
        outputs_f32: vec![],
        outputs_bytes: vec![&mut packed],
        scratch: &mut scratch,
    };
    cat.execute(crate::OpId::BitsPackV1, &mut pack_call, &cancel)
        .unwrap();
    let mut unpacked = [0_u8; 8];
    let unpack_attrs = crate::OpAttrs::new()
        .with_u64("bits", 9)
        .with_u64("count", 4);
    let mut unpack_call = crate::HostQuantCall {
        shape: crate::CallShape {
            inputs: vec![tensvode_quant_ir::QuantPortSpec {
                dtype: crate::DType::INT8,
                shape: vec![5],
                domain: crate::QuantDomain::Weight,
                device: "cpu:0".to_string(),
                layout_id: "linear_dense".to_string(),
                activation_protocol: tensvode_quant_ir::ActivationQuantProtocol::None,
                unfolded_paired_scale: None,
                hadamard_domain: None,
            }],
            outputs: vec![],
            attrs: unpack_attrs,
            max_scratch_bytes: Some(64),
        },
        inputs_f32: vec![],
        inputs_bytes: vec![&packed],
        outputs_f32: vec![],
        outputs_bytes: vec![&mut unpacked],
        scratch: &mut scratch,
    };
    cat.execute(crate::OpId::BitsUnpackV1, &mut unpack_call, &cancel)
        .unwrap();
    assert_eq!(unpacked, codes_u16.as_slice());

    // Higher-layer ops fail closed with KernelUnsupported instead of silent identity copy.
    let mut dummy = [0.0_f32; 4];
    let mut higher_call = crate::HostQuantCall {
        shape: crate::CallShape {
            inputs: vec![],
            outputs: vec![],
            attrs: crate::OpAttrs::new(),
            max_scratch_bytes: Some(64),
        },
        inputs_f32: vec![&w[..4]],
        inputs_bytes: vec![],
        outputs_f32: vec![&mut dummy],
        outputs_bytes: vec![],
        scratch: &mut scratch,
    };
    let err = cat
        .execute(crate::OpId::PlanSelectV1, &mut higher_call, &cancel)
        .unwrap_err();
    assert_eq!(
        err.quant_code(),
        Some(crate::QuantErrorCode::KernelUnsupported)
    );
}
