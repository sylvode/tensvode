//! Unit tests for `tensvode-quant-codec` (`Q04`, `Q05`, `Q06`, `Q09`, `Q10`, `Q51`, `Q56`,
//! `Q66`, `Q75`).

#![allow(clippy::unwrap_used)]

use crate::*;
use tensvode_core_dtype::{bf16_to_f32, f32_to_f16, f32_to_fp8_e4m3, ue8m0_to_f32};
use tensvode_core_error::QuantErrorCode;
use tensvode_quant_core::{Digest, builtin_format_registry};

#[test]
fn t_q04_pos() {
    let reg = builtin_format_registry();
    assert_eq!(reg.resolve_ggml_type(30).unwrap().key.id, "ggml.bf16_v1");
    assert_eq!(
        reg.resolve("tv.nf4_v1").unwrap().geometry.ggml_type_id,
        None
    );

    let mut vals = Vec::with_capacity(128);
    for i in 0..128 {
        vals.push(NF4_CODEBOOK[i % 16] * if i < 64 { 2.0 } else { 0.5 });
    }
    let encoded = encode_nf4_blocks(&vals).unwrap();
    assert_eq!(encoded.len(), 2 * 36);
    let decoded = decode_nf4_blocks(&encoded, 128).unwrap();
    for (a, b) in decoded.iter().zip(vals.iter()) {
        assert!((a - b).abs() < 1e-6, "NF4 single mismatch: {a} vs {b}");
    }

    // Minimum-index tie breaking: midpoint between NF4_CODEBOOK[6] and NF4_CODEBOOK[7].
    let mid = 0.5 * (NF4_CODEBOOK[6] + NF4_CODEBOOK[7]);
    assert_eq!(nearest_nf4_nibble(mid), 6);

    let dq = encode_nf4_double_quant(&vals, 64).unwrap();
    let dq_dec = decode_nf4_double_quant(&dq).unwrap();
    assert_eq!(dq_dec.len(), vals.len());
    for (a, b) in dq_dec.iter().zip(vals.iter()) {
        assert!((a - b).abs() < 0.02, "NF4 DQ mismatch: {a} vs {b}");
    }
    let nested = decode_nested_nf4_scales(&[0, 10, 255], 0.01, 0.25).unwrap();
    assert!((nested[0] - 0.25).abs() < 1e-6);
    assert!((nested[1] - 0.35).abs() < 1e-6);
    assert!((nested[2] - 2.80).abs() < 1e-5);
}

#[test]
fn t_q04_neg() {
    let bad_len = encode_nf4_blocks(&[0.0; 63]).unwrap_err();
    assert_eq!(bad_len.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(bad_len.cli_exit_code(), 52);

    let mut bad_blk = vec![0_u8; 36];
    bad_blk[0..4].copy_from_slice(&(-1.0_f32).to_le_bytes());
    let neg_absmax = decode_nf4_blocks(&bad_blk, 64).unwrap_err();
    assert_eq!(
        neg_absmax.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(neg_absmax.cli_exit_code(), 53);

    let nan_nested = decode_nested_nf4_scales(&[1], f32::NAN, 0.0).unwrap_err();
    assert_eq!(
        nan_nested.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

#[test]
fn t_q05_pos() {
    let proof = LegacyProvenanceProof {
        generator_tag: "tv-legacy-v0-fixture".to_string(),
        manifest_sha256: Digest::hash_domain("legacy-v0", b"fixture"),
    };

    // Q6_K linear <-> interleaved exact 256-position invertibility.
    let mut linear = vec![0_u8; 210];
    for (i, b) in linear[..192].iter_mut().enumerate() {
        *b = ((i * 73 + 19) & 0xff) as u8;
    }
    for sb in 0..16 {
        linear[192 + sb] = ((sb as i8) - 7) as u8;
    }
    linear[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());

    let interleaved = repack_q6k_linear_to_interleaved(&linear).unwrap();
    let roundtrip = repack_q6k_interleaved_to_linear(&interleaved).unwrap();
    assert_eq!(roundtrip, linear);
    assert_eq!(
        decode_legacy_q6k_linear_v0(&linear, 256, Some(&proof)).unwrap(),
        decode_q6_k_standard(&interleaved, 256).unwrap()
    );

    // Explicit D03 probe: ql=[0x10, 0..], qh=[0xaa..], sc=[1..], d=0x3c00 diverges at 64/128.
    let mut d03 = vec![0_u8; 210];
    d03[0] = 0x10;
    d03[128..192].fill(0xaa);
    d03[192..208].fill(1);
    d03[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());
    let raw_lin = decode_legacy_q6k_linear_v0(&d03, 256, Some(&proof)).unwrap();
    let raw_int = decode_q6_k_standard(&d03, 256).unwrap();
    assert_ne!(raw_lin[64], raw_int[64]);
    assert_ne!(raw_lin[128], raw_int[128]);
    let repacked_d03 = layout_repack(RepackKind::Q6kLinearToInterleaved, &d03).unwrap();
    assert_eq!(decode_q6_k_standard(&repacked_d03, 256).unwrap(), raw_lin);

    // Q4_0 adjacent <-> split-half exact invertibility.
    let mut q40_adj = vec![0_u8; 18];
    q40_adj[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    for j in 0..16 {
        q40_adj[2 + j] = ((j as u8) & 0x0f) | ((((15 - j) as u8) & 0x0f) << 4);
    }
    let q40_split = repack_q40_adjacent_to_split_half(&q40_adj).unwrap();
    assert_eq!(
        repack_q40_split_half_to_adjacent(&q40_split).unwrap(),
        q40_adj
    );

    // Isolated legacy v0 Q40/Q80 decode with valid provenance proof.
    let mut leg_q40 = vec![0_u8; 20];
    leg_q40[0..4].copy_from_slice(&0.5_f32.to_le_bytes());
    leg_q40[4] = 0x97;
    let leg_q40_out = decode_legacy_q40_f32s_v0(&leg_q40, 32, Some(&proof)).unwrap();
    assert_eq!(leg_q40_out[0], -0.5);
    assert_eq!(leg_q40_out[16], 0.5);

    let mut leg_q80 = vec![0_u8; 36];
    leg_q80[0..4].copy_from_slice(&0.25_f32.to_le_bytes());
    leg_q80[4] = (-4_i8) as u8;
    let leg_q80_out = decode_legacy_q80_f32s_v0(&leg_q80, 32, Some(&proof)).unwrap();
    assert_eq!(leg_q80_out[0], -1.0);
}

#[test]
fn t_q05_neg() {
    let leg_q40 = vec![0_u8; 20];
    let missing = decode_legacy_q40_f32s_v0(&leg_q40, 32, None).unwrap_err();
    assert_eq!(missing.quant_code(), Some(QuantErrorCode::AmbiguousLegacy));
    assert_eq!(missing.cli_exit_code(), 51);

    let empty_tag = LegacyProvenanceProof {
        generator_tag: "   ".to_string(),
        manifest_sha256: Digest::hash_domain("t", b"1"),
    };
    assert_eq!(
        decode_legacy_q80_f32s_v0(&[0_u8; 36], 32, Some(&empty_tag))
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::AmbiguousLegacy)
    );

    let zero_dig = LegacyProvenanceProof {
        generator_tag: "legacy-gen".to_string(),
        manifest_sha256: Digest::zero(),
    };
    assert_eq!(
        decode_legacy_q40_f32s_v0(&leg_q40, 32, Some(&zero_dig))
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::AmbiguousLegacy)
    );

    // Standard 18B Q4_0 refuses 20B legacy block (exit 52).
    let wrong_q40 = decode_q4_0_standard(&leg_q40, 32).unwrap_err();
    assert_eq!(wrong_q40.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(wrong_q40.cli_exit_code(), 52);

    // Non-zero group FP16 super-scale underflow in Q6_K MUST fail with exit 53 (D03 fix).
    let mut tiny = vec![0.0_f32; 256];
    tiny[0] = 1e-10;
    let underflow = encode_q6_k_standard(&tiny).unwrap_err();
    assert_eq!(
        underflow.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(underflow.cli_exit_code(), 53);
}

#[test]
fn t_q06_pos() {
    for bits in 0..=u16::MAX {
        let f16_v = cast_bits_to_f32(u32::from(bits), FloatFormat::Fp16).unwrap();
        if !f16_v.is_nan() {
            assert_eq!(
                cast_f32_to_bits(f16_v, FloatFormat::Fp16).unwrap(),
                u32::from(bits)
            );
        }
        let bf16_v = cast_bits_to_f32(u32::from(bits), FloatFormat::Bf16).unwrap();
        if !bf16_v.is_nan() {
            assert_eq!(
                cast_f32_to_bits(bf16_v, FloatFormat::Bf16).unwrap(),
                u32::from(bits)
            );
        }
    }

    for b in 0..=255_u32 {
        let e4 = cast_bits_to_f32(b, FloatFormat::Fp8E4M3FnSat).unwrap();
        if !e4.is_nan() {
            assert_eq!(cast_f32_to_bits(e4, FloatFormat::Fp8E4M3FnSat).unwrap(), b);
            assert_eq!(
                cast_f32_to_bits(e4, FloatFormat::Fp8E4M3FnNoSat).unwrap(),
                b
            );
        }
        let e5 = cast_bits_to_f32(b, FloatFormat::Fp8E5M2).unwrap();
        if !e5.is_nan() {
            assert_eq!(cast_f32_to_bits(e5, FloatFormat::Fp8E5M2).unwrap(), b);
        }
        if b < 255 {
            let u_val = cast_bits_to_f32(b, FloatFormat::Ue8m0).unwrap();
            assert_eq!(u_val.to_bits(), 2.0_f32.powi((b as i32) - 127).to_bits());
            assert_eq!(cast_f32_to_bits(u_val, FloatFormat::Ue8m0).unwrap(), b);
        }
    }

    // E5M2 single-step RNE probe (avoids FP16 double rounding).
    let probe = 1.375_f32 - 2.0_f32.powi(-12);
    assert_eq!(cast_f32_to_bits(probe, FloatFormat::Fp8E5M2).unwrap(), 0x3d);

    assert_eq!(
        cast_f32_to_bits(f32::INFINITY, FloatFormat::Fp8E4M3FnSat).unwrap(),
        0x7e
    );
    assert_eq!(
        cast_f32_to_bits(f32::INFINITY, FloatFormat::Fp8E4M3FnNoSat).unwrap(),
        0x7f
    );

    for nib in 0..16_u32 {
        let v = cast_bits_to_f32(nib, FloatFormat::Fp4E2M1).unwrap();
        assert_eq!(cast_f32_to_bits(v, FloatFormat::Fp4E2M1).unwrap(), nib);
    }
    for (x, exp) in [
        (0.25_f32, 0.0_f32),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.75, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (5.0, 4.0),
    ] {
        let cp = cast_f32_to_bits(x, FloatFormat::Fp4E2M1).unwrap();
        assert_eq!(cast_bits_to_f32(cp, FloatFormat::Fp4E2M1).unwrap(), exp);
        let cn = cast_f32_to_bits(-x, FloatFormat::Fp4E2M1).unwrap();
        assert_eq!(cast_bits_to_f32(cn, FloatFormat::Fp4E2M1).unwrap(), -exp);
    }

    let batch_bits = float_cast_f32_slice_to_bits(
        &[1.0, -2.5, 0.5],
        FloatFormat::Fp16,
        CastPolicy::StrictFinite,
    )
    .unwrap();
    let bf_bits = float_cast_slice(
        &batch_bits,
        FloatFormat::Fp16,
        FloatFormat::Bf16,
        CastPolicy::StrictFinite,
    )
    .unwrap();
    let back = float_cast_bits_slice_to_f32(&bf_bits, FloatFormat::Bf16, CastPolicy::StrictFinite)
        .unwrap();
    assert_eq!(back, vec![1.0, -2.5, 0.5]);

    let (s_u8, q_bytes) = ds_act_quant_ue8m0(&[448.0, -224.0, 0.0, 1.0]).unwrap();
    assert_eq!(s_u8, 127);
    assert_eq!(
        ds_act_dequant_ue8m0(s_u8, &q_bytes).unwrap(),
        vec![448.0, -224.0, 0.0, 1.0]
    );
}

#[test]
fn t_q06_neg() {
    let e_ue = cast_bits_to_f32(0xFF, FloatFormat::Ue8m0).unwrap_err();
    assert_eq!(e_ue.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
    assert_eq!(e_ue.cli_exit_code(), 53);

    assert_eq!(
        cast_f32_to_bits(0.0, FloatFormat::Ue8m0)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(
        cast_f32_to_bits(f32::NAN, FloatFormat::Fp4E2M1)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(
        cast_f32_to_bits_strict(70_000.0, FloatFormat::Fp16)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(
        cast_bits_to_f32_strict(0x7F, FloatFormat::Fp8E4M3FnSat)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let e_width = cast_bits_to_f32(0x100, FloatFormat::Fp8E5M2).unwrap_err();
    assert_eq!(e_width.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(e_width.cli_exit_code(), 52);
}

#[test]
fn t_q09_pos() {
    for bits in [1_u8, 2, 3, 4, 6, 8, 9, 12, 16] {
        let max_code = (1_u32 << bits) - 1;
        let codes: Vec<u32> = (0..19).map(|i| ((i * 37 + 5) as u32) & max_code).collect();
        let packed = bits_pack_lsb0(&codes, bits).unwrap();
        assert_eq!(bits_unpack_lsb0(&packed, codes.len(), bits).unwrap(), codes);
    }

    // §5.2 exact golden vector: [6.9986, 2.5, -2.5], b=4, G=8 -> scale 00 3c + codes 27 0e 00 00.
    let sym = quantize_sym_int(&[6.9986, 2.5, -2.5], 4, 8).unwrap();
    assert_eq!(sym.scales_f16_le, vec![0x00, 0x3c]);
    assert_eq!(sym.packed_codes, vec![0x27, 0x0e, 0x00, 0x00]);
    assert_eq!(dequantize_sym_int(&sym).unwrap(), vec![7.0, 2.0, -2.0]);

    for b in [2_u8, 3, 4, 6, 8] {
        let vals: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.125).collect();
        let enc = quantize_sym_int(&vals, b, 32).unwrap();
        let dec = dequantize_sym_int(&enc).unwrap();
        assert_eq!(dec.len(), 32);
        assert!(dec.iter().all(|v| v.is_finite()));
    }

    // Exact 1-bit sign golden vector: [1.0, -3.0, 0.0, 4.0], G=128 -> scale 2.0, first byte 0x02.
    let b1 = quantize_bin1(&[1.0, -3.0, 0.0, 4.0], 128).unwrap();
    assert_eq!(b1.scales_f16_le, f32_to_f16(2.0).to_le_bytes().to_vec());
    assert_eq!(b1.packed_bits.len(), 16);
    assert_eq!(b1.packed_bits[0], 0x02);
    assert!(b1.packed_bits[1..].iter().all(|&x| x == 0));
    assert_eq!(decode_bin1(&b1).unwrap(), vec![2.0, -2.0, 2.0, 2.0]);

    let zp = quantize_affine_zp(&[-1.0, 0.0, 1.5, 3.0], 4, 8).unwrap();
    let zp_dec = decode_affine_zp(&zp).unwrap();
    for (a, b) in zp_dec.iter().zip([-1.0_f32, 0.0, 1.5, 3.0].iter()) {
        assert!((a - b).abs() < 0.25);
    }
    let reg = builtin_format_registry();
    let vr = validate_block_storage(reg.resolve("ggml.q4_0_v1").unwrap(), 36, &[2, 32]).unwrap();
    assert_eq!(
        vr,
        ValidatedBlockRange {
            num_elements: 64,
            num_blocks: 2,
            expected_bytes: 36
        }
    );
}

#[test]
fn t_q09_neg() {
    let dirty = bits_unpack_lsb0(&[0xFF], 3, 2).unwrap_err();
    assert_eq!(dirty.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(dirty.cli_exit_code(), 52);

    let bad_sym = SymIntBlockTensor {
        bits: 4,
        group_size: 8,
        num_elements: 3,
        scales_f16_le: vec![0x00, 0x3c],
        packed_codes: vec![0x08, 0x00, 0x00, 0x00],
    };
    assert_eq!(
        dequantize_sym_int(&bad_sym).unwrap_err().quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    let dirty_tail = SymIntBlockTensor {
        bits: 4,
        group_size: 8,
        num_elements: 3,
        scales_f16_le: vec![0x00, 0x3c],
        packed_codes: vec![0x27, 0x1e, 0x00, 0x00],
    };
    assert_eq!(
        dequantize_sym_int(&dirty_tail).unwrap_err().quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    let neg_zero = SymIntBlockTensor {
        bits: 4,
        group_size: 8,
        num_elements: 3,
        scales_f16_le: vec![0x00, 0x80],
        packed_codes: vec![0x00, 0x00, 0x00, 0x00],
    };
    let err_nz = dequantize_sym_int(&neg_zero).unwrap_err();
    assert_eq!(
        err_nz.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(err_nz.cli_exit_code(), 53);

    let under = quantize_sym_int(&[1e-10, 0.0, 0.0], 4, 8).unwrap_err();
    assert_eq!(
        under.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

#[test]
fn t_q10_pos() {
    let bias_in = [10.0_f32, 10.5, 11.25, 12.0];
    let ab = quantize_affine_bias(&bias_in, 4, 4).unwrap();
    let ab_dec = decode_affine_bias(&ab).unwrap();
    for (a, b) in ab_dec.iter().zip(bias_in.iter()) {
        assert!((a - b).abs() < 0.15, "affine_bias mismatch: {a} vs {b}");
    }

    let mlx_words = [0x7654_3210_u32, 0xFEDC_BA98, 0x0000_0000, 0x1111_1111];
    let mlx_dec = decode_mlx_affine_u32(&mlx_words, &[0.5], &[-0.125], 4, 32).unwrap();
    assert_eq!(mlx_dec.len(), 32);
    assert!((mlx_dec[0] - (-0.125)).abs() < 1e-6);
    assert!((mlx_dec[1] - 0.375).abs() < 1e-6);
    assert!((mlx_dec[15] - (15.0 * 0.5 - 0.125)).abs() < 1e-6);

    let vals_32: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.125).collect();
    let q40 = encode_q4_0_standard(&vals_32).unwrap();
    assert_eq!(q40.len(), 18);
    for (a, b) in decode_q4_0_standard(&q40, 32)
        .unwrap()
        .iter()
        .zip(vals_32.iter())
    {
        assert!((a - b).abs() < 0.35);
    }

    let q80 = encode_q8_0_standard(&vals_32).unwrap();
    assert_eq!(q80.len(), 34);
    for (a, b) in decode_q8_0_standard(&q80, 32)
        .unwrap()
        .iter()
        .zip(vals_32.iter())
    {
        assert!((a - b).abs() < 0.03);
    }

    let vals_256: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.07).sin() * 2.0).collect();
    let q4k = encode_q4_k_standard(&vals_256).unwrap();
    assert_eq!(q4k.len(), 144);
    for (a, b) in decode_q4_k_standard(&q4k, 256)
        .unwrap()
        .iter()
        .zip(vals_256.iter())
    {
        assert!((a - b).abs() < 0.35);
    }

    let q6k = encode_q6_k_standard(&vals_256).unwrap();
    assert_eq!(q6k.len(), 210);
    for (a, b) in decode_q6_k_standard(&q6k, 256)
        .unwrap()
        .iter()
        .zip(vals_256.iter())
    {
        assert!((a - b).abs() < 0.1);
    }
}

#[test]
fn t_q10_neg() {
    let lossy = try_float_bias_to_exact_zero_point(0.5, -0.125, 4).unwrap_err();
    assert_eq!(lossy.quant_code(), Some(QuantErrorCode::LossyNotAuthorized));
    assert_eq!(lossy.cli_exit_code(), 59);

    assert_eq!(try_float_bias_to_exact_zero_point(0.5, -1.5, 4).unwrap(), 3);

    let bad_q4k = decode_q4_k_standard(&[0_u8; 143], 256).unwrap_err();
    assert_eq!(bad_q4k.quant_code(), Some(QuantErrorCode::BlockGeometry));
}

#[test]
fn t_q51_pos() {
    let mut blk = vec![0_u8; 36];
    blk[0] = 0x38;
    blk[1] = 0x40;
    blk[2] = 0x38;
    blk[3] = 0x38;
    blk[4] = 0xD5;
    blk[12] = 0x72;
    let ggml_dec = decode_ggml_nvfp4_g64(&blk, 64).unwrap();
    assert_eq!(ggml_dec[0], 3.0);
    assert_eq!(ggml_dec[8], -3.0);
    assert_eq!(ggml_dec[16], 2.0);
    assert_eq!(ggml_dec[24], 12.0);

    let bw_in: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
    let bw_enc = encode_blackwell_nvfp4_g16(&bw_in).unwrap();
    assert_eq!(bw_enc.raw_blocks.len(), 2 * 9);
    let bw_dec = decode_blackwell_nvfp4_g16(&bw_enc).unwrap();
    for (a, b) in bw_dec.iter().zip(bw_in.iter()) {
        assert!((a - b).abs() < 0.75, "Blackwell NVFP4 mismatch: {a} vs {b}");
    }
}

#[test]
fn t_q51_neg() {
    assert_eq!(
        decode_blackwell_nvfp4_g16_raw(&[0_u8; 36], 1.0, 16)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
    assert_eq!(
        decode_ggml_nvfp4_g64(&[0_u8; 18], 32)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    let mut bad_ggml = vec![0_u8; 36];
    bad_ggml[0] = 0x7F;
    let e1 = decode_ggml_nvfp4_g64(&bad_ggml, 64).unwrap_err();
    assert_eq!(e1.quant_code(), Some(QuantErrorCode::ScaleUnderflowOrNan));
    assert_eq!(e1.cli_exit_code(), 53);

    assert_eq!(
        decode_blackwell_nvfp4_g16_raw(&[0_u8; 9], -1.0, 16)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
}

#[test]
fn t_q56_pos() {
    let mut raw = vec![0_u8; 164];
    raw[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    raw[2] = 1;
    raw[3] = 0xFF;
    raw[66] = 0x0C;
    raw[34] = 0x05;
    raw[35] = 0xFF;
    raw[74] = 0x31;
    raw[82..84].copy_from_slice(&0x4000_u16.to_le_bytes());

    let dec = decode_iq2_s_blocks(&raw, 512).unwrap();
    assert_eq!(dec.len(), 512);
    let db0 = 1.0_f32 * (0.5 + 1.0) * 0.25;
    assert!((dec[0] - (-db0 * f32::from(0x2b_u8))).abs() < 1e-6);
    assert!((dec[1] - (db0 * f32::from(0x08_u8))).abs() < 1e-6);
    assert!((dec[2] - (-db0 * f32::from(0x08_u8))).abs() < 1e-6);
    for j in 0..8 {
        assert!((dec[8 + j] - (-db0 * f32::from(0x2b_u8))).abs() < 1e-6);
    }
    let db1 = 1.0_f32 * (0.5 + 3.0) * 0.25;
    assert!((dec[16] - (db1 * f32::from(0x08_u8))).abs() < 1e-6);
    assert!((dec[256] - 2.0).abs() < 1e-6);
}

#[test]
fn t_q56_neg() {
    let bad_stride = decode_iq2_s_blocks(&[0_u8; 88], 256).unwrap_err();
    assert_eq!(bad_stride.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(bad_stride.cli_exit_code(), 52);

    let mut nan_blk = vec![0_u8; 82];
    nan_blk[0..2].copy_from_slice(&0x7E00_u16.to_le_bytes());
    let bad_d = decode_iq2_s_blocks(&nan_blk, 256).unwrap_err();
    assert_eq!(
        bad_d.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(bad_d.cli_exit_code(), 53);
}

#[test]
fn t_q66_pos() {
    assert_eq!(decode_mxfp4_pair(0xD5, 128).unwrap(), (6.0, -6.0));

    let mut packed = vec![0_u8; 2 * 32];
    packed[0] = 0xD5;
    packed[16] = 0x26;
    let scales = vec![128_u8, 126, 127, 129];
    let dec = decode_ds_mxfp4_block(&packed, &scales, 2, 64).unwrap();
    assert_eq!((dec[0], dec[1]), (6.0, -6.0));
    assert_eq!((dec[32], dec[33]), (2.0, 0.5));
    assert_ne!(dec[0], 3.0 / ue8m0_to_f32(128));

    let (groups, rank, cols) = (2_usize, 32_usize, 64_usize);
    let total_rows = groups * rank;
    let mut fp8 = vec![f32_to_fp8_e4m3(1.5); total_rows * cols];
    fp8[rank * cols + 33] = f32_to_fp8_e4m3(-2.0);
    let fp8_scales = vec![128_u8, 127, 129, 126];
    let dec_fp8 = decode_ds_fp8_32x32(&fp8, &fp8_scales, total_rows, cols).unwrap();
    assert_eq!(dec_fp8[0], 3.0);
    assert_eq!(dec_fp8[33], 1.5);
    assert_eq!(dec_fp8[rank * cols + 33], -1.0);

    let wo_a_bf16 = unpack_ds_wo_a_block_diag(&fp8, &fp8_scales, groups, rank, cols).unwrap();
    assert_eq!(wo_a_bf16.len(), groups * rank * cols);
    assert_eq!(bf16_to_f32(wo_a_bf16[0]), 3.0);
    assert_eq!(bf16_to_f32(wo_a_bf16[rank * cols + 33]), -1.0);
}

#[test]
fn t_q66_neg() {
    let err_ff = decode_mxfp4_pair(0xD5, 0xFF).unwrap_err();
    assert_eq!(
        err_ff.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(err_ff.cli_exit_code(), 53);

    assert_eq!(
        decode_ds_fp8_32x32(&[0x7F; 4], &[127], 2, 2)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    let err_odd = decode_ds_mxfp4_block(&[0_u8; 2], &[127], 1, 3).unwrap_err();
    assert_eq!(err_odd.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(err_odd.cli_exit_code(), 52);
}

#[test]
fn t_q75_codec_pos() {
    assert_eq!(ih4_butterfly_4([3.0, -1.0, 2.0, 0.0]), [4.0, 6.0, 0.0, 2.0]);
    assert_eq!(
        ih4_ortho_transform_4(ih4_ortho_transform_4([1.5, -2.5, 0.75, 4.0])),
        [1.5, -2.5, 0.75, 4.0]
    );

    let lat: Vec<[f32; 4]> = (0..4)
        .map(|idx| ih4_decode_quad_alu(idx, Ih4Rate::Bpw05, 1.0))
        .collect();
    assert_eq!(
        lat,
        vec![
            [-1.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0, 0.0],
        ]
    );

    let weights: Vec<f32> = (0..128)
        .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) / 32.0)
        .collect();
    let x: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.17).cos()).collect();
    let mut mses = Vec::new();

    for rate in Ih4Rate::ALL {
        let enc = encode_ih4_swar(&weights, rate, 128).unwrap();
        assert_eq!(enc.swar_words.len(), usize::from(rate.bits_per_4()));
        let dec = decode_ih4_swar(&enc).unwrap();
        assert_eq!(dec.len(), 128);
        let fused_dot = ih4_swar_dot_f32(&enc, &x).unwrap();
        let explicit_dot: f32 = dec.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (fused_dot - explicit_dot).abs() < 1e-4,
            "IH-4 dot mismatch at {rate:?}: fused={fused_dot} explicit={explicit_dot}"
        );
        let mse: f32 = dec
            .iter()
            .zip(weights.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / 128.0;
        mses.push(mse);
    }
    // Strictly decreasing distortion across 0.5 -> 1.0 -> 2.5 -> 4.5 bpw.
    assert!(
        mses[8] < mses[4] && mses[4] < mses[1] && mses[1] < mses[0],
        "expected monotonic MSE reduction, got {mses:?}"
    );
    assert!(mses[8] < 0.01, "4.5 bpw MSE too high: {}", mses[8]);
}

#[test]
fn t_q75_codec_neg() {
    let bad_len = encode_ih4_swar(&[1.0, 2.0, 3.0], Ih4Rate::Bpw15, 4).unwrap_err();
    assert_eq!(bad_len.quant_code(), Some(QuantErrorCode::BlockGeometry));
    assert_eq!(bad_len.cli_exit_code(), 52);

    let mut enc = encode_ih4_swar(&[1.0, -1.0, 0.5, -0.5], Ih4Rate::Bpw15, 4).unwrap();
    enc.swar_words[0] |= 0x8000_0000;
    assert_eq!(
        decode_ih4_swar(&enc).unwrap_err().quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    let mut enc2 = encode_ih4_swar(&[1.0, -1.0, 0.5, -0.5], Ih4Rate::Bpw20, 4).unwrap();
    enc2.scales_f16_le = vec![0x00, 0x80];
    let bad_s = decode_ih4_swar(&enc2).unwrap_err();
    assert_eq!(
        bad_s.quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(bad_s.cli_exit_code(), 53);

    assert_eq!(
        encode_ih4_swar(&[1e-10, 0.0, 0.0, 0.0], Ih4Rate::Bpw20, 4)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let bad_rate = Ih4Rate::from_bits_per_4(5).unwrap_err();
    assert_eq!(bad_rate.quant_code(), Some(QuantErrorCode::UnknownFormat));
    assert_eq!(bad_rate.cli_exit_code(), 50);

    let enc3 = encode_ih4_swar(&[1.0, -1.0, 0.5, -0.5], Ih4Rate::Bpw15, 4).unwrap();
    assert_eq!(
        ih4_swar_dot_f32(&enc3, &[1.0, 2.0])
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );
}
