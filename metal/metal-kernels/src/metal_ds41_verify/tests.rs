#![allow(clippy::unwrap_used, clippy::expect_used)]


use super::*;
use crate::metal_ds41_gemv::gpu_ds41_resident_gemv;
use tensvode_quant_codec::{Ih4Rate, decode_ih4_swar, encode_ih4_swar};

#[test]
fn metal_ds41_batch_gemm_nax_and_ih4_match_single_token_reference() {
    let nax = gpu_ds41_metal4_nax_active();
    eprintln!("DS41_METAL4_NAX_ACTIVE={nax}");
    let m_tokens = 6_usize;
    let rows = 96_usize;
    let cols = 256_usize;

    let x_flat: Vec<f32> = (0..m_tokens * cols)
        .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02)
        .collect();

    // 1. BF16 (`tv_ds41_v_bf16_nax_gemm` on M5 Max!) vs M=1 `gpu_ds41_resident_gemv`.
    let w_bf16: Vec<u16> = (0..rows * cols)
        .map(|i| {
            let v = (((i * 17 + 3) % 61) as f32 - 30.0) * 0.015;
            (v.to_bits() >> 16) as u16
        })
        .collect();
    let w_buf = Ds41SharedBuffer::from_u16_slice(&w_bf16).unwrap();
    let w_ref = Ds41ResidentLinearRef::Bf16 {
        data: &w_buf,
        rows,
        cols,
    };
    let batch_y = gpu_ds41_batch_gemm(w_ref, &x_flat, m_tokens, false).unwrap();
    for m in 0..m_tokens {
        let ref_y =
            gpu_ds41_resident_gemv(w_ref, &x_flat[m * cols..(m + 1) * cols], false).unwrap();
        let max_d = batch_y[m * rows..(m + 1) * rows]
            .iter()
            .zip(ref_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_d < 5e-3,
            "BF16 batch GEMM (NAX={nax}) tok={m} max_d={max_d}"
        );
    }

    // 2. FP8 32x32 (`tv_ds41_v_fp8_32x32_nax_gemm` on M5 Max!) vs M=1 `gpu_ds41_resident_gemv`.
    let w_fp8: Vec<u8> = (0..rows * cols)
        .map(|i| match (i * 13 + 5) % 8 {
            0 => 0x38, // 1.0
            1 => 0xB8, // -1.0
            2 => 0x30, // 0.5
            3 => 0xB0, // -0.5
            4 => 0x40, // 2.0
            5 => 0xC0, // -2.0
            6 => 0x28, // 0.25
            _ => 0xA8, // -0.25
        })
        .collect();
    let s_fp8: Vec<u8> = vec![125_u8; rows.div_ceil(32) * cols.div_ceil(32)];
    let wf_buf = Ds41SharedBuffer::from_bytes(&w_fp8).unwrap();
    let sf_buf = Ds41SharedBuffer::from_bytes(&s_fp8).unwrap();
    let wf_ref = Ds41ResidentLinearRef::Fp8Block32 {
        weights: &wf_buf,
        scales: &sf_buf,
        rows,
        cols,
    };
    let batch_fp8 = gpu_ds41_batch_gemm(wf_ref, &x_flat, m_tokens, true).unwrap();
    for m in 0..m_tokens {
        let ref_y =
            gpu_ds41_resident_gemv(wf_ref, &x_flat[m * cols..(m + 1) * cols], true).unwrap();
        let max_d = batch_fp8[m * rows..(m + 1) * rows]
            .iter()
            .zip(ref_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_d < 5e-3,
            "FP8 batch GEMM (NAX={nax}) tok={m} max_d={max_d}"
        );
    }

    // 3. IH-4 SWAR across key production rates (`1.0`, `1.5`, `2.0`, `4.0`, `4.5 bpw`, `G=128` & `G=64`).
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 23 + 11) % 73) as f32 - 36.0) * 0.01)
        .collect();
    for (rate, gs) in [
        (Ih4Rate::Bpw10, 128),
        (Ih4Rate::Bpw15, 128),
        (Ih4Rate::Bpw20, 64),
        (Ih4Rate::Bpw40, 64),
        (Ih4Rate::Bpw45, 64),
    ] {
        let mut all_words = Vec::new();
        let mut all_scales = Vec::new();
        let mut w_dec = vec![0.0_f32; rows * cols];
        for r in 0..rows {
            let enc = encode_ih4_swar(&w_f32[r * cols..(r + 1) * cols], rate, gs).unwrap();
            let dec = decode_ih4_swar(&enc).unwrap();
            w_dec[r * cols..(r + 1) * cols].copy_from_slice(&dec);
            all_words.extend_from_slice(&enc.swar_words);
            all_scales.extend_from_slice(&enc.scales_f16_le);
        }
        let sw_buf = Ds41SharedBuffer::from_u32_slice(&all_words).unwrap();
        let sc_buf = Ds41SharedBuffer::from_bytes(&all_scales).unwrap();
        let wi_ref = Ds41ResidentLinearRef::Ih4Swar {
            swar_words: &sw_buf,
            scales: &sc_buf,
            rows,
            cols,
            group_size: gs,
            bits_per_4: rate.bits_per_4(),
        };
        let batch_ih4 = gpu_ds41_batch_gemm(wi_ref, &x_flat, m_tokens, false).unwrap();
        let single_ih4 = gpu_ds41_batch_gemm(wi_ref, &x_flat[..cols], 1, false).unwrap();
        for m in 0..m_tokens {
            let xm = &x_flat[m * cols..(m + 1) * cols];
            let mut max_d = 0.0_f32;
            let mut max_d_1tok = 0.0_f32;
            for r in 0..rows {
                let mut ref_v = 0.0_f64;
                for c in 0..cols {
                    ref_v += f64::from(w_dec[r * cols + c]) * f64::from(xm[c]);
                }
                max_d = max_d.max((batch_ih4[m * rows + r] - ref_v as f32).abs());
                if m == 0 {
                    max_d_1tok = max_d_1tok.max((single_ih4[r] - ref_v as f32).abs());
                }
            }
            assert!(
                max_d < 5e-3,
                "IH-4 NAX batch GEMM (NAX={nax}) rate={rate:?} gs={gs} tok={m} max_d={max_d}"
            );
            if m == 0 {
                assert!(
                    max_d_1tok < 1e-3,
                    "IH-4 1tok fast GEMV rate={rate:?} gs={gs} max_d={max_d_1tok}"
                );
            }
        }
    }
}
