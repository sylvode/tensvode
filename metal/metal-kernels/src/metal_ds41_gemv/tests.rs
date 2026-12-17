#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use tensvode_core_dtype::{
    bf16_to_f32, f32_to_bf16, fp4_e2m1_to_f32, fp8_e4m3_to_f32, ue8m0_to_f32,
};

#[test]
fn metal_ds41_fp8_mxfp4_bf16_gemv_match_cpu_reference() {
    let rows = 512_usize;
    let cols = 1024_usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
        .collect();

    // 1. FP8 32x32 + UE8M0
    let fp8_pool: [u8; 8] = [0x00, 0x30, 0x38, 0x3C, 0x40, 0xB0, 0xB8, 0xBC];
    let mut w_fp8 = vec![0_u8; rows * cols];
    for (i, b) in w_fp8.iter_mut().enumerate() {
        *b = fp8_pool[(i * 7 + 1) & 7];
    }
    let s_rows = rows.div_ceil(32);
    let s_cols = cols.div_ceil(32);
    let mut s_fp8 = vec![127_u8; s_rows * s_cols];
    for (i, s) in s_fp8.iter_mut().enumerate() {
        *s = 124 + (i % 5) as u8;
    }
    let y_gpu = gpu_ds41_fp8_32x32_gemv(&w_fp8, &s_fp8, &x, rows, cols).unwrap();
    let mut max_err_fp8 = 0.0_f32;
    for r in 0..rows {
        let mut acc = 0.0_f64;
        for c in 0..cols {
            let sc = ue8m0_to_f32(s_fp8[(r / 32) * s_cols + (c / 32)]);
            acc += f64::from(fp8_e4m3_to_f32(w_fp8[r * cols + c]) * sc) * f64::from(x[c]);
        }
        max_err_fp8 = max_err_fp8.max((y_gpu[r] - acc as f32).abs());
    }
    assert!(
        max_err_fp8 < 1e-3,
        "FP8 32x32 Metal vs CPU err {max_err_fp8}"
    );

    // 2. MXFP4 I8 + UE8M0
    let packed_cols = cols / 2;
    let mut w_fp4 = vec![0_u8; rows * packed_cols];
    for (i, b) in w_fp4.iter_mut().enumerate() {
        *b = ((i * 37 + 11) & 0xFF) as u8;
    }
    let mut s_fp4 = vec![126_u8; rows * s_cols];
    for (i, s) in s_fp4.iter_mut().enumerate() {
        *s = 123 + (i % 6) as u8;
    }
    let y_fp4 = gpu_ds41_mxfp4_gemv(&w_fp4, &s_fp4, &x, rows, cols).unwrap();
    let mut max_err_fp4 = 0.0_f32;
    for r in 0..rows {
        let mut acc = 0.0_f64;
        for j in 0..packed_cols {
            let c0 = j * 2;
            let sc = ue8m0_to_f32(s_fp4[r * s_cols + (c0 / 32)]);
            let p = w_fp4[r * packed_cols + j];
            acc += f64::from(fp4_e2m1_to_f32(p & 0x0F) * sc) * f64::from(x[c0]);
            acc += f64::from(fp4_e2m1_to_f32((p >> 4) & 0x0F) * sc) * f64::from(x[c0 + 1]);
        }
        max_err_fp4 = max_err_fp4.max((y_fp4[r] - acc as f32).abs());
    }
    assert!(max_err_fp4 < 1e-3, "MXFP4 Metal vs CPU err {max_err_fp4}");

    // 3. BF16 (resident shared buffer!)
    let w_bf16: Vec<u16> = (0..rows * cols)
        .map(|i| f32_to_bf16((((i * 13 + 5) % 23) as f32 - 11.0) * 0.04))
        .collect();
    let sb_bf16 = Ds41SharedBuffer::from_u16_slice(&w_bf16).unwrap();
    assert!(sb_bf16.is_metal_backed());
    let y_bf16 = gpu_ds41_resident_gemv(
        Ds41ResidentLinearRef::Bf16 {
            data: &sb_bf16,
            rows,
            cols,
        },
        &x,
        false,
    )
    .unwrap();
    let mut max_err_bf16 = 0.0_f32;
    for r in 0..rows {
        let mut acc = 0.0_f64;
        for c in 0..cols {
            acc += f64::from(bf16_to_f32(w_bf16[r * cols + c])) * f64::from(x[c]);
        }
        max_err_bf16 = max_err_bf16.max((y_bf16[r] - acc as f32).abs());
    }
    assert!(
        max_err_bf16 < 1e-3,
        "BF16 resident Metal vs CPU err {max_err_bf16}"
    );
}

#[test]
fn metal_ds41_indexer_fp4_matches_cpu_reference() {
    let avail_k = 1024_usize;
    let q_comp_len = 900_usize;
    let n_ih = 32_usize;
    let ihd = 128_usize;
    let mut kp_vec = vec![0_u8; avail_k * (ihd / 2)];
    let mut ks_vec = vec![125_u8; avail_k * (ihd / 32)];
    for (i, b) in kp_vec.iter_mut().enumerate() {
        *b = ((i * 53 + 7) & 0xFF) as u8;
    }
    for (i, s) in ks_vec.iter_mut().enumerate() {
        *s = 124 + (i % 5) as u8;
    }
    let kp = Ds41SharedBuffer::from_bytes(&kp_vec).unwrap();
    let ks = Ds41SharedBuffer::from_bytes(&ks_vec).unwrap();
    let q: Vec<f32> = (0..n_ih * ihd)
        .map(|i| (((i * 19 + 1) % 23) as f32 - 11.0) * 0.03)
        .collect();
    let w_proj: Vec<f32> = (0..n_ih).map(|h| 0.02 * (h as f32 + 1.0)).collect();

    let gpu = gpu_ds41_indexer_score_fp4(&kp, &ks, &q, &w_proj, avail_k, q_comp_len, n_ih, ihd)
        .unwrap();
    let mut max_err = 0.0_f32;
    for j in 0..avail_k {
        if j >= q_comp_len {
            assert!(gpu[j].is_infinite() && gpu[j].is_sign_negative());
            continue;
        }
        let mut sum = 0.0_f32;
        for h in 0..n_ih {
            let mut dot = 0.0_f32;
            for d in 0..ihd {
                let sc = ue8m0_to_f32(ks_vec[j * (ihd / 32) + d / 32]);
                let pb = kp_vec[j * (ihd / 2) + d / 2];
                let nib = if d % 2 == 0 {
                    pb & 0x0F
                } else {
                    (pb >> 4) & 0x0F
                };
                let kv = bf16_to_f32(f32_to_bf16(fp4_e2m1_to_f32(nib) * sc));
                dot += q[h * ihd + d] * kv;
            }
            sum += dot.max(0.0) * w_proj[h];
        }
        max_err = max_err.max((gpu[j] - sum).abs());
    }
    assert!(max_err < 1e-3, "Indexer FP4 GPU vs CPU err {max_err}");
}

#[test]
fn metal_ds41_1m_context_indexer_524k_slots_live_gpu_speed() {
    // 524,288 compressed slots = full 1,048,576 (1M) token context at ratio=2 (35.6 MB packed!).
    let avail_k = 524_288_usize;
    let n_ih = 32_usize;
    let ihd = 128_usize;
    let kp = Ds41SharedBuffer::alloc_zeroed(avail_k * (ihd / 2)).unwrap();
    let ks = Ds41SharedBuffer::from_bytes(&vec![127_u8; avail_k * (ihd / 32)]).unwrap();
    let q = vec![0.125_f32; n_ih * ihd];
    let w_proj = vec![0.05_f32; n_ih];
    // Warmup
    let _ =
        gpu_ds41_indexer_score_fp4(&kp, &ks, &q, &w_proj, avail_k, avail_k, n_ih, ihd).unwrap();
    let t0 = std::time::Instant::now();
    let scores =
        gpu_ds41_indexer_score_fp4(&kp, &ks, &q, &w_proj, avail_k, avail_k, n_ih, ihd).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(scores.len(), avail_k);
    assert!(scores[0].is_finite());
    assert!(
        ms < 50.0,
        "1M-context GPU indexer scan took {ms:.2} ms (expected < 50 ms on Apple Silicon)"
    );
    eprintln!(
        "METAL_1M_INDEXER_524K: packed_bytes={} score_ms={:.2}",
        kp.len() + ks.len(),
        ms
    );
}

#[test]
fn metal_ds41_ih4_swar_all_rates_match_cpu_codec() {
    use tensvode_quant_codec::{Ih4Rate, decode_ih4_swar, encode_ih4_swar};

    let rows = 128_usize;
    let cols = 512_usize;
    let group_size = 32_usize;
    let x: Vec<f32> = (0..cols)
        .map(|i| (((i * 23 + 7) % 31) as f32 - 15.0) * 0.04)
        .collect();
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 19 + 11) % 37) as f32 - 18.0) * 0.03)
        .collect();

    for rate in [
        Ih4Rate::Bpw05,
        Ih4Rate::Bpw10,
        Ih4Rate::Bpw15,
        Ih4Rate::Bpw20,
        Ih4Rate::Bpw25,
        Ih4Rate::Bpw30,
        Ih4Rate::Bpw40,
        Ih4Rate::Bpw45,
    ] {
        let mut all_words = Vec::new();
        let mut all_scales = Vec::new();
        let mut ref_y = vec![0.0_f32; rows];
        for r in 0..rows {
            let enc =
                encode_ih4_swar(&w_f32[r * cols..(r + 1) * cols], rate, group_size).unwrap();
            let dec = decode_ih4_swar(&enc).unwrap();
            let mut acc = 0.0_f64;
            for c in 0..cols {
                acc += f64::from(dec[c]) * f64::from(x[c]);
            }
            ref_y[r] = acc as f32;
            all_words.extend_from_slice(&enc.swar_words);
            all_scales.extend_from_slice(&enc.scales_f16_le);
        }
        let sb_w = Ds41SharedBuffer::from_u32_slice(&all_words).unwrap();
        let sb_s = Ds41SharedBuffer::from_bytes(&all_scales).unwrap();
        let gpu_y = gpu_ds41_resident_gemv(
            Ds41ResidentLinearRef::Ih4Swar {
                swar_words: &sb_w,
                scales: &sb_s,
                rows,
                cols,
                group_size,
                bits_per_4: rate.bits_per_4(),
            },
            &x,
            false,
        )
        .unwrap();
        let max_err = gpu_y
            .iter()
            .zip(ref_y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-3,
            "IH-4 SWAR rate={rate:?} (b4={}) Metal vs CPU err {max_err}",
            rate.bits_per_4()
        );
    }
}
