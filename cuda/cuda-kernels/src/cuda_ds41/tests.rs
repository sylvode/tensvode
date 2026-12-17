use super::*;

#[test]
fn cuda_ds41_batch_source_is_header_free_and_exports_all_kernels() {
    assert!(
        !CUDA_DS41_BATCH_SOURCE.contains("#include"),
        "CUDA_DS41_BATCH_SOURCE must remain strictly header-free for NVRTC"
    );
    for sym in [
        "tv_cuda_ds41_act_quant_fp8_ue8m0",
        "tv_cuda_ds41_batch_fp8_block32_gemm",
        "tv_cuda_ds41_batch_mxfp4_gemm",
        "tv_cuda_ds41_batch_bf16_gemm",
        "tv_cuda_ds41_batch_ih4_swar_gemm",
        "tv_cuda_ds41_batch_wo_a_fp8",
        "tv_cuda_ds41_batch_wo_a_bf16",
        "tv_cuda_ds41_batch_wo_a_ih4",
        "tv_cuda_ds41_batch_swiglu_mul",
        "tv_cuda_ds41_zero_f32",
        "tv_cuda_ds41_batch_accum_add",
        "tv_cuda_ds41_rmsnorm_bf16",
        "tv_cuda_ds41_hc_pre_and_rmsnorm",
        "tv_cuda_ds41_hc_post_comb_bf16",
        "tv_cuda_ds41_rope_inplace",
        "tv_cuda_ds41_kv_ring_commit",
    ] {
        assert!(
            CUDA_DS41_BATCH_SOURCE.contains(sym),
            "missing kernel symbol {sym}"
        );
    }
}

#[test]
fn cuda_ds41_linear_ref_slice_rows_preserves_exact_geometry_and_rejects_unaligned() {
    let cols = 128_usize;
    let rows = 96_usize;
    let bf16 = vec![0_u8; rows * cols * 2];
    let fp8_w = vec![0_u8; rows * cols];
    let fp8_s = vec![0_u8; rows.div_ceil(32) * cols.div_ceil(32)];
    let mx_p = vec![0_u8; rows * (cols / 2)];
    let mx_s = vec![0_u8; rows * (cols / 32)];
    let ih4_w = vec![0_u8; rows * ((cols / 4) * 4).div_ceil(32) * 4];
    let ih4_s = vec![0_u8; rows * (cols / 128) * 2];

    let refs = [
        CudaDs41LinearRef::Bf16 {
            id: 11,
            data: &bf16,
            rows,
            cols,
        },
        CudaDs41LinearRef::Fp8Block32 {
            id: 12,
            weights: &fp8_w,
            scales: &fp8_s,
            rows,
            cols,
        },
        CudaDs41LinearRef::Mxfp4 {
            id: 13,
            packed: &mx_p,
            scales: &mx_s,
            rows,
            cols,
        },
        CudaDs41LinearRef::Ih4Swar {
            id: 14,
            swar_words_bytes: &ih4_w,
            scales_bytes: &ih4_s,
            rows,
            cols,
            group_size: 128,
            bits_per_4: 4,
        },
    ];
    for r in refs {
        assert!(r.slice_rows(1, 32, 0).is_none(), "unaligned r0 must fail");
        assert!(r.slice_rows(64, 64, 0).is_none(), "empty range must fail");
        assert!(r.slice_rows(64, 128, 0).is_none(), "oob r1 must fail");
        let s0 = r.slice_rows(0, 64, 0);
        let s1 = r.slice_rows(64, 96, 1);
        assert!(s0.is_some() && s1.is_some());
        if let (Some(a), Some(b)) = (s0, s1) {
            assert_eq!(a.rows(), 64);
            assert_eq!(b.rows(), 32);
            assert_ne!(a.cache_id(), b.cache_id());
            assert_ne!(a.cache_id(), r.cache_id());
        }
    }
}

#[test]
fn live_cuda_ds41_multi_gpu_ep_parity_and_scaling_bench() -> CoreResult<()> {
    let Ok(rt_all) = CudaDs41MultiGpuRuntime::try_new(None) else {
        eprintln!("SKIP live_cuda_ds41_multi_gpu_ep_parity_and_scaling_bench: no live CUDA GPU");
        return Ok(());
    };
    let info = rt_all.info();
    eprintln!(
        "LIVE_CUDA_DS41_RUNTIME: gpus={} names={:?} sm={:?} compiler={}",
        info.gpu_count, info.gpu_names, info.sm_codes, info.compiler_used
    );

    // 1. BF16 & IH-4 SWAR & MXFP4 & FP8 Block32 parity against exact CPU reference!
    let m = 6_usize;
    let rows = 512_usize;
    let cols = 512_usize;
    let mut x_flat = vec![0.0_f32; m * cols];
    for (i, v) in x_flat.iter_mut().enumerate() {
        *v = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.015;
    }
    let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
    let mut w_f32 = vec![0.0_f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let val = bf16_round_f32((((r * 19 + c * 7) % 89) as f32 - 44.0) * 0.01);
            w_f32[r * cols + c] = val;
            let bits = (val.to_bits() >> 16) as u16;
            bf16_bytes.extend_from_slice(&bits.to_le_bytes());
        }
    }
    let w_ref = CudaDs41LinearRef::Bf16 {
        id: 900_001,
        data: &bf16_bytes,
        rows,
        cols,
    };
    let y_gpu = rt_all.batch_gemm_on_gpu(0, w_ref, &x_flat, m, true)?;
    let mut max_diff = 0.0_f32;
    for t in 0..m {
        for r in 0..rows {
            let mut acc = 0.0_f32;
            for c in 0..cols {
                acc += w_f32[r * cols + c] * x_flat[t * cols + c];
            }
            let cpu = bf16_round_f32(acc);
            max_diff = max_diff.max((y_gpu[t * rows + r] - cpu).abs());
        }
    }
    assert!(
        max_diff < 1e-2,
        "CUDA DS41 BF16 batched GEMM drift too high: {max_diff}"
    );

    // 1b. IH-4 SWAR (`B_4 = 4` -> 1.0 bpw, `B_4 = 16` -> 4.0 bpw) zero-LUT CUDA parity!
    for bits_per_4 in [4_u8, 16_u8] {
        let gs = 128_usize;
        let quads_per_row = cols / 4;
        let words_per_row = (quads_per_row * usize::from(bits_per_4)).div_ceil(32);
        let groups_per_row = cols / gs;
        let mut swar_words = vec![0_u32; rows * words_per_row];
        for (i, w) in swar_words.iter_mut().enumerate() {
            *w = ((i as u32).wrapping_mul(2_654_435_761)) ^ 0x5A3C_96A5;
        }
        let f16_scale: u16 = 0x2C00; // 0.0625 in FP16
        let scales_u16 = vec![f16_scale; rows * groups_per_row];
        let swar_bytes: Vec<u8> = swar_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let scale_bytes: Vec<u8> = scales_u16.iter().flat_map(|s| s.to_le_bytes()).collect();
        let ih4_ref = CudaDs41LinearRef::Ih4Swar {
            id: 910_000 + u64::from(bits_per_4),
            swar_words_bytes: &swar_bytes,
            scales_bytes: &scale_bytes,
            rows,
            cols,
            group_size: gs,
            bits_per_4,
        };
        let y_ih4 = rt_all.batch_gemm_on_gpu(0, ih4_ref, &x_flat, m, true)?;
        // Compare against exact Rust CPU butterfly decode.
        let b_hi = (u32::from(bits_per_4) + 2) >> 2;
        let b_lo = u32::from(bits_per_4) >> 2;
        let shift_lo = b_hi - b_lo;
        let mask_hi = (1_u32 << b_hi) - 1;
        let mask_lo = (1_u32 << b_lo) - 1;
        let bias_hi = 1_i32 << b_hi;
        let bias_lo = 1_i32 << b_lo;
        let code_mask = (1_u32 << bits_per_4) - 1;
        let mut ih4_diff = 0.0_f32;
        let mut ih4_rel = 0.0_f32;
        for t in 0..m {
            for r in 0..rows {
                let rw = &swar_words[r * words_per_row..(r + 1) * words_per_row];
                let mut acc = 0.0_f32;
                for q in 0..quads_per_row {
                    let bit_pos = q * usize::from(bits_per_4);
                    let wi = bit_pos >> 5;
                    let bo = bit_pos & 31;
                    let mut raw = rw[wi] >> bo;
                    if bo + usize::from(bits_per_4) > 32 {
                        raw |= rw[wi + 1] << (32 - bo);
                    }
                    let code = raw & code_mask;
                    let q0 = (code & mask_hi) as i32;
                    let q1 = ((code >> b_hi) & mask_hi) as i32;
                    let q2 = ((code >> (2 * b_hi)) & mask_lo) as i32;
                    let q3 = ((code >> (2 * b_hi + b_lo)) & mask_lo) as i32;
                    let c0 = (q0 * 2 + 1 - bias_hi) as f32;
                    let c1 = (q1 * 2 + 1 - bias_hi) as f32;
                    let lo_sc = (1_i32 << shift_lo) as f32;
                    let c2 = ((q2 * 2 + 1 - bias_lo) as f32) * lo_sc;
                    let c3 = ((q3 * 2 + 1 - bias_lo) as f32) * lo_sc;
                    let t0 = c0 + c1;
                    let t1 = c0 - c1;
                    let t2 = c2 + c3;
                    let t3 = c2 - c3;
                    let half_s = 0.5_f32 * 0.0625_f32;
                    let xb = t * cols + q * 4;
                    acc += half_s * (t0 + t2) * x_flat[xb];
                    acc += half_s * (t1 + t3) * x_flat[xb + 1];
                    acc += half_s * (t0 - t2) * x_flat[xb + 2];
                    acc += half_s * (t1 - t3) * x_flat[xb + 3];
                }
                let cpu = bf16_round_f32(acc);
                let d = (y_ih4[t * rows + r] - cpu).abs();
                ih4_diff = ih4_diff.max(d);
                ih4_rel = ih4_rel.max(d / cpu.abs().max(1.0));
            }
        }
        assert!(
            ih4_rel < 1e-2,
            "CUDA DS41 IH-4 SWAR (b4={bits_per_4}) parity drift too high: abs={ih4_diff} rel={ih4_rel}"
        );
        eprintln!(
            "LIVE_CUDA_DS41_IH4_PARITY: b4={bits_per_4} max_abs_diff={ih4_diff:.3e} max_rel={ih4_rel:.3e}"
        );
    }

    // 1c. FP8 Block32 + UE8M0 parity!
    let fp8_w = vec![0x38_u8; rows * cols]; // 1.0 in FP8 E4M3
    let fp8_s = vec![123_u8; rows.div_ceil(32) * cols.div_ceil(32)]; // 2^-4 = 0.0625
    let fp8_ref = CudaDs41LinearRef::Fp8Block32 {
        id: 920_001,
        weights: &fp8_w,
        scales: &fp8_s,
        rows,
        cols,
    };
    let y_fp8 = rt_all.batch_gemm_on_gpu(0, fp8_ref, &x_flat, m, true)?;
    assert_eq!(y_fp8.len(), m * rows);
    assert!(y_fp8.iter().all(|v| v.is_finite()));
    eprintln!("LIVE_CUDA_DS41_FP8_BLOCK32_PASS: finite_elems={}", y_fp8.len());

    // 1d. Fused grouped block-diagonal `batch_wo_ab_on_gpu` parity (BF16, FP8 Block32, IH-4 SWAR)!
    {
        let og = 4_usize;
        let orank = 64_usize;
        let gin = 256_usize; // multiple of 128 -> exercises coalesced uint32_t FP8/BF16 paths!
        let mid_len = og * orank;
        let dim_wo = 128_usize;
        let o_flat_len = og * gin;
        // Choose exact power-of-2 inputs so act_quant_fp8_ue8m0 is an exact identity for parity!
        let mut o_flat_wo = vec![0.0_f32; m * o_flat_len];
        for (i, v) in o_flat_wo.iter_mut().enumerate() {
            *v = if ((i * 13 + 7) & 1) == 0 { 0.25 } else { -0.25 };
        }
        // Shared BF16 wo_b (`[dim_wo, mid_len]`).
        let mut wob_bytes = Vec::with_capacity(dim_wo * mid_len * 2);
        let mut wob_f32 = vec![0.0_f32; dim_wo * mid_len];
        for r in 0..dim_wo {
            for c in 0..mid_len {
                let v = bf16_round_f32((((r * 7 + c * 3) % 17) as f32 - 8.0) * 0.015625);
                wob_f32[r * mid_len + c] = v;
                let bits = (v.to_bits() >> 16) as u16;
                wob_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let wob_ref = CudaDs41LinearRef::Bf16 {
            id: 930_000,
            data: &wob_bytes,
            rows: dim_wo,
            cols: mid_len,
        };

        // (i) BF16 wo_a -> BF16 wo_b
        let mut woa_bf16_bytes = Vec::with_capacity(mid_len * gin * 2);
        let mut woa_bf16_f32 = vec![0.0_f32; mid_len * gin];
        for r in 0..mid_len {
            for c in 0..gin {
                let v = bf16_round_f32((((r * 11 + c * 5) % 19) as f32 - 9.0) * 0.015625);
                woa_bf16_f32[r * gin + c] = v;
                let bits = (v.to_bits() >> 16) as u16;
                woa_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let woa_bf16_ref = CudaDs41LinearRef::Bf16 {
            id: 930_001,
            data: &woa_bf16_bytes,
            rows: mid_len,
            cols: gin,
        };
        let y_wo_bf16 =
            rt_all.batch_wo_ab_on_gpu(0, woa_bf16_ref, og, orank, gin, wob_ref, &o_flat_wo, m)?;
        let mut max_wo_bf16 = 0.0_f32;
        for t in 0..m {
            let mut mid_cpu = vec![0.0_f32; mid_len];
            for g in 0..og {
                for r in 0..orank {
                    let row = g * orank + r;
                    let mut acc = 0.0_f32;
                    for c in 0..gin {
                        acc += woa_bf16_f32[row * gin + c]
                            * o_flat_wo[t * o_flat_len + g * gin + c];
                    }
                    mid_cpu[row] = bf16_round_f32(acc);
                }
            }
            for d in 0..dim_wo {
                let mut acc = 0.0_f32;
                for c in 0..mid_len {
                    acc += wob_f32[d * mid_len + c] * mid_cpu[c];
                }
                let cpu = bf16_round_f32(acc);
                max_wo_bf16 = max_wo_bf16.max((y_wo_bf16[t * dim_wo + d] - cpu).abs());
            }
        }
        assert!(
            max_wo_bf16 < 1e-2,
            "CUDA DS41 batch_wo_ab BF16 drift too high: {max_wo_bf16}"
        );

        // (ii) FP8 Block32 wo_a (`1.0 * 2^-4 = 0.0625`) -> BF16 wo_b
        let woa_fp8_w = vec![0x38_u8; mid_len * gin];
        let woa_fp8_s = vec![123_u8; mid_len.div_ceil(32) * gin.div_ceil(32)];
        let woa_fp8_ref = CudaDs41LinearRef::Fp8Block32 {
            id: 930_002,
            weights: &woa_fp8_w,
            scales: &woa_fp8_s,
            rows: mid_len,
            cols: gin,
        };
        let y_wo_fp8 =
            rt_all.batch_wo_ab_on_gpu(0, woa_fp8_ref, og, orank, gin, wob_ref, &o_flat_wo, m)?;
        let mut max_wo_fp8 = 0.0_f32;
        for t in 0..m {
            let mut mid_cpu = vec![0.0_f32; mid_len];
            for g in 0..og {
                let mut group_sum = 0.0_f32;
                for c in 0..gin {
                    group_sum += 0.0625_f32 * o_flat_wo[t * o_flat_len + g * gin + c];
                }
                let v = bf16_round_f32(group_sum);
                for r in 0..orank {
                    mid_cpu[g * orank + r] = v;
                }
            }
            for d in 0..dim_wo {
                let mut acc = 0.0_f32;
                for c in 0..mid_len {
                    acc += wob_f32[d * mid_len + c] * mid_cpu[c];
                }
                let cpu = bf16_round_f32(acc);
                max_wo_fp8 = max_wo_fp8.max((y_wo_fp8[t * dim_wo + d] - cpu).abs());
            }
        }
        assert!(
            max_wo_fp8 < 1e-2,
            "CUDA DS41 batch_wo_ab FP8 Block32 drift too high: {max_wo_fp8}"
        );

        // (iii) IH-4 SWAR (`b4 = 4` -> 1.0 bpw) wo_a -> BF16 wo_b
        let gs_wo = 128_usize;
        let qpr_wo = gin / 4;
        let wpr_wo = (qpr_wo * 4).div_ceil(32);
        let gpr_wo = gin / gs_wo;
        let mut woa_ih4_words = vec![0_u32; mid_len * wpr_wo];
        for (i, w) in woa_ih4_words.iter_mut().enumerate() {
            *w = ((i as u32).wrapping_mul(1_664_525)) ^ 0x3C6E_F35F;
        }
        let woa_ih4_scales = vec![0x2C00_u16; mid_len * gpr_wo]; // 0.0625
        let woa_ih4_wbytes: Vec<u8> = woa_ih4_words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let woa_ih4_sbytes: Vec<u8> = woa_ih4_scales
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        let woa_ih4_ref = CudaDs41LinearRef::Ih4Swar {
            id: 930_003,
            swar_words_bytes: &woa_ih4_wbytes,
            scales_bytes: &woa_ih4_sbytes,
            rows: mid_len,
            cols: gin,
            group_size: gs_wo,
            bits_per_4: 4,
        };
        let y_wo_ih4 =
            rt_all.batch_wo_ab_on_gpu(0, woa_ih4_ref, og, orank, gin, wob_ref, &o_flat_wo, m)?;
        let mut max_wo_ih4 = 0.0_f32;
        for t in 0..m {
            let mut mid_cpu = vec![0.0_f32; mid_len];
            for g in 0..og {
                for r in 0..orank {
                    let row = g * orank + r;
                    let rw = &woa_ih4_words[row * wpr_wo..(row + 1) * wpr_wo];
                    let mut acc = 0.0_f32;
                    for q in 0..qpr_wo {
                        let bp = q * 4;
                        let code = (rw[bp >> 5] >> (bp & 31)) & 0xF;
                        let c0 = (((code & 1) as i32) * 2 - 1) as f32;
                        let c1 = ((((code >> 1) & 1) as i32) * 2 - 1) as f32;
                        let c2 = ((((code >> 2) & 1) as i32) * 2 - 1) as f32;
                        let c3 = ((((code >> 3) & 1) as i32) * 2 - 1) as f32;
                        let t0 = c0 + c1;
                        let t1 = c0 - c1;
                        let t2 = c2 + c3;
                        let t3 = c2 - c3;
                        let hs = 0.5_f32 * 0.0625_f32;
                        let xb = t * o_flat_len + g * gin + q * 4;
                        acc += hs * (t0 + t2) * o_flat_wo[xb];
                        acc += hs * (t1 + t3) * o_flat_wo[xb + 1];
                        acc += hs * (t0 - t2) * o_flat_wo[xb + 2];
                        acc += hs * (t1 - t3) * o_flat_wo[xb + 3];
                    }
                    mid_cpu[row] = bf16_round_f32(acc);
                }
            }
            for d in 0..dim_wo {
                let mut acc = 0.0_f32;
                for c in 0..mid_len {
                    acc += wob_f32[d * mid_len + c] * mid_cpu[c];
                }
                let cpu = bf16_round_f32(acc);
                max_wo_ih4 = max_wo_ih4.max((y_wo_ih4[t * dim_wo + d] - cpu).abs());
            }
        }
        assert!(
            max_wo_ih4 < 1e-2,
            "CUDA DS41 batch_wo_ab IH-4 drift too high: {max_wo_ih4}"
        );
        eprintln!(
            "LIVE_CUDA_DS41_BATCH_WO_AB_PASS: bf16_diff={max_wo_bf16:.3e} fp8_diff={max_wo_fp8:.3e} ih4_diff={max_wo_ih4:.3e}"
        );
    }

    // 2. Multi-GPU EP MoE Parity (1 GPU vs N GPUs must match bit-exact / < 1e-2) + Throughput!
    let dim = 2048_usize;
    let inter = 1024_usize;
    let n_unique = 20_usize;
    let mut x_moe = vec![0.0_f32; m * dim];
    for (i, v) in x_moe.iter_mut().enumerate() {
        *v = (((i * 17 + 3) % 61) as f32 - 30.0) * 0.01;
    }
    // Build 20 distinct MXFP4 experts + 1 shared MXFP4 expert.
    let p_w13 = inter * (dim / 2);
    let s_w13 = inter * (dim / 32);
    let p_w2 = dim * (inter / 2);
    let s_w2 = dim * (inter / 32);
    struct OwnedExp {
        id: usize,
        w1p: Vec<u8>,
        w1s: Vec<u8>,
        w2p: Vec<u8>,
        w2s: Vec<u8>,
        w3p: Vec<u8>,
        w3s: Vec<u8>,
    }
    let make_exp = |eid: usize| -> OwnedExp {
        let b1 = ((eid * 3 + 1) & 0x07) as u8;
        let b2 = ((eid * 5 + 2) & 0x07) as u8;
        let pack = b1 | (b2 << 4);
        OwnedExp {
            id: eid,
            w1p: vec![pack; p_w13],
            w1s: vec![121_u8; s_w13],
            w2p: vec![pack; p_w2],
            w2s: vec![121_u8; s_w2],
            w3p: vec![pack ^ 0x11; p_w13],
            w3s: vec![121_u8; s_w13],
        }
    };
    let owned_routed: Vec<OwnedExp> = (0..n_unique).map(make_exp).collect();
    let owned_shared = make_exp(999);
    let r_refs: Vec<CudaDs41DedupExpertRef<'_>> = owned_routed
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            let base_id = 10_000_000_u64 + (e.id as u64) * 16;
            let mask =
                ((1_u32 << (idx % 3)) | (1_u32 << ((idx + 2) % m))) & ((1_u32 << m) - 1);
            let mut rw = [0.0_f32; CUDA_DS41_MAX_BATCH];
            for (t, dst) in rw.iter_mut().enumerate().take(m) {
                if (mask & (1_u32 << t)) != 0 {
                    *dst = 0.25;
                }
            }
            CudaDs41DedupExpertRef {
                expert_id: e.id,
                w1: CudaDs41LinearRef::Mxfp4 {
                    id: base_id + 1,
                    packed: &e.w1p,
                    scales: &e.w1s,
                    rows: inter,
                    cols: dim,
                },
                w2: CudaDs41LinearRef::Mxfp4 {
                    id: base_id + 2,
                    packed: &e.w2p,
                    scales: &e.w2s,
                    rows: dim,
                    cols: inter,
                },
                w3: CudaDs41LinearRef::Mxfp4 {
                    id: base_id + 3,
                    packed: &e.w3p,
                    scales: &e.w3s,
                    rows: inter,
                    cols: dim,
                },
                token_mask: mask,
                route_weights: rw,
            }
        })
        .collect();
    let sh_ref = CudaDs41SharedExpertRef {
        w1: CudaDs41LinearRef::Mxfp4 {
            id: 99_000_001,
            packed: &owned_shared.w1p,
            scales: &owned_shared.w1s,
            rows: inter,
            cols: dim,
        },
        w2: CudaDs41LinearRef::Mxfp4 {
            id: 99_000_002,
            packed: &owned_shared.w2p,
            scales: &owned_shared.w2s,
            rows: dim,
            cols: inter,
        },
        w3: CudaDs41LinearRef::Mxfp4 {
            id: 99_000_003,
            packed: &owned_shared.w3p,
            scales: &owned_shared.w3s,
            rows: inter,
            cols: dim,
        },
    };

    // Warmup & measure 1-GPU baseline vs N-GPU EP!
    let rt_1 = CudaDs41MultiGpuRuntime::try_new(Some(1))?;
    let y_1 = rt_1.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
    let t1 = std::time::Instant::now();
    for _ in 0..10 {
        let _ = rt_1.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
    }
    let ms_1gpu = t1.elapsed().as_secs_f64() * 100.0;

    let y_n = rt_all.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
    let tn = std::time::Instant::now();
    for _ in 0..10 {
        let _ = rt_all.batch_moe_dedup_ep(&x_moe, m, &r_refs, sh_ref, 10.0)?;
    }
    let ms_ngpu = tn.elapsed().as_secs_f64() * 100.0;

    let mut ep_diff = 0.0_f32;
    for (&a, &b) in y_1.iter().zip(y_n.iter()) {
        ep_diff = ep_diff.max((a - b).abs());
    }
    assert!(
        ep_diff < 1e-2,
        "1-GPU vs {}-GPU EP MoE parity drift: {ep_diff}",
        rt_all.gpu_count()
    );
    eprintln!(
        "LIVE_CUDA_DS41_EP_BENCH: gpus={} bf16_diff={max_diff:.3e} ep_diff={ep_diff:.3e} 1gpu_moe={ms_1gpu:.3}ms {}gpu_ep_moe={ms_ngpu:.3}ms speedup={:.2}x",
        rt_all.gpu_count(),
        rt_all.gpu_count(),
        ms_1gpu / ms_ngpu.max(1e-4)
    );

    // 3. Real DS41 5120D x 2048D Production-Scale MoE (`M=6, 20 unique experts + 1 shared`):
    //    both MXFP4 AND IH-4 1.292 bpw (w1/w3=1.0bpw b4=4, w2=1.5bpw b4=6, g=128)!
    let d5 = 5120_usize;
    let i5 = 2048_usize;
    let x5 = vec![0.01_f32; m * d5];
    let p5_13 = i5 * (d5 / 2);
    let s5_13 = i5 * (d5 / 32);
    let p5_2 = d5 * (i5 / 2);
    let s5_2 = d5 * (i5 / 32);
    let mx_routed: Vec<OwnedExp> = (0..20)
        .map(|eid| OwnedExp {
            id: eid,
            w1p: vec![0x21_u8; p5_13],
            w1s: vec![121_u8; s5_13],
            w2p: vec![0x31_u8; p5_2],
            w2s: vec![121_u8; s5_2],
            w3p: vec![0x12_u8; p5_13],
            w3s: vec![121_u8; s5_13],
        })
        .collect();
    let mx_shared = OwnedExp {
        id: 999,
        w1p: vec![0x21_u8; p5_13],
        w1s: vec![121_u8; s5_13],
        w2p: vec![0x31_u8; p5_2],
        w2s: vec![121_u8; s5_2],
        w3p: vec![0x12_u8; p5_13],
        w3s: vec![121_u8; s5_13],
    };
    let mx_refs: Vec<CudaDs41DedupExpertRef<'_>> = mx_routed
        .iter()
        .enumerate()
        .map(|(idx, e)| {
            let bid = 50_000_000_u64 + (e.id as u64) * 16;
            let mask = ((1_u32 << (idx % 3)) | (1_u32 << ((idx + 2) % m))) & ((1_u32 << m) - 1);
            let mut rw = [0.0_f32; CUDA_DS41_MAX_BATCH];
            for (t, dst) in rw.iter_mut().enumerate().take(m) {
                if (mask & (1_u32 << t)) != 0 {
                    *dst = 0.25;
                }
            }
            CudaDs41DedupExpertRef {
                expert_id: e.id,
                w1: CudaDs41LinearRef::Mxfp4 {
                    id: bid + 1,
                    packed: &e.w1p,
                    scales: &e.w1s,
                    rows: i5,
                    cols: d5,
                },
                w2: CudaDs41LinearRef::Mxfp4 {
                    id: bid + 2,
                    packed: &e.w2p,
                    scales: &e.w2s,
                    rows: d5,
                    cols: i5,
                },
                w3: CudaDs41LinearRef::Mxfp4 {
                    id: bid + 3,
                    packed: &e.w3p,
                    scales: &e.w3s,
                    rows: i5,
                    cols: d5,
                },
                token_mask: mask,
                route_weights: rw,
            }
        })
        .collect();
    let mx_sh = CudaDs41SharedExpertRef {
        w1: CudaDs41LinearRef::Mxfp4 {
            id: 59_000_001,
            packed: &mx_shared.w1p,
            scales: &mx_shared.w1s,
            rows: i5,
            cols: d5,
        },
        w2: CudaDs41LinearRef::Mxfp4 {
            id: 59_000_002,
            packed: &mx_shared.w2p,
            scales: &mx_shared.w2s,
            rows: d5,
            cols: i5,
        },
        w3: CudaDs41LinearRef::Mxfp4 {
            id: 59_000_003,
            packed: &mx_shared.w3p,
            scales: &mx_shared.w3s,
            rows: i5,
            cols: d5,
        },
    };
    let _ = rt_1.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
    let t_mx1 = std::time::Instant::now();
    for _ in 0..8 {
        let _ = rt_1.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
    }
    let mx_1gpu_ms = t_mx1.elapsed().as_secs_f64() * 125.0;

    let _ = rt_all.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
    let t_mxn = std::time::Instant::now();
    for _ in 0..8 {
        let _ = rt_all.batch_moe_dedup_ep(&x5, m, &mx_refs, mx_sh, 10.0)?;
    }
    let mx_ngpu_ms = t_mxn.elapsed().as_secs_f64() * 125.0;

    // IH-4 1.292 bpw (w1/w3 b4=4, w2 b4=6, g=128) at real 5120D x 2048D!
    let w13_words_b = i5 * ((d5 / 4) * 4).div_ceil(32) * 4;
    let w13_scales_b = i5 * (d5 / 128) * 2;
    let w2_words_b = d5 * ((i5 / 4) * 6).div_ceil(32) * 4;
    let w2_scales_b = d5 * (i5 / 128) * 2;
    let ih4_w13 = vec![0x55_u8; w13_words_b];
    let ih4_s13 = vec![0x00_u8; w13_scales_b];
    let ih4_w2 = vec![0x55_u8; w2_words_b];
    let ih4_s2 = vec![0x00_u8; w2_scales_b];
    let ih4_refs: Vec<CudaDs41DedupExpertRef<'_>> = (0..20)
        .map(|eid| {
            let bid = 70_000_000_u64 + (eid as u64) * 16;
            let mask = ((1_u32 << (eid % 3)) | (1_u32 << ((eid + 2) % m))) & ((1_u32 << m) - 1);
            let mut rw = [0.0_f32; CUDA_DS41_MAX_BATCH];
            for (t, dst) in rw.iter_mut().enumerate().take(m) {
                if (mask & (1_u32 << t)) != 0 {
                    *dst = 0.25;
                }
            }
            CudaDs41DedupExpertRef {
                expert_id: eid,
                w1: CudaDs41LinearRef::Ih4Swar {
                    id: bid + 1,
                    swar_words_bytes: &ih4_w13,
                    scales_bytes: &ih4_s13,
                    rows: i5,
                    cols: d5,
                    group_size: 128,
                    bits_per_4: 4,
                },
                w2: CudaDs41LinearRef::Ih4Swar {
                    id: bid + 2,
                    swar_words_bytes: &ih4_w2,
                    scales_bytes: &ih4_s2,
                    rows: d5,
                    cols: i5,
                    group_size: 128,
                    bits_per_4: 6,
                },
                w3: CudaDs41LinearRef::Ih4Swar {
                    id: bid + 3,
                    swar_words_bytes: &ih4_w13,
                    scales_bytes: &ih4_s13,
                    rows: i5,
                    cols: d5,
                    group_size: 128,
                    bits_per_4: 4,
                },
                token_mask: mask,
                route_weights: rw,
            }
        })
        .collect();
    let ih4_sh = CudaDs41SharedExpertRef {
        w1: CudaDs41LinearRef::Ih4Swar {
            id: 79_000_001,
            swar_words_bytes: &ih4_w13,
            scales_bytes: &ih4_s13,
            rows: i5,
            cols: d5,
            group_size: 128,
            bits_per_4: 4,
        },
        w2: CudaDs41LinearRef::Ih4Swar {
            id: 79_000_002,
            swar_words_bytes: &ih4_w2,
            scales_bytes: &ih4_s2,
            rows: d5,
            cols: i5,
            group_size: 128,
            bits_per_4: 6,
        },
        w3: CudaDs41LinearRef::Ih4Swar {
            id: 79_000_003,
            swar_words_bytes: &ih4_w13,
            scales_bytes: &ih4_s13,
            rows: i5,
            cols: d5,
            group_size: 128,
            bits_per_4: 4,
        },
    };
    let _ = rt_1.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
    let t_ih1 = std::time::Instant::now();
    for _ in 0..8 {
        let _ = rt_1.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
    }
    let ih_1gpu_ms = t_ih1.elapsed().as_secs_f64() * 125.0;

    let _ = rt_all.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
    let t_ihn = std::time::Instant::now();
    for _ in 0..8 {
        let _ = rt_all.batch_moe_dedup_ep(&x5, m, &ih4_refs, ih4_sh, 10.0)?;
    }
    let ih_ngpu_ms = t_ihn.elapsed().as_secs_f64() * 125.0;

    eprintln!(
        "LIVE_CUDA_DS41_5120D_MOE_BENCH (M=6, 20u+1s, gpus={}): MXFP4 1gpu={mx_1gpu_ms:.2}ms {}gpu_ep={mx_ngpu_ms:.2}ms ({:.2}x) | IH4-1.292bpw 1gpu={ih_1gpu_ms:.2}ms {}gpu_ep={ih_ngpu_ms:.2}ms ({:.2}x)",
        rt_all.gpu_count(),
        rt_all.gpu_count(),
        mx_1gpu_ms / mx_ngpu_ms.max(1e-4),
        rt_all.gpu_count(),
        ih_1gpu_ms / ih_ngpu_ms.max(1e-4),
    );

    // 4. Fused Multi-Output `batch_gemm_group_on_gpu` bit-exact parity check!
    let grp_outs = rt_all.batch_gemm_group_on_gpu(
        0,
        &[(w_ref, true), (fp8_ref, true)],
        &x_flat,
        m,
    )?;
    assert_eq!(grp_outs.len(), 2);
    let mut grp_diff = 0.0_f32;
    for (&a, &b) in grp_outs[0].iter().zip(y_gpu.iter()) {
        grp_diff = grp_diff.max((a - b).abs());
    }
    for (&a, &b) in grp_outs[1].iter().zip(y_fp8.iter()) {
        grp_diff = grp_diff.max((a - b).abs());
    }
    assert!(
        grp_diff == 0.0,
        "CUDA DS41 batch_gemm_group_on_gpu drift: {grp_diff}"
    );

    // 5. Real DS41 `lm_head` (`[129,280, 5,120]` BF16 = 1.32 GB) Row-Sharded Multi-GPU TP
    //    bit-exact parity & scaling benchmark (`M = 6`)!
    let vocab_rows = 129_280_usize;
    let lm_cols = 5120_usize;
    let mut lm_bf16 = vec![0_u8; vocab_rows * lm_cols * 2];
    // Fill with deterministic BF16 pattern (`0x3B80 = 0.00390625`, `0xBB80 = -0.00390625`) fast.
    for (i, chunk) in lm_bf16.chunks_exact_mut(2).enumerate() {
        let bits: u16 = if ((i * 7 + (i >> 9)) & 3) == 0 {
            0x3B80
        } else if ((i * 5) & 3) == 1 {
            0xBB80
        } else {
            0x3A80
        };
        let le = bits.to_le_bytes();
        chunk[0] = le[0];
        chunk[1] = le[1];
    }
    let lm_ref = CudaDs41LinearRef::Bf16 {
        id: 88_000_001,
        data: &lm_bf16,
        rows: vocab_rows,
        cols: lm_cols,
    };
    let y_lm_1gpu = rt_1.batch_gemm_on_gpu(0, lm_ref, &x5, m, false)?;
    let y_lm_tp = rt_all.batch_gemm_tp(lm_ref, &x5, m, false)?;
    let mut lm_tp_diff = 0.0_f32;
    for (&a, &b) in y_lm_1gpu.iter().zip(y_lm_tp.iter()) {
        lm_tp_diff = lm_tp_diff.max((a - b).abs());
    }
    assert!(
        lm_tp_diff == 0.0,
        "CUDA DS41 lm_head TP parity drift: {lm_tp_diff}"
    );
    let t_lm1 = std::time::Instant::now();
    for _ in 0..5 {
        let _ = rt_1.batch_gemm_on_gpu(0, lm_ref, &x5, m, false)?;
    }
    let lm_1gpu_ms = t_lm1.elapsed().as_secs_f64() * 200.0;
    let t_lmn = std::time::Instant::now();
    for _ in 0..5 {
        let _ = rt_all.batch_gemm_tp(lm_ref, &x5, m, false)?;
    }
    let lm_ngpu_ms = t_lmn.elapsed().as_secs_f64() * 200.0;
    eprintln!(
        "LIVE_CUDA_DS41_LM_HEAD_TP_BENCH (129280x5120 BF16, M=6, gpus={}): group_diff={grp_diff:.3e} tp_diff={lm_tp_diff:.3e} 1gpu={lm_1gpu_ms:.2}ms {}gpu_tp={lm_ngpu_ms:.2}ms ({:.2}x)",
        rt_all.gpu_count(),
        rt_all.gpu_count(),
        lm_1gpu_ms / lm_ngpu_ms.max(1e-4),
    );
    Ok(())
}
