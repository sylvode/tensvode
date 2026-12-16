//! Comprehensive CPU-vs-Metal numerical parity tests for `MetalResidentGemma4Session`:
//! - Base shared-KV + PLE + SWA + prefix snapshot/restore
//! - Long-context SWA ring-wrap + Global Grouped-MQA (`gqa=8`) Split-KV FlashDecoding (`seq >= 64`)
//! - Batched `M = 64` Metal 4 NAX / `simdgroup_half8x8` `Q4_0` + `F16` + `Q6_K` GEMM64 &
//!   `prefill_tokens_segment` single-command-buffer parity + fused `Q6_K` LM-head argmax!

#![allow(clippy::unwrap_used)]

use crate::metal_gemma4_resident::compute_gemma4_inv_freqs_f32;

#[test]
fn gemma4_inv_freqs_applies_proportional_rope_divisors() {
    let mut divs = vec![1.0_f32; 256];
    divs[64..].fill(1e30_f32);
    let inv = compute_gemma4_inv_freqs_f32(512, 1_000_000.0, 131_072, Some(&divs), false);
    assert_eq!(inv.len(), 256);
    assert!((inv[0] - 1.0).abs() < 1e-6 && inv[63] > 1e-3 && inv[64] < 1e-25 && inv[255] < 1e-25);
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod metal_parity {
    use super::compute_gemma4_inv_freqs_f32;
    use crate::metal_gemma4_resident::{
        Gemma4ArchParams, Gemma4LayerUpload, Gemma4ModelUpload, Gemma4QuantKind,
        Gemma4QuantMatrixUpload, Gemma4ResidentConfig, MetalResidentGemma4Session,
    };
    use crate::metal_gpu_exec::f32_to_f16_bits;
    use crate::metal_resident_quant::pack_f32_to_q4_0_rowmajor;

    fn synth_f32_vec(n: usize, seed: usize, sc: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 19 + 7) % 97) as f32 - 48.0) * sc)
            .collect()
    }

    fn mat_f32(in_dim: usize, out_dim: usize, seed: usize, sc: f32) -> Gemma4QuantMatrixUpload {
        let vals = synth_f32_vec(out_dim * in_dim, seed, sc);
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind: Gemma4QuantKind::F32,
            raw_bytes: raw,
        }
    }

    fn mat_f16(in_dim: usize, out_dim: usize, seed: usize, sc: f32) -> Gemma4QuantMatrixUpload {
        let vals = synth_f32_vec(out_dim * in_dim, seed, sc);
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            raw.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
        }
        Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind: Gemma4QuantKind::F16,
            raw_bytes: raw,
        }
    }

    fn mat_q4_0(in_dim: usize, out_dim: usize, seed: usize, sc: f32) -> Gemma4QuantMatrixUpload {
        let vals = synth_f32_vec(out_dim * in_dim, seed, sc);
        let raw = pack_f32_to_q4_0_rowmajor(&vals, out_dim, in_dim);
        Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind: Gemma4QuantKind::Q4_0,
            raw_bytes: raw,
        }
    }

    fn mat_q6_k(in_dim: usize, out_dim: usize, seed: usize) -> Gemma4QuantMatrixUpload {
        assert_eq!(in_dim % 256, 0);
        let blocks = in_dim / 256;
        let mut raw = vec![0_u8; out_dim * blocks * 210];
        let d_bits = f32_to_f16_bits(0.0025_f32).to_le_bytes();
        for r in 0..out_dim {
            for b in 0..blocks {
                let off = (r * blocks + b) * 210;
                for i in 0..128 {
                    raw[off + i] = (((r * 13 + b * 7 + i * 5 + seed) * 17) & 0xFF) as u8;
                }
                for i in 0..64 {
                    raw[off + 128 + i] = (((r * 11 + b * 3 + i * 9 + seed) * 29) & 0xFF) as u8;
                }
                for i in 0..16 {
                    let s = (((r + b + i + seed) % 15) as i8) - 7;
                    raw[off + 192 + i] = s as u8;
                }
                raw[off + 208] = d_bits[0];
                raw[off + 209] = d_bits[1];
            }
        }
        Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind: Gemma4QuantKind::Q6K,
            raw_bytes: raw,
        }
    }

    fn dequant_mat(m: &Gemma4QuantMatrixUpload) -> Vec<f32> {
        match m.kind {
            Gemma4QuantKind::F32 => m
                .raw_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Gemma4QuantKind::F16 => m
                .raw_bytes
                .chunks_exact(2)
                .map(|b| crate::metal_gpu_exec::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
                .collect(),
            Gemma4QuantKind::Q4_0 => {
                let blocks = m.in_dim / 32;
                let mut out = vec![0.0_f32; m.out_dim * m.in_dim];
                for r in 0..m.out_dim {
                    for b in 0..blocks {
                        let off = (r * blocks + b) * 18;
                        let d = crate::metal_gpu_exec::f16_bits_to_f32(u16::from_le_bytes([
                            m.raw_bytes[off],
                            m.raw_bytes[off + 1],
                        ]));
                        for j in 0..16 {
                            let by = m.raw_bytes[off + 2 + j];
                            out[r * m.in_dim + b * 32 + j] = d * ((by & 0x0F) as i32 - 8) as f32;
                            out[r * m.in_dim + b * 32 + 16 + j] = d * ((by >> 4) as i32 - 8) as f32;
                        }
                    }
                }
                out
            }
            Gemma4QuantKind::Q6K => {
                let blocks = m.in_dim / 256;
                let mut out = vec![0.0_f32; m.out_dim * m.in_dim];
                for r in 0..m.out_dim {
                    for b in 0..blocks {
                        let blk = &m.raw_bytes[(r * blocks + b) * 210..(r * blocks + b + 1) * 210];
                        let d = crate::metal_gpu_exec::f16_bits_to_f32(u16::from_le_bytes([
                            blk[208], blk[209],
                        ]));
                        for hi in 0..2 {
                            let ql = &blk[hi * 64..hi * 64 + 64];
                            let qh = &blk[128 + hi * 32..128 + hi * 32 + 32];
                            let sc = &blk[192 + hi * 8..192 + hi * 8 + 8];
                            let base = r * m.in_dim + b * 256 + hi * 128;
                            for l in 0..32 {
                                let is = l / 16;
                                let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                                let q2 =
                                    ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                                let q4 =
                                    ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                                out[base + l] = d * (sc[is] as i8 as f32) * q1 as f32;
                                out[base + l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                                out[base + l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                                out[base + l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
                            }
                        }
                    }
                }
                out
            }
            _ => unreachable!("unused test quant kind"),
        }
    }

    fn rms(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
        let ms: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        x.iter()
            .enumerate()
            .map(|(i, &a)| (f64::from(a) * inv * w.map_or(1.0, |ww| f64::from(ww[i]))) as f32)
            .collect()
    }

    fn mv(x: &[f32], w: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
        (0..out_dim)
            .map(|r| {
                let row = &w[r * in_dim..(r + 1) * in_dim];
                row.iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn norm_rope(
        buf: &mut [f32],
        n_h: usize,
        hd: usize,
        w: Option<&[f32]>,
        eps: f32,
        pos: usize,
        inv: Option<&[f32]>,
    ) {
        for hi in 0..n_h {
            let sl = &mut buf[hi * hd..(hi + 1) * hd];
            sl.copy_from_slice(&rms(sl, w, eps));
            if let Some(iv) = inv {
                let half = hd / 2;
                for i in 0..half {
                    let (sn, cs) = ((pos as f64) * f64::from(iv[i])).sin_cos();
                    let (x0, x1) = (f64::from(sl[i]), f64::from(sl[i + half]));
                    sl[i] = (x0 * cs - x1 * sn) as f32;
                    sl[i + half] = (x0 * sn + x1 * cs) as f32;
                }
            }
        }
    }

    fn gelu(x: f32) -> f32 {
        let xf = f64::from(x);
        (0.5 * xf * (1.0 + (0.797_884_560_802_865_4_f64 * (xf + 0.044715 * xf.powi(3))).tanh()))
            as f32
    }

    fn add_sc(dst: &mut [f32], src: &[f32], sc: f32) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = (*d + s) * sc;
        }
    }

    fn max_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    fn cpu_ref(u: &Gemma4ModelUpload, toks: &[u32], ple: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let c = &u.config;
        let inv_s = compute_gemma4_inv_freqs_f32(
            c.head_dim_swa,
            c.rope_freq_base_swa,
            c.max_seq_len,
            None,
            false,
        );
        let inv_g = compute_gemma4_inv_freqs_f32(
            c.head_dim_global,
            c.rope_freq_base_global,
            c.max_seq_len,
            c.rope_freqs_global.as_deref(),
            false,
        );
        let emb = dequant_mat(&u.token_embd);
        let ple_proj_w = u.per_layer_model_proj.as_ref().map(dequant_mat);
        let lw: Vec<_> = u
            .layers
            .iter()
            .map(|ly| {
                (
                    dequant_mat(&ly.wq),
                    ly.wk.as_ref().map(dequant_mat),
                    ly.wv.as_ref().map(dequant_mat),
                    dequant_mat(&ly.wo),
                    dequant_mat(&ly.ffn_gate),
                    dequant_mat(&ly.ffn_up),
                    dequant_mat(&ly.ffn_down),
                    ly.inp_gate.as_ref().map(dequant_mat),
                    ly.proj.as_ref().map(dequant_mat),
                )
            })
            .collect();
        let (mut ck, mut cv) = (
            vec![Vec::<Vec<f32>>::new(); c.n_layer_kv],
            vec![Vec::<Vec<f32>>::new(); c.n_layer_kv],
        );
        let (is2, mut out) = (core::f32::consts::FRAC_1_SQRT_2, Vec::new());
        for (pos, &tok) in toks.iter().enumerate() {
            let t0 = (tok as usize) * c.hidden_dim;
            let mut h: Vec<f32> = emb[t0..t0 + c.hidden_dim]
                .iter()
                .map(|&v| v * (c.hidden_dim as f32).sqrt())
                .collect();
            let mut inp_ple = vec![0.0_f32; c.num_layers * c.ple_dim];
            if let Some(ref mp) = ple_proj_w {
                let rp = mv(&h, mp, c.hidden_dim, c.num_layers * c.ple_dim);
                for l in 0..c.num_layers {
                    let pn = rms(
                        &rp[l * c.ple_dim..(l + 1) * c.ple_dim],
                        u.per_layer_proj_norm.as_deref(),
                        c.rms_eps * c.hidden_dim as f32,
                    );
                    for i in 0..c.ple_dim {
                        inp_ple[l * c.ple_dim + i] = pn[i] * is2
                            + ple[pos][l * c.ple_dim + i] * (c.ple_dim as f32).sqrt() * is2;
                    }
                }
            }
            for (l, ly) in u.layers.iter().enumerate() {
                let swa = c.is_swa[l];
                let (hd, iv) = if swa {
                    (c.head_dim_swa, &inv_s)
                } else {
                    (c.head_dim_global, &inv_g)
                };
                let x = rms(&h, Some(&ly.attn_norm), c.rms_eps);
                let mut q = mv(&x, &lw[l].0, c.hidden_dim, ly.wq.out_dim);
                norm_rope(
                    &mut q,
                    c.num_q_heads,
                    hd,
                    Some(&ly.attn_q_norm),
                    c.rms_eps,
                    pos,
                    Some(iv),
                );
                if l < c.n_layer_kv {
                    let k_w = lw[l].1.as_ref().unwrap();
                    let v_w = lw[l].2.as_ref().unwrap();
                    let mut k = mv(&x, k_w, c.hidden_dim, ly.wk.as_ref().unwrap().out_dim);
                    let mut v = mv(&x, v_w, c.hidden_dim, ly.wv.as_ref().unwrap().out_dim);
                    norm_rope(
                        &mut k,
                        c.num_kv_heads,
                        hd,
                        ly.attn_k_norm.as_deref(),
                        c.rms_eps,
                        pos,
                        Some(iv),
                    );
                    norm_rope(&mut v, c.num_kv_heads, hd, None, c.rms_eps, pos, None);
                    ck[l].push(k);
                    cv[l].push(v);
                }
                let src = c.kv_source[l];
                let st = if swa {
                    pos.saturating_sub(c.sliding_window - 1)
                } else {
                    0
                };
                let mut ctx = vec![0.0_f32; c.num_q_heads * hd];
                for qh in 0..c.num_q_heads {
                    let kh = qh / (c.num_q_heads / c.num_kv_heads);
                    let qsl = &q[qh * hd..(qh + 1) * hd];
                    let mut sc = Vec::with_capacity(pos + 1 - st);
                    for k_row in &ck[src][st..=pos] {
                        let ksl = &k_row[kh * hd..(kh + 1) * hd];
                        sc.push(
                            qsl.iter()
                                .zip(ksl)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum::<f64>(),
                        );
                    }
                    let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|&v| (v - mx).exp()).collect();
                    let den: f64 = ex.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for (i, &e) in ex.iter().enumerate() {
                            acc += (e / den) * f64::from(cv[src][st + i][kh * hd + d]);
                        }
                        ctx[qh * hd + d] = acc as f32;
                    }
                }
                add_sc(
                    &mut h,
                    &rms(
                        &mv(&ctx, &lw[l].3, ly.wo.in_dim, ly.wo.out_dim),
                        Some(&ly.post_attention_norm),
                        c.rms_eps,
                    ),
                    1.0,
                );
                let fi = rms(&h, Some(&ly.ffn_norm), c.rms_eps);
                let lf = ly.ffn_gate.out_dim;
                let mid: Vec<f32> = mv(&fi, &lw[l].4, c.hidden_dim, lf)
                    .into_iter()
                    .zip(mv(&fi, &lw[l].5, c.hidden_dim, lf))
                    .map(|(g, v)| gelu(g) * v)
                    .collect();
                add_sc(
                    &mut h,
                    &rms(
                        &mv(&mid, &lw[l].6, lf, c.hidden_dim),
                        Some(&ly.post_ffw_norm),
                        c.rms_eps,
                    ),
                    1.0,
                );
                if let (Some(ig), Some(pr)) = (&lw[l].7, &lw[l].8) {
                    let g = mv(&h, ig, c.hidden_dim, c.ple_dim);
                    let pm: Vec<f32> = g
                        .into_iter()
                        .enumerate()
                        .map(|(i, gv)| gelu(gv) * inp_ple[l * c.ple_dim + i])
                        .collect();
                    let pv = mv(&pm, pr, c.ple_dim, c.hidden_dim);
                    add_sc(
                        &mut h,
                        &rms(&pv, ly.post_norm.as_deref(), c.rms_eps),
                        ly.layer_output_scale,
                    );
                }
            }
            let mut lg = mv(
                &rms(&h, Some(&u.output_norm), c.rms_eps),
                &emb,
                c.hidden_dim,
                c.vocab_size,
            );
            for v in &mut lg {
                *v = c.final_logit_softcapping * (*v / c.final_logit_softcapping).tanh();
            }
            out.push(lg);
        }
        out
    }

    #[test]
    fn metal_gemma4_session_matches_cpu_fp64_reference_with_shared_kv_ple_swa_and_prefix_cache() {
        let (vocab, hidden, ffn, num_layers, n_layer_kv) = (32, 32, 64, 4, 2);
        let (n_qh, n_kvh, hd_swa, hd_glob, window, ple_dim) = (4, 2, 16, 32, 4, 16);
        let (is_swa, kv_source) = (vec![true, false, true, false], vec![0, 1, 0, 1]);
        let mut rf = vec![1.0_f32; hd_glob / 2];
        rf[4..].fill(1e30_f32);
        let vp = |n: usize, sd: usize, b: f32, st: f32| -> Vec<f32> {
            (0..n).map(|i| b + ((i + sd) % 7) as f32 * st).collect()
        };
        let layers: Vec<Gemma4LayerUpload> = is_swa
            .iter()
            .enumerate()
            .map(|(l, &swa)| {
                let hd = if swa { hd_swa } else { hd_glob };
                let (qd, kvd, has_kv) = (n_qh * hd, n_kvh * hd, l < n_layer_kv);
                Gemma4LayerUpload {
                    attn_norm: vp(hidden, l, 0.85, 0.03),
                    wq: mat_f32(hidden, qd, 10 + l * 20, 0.015),
                    wk: has_kv.then(|| mat_f32(hidden, kvd, 11 + l * 20, 0.015)),
                    wv: has_kv.then(|| mat_f32(hidden, kvd, 12 + l * 20, 0.015)),
                    wo: mat_f32(qd, hidden, 13 + l * 20, 0.015),
                    attn_q_norm: vp(hd, l, 0.9, 0.05),
                    attn_k_norm: has_kv.then(|| vp(hd, l + 1, 0.95, 0.04)),
                    post_attention_norm: vp(hidden, l * 3, 0.75, 0.04),
                    ffn_norm: vp(hidden, l * 2, 0.9, 0.03),
                    ffn_gate: mat_f32(hidden, ffn, 14 + l * 20, 0.015),
                    ffn_up: mat_f32(hidden, ffn, 15 + l * 20, 0.015),
                    ffn_down: mat_f32(ffn, hidden, 16 + l * 20, 0.015),
                    post_ffw_norm: vp(hidden, l * 5, 0.8, 0.03),
                    inp_gate: Some(mat_f32(hidden, ple_dim, 17 + l * 20, 0.015)),
                    proj: Some(mat_f32(ple_dim, hidden, 18 + l * 20, 0.015)),
                    post_norm: Some(vp(hidden, l + 2, 0.8, 0.025)),
                    layer_output_scale: 0.6 + 0.1 * l as f32,
                }
            })
            .collect();
        let u = Gemma4ModelUpload {
            config: Gemma4ResidentConfig {
                vocab_size: vocab,
                hidden_dim: hidden,
                ffn_dim: ffn,
                num_layers,
                n_layer_kv,
                num_q_heads: n_qh,
                num_kv_heads: n_kvh,
                head_dim_swa: hd_swa,
                head_dim_global: hd_glob,
                sliding_window: window,
                is_swa,
                kv_source,
                ple_dim,
                rms_eps: 1e-6,
                rope_freq_base_swa: 10_000.0,
                rope_freq_base_global: 1_000_000.0,
                final_logit_softcapping: 30.0,
                max_seq_len: 32,
                rope_freqs_global: Some(rf),
                arch_params: Gemma4ArchParams::gemma4(),
            },
            token_embd: mat_f32(hidden, vocab, 1, 0.02),
            output_head: None,
            output_norm: vp(hidden, 0, 0.8, 0.05),
            per_layer_model_proj: Some(mat_f32(hidden, num_layers * ple_dim, 2, 0.015)),
            per_layer_proj_norm: Some(vp(ple_dim, 0, 0.7, 0.06)),
            layers,
        };
        let toks = [3_u32, 7, 11, 15, 2, 19, 25];
        let ple: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| {
                (0..(num_layers * ple_dim))
                    .map(|i| (((i * 23 + t as usize * 13 + 5) % 83) as f32 - 41.0) * 0.02)
                    .collect()
            })
            .collect();
        let cpu = cpu_ref(&u, &toks, &ple);
        let mut s = MetalResidentGemma4Session::new(u).unwrap();
        for pos in 0..toks.len() {
            let gpu = s.step_token_logits(toks[pos], Some(&ple[pos])).unwrap();
            assert!(max_err(&cpu[pos], &gpu) < 1.5e-2, "mismatch at pos={pos}");
        }
        s.reset_state();
        let flat: Vec<f32> = ple[..6].iter().flatten().copied().collect();
        s.prefill_tokens_batch(&toks[..6], Some(&flat)).unwrap();
        let snap = s.snapshot_prefix(6, 42).unwrap();
        let bl = s.step_token_logits(toks[6], Some(&ple[6])).unwrap();
        assert!(max_err(&cpu[6], &bl) < 1.5e-2);
        s.reset_state();
        assert!(s.restore_prefix(&snap, 99).is_err());
        assert_eq!(s.restore_prefix(&snap, 42).unwrap(), 6);
        assert!(max_err(&bl, &s.step_token_logits(toks[6], Some(&ple[6])).unwrap()) < 1e-6);
        s.reset_state();
        assert_eq!(s.restore_prefix(&snap, 42).unwrap(), 6);
        let gam = s.step_token_argmax(toks[6], Some(&ple[6])).unwrap();
        let cam = cpu[6]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(gam, cam);
    }

    #[test]
    fn metal_gemma4_fast_q4_q6k_f16_mqa_grouped_splitkv_and_segment_prefill_parity() {
        // Mirrors Gemma 4 E2B topology at compact scale:
        // - MQA (num_q_heads=8, num_kv_heads=1, gqa=8), SWA hd=64 + Global hd=128
        // - Q4_0 layer weights, F16 per_layer_model_proj, Q6_K token_embd LM head
        // - seq_len = 136 (> sliding_window=72 -> tests SWA ring-wrap AND Grouped Split-KV
        //   AND multi-chunk M=64 NAX/simdgroup GEMM64 single-CB prefill_tokens_segment!)
        let (vocab, hidden, ffn, num_layers, n_layer_kv) = (128, 256, 512, 4, 2);
        let (n_qh, n_kvh, hd_swa, hd_glob, window, ple_dim) = (8, 1, 64, 128, 72, 64);
        let (is_swa, kv_source) = (vec![true, false, true, false], vec![0, 1, 0, 1]);
        let vp = |n: usize, sd: usize, b: f32, st: f32| -> Vec<f32> {
            (0..n).map(|i| b + ((i + sd) % 7) as f32 * st).collect()
        };
        let layers: Vec<Gemma4LayerUpload> = is_swa
            .iter()
            .enumerate()
            .map(|(l, &swa)| {
                let hd = if swa { hd_swa } else { hd_glob };
                let (qd, kvd, has_kv) = (n_qh * hd, n_kvh * hd, l < n_layer_kv);
                Gemma4LayerUpload {
                    attn_norm: vp(hidden, l, 0.9, 0.02),
                    wq: mat_q4_0(hidden, qd, 100 + l * 20, 0.004),
                    wk: has_kv.then(|| mat_q4_0(hidden, kvd, 101 + l * 20, 0.004)),
                    wv: has_kv.then(|| mat_q4_0(hidden, kvd, 102 + l * 20, 0.004)),
                    wo: mat_q4_0(qd, hidden, 103 + l * 20, 0.004),
                    attn_q_norm: vp(hd, l, 0.95, 0.02),
                    attn_k_norm: has_kv.then(|| vp(hd, l + 1, 0.95, 0.02)),
                    post_attention_norm: vp(hidden, l * 3, 0.85, 0.02),
                    ffn_norm: vp(hidden, l * 2, 0.9, 0.02),
                    ffn_gate: mat_q4_0(hidden, ffn, 104 + l * 20, 0.004),
                    ffn_up: mat_q4_0(hidden, ffn, 105 + l * 20, 0.004),
                    ffn_down: mat_q4_0(ffn, hidden, 106 + l * 20, 0.004),
                    post_ffw_norm: vp(hidden, l * 5, 0.85, 0.02),
                    inp_gate: Some(mat_q4_0(hidden, ple_dim, 107 + l * 20, 0.004)),
                    proj: Some(mat_q4_0(ple_dim, hidden, 108 + l * 20, 0.004)),
                    post_norm: Some(vp(hidden, l + 2, 0.85, 0.02)),
                    layer_output_scale: 0.75 + 0.05 * l as f32,
                }
            })
            .collect();
        let u = Gemma4ModelUpload {
            config: Gemma4ResidentConfig {
                vocab_size: vocab,
                hidden_dim: hidden,
                ffn_dim: ffn,
                num_layers,
                n_layer_kv,
                num_q_heads: n_qh,
                num_kv_heads: n_kvh,
                head_dim_swa: hd_swa,
                head_dim_global: hd_glob,
                sliding_window: window,
                is_swa,
                kv_source,
                ple_dim,
                rms_eps: 1e-6,
                rope_freq_base_swa: 10_000.0,
                rope_freq_base_global: 1_000_000.0,
                final_logit_softcapping: 30.0,
                max_seq_len: 256,
                rope_freqs_global: None,
                arch_params: Gemma4ArchParams::gemma4(),
            },
            token_embd: mat_q6_k(hidden, vocab, 7),
            output_head: None,
            output_norm: vp(hidden, 0, 0.9, 0.02),
            per_layer_model_proj: Some(mat_f16(hidden, num_layers * ple_dim, 9, 0.005)),
            per_layer_proj_norm: Some(vp(ple_dim, 0, 0.85, 0.03)),
            layers,
        };

        let n_total = 137_usize; // 136 prefill tokens (> 64, > window=72) + 1 decode token!
        let toks: Vec<u32> = (0..n_total)
            .map(|i| ((i * 17 + 5) % vocab) as u32)
            .collect();
        let ple: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| {
                (0..(num_layers * ple_dim))
                    .map(|i| (((i * 23 + t as usize * 13 + 5) % 83) as f32 - 41.0) * 0.015)
                    .collect()
            })
            .collect();
        let cpu_all = cpu_ref(&u, &toks, &ple);
        let cpu_last = &cpu_all[n_total - 1];

        let mut sess = MetalResidentGemma4Session::new(u).unwrap();

        // 1) Multi-chunk single-CB segment prefill (136 tokens = 64 + 64 + 8 -> triggers NAX/SG
        //    GEMM64, FlashAttention-2 prefill, SWA ring wrap) + Grouped Split-KV decode step!
        let act_elems = n_layer_kv * ple_dim;
        let mut flat_act = Vec::with_capacity((n_total - 1) * act_elems);
        for row in &ple[..n_total - 1] {
            flat_act.extend_from_slice(&row[..act_elems]);
        }
        sess.prefill_tokens_segment(&toks[..n_total - 1], Some(&flat_act))
            .unwrap();
        assert_eq!(sess.seq_pos(), n_total - 1);
        let gpu_logits = sess
            .step_token_logits(toks[n_total - 1], Some(&ple[n_total - 1]))
            .unwrap();
        let err = max_err(cpu_last, &gpu_logits);
        assert!(
            err < 2.5e-2,
            "fast Q4_0/F16/Q6_K MQA Split-KV + NAX segment prefill err={err}"
        );

        // 2) Verify fused Q6_K LM-head argmax matches exact argmax of logits!
        sess.reset_state();
        sess.prefill_tokens_segment(&toks[..n_total - 1], Some(&flat_act))
            .unwrap();
        let gpu_am = sess
            .step_token_argmax(toks[n_total - 1], Some(&ple[n_total - 1]))
            .unwrap();
        let ref_am = gpu_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(
            gpu_am, ref_am,
            "Q6_K LM-head argmax {gpu_am} != logits argmax {ref_am}"
        );

        // 3) Verify true 2-slot shared-weights duplex concurrency: clone a second slot sharing
        //    immutable GPU weights zero-copy and execute TWO distinct prompts concurrently on
        //    separate OS threads with exact numerical parity!
        let mut slot_b = sess.clone_shared_slot().unwrap();
        let toks_a = toks.clone();
        let ple_a = ple.clone();
        let flat_a = flat_act.clone();
        let toks_b: Vec<u32> = toks.iter().rev().copied().collect();
        let ple_b: Vec<Vec<f32>> = ple.iter().rev().cloned().collect();
        let mut flat_b = Vec::with_capacity((n_total - 1) * act_elems);
        for row in &ple_b[..n_total - 1] {
            flat_b.extend_from_slice(&row[..act_elems]);
        }
        // Serial ground truth for prompt B before concurrent run:
        slot_b.reset_state();
        slot_b
            .prefill_tokens_segment(&toks_b[..n_total - 1], Some(&flat_b))
            .unwrap();
        let ref_b = slot_b
            .step_token_logits(toks_b[n_total - 1], Some(&ple_b[n_total - 1]))
            .unwrap();

        let (out_a, out_b) = std::thread::scope(|sc| {
            let ha = sc.spawn(|| {
                sess.reset_state();
                sess.prefill_tokens_segment(&toks_a[..n_total - 1], Some(&flat_a))
                    .unwrap();
                sess.step_token_logits(toks_a[n_total - 1], Some(&ple_a[n_total - 1]))
                    .unwrap()
            });
            let hb = sc.spawn(|| {
                slot_b.reset_state();
                slot_b
                    .prefill_tokens_segment(&toks_b[..n_total - 1], Some(&flat_b))
                    .unwrap();
                slot_b
                    .step_token_logits(toks_b[n_total - 1], Some(&ple_b[n_total - 1]))
                    .unwrap()
            });
            (ha.join().unwrap(), hb.join().unwrap())
        });
        assert!(
            max_err(&gpu_logits, &out_a) < 1e-5,
            "concurrent slot A diverged from serial"
        );
        assert!(
            max_err(&ref_b, &out_b) < 1e-5,
            "concurrent slot B diverged from serial"
        );
    }

    #[test]
    #[ignore = "M5 Max hardware micro-profiler for Gemma 4 E2B shapes"]
    #[allow(unsafe_code)]
    fn profile_gemma4_e2b_kernels_m5() {
        use crate::metal_gemma4_fast_msl::MSL_GEMMA4_FAST_KERNELS;
        use crate::metal_gemma4_resident_msl::MSL_GEMMA4_KERNELS;
        use crate::metal_gpu_exec::imp::{
            MtlSize, alloc_shared_buffer, compile_library, compile_with_optional_metal4_nax,
            pipeline_from_library,
        };
        use objc2::msg_send;
        use objc2::rc::Retained;
        use objc2::runtime::{AnyObject, ProtocolObject};
        use objc2_metal::{
            MTLCommandBuffer, MTLCommandQueue, MTLComputePipelineState,
            MTLCreateSystemDefaultDevice, MTLDevice,
        };

        let dev = MTLCreateSystemDefaultDevice().unwrap();
        let queue = dev.newCommandQueue().unwrap();
        let fast_lib = compile_with_optional_metal4_nax(&dev, MSL_GEMMA4_FAST_KERNELS).unwrap();
        let base_lib = compile_library(&dev, MSL_GEMMA4_KERNELS).unwrap();

        let pso_q4_fast = pipeline_from_library(&dev, &fast_lib, "tv_g4_gemv_q4_0_fast").unwrap();
        let pso_q4_base = pipeline_from_library(&dev, &base_lib, "tv_g4_gemv_q4_0").unwrap();
        let pso_geglu_fast =
            pipeline_from_library(&dev, &fast_lib, "tv_g4_ffn_geglu_q4_0_fast").unwrap();
        let pso_geglu_base =
            pipeline_from_library(&dev, &base_lib, "tv_g4_ffn_geglu_q4_0").unwrap();
        let pso_q6k_base = pipeline_from_library(&dev, &base_lib, "tv_g4_gemv_q6_k").unwrap();
        let pso_f16_fast = pipeline_from_library(&dev, &fast_lib, "tv_g4_gemv_f16_fast").unwrap();
        let pso_gemm32_q4 = pipeline_from_library(&dev, &fast_lib, "tv_g4_gemm32_q4_0").unwrap();
        let pso_gemm64_q4 = pipeline_from_library(&dev, &fast_lib, "tv_g4_gemm64_q4_0").unwrap();
        let pso_geglu64_q4 =
            pipeline_from_library(&dev, &fast_lib, "tv_g4_ffn_geglu_gemm64_q4_0").unwrap();

        let bench = |name: &str,
                     bytes: usize,
                     iters: usize,
                     pso: &ProtocolObject<dyn MTLComputePipelineState>,
                     bufs: &[&ProtocolObject<dyn objc2_metal::MTLBuffer>],
                     params: [u32; 4],
                     grid: (usize, usize),
                     tg: (usize, usize)| {
            for _ in 0..3 {
                let cmd = queue.commandBuffer().unwrap();
                let enc: Retained<AnyObject> = unsafe { msg_send![&*cmd, computeCommandEncoder] };
                unsafe {
                    let _: () = msg_send![&*enc, setComputePipelineState: pso];
                    for (i, b) in bufs.iter().enumerate() {
                        let _: () = msg_send![&*enc, setBuffer: *b, offset: 0_usize, atIndex: i];
                    }
                    let ptr = core::ptr::from_ref(&params).cast::<core::ffi::c_void>();
                    let _: () =
                        msg_send![&*enc, setBytes: ptr, length: 16_usize, atIndex: bufs.len()];
                    let g = MtlSize {
                        width: grid.0,
                        height: grid.1,
                        depth: 1,
                    };
                    let t = MtlSize {
                        width: tg.0,
                        height: tg.1,
                        depth: 1,
                    };
                    let _: () = msg_send![&*enc, dispatchThreadgroups: g, threadsPerThreadgroup: t];
                    let _: () = msg_send![&*enc, endEncoding];
                }
                cmd.commit();
                cmd.waitUntilCompleted();
            }
            let cmd = queue.commandBuffer().unwrap();
            let enc: Retained<AnyObject> = unsafe { msg_send![&*cmd, computeCommandEncoder] };
            for _ in 0..iters {
                unsafe {
                    let _: () = msg_send![&*enc, setComputePipelineState: pso];
                    for (i, b) in bufs.iter().enumerate() {
                        let _: () = msg_send![&*enc, setBuffer: *b, offset: 0_usize, atIndex: i];
                    }
                    let ptr = core::ptr::from_ref(&params).cast::<core::ffi::c_void>();
                    let _: () =
                        msg_send![&*enc, setBytes: ptr, length: 16_usize, atIndex: bufs.len()];
                    let g = MtlSize {
                        width: grid.0,
                        height: grid.1,
                        depth: 1,
                    };
                    let t = MtlSize {
                        width: tg.0,
                        height: tg.1,
                        depth: 1,
                    };
                    let _: () = msg_send![&*enc, dispatchThreadgroups: g, threadsPerThreadgroup: t];
                }
            }
            unsafe {
                let _: () = msg_send![&*enc, endEncoding];
            }
            cmd.commit();
            cmd.waitUntilCompleted();
            let (g0, g1): (f64, f64) =
                unsafe { (msg_send![&*cmd, GPUStartTime], msg_send![&*cmd, GPUEndTime]) };
            let ms_per = (g1 - g0) * 1000.0 / iters as f64;
            let gbps = (bytes as f64 / 1e9) / (ms_per / 1000.0);
            println!("{name:36} {ms_per:7.4} ms/call   {gbps:6.1} GB/s");
        };

        let x = alloc_shared_buffer(&dev, 512 * 12288 * 4).unwrap();
        let out = alloc_shared_buffer(&dev, 512 * 262144 * 4).unwrap();

        let b_down = 1536 * (12288 / 32) * 18;
        let w_down = alloc_shared_buffer(&dev, b_down).unwrap();
        bench(
            "ffn_down_fast [12288->1536]",
            b_down,
            30,
            &pso_q4_fast,
            &[&*x, &*w_down, &*out],
            [12288, 1536, 384, 1],
            (1536 / 4, 1),
            (32, 2),
        );
        bench(
            "ffn_down_base [12288->1536]",
            b_down,
            30,
            &pso_q4_base,
            &[&*x, &*w_down, &*out],
            [12288, 1536, 384, 1],
            (1536 / 4, 1),
            (32, 2),
        );

        let w_g = alloc_shared_buffer(&dev, 12288 * (1536 / 32) * 18).unwrap();
        let w_u = alloc_shared_buffer(&dev, 12288 * (1536 / 32) * 18).unwrap();
        let b_gu = 2 * 12288 * (1536 / 32) * 18;
        bench(
            "ffn_geglu_fast [1536->12288]",
            b_gu,
            30,
            &pso_geglu_fast,
            &[&*x, &*w_g, &*w_u, &*out],
            [1536, 12288, 48, 1],
            (12288 / 2, 1),
            (32, 2),
        );
        bench(
            "ffn_geglu_base [1536->12288]",
            b_gu,
            30,
            &pso_geglu_base,
            &[&*x, &*w_g, &*w_u, &*out],
            [1536, 12288, 48, 1],
            (12288 / 2, 1),
            (32, 2),
        );

        let b_lm = 262144 * (1536 / 256) * 210;
        let w_lm = alloc_shared_buffer(&dev, b_lm).unwrap();
        bench(
            "gemv_q6k_base [1536->262K]",
            b_lm,
            10,
            &pso_q6k_base,
            &[&*x, &*w_lm, &*out],
            [1536, 262144, 6, 1],
            (262144 / 4, 1),
            (32, 2),
        );

        let b_ple = 8960 * 1536 * 2;
        let w_ple = alloc_shared_buffer(&dev, b_ple).unwrap();
        bench(
            "ple_proj_f16_fast [1536->8960]",
            b_ple,
            30,
            &pso_f16_fast,
            &[&*x, &*w_ple, &*out],
            [1536, 8960, 1536, 1],
            (8960 / 8, 1),
            (32, 2),
        );

        for &m in &[32_usize, 48, 64, 256] {
            bench(
                &format!("gemm32_q4 down M={m:<3} [12K->1.5K]"),
                b_down,
                10,
                &pso_gemm32_q4,
                &[&*x, &*w_down, &*out],
                [12288, 1536, 384, m as u32],
                (1536 / 32, m.div_ceil(32)),
                (128, 1),
            );
            bench(
                &format!("gemm64_q4 down M={m:<3} [12K->1.5K]"),
                b_down,
                10,
                &pso_gemm64_q4,
                &[&*x, &*w_down, &*out],
                [12288, 1536, 384, m as u32],
                (1536 / 64, m.div_ceil(64)),
                (128, 1),
            );
            bench(
                &format!("geglu64_q4     M={m:<3} [1.5K->12K]"),
                b_gu,
                10,
                &pso_geglu64_q4,
                &[&*x, &*w_g, &*w_u, &*out],
                [1536, 12288, 48, m as u32],
                (12288 / 32, m.div_ceil(64)),
                (128, 1),
            );
        }
    }
}
