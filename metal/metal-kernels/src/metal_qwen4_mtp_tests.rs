#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::metal_qwen4_resident::MetalResidentQwen4Session;
    use crate::metal_qwen4_resident::{
        Qwen4DeltaNetUpload, Qwen4FullAttnUpload, Qwen4MoEUpload, Qwen4ModelUpload,
        Qwen4PleUpload, Qwen4QuantKind,
    };

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((v >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    use crate::metal_gpu_exec::f32_to_f16_bits;
    use crate::metal_qwen4_resident::repack_q8_0_to_q4_0;

    fn pack_q8_0_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4QuantMatrixSpec {
        assert_eq!(cols % 32, 0);
        let vals = det_vec(rows * cols, seed, scale);
        let mut raw_bytes = Vec::with_capacity(rows * (cols / 32) * 34);
        for blk in vals.chunks_exact(32) {
            let max_abs = blk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            raw_bytes.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            for &v in blk {
                raw_bytes.push((v * inv_d).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        Qwen4QuantMatrixSpec { rows, cols, kind: Qwen4QuantKind::Q8_0, raw_bytes }
    }

    fn pack_f32_experts(n: usize, rows: usize, cols: usize, seed: u64, scale: f32) -> Qwen4ExpertTensorSpec {
        let vals = det_vec(n * rows * cols, seed, scale);
        let mut raw_bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals { raw_bytes.extend_from_slice(&v.to_le_bytes()); }
        Qwen4ExpertTensorSpec { num_experts: n, rows, cols, kind: Qwen4QuantKind::F32, raw_bytes }
    }

    fn build_tiny_qwen4_and_mtp() -> (Qwen4ModelUpload, Qwen4MtpUpload) {
        build_tiny_qwen4_and_mtp_cfg(64, false)
    }

    fn build_tiny_qwen4_and_mtp_cfg(
        hidden_size: usize,
        q5k_eh_proj: bool,
    ) -> (Qwen4ModelUpload, Qwen4MtpUpload) {
        let cfg = Qwen4ResidentConfig {
            num_layers: 2,
            hidden_size,
            hc_count: 4,
            hc_low_rank: 32,
            vocab_size: 128,
            max_seq_len: 16,
            rms_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_dim: 8,
            full_attn_heads: 4,
            full_attn_kv_heads: 2,
            full_attn_head_dim: 16,
            deltanet_num_k_heads: 2,
            deltanet_num_v_heads: 4,
            deltanet_k_dim: 16,
            deltanet_v_dim: 16,
            deltanet_conv_kernel: 4,
            num_experts: 16,
            expert_top_k: 4,
            expert_ffn_dim: 32,
            shared_ffn_dim: 32,
            ple_layer_idx: Some(1),
            ple_conv_kernel: 4,
            ple_conv_dilation: 3,
        };
        let hc_dim = cfg.hc_count * cfg.hidden_size;

        let make_hc = |seed: u64, inject_rows: usize| Qwen4HcUpload {
            norm: vec![1.0_f32; hc_dim],
            down_inject: pack_q8_0_matrix(cfg.hc_low_rank + inject_rows, hc_dim, seed, 0.1),
            up: pack_q8_0_matrix(hc_dim, cfg.hc_low_rank, seed + 1, 0.1),
        };

        let make_moe = |seed: u64| Qwen4MoEUpload {
            router_w: det_vec(cfg.num_experts * cfg.hidden_size, seed, 0.1),
            shexp_gate_inp: det_vec(cfg.hidden_size, seed + 1, 0.1),
            gate_exps: pack_f32_experts(cfg.num_experts, cfg.expert_ffn_dim, cfg.hidden_size, seed + 2, 0.08),
            up_exps: pack_f32_experts(cfg.num_experts, cfg.expert_ffn_dim, cfg.hidden_size, seed + 3, 0.08),
            down_exps: pack_f32_experts(cfg.num_experts, cfg.hidden_size, cfg.expert_ffn_dim, seed + 4, 0.08),
            shexp_gate: pack_q8_0_matrix(cfg.shared_ffn_dim, cfg.hidden_size, seed + 5, 0.08),
            shexp_up: pack_q8_0_matrix(cfg.shared_ffn_dim, cfg.hidden_size, seed + 6, 0.08),
            shexp_down: pack_q8_0_matrix(cfg.hidden_size, cfg.shared_ffn_dim, seed + 7, 0.08),
        };

        let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let layer0 = Qwen4LayerUpload {
            hc_attn: make_hc(10, cfg.hc_count),
            ple: None,
            attn: Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                qkv_gate: pack_q8_0_matrix(conv_ch + v_total, cfg.hidden_size, 20, 0.08),
                beta_alpha: pack_q8_0_matrix(
                    2 * cfg.deltanet_num_v_heads,
                    cfg.hidden_size,
                    21,
                    0.08,
                ),
                conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 22, 0.1),
                ssm_a: vec![-0.5_f32; cfg.deltanet_num_v_heads],
                dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
                ssm_norm: vec![1.0_f32; cfg.deltanet_v_dim],
                ssm_out: pack_q8_0_matrix(cfg.hidden_size, v_total, 23, 0.08),
            }),
            hc_ffn: make_hc(30, cfg.hc_count),
            moe: make_moe(40),
        };

        let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;
        let ple_in_dim = 64_usize;
        let layer1 = Qwen4LayerUpload {
            hc_attn: make_hc(50, cfg.hc_count),
            ple: Some(Qwen4PleUpload {
                key: det_vec(hc_dim * ple_in_dim, 60, 0.08),
                value: det_vec(cfg.hidden_size * ple_in_dim, 61, 0.08),
                norm_key: vec![1.0_f32; hc_dim],
                norm_query: vec![1.0_f32; hc_dim],
                norm_conv: vec![1.0_f32; hc_dim],
                conv1d: det_vec(hc_dim * cfg.ple_conv_kernel, 62, 0.1),
            }),
            attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                wq: pack_q8_0_matrix(2 * q_total, cfg.hidden_size, 70, 0.08),
                wk: pack_q8_0_matrix(kv_total, cfg.hidden_size, 71, 0.08),
                wv: pack_q8_0_matrix(kv_total, cfg.hidden_size, 72, 0.08),
                wo: pack_q8_0_matrix(cfg.hidden_size, q_total, 73, 0.08),
                q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
            }),
            hc_ffn: make_hc(80, cfg.hc_count),
            moe: make_moe(90),
        };

        let mtp_layer = Qwen4LayerUpload {
            hc_attn: make_hc(150, cfg.hc_count),
            ple: None,
            attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                wq: pack_q8_0_matrix(2 * q_total, cfg.hidden_size, 170, 0.08),
                wk: pack_q8_0_matrix(kv_total, cfg.hidden_size, 171, 0.08),
                wv: pack_q8_0_matrix(kv_total, cfg.hidden_size, 172, 0.08),
                wo: pack_q8_0_matrix(cfg.hidden_size, q_total, 173, 0.08),
                q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
            }),
            hc_ffn: make_hc(180, cfg.hc_count),
            moe: make_moe(190),
        };

        let model = Qwen4ModelUpload {
            config: cfg.clone(),
            layers: vec![layer0, layer1],
            output_hc: make_hc(100, 0),
            output_weight: pack_q8_0_matrix(cfg.vocab_size, cfg.hidden_size, 110, 0.15),
        };
        let eh_proj = if q5k_eh_proj {
            pack_q5_k_matrix(cfg.hidden_size, 2 * cfg.hidden_size, 140)
        } else {
            pack_q8_0_matrix(cfg.hidden_size, 2 * cfg.hidden_size, 140, 0.08)
        };
        let mtp = Qwen4MtpUpload {
            enorm: vec![1.0_f32; cfg.hidden_size],
            hnorm: vec![1.0_f32; hc_dim],
            eh_proj,
            layer: mtp_layer,
            hc_head: make_hc(200, 0),
        };
        (model, mtp)
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn f16_bits_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let (exp, mant) = (((bits >> 10) & 0x1f) as i32, (bits & 0x03ff) as u32);
        if exp == 0 {
            if mant == 0 { return f32::from_bits(sign); }
            let (mut m, mut e) = (mant, -14_i32);
            while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
            f32::from_bits(sign | (((e + 127) as u32) << 23) | ((m & 0x03ff) << 13))
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
        }
    }

    fn pack_q5_k_matrix(rows: usize, cols: usize, seed: u64) -> Qwen4QuantMatrixSpec {
        assert_eq!(cols % 256, 0);
        let blocks_per_row = cols / 256;
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u32 = || -> u32 {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        };
        let mut raw_bytes = Vec::with_capacity(rows * blocks_per_row * 176);
        for _ in 0..(rows * blocks_per_row) {
            let mut blk = [0u8; 176];
            let d = 0.002 + ((next_u32() & 0xFF) as f32) * 0.00004;
            let dmin = 0.001 + ((next_u32() & 0xFF) as f32) * 0.00003;
            blk[0..2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            blk[2..4].copy_from_slice(&f32_to_f16_bits(dmin).to_le_bytes());
            let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
            for j in 0..8 {
                sc[j] = ((next_u32() % 48) + 4) as u8;
                mn[j] = ((next_u32() % 32) + 1) as u8;
            }
            for j in 0..4 {
                blk[4 + j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
                blk[8 + j] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
                blk[12 + j] = (sc[j + 4] & 15) | ((mn[j + 4] & 15) << 4);
            }
            for b in &mut blk[16..176] { *b = (next_u32() & 0xFF) as u8; }
            raw_bytes.extend_from_slice(&blk);
        }
        Qwen4QuantMatrixSpec { rows, cols, kind: Qwen4QuantKind::Q5K, raw_bytes }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    fn dequant_q5_k_row(spec: &Qwen4QuantMatrixSpec, row: usize) -> Vec<f32> {
        let blocks_per_row = spec.cols / 256;
        let row_bytes = blocks_per_row * 176;
        let row_slice = &spec.raw_bytes[row * row_bytes..(row + 1) * row_bytes];
        let mut out = vec![0.0_f32; spec.cols];
        for b in 0..blocks_per_row {
            let blk = &row_slice[b * 176..(b + 1) * 176];
            let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
            let u0 = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            let u1 = u32::from_le_bytes([blk[8], blk[9], blk[10], blk[11]]);
            let u2 = u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]);
            let (sc_lo, m_lo) = (u0 & 0x3F3F_3F3F, u1 & 0x3F3F_3F3F);
            let sc_hi = (u2 & 0x0F0F_0F0F) | ((u0 & 0xC0C0_C0C0) >> 2);
            let m_hi = ((u2 >> 4) & 0x0F0F_0F0F) | ((u1 & 0xC0C0_C0C0) >> 2);
            for tid in 0..256usize {
                let (chunk, is_hi, lane) = (tid >> 6, (tid >> 5) & 1, tid & 31);
                let sh = (chunk & 1) * 16 + is_hi * 8;
                let sc = ((if chunk < 2 { sc_lo } else { sc_hi } >> sh) & 0xFF) as f32;
                let m = ((if chunk < 2 { m_lo } else { m_hi } >> sh) & 0xFF) as f32;
                let q_byte = blk[48 + chunk * 32 + lane];
                let q4 = if is_hi != 0 { q_byte >> 4 } else { q_byte & 0x0F };
                let qh_bit = 1u8 << (chunk * 2 + is_hi);
                let q5 = (q4 + if (blk[16 + lane] & qh_bit) != 0 { 16 } else { 0 }) as f32;
                out[b * 256 + tid] = (d * sc).mul_add(q5, -(dmin * m));
            }
        }
        out
    }

    #[test]
    fn mtp_upload_validates() {
        let (model, mtp) = build_tiny_qwen4_and_mtp();
        validate_mtp_upload(&mtp, &model.config).unwrap();
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_qwen4_mtp_draft_and_verify2_accept_reject_bit_exact_parity() {
        let (model, mtp) = build_tiny_qwen4_and_mtp();
        let vocab_size = model.config.vocab_size as u32;
        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        session.attach_mtp(mtp).unwrap();

        let tok_embs: Vec<Vec<f32>> = (0..6).map(|t| det_vec(64, 500 + t as u64, 0.5)).collect();
        let ple_embs: Vec<Vec<f32>> = (0..6).map(|t| det_vec(64, 700 + t as u64, 0.4)).collect();

        // 1) Pure sequential baseline: pos 0..4 argmax, pos 4 full logits, plus MTP drafts.
        let mut seq_ids = Vec::with_capacity(4);
        for pos in 0..4 {
            let id = session
                .step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                .unwrap();
            seq_ids.push(id);
        }
        let seq_logits_pos4 = session
            .step_token_logits(&tok_embs[4], Some(&ple_embs[4]), 4)
            .unwrap();
        assert_eq!(seq_logits_pos4.len(), vocab_size as usize);
        assert!(seq_logits_pos4.iter().all(|v| v.is_finite()));

        // Also record reference MTP draft after sequential pos 0..=2.
        session.reset_state();
        for pos in 0..3 {
            let _ = session
                .step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                .unwrap();
            if pos < 2 {
                session.step_mtp_prefill_only(&tok_embs[pos + 1], pos).unwrap();
            }
        }
        let ref_mtp_after_pos2 = session.step_mtp_draft_argmax(&tok_embs[3], 2).unwrap();
        assert!(ref_mtp_after_pos2 < vocab_size);

        // 2) ACCEPTED branch of step_verify_2_tokens_argmax at pos0 = 1 (covers pos 1 and 2).
        session.reset_state();
        let id0 = session
            .step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0)
            .unwrap();
        assert_eq!(id0, seq_ids[0]);
        session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();

        let (v_y0, v_y1, accepted) = session
            .step_verify_2_tokens_argmax(
                &tok_embs[1],
                Some(&ple_embs[1]),
                &tok_embs[2],
                Some(&ple_embs[2]),
                1,
                seq_ids[1],
            )
            .unwrap();
        assert!(accepted, "expected accepted branch when draft_tok == y0");
        assert_eq!(v_y0, seq_ids[1], "accepted branch y0 mismatch");
        assert_eq!(v_y1, Some(seq_ids[2]), "accepted branch y1 mismatch");

        // Verify MTP draft after accepted verify2 matches sequential MTP draft (checks res_hc1).
        session.step_mtp_prefill_only(&tok_embs[2], 1).unwrap();
        let acc_mtp_after_pos2 = session.step_mtp_draft_argmax(&tok_embs[3], 2).unwrap();
        assert_eq!(
            acc_mtp_after_pos2, ref_mtp_after_pos2,
            "MTP draft after accepted verify2 must be bit-exact"
        );

        let id3_acc = session
            .step_token_argmax(&tok_embs[3], Some(&ple_embs[3]), 3)
            .unwrap();
        assert_eq!(id3_acc, seq_ids[3], "post-accept pos 3 token mismatch");
        let logits4_acc = session
            .step_token_logits(&tok_embs[4], Some(&ple_embs[4]), 4)
            .unwrap();
        for (i, (&a, &b)) in logits4_acc.iter().zip(seq_logits_pos4.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "post-accept logit mismatch at idx {i}: {a} vs {b}"
            );
        }

        // 3) REJECTED branch of step_verify_2_tokens_argmax at pos0 = 1 (wrong draft_tok + wrong tok2).
        session.reset_state();
        let id0_r = session
            .step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0)
            .unwrap();
        assert_eq!(id0_r, seq_ids[0]);
        let wrong_draft = (seq_ids[1] + 1) % vocab_size;
        let (r_y0, r_y1, r_accepted) = session
            .step_verify_2_tokens_argmax(
                &tok_embs[1],
                Some(&ple_embs[1]),
                &tok_embs[5],
                Some(&ple_embs[5]),
                1,
                wrong_draft,
            )
            .unwrap();
        assert!(!r_accepted, "expected rejected branch when draft_tok != y0");
        assert_eq!(r_y0, seq_ids[1], "rejected branch y0 mismatch");
        assert_eq!(r_y1, None, "rejected branch must return None for y1");

        // After rollback to post-token-1 state, running pos 2, 3, 4 must be 100% bit-exact!
        let id2_rej = session
            .step_token_argmax(&tok_embs[2], Some(&ple_embs[2]), 2)
            .unwrap();
        assert_eq!(id2_rej, seq_ids[2], "post-reject pos 2 token mismatch");
        let id3_rej = session
            .step_token_argmax(&tok_embs[3], Some(&ple_embs[3]), 3)
            .unwrap();
        assert_eq!(id3_rej, seq_ids[3], "post-reject pos 3 token mismatch");
        let logits4_rej = session
            .step_token_logits(&tok_embs[4], Some(&ple_embs[4]), 4)
            .unwrap();
        for (i, (&a, &b)) in logits4_rej.iter().zip(seq_logits_pos4.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "post-reject logit mismatch at idx {i}: {a} vs {b}"
            );
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn prefill_tokens_batch_pairs_n4_n5_n8_bit_exact_parity() {
        let (model, _mtp) = build_tiny_qwen4_and_mtp();
        let mut session = MetalResidentQwen4Session::new(model).unwrap();

        let tok_embs: Vec<Vec<f32>> = (0..10)
            .map(|t| det_vec(64, 900 + t as u64, 0.5))
            .collect();
        let ple_embs: Vec<Vec<f32>> = (0..10)
            .map(|t| det_vec(64, 1100 + t as u64, 0.4))
            .collect();

        for n in [4usize, 5, 6, 8] {
            session.reset_state();
            for pos in 0..n {
                session
                    .step_token_prefill_only(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                    .unwrap();
            }
            let seq_logits = session
                .step_token_logits(&tok_embs[n], Some(&ple_embs[n]), n)
                .unwrap();

            session.reset_state();
            let tok_refs: Vec<&[f32]> = (0..n).map(|t| tok_embs[t].as_slice()).collect();
            let ple_refs: Vec<Option<&[f32]>> =
                (0..n).map(|t| Some(ple_embs[t].as_slice())).collect();
            session.prefill_tokens_batch(&tok_refs, &ple_refs, 0).unwrap();
            let batch_logits = session
                .step_token_logits(&tok_embs[n], Some(&ple_embs[n]), n)
                .unwrap();

            for (i, (&a, &b)) in batch_logits.iter().zip(seq_logits.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5,
                    "prefill_tokens_batch N={n} logit mismatch at idx {i}: {a} vs {b}"
                );
            }
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_qwen4_verify_m3_m4_prefix_rollback_and_chained_mtp_parity() {
        let (model, mtp) = build_tiny_qwen4_and_mtp();
        let vocab_size = model.config.vocab_size as u32;
        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        session.attach_mtp(mtp).unwrap();

        let tok_embs: Vec<Vec<f32>> = (0..8)
            .map(|t| det_vec(64, 1500 + t as u64, 0.5))
            .collect();
        let ple_embs: Vec<Vec<f32>> = (0..8)
            .map(|t| det_vec(64, 1700 + t as u64, 0.4))
            .collect();

        // 1) Pure sequential baseline for pos 0..=5 and full logits at pos 6.
        let mut seq_ids = Vec::with_capacity(6);
        for pos in 0..6 {
            let id = session
                .step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                .unwrap();
            seq_ids.push(id);
        }
        let seq_logits_pos6 = session
            .step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6)
            .unwrap();
        assert_eq!(seq_logits_pos6.len(), vocab_size as usize);
        assert!(seq_logits_pos6.iter().all(|v| v.is_finite()));

        // 2) Chained MTP drafting: use_prev=false at pos 0 -> use_prev=true at pos 1 -> pos 2.
        session.reset_state();
        let _ = session
            .step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0)
            .unwrap();
        let draft1_ref = session.step_mtp_draft_argmax(&tok_embs[1], 0).unwrap();
        session.reset_state();
        let _ = session
            .step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0)
            .unwrap();
        let draft1 = session
            .step_mtp_draft_chain_argmax(&tok_embs[1], 0, false)
            .unwrap();
        assert_eq!(draft1, draft1_ref, "chained MTP step 0 must match step_mtp_draft_argmax");
        let draft2 = session
            .step_mtp_draft_chain_argmax(&tok_embs[2], 1, true)
            .unwrap();
        let draft3 = session
            .step_mtp_draft_chain_argmax(&tok_embs[3], 2, true)
            .unwrap();
        assert!(draft2 < vocab_size && draft3 < vocab_size);

        // 3) Test step_verify_m_tokens_argmax for M = 3 and M = 4 across:
        //    - full accept (accepted == M - 1)
        //    - partial accept (accepted == 1)
        //    - full reject (accepted == 0)
        for m in [3usize, 4usize] {
            for target_acc in [m - 1, 1usize, 0usize] {
                session.reset_state();
                let id0 = session
                    .step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0)
                    .unwrap();
                assert_eq!(id0, seq_ids[0]);

                // Build inputs at pos0 = 1..1+m: valid tokens up to target_acc, wrong token after.
                let mut embs: Vec<&[f32]> = Vec::with_capacity(m);
                let mut ples: Vec<Option<&[f32]>> = Vec::with_capacity(m);
                let mut drafts: Vec<u32> = Vec::with_capacity(m - 1);
                for i in 0..m {
                    if i <= target_acc {
                        embs.push(&tok_embs[1 + i]);
                        ples.push(Some(&ple_embs[1 + i]));
                    } else {
                        // Divergent speculative input that must be rolled back.
                        embs.push(&tok_embs[7]);
                        ples.push(Some(&ple_embs[7]));
                    }
                    if i < m - 1 {
                        if i < target_acc {
                            drafts.push(seq_ids[1 + i]);
                        } else {
                            drafts.push((seq_ids[1 + i] + 1) % vocab_size);
                        }
                    }
                }

                let (verified, accepted) = session
                    .step_verify_m_tokens_argmax(&embs, &ples, 1, &drafts)
                    .unwrap();
                assert_eq!(
                    accepted, target_acc,
                    "M={m} target_acc={target_acc}: accepted mismatch"
                );
                assert_eq!(
                    verified,
                    seq_ids[1..=(1 + target_acc)],
                    "M={m} target_acc={target_acc}: verified tokens mismatch"
                );

                // Continue sequentially from pos = 1 + accepted + 1 through pos 5, then logits at pos 6.
                for pos in (2 + target_acc)..6 {
                    let id = session
                        .step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos)
                        .unwrap();
                    assert_eq!(
                        id, seq_ids[pos],
                        "M={m} target_acc={target_acc}: post-verify pos {pos} token mismatch"
                    );
                }
                let post_logits = session
                    .step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6)
                    .unwrap();
                for (idx, (&a, &b)) in post_logits.iter().zip(seq_logits_pos6.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-5,
                        "M={m} target_acc={target_acc}: pos 6 logit mismatch at {idx}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_qwen4_fused_verify2_and_draft_next_q5k_exact_parity() {
        let (model, mtp) = build_tiny_qwen4_and_mtp_cfg(256, true);
        let vocab_size = model.config.vocab_size as u32;
        let embd_table = pack_q5_k_matrix(vocab_size as usize, model.config.hidden_size, 9001);

        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        assert!(!session.has_fused_verify_draft());
        session.attach_mtp(mtp).unwrap();
        assert!(!session.has_fused_verify_draft());
        session.attach_token_embd(embd_table.clone()).unwrap();
        assert!(session.has_fused_verify_draft());

        let tok_embs: Vec<Vec<f32>> = (0..6)
            .map(|t| dequant_q5_k_row(&embd_table, (t * 7 + 3) % (vocab_size as usize)))
            .collect();
        let ple_embs: Vec<Vec<f32>> = (0..6).map(|t| det_vec(64, 2100 + t as u64, 0.4)).collect();

        let seq_ids: Vec<u32> = (0..4)
            .map(|p| session.step_token_argmax(&tok_embs[p], Some(&ple_embs[p]), p).unwrap())
            .collect();
        let seq_logits4 = session.step_token_logits(&tok_embs[4], Some(&ple_embs[4]), 4).unwrap();

        let wrong_draft = (seq_ids[1] + 1) % vocab_size;
        for (expect_acc, tok2_idx, draft_tok) in [(true, 2usize, seq_ids[1]), (false, 5, wrong_draft)] {
            // Unfused reference: step_verify_2_tokens_argmax + step_mtp_draft_argmax.
            session.reset_state();
            let _ = session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap();
            session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();
            let (ref_y0, ref_y1, ref_ok) = session
                .step_verify_2_tokens_argmax(
                    &tok_embs[1], Some(&ple_embs[1]),
                    &tok_embs[tok2_idx], Some(&ple_embs[tok2_idx]),
                    1, draft_tok,
                )
                .unwrap();
            assert_eq!(ref_ok, expect_acc);
            let next_tok = if expect_acc { ref_y1.unwrap() } else { ref_y0 };
            let ref_draft = session
                .step_mtp_draft_argmax(&dequant_q5_k_row(&embd_table, next_tok as usize), 1)
                .unwrap();

            // Fused 1-CB: step_verify_2_and_draft_next_argmax.
            session.reset_state();
            let _ = session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap();
            session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();
            let fused = session
                .step_verify_2_and_draft_next_argmax(
                    &tok_embs[1], Some(&ple_embs[1]),
                    &tok_embs[tok2_idx], Some(&ple_embs[tok2_idx]),
                    1, draft_tok, 1,
                )
                .unwrap();
            assert_eq!(
                fused,
                (ref_y0, ref_y1, ref_ok, ref_draft),
                "fused verify2+draft mismatch (expect_acc={expect_acc})"
            );

            // Verify post-verify trunk state & conv_step parity through pos 4.
            let start_pos = if expect_acc { 3 } else { 2 };
            for pos in start_pos..4 {
                let id = session.step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos).unwrap();
                assert_eq!(id, seq_ids[pos]);
            }
            let logits4 = session.step_token_logits(&tok_embs[4], Some(&ple_embs[4]), 4).unwrap();
            for (i, (&a, &b)) in logits4.iter().zip(seq_logits4.iter()).enumerate() {
                assert!((a - b).abs() <= 1e-5, "post-fused logit mismatch at {i}: {a} vs {b}");
            }
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_qwen4_verify_m6_dedup_exact_parity() {
        let (model, _mtp) = build_tiny_qwen4_and_mtp();
        let vocab_size = model.config.vocab_size as u32;
        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        let tok_embs: Vec<Vec<f32>> = (0..10).map(|t| det_vec(64, 3100 + t as u64, 0.5)).collect();
        let ple_embs: Vec<Vec<f32>> = (0..10).map(|t| det_vec(64, 3300 + t as u64, 0.4)).collect();

        let seq_ids: Vec<u32> = (0..8)
            .map(|p| session.step_token_argmax(&tok_embs[p], Some(&ple_embs[p]), p).unwrap())
            .collect();
        let seq_logits8 = session.step_token_logits(&tok_embs[8], Some(&ple_embs[8]), 8).unwrap();

        let m = 6usize;
        for target_acc in [5usize, 2, 0] {
            session.reset_state();
            assert_eq!(session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap(), seq_ids[0]);
            let embs: Vec<&[f32]> = (0..m)
                .map(|i| if i <= target_acc { &tok_embs[1 + i][..] } else { &tok_embs[9][..] })
                .collect();
            let ples: Vec<Option<&[f32]>> = (0..m)
                .map(|i| Some(if i <= target_acc { &ple_embs[1 + i][..] } else { &ple_embs[9][..] }))
                .collect();
            let drafts: Vec<u32> = (0..(m - 1))
                .map(|i| if i < target_acc { seq_ids[1 + i] } else { (seq_ids[1 + i] + 1) % vocab_size })
                .collect();
            let (verified, accepted) = session.step_verify_m_tokens_argmax(&embs, &ples, 1, &drafts).unwrap();
            assert_eq!(accepted, target_acc, "M=6 target_acc={target_acc}: accepted mismatch");
            assert_eq!(verified, seq_ids[1..=(1 + target_acc)], "M=6 target_acc={target_acc}: verified mismatch");
            for pos in (2 + target_acc)..8 {
                assert_eq!(
                    session.step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos).unwrap(),
                    seq_ids[pos],
                    "M=6 target_acc={target_acc}: post-verify pos {pos} mismatch"
                );
            }
            let logits8 = session.step_token_logits(&tok_embs[8], Some(&ple_embs[8]), 8).unwrap();
            for (i, (&a, &b)) in logits8.iter().zip(seq_logits8.iter()).enumerate() {
                assert!((a - b).abs() <= 1e-5, "M=6 target_acc={target_acc}: pos 8 logit {i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn repack_q8_0_to_q4_0_roundtrip_accuracy() {
        let (rows, cols) = (256usize, 128usize);
        let q8 = pack_q8_0_matrix(rows, cols, 7777, 1.5);
        let q4 = repack_q8_0_to_q4_0(&q8.raw_bytes, rows, cols).unwrap();
        assert_eq!(q4.len(), rows * (cols / 32) * 18);
        let f16 = |b: &[u8]| -> f32 {
            let bits = u16::from_le_bytes([b[0], b[1]]);
            let sign = u32::from(bits & 0x8000) << 16;
            let (exp, mant) = (u32::from((bits >> 10) & 0x1F), u32::from(bits & 0x03FF));
            if exp == 0 { f32::from_bits(sign) } else { f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)) }
        };
        for b in 0..(rows * cols / 32) {
            let (s8, s4) = (&q8.raw_bytes[b * 34..(b + 1) * 34], &q4[b * 18..(b + 1) * 18]);
            let (d8, d4) = (f16(s8), f16(s4));
            let mut max_val = 0.0_f32;
            let mut max_err = 0.0_f32;
            for j in 0..16 {
                let (w_lo, w_hi) = (d8 * f32::from(s8[2 + j] as i8), d8 * f32::from(s8[18 + j] as i8));
                let (r_lo, r_hi) = (d4 * f32::from((s4[2 + j] & 0x0F) as i8 - 8), d4 * f32::from((s4[2 + j] >> 4) as i8 - 8));
                max_val = max_val.max(w_lo.abs()).max(w_hi.abs());
                max_err = max_err.max((w_lo - r_lo).abs()).max((w_hi - r_hi).abs());
            }
            assert!(max_err <= 0.08 * max_val + 1e-4, "block {b}: max_err={max_err} max_val={max_val}");
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn tiny_2layer_q4_0_m1_m2_m4_exact_parity() {
        let to_q4 = |m: &mut Qwen4QuantMatrixSpec| {
            m.raw_bytes = repack_q8_0_to_q4_0(&m.raw_bytes, m.rows, m.cols).unwrap();
            m.kind = Qwen4QuantKind::Q4_0;
        };
        let hc_q4 = |hc: &mut Qwen4HcUpload| { to_q4(&mut hc.down_inject); to_q4(&mut hc.up); };
        let layer_q4 = |l: &mut Qwen4LayerUpload| {
            hc_q4(&mut l.hc_attn); hc_q4(&mut l.hc_ffn);
            match &mut l.attn {
                Qwen4AttnUpload::DeltaNet(d) => { to_q4(&mut d.qkv_gate); to_q4(&mut d.beta_alpha); to_q4(&mut d.ssm_out); }
                Qwen4AttnUpload::FullAttn(f) => { to_q4(&mut f.wq); to_q4(&mut f.wk); to_q4(&mut f.wv); to_q4(&mut f.wo); }
            }
            to_q4(&mut l.moe.shexp_gate); to_q4(&mut l.moe.shexp_up); to_q4(&mut l.moe.shexp_down);
        };
        let (mut model, mut mtp) = build_tiny_qwen4_and_mtp();
        for l in &mut model.layers { layer_q4(l); }
        hc_q4(&mut model.output_hc); to_q4(&mut model.output_weight);
        to_q4(&mut mtp.eh_proj); layer_q4(&mut mtp.layer); hc_q4(&mut mtp.hc_head);

        let (vocab, h) = (model.config.vocab_size, model.config.hidden_size);
        let emb_f32 = det_vec(vocab * h, 4242, 0.5);
        let emb_spec = Qwen4QuantMatrixSpec {
            rows: vocab, cols: h, kind: Qwen4QuantKind::F32,
            raw_bytes: emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        session.attach_mtp(mtp).unwrap();
        session.attach_token_embd(emb_spec).unwrap();
        let tok_embs: Vec<Vec<f32>> = (0..8).map(|t| { let r = (t * 5 + 1) % vocab; emb_f32[r * h..(r + 1) * h].to_vec() }).collect();
        let ple_embs: Vec<Vec<f32>> = (0..8).map(|t| det_vec(64, 5100 + t as u64, 0.4)).collect();
        let seq_ids: Vec<u32> = (0..6).map(|p| session.step_token_argmax(&tok_embs[p], Some(&ple_embs[p]), p).unwrap()).collect();
        let seq_logits6 = session.step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6).unwrap();

        for (expect_acc, tok2_idx, draft_tok) in [(true, 2usize, seq_ids[1]), (false, 7, (seq_ids[1] + 1) % vocab as u32)] {
            session.reset_state();
            let _ = session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap();
            session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();
            let (y0, y1, ok, d_next) = session.step_verify_2_and_draft_next_argmax(
                &tok_embs[1], Some(&ple_embs[1]), &tok_embs[tok2_idx], Some(&ple_embs[tok2_idx]), 1, draft_tok, 1,
            ).unwrap();
            assert_eq!((y0, ok), (seq_ids[1], expect_acc));
            if expect_acc { assert_eq!(y1, Some(seq_ids[2])); }
            let next_tok = if expect_acc { y1.unwrap() } else { y0 } as usize;
            session.reset_state();
            let _ = session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap();
            session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();
            let _ = session.step_token_argmax(&tok_embs[1], Some(&ple_embs[1]), 1).unwrap();
            if expect_acc { let _ = session.step_token_argmax(&tok_embs[2], Some(&ple_embs[2]), 2).unwrap(); }
            assert_eq!(d_next, session.step_mtp_draft_argmax(&emb_f32[next_tok * h..(next_tok + 1) * h], 1).unwrap());
        }
        for target_acc in [3usize, 1, 0] {
            session.reset_state();
            assert_eq!(session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap(), seq_ids[0]);
            let embs: Vec<&[f32]> = (0..4).map(|i| if i <= target_acc { &tok_embs[1 + i][..] } else { &tok_embs[7][..] }).collect();
            let ples: Vec<Option<&[f32]>> = (0..4).map(|i| Some(if i <= target_acc { &ple_embs[1 + i][..] } else { &ple_embs[7][..] })).collect();
            let drafts: Vec<u32> = (0..3).map(|i| if i < target_acc { seq_ids[1 + i] } else { (seq_ids[1 + i] + 1) % vocab as u32 }).collect();
            let (verified, accepted) = session.step_verify_m_tokens_argmax(&embs, &ples, 1, &drafts).unwrap();
            assert_eq!((accepted, verified), (target_acc, seq_ids[1..=(1 + target_acc)].to_vec()));
            for pos in (2 + target_acc)..6 {
                assert_eq!(session.step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos).unwrap(), seq_ids[pos]);
            }
            let logits6 = session.step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6).unwrap();
            for (i, (&a, &b)) in logits6.iter().zip(seq_logits6.iter()).enumerate() {
                assert!((a - b).abs() <= 1e-5, "Q4_0 M=4 acc={target_acc} pos 6 logit {i}: {a} vs {b}");
            }
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn deltanet_128x128_and_gqa_128_fused_2tok_verify_and_prefill_exact_parity() {
        let cfg = Qwen4ResidentConfig {
            num_layers: 2, hidden_size: 64, hc_count: 4, hc_low_rank: 32, vocab_size: 64,
            max_seq_len: 16, rms_eps: 1e-6, rope_theta: 10_000_000.0, partial_rotary_dim: 64,
            full_attn_heads: 4, full_attn_kv_heads: 2, full_attn_head_dim: 128,
            deltanet_num_k_heads: 2, deltanet_num_v_heads: 4, deltanet_k_dim: 128,
            deltanet_v_dim: 128, deltanet_conv_kernel: 4, num_experts: 8, expert_top_k: 2,
            expert_ffn_dim: 32, shared_ffn_dim: 32, ple_layer_idx: None, ple_conv_kernel: 4,
            ple_conv_dilation: 3,
        };
        let hc_dim = cfg.hc_count * cfg.hidden_size;
        let make_hc = |seed: u64, inj: usize| Qwen4HcUpload {
            norm: vec![1.0_f32; hc_dim],
            down_inject: pack_q8_0_matrix(cfg.hc_low_rank + inj, hc_dim, seed, 0.1),
            up: pack_q8_0_matrix(hc_dim, cfg.hc_low_rank, seed + 1, 0.1),
        };
        let make_moe = |seed: u64| Qwen4MoEUpload {
            router_w: det_vec(cfg.num_experts * cfg.hidden_size, seed, 0.1),
            shexp_gate_inp: det_vec(cfg.hidden_size, seed + 1, 0.1),
            gate_exps: pack_f32_experts(cfg.num_experts, cfg.expert_ffn_dim, cfg.hidden_size, seed + 2, 0.08),
            up_exps: pack_f32_experts(cfg.num_experts, cfg.expert_ffn_dim, cfg.hidden_size, seed + 3, 0.08),
            down_exps: pack_f32_experts(cfg.num_experts, cfg.hidden_size, cfg.expert_ffn_dim, seed + 4, 0.08),
            shexp_gate: pack_q8_0_matrix(cfg.shared_ffn_dim, cfg.hidden_size, seed + 5, 0.08),
            shexp_up: pack_q8_0_matrix(cfg.shared_ffn_dim, cfg.hidden_size, seed + 6, 0.08),
            shexp_down: pack_q8_0_matrix(cfg.hidden_size, cfg.shared_ffn_dim, seed + 7, 0.08),
        };
        let k_tot = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_tot = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_tot + v_tot;
        let q_tot = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_tot = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;
        let model = Qwen4ModelUpload {
            config: cfg.clone(),
            layers: vec![
                Qwen4LayerUpload {
                    hc_attn: make_hc(10, cfg.hc_count), ple: None,
                    attn: Qwen4AttnUpload::DeltaNet(Qwen4DeltaNetUpload {
                        qkv_gate: pack_q8_0_matrix(conv_ch + v_tot, cfg.hidden_size, 20, 0.05),
                        beta_alpha: pack_q8_0_matrix(2 * cfg.deltanet_num_v_heads, cfg.hidden_size, 21, 0.05),
                        conv1d: det_vec(conv_ch * cfg.deltanet_conv_kernel, 22, 0.08),
                        ssm_a: vec![-0.5_f32; cfg.deltanet_num_v_heads],
                        dt_bias: vec![0.1_f32; cfg.deltanet_num_v_heads],
                        ssm_norm: vec![1.0_f32; cfg.deltanet_v_dim],
                        ssm_out: pack_q8_0_matrix(cfg.hidden_size, v_tot, 23, 0.05),
                    }),
                    hc_ffn: make_hc(30, cfg.hc_count), moe: make_moe(40),
                },
                Qwen4LayerUpload {
                    hc_attn: make_hc(50, cfg.hc_count), ple: None,
                    attn: Qwen4AttnUpload::FullAttn(Qwen4FullAttnUpload {
                        wq: pack_q8_0_matrix(2 * q_tot, cfg.hidden_size, 60, 0.05),
                        wk: pack_q8_0_matrix(kv_tot, cfg.hidden_size, 61, 0.05),
                        wv: pack_q8_0_matrix(kv_tot, cfg.hidden_size, 62, 0.05),
                        wo: pack_q8_0_matrix(cfg.hidden_size, q_tot, 63, 0.05),
                        q_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                        k_norm: vec![1.0_f32; cfg.full_attn_head_dim],
                    }),
                    hc_ffn: make_hc(70, cfg.hc_count), moe: make_moe(80),
                },
            ],
            output_hc: make_hc(90, 0),
            output_weight: pack_q8_0_matrix(cfg.vocab_size, cfg.hidden_size, 100, 0.1),
        };
        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        let embs: Vec<Vec<f32>> = (0..6).map(|t| det_vec(cfg.hidden_size, 9000 + t as u64, 0.4)).collect();
        let seq_ids: Vec<u32> = (0..4).map(|p| session.step_token_argmax(&embs[p], None, p).unwrap()).collect();
        let seq_logits4 = session.step_token_logits(&embs[4], None, 4).unwrap();

        // Verify2 ACCEPT (do_snap = 1, 128x128 register-resident DeltaNet + 128-dim GQA 2tok)
        session.reset_state();
        assert_eq!(session.step_token_argmax(&embs[0], None, 0).unwrap(), seq_ids[0]);
        let (y1, y2, ok) = session.step_verify_2_tokens_argmax(&embs[1], None, &embs[2], None, 1, seq_ids[1]).unwrap();
        assert_eq!((y1, y2, ok), (seq_ids[1], Some(seq_ids[2]), true));
        assert_eq!(session.step_token_argmax(&embs[3], None, 3).unwrap(), seq_ids[3]);
        let l4_acc = session.step_token_logits(&embs[4], None, 4).unwrap();
        for (i, (&a, &b)) in l4_acc.iter().zip(seq_logits4.iter()).enumerate() {
            assert!((a - b).abs() <= 1e-5, "128x128 verify2 accept logit {i}: {a} vs {b}");
        }

        // Verify2 REJECT + rollback (tests SnapConvHist + SnapState from 2tok kernels)
        session.reset_state();
        assert_eq!(session.step_token_argmax(&embs[0], None, 0).unwrap(), seq_ids[0]);
        let wrong = (seq_ids[1] + 1) % cfg.vocab_size as u32;
        let (y1r, y2r, okr) = session.step_verify_2_tokens_argmax(&embs[1], None, &embs[5], None, 1, wrong).unwrap();
        assert_eq!((y1r, y2r, okr), (seq_ids[1], None, false));
        assert_eq!(session.step_token_argmax(&embs[2], None, 2).unwrap(), seq_ids[2]);
        assert_eq!(session.step_token_argmax(&embs[3], None, 3).unwrap(), seq_ids[3]);
        let l4_rej = session.step_token_logits(&embs[4], None, 4).unwrap();
        for (i, (&a, &b)) in l4_rej.iter().zip(seq_logits4.iter()).enumerate() {
            assert!((a - b).abs() <= 1e-5, "128x128 verify2 reject logit {i}: {a} vs {b}");
        }

        // Prefill2 (do_snap = 0)
        session.reset_state();
        let e_refs: Vec<&[f32]> = embs[0..2].iter().map(Vec::as_slice).collect();
        let p_refs = vec![None; 2];
        session.prefill_tokens_pair_batch(&e_refs, &p_refs, 0).unwrap();
        assert_eq!(session.step_token_argmax(&embs[2], None, 2).unwrap(), seq_ids[2]);
        assert_eq!(session.step_token_argmax(&embs[3], None, 3).unwrap(), seq_ids[3]);
        let l4_pre = session.step_token_logits(&embs[4], None, 4).unwrap();
        for (i, (&a, &b)) in l4_pre.iter().zip(seq_logits4.iter()).enumerate() {
            assert!((a - b).abs() <= 1e-5, "128x128 prefill2 logit {i}: {a} vs {b}");
        }

        // Verify M=3 and M=4 (128x128 register-resident DeltaNet + 128-dim GQA mtok)
        // across full accept, partial accept, and full reject + M=4 prefill.
        let seq_ids6: Vec<u32> = {
            session.reset_state();
            (0..6).map(|p| session.step_token_argmax(&embs[p], None, p).unwrap()).collect()
        };
        let embs8: Vec<Vec<f32>> = (0..8).map(|t| det_vec(cfg.hidden_size, 9000 + t as u64, 0.4)).collect();
        let seq_logits6 = {
            session.reset_state();
            for (p, emb) in embs8.iter().enumerate().take(6) {
                let _ = session.step_token_argmax(emb, None, p).unwrap();
            }
            session.step_token_logits(&embs8[6], None, 6).unwrap()
        };
        for (m, acc_cases) in [(3usize, vec![2usize, 1, 0]), (4usize, vec![3usize, 1, 0])] {
            for target_acc in acc_cases {
                session.reset_state();
                assert_eq!(session.step_token_argmax(&embs8[0], None, 0).unwrap(), seq_ids6[0]);
                let e_in: Vec<&[f32]> = (0..m).map(|i| if i <= target_acc { &embs8[1 + i][..] } else { &embs8[7][..] }).collect();
                let p_in = vec![None; m];
                let drafts: Vec<u32> = (0..(m - 1))
                    .map(|i| if i < target_acc { seq_ids6[1 + i] } else { (seq_ids6[1 + i] + 1) % cfg.vocab_size as u32 })
                    .collect();
                let (verified, accepted) = session.step_verify_m_tokens_argmax(&e_in, &p_in, 1, &drafts).unwrap();
                assert_eq!((accepted, verified), (target_acc, seq_ids6[1..=(1 + target_acc)].to_vec()));
                for pos in (2 + target_acc)..6 {
                    assert_eq!(session.step_token_argmax(&embs8[pos], None, pos).unwrap(), seq_ids6[pos]);
                }
                let l6 = session.step_token_logits(&embs8[6], None, 6).unwrap();
                for (i, (&a, &b)) in l6.iter().zip(seq_logits6.iter()).enumerate() {
                    assert!((a - b).abs() <= 1e-5, "128x128 M={m} acc={target_acc} pos6 logit {i}: {a} vs {b}");
                }
            }
        }
        session.reset_state();
        let e4_refs: Vec<&[f32]> = embs8[0..4].iter().map(Vec::as_slice).collect();
        let p4_refs = vec![None; 4];
        session.prefill_tokens_quad_batch(&e4_refs, &p4_refs, 0).unwrap();
        assert_eq!(session.step_token_argmax(&embs8[4], None, 4).unwrap(), seq_ids6[4]);
        assert_eq!(session.step_token_argmax(&embs8[5], None, 5).unwrap(), seq_ids6[5]);
        let l6_pre4 = session.step_token_logits(&embs8[6], None, 6).unwrap();
        for (i, (&a, &b)) in l6_pre4.iter().zip(seq_logits6.iter()).enumerate() {
            assert!((a - b).abs() <= 1e-5, "128x128 prefill4 logit {i}: {a} vs {b}");
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn fused_verify_m_and_draft_k_argmax_matches_sequential_exact() {
        let (model, mtp) = build_tiny_qwen4_and_mtp();
        let (vocab, h) = (model.config.vocab_size, model.config.hidden_size);
        let emb_f32 = det_vec(vocab * h, 6161, 0.45);
        let emb_spec = Qwen4QuantMatrixSpec {
            rows: vocab, cols: h, kind: Qwen4QuantKind::F32,
            raw_bytes: emb_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let mut session = MetalResidentQwen4Session::new(model).unwrap();
        session.attach_mtp(mtp).unwrap();
        session.attach_token_embd(emb_spec).unwrap();

        let tok_embs: Vec<Vec<f32>> = (0..8)
            .map(|t| { let r = (t * 7 + 3) % vocab; emb_f32[r * h..(r + 1) * h].to_vec() })
            .collect();
        let ple_embs: Vec<Vec<f32>> = (0..8).map(|t| det_vec(64, 7100 + t as u64, 0.35)).collect();

        let seq_ids: Vec<u32> = (0..6)
            .map(|p| session.step_token_argmax(&tok_embs[p], Some(&ple_embs[p]), p).unwrap())
            .collect();
        let seq_logits6 = session.step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6).unwrap();

        // Test M=3 with next_draft_k=2 AND M=4 with next_draft_k=3 across full accept,
        // partial accept, and full reject!
        let cases: &[(usize, usize, &[usize])] = &[
            (3, 2, &[2, 1, 0]),
            (4, 3, &[3, 2, 1, 0]),
        ];
        for &(m, next_k, acc_list) in cases {
            for &target_acc in acc_list {
                // 1) Fused single-MTLCommandBuffer verify_m + draft_k
                session.reset_state();
                assert_eq!(session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap(), seq_ids[0]);
                session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();

                let embs: Vec<&[f32]> = (0..m)
                    .map(|i| if i <= target_acc { &tok_embs[1 + i][..] } else { &tok_embs[7][..] })
                    .collect();
                let ples: Vec<Option<&[f32]>> = (0..m)
                    .map(|i| Some(if i <= target_acc { &ple_embs[1 + i][..] } else { &ple_embs[7][..] }))
                    .collect();
                let drafts: Vec<u32> = (0..(m - 1))
                    .map(|i| if i < target_acc { seq_ids[1 + i] } else { (seq_ids[1 + i] + 1) % vocab as u32 })
                    .collect();

                let (verified, accepted, next_drafts) = session
                    .step_verify_m_and_draft_k_argmax(&embs, &ples, 1, &drafts, next_k, 1)
                    .unwrap();
                assert_eq!(accepted, target_acc, "M={m} K={next_k} acc={target_acc}: accepted mismatch");
                assert_eq!(verified, seq_ids[1..=(1 + target_acc)], "M={m} K={next_k} acc={target_acc}: verified mismatch");
                assert_eq!(next_drafts.len(), next_k);

                // Continue sequentially after verify+rollback to verify trunk state exactness.
                for pos in (2 + target_acc)..6 {
                    assert_eq!(
                        session.step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos).unwrap(),
                        seq_ids[pos],
                        "M={m} K={next_k} acc={target_acc}: post-verify pos {pos} mismatch"
                    );
                }
                let logits6 = session.step_token_logits(&tok_embs[6], Some(&ple_embs[6]), 6).unwrap();
                for (i, (&a, &b)) in logits6.iter().zip(seq_logits6.iter()).enumerate() {
                    assert!((a - b).abs() <= 1e-5, "M={m} K={next_k} acc={target_acc}: pos6 logit {i}: {a} vs {b}");
                }

                // 2) Sequential reference for chained MTP drafts from exact verified tail.
                session.reset_state();
                let _ = session.step_token_argmax(&tok_embs[0], Some(&ple_embs[0]), 0).unwrap();
                session.step_mtp_prefill_only(&tok_embs[1], 0).unwrap();
                for pos in 1..=(1 + target_acc) {
                    let _ = session.step_token_argmax(&tok_embs[pos], Some(&ple_embs[pos]), pos).unwrap();
                }
                let mut ref_drafts = Vec::with_capacity(next_k);
                let mut cur_tok = verified[target_acc] as usize;
                for d in 0..next_k {
                    let d_tok = session
                        .step_mtp_draft_chain_argmax(&emb_f32[cur_tok * h..(cur_tok + 1) * h], 1 + d, d > 0)
                        .unwrap();
                    ref_drafts.push(d_tok);
                    cur_tok = d_tok as usize;
                }
                assert_eq!(
                    next_drafts, ref_drafts,
                    "M={m} K={next_k} acc={target_acc}: chained next_drafts mismatch"
                );
            }
        }
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(unsafe_code)]
mod splitkv_tests {
    use crate::metal_gpu_exec::imp::{
        MtlSize, check_command_buffer_status, compile_library, create_shared_f32_buffer,
        create_shared_u8_buffer, pipeline_from_library, read_shared_output_buffer,
    };
    use crate::metal_qwen4_2tok_msl::MSL_QWEN4_2TOK_KERNELS;
    use crate::metal_qwen4_mtp::metal_imp::Q4mGqaMTokParams;
    use crate::metal_qwen4_resident::imp::{
        alloc_zeroed_buf, encode_dispatch, memory_barrier, mtl_sz,
    };
    use crate::metal_qwen4_resident_msl::MSL_QWEN4_ARCH_KERNELS;
    use crate::metal_qwen4_resident_types::gpu_params::Q4aGqaParams;
    use core::ffi::c_void;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_metal::{MTLCommandBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice};

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits & 0x007f_ffff) >> 13;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn f16_bits_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = (h >> 10) & 0x1f;
        let mant = u32::from(h & 0x03ff);
        if exp == 0 {
            f32::from_bits(sign)
        } else {
            f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
        }
    }

    #[test]
    fn splitkv_half4_matches_exact_online_softmax_at_pos_300() -> Result<(), String> {
        let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
        let queue = device.newCommandQueue().ok_or("no Metal queue")?;
        let lib2 = compile_library(&device, MSL_QWEN4_2TOK_KERNELS).map_err(|e| format!("{e}"))?;
        let liba = compile_library(&device, MSL_QWEN4_ARCH_KERNELS).map_err(|e| format!("{e}"))?;
        let p_s1 = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_splitkv_stage1")
            .map_err(|e| format!("{e}"))?;
        let p_s1_grp = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_splitkv_grouped_stage1")
            .map_err(|e| format!("{e}"))?;
        let p_rd = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_splitkv_reduce")
            .map_err(|e| format!("{e}"))?;
        let p_mtok = pipeline_from_library(&device, &lib2, "tv_q4m_gqa_decode_attn_mtok")
            .map_err(|e| format!("{e}"))?;
        let p_m1 = pipeline_from_library(&device, &liba, "tv_q4r_gqa_decode_attn_gated")
            .map_err(|e| format!("{e}"))?;

        let (nq, nkv, hd, max_seq, pos0, m_tok) =
            (4usize, 2usize, 256usize, 320usize, 300usize, 3usize);
        let q_stride = nq * hd;
        let mut q_rot = vec![0.0f32; m_tok * q_stride];
        let mut q_gate = vec![0.0f32; m_tok * q_stride];
        for (i, v) in q_rot.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 97) as f32 - 48.0) * 0.025;
        }
        for (i, v) in q_gate.iter_mut().enumerate() {
            *v = (((i * 13 + 7) % 89) as f32 - 44.0) * 0.03;
        }
        let kv_elems = nkv * max_seq * hd;
        let (mut k_bytes, mut v_bytes) = (vec![0u8; kv_elems * 2], vec![0u8; kv_elems * 2]);
        let (mut k_ref, mut v_ref) = (vec![0.0f32; kv_elems], vec![0.0f32; kv_elems]);
        for i in 0..kv_elems {
            let kf = f32_to_f16_bits((((i * 29 + 5) % 101) as f32 - 50.0) * 0.02);
            let vf = f32_to_f16_bits((((i * 31 + 11) % 103) as f32 - 51.0) * 0.02);
            k_bytes[2 * i..2 * i + 2].copy_from_slice(&kf.to_le_bytes());
            v_bytes[2 * i..2 * i + 2].copy_from_slice(&vf.to_le_bytes());
            k_ref[i] = f16_bits_to_f32(kf);
            v_ref[i] = f16_bits_to_f32(vf);
        }

        let b_q = create_shared_f32_buffer(&device, &q_rot).map_err(|e| format!("{e}"))?;
        let b_g = create_shared_f32_buffer(&device, &q_gate).map_err(|e| format!("{e}"))?;
        let b_k = create_shared_u8_buffer(&device, &k_bytes).map_err(|e| format!("{e}"))?;
        let b_v = create_shared_u8_buffer(&device, &v_bytes).map_err(|e| format!("{e}"))?;
        let b_sm = alloc_zeroed_buf(&device, m_tok * nq * 16 * 4)?;
        let b_sl = alloc_zeroed_buf(&device, m_tok * nq * 16 * 4)?;
        let b_so = alloc_zeroed_buf(&device, m_tok * q_stride * 16 * 4)?;
        let b_out_sp = alloc_zeroed_buf(&device, m_tok * q_stride * 4)?;
        let b_out_grp = alloc_zeroed_buf(&device, m_tok * q_stride * 4)?;
        let b_out_mt = alloc_zeroed_buf(&device, m_tok * q_stride * 4)?;
        let b_out_m1 = alloc_zeroed_buf(&device, q_stride * 4)?;

        let p3 = Q4mGqaMTokParams {
            num_q_heads: nq as u32,
            num_kv_heads: nkv as u32,
            head_dim: hd as u32,
            rotary_dim: 64,
            pos0: pos0 as u32,
            max_seq_len: max_seq as u32,
            fused_q_gate: 1,
            eps: 1e-6,
            rope_theta: 1e6,
            q_full_stride_elems: (2 * q_stride) as u32,
            kv_stride_elems: (nkv * hd) as u32,
            q_stride_elems: q_stride as u32,
            m_tokens: m_tok as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let p1 = Q4aGqaParams {
            num_q_heads: nq as u32,
            num_kv_heads: nkv as u32,
            head_dim: hd as u32,
            rotary_dim: 64,
            pos: pos0 as u32,
            max_seq_len: max_seq as u32,
            fused_q_gate: 1,
            eps: 1e-6,
            rope_theta: 1e6,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        let cb = queue.commandBuffer().ok_or("no cmd buf")?;
        // SAFETY: valid Metal command buffer creating a compute encoder.
        let enc: Retained<AnyObject> = unsafe { msg_send![&*cb, computeCommandEncoder] };
        let p3_ptr = core::ptr::from_ref(&p3).cast::<c_void>();
        let p3_sz = core::mem::size_of::<Q4mGqaMTokParams>();
        encode_dispatch(
            &enc,
            &p_s1,
            &[&b_q, &b_k, &b_v, &b_sm, &b_sl, &b_so],
            Some((p3_ptr, p3_sz, 6)),
            MtlSize {
                width: nq,
                height: 16,
                depth: m_tok,
            },
            mtl_sz(128, 1),
        );
        memory_barrier(&enc);
        encode_dispatch(
            &enc,
            &p_rd,
            &[&b_sm, &b_sl, &b_so, &b_g, &b_out_sp],
            Some((p3_ptr, p3_sz, 5)),
            mtl_sz(nq, m_tok),
            mtl_sz(128, 1),
        );
        memory_barrier(&enc);
        encode_dispatch(
            &enc,
            &p_s1_grp,
            &[&b_q, &b_k, &b_v, &b_sm, &b_sl, &b_so],
            Some((p3_ptr, p3_sz, 6)),
            MtlSize {
                width: nkv * (nq / nkv).div_ceil(8),
                height: 16,
                depth: m_tok,
            },
            mtl_sz(256, 1),
        );
        memory_barrier(&enc);
        encode_dispatch(
            &enc,
            &p_rd,
            &[&b_sm, &b_sl, &b_so, &b_g, &b_out_grp],
            Some((p3_ptr, p3_sz, 5)),
            mtl_sz(nq, m_tok),
            mtl_sz(128, 1),
        );
        encode_dispatch(
            &enc,
            &p_mtok,
            &[&b_q, &b_g, &b_k, &b_v, &b_out_mt],
            Some((p3_ptr, p3_sz, 5)),
            mtl_sz(nq, 1),
            mtl_sz(128, 1),
        );
        encode_dispatch(
            &enc,
            &p_m1,
            &[&b_q, &b_g, &b_k, &b_v, &b_out_m1],
            Some((
                core::ptr::from_ref(&p1).cast::<c_void>(),
                core::mem::size_of::<Q4aGqaParams>(),
                5,
            )),
            mtl_sz(nq, 1),
            mtl_sz(128, 1),
        );
        // SAFETY: valid compute encoder ending encoding.
        let _: () = unsafe { msg_send![&*enc, endEncoding] };
        cb.commit();
        cb.waitUntilCompleted();
        check_command_buffer_status(&cb).map_err(|e| format!("{e}"))?;

        let out_sp =
            read_shared_output_buffer(&b_out_sp, m_tok * q_stride).map_err(|e| format!("{e}"))?;
        let out_grp =
            read_shared_output_buffer(&b_out_grp, m_tok * q_stride).map_err(|e| format!("{e}"))?;
        let out_mt =
            read_shared_output_buffer(&b_out_mt, m_tok * q_stride).map_err(|e| format!("{e}"))?;
        let out_m1 = read_shared_output_buffer(&b_out_m1, q_stride).map_err(|e| format!("{e}"))?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        for m in 0..m_tok {
            let seq_len = pos0 + m + 1;
            for qh in 0..nq {
                let kvh = qh / (nq / nkv);
                let qb = m * q_stride + qh * hd;
                let mut scores = vec![0.0f32; seq_len];
                let mut mx = f32::NEG_INFINITY;
                for (t, sc) in scores.iter_mut().enumerate().take(seq_len) {
                    let kb = (kvh * max_seq + t) * hd;
                    let s: f32 =
                        (0..hd).map(|d| q_rot[qb + d] * k_ref[kb + d]).sum::<f32>() * scale;
                    *sc = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let denom: f32 = scores.iter().map(|&s| (s - mx).exp()).sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for t in 0..seq_len {
                        acc += (scores[t] - mx).exp() * v_ref[(kvh * max_seq + t) * hd + d];
                    }
                    let gate = 1.0f32 / (1.0f32 + (-q_gate[qb + d]).exp());
                    let cpu_val = (acc / denom) * gate;
                    assert!(
                        (out_sp[qb + d] - cpu_val).abs() <= 1e-4
                            && (out_grp[qb + d] - cpu_val).abs() <= 1e-4,
                        "splitkv/grouped vs cpu mismatch"
                    );
                    assert!(
                        (out_sp[qb + d] - out_mt[qb + d]).abs() <= 1e-4,
                        "splitkv vs mtok mismatch"
                    );
                    if m == 0 {
                        assert!(
                            (out_m1[qh * hd + d] - cpu_val).abs() <= 1e-4,
                            "m1 half4 vs cpu mismatch"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
