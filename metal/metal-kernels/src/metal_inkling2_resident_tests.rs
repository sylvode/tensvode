#![allow(clippy::unwrap_used)]
use super::*;

#[test]
fn config_computes_effective_layer_count_for_3_pass_loop() {
    let cfg = Inkling2ResidentConfig {
        block_count: 24,
        loop_start: 6,
        loop_end: 18,
        loop_count: 3,
        loop_gate_rank: 64,
        attn_res_block_size: 6,
        n_embd: 2304,
        n_ff_exp: 1152,
        n_expert: 128,
        n_expert_used: 8,
        n_head: 24,
        n_head_kv: 8,
        head_dim: 128,
        d_rel: 16,
        rel_extent: 1024,
        sliding_window: 1024,
        shortconv_l_cache: 4,
        vocab_size_unpadded: 200_058,
        max_seq_len: 4096,
        rms_norm_eps: 1e-6,
        qk_clip: 22.627_417,
        rel_clip: 8.0,
        log_scale_floor: 8192,
        log_scale_alpha: 0.1,
        expert_weights_scale: 8.0,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        final_logit_softcapping: 30.0,
    };
    assert_eq!(cfg.effective_layer_count(), 48);
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn apple_silicon_compiles_all_20_inkling2_kernels_and_runs_looped_step() {
    // Minimal valid 4-layer (1 prelude + 2 core x 2 passes + 1 postlude = 6 effective layers) model.
    let cfg = Inkling2ResidentConfig {
        block_count: 4,
        loop_start: 1,
        loop_end: 3,
        loop_count: 2,
        loop_gate_rank: 8,
        attn_res_block_size: 1,
        n_embd: 64,
        n_ff_exp: 64,
        n_expert: 4,
        n_expert_used: 2,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 32,
        d_rel: 8,
        rel_extent: 16,
        sliding_window: 16,
        shortconv_l_cache: 4,
        vocab_size_unpadded: 32,
        max_seq_len: 32,
        rms_norm_eps: 1e-6,
        qk_clip: 22.627_417,
        rel_clip: 8.0,
        log_scale_floor: 8192,
        log_scale_alpha: 0.1,
        expert_weights_scale: 8.0,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        final_logit_softcapping: 30.0,
    };
    let q8_mat = |rows: usize, cols: usize| vec![0_u8; rows * cols.div_ceil(32) * 34];
    let nvfp4_slab =
        |exps: usize, rows: usize, cols: usize| vec![0_u8; exps * rows * cols.div_ceil(64) * 36];
    let mut layers = Vec::new();
    for i in 0..4 {
        let is_swa = i != 3;
        layers.push(Inkling2LayerUpload {
            is_swa,
            attn_res_query: if i > 0 {
                Some(vec![0.01_f32; if is_swa { 64 } else { 192 }])
            } else {
                None
            },
            attn_norm_swa: if is_swa {
                Some(vec![1.0_f32; 64])
            } else {
                None
            },
            attn_q_inp_norm: if !is_swa {
                Some(vec![1.0_f32; 64])
            } else {
                None
            },
            attn_k_inp_norm: if !is_swa {
                Some(vec![1.0_f32; 64])
            } else {
                None
            },
            attn_v_inp_norm: if !is_swa {
                Some(vec![1.0_f32; 64])
            } else {
                None
            },
            attn_k_conv_proj: if !is_swa {
                Some(vec![0.0_f32; 4 * 64])
            } else {
                None
            },
            attn_v_conv_proj: if !is_swa {
                Some(vec![0.0_f32; 4 * 64])
            } else {
                None
            },
            wq_q8: q8_mat(64, 64),
            wk_q8: q8_mat(32, 64),
            wv_q8: q8_mat(32, 64),
            wo_q8: q8_mat(64, 64),
            wqkv_gate_q8: q8_mat(64, 64),
            attn_rel_q8: q8_mat(16, 64),
            attn_sink_proj: vec![0.0_f32; 2 * 64],
            attn_q_clip: vec![1.0_f32; 64],
            attn_rel_clip: vec![1.0_f32; 16],
            attn_rel_bias: vec![0.0_f32; 16 * 8],
            attn_k_conv: vec![0.0_f32; 32 * 4],
            attn_v_conv: vec![0.0_f32; 32 * 4],
            attn_post_conv: vec![0.0_f32; 64 * 4],
            ffn_res_query: vec![0.01_f32; 64],
            ffn_norm: vec![1.0_f32; 64],
            ffn_gate_inp: vec![0.01_f32; 4 * 64],
            exp_probs_b: Some(vec![0.0_f32; 4]),
            ffn_gate_up_kind: Ink2MoeQuantKind::Nvfp4,
            ffn_gate_up_bytes: nvfp4_slab(4, 128, 64),
            ffn_gate_up_scales: vec![1.0_f32; 4],
            ffn_down_kind: Ink2MoeQuantKind::Nvfp4,
            ffn_down_bytes: nvfp4_slab(4, 64, 64),
            ffn_down_scales: vec![1.0_f32; 4],
            ffn_post_conv: vec![0.0_f32; 64 * 4],
        });
    }
    let mut loop_layers = Vec::new();
    for _ in 1..3 {
        loop_layers.push(Inkling2LoopLayerUpload {
            msg_query: vec![0.01_f32; 4 * 64],
            ctrl_down: [
                vec![0.0_f32; 8 * 128],
                vec![0.0_f32; 8 * 128],
                vec![0.0_f32; 8 * 128],
                vec![0.0_f32; 8 * 128],
            ],
            ctrl_gain: [
                vec![0.0_f32; 64 * 8],
                vec![0.0_f32; 64 * 8],
                vec![0.0_f32; 64 * 8],
                vec![0.0_f32; 64 * 8],
            ],
            ctrl_forget: [
                vec![0.0_f32; 64 * 8],
                vec![0.0_f32; 64 * 8],
                vec![0.0_f32; 64 * 8],
                vec![0.0_f32; 64 * 8],
            ],
        });
    }
    let upload = Inkling2ModelUpload {
        config: cfg,
        token_embd_q8: q8_mat(32, 64),
        token_embd_norm: vec![1.0_f32; 64],
        output_weight_q8: q8_mat(32, 64),
        output_norm: vec![1.0_f32; 64],
        output_res_query: vec![0.01_f32; 64],
        layers,
        loop_layers,
    };
    let mut sess = MetalResidentInkling2Session::new(upload).unwrap();
    sess.prefill_tokens_batch(&[1, 2, 3]).unwrap();
    assert_eq!(sess.seq_pos(), 3);
    let tok = sess.step_token_argmax(4).unwrap();
    assert!(tok < 32);
    assert_eq!(sess.seq_pos(), 4);

    // Verify batched M=4 parity against sequential step_token_argmax + lossless rollback.
    sess.reset_state();
    let seq_toks = [1_u32, 5, 9, 13];
    let mut expected = Vec::new();
    for &t in &seq_toks {
        expected.push(sess.step_token_argmax(t).unwrap());
    }
    sess.reset_state();
    let batched = sess.verify_tokens_batch(&seq_toks, true, true).unwrap();
    assert_eq!(batched, expected, "batched M=4 verify must match AR");
    assert_eq!(
        sess.seq_pos(),
        0,
        "verify must not advance seq_pos before commit"
    );

    // Rollback to accepted=2, then diverge with token 20 and compare with fresh AR run.
    sess.commit_verified_batch(2).unwrap();
    assert_eq!(sess.seq_pos(), 2);
    let after_rollback = sess.step_token_argmax(20).unwrap();

    sess.reset_state();
    let _ = sess.step_token_argmax(1).unwrap();
    let _ = sess.step_token_argmax(5).unwrap();
    let fresh_ref = sess.step_token_argmax(20).unwrap();
    assert_eq!(
        after_rollback, fresh_ref,
        "rollback must restore exact conv/KV state"
    );
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn apple_silicon_tiled_prefill_and_lcp_checkpoint_match_verify_and_ar() {
    // Non-trivial deterministic weights exercising SWA + Global layers, loop controllers,
    // NVFP4 + Q5_K gate_up, NVFP4 + Q8_0 down, SWA ring wrap-around, and LCP rollback.
    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (self.0 >> 32) as u32
        }
        fn f32s(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len)
                .map(|_| {
                    let u = (self.next_u32() as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        }
        fn q8(&mut self, rows: usize, cols: usize) -> Vec<u8> {
            let blocks = cols.div_ceil(32);
            let mut out = vec![0_u8; rows * blocks * 34];
            for r in 0..rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * 34;
                    out[off] = 0x00;
                    out[off + 1] = 0x24;
                    for j in 0..32 {
                        let v = ((self.next_u32() % 25) as i8) - 12;
                        out[off + 2 + j] = v as u8;
                    }
                }
            }
            out
        }
        fn nvfp4(&mut self, exps: usize, rows: usize, cols: usize) -> Vec<u8> {
            let blocks = cols.div_ceil(64);
            let mut out = vec![0_u8; exps * rows * blocks * 36];
            for chunk in out.chunks_exact_mut(36) {
                for s in &mut chunk[0..4] {
                    *s = 0x20 + (self.next_u32() % 8) as u8;
                }
                for q in &mut chunk[4..36] {
                    *q = (self.next_u32() & 0xFF) as u8;
                }
            }
            out
        }
        fn q5k(&mut self, exps: usize, rows: usize, cols: usize) -> Vec<u8> {
            let blocks = cols.div_ceil(256);
            let mut out = vec![0_u8; exps * rows * blocks * 176];
            for chunk in out.chunks_exact_mut(176) {
                chunk[0] = 0x00;
                chunk[1] = 0x20;
                chunk[2] = 0x00;
                chunk[3] = 0x1C;
                for b in &mut chunk[4..16] {
                    *b = (self.next_u32() % 16) as u8;
                }
                for b in &mut chunk[16..176] {
                    *b = (self.next_u32() & 0xFF) as u8;
                }
            }
            out
        }
    }
    let mut rng = Rng(0x5EED_1234_ABCD_9876);

    let cfg = Inkling2ResidentConfig {
        block_count: 4,
        loop_start: 1,
        loop_end: 3,
        loop_count: 2,
        loop_gate_rank: 8,
        attn_res_block_size: 2,
        n_embd: 64,
        n_ff_exp: 64,
        n_expert: 8,
        n_expert_used: 3,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 32,
        d_rel: 8,
        rel_extent: 16,
        sliding_window: 16,
        shortconv_l_cache: 4,
        vocab_size_unpadded: 64,
        max_seq_len: 256,
        rms_norm_eps: 1e-6,
        qk_clip: 22.627_417,
        rel_clip: 8.0,
        log_scale_floor: 32,
        log_scale_alpha: 0.1,
        expert_weights_scale: 8.0,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        final_logit_softcapping: 30.0,
    };

    let mut layers = Vec::new();
    for i in 0..4 {
        let is_swa = i != 3;
        let use_q5_q8 = i == 3;
        layers.push(Inkling2LayerUpload {
            is_swa,
            attn_res_query: if i > 0 {
                Some(rng.f32s(if is_swa { 64 } else { 192 }, 0.2))
            } else {
                None
            },
            attn_norm_swa: if is_swa {
                Some(rng.f32s(64, 1.0))
            } else {
                None
            },
            attn_q_inp_norm: if !is_swa {
                Some(rng.f32s(64, 1.0))
            } else {
                None
            },
            attn_k_inp_norm: if !is_swa {
                Some(rng.f32s(64, 1.0))
            } else {
                None
            },
            attn_v_inp_norm: if !is_swa {
                Some(rng.f32s(64, 1.0))
            } else {
                None
            },
            attn_k_conv_proj: if !is_swa {
                Some(rng.f32s(4 * 64, 0.15))
            } else {
                None
            },
            attn_v_conv_proj: if !is_swa {
                Some(rng.f32s(4 * 64, 0.15))
            } else {
                None
            },
            wq_q8: rng.q8(64, 64),
            wk_q8: rng.q8(32, 64),
            wv_q8: rng.q8(32, 64),
            wo_q8: rng.q8(64, 64),
            wqkv_gate_q8: rng.q8(64, 64),
            attn_rel_q8: rng.q8(16, 64),
            attn_sink_proj: rng.f32s(2 * 64, 0.1),
            attn_q_clip: vec![1.0_f32; 64],
            attn_rel_clip: vec![1.0_f32; 16],
            attn_rel_bias: rng.f32s(16 * 8, 0.1),
            attn_k_conv: rng.f32s(32 * 4, 0.15),
            attn_v_conv: rng.f32s(32 * 4, 0.15),
            attn_post_conv: rng.f32s(64 * 4, 0.15),
            ffn_res_query: rng.f32s(64, 0.2),
            ffn_norm: rng.f32s(64, 1.0),
            ffn_gate_inp: rng.f32s(8 * 64, 0.3),
            exp_probs_b: Some(rng.f32s(8, 0.05)),
            ffn_gate_up_kind: if use_q5_q8 {
                Ink2MoeQuantKind::Q5K
            } else {
                Ink2MoeQuantKind::Nvfp4
            },
            ffn_gate_up_bytes: if use_q5_q8 {
                rng.q5k(8, 128, 64)
            } else {
                rng.nvfp4(8, 128, 64)
            },
            ffn_gate_up_scales: vec![0.25_f32; 8],
            ffn_down_kind: if use_q5_q8 {
                Ink2MoeQuantKind::Q80
            } else {
                Ink2MoeQuantKind::Nvfp4
            },
            ffn_down_bytes: if use_q5_q8 {
                rng.q8(8 * 64, 64)
            } else {
                rng.nvfp4(8, 64, 64)
            },
            ffn_down_scales: vec![0.25_f32; 8],
            ffn_post_conv: rng.f32s(64 * 4, 0.15),
        });
    }
    let mut loop_layers = Vec::new();
    for _ in 1..3 {
        loop_layers.push(Inkling2LoopLayerUpload {
            msg_query: rng.f32s(4 * 64, 0.2),
            ctrl_down: [
                rng.f32s(8 * 128, 0.1),
                rng.f32s(8 * 128, 0.1),
                rng.f32s(8 * 128, 0.1),
                rng.f32s(8 * 128, 0.1),
            ],
            ctrl_gain: [
                rng.f32s(64 * 8, 0.1),
                rng.f32s(64 * 8, 0.1),
                rng.f32s(64 * 8, 0.1),
                rng.f32s(64 * 8, 0.1),
            ],
            ctrl_forget: [
                rng.f32s(64 * 8, 0.1),
                rng.f32s(64 * 8, 0.1),
                rng.f32s(64 * 8, 0.1),
                rng.f32s(64 * 8, 0.1),
            ],
        });
    }
    let upload = Inkling2ModelUpload {
        config: cfg,
        token_embd_q8: rng.q8(64, 64),
        token_embd_norm: rng.f32s(64, 1.0),
        output_weight_q8: rng.q8(64, 64),
        output_norm: rng.f32s(64, 1.0),
        output_res_query: rng.f32s(64, 0.2),
        layers,
        loop_layers,
    };

    let mut sess = MetalResidentInkling2Session::new(upload).unwrap();
    let prompt: Vec<u32> = (0..73).map(|i| ((i * 17 + 3) % 64) as u32).collect();

    // 1) Reference: verify_tokens_batch(8) + commit_verified_batch + 4 AR steps.
    for chunk in prompt.chunks(8) {
        let _ = sess.verify_tokens_batch(chunk, false, false).unwrap();
        sess.commit_verified_batch(chunk.len()).unwrap();
    }
    assert_eq!(sess.seq_pos(), prompt.len());
    let mut ref_out = Vec::new();
    let mut tok = 11_u32;
    for _ in 0..4 {
        tok = sess.step_token_argmax(tok).unwrap();
        ref_out.push(tok);
    }

    // 2) Tiled prefill (`prefill_tile` in `prefill_tile_size()` chunks across 73 tokens > sliding_window=16!) + 4 AR steps.
    sess.reset_state();
    let tile = sess.prefill_tile_size();
    for chunk in prompt.chunks(tile) {
        sess.prefill_tile(chunk, true).unwrap();
    }
    assert_eq!(sess.seq_pos(), prompt.len());
    let mut tiled_out = Vec::new();
    tok = 11_u32;
    for _ in 0..4 {
        tok = sess.step_token_argmax(tok).unwrap();
        tiled_out.push(tok);
    }
    assert_eq!(
        tiled_out, ref_out,
        "tiled B=73 prefill must match M=8 verify+commit exactly across SWA wrap-around"
    );

    // 3) LCP Checkpoint save at pos=45, decode 35 tokens past SWA wrap-around, restore to 45,
    //    prefill divergent suffix, and verify exact argmax parity vs fresh prefill!
    sess.reset_state();
    let prefix = &prompt[..45];
    sess.prefill_tile(prefix, false).unwrap();
    let mut ckpt: Option<Inkling2PrefixCheckpoint> = None;
    sess.save_prefix_checkpoint(&mut ckpt, None).unwrap();
    let ckpt = ckpt.unwrap();
    assert_eq!(ckpt.pos(), 45);

    // Advance 35 tokens past checkpoint (> 2x sliding_window=16!) to aggressively overwrite SWA ring.
    let mut cur = 7_u32;
    for _ in 0..35 {
        cur = sess.step_token_argmax(cur).unwrap();
    }
    assert_eq!(sess.seq_pos(), 80);

    // Restore checkpoint to pos=45, prefill 19 divergent tokens, then generate 4 tokens.
    let restored_pos = sess.restore_prefix_checkpoint(&ckpt, None).unwrap();
    assert_eq!(restored_pos, 45);
    assert_eq!(sess.seq_pos(), 45);
    let suffix: Vec<u32> = (0..19).map(|i| ((i * 29 + 5) % 64) as u32).collect();
    sess.prefill_tile(&suffix, false).unwrap();
    let mut lcp_out = Vec::new();
    cur = 23_u32;
    for _ in 0..4 {
        cur = sess.step_token_argmax(cur).unwrap();
        lcp_out.push(cur);
    }

    // Fresh reference from scratch on [prefix, suffix].
    sess.reset_state();
    let mut full = Vec::with_capacity(prefix.len() + suffix.len());
    full.extend_from_slice(prefix);
    full.extend_from_slice(&suffix);
    sess.prefill_tile(&full, false).unwrap();
    let mut fresh_out = Vec::new();
    cur = 23_u32;
    for _ in 0..4 {
        cur = sess.step_token_argmax(cur).unwrap();
        fresh_out.push(cur);
    }
    assert_eq!(
        lcp_out, fresh_out,
        "LCP checkpoint restore across SWA wrap-around must match fresh prefill bit-for-bit"
    );
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[test]
fn apple_silicon_splitkv_flash_decode_matches_reference_at_1280_ctx() {
    struct SplitRng(u64);
    impl SplitRng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 32) as u32
        }
        fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let u = (self.next_u32() as f32) / (u32::MAX as f32);
                    (u * 2.0 - 1.0) * scale
                })
                .collect()
        }
        fn q8(&mut self, rows: usize, cols: usize) -> Vec<u8> {
            let blocks = cols / 32;
            let mut out = vec![0_u8; rows * blocks * 34];
            for r in 0..rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * 34;
                    out[off..off + 2].copy_from_slice(&0x2900_u16.to_le_bytes());
                    for j in 0..32 {
                        let q = ((self.next_u32() % 21) as i8) - 10;
                        out[off + 2 + j] = q as u8;
                    }
                }
            }
            out
        }
        fn nvfp4(&mut self, rows: usize, cols: usize) -> Vec<u8> {
            let blocks = cols / 64;
            let mut out = vec![0_u8; rows * blocks * 36];
            for r in 0..rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * 36;
                    for s in 0..4 {
                        out[off + s] = 0x38;
                    }
                    for j in 0..32 {
                        out[off + 4 + j] = (self.next_u32() & 0xFF) as u8;
                    }
                }
            }
            out
        }
    }
    let mut rng = SplitRng(0x517_C0DE_1280);
    let cfg = Inkling2ResidentConfig {
        n_embd: 64,
        n_head: 8,
        n_head_kv: 1, // 8:1 GQA matching Inkling-2-Mini ratio
        head_dim: 64,
        d_rel: 16,
        rel_extent: 64,
        sliding_window: 16,
        shortconv_l_cache: 4,
        n_expert: 8,
        n_expert_used: 2,
        n_ff_exp: 64,
        vocab_size_unpadded: 64,
        block_count: 2,
        loop_start: 1,
        loop_end: 2,
        loop_count: 2,
        loop_gate_rank: 16,
        attn_res_block_size: 2,
        max_seq_len: 2048,
        rms_norm_eps: 1e-6,
        qk_clip: 22.627_417,
        rel_clip: 8.0,
        log_scale_alpha: 0.1,
        log_scale_floor: 32,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        expert_weights_scale: 8.0,
        final_logit_softcapping: 30.0,
    };

    let mut layers = Vec::new();
    for ip in 0..2 {
        let is_swa = ip == 0;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let r_dim = cfg.n_head * cfg.d_rel;
        let rel_rows = if is_swa {
            cfg.sliding_window
        } else {
            cfg.rel_extent
        };
        layers.push(Inkling2LayerUpload {
            is_swa,
            attn_res_query: if ip == 0 {
                None
            } else {
                Some(rng.f32s(if is_swa { 64 } else { 3 * 64 }, 0.2))
            },
            attn_norm_swa: if is_swa {
                Some(rng.f32s(64, 1.0))
            } else {
                None
            },
            attn_q_inp_norm: if is_swa {
                None
            } else {
                Some(rng.f32s(64, 1.0))
            },
            attn_k_inp_norm: if is_swa {
                None
            } else {
                Some(rng.f32s(64, 1.0))
            },
            attn_v_inp_norm: if is_swa {
                None
            } else {
                Some(rng.f32s(64, 1.0))
            },
            attn_k_conv_proj: if is_swa {
                None
            } else {
                Some(rng.f32s(cfg.shortconv_l_cache * cfg.n_head_kv * 64, 0.2))
            },
            attn_v_conv_proj: if is_swa {
                None
            } else {
                Some(rng.f32s(cfg.shortconv_l_cache * cfg.n_head_kv * 64, 0.2))
            },
            wq_q8: rng.q8(q_dim, 64),
            wk_q8: rng.q8(kv_dim, 64),
            wv_q8: rng.q8(kv_dim, 64),
            wo_q8: rng.q8(64, q_dim),
            wqkv_gate_q8: rng.q8(q_dim, 64),
            attn_rel_q8: rng.q8(r_dim, 64),
            attn_sink_proj: rng.f32s(cfg.n_head * 64, 0.1),
            attn_q_clip: vec![1.0_f32; q_dim],
            attn_rel_clip: vec![1.0_f32; r_dim],
            attn_rel_bias: rng.f32s(rel_rows * cfg.d_rel, 0.1),
            attn_k_conv: rng.f32s(kv_dim * cfg.shortconv_l_cache, 0.2),
            attn_v_conv: rng.f32s(kv_dim * cfg.shortconv_l_cache, 0.2),
            attn_post_conv: rng.f32s(64 * cfg.shortconv_l_cache, 0.2),
            ffn_res_query: rng.f32s(64, 0.2),
            ffn_norm: rng.f32s(64, 1.0),
            ffn_gate_inp: rng.f32s(cfg.n_expert * 64, 0.2),
            exp_probs_b: Some(rng.f32s(cfg.n_expert, 0.1)),
            ffn_gate_up_kind: Ink2MoeQuantKind::Nvfp4,
            ffn_gate_up_bytes: rng.nvfp4(cfg.n_expert * 2 * cfg.n_ff_exp, 64),
            ffn_gate_up_scales: vec![0.1_f32; cfg.n_expert],
            ffn_down_kind: Ink2MoeQuantKind::Nvfp4,
            ffn_down_bytes: rng.nvfp4(cfg.n_expert * 64, cfg.n_ff_exp),
            ffn_down_scales: vec![0.1_f32; cfg.n_expert],
            ffn_post_conv: rng.f32s(64 * cfg.shortconv_l_cache, 0.2),
        });
    }
    let loop_layers = vec![Inkling2LoopLayerUpload {
        msg_query: rng.f32s(4 * 64, 0.2),
        ctrl_down: [
            rng.f32s(16 * 128, 0.1),
            rng.f32s(16 * 128, 0.1),
            rng.f32s(16 * 128, 0.1),
            rng.f32s(16 * 128, 0.1),
        ],
        ctrl_gain: [
            rng.f32s(64 * 16, 0.1),
            rng.f32s(64 * 16, 0.1),
            rng.f32s(64 * 16, 0.1),
            rng.f32s(64 * 16, 0.1),
        ],
        ctrl_forget: [
            rng.f32s(64 * 16, 0.1),
            rng.f32s(64 * 16, 0.1),
            rng.f32s(64 * 16, 0.1),
            rng.f32s(64 * 16, 0.1),
        ],
    }];

    let upload = Inkling2ModelUpload {
        config: cfg,
        token_embd_q8: rng.q8(64, 64),
        token_embd_norm: rng.f32s(64, 1.0),
        output_weight_q8: rng.q8(64, 64),
        output_norm: rng.f32s(64, 1.0),
        output_res_query: rng.f32s(64, 0.2),
        layers,
        loop_layers,
    };

    let mut sess = MetalResidentInkling2Session::new(upload).unwrap();
    let prompt: Vec<u32> = (0..1280).map(|i| ((i * 19 + 7) % 64) as u32).collect();
    let tile = sess.prefill_tile_size();
    for chunk in prompt.chunks(tile) {
        sess.prefill_tile(chunk, false).unwrap();
    }
    assert_eq!(sess.seq_pos(), 1280);
    let mut ckpt: Option<Inkling2PrefixCheckpoint> = None;
    sess.save_prefix_checkpoint(&mut ckpt, None).unwrap();
    let ckpt = ckpt.unwrap();

    // A) Reference single-TG attention at pos=1280 (M=1 AR + M=4 verify).
    sess.set_splitkv_min_len_for_test(usize::MAX);
    let mut ref_ar = Vec::new();
    let mut tok = 5_u32;
    for _ in 0..4 {
        tok = sess.step_token_argmax(tok).unwrap();
        ref_ar.push(tok);
    }
    sess.restore_prefix_checkpoint(&ckpt, None).unwrap();
    let ref_v = sess
        .verify_tokens_batch(&[5, 11, 23, 37], true, false)
        .unwrap();

    // B) Multi-split GQA-Grouped Split-KV FlashDecoding at pos=1280 (n_splits >= 8!).
    sess.restore_prefix_checkpoint(&ckpt, None).unwrap();
    sess.set_splitkv_min_len_for_test(1024);
    let mut split_ar = Vec::new();
    tok = 5_u32;
    for _ in 0..4 {
        tok = sess.step_token_argmax(tok).unwrap();
        split_ar.push(tok);
    }
    sess.restore_prefix_checkpoint(&ckpt, None).unwrap();
    let split_v = sess
        .verify_tokens_batch(&[5, 11, 23, 37], true, false)
        .unwrap();

    assert_eq!(
        split_ar, ref_ar,
        "Split-KV M=1 AR decode at pos=1280 must match single-TG reference exactly"
    );
    assert_eq!(
        split_v, ref_v,
        "Split-KV M=4 verify at pos=1280 must match single-TG reference exactly"
    );
}
