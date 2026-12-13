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
