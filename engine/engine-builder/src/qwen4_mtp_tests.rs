#![allow(clippy::unwrap_used)]
use super::*;
use std::path::PathBuf;
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GgufV3Writer, GgufValue,
};

const F16_SCALE_0_0625: u16 = 0x2C00;
const F16_SCALE_0_03125: u16 = 0x2800;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let name = format!(
        "tensvode_qwen4_mtp_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let dir = std::env::temp_dir().join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_q8_0_matrix_bytes(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
    let blocks = in_dim / 32;
    let mut out = vec![0_u8; out_dim * blocks * 34];
    for r in 0..out_dim {
        for b in 0..blocks {
            let off = (r * blocks + b) * 34;
            out[off..off + 2].copy_from_slice(&F16_SCALE_0_03125.to_le_bytes());
            for j in 0..32 {
                let q = (((r * 13 + b * 7 + j * 5 + seed) % 15) as i8) - 7;
                out[off + 2 + j] = q as u8;
            }
        }
    }
    out
}

fn make_q5_k_matrix_bytes(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
    let blocks = in_dim / 256;
    let mut out = vec![0_u8; out_dim * blocks * 176];
    for r in 0..out_dim {
        for b in 0..blocks {
            let off = (r * blocks + b) * 176;
            out[off..off + 2].copy_from_slice(&F16_SCALE_0_03125.to_le_bytes());
            for s in 0..4 {
                out[off + 4 + s] = 1 + (((r + b + s + seed) % 3) as u8);
            }
            for j in 0..128 {
                let lo = ((r + j + seed) % 7) as u8;
                let hi = ((r * 3 + j + seed) % 7) as u8;
                out[off + 48 + j] = lo | (hi << 4);
            }
        }
    }
    out
}

fn make_iq4_xs_slab_bytes(
    in_dim: usize,
    out_dim: usize,
    num_experts: usize,
    seed: usize,
) -> Vec<u8> {
    let blocks = in_dim / 256;
    let mut out = vec![0_u8; num_experts * out_dim * blocks * 136];
    for e in 0..num_experts {
        for r in 0..out_dim {
            for b in 0..blocks {
                let off = ((e * out_dim + r) * blocks + b) * 136;
                out[off..off + 2].copy_from_slice(&F16_SCALE_0_03125.to_le_bytes());
                for j in 0..4 {
                    out[off + 4 + j] = 0x11;
                }
                for j in 0..128 {
                    let lo = ((e * 5 + r * 3 + j + seed) % 16) as u8;
                    let hi = ((e * 7 + r + j * 3 + seed) % 16) as u8;
                    out[off + 8 + j] = lo | (hi << 4);
                }
            }
        }
    }
    out
}

fn make_iq4_nl_table_bytes(row_elems: usize, num_rows: usize, seed: usize) -> Vec<u8> {
    let blocks = row_elems / 32;
    let mut out = vec![0_u8; num_rows * blocks * 18];
    for r in 0..num_rows {
        for b in 0..blocks {
            let off = (r * blocks + b) * 18;
            out[off..off + 2].copy_from_slice(&F16_SCALE_0_0625.to_le_bytes());
            for j in 0..16 {
                let lo = ((r * 3 + b + j + seed) % 16) as u8;
                let hi = ((r * 5 + b + j * 2 + seed) % 16) as u8;
                out[off + 2 + j] = lo | (hi << 4);
            }
        }
    }
    out
}

fn write_synthetic_two_shard_qwen4exp_with_mtp(tag: &str) -> PathBuf {
    let dir = unique_temp_dir(tag);

    let (hidden, q_heads, kv_heads, head_dim, rotary_dim) = (256, 4, 2, 64, 16);
    let (ffn_exp, num_experts, top_k, vocab, main_layers) = (256, 8, 2, 16, 4);
    let (block_count, ple_dim_per_layer) = (5, 32);

    let mut w0 = GgufV3Writer::new();
    w0.add_metadata(
        "general.architecture",
        GgufValue::Str("qwen4exp".to_string()),
    );
    w0.add_metadata("split.no", GgufValue::U16(0));
    w0.add_metadata("split.count", GgufValue::U16(2));
    w0.add_metadata("qwen4exp.block_count", GgufValue::U32(block_count as u32));
    w0.add_metadata("qwen4exp.nextn_predict_layers", GgufValue::U32(1));
    w0.add_metadata("qwen4exp.embedding_length", GgufValue::U32(hidden as u32));
    w0.add_metadata(
        "qwen4exp.attention.head_count",
        GgufValue::U32(q_heads as u32),
    );
    w0.add_metadata(
        "qwen4exp.attention.head_count_kv",
        GgufValue::U32(kv_heads as u32),
    );
    w0.add_metadata(
        "qwen4exp.attention.key_length",
        GgufValue::U32(head_dim as u32),
    );
    w0.add_metadata(
        "qwen4exp.rope.dimension_count",
        GgufValue::U32(rotary_dim as u32),
    );
    w0.add_metadata("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0));
    w0.add_metadata(
        "qwen4exp.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-6),
    );
    w0.add_metadata(
        "qwen4exp.expert_feed_forward_length",
        GgufValue::U32(ffn_exp as u32),
    );
    w0.add_metadata("qwen4exp.expert_count", GgufValue::U32(num_experts as u32));
    w0.add_metadata("qwen4exp.expert_used_count", GgufValue::U32(top_k as u32));
    w0.add_metadata("qwen4exp.context_length", GgufValue::U32(2048));

    let tok_strings = [
        "<|bos|>",
        "H",
        "e",
        "l",
        "o",
        "\u{0120}",
        "w",
        "r",
        "d",
        "He",
        "ll",
        "Hello",
        "\u{0120}w",
        "ok",
        "!",
        "<|eos|>",
    ];
    w0.add_metadata(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            tok_strings
                .iter()
                .map(|s| GgufValue::Str((*s).to_string()))
                .collect(),
        ),
    );
    w0.add_metadata(
        "tokenizer.ggml.merges",
        GgufValue::Array(vec![
            GgufValue::Str("H e".to_string()),
            GgufValue::Str("l l".to_string()),
            GgufValue::Str("\u{0120} w".to_string()),
        ]),
    );
    w0.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
    w0.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(15));

    let ones_h = vec![1.0_f32; hidden];
    let ones_d = vec![1.0_f32; head_dim];
    w0.add_raw_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(hidden, vocab, 11),
    )
    .unwrap();
    w0.add_f32_tensor("output_hc.weight", vec![4], &[0.25, 0.25, 0.25, 0.25])
        .unwrap();
    w0.add_f32_tensor("output_norm.weight", vec![hidden], &ones_h)
        .unwrap();
    w0.add_raw_tensor(
        "output.weight",
        vec![hidden, vocab],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(hidden, vocab, 29),
    )
    .unwrap();

    for l in 0..main_layers {
        let p = format!("blk.{l}");
        w0.add_f32_tensor(format!("{p}.attn_norm.weight"), vec![hidden], &ones_h)
            .unwrap();
        w0.add_f32_tensor(format!("{p}.ffn_norm.weight"), vec![hidden], &ones_h)
            .unwrap();
        w0.add_f32_tensor(
            format!("{p}.attn_hc_in.weight"),
            vec![4],
            &[0.25, 0.25, 0.25, 0.25],
        )
        .unwrap();
        w0.add_f32_tensor(
            format!("{p}.attn_hc_out.weight"),
            vec![4],
            &[0.5, 0.5, 0.5, 0.5],
        )
        .unwrap();

        if l < 3 {
            let qkv_out = 2 * kv_heads * head_dim + q_heads * head_dim;
            let v_out = q_heads * head_dim;
            w0.add_raw_tensor(
                format!("{p}.attn_qkv.weight"),
                vec![hidden, qkv_out],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, qkv_out, 100 + l),
            )
            .unwrap();
            w0.add_raw_tensor(
                format!("{p}.attn_gate.weight"),
                vec![hidden, v_out],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(hidden, v_out, 200 + l),
            )
            .unwrap();
            w0.add_raw_tensor(
                format!("{p}.ssm_alpha.weight"),
                vec![hidden, q_heads],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, q_heads, 300 + l),
            )
            .unwrap();
            w0.add_raw_tensor(
                format!("{p}.ssm_beta.weight"),
                vec![hidden, q_heads],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, q_heads, 400 + l),
            )
            .unwrap();
            w0.add_f32_tensor(format!("{p}.ssm_norm.weight"), vec![head_dim], &ones_d)
                .unwrap();
            w0.add_raw_tensor(
                format!("{p}.ssm_out.weight"),
                vec![v_out, hidden],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(v_out, hidden, 500 + l),
            )
            .unwrap();
        } else {
            let (q_out, kv_out) = (q_heads * head_dim, kv_heads * head_dim);
            w0.add_raw_tensor(
                format!("{p}.attn_q.weight"),
                vec![hidden, 2 * q_out],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(hidden, 2 * q_out, 600),
            )
            .unwrap();
            w0.add_raw_tensor(
                format!("{p}.attn_k.weight"),
                vec![hidden, kv_out],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, kv_out, 610),
            )
            .unwrap();
            w0.add_raw_tensor(
                format!("{p}.attn_v.weight"),
                vec![hidden, kv_out],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, kv_out, 620),
            )
            .unwrap();
            w0.add_f32_tensor(format!("{p}.attn_q_norm.weight"), vec![head_dim], &ones_d)
                .unwrap();
            w0.add_f32_tensor(format!("{p}.attn_k_norm.weight"), vec![head_dim], &ones_d)
                .unwrap();
            w0.add_raw_tensor(
                format!("{p}.attn_output.weight"),
                vec![q_out, hidden],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(q_out, hidden, 630),
            )
            .unwrap();
        }

        w0.add_raw_tensor(
            format!("{p}.ffn_gate_inp.weight"),
            vec![hidden, num_experts],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hidden, num_experts, 700 + l),
        )
        .unwrap();
        w0.add_raw_tensor(
            format!("{p}.ffn_gate_exps.weight"),
            vec![hidden, ffn_exp, num_experts],
            GGML_TYPE_IQ4_XS,
            make_iq4_xs_slab_bytes(hidden, ffn_exp, num_experts, 800 + l),
        )
        .unwrap();
        w0.add_raw_tensor(
            format!("{p}.ffn_up_exps.weight"),
            vec![hidden, ffn_exp, num_experts],
            GGML_TYPE_IQ4_XS,
            make_iq4_xs_slab_bytes(hidden, ffn_exp, num_experts, 900 + l),
        )
        .unwrap();
        w0.add_raw_tensor(
            format!("{p}.ffn_down_exps.weight"),
            vec![ffn_exp, hidden, num_experts],
            GGML_TYPE_IQ4_XS,
            make_iq4_xs_slab_bytes(ffn_exp, hidden, num_experts, 1000 + l),
        )
        .unwrap();
        w0.add_raw_tensor(
            format!("{p}.ffn_gate_shexp.weight"),
            vec![hidden, ffn_exp],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(hidden, ffn_exp, 1100 + l),
        )
        .unwrap();
        w0.add_raw_tensor(
            format!("{p}.ffn_up_shexp.weight"),
            vec![hidden, ffn_exp],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(hidden, ffn_exp, 1200 + l),
        )
        .unwrap();
        w0.add_raw_tensor(
            format!("{p}.ffn_down_shexp.weight"),
            vec![ffn_exp, hidden],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(ffn_exp, hidden, 1300 + l),
        )
        .unwrap();
        w0.add_f32_tensor(
            format!("{p}.ffn_gate_inp_shexp.weight"),
            vec![hidden],
            &vec![0.01; hidden],
        )
        .unwrap();
    }

    // Native MTP layer blk.4 (nextn.{enorm,hnorm,eh_proj} + optional norm/shared FFN)
    w0.add_f32_tensor("blk.4.nextn.enorm.weight", vec![hidden], &ones_h)
        .unwrap();
    w0.add_f32_tensor("blk.4.nextn.hnorm.weight", vec![hidden], &ones_h)
        .unwrap();
    w0.add_raw_tensor(
        "blk.4.nextn.eh_proj.weight",
        vec![2 * hidden, hidden],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(2 * hidden, hidden, 1400),
    )
    .unwrap();
    w0.add_f32_tensor("blk.4.nextn.hc_head_norm.weight", vec![hidden], &ones_h)
        .unwrap();
    w0.add_f32_tensor("blk.4.attn_norm.weight", vec![hidden], &ones_h)
        .unwrap();
    w0.add_f32_tensor("blk.4.ffn_norm.weight", vec![hidden], &ones_h)
        .unwrap();
    w0.add_raw_tensor(
        "blk.4.ffn_gate_shexp.weight",
        vec![hidden, ffn_exp],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(hidden, ffn_exp, 1410),
    )
    .unwrap();
    w0.add_raw_tensor(
        "blk.4.ffn_up_shexp.weight",
        vec![hidden, ffn_exp],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(hidden, ffn_exp, 1420),
    )
    .unwrap();
    w0.add_raw_tensor(
        "blk.4.ffn_down_shexp.weight",
        vec![ffn_exp, hidden],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(ffn_exp, hidden, 1430),
    )
    .unwrap();

    let mut w1 = GgufV3Writer::new();
    w1.add_metadata("split.no", GgufValue::U16(1));
    w1.add_metadata("split.count", GgufValue::U16(2));
    let ple_row_elems = ple_dim_per_layer * main_layers;
    w1.add_raw_tensor(
        "per_layer_token_embd.weight",
        vec![ple_row_elems, vocab],
        GGML_TYPE_IQ4_NL,
        make_iq4_nl_table_bytes(ple_row_elems, vocab, 42),
    )
    .unwrap();

    std::fs::write(
        dir.join("qwen4-00001-of-00002.gguf"),
        w0.serialize().unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.join("qwen4-00002-of-00002.gguf"),
        w1.serialize().unwrap(),
    )
    .unwrap();
    dir
}

#[test]
fn native_blk4_mtp_loads_and_matches_greedy_token_for_token() {
    let dir = write_synthetic_two_shard_qwen4exp_with_mtp("exact_parity");

    let engine = Qwen4ExpGgufEngine::open(&dir).unwrap();
    assert_eq!(engine.main_layer_count(), 4);
    assert!(engine.mtp_predictor().is_some());
    let mtp = engine.mtp_predictor().unwrap();
    assert_eq!(mtp.mtp_layer_idx(), 4);
    assert!(mtp.resident_bytes() > 0);

    let (base_report, base_stats) = engine
        .generate_greedy_with_mtp("Hello world", 6, false)
        .unwrap();
    assert!(base_stats.mtp_loaded);
    assert_eq!(base_stats.drafted_tokens, 0);
    assert_eq!(base_stats.accepted_tokens, 0);

    let (mtp_report, mtp_stats) = engine
        .generate_greedy_with_mtp("Hello world", 6, true)
        .unwrap();
    assert!(mtp_stats.mtp_loaded);
    assert!(
        mtp_stats.drafted_tokens > 0,
        "expected MTP to draft at least one token"
    );
    assert!(mtp_stats.acceptance_rate >= 0.0 && mtp_stats.acceptance_rate <= 1.0);

    // Zero-relaxation exact verification must match baseline greedy 100% token-for-token.
    assert_eq!(mtp_report.prompt_tokens, base_report.prompt_tokens);
    assert_eq!(mtp_report.generated_tokens, base_report.generated_tokens);
    assert_eq!(
        mtp_report.generated_token_count,
        base_report.generated_token_count
    );
    assert_eq!(mtp_report.text, base_report.text);
    assert_eq!(mtp_report.finish_reason, base_report.finish_reason);

    // Also confirm 4-stream target_hidden_prev (4 * hidden) is handled cleanly.
    let tok_emb = engine.lookup_token_embedding(TokenId(1)).unwrap();
    let four_stream_hidden = vec![0.125_f32; tok_emb.len() * 4];
    let draft_id = mtp
        .predict_next_draft_token(
            &tok_emb,
            &four_stream_hidden,
            engine.output_head_ref().unwrap(),
            engine.rms_eps(),
        )
        .unwrap();
    assert!((draft_id as usize) < 16);

    let _ = std::fs::remove_dir_all(&dir);
}

fn make_f32_matrix(in_dim: usize, out_dim: usize, seed: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; in_dim * out_dim];
    for r in 0..out_dim {
        for c in 0..in_dim {
            let v = (((r * 17 + c * 11 + seed) % 19) as f32 - 9.0) * 0.015;
            out[r * in_dim + c] = v;
        }
    }
    out
}

fn write_full_blk40_qwen4exp_mtp_gguf(tag: &str, f32_nextn: bool) -> PathBuf {
    let dir = unique_temp_dir(tag);
    let (n_embd, hc, hc_lr) = (256, 4, 32);
    let hc_dim = n_embd * hc;
    let (q_heads, kv_heads, head_dim, rotary_dim) = (4, 2, 64, 16);
    let (ffn_exp, num_experts, top_k, vocab) = (256, 4, 2, 16);

    let mut w = GgufV3Writer::new();
    w.add_metadata(
        "general.architecture",
        GgufValue::Str("qwen4exp".to_string()),
    );
    w.add_metadata("qwen4exp.block_count", GgufValue::U32(41));
    w.add_metadata("qwen4exp.nextn_predict_layers", GgufValue::U32(1));
    w.add_metadata("qwen4exp.embedding_length", GgufValue::U32(n_embd as u32));
    w.add_metadata(
        "qwen4exp.attention.head_count",
        GgufValue::U32(q_heads as u32),
    );
    w.add_metadata(
        "qwen4exp.attention.head_count_kv",
        GgufValue::U32(kv_heads as u32),
    );
    w.add_metadata(
        "qwen4exp.attention.key_length",
        GgufValue::U32(head_dim as u32),
    );
    w.add_metadata(
        "qwen4exp.rope.dimension_count",
        GgufValue::U32(rotary_dim as u32),
    );
    w.add_metadata("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0));
    w.add_metadata(
        "qwen4exp.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-6),
    );
    w.add_metadata(
        "qwen4exp.expert_feed_forward_length",
        GgufValue::U32(ffn_exp as u32),
    );
    w.add_metadata("qwen4exp.expert_count", GgufValue::U32(num_experts as u32));
    w.add_metadata("qwen4exp.expert_used_count", GgufValue::U32(top_k as u32));
    w.add_metadata("qwen4exp.context_length", GgufValue::U32(2048));
    w.add_metadata("qwen4exp.vocab_size", GgufValue::U32(vocab as u32));

    let enorm: Vec<f32> = (0..n_embd).map(|i| 0.8 + ((i % 7) as f32) * 0.05).collect();
    let hnorm: Vec<f32> = (0..hc_dim)
        .map(|i| 0.7 + ((i % 11) as f32) * 0.04)
        .collect();
    let hc_norm_vals: Vec<f32> = (0..hc_dim).map(|i| 0.9 + ((i % 5) as f32) * 0.03).collect();
    let head_norm_d: Vec<f32> = (0..head_dim)
        .map(|i| 0.95 + ((i % 4) as f32) * 0.02)
        .collect();

    w.add_f32_tensor("blk.40.nextn.enorm.weight", vec![n_embd], &enorm)
        .unwrap();
    w.add_f32_tensor("blk.40.nextn.hnorm.weight", vec![hc_dim], &hnorm)
        .unwrap();
    w.add_f32_tensor(
        "blk.40.nextn.hc_head_norm.weight",
        vec![n_embd, hc],
        &hc_norm_vals,
    )
    .unwrap();
    if f32_nextn {
        w.add_f32_tensor(
            "blk.40.nextn.eh_proj.weight",
            vec![2 * n_embd, n_embd],
            &make_f32_matrix(2 * n_embd, n_embd, 1),
        )
        .unwrap();
        w.add_f32_tensor(
            "blk.40.nextn.hc_head_down.weight",
            vec![hc_dim, hc_lr],
            &make_f32_matrix(hc_dim, hc_lr, 2),
        )
        .unwrap();
        w.add_f32_tensor(
            "blk.40.nextn.hc_head_up.weight",
            vec![hc_lr, hc_dim],
            &make_f32_matrix(hc_lr, hc_dim, 3),
        )
        .unwrap();
    } else {
        w.add_raw_tensor(
            "blk.40.nextn.eh_proj.weight",
            vec![2 * n_embd, n_embd],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(2 * n_embd, n_embd, 10),
        )
        .unwrap();
        w.add_raw_tensor(
            "blk.40.nextn.hc_head_down.weight",
            vec![hc_dim, hc_lr],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hc_dim, hc_lr, 20),
        )
        .unwrap();
        w.add_raw_tensor(
            "blk.40.nextn.hc_head_up.weight",
            vec![hc_lr, hc_dim],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hc_lr, hc_dim, 30),
        )
        .unwrap();
    }

    for (kind, seed) in [("hc_attn", 40_usize), ("hc_ffn", 50_usize)] {
        w.add_f32_tensor(
            format!("blk.40.{kind}_norm.weight"),
            vec![n_embd, hc],
            &hc_norm_vals,
        )
        .unwrap();
        w.add_raw_tensor(
            format!("blk.40.{kind}_down_inject.weight"),
            vec![hc_dim, hc_lr + hc],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hc_dim, hc_lr + hc, seed),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("blk.40.{kind}_up.weight"),
            vec![hc_lr, hc_dim],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hc_lr, hc_dim, seed + 1),
        )
        .unwrap();
    }

    let (q_out, kv_out) = (q_heads * head_dim, kv_heads * head_dim);
    w.add_raw_tensor(
        "blk.40.attn_q.weight",
        vec![n_embd, 2 * q_out],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(n_embd, 2 * q_out, 60),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.attn_k.weight",
        vec![n_embd, kv_out],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(n_embd, kv_out, 61),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.attn_v.weight",
        vec![n_embd, kv_out],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(n_embd, kv_out, 62),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.attn_output.weight",
        vec![q_out, n_embd],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(q_out, n_embd, 63),
    )
    .unwrap();
    w.add_f32_tensor("blk.40.attn_q_norm.weight", vec![head_dim], &head_norm_d)
        .unwrap();
    w.add_f32_tensor("blk.40.attn_k_norm.weight", vec![head_dim], &head_norm_d)
        .unwrap();

    w.add_raw_tensor(
        "blk.40.ffn_gate_inp.weight",
        vec![n_embd, num_experts],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(n_embd, num_experts, 70),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.ffn_gate_exps.weight",
        vec![n_embd, ffn_exp, num_experts],
        GGML_TYPE_IQ4_XS,
        make_iq4_xs_slab_bytes(n_embd, ffn_exp, num_experts, 71),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.ffn_up_exps.weight",
        vec![n_embd, ffn_exp, num_experts],
        GGML_TYPE_IQ4_XS,
        make_iq4_xs_slab_bytes(n_embd, ffn_exp, num_experts, 72),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.ffn_down_exps.weight",
        vec![ffn_exp, n_embd, num_experts],
        GGML_TYPE_IQ4_XS,
        make_iq4_xs_slab_bytes(ffn_exp, n_embd, num_experts, 73),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.ffn_gate_shexp.weight",
        vec![n_embd, ffn_exp],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(n_embd, ffn_exp, 74),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.ffn_up_shexp.weight",
        vec![n_embd, ffn_exp],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(n_embd, ffn_exp, 75),
    )
    .unwrap();
    w.add_raw_tensor(
        "blk.40.ffn_down_shexp.weight",
        vec![ffn_exp, n_embd],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(ffn_exp, n_embd, 76),
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.40.ffn_gate_inp_shexp.weight",
        vec![n_embd],
        &vec![0.02_f32; n_embd],
    )
    .unwrap();

    w.add_raw_tensor(
        "output.weight",
        vec![n_embd, vocab],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(n_embd, vocab, 80),
    )
    .unwrap();

    std::fs::write(dir.join("blk40_mtp.gguf"), w.serialize().unwrap()).unwrap();
    dir
}

#[test]
fn blk40_nextn_matches_exact_qwen4exp_multistream_hc_math_across_q5k_q80_f32() {
    for (tag, f32_nextn) in [("blk40_quant", false), ("blk40_f32", true)] {
        let dir = write_full_blk40_qwen4exp_mtp_gguf(tag, f32_nextn);
        let reader = ShardedGgufReader::open(&dir.join("blk40_mtp.gguf")).unwrap();
        let mtp = Qwen4MtpHead::try_from_reader(&reader, 40, 256)
            .unwrap()
            .unwrap();
        assert_eq!(mtp.mtp_layer_idx(), 40);
        assert_eq!(mtp.hc_streams(), 4);
        assert!(mtp.has_full_hc_modules());
        assert!(mtp.resident_bytes() > 0);

        let output_head = QuantizedGgmlMatrix::from_reader(&reader, "output.weight").unwrap();
        let rms_eps = 1e-6_f32;
        let tok_emb: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
        // Distinct per-stream magnitudes so single-RMSNorm over hc_dim != per-stream RMSNorm.
        let mut h_prev = Vec::with_capacity(1024);
        for s in 0..4 {
            let scale = (s + 1) as f32 * 0.35;
            for d in 0..256 {
                h_prev.push(((d as f32) * 0.019 + (s as f32)).cos() * scale);
            }
        }

        let (logits, h_nextn) = mtp
            .forward_logits_and_hidden(&tok_emb, &h_prev, &output_head, rms_eps)
            .unwrap();
        assert_eq!(logits.len(), 16);
        assert_eq!(h_nextn.len(), 1024);

        // Independent reference calculation matching qwen4exp_ref.cpp lines 645-678.
        let h_norm_ref = rms_norm_f32(&h_prev, &mtp.hnorm, rms_eps);
        let e_norm_ref = rms_norm_f32(&tok_emb, &mtp.enorm, rms_eps);
        let mut res_hc = Vec::with_capacity(4);
        for s in 0..4 {
            let mut eh = Vec::with_capacity(512);
            eh.extend_from_slice(&e_norm_ref);
            eh.extend_from_slice(&h_norm_ref[s * 256..(s + 1) * 256]);
            res_hc.push(matvec_quantized(&mtp.eh_proj, &eh).unwrap());
        }
        let (x_a, inj_a) = build_hc_mix(&res_hc, mtp.hc_attn.as_ref().unwrap(), rms_eps).unwrap();
        let y_a = mtp.run_full_attn(&x_a, None, rms_eps).unwrap().unwrap();
        build_hc_combine(&mut res_hc, &y_a, inj_a.as_ref().unwrap());

        let (x_f, inj_f) = build_hc_mix(&res_hc, mtp.hc_ffn.as_ref().unwrap(), rms_eps).unwrap();
        let y_f = mtp.run_ffn_or_moe(&x_f).unwrap().unwrap();
        build_hc_combine(&mut res_hc, &y_f, inj_f.as_ref().unwrap());

        let ref_h_nextn: Vec<f32> = res_hc.iter().flatten().copied().collect();
        let (cur, _) = build_hc_mix(&res_hc, mtp.nextn_hc_head.as_ref().unwrap(), rms_eps).unwrap();
        let ref_logits = matvec_quantized(&output_head, &cur).unwrap();

        let max_h_diff = h_nextn
            .iter()
            .zip(ref_h_nextn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_l_diff = logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_h_diff < 1e-5, "h_nextn mismatch: {max_h_diff}");
        assert!(max_l_diff < 1e-5, "logits mismatch: {max_l_diff}");

        let draft_id = mtp
            .predict_next_draft_token(&tok_emb, &h_prev, &output_head, rms_eps)
            .unwrap();
        assert_eq!(draft_id, argmax_logits(&ref_logits).0);

        // Verify stateful KV-cached multi-step forward_logits_and_hidden_with_kv.
        let (mut k_cache, mut v_cache) = (Vec::new(), Vec::new());
        let (logits_p0, h_p0) = mtp
            .forward_logits_and_hidden_with_kv(
                &tok_emb,
                &h_prev,
                &output_head,
                0,
                &mut k_cache,
                &mut v_cache,
                rms_eps,
            )
            .unwrap();
        assert_eq!(k_cache.len(), 1);
        assert_eq!(v_cache.len(), 1);
        let p0_diff = logits_p0
            .iter()
            .zip(logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            p0_diff < 1e-5,
            "pos=0 KV path must match stateless single-step: {p0_diff}"
        );

        let (logits_p1, h_p1) = mtp
            .forward_logits_and_hidden_with_kv(
                &tok_emb,
                &h_p0,
                &output_head,
                1,
                &mut k_cache,
                &mut v_cache,
                rms_eps,
            )
            .unwrap();
        assert_eq!(k_cache.len(), 2);
        assert_eq!(logits_p1.len(), 16);
        assert_eq!(h_p1.len(), 1024);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
