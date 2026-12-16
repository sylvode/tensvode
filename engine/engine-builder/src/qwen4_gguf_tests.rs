#![allow(clippy::unwrap_used)]
use super::*;
use std::path::PathBuf;
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GgufV3Writer,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let name = format!(
        "tensvode_qwen4exp_{tag}_{}_{}",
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

const F16_SCALE_0_0625: u16 = 0x2C00; // 0.0625
const F16_SCALE_0_03125: u16 = 0x2800; // 0.03125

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

pub(crate) fn write_synthetic_two_shard_qwen4exp(tag: &str) -> PathBuf {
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

    // MTP layer blk.4 (must be skipped by Qwen4ExpGgufEngine::open).
    w0.add_f32_tensor("blk.4.attn_norm.weight", vec![hidden], &ones_h)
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
fn synthetic_two_shard_qwen4exp_gguf_opens_zero_expansion_and_generates_greedy() {
    let dir = write_synthetic_two_shard_qwen4exp("two_shard_e2e");

    assert!(is_qwen4exp_gguf(&dir));

    let engine = Qwen4ExpGgufEngine::open(&dir).unwrap();
    assert_eq!(engine.main_layer_count(), 4);
    assert!(engine.has_per_layer_embeddings());

    let report = engine.generate_greedy("Hello world", 4).unwrap();
    assert!(report.prompt_tokens >= 1);
    assert!(report.generated_token_count >= 1 || report.finish_reason == "Eos");
    assert!(report.total_ms >= 0.0);
    assert!(report.ttft_ms >= 0.0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn streaming_experts_32gb_matches_full_resident_bit_for_bit_with_lower_footprint() {
    let dir = write_synthetic_two_shard_qwen4exp("streaming_32gb_parity");
    let full_engine =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
    let stream_engine =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();
    assert_eq!(full_engine.memory_mode(), Qwen4MemoryMode::FullResident);
    assert_eq!(
        stream_engine.memory_mode(),
        Qwen4MemoryMode::StreamingExperts32Gb
    );

    let (full_resident, full_streamed) = full_engine.memory_footprint_bytes();
    let (stream_resident, stream_streamed) = stream_engine.memory_footprint_bytes();
    assert!(
        stream_resident * 2 < full_resident,
        "expected streaming resident_bytes ({stream_resident}) < 50% of full ({full_resident})"
    );
    assert!(stream_streamed > full_streamed);
    assert_eq!(
        full_resident + full_streamed,
        stream_resident + stream_streamed
    );

    let mut full_states = full_engine.init_layer_states();
    let mut stream_states = stream_engine.init_layer_states();
    let full_logits = full_engine
        .forward_token(TokenId(1), 0, &mut full_states)
        .unwrap();
    let stream_logits = stream_engine
        .forward_token(TokenId(1), 0, &mut stream_states)
        .unwrap();
    assert_eq!(full_logits.len(), stream_logits.len());
    for (i, (&a, &b)) in full_logits.iter().zip(stream_logits.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "logit mismatch at vocab index {i}: full={a} vs streaming={b}"
        );
    }

    let full_rep = full_engine.generate_greedy("Hello world", 4).unwrap();
    let stream_rep = stream_engine.generate_greedy("Hello world", 4).unwrap();
    assert_eq!(full_rep.prompt_tokens, stream_rep.prompt_tokens);
    assert_eq!(full_rep.generated_tokens, stream_rep.generated_tokens);
    assert_eq!(full_rep.text, stream_rep.text);
    assert_eq!(full_rep.finish_reason, stream_rep.finish_reason);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn generate_with_callback_emits_progressive_deltas_matching_final_text() {
    let dir = write_synthetic_two_shard_qwen4exp("callback_streaming");
    let engine = Qwen4ExpGgufEngine::open(&dir).unwrap();
    let mut deltas: Vec<String> = Vec::new();
    let report = engine
        .generate_with_callback("Hello world", &Qwen4GenerateOptions::new(6, 0.0), |delta| {
            assert!(!delta.is_empty());
            deltas.push(delta.to_owned());
            Ok(())
        })
        .unwrap();
    assert_eq!(deltas.concat(), report.text);
    if !report.text.is_empty() {
        assert!(!deltas.is_empty());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
