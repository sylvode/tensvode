#![allow(clippy::unwrap_used)]
use std::path::PathBuf;

use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{
    GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GgufV3Writer, GgufValue,
};

use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode};

const F16_SCALE_0_03125: u16 = 0x2800; // 0.03125
const F16_SCALE_0_0625: u16 = 0x2C00; // 0.0625

fn unique_temp_dir(tag: &str) -> PathBuf {
    let name = format!(
        "tensvode_qwen4_resident_wire_{tag}_{}_{}",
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

fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 19 + seed * 11 + 3) % 29) as f32 - 14.0) * scale)
        .collect()
}

/// Writes a 2-layer `qwen4exp` GGUF with full 4-stream Hyper-Connections, Layer-0 Gated
/// DeltaNet, Layer-1 exact PLE + FullAttn Partial-RoPE GQA, and Sparse Top-K MoE.
pub(crate) fn write_full_hc_ple_qwen4exp(tag: &str) -> PathBuf {
    let dir = unique_temp_dir(tag);

    let hidden = 256_usize;
    let hc_count = 4_usize;
    let hc_dim = hc_count * hidden;
    let hc_lo = 32_usize;
    let q_heads = 4_usize;
    let kv_heads = 2_usize;
    let head_dim = 64_usize;
    let rotary_dim = 16_usize;
    let ffn_exp = 256_usize;
    let num_experts = 8_usize;
    let top_k = 2_usize;
    let vocab = 16_usize;
    let dn_conv_k = 4_usize;
    let ple_conv_k = 4_usize;
    let ple_ngram = 3_usize;
    let ple_heads_per_ngram = 2_usize;
    let ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram; // 4
    let ple_row_elems = 32_usize;
    let ple_in_dim = ple_n_heads * ple_row_elems; // 128
    let ple_table_rows = 64_usize;

    let mut w = GgufV3Writer::new();
    w.add_metadata(
        "general.architecture",
        GgufValue::Str("qwen4exp".to_string()),
    );
    w.add_metadata("qwen4exp.block_count", GgufValue::U32(2));
    w.add_metadata("qwen4exp.embedding_length", GgufValue::U32(hidden as u32));
    w.add_metadata(
        "qwen4exp.hyper_connection.count",
        GgufValue::U32(hc_count as u32),
    );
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
    w.add_metadata("qwen4exp.context_length", GgufValue::U32(128));

    // Exact PLE metadata for layer 1.
    w.add_metadata(
        "qwen4exp.ple.layers",
        GgufValue::Array(vec![GgufValue::U32(1)]),
    );
    w.add_metadata("qwen4exp.ple.ngram_size", GgufValue::U32(ple_ngram as u32));
    w.add_metadata(
        "qwen4exp.ple.heads_per_ngram",
        GgufValue::U32(ple_heads_per_ngram as u32),
    );
    w.add_metadata(
        "qwen4exp.ple.conv_kernel",
        GgufValue::U32(ple_conv_k as u32),
    );
    w.add_metadata("qwen4exp.ple.eos_token_id", GgufValue::U32(15));
    w.add_metadata(
        "qwen4exp.embedding_length_per_layer_input",
        GgufValue::U32(ple_row_elems as u32),
    );
    w.add_metadata(
        "qwen4exp.ple.layer_multipliers",
        GgufValue::Array(vec![
            GgufValue::U64(3),
            GgufValue::U64(5),
            GgufValue::U64(7),
        ]),
    );
    w.add_metadata(
        "qwen4exp.ple.head_offsets",
        GgufValue::Array(vec![
            GgufValue::U64(0),
            GgufValue::U64(16),
            GgufValue::U64(32),
            GgufValue::U64(48),
        ]),
    );
    w.add_metadata(
        "qwen4exp.ple.head_vocab_sizes",
        GgufValue::Array(vec![
            GgufValue::U64(16),
            GgufValue::U64(16),
            GgufValue::U64(16),
            GgufValue::U64(16),
        ]),
    );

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
    w.add_metadata(
        "tokenizer.ggml.tokens",
        GgufValue::Array(
            tok_strings
                .iter()
                .map(|s| GgufValue::Str((*s).to_string()))
                .collect(),
        ),
    );
    w.add_metadata(
        "tokenizer.ggml.merges",
        GgufValue::Array(vec![
            GgufValue::Str("H e".to_string()),
            GgufValue::Str("l l".to_string()),
            GgufValue::Str("\u{0120} w".to_string()),
        ]),
    );
    w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
    w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(15));

    w.add_raw_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(hidden, vocab, 11),
    )
    .unwrap();
    w.add_raw_tensor(
        "per_layer_token_embd.weight",
        vec![ple_row_elems, ple_table_rows],
        GGML_TYPE_IQ4_NL,
        make_iq4_nl_table_bytes(ple_row_elems, ple_table_rows, 42),
    )
    .unwrap();

    // Output Hyper-Connection head + output.weight
    w.add_f32_tensor(
        "output_hc_norm.weight",
        vec![hc_dim],
        &vec![1.0_f32; hc_dim],
    )
    .unwrap();
    w.add_raw_tensor(
        "output_hc_down.weight",
        vec![hc_dim, hc_lo],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(hc_dim, hc_lo, 51),
    )
    .unwrap();
    w.add_raw_tensor(
        "output_hc_up.weight",
        vec![hc_lo, hc_dim],
        GGML_TYPE_Q8_0,
        make_q8_0_matrix_bytes(hc_lo, hc_dim, 52),
    )
    .unwrap();
    w.add_raw_tensor(
        "output.weight",
        vec![hidden, vocab],
        GGML_TYPE_Q5_K,
        make_q5_k_matrix_bytes(hidden, vocab, 53),
    )
    .unwrap();

    for l in 0..2_usize {
        let p = format!("blk.{l}");
        // Full 4-stream HC modules for attn and ffn
        for (kind, s_off) in [("hc_attn", 10), ("hc_ffn", 20)] {
            w.add_f32_tensor(
                format!("{p}.{kind}_norm.weight"),
                vec![hc_dim],
                &vec![1.0_f32; hc_dim],
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.{kind}_down_inject.weight"),
                vec![hc_dim, hc_lo + hc_count],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hc_dim, hc_lo + hc_count, l * 100 + s_off),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.{kind}_up.weight"),
                vec![hc_lo, hc_dim],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hc_lo, hc_dim, l * 100 + s_off + 1),
            )
            .unwrap();
        }

        if l == 0 {
            // Gated DeltaNet layer
            let k_total = kv_heads * head_dim;
            let v_total = q_heads * head_dim;
            let conv_ch = 2 * k_total + v_total;
            w.add_raw_tensor(
                format!("{p}.attn_qkv_gate.weight"),
                vec![hidden, conv_ch + v_total],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, conv_ch + v_total, 200),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ssm_ba.weight"),
                vec![hidden, 2 * q_heads],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, 2 * q_heads, 201),
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ssm_conv1d.weight"),
                vec![dn_conv_k, conv_ch],
                &det_f32(conv_ch * dn_conv_k, 202, 0.05),
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ssm_a"),
                vec![q_heads],
                &vec![-0.5_f32; q_heads],
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ssm_dt.bias"),
                vec![q_heads],
                &vec![0.1_f32; q_heads],
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ssm_norm.weight"),
                vec![head_dim],
                &vec![1.0_f32; head_dim],
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ssm_out.weight"),
                vec![v_total, hidden],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(v_total, hidden, 203),
            )
            .unwrap();
        } else {
            // Layer 1: PLE + FullAttn Partial-RoPE GQA
            w.add_f32_tensor(
                format!("{p}.ple_key.weight"),
                vec![ple_in_dim, hc_dim],
                &det_f32(hc_dim * ple_in_dim, 300, 0.02),
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ple_value.weight"),
                vec![ple_in_dim, hidden],
                &det_f32(hidden * ple_in_dim, 301, 0.02),
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ple_norm_key.weight"),
                vec![hc_dim],
                &vec![1.0_f32; hc_dim],
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ple_norm_query.weight"),
                vec![hc_dim],
                &vec![1.0_f32; hc_dim],
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ple_norm_conv.weight"),
                vec![hc_dim],
                &vec![1.0_f32; hc_dim],
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ple_conv1d.weight"),
                vec![ple_conv_k, hc_dim],
                &det_f32(hc_dim * ple_conv_k, 302, 0.05),
            )
            .unwrap();

            let q_total = q_heads * head_dim;
            let kv_total = kv_heads * head_dim;
            w.add_raw_tensor(
                format!("{p}.attn_q.weight"),
                vec![hidden, 2 * q_total],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(hidden, 2 * q_total, 400),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.attn_k.weight"),
                vec![hidden, kv_total],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, kv_total, 401),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.attn_v.weight"),
                vec![hidden, kv_total],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, kv_total, 402),
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.attn_q_norm.weight"),
                vec![head_dim],
                &vec![1.0_f32; head_dim],
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.attn_k_norm.weight"),
                vec![head_dim],
                &vec![1.0_f32; head_dim],
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.attn_output.weight"),
                vec![q_total, hidden],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(q_total, hidden, 403),
            )
            .unwrap();
        }

        // MoE + Shared Expert
        w.add_raw_tensor(
            format!("{p}.ffn_gate_inp.weight"),
            vec![hidden, num_experts],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hidden, num_experts, 500 + l),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_gate_exps.weight"),
            vec![hidden, ffn_exp, num_experts],
            GGML_TYPE_IQ4_XS,
            make_iq4_xs_slab_bytes(hidden, ffn_exp, num_experts, 600 + l),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_up_exps.weight"),
            vec![hidden, ffn_exp, num_experts],
            GGML_TYPE_IQ4_XS,
            make_iq4_xs_slab_bytes(hidden, ffn_exp, num_experts, 700 + l),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_down_exps.weight"),
            vec![ffn_exp, hidden, num_experts],
            GGML_TYPE_IQ4_XS,
            make_iq4_xs_slab_bytes(ffn_exp, hidden, num_experts, 800 + l),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_gate_shexp.weight"),
            vec![hidden, ffn_exp],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(hidden, ffn_exp, 900 + l),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_up_shexp.weight"),
            vec![hidden, ffn_exp],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(hidden, ffn_exp, 910 + l),
        )
        .unwrap();
        w.add_raw_tensor(
            format!("{p}.ffn_down_shexp.weight"),
            vec![ffn_exp, hidden],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(ffn_exp, hidden, 920 + l),
        )
        .unwrap();
        w.add_f32_tensor(
            format!("{p}.ffn_gate_inp_shexp.weight"),
            vec![hidden],
            &vec![0.01_f32; hidden],
        )
        .unwrap();
    }

    std::fs::write(dir.join("qwen4-full-hc-ple.gguf"), w.serialize().unwrap()).unwrap();
    dir
}

#[test]
fn full_hc_ple_qwen4_resident_gpu_matches_streaming_cpu_reference() {
    let dir = write_full_hc_ple_qwen4exp("gpu_vs_cpu_parity");

    let full_engine =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
    let ref_engine =
        Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb).unwrap();

    assert!(!ref_engine.is_resident_gpu_active());

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        if tensvode_metal_core::MetalBackendHandle::new()
            .capability_axes()
            .is_executable()
        {
            assert!(
                full_engine.is_resident_gpu_active(),
                "expected single-cmdbuf MetalResidentQwen4Session to activate"
            );
            // CPU layer slabs must have been freed after GPU upload.
            assert_eq!(full_engine.cpu_layer_slab_count(), 0);
            let (gpu_res, _) = full_engine.memory_footprint_bytes();
            assert!(gpu_res > 0);
        }
    }

    // Verify step_token_logits parity at pos = 0.
    let gpu_logits = full_engine.step_token_logits(TokenId(1), 0).unwrap();
    let ref_logits = ref_engine.step_token_logits(TokenId(1), 0).unwrap();
    assert_eq!(gpu_logits.len(), ref_logits.len());
    let max_err = gpu_logits
        .iter()
        .zip(ref_logits.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_err < 2e-2,
        "step_token_logits max_abs_err={max_err} exceeded 2e-2"
    );

    // Verify greedy generation matches token-for-token between GPU-resident and reference
    // on a multi-token prompt (>= 3 tokens, exercising batched prefill).
    let gpu_rep = full_engine.generate_greedy("Hello world", 4).unwrap();
    let ref_rep = ref_engine.generate_greedy("Hello world", 4).unwrap();
    assert!(gpu_rep.prompt_tokens >= 3);
    assert_eq!(gpu_rep.prompt_tokens, ref_rep.prompt_tokens);
    assert_eq!(gpu_rep.generated_tokens, ref_rep.generated_tokens);
    assert_eq!(gpu_rep.text, ref_rep.text);
    assert_eq!(gpu_rep.finish_reason, ref_rep.finish_reason);

    // Verify short prompts (<= 2 tokens) also match token-for-token.
    for short_prompt in ["H", "H!"] {
        let g_short = full_engine.generate_greedy(short_prompt, 3).unwrap();
        let r_short = ref_engine.generate_greedy(short_prompt, 3).unwrap();
        assert!(g_short.prompt_tokens <= 2);
        assert_eq!(g_short.prompt_tokens, r_short.prompt_tokens);
        assert_eq!(g_short.generated_tokens, r_short.generated_tokens);
        assert_eq!(g_short.text, r_short.text);
        assert_eq!(g_short.finish_reason, r_short.finish_reason);
    }

    // Verify non-zero temperature path runs cleanly.
    let sampled_rep = full_engine.generate_tokens("Hello world", 3, 0.7).unwrap();
    assert_eq!(sampled_rep.prompt_tokens, ref_rep.prompt_tokens);
    assert!(sampled_rep.generated_token_count >= 1 || sampled_rep.finish_reason == "Eos");

    // T09: Real Metal GPU multi-slot shared-weight batched decode (2 concurrent prompts in ONE
    // MTLCommandBuffer) + mid-flight cancellation parity vs standalone serial baseline!
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    if full_engine.is_resident_gpu_active() {
        let serial_a = full_engine.generate_greedy("Hello world", 4).unwrap();
        let serial_b = full_engine.generate_greedy("H!", 4).unwrap();

        // 1. Run A and B together in shared-weight Metal decode batches.
        let batch = full_engine
            .generate_concurrent_batch_greedy(&["Hello world", "H!"], 4, None)
            .unwrap();
        assert!(batch.executed_on_metal_gpu);
        assert!(
            batch.multi_request_batch_forwards >= 1,
            "expected at least one true cross-request GPU batch forward"
        );
        assert!(batch.weight_reads_saved >= 1);
        assert_eq!(batch.outputs[0].generated_tokens, serial_a.generated_tokens);
        assert_eq!(batch.outputs[1].generated_tokens, serial_b.generated_tokens);

        // 2. Cancel slot 0 mid-flight; surviving slot 1 MUST match serial baseline bit-exact!
        let cancel_step = usize::from(serial_a.generated_tokens.len() > 1);
        let cancelled = full_engine
            .generate_concurrent_batch_greedy(&["Hello world", "H!"], 4, Some((0, cancel_step)))
            .unwrap();
        assert!(cancelled.outputs[0].cancelled);
        assert_eq!(cancelled.outputs[0].finish_reason, "Cancelled");
        assert!(!cancelled.outputs[1].cancelled);
        assert_eq!(
            cancelled.outputs[1].generated_tokens,
            serial_b.generated_tokens
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "requires local Qwen4 GGUF path via TV_LIVE_QWEN4_MODEL"]
fn t09_live_qwen4_metal_multislot_batch_parity_and_throughput() {
    let model_path = std::env::var("TV_LIVE_QWEN4_MODEL").unwrap();
    let engine = Qwen4ExpGgufEngine::open(std::path::Path::new(&model_path)).unwrap();
    let p_a = "<|im_start|>user\nExplain how quicksort works step by step with time complexity analysis.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";
    let p_b = "<|im_start|>user\nWrite an iterative binary search function in Rust with doc comments and unit tests.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n";

    let serial_a = engine.generate_greedy(p_a, 48).unwrap();
    let serial_b = engine.generate_greedy(p_b, 48).unwrap();
    let slot_m1_a = engine
        .generate_concurrent_batch_greedy(&[p_a], 48, None)
        .unwrap();
    let slot_m1_b = engine
        .generate_concurrent_batch_greedy(&[p_b], 48, None)
        .unwrap();

    let batch = engine
        .generate_concurrent_batch_greedy(&[p_a, p_b], 48, None)
        .unwrap();
    eprintln!(
        "[T09-live-qwen4-metal] batch_forwards={} multi_req_forwards={} weight_reads_saved={} decode_ms={:.1} agg_tok_s={:.2} (serial_a={:.2} serial_b={:.2})",
        batch.total_batch_forwards,
        batch.multi_request_batch_forwards,
        batch.weight_reads_saved,
        batch.decode_ms,
        batch.aggregate_tok_s,
        serial_a.decode_tok_s,
        serial_b.decode_tok_s,
    );
    let first_diff_a = batch.outputs[0]
        .generated_tokens
        .iter()
        .zip(slot_m1_a.outputs[0].generated_tokens.iter())
        .position(|(a, b)| a != b);
    let first_diff_b = batch.outputs[1]
        .generated_tokens
        .iter()
        .zip(slot_m1_b.outputs[0].generated_tokens.iter())
        .position(|(a, b)| a != b);
    eprintln!(
        "[T09-parity] m2_vs_m1_a_first_diff={first_diff_a:?} m2_vs_m1_b_first_diff={first_diff_b:?} m1_vs_serial_a={} m1_vs_serial_b={}",
        slot_m1_a.outputs[0].generated_tokens == serial_a.generated_tokens,
        slot_m1_b.outputs[0].generated_tokens == serial_b.generated_tokens,
    );
    assert!(batch.executed_on_metal_gpu);
    assert!(batch.multi_request_batch_forwards >= 40);
    // Both concurrent slots must match M=1 and serial baselines token-for-token across all 48 tokens.
    assert_eq!(
        batch.outputs[0].generated_tokens,
        slot_m1_a.outputs[0].generated_tokens
    );
    assert_eq!(
        batch.outputs[1].generated_tokens,
        slot_m1_b.outputs[0].generated_tokens
    );
    assert_eq!(
        slot_m1_a.outputs[0].generated_tokens,
        serial_a.generated_tokens
    );
    assert_eq!(
        slot_m1_b.outputs[0].generated_tokens,
        serial_b.generated_tokens
    );

    // Mid-flight cancel slot 0 at step 12 -> slot 1 must still match M=1 baseline token-for-token!
    let c_batch = engine
        .generate_concurrent_batch_greedy(&[p_a, p_b], 48, Some((0, 12)))
        .unwrap();
    assert!(c_batch.outputs[0].cancelled);
    assert_eq!(
        c_batch.outputs[1].generated_tokens,
        slot_m1_b.outputs[0].generated_tokens
    );
}

#[test]
fn qwen4_effective_max_seq_len_honors_env_override_and_model_ceiling() {
    use super::resolve_effective_max_seq_len_with_override;

    assert_eq!(
        resolve_effective_max_seq_len_with_override(262_144, Some("32768")),
        32_768
    );
    assert_eq!(
        resolve_effective_max_seq_len_with_override(262_144, None),
        262_144
    );
    assert_eq!(
        resolve_effective_max_seq_len_with_override(1_048_576, None),
        1_048_576
    );
    assert_eq!(
        resolve_effective_max_seq_len_with_override(2_000_000, None),
        1_048_576
    );
    assert_eq!(
        resolve_effective_max_seq_len_with_override(32_768, Some("1048576")),
        1_048_576
    );
    assert_eq!(
        resolve_effective_max_seq_len_with_override(32_768, Some("2000000")),
        1_048_576
    );
    assert_eq!(
        resolve_effective_max_seq_len_with_override(65_536, Some("not-a-number")),
        65_536
    );
}
