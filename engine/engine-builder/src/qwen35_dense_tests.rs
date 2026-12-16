//! End-to-end tests for native `general.architecture == "qwen35"` dense SwiGLU +
//! hybrid Gated DeltaNet + Partial-RoPE GQA execution on CPU and Apple Silicon Metal GPU.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_types::TokenId;
use tensvode_loader_gguf::{GgufV3Writer, GgufValue, encode_q8_0_blocks};

use crate::qwen4_gguf::{
    Qwen4ExpGgufEngine, Qwen4GenerateOptions, Qwen4MemoryMode, is_qwen4exp_gguf,
};

static NONCE: AtomicU64 = AtomicU64::new(1);

fn temp_gguf_path(tag: &str) -> PathBuf {
    let n = NONCE.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("tv_qwen35_dense_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    dir.join("qwen35_tiny.gguf")
}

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

fn add_q8_2d(
    w: &mut GgufV3Writer,
    name: &str,
    in_dim: usize,
    out_dim: usize,
    seed: u64,
    scale: f32,
) {
    let vals = det_vec(in_dim * out_dim, seed, scale);
    let raw = encode_q8_0_blocks(&vals).expect("encode q8_0");
    w.add_raw_tensor(
        name.to_string(),
        vec![in_dim, out_dim],
        tensvode_loader_gguf::GGML_TYPE_Q8_0,
        raw,
    )
    .expect("add q8_0 tensor");
}

fn build_synthetic_qwen35_dense_gguf(tag: &str) -> PathBuf {
    let path = temp_gguf_path(tag);
    let h = 64_usize;
    let ffn = 96_usize;
    let vocab = 32_usize;
    let n_q_heads = 4_usize;
    let n_kv_heads = 2_usize;
    let head_dim = 16_usize;
    let rotary_dim = 8_usize;
    let dn_kh = 2_usize;
    let dn_vh = 4_usize;
    let dn_kd = 16_usize;
    let dn_vd = 16_usize;
    let conv_k = 4_usize;
    let k_total = dn_kh * dn_kd;
    let v_total = dn_vh * dn_vd;
    let conv_ch = 2 * k_total + v_total;

    let mut w = GgufV3Writer::new();
    w.add_metadata(
        "general.architecture".to_string(),
        GgufValue::Str("qwen35".to_string()),
    );
    w.add_metadata("qwen35.block_count".to_string(), GgufValue::U32(2));
    w.add_metadata(
        "qwen35.embedding_length".to_string(),
        GgufValue::U32(h as u32),
    );
    w.add_metadata(
        "qwen35.feed_forward_length".to_string(),
        GgufValue::U32(ffn as u32),
    );
    w.add_metadata(
        "qwen35.attention.head_count".to_string(),
        GgufValue::U32(n_q_heads as u32),
    );
    w.add_metadata(
        "qwen35.attention.head_count_kv".to_string(),
        GgufValue::U32(n_kv_heads as u32),
    );
    w.add_metadata(
        "qwen35.attention.key_length".to_string(),
        GgufValue::U32(head_dim as u32),
    );
    w.add_metadata(
        "qwen35.attention.value_length".to_string(),
        GgufValue::U32(head_dim as u32),
    );
    w.add_metadata(
        "qwen35.rope.dimension_count".to_string(),
        GgufValue::U32(rotary_dim as u32),
    );
    w.add_metadata(
        "qwen35.rope.freq_base".to_string(),
        GgufValue::F32(10_000_000.0),
    );
    w.add_metadata(
        "qwen35.attention.layer_norm_rms_epsilon".to_string(),
        GgufValue::F32(1e-6),
    );
    w.add_metadata("qwen35.context_length".to_string(), GgufValue::U32(64));
    w.add_metadata(
        "qwen35.ssm.conv_kernel".to_string(),
        GgufValue::U32(conv_k as u32),
    );
    w.add_metadata(
        "qwen35.ssm.state_size".to_string(),
        GgufValue::U32(dn_kd as u32),
    );
    w.add_metadata(
        "qwen35.ssm.group_count".to_string(),
        GgufValue::U32(dn_kh as u32),
    );
    w.add_metadata(
        "qwen35.ssm.time_step_rank".to_string(),
        GgufValue::U32(dn_vh as u32),
    );
    w.add_metadata(
        "qwen35.ssm.inner_size".to_string(),
        GgufValue::U32(v_total as u32),
    );

    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            if i < 26 {
                GgufValue::Str(((b'a' + (i as u8)) as char).to_string())
            } else {
                GgufValue::Str(format!("s{i}"))
            }
        })
        .collect();
    w.add_metadata(
        "tokenizer.ggml.model".to_string(),
        GgufValue::Str("gpt2".to_string()),
    );
    w.add_metadata(
        "tokenizer.ggml.tokens".to_string(),
        GgufValue::Array(tokens),
    );
    w.add_metadata(
        "tokenizer.ggml.unknown_token_id".to_string(),
        GgufValue::U32(0),
    );
    w.add_metadata(
        "tokenizer.ggml.eos_token_id".to_string(),
        GgufValue::U32((vocab - 1) as u32),
    );

    add_q8_2d(&mut w, "token_embd.weight", h, vocab, 1, 0.2);
    w.add_f32_tensor("output_norm.weight".to_string(), vec![h], &vec![1.2_f32; h])
        .unwrap();
    add_q8_2d(&mut w, "output.weight", h, vocab, 2, 0.12);

    // Layer 0: Gated DeltaNet + Dense SwiGLU FFN + post_attention_norm.weight
    w.add_f32_tensor(
        "blk.0.attn_norm.weight".to_string(),
        vec![h],
        &vec![1.05_f32; h],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.post_attention_norm.weight".to_string(),
        vec![h],
        &vec![0.95_f32; h],
    )
    .unwrap();
    add_q8_2d(&mut w, "blk.0.attn_qkv.weight", h, conv_ch, 10, 0.08);
    add_q8_2d(&mut w, "blk.0.attn_gate.weight", h, v_total, 11, 0.08);
    add_q8_2d(&mut w, "blk.0.ssm_alpha.weight", h, dn_vh, 12, 0.08);
    add_q8_2d(&mut w, "blk.0.ssm_beta.weight", h, dn_vh, 13, 0.08);
    w.add_f32_tensor(
        "blk.0.ssm_conv1d.weight".to_string(),
        vec![conv_k, conv_ch],
        &det_vec(conv_k * conv_ch, 14, 0.1),
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_a".to_string(),
        vec![dn_vh],
        &vec![-0.05_f32; dn_vh],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_dt.bias".to_string(),
        vec![dn_vh],
        &vec![0.2_f32; dn_vh],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.0.ssm_norm.weight".to_string(),
        vec![dn_vd],
        &vec![0.9_f32; dn_vd],
    )
    .unwrap();
    add_q8_2d(&mut w, "blk.0.ssm_out.weight", v_total, h, 15, 0.08);
    add_q8_2d(&mut w, "blk.0.ffn_gate.weight", h, ffn, 16, 0.08);
    add_q8_2d(&mut w, "blk.0.ffn_up.weight", h, ffn, 17, 0.08);
    add_q8_2d(&mut w, "blk.0.ffn_down.weight", ffn, h, 18, 0.08);

    // Layer 1: Full Partial-RoPE GQA (fused Q+gate) + Dense SwiGLU FFN + post_attention_norm.weight
    let q_total = n_q_heads * head_dim;
    let kv_total = n_kv_heads * head_dim;
    w.add_f32_tensor(
        "blk.1.attn_norm.weight".to_string(),
        vec![h],
        &vec![1.1_f32; h],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.1.post_attention_norm.weight".to_string(),
        vec![h],
        &vec![0.92_f32; h],
    )
    .unwrap();
    add_q8_2d(&mut w, "blk.1.attn_q.weight", h, 2 * q_total, 20, 0.08);
    add_q8_2d(&mut w, "blk.1.attn_k.weight", h, kv_total, 21, 0.08);
    add_q8_2d(&mut w, "blk.1.attn_v.weight", h, kv_total, 22, 0.08);
    w.add_f32_tensor(
        "blk.1.attn_q_norm.weight".to_string(),
        vec![head_dim],
        &vec![1.15_f32; head_dim],
    )
    .unwrap();
    w.add_f32_tensor(
        "blk.1.attn_k_norm.weight".to_string(),
        vec![head_dim],
        &vec![1.12_f32; head_dim],
    )
    .unwrap();
    add_q8_2d(&mut w, "blk.1.attn_output.weight", q_total, h, 23, 0.08);
    add_q8_2d(&mut w, "blk.1.ffn_gate.weight", h, ffn, 24, 0.08);
    add_q8_2d(&mut w, "blk.1.ffn_up.weight", h, ffn, 25, 0.08);
    add_q8_2d(&mut w, "blk.1.ffn_down.weight", ffn, h, 26, 0.08);

    fs::write(&path, w.serialize().expect("serialize qwen35")).expect("write qwen35");
    path
}

#[test]
fn synthetic_qwen35_dense_cpu_and_metal_match_exact_logits_and_greedy_tokens() {
    let path = build_synthetic_qwen35_dense_gguf("parity");
    assert!(
        is_qwen4exp_gguf(&path),
        "is_qwen4exp_gguf must accept qwen35"
    );

    // StreamingExperts32Gb keeps host layers on CPU for exact CPU reference.
    let cpu_eng = Qwen4ExpGgufEngine::open_with_mode(&path, Qwen4MemoryMode::StreamingExperts32Gb)
        .expect("open qwen35 cpu");
    assert!(!cpu_eng.is_resident_gpu_active());
    assert_eq!(cpu_eng.main_layer_count(), 2);
    assert_eq!(cpu_eng.hc_streams(), 1);

    let full_eng = Qwen4ExpGgufEngine::open_with_mode(&path, Qwen4MemoryMode::FullResident)
        .expect("open qwen35 full resident");
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    assert!(
        full_eng.is_resident_gpu_active(),
        "qwen35 dense must activate resident Metal GPU session on macOS"
    );

    // Compare multi-step sequential stateful logits across 4 tokens (exercises conv1d history,
    // DeltaNet recurrent state, and NeoX Partial-RoPE KV cache).
    let mut cpu_states = cpu_eng.init_layer_states_pub();
    let mut full_cpu_states =
        (!full_eng.is_resident_gpu_active()).then(|| full_eng.init_layer_states_pub());
    for (pos, tok_id) in [1_u32, 4, 2, 7].into_iter().enumerate() {
        let cpu_logits = cpu_eng
            .forward_token_compose_hidden(TokenId(tok_id), pos, &mut cpu_states, true)
            .expect("cpu step")
            .logits
            .expect("cpu logits");
        let full_logits = if let Some(ref mut st) = full_cpu_states {
            full_eng
                .forward_token_compose_hidden(TokenId(tok_id), pos, st, true)
                .expect("full cpu step")
                .logits
                .expect("full cpu logits")
        } else {
            full_eng
                .step_token_logits(TokenId(tok_id), pos)
                .expect("full gpu step")
        };
        assert_eq!(cpu_logits.len(), full_logits.len());
        let max_err = cpu_logits
            .iter()
            .zip(full_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 2e-3,
            "qwen35 CPU vs Metal logits max_err={max_err} at pos={pos}"
        );
    }

    // Verify greedy generation parity across prompt prefill + autoregressive decode.
    let opts = Qwen4GenerateOptions::new(6, 0.0);
    let cpu_rep = cpu_eng
        .generate_with_options("abcd", &opts)
        .expect("cpu gen");
    let full_rep = full_eng
        .generate_with_options("abcd", &opts)
        .expect("full gen");
    assert_eq!(
        cpu_rep.generated_tokens, full_rep.generated_tokens,
        "qwen35 greedy token parity mismatch between CPU and Metal"
    );

    // Verify cooperative cancellation aborts both CPU and Metal generation immediately.
    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let cancel_opts = Qwen4GenerateOptions::new(6, 0.0).with_cancel_flag(cancel_flag);
    assert!(matches!(
        cpu_eng.generate_with_options("abcd", &cancel_opts),
        Err(tensvode_core_error::CoreError::Cancelled(_))
    ));
    assert!(matches!(
        full_eng.generate_with_options("abcd", &cancel_opts),
        Err(tensvode_core_error::CoreError::Cancelled(_))
    ));

    if let Some(parent) = path.parent() {
        let _ = fs::remove_dir_all(parent);
    }
}

#[test]
#[ignore = "requires local Qwen3.5-9B-Q4_K_M.gguf model file"]
fn live_qwen35_9b_metal_resident_smoke_and_zh_en_translation() {
    let model_path = std::env::var("TV_LIVE_QWEN35_MODEL").unwrap_or_else(|_| {
        "/Users/nn/worker/voice/code/prx-voice/models/llm/Qwen3.5-9B-Q4_K_M.gguf".to_string()
    });
    let p = std::path::Path::new(&model_path);
    assert!(p.is_file(), "missing model file: {}", p.display());
    assert!(is_qwen4exp_gguf(p));

    let eng = Qwen4ExpGgufEngine::open(p).expect("open Qwen3.5-9B-Q4_K_M.gguf");
    assert!(
        eng.is_resident_gpu_active(),
        "Qwen3.5-9B must run on resident Metal GPU"
    );
    let (res_b, stream_b) = eng.memory_footprint_bytes();
    eprintln!(
        "[qwen35_live] loaded in {:.1} ms, resident={:.2} GiB, streamed={:.2} GiB, max_seq={}",
        eng.load_ms(),
        res_b as f64 / (1024.0 * 1024.0 * 1024.0),
        stream_b as f64 / (1024.0 * 1024.0 * 1024.0),
        eng.effective_max_seq_len(),
    );
    let rep0 = eng.generate_greedy("The", 8).expect("gen0");
    eprintln!(
        "[qwen35_live] one_tok: text={:?} toks={:?}",
        rep0.text, rep0.generated_tokens
    );
    assert!(
        rep0.text.contains("following are multiple choice"),
        "expected exact greedy continuation for 'The', got: {:?}",
        rep0.text
    );

    let rep1 = eng
        .generate_greedy("The capital of France is", 16)
        .expect("gen1");
    eprintln!(
        "[qwen35_live] cap_prompt: text={:?} ttft={:.1}ms tok/s={:.2}",
        rep1.text, rep1.ttft_ms, rep1.decode_tok_s
    );
    assert!(
        rep1.text.contains("Paris"),
        "expected 'Paris' in output, got: {:?}",
        rep1.text
    );

    let zh_prompt = "<|im_start|>user\nTranslate the following Chinese sentence into English: \u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{ff0c}\u{6211}\u{4eec}\u{53bb}\u{516c}\u{56ed}\u{6563}\u{6b65}\u{5427}\u{3002}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let rep2 = eng.generate_greedy(zh_prompt, 32).expect("gen2");
    eprintln!(
        "[qwen35_live] zh->en: text={:?} finish={} ttft={:.1}ms tok/s={:.2}",
        rep2.text, rep2.finish_reason, rep2.ttft_ms, rep2.decode_tok_s
    );
    let low = rep2.text.to_ascii_lowercase();
    assert!(
        low.contains("weather") && low.contains("park"),
        "expected coherent zh->en translation containing weather and park, got: {:?}",
        rep2.text
    );
    assert_eq!(
        rep2.finish_reason, "Eos",
        "expected clean EOS termination for zh->en translation"
    );
}
