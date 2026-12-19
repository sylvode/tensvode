#![allow(clippy::unwrap_used)]

use super::*;
use std::path::PathBuf;
use tensvode_loader_gguf::{GGML_TYPE_F32, GgufV3Writer};

fn make_f32_bytes(len: usize, seed: usize, scale: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(len * 4);
    for i in 0..len {
        let v = (((i * 31 + seed * 17 + 11) % 89) as f32 - 44.0) * scale;
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw
}

fn make_norm_bytes(len: usize, seed: usize, base: f32) -> Vec<u8> {
    let mut raw = Vec::with_capacity(len * 4);
    for i in 0..len {
        let v = base + ((i + seed) % 7) as f32 * 0.04;
        raw.extend_from_slice(&v.to_le_bytes());
    }
    raw
}

fn build_synthetic_gemma4_gguf() -> Vec<u8> {
    build_synthetic_gemma4_gguf_with(None, 2)
}

fn build_synthetic_gemma4_gguf_with(ffn_per_layer: Option<&[usize]>, n_kvh: usize) -> Vec<u8> {
    build_synthetic_gemma4_gguf_custom(ffn_per_layer, n_kvh, None)
}

fn build_synthetic_gemma4_gguf_custom(
    ffn_per_layer: Option<&[usize]>,
    n_kvh: usize,
    custom_vocab: Option<(Vec<String>, Vec<i32>)>,
) -> Vec<u8> {
    let (vocab, hidden, ffn_default, layers, shared_kv) = (64, 32, 64, 4, 2);
    let (n_qh, hd_swa, hd_glob, window, ple_dim) = (4, 16, 32, 4, 16);
    let is_swa = [true, false, true, false];
    let n_layer_kv = layers - shared_kv;
    let ffn_dims: Vec<usize> = ffn_per_layer
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![ffn_default; layers]);

    let (tokens, token_types) = if let Some((t, ty)) = custom_vocab {
        assert_eq!(t.len(), vocab);
        assert_eq!(ty.len(), vocab);
        (t, ty)
    } else {
        let mut tokens: Vec<String> = Vec::with_capacity(vocab);
        let mut token_types: Vec<i32> = Vec::with_capacity(vocab);
        tokens.push("<pad>".to_string());
        token_types.push(3);
        tokens.push("<eos>".to_string());
        token_types.push(3);
        tokens.push("<bos>".to_string());
        token_types.push(3);
        tokens.push("<unk>".to_string());
        token_types.push(2);
        tokens.push("<|turn>".to_string());
        token_types.push(3);
        tokens.push("<turn|>".to_string());
        token_types.push(3);
        tokens.push("\n".to_string());
        token_types.push(1);
        for b in b'a'..=b'z' {
            tokens.push((b as char).to_string());
            token_types.push(1);
        }
        tokens.push("\u{2581}".to_string());
        token_types.push(1);
        while tokens.len() < vocab {
            let idx = tokens.len();
            tokens.push(format!("<0x{idx:02X}>"));
            token_types.push(6);
        }
        (tokens, token_types)
    };

    let mut w = GgufV3Writer::new();
    w.add_metadata("general.architecture", GgufValue::Str("gemma4".to_string()));
    w.add_metadata("gemma4.block_count", GgufValue::U32(layers as u32));
    w.add_metadata("gemma4.context_length", GgufValue::U32(4096));
    w.add_metadata("gemma4.embedding_length", GgufValue::U32(hidden as u32));
    if let Some(arr) = ffn_per_layer {
        w.add_metadata(
            "gemma4.feed_forward_length",
            GgufValue::Array(arr.iter().map(|&v| GgufValue::U32(v as u32)).collect()),
        );
    } else {
        w.add_metadata(
            "gemma4.feed_forward_length",
            GgufValue::U32(ffn_default as u32),
        );
    }
    w.add_metadata("gemma4.attention.head_count", GgufValue::U32(n_qh as u32));
    w.add_metadata(
        "gemma4.attention.head_count_kv",
        GgufValue::U32(n_kvh as u32),
    );
    w.add_metadata(
        "gemma4.attention.key_length",
        GgufValue::U32(hd_glob as u32),
    );
    w.add_metadata(
        "gemma4.attention.key_length_swa",
        GgufValue::U32(hd_swa as u32),
    );
    w.add_metadata(
        "gemma4.attention.sliding_window",
        GgufValue::U32(window as u32),
    );
    w.add_metadata(
        "gemma4.attention.sliding_window_pattern",
        GgufValue::Array(is_swa.iter().map(|&b| GgufValue::Bool(b)).collect()),
    );
    w.add_metadata(
        "gemma4.attention.shared_kv_layers",
        GgufValue::U32(shared_kv as u32),
    );
    w.add_metadata(
        "gemma4.embedding_length_per_layer_input",
        GgufValue::U32(ple_dim as u32),
    );
    w.add_metadata(
        "gemma4.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-6_f32),
    );
    w.add_metadata("gemma4.rope.freq_base", GgufValue::F32(1_000_000.0_f32));
    w.add_metadata("gemma4.rope.freq_base_swa", GgufValue::F32(10_000.0_f32));
    w.add_metadata("gemma4.final_logit_softcapping", GgufValue::F32(30.0_f32));
    w.add_metadata("tokenizer.ggml.model", GgufValue::Str("gemma4".to_string()));
    w.add_metadata(
        "tokenizer.ggml.tokens",
        GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
    );
    w.add_metadata(
        "tokenizer.ggml.token_type",
        GgufValue::Array(token_types.into_iter().map(GgufValue::I32).collect()),
    );
    w.add_metadata("tokenizer.ggml.merges", GgufValue::Array(Vec::new()));
    w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(2));
    w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(1));
    w.add_metadata("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
    w.add_metadata("tokenizer.ggml.add_space_prefix", GgufValue::Bool(false));

    let add_t = |wr: &mut GgufV3Writer, name: &str, dims: &[usize], raw: Vec<u8>| {
        wr.add_raw_tensor(name, dims.to_vec(), GGML_TYPE_F32, raw)
            .unwrap();
    };
    add_t(
        &mut w,
        "token_embd.weight",
        &[hidden, vocab],
        make_f32_bytes(hidden * vocab, 1, 0.02),
    );
    add_t(
        &mut w,
        "output_norm.weight",
        &[hidden],
        make_norm_bytes(hidden, 2, 0.85),
    );
    add_t(
        &mut w,
        "per_layer_model_proj.weight",
        &[hidden, layers * ple_dim],
        make_f32_bytes(hidden * layers * ple_dim, 3, 0.015),
    );
    add_t(
        &mut w,
        "per_layer_proj_norm.weight",
        &[ple_dim],
        make_norm_bytes(ple_dim, 4, 0.75),
    );
    add_t(
        &mut w,
        "per_layer_token_embd.weight",
        &[layers * ple_dim, vocab],
        make_f32_bytes(layers * ple_dim * vocab, 5, 0.02),
    );
    let mut rf_bytes = Vec::with_capacity((hd_glob / 2) * 4);
    for i in 0..(hd_glob / 2) {
        let v: f32 = if i < 4 { 1.0 } else { 1e30 };
        rf_bytes.extend_from_slice(&v.to_le_bytes());
    }
    add_t(&mut w, "rope_freqs.weight", &[hd_glob / 2], rf_bytes);

    for (l, &swa) in is_swa.iter().enumerate() {
        let hd = if swa { hd_swa } else { hd_glob };
        let (qd, kvd) = (n_qh * hd, n_kvh * hd);
        add_t(
            &mut w,
            &format!("blk.{l}.attn_norm.weight"),
            &[hidden],
            make_norm_bytes(hidden, 10 + l, 0.85),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.attn_q.weight"),
            &[hidden, qd],
            make_f32_bytes(hidden * qd, 20 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.attn_q_norm.weight"),
            &[hd],
            make_norm_bytes(hd, 21 + l * 10, 0.9),
        );
        if l < n_layer_kv {
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k.weight"),
                &[hidden, kvd],
                make_f32_bytes(hidden * kvd, 22 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_v.weight"),
                &[hidden, kvd],
                make_f32_bytes(hidden * kvd, 23 + l * 10, 0.015),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 24 + l * 10, 0.95),
            );
        }
        add_t(
            &mut w,
            &format!("blk.{l}.attn_output.weight"),
            &[qd, hidden],
            make_f32_bytes(qd * hidden, 25 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.post_attention_norm.weight"),
            &[hidden],
            make_norm_bytes(hidden, 26 + l * 10, 0.8),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.ffn_norm.weight"),
            &[hidden],
            make_norm_bytes(hidden, 27 + l * 10, 0.9),
        );
        let ffn = ffn_dims[l];
        add_t(
            &mut w,
            &format!("blk.{l}.ffn_gate.weight"),
            &[hidden, ffn],
            make_f32_bytes(hidden * ffn, 28 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.ffn_up.weight"),
            &[hidden, ffn],
            make_f32_bytes(hidden * ffn, 29 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.ffn_down.weight"),
            &[ffn, hidden],
            make_f32_bytes(ffn * hidden, 30 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.post_ffw_norm.weight"),
            &[hidden],
            make_norm_bytes(hidden, 31 + l * 10, 0.8),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.inp_gate.weight"),
            &[hidden, ple_dim],
            make_f32_bytes(hidden * ple_dim, 32 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.proj.weight"),
            &[ple_dim, hidden],
            make_f32_bytes(ple_dim * hidden, 33 + l * 10, 0.015),
        );
        add_t(
            &mut w,
            &format!("blk.{l}.post_norm.weight"),
            &[hidden],
            make_norm_bytes(hidden, 34 + l * 10, 0.85),
        );
        let sc = 0.65_f32 + 0.08_f32 * (l as f32);
        add_t(
            &mut w,
            &format!("blk.{l}.layer_output_scale.weight"),
            &[1],
            sc.to_le_bytes().to_vec(),
        );
    }
    w.serialize().unwrap()
}

fn temp_gguf_path(tag: &str) -> PathBuf {
    std::env::temp_dir().join(format!("tensvode_gemma4_{tag}_{}.gguf", std::process::id()))
}

#[test]
fn format_gemma4_chat_prompt_matches_canonical_template() {
    assert_eq!(
        format_gemma4_chat_prompt(Some("Translate."), "hello", false),
        "<|turn>system\nTranslate.<turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n"
    );
    assert_eq!(
        format_gemma4_chat_prompt(Some("Translate."), "hello", true),
        "<|turn>system\n<|think|>\nTranslate.<turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n"
    );
    assert_eq!(
        format_gemma4_chat_prompt(None, "hello", false),
        "<|turn>user\nhello<turn|>\n<|turn>model\n"
    );
}

#[test]
fn streaming_utf8_emitter_handles_multibyte_splits_and_stop_sequences() {
    let stops = vec!["END".to_string()];
    let mut em = StreamingUtf8Emitter::new(&stops);
    let mut chunks = Vec::new();
    let mut cb = |d: &str| {
        chunks.push(d.to_string());
        Ok(())
    };
    let mut opt_cb: Option<DeltaCallback<'_>> = Some(&mut cb);
    let zh = "\u{4f60}\u{597d}".as_bytes();
    assert!(!em.push_bytes(&zh[..2], &mut opt_cb).unwrap());
    assert!(!em.push_bytes(&zh[2..], &mut opt_cb).unwrap());
    assert!(em.push_bytes(b"okENDtail", &mut opt_cb).unwrap());
    let text = em.finish(&mut opt_cb).unwrap();
    assert_eq!(text, "\u{4f60}\u{597d}ok");
    assert_eq!(chunks.concat(), "\u{4f60}\u{597d}ok");
}

#[test]
fn streaming_utf8_emitter_flushes_first_token_immediately_without_false_holdback() {
    let stops = vec!["<turn|>".to_string(), "<|im_end|>".to_string()];
    let mut em = StreamingUtf8Emitter::new(&stops);
    let chunks = std::cell::RefCell::new(Vec::new());
    let mut cb = |d: &str| {
        chunks.borrow_mut().push(d.to_string());
        Ok(())
    };
    let mut opt_cb: Option<DeltaCallback<'_>> = Some(&mut cb);
    // Token 1 ("Hello") does not end with any prefix of `<turn|>` or `<|im_end|>`:
    // MUST flush immediately with ZERO holdback latency!
    assert!(!em.push_bytes(b"Hello", &mut opt_cb).unwrap());
    assert_eq!(*chunks.borrow(), vec!["Hello".to_string()]);
    // Partial stop prefix `<tu` is held back while ` world` flushes immediately:
    assert!(!em.push_bytes(b" world<tu", &mut opt_cb).unwrap());
    assert_eq!(
        *chunks.borrow(),
        vec!["Hello".to_string(), " world".to_string()]
    );
    // Completing `<turn|>` halts cleanly without leaking `<turn|>`:
    assert!(em.push_bytes(b"rn|>extra", &mut opt_cb).unwrap());
    let text = em.finish(&mut opt_cb).unwrap();
    assert_eq!(text, "Hello world");
    assert_eq!(chunks.borrow().concat(), "Hello world");
}

#[test]
fn synthetic_gemma4_gguf_cpu_and_metal_parity_prefix_cache_and_cancel() {
    let path = temp_gguf_path("parity");
    std::fs::write(&path, build_synthetic_gemma4_gguf()).unwrap();
    assert!(is_gemma4_gguf(&path));

    let cpu = Gemma4GgufEngine::open_cpu_only(&path).unwrap();
    let gpu = Gemma4GgufEngine::open(&path).unwrap();
    assert_eq!(cpu.turn_end_token(), Some(TokenId(5)));

    let sys_a = "<|turn>system\nabcdefghijklmnop<turn|>\n";
    let sys_b = "<|turn>system\nzyxwvutsrqponmlk<turn|>\n";
    let p_a1 = format!("{sys_a}<|turn>user\nhello<turn|>\n<|turn>model\n");
    let p_a2 = format!("{sys_a}<|turn>user\nworld<turn|>\n<|turn>model\n");
    let p_b1 = format!("{sys_b}<|turn>user\nhello<turn|>\n<|turn>model\n");

    let cpu_logits = cpu.eval_prompt_logits(&p_a1).unwrap();
    let gpu_logits = gpu.eval_prompt_logits(&p_a1).unwrap();
    let max_err = cpu_logits
        .iter()
        .zip(&gpu_logits)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1.5e-2, "CPU vs Metal logits err={max_err}");

    let cpu_rep = cpu.generate_greedy(&p_a1, 4).unwrap();
    let opts_a = Qwen4GenerateOptions::new(4, 0.0).with_shared_prefix_hint(sys_a);
    let opts_b = Qwen4GenerateOptions::new(4, 0.0).with_shared_prefix_hint(sys_b);
    let r_a1 = gpu.generate_with_options(&p_a1, &opts_a).unwrap();
    assert_eq!(r_a1.generated_tokens, cpu_rep.generated_tokens);

    let _r_b1 = gpu.generate_with_options(&p_b1, &opts_b).unwrap();
    let r_a2 = gpu.generate_with_options(&p_a2, &opts_a).unwrap();
    if gpu.is_resident_gpu_active() {
        assert!(
            r_a2.restored_prefix >= 16,
            "expected pinned sys_a prefix hit, got {}",
            r_a2.restored_prefix
        );
        assert!(gpu.prefix_cache_slot_count() >= 2);
    }

    let cancel = AtomicBool::new(true);
    let err = gpu
        .generate_with_callback(&p_a1, &opts_a, Some(&cancel), |_| Ok(()))
        .unwrap_err();
    assert!(matches!(err, CoreError::Cancelled(_)));

    let _ = std::fs::remove_file(&path);
}

#[test]
fn synthetic_gemma4_e2b_per_layer_ffn_array_and_mqa_cpu_metal_parity() {
    let path = temp_gguf_path("e2b_var_ffn");
    let e2b_ffns = [32_usize, 32, 64, 64];
    std::fs::write(&path, build_synthetic_gemma4_gguf_with(Some(&e2b_ffns), 1)).unwrap();

    let cpu = Gemma4GgufEngine::open_cpu_only(&path).unwrap();
    let gpu = Gemma4GgufEngine::open(&path).unwrap();
    assert_eq!(cpu.metadata().layer_ffn_dims, e2b_ffns);
    assert_eq!(cpu.metadata().ffn_dim, 64);
    assert_eq!(cpu.metadata().num_kv_heads, 1);

    let prompt =
        "<|turn>system\nabcdefghijklmnop<turn|>\n<|turn>user\nhello<turn|>\n<|turn>model\n";
    let cpu_logits = cpu.eval_prompt_logits(prompt).unwrap();
    let gpu_logits = gpu.eval_prompt_logits(prompt).unwrap();
    let max_err = cpu_logits
        .iter()
        .zip(&gpu_logits)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1.5e-2, "E2B CPU vs Metal logits err={max_err}");
    let cpu_rep = cpu.generate_greedy(prompt, 4).unwrap();
    let gpu_rep = gpu.generate_greedy(prompt, 4).unwrap();
    assert_eq!(gpu_rep.generated_tokens, cpu_rep.generated_tokens);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn synthetic_hunyuan_dense_and_gemma3_cpu_metal_parity_and_dual_prefix_cache() {
    // 1. HunYuanDenseV1 (HY-MT1.5): RoPE->QK-Norm, SwiGLU, no post-norms, embed_scale=1.0,
    //    no V-norm, 1/sqrt(head_dim) attn scale, pure Global attention.
    let hy_path = temp_gguf_path("hunyuan_dense");
    {
        let (vocab, hidden, ffn, layers, n_qh, n_kvh, hd) = (64, 32, 64, 3, 4, 2, 16);
        let mut tokens: Vec<String> = Vec::with_capacity(vocab);
        let mut types: Vec<i32> = Vec::with_capacity(vocab);
        for b in b'a'..=b'z' {
            tokens.push((b as char).to_string());
            types.push(1);
        }
        tokens.push("<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>".to_string());
        types.push(3);
        let bos_id = (tokens.len() - 1) as u32;
        tokens.push("<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>".to_string());
        types.push(3);
        tokens.push("<\u{FF5C}hy_User\u{FF5C}>".to_string());
        types.push(3);
        tokens.push("<\u{FF5C}hy_Assistant\u{FF5C}>".to_string());
        types.push(3);
        tokens.push("<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>".to_string());
        types.push(3);
        let eos_id = (tokens.len() - 1) as u32;
        while tokens.len() < vocab {
            tokens.push(format!("t{}", tokens.len()));
            types.push(1);
        }
        let mut w = GgufV3Writer::new();
        w.add_metadata(
            "general.architecture",
            GgufValue::Str("hunyuan-dense".to_string()),
        );
        w.add_metadata("hunyuan-dense.block_count", GgufValue::U32(layers as u32));
        w.add_metadata("hunyuan-dense.context_length", GgufValue::U32(262_144));
        w.add_metadata(
            "hunyuan-dense.embedding_length",
            GgufValue::U32(hidden as u32),
        );
        w.add_metadata(
            "hunyuan-dense.feed_forward_length",
            GgufValue::U32(ffn as u32),
        );
        w.add_metadata(
            "hunyuan-dense.attention.head_count",
            GgufValue::U32(n_qh as u32),
        );
        w.add_metadata(
            "hunyuan-dense.attention.head_count_kv",
            GgufValue::U32(n_kvh as u32),
        );
        w.add_metadata(
            "hunyuan-dense.attention.key_length",
            GgufValue::U32(hd as u32),
        );
        w.add_metadata(
            "hunyuan-dense.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-5_f32),
        );
        w.add_metadata(
            "hunyuan-dense.rope.freq_base",
            GgufValue::F32(11_158_840.0_f32),
        );
        w.add_metadata("tokenizer.ggml.model", GgufValue::Str("gpt2".to_string()));
        w.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
        );
        w.add_metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        w.add_metadata("tokenizer.ggml.merges", GgufValue::Array(Vec::new()));
        w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(bos_id));
        w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(eos_id));
        let add_t = |wr: &mut GgufV3Writer, name: &str, dims: &[usize], raw: Vec<u8>| {
            wr.add_raw_tensor(name, dims.to_vec(), GGML_TYPE_F32, raw)
                .unwrap();
        };
        add_t(
            &mut w,
            "token_embd.weight",
            &[hidden, vocab],
            make_f32_bytes(hidden * vocab, 1, 0.03),
        );
        add_t(
            &mut w,
            "output_norm.weight",
            &[hidden],
            make_norm_bytes(hidden, 2, 0.9),
        );
        let (qd, kvd) = (n_qh * hd, n_kvh * hd);
        for l in 0..layers {
            add_t(
                &mut w,
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 10 + l, 0.9),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q.weight"),
                &[hidden, qd],
                make_f32_bytes(hidden * qd, 20 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k.weight"),
                &[hidden, kvd],
                make_f32_bytes(hidden * kvd, 21 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_v.weight"),
                &[hidden, kvd],
                make_f32_bytes(hidden * kvd, 22 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_output.weight"),
                &[qd, hidden],
                make_f32_bytes(qd * hidden, 23 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 24 + l * 10, 0.95),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 25 + l * 10, 0.92),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 26 + l * 10, 0.9),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_gate.weight"),
                &[hidden, ffn],
                make_f32_bytes(hidden * ffn, 27 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_up.weight"),
                &[hidden, ffn],
                make_f32_bytes(hidden * ffn, 28 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_down.weight"),
                &[ffn, hidden],
                make_f32_bytes(ffn * hidden, 29 + l * 10, 0.02),
            );
        }
        std::fs::write(&hy_path, w.serialize().unwrap()).unwrap();
    }
    assert_eq!(
        detect_dense_gguf_arch(&hy_path),
        Some(DenseGgufArch::HunyuanDense)
    );
    let hy_cpu = Gemma4GgufEngine::open_cpu_only(&hy_path).unwrap();
    let hy_gpu = Gemma4GgufEngine::open(&hy_path).unwrap();
    assert_eq!(hy_cpu.arch(), DenseGgufArch::HunyuanDense);
    assert!(hy_cpu.metadata().arch_math.qk_norm_after_rope);
    assert!(hy_cpu.metadata().arch_math.use_swiglu);
    assert!(!hy_cpu.metadata().arch_math.use_post_norms);
    let hy_sys = "<\u{FF5C}hy_begin\u{2581}of\u{2581}sentence\u{FF5C}>abcdefghijklmnop<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>";
    let hy_prompt = format!("{hy_sys}<\u{FF5C}hy_User\u{FF5C}>hello<\u{FF5C}hy_Assistant\u{FF5C}>");
    let c_lg = hy_cpu.eval_prompt_logits(&hy_prompt).unwrap();
    let g_lg = hy_gpu.eval_prompt_logits(&hy_prompt).unwrap();
    let hy_err = c_lg
        .iter()
        .zip(&g_lg)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(hy_err < 1.5e-2, "HunYuan CPU vs Metal logits err={hy_err}");
    assert_eq!(
        hy_gpu
            .generate_greedy(&hy_prompt, 4)
            .unwrap()
            .generated_tokens,
        hy_cpu
            .generate_greedy(&hy_prompt, 4)
            .unwrap()
            .generated_tokens
    );
    let _ = std::fs::remove_file(&hy_path);

    // 2. Gemma 3 (TranslateGemma): 5:1 SWA fallback, linear RoPE factor=8, 1/sqrt(head_dim),
    //    no V-norm, Norm->RoPE, GeGLU, post-norms, SPM score-based tokenizer.
    let g3_path = temp_gguf_path("gemma3");
    {
        let (vocab, hidden, ffn, layers, n_qh, n_kvh, hd) = (64, 32, 64, 6, 4, 2, 16);
        let mut tokens: Vec<String> = vec![
            "<pad>".to_string(),
            "<eos>".to_string(),
            "<bos>".to_string(),
            "<unk>".to_string(),
            "<start_of_turn>".to_string(),
            "<end_of_turn>".to_string(),
            "\n".to_string(),
        ];
        let mut types: Vec<i32> = vec![3, 3, 3, 2, 3, 3, 4];
        let mut scores: Vec<f32> = vec![-1000.0; 7];
        for b in b'a'..=b'z' {
            tokens.push((b as char).to_string());
            types.push(1);
            scores.push(-50.0);
        }
        tokens.push("\u{2581}".to_string());
        types.push(1);
        scores.push(-60.0);
        while tokens.len() < vocab {
            tokens.push(format!("<0x{:02X}>", tokens.len()));
            types.push(6);
            scores.push(-100.0);
        }
        let mut w = GgufV3Writer::new();
        w.add_metadata("general.architecture", GgufValue::Str("gemma3".to_string()));
        w.add_metadata("gemma3.block_count", GgufValue::U32(layers as u32));
        w.add_metadata("gemma3.context_length", GgufValue::U32(131_072));
        w.add_metadata("gemma3.embedding_length", GgufValue::U32(hidden as u32));
        w.add_metadata("gemma3.feed_forward_length", GgufValue::U32(ffn as u32));
        w.add_metadata("gemma3.attention.head_count", GgufValue::U32(n_qh as u32));
        w.add_metadata(
            "gemma3.attention.head_count_kv",
            GgufValue::U32(n_kvh as u32),
        );
        w.add_metadata("gemma3.attention.key_length", GgufValue::U32(hd as u32));
        w.add_metadata("gemma3.attention.sliding_window", GgufValue::U32(8));
        w.add_metadata(
            "gemma3.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6_f32),
        );
        w.add_metadata("gemma3.rope.freq_base", GgufValue::F32(1_000_000.0_f32));
        w.add_metadata(
            "gemma3.rope.scaling.type",
            GgufValue::Str("linear".to_string()),
        );
        w.add_metadata("gemma3.rope.scaling.factor", GgufValue::F32(8.0_f32));
        w.add_metadata("tokenizer.ggml.model", GgufValue::Str("llama".to_string()));
        w.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(tokens.into_iter().map(GgufValue::Str).collect()),
        );
        w.add_metadata(
            "tokenizer.ggml.token_type",
            GgufValue::Array(types.into_iter().map(GgufValue::I32).collect()),
        );
        w.add_metadata(
            "tokenizer.ggml.scores",
            GgufValue::Array(scores.into_iter().map(GgufValue::F32).collect()),
        );
        w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(2));
        w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(1));
        w.add_metadata("tokenizer.ggml.add_bos_token", GgufValue::Bool(true));
        let add_t = |wr: &mut GgufV3Writer, name: &str, dims: &[usize], raw: Vec<u8>| {
            wr.add_raw_tensor(name, dims.to_vec(), GGML_TYPE_F32, raw)
                .unwrap();
        };
        add_t(
            &mut w,
            "token_embd.weight",
            &[hidden, vocab],
            make_f32_bytes(hidden * vocab, 1, 0.02),
        );
        add_t(
            &mut w,
            "output_norm.weight",
            &[hidden],
            make_norm_bytes(hidden, 2, 0.9),
        );
        let (qd, kvd) = (n_qh * hd, n_kvh * hd);
        for l in 0..layers {
            add_t(
                &mut w,
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 10 + l, 0.9),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q.weight"),
                &[hidden, qd],
                make_f32_bytes(hidden * qd, 20 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k.weight"),
                &[hidden, kvd],
                make_f32_bytes(hidden * kvd, 21 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_v.weight"),
                &[hidden, kvd],
                make_f32_bytes(hidden * kvd, 22 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_output.weight"),
                &[qd, hidden],
                make_f32_bytes(qd * hidden, 23 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 24 + l * 10, 0.95),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 25 + l * 10, 0.92),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.post_attention_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 26 + l * 10, 0.85),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 27 + l * 10, 0.9),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_gate.weight"),
                &[hidden, ffn],
                make_f32_bytes(hidden * ffn, 28 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_up.weight"),
                &[hidden, ffn],
                make_f32_bytes(hidden * ffn, 29 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_down.weight"),
                &[ffn, hidden],
                make_f32_bytes(ffn * hidden, 30 + l * 10, 0.02),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.post_ffw_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 31 + l * 10, 0.85),
            );
        }
        std::fs::write(&g3_path, w.serialize().unwrap()).unwrap();
    }
    assert_eq!(
        detect_dense_gguf_arch(&g3_path),
        Some(DenseGgufArch::Gemma3)
    );
    let g3_cpu = Gemma4GgufEngine::open_cpu_only(&g3_path).unwrap();
    let g3_gpu = Gemma4GgufEngine::open(&g3_path).unwrap();
    assert_eq!(
        g3_cpu.metadata().is_swa,
        vec![true, true, true, true, true, false]
    );
    assert!((g3_cpu.metadata().arch_math.rope_scaling_factor_global - 8.0).abs() < 1e-6);
    assert!(!g3_cpu.metadata().arch_math.use_v_norm);
    let g3_prompt =
        "<start_of_turn>user\nabcdefghijklmnop\n\nhello<end_of_turn>\n<start_of_turn>model\n";
    let c3 = g3_cpu.eval_prompt_logits(g3_prompt).unwrap();
    let g3 = g3_gpu.eval_prompt_logits(g3_prompt).unwrap();
    let g3_err = c3
        .iter()
        .zip(&g3)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(g3_err < 1.5e-2, "Gemma3 CPU vs Metal logits err={g3_err}");
    assert_eq!(
        g3_gpu
            .generate_greedy(g3_prompt, 4)
            .unwrap()
            .generated_tokens,
        g3_cpu
            .generate_greedy(g3_prompt, 4)
            .unwrap()
            .generated_tokens
    );
    let _ = std::fs::remove_file(&g3_path);
}

#[test]
fn qwen3_cpu_and_metal_parity_with_non_square_q_proj_and_hunyuan_extra_template() {
    // 1) Synthetic Qwen 3 (hidden=16, q_heads=4, kv_heads=2, head_dim=8 => q_dim=32 != hidden=16,
    //    matching Qwen3-4B's wider attention projection, pre-RoPE QK-norm, SwiGLU, untied output).
    let q3_path = std::env::temp_dir().join(format!(
        "tensvode_qwen3_parity_{}_{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    {
        let (hidden, ffn, vocab, n_layers, q_h, kv_h, hd) = (
            16_usize, 32_usize, 32_usize, 2_usize, 4_usize, 2_usize, 8_usize,
        );
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let mut w = GgufV3Writer::new();
        w.add_metadata("general.architecture", GgufValue::Str("qwen3".to_string()));
        w.add_metadata("qwen3.block_count", GgufValue::U32(n_layers as u32));
        w.add_metadata("qwen3.embedding_length", GgufValue::U32(hidden as u32));
        w.add_metadata("qwen3.feed_forward_length", GgufValue::U32(ffn as u32));
        w.add_metadata("qwen3.attention.head_count", GgufValue::U32(q_h as u32));
        w.add_metadata("qwen3.attention.head_count_kv", GgufValue::U32(kv_h as u32));
        w.add_metadata("qwen3.attention.key_length", GgufValue::U32(hd as u32));
        w.add_metadata(
            "qwen3.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        w.add_metadata("qwen3.rope.freq_base", GgufValue::F32(1_000_000.0));
        w.add_metadata("qwen3.context_length", GgufValue::U32(40960));
        let mut tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| GgufValue::Str(((b'a' + (i % 26) as u8) as char).to_string()))
            .collect();
        tokens[0] = GgufValue::Str("<|endoftext|>".to_string());
        tokens[1] = GgufValue::Str("<|im_start|>".to_string());
        tokens[2] = GgufValue::Str("<|im_end|>".to_string());
        tokens[3] = GgufValue::Str("<think>".to_string());
        tokens[4] = GgufValue::Str("</think>".to_string());
        let mut types = vec![GgufValue::I32(1); vocab];
        for t in &mut types[..5] {
            *t = GgufValue::I32(3);
        }
        w.add_metadata("tokenizer.ggml.model", GgufValue::Str("gpt2".to_string()));
        w.add_metadata("tokenizer.ggml.tokens", GgufValue::Array(tokens));
        w.add_metadata("tokenizer.ggml.token_type", GgufValue::Array(types));
        w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
        w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2));
        w.add_metadata("tokenizer.ggml.unknown_token_id", GgufValue::U32(0));
        w.add_metadata("tokenizer.ggml.add_bos_token", GgufValue::Bool(false));

        let add_t = |wr: &mut GgufV3Writer, name: &str, dims: &[usize], raw: Vec<u8>| {
            wr.add_raw_tensor(name, dims.to_vec(), GGML_TYPE_F32, raw)
                .unwrap();
        };
        add_t(
            &mut w,
            "token_embd.weight",
            &[hidden, vocab],
            make_f32_bytes(vocab * hidden, 1, 0.08),
        );
        add_t(
            &mut w,
            "output.weight",
            &[hidden, vocab],
            make_f32_bytes(vocab * hidden, 2, 0.06),
        );
        add_t(
            &mut w,
            "output_norm.weight",
            &[hidden],
            make_norm_bytes(hidden, 3, 1.0),
        );
        for l in 0..n_layers {
            add_t(
                &mut w,
                &format!("blk.{l}.attn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 10 + l * 10, 1.0),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q.weight"),
                &[hidden, q_dim],
                make_f32_bytes(q_dim * hidden, 11 + l * 10, 0.05),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k.weight"),
                &[hidden, kv_dim],
                make_f32_bytes(kv_dim * hidden, 12 + l * 10, 0.05),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_v.weight"),
                &[hidden, kv_dim],
                make_f32_bytes(kv_dim * hidden, 13 + l * 10, 0.05),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_output.weight"),
                &[q_dim, hidden],
                make_f32_bytes(hidden * q_dim, 14 + l * 10, 0.05),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_q_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 15 + l * 10, 1.0),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.attn_k_norm.weight"),
                &[hd],
                make_norm_bytes(hd, 16 + l * 10, 1.0),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_norm.weight"),
                &[hidden],
                make_norm_bytes(hidden, 17 + l * 10, 1.0),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_gate.weight"),
                &[hidden, ffn],
                make_f32_bytes(ffn * hidden, 18 + l * 10, 0.04),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_up.weight"),
                &[hidden, ffn],
                make_f32_bytes(ffn * hidden, 19 + l * 10, 0.04),
            );
            add_t(
                &mut w,
                &format!("blk.{l}.ffn_down.weight"),
                &[ffn, hidden],
                make_f32_bytes(hidden * ffn, 20 + l * 10, 0.04),
            );
        }
        std::fs::write(&q3_path, w.serialize().unwrap()).unwrap();
    }
    assert_eq!(detect_dense_gguf_arch(&q3_path), Some(DenseGgufArch::Qwen3));
    let q3_cpu = Gemma4GgufEngine::open_cpu_only(&q3_path).unwrap();
    let q3_gpu = Gemma4GgufEngine::open(&q3_path).unwrap();
    assert_eq!(q3_cpu.arch(), DenseGgufArch::Qwen3);
    assert!(!q3_cpu.uses_hunyuan_extra_template());
    assert!(!q3_cpu.metadata().arch_math.qk_norm_after_rope);
    assert!(q3_cpu.metadata().arch_math.use_swiglu);
    assert!(!q3_cpu.metadata().arch_math.use_post_norms);
    let q3_prompt =
        "<|im_start|>fghijkl<|im_end|><|im_start|>mnop<|im_end|><|im_start|><think></think>";
    let c3 = q3_cpu.eval_prompt_logits(q3_prompt).unwrap();
    let g3 = q3_gpu.eval_prompt_logits(q3_prompt).unwrap();
    let err = c3
        .iter()
        .zip(&g3)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(err < 1.5e-2, "Qwen3 CPU vs Metal logits err={err}");
    assert_eq!(
        q3_gpu
            .generate_greedy(q3_prompt, 4)
            .unwrap()
            .generated_tokens,
        q3_cpu
            .generate_greedy(q3_prompt, 4)
            .unwrap()
            .generated_tokens
    );
    let _ = std::fs::remove_file(&q3_path);
}

#[test]
fn gemma4_json_schema_fsm_enforces_valid_json_and_fails_closed() {
    let mut tokens: Vec<String> = Vec::with_capacity(64);
    let mut token_types: Vec<i32> = Vec::with_capacity(64);
    for (tok, ty) in [
        ("<pad>", 3),
        ("<eos>", 3),
        ("<bos>", 3),
        ("<unk>", 2),
        ("<|turn>", 3),
        ("<turn|>", 3),
        ("hello", 1),
        ("world", 1),
        ("{", 1),
        ("}", 1),
        ("\"", 1),
        (":", 1),
        (",", 1),
        ("ok", 1),
        ("score", 1),
        ("true", 1),
        ("false", 1),
        ("0", 1),
        ("1", 1),
        ("2", 1),
        ("3", 1),
        ("4", 1),
        ("5", 1),
        ("6", 1),
        ("7", 1),
        ("8", 1),
        ("9", 1),
        ("a", 1),
        ("b", 1),
        ("c", 1),
        ("d", 1),
        ("e", 1),
    ] {
        tokens.push(tok.to_string());
        token_types.push(ty);
    }
    while tokens.len() < 64 {
        let idx = tokens.len();
        tokens.push(format!("tok{idx}"));
        token_types.push(1);
    }

    let raw = build_synthetic_gemma4_gguf_custom(None, 2, Some((tokens, token_types)));
    let path = std::env::temp_dir().join(format!(
        "tv_gemma4_json_schema_fsm_{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, &raw).unwrap();
    let cpu = Gemma4GgufEngine::open_cpu_only(&path).unwrap();
    let gpu = Gemma4GgufEngine::open(&path).unwrap();

    let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"},"score":{"type":"integer","enum":[1,2,3]}},"required":["ok","score"],"additionalProperties":false}"#;
    let fsm = tensvode_decode_grammar::JsonSchemaFsm::from_schema_json(schema).unwrap();

    // 1. Unconstrained greedy output on synthetic weights is not valid against the strict schema.
    let unconstrained = cpu.generate_greedy("a", 12).unwrap();
    assert!(
        !fsm.is_complete_valid(&unconstrained.text),
        "synthetic unconstrained output unexpectedly matched strict schema: {:?}",
        unconstrained.text
    );

    // 2. Positive: json_schema FSM forces strictly schema-valid JSON on BOTH CPU and GPU/Metal.
    let mut opts = Qwen4GenerateOptions::new(32, 0.0);
    opts.json_schema = Some(schema.to_string());
    let mut cpu_streamed = String::new();
    let cpu_rep = cpu
        .generate_with_callback("a", &opts, None, |d| {
            cpu_streamed.push_str(d);
            Ok(())
        })
        .unwrap();
    assert_eq!(cpu_streamed, cpu_rep.text);
    assert_eq!(
        cpu_rep.finish_reason, "stop",
        "expected FSM stop completion, got text={:?}",
        cpu_rep.text
    );
    assert!(
        fsm.is_complete_valid(&cpu_rep.text),
        "CPU Gemma4 constrained output failed JsonSchemaFsm: {:?}",
        cpu_rep.text
    );
    let parsed: serde_json::Value = serde_json::from_str(&cpu_rep.text).unwrap();
    assert!(parsed.get("ok").and_then(|v| v.as_bool()).is_some());
    assert!(parsed.get("score").and_then(|v| v.as_i64()).is_some());

    let gpu_rep = gpu.generate_with_options("a", &opts).unwrap();
    assert_eq!(gpu_rep.finish_reason, "stop");
    assert!(
        fsm.is_complete_valid(&gpu_rep.text),
        "GPU Gemma4 constrained output failed JsonSchemaFsm: {:?}",
        gpu_rep.text
    );
    assert_eq!(
        gpu_rep.text, cpu_rep.text,
        "Gemma4 CPU vs GPU json_schema constrained decode must stay bit-aligned"
    );

    // 3. Positive: json_grammar = true (json_object mode without explicit schema) yields valid JSON object.
    let mut obj_opts = Qwen4GenerateOptions::new(16, 0.0);
    obj_opts.json_grammar = true;
    let obj_rep = cpu.generate_with_options("a", &obj_opts).unwrap();
    let obj_val: serde_json::Value = serde_json::from_str(&obj_rep.text).unwrap();
    assert!(
        obj_val.is_object(),
        "expected JSON object, got {:?}",
        obj_rep.text
    );

    // 4. Negative: malformed json_schema MUST fail-closed (never silently ignored).
    let mut bad_opts = Qwen4GenerateOptions::new(8, 0.0);
    bad_opts.json_schema = Some(r#"{"type":"invalid_schema_type"}"#.to_string());
    assert!(matches!(
        cpu.generate_with_options("a", &bad_opts),
        Err(CoreError::Config(_))
    ));
    assert!(matches!(
        gpu.generate_with_options("a", &bad_opts),
        Err(CoreError::Config(_))
    ));

    // 5. Negative: unsatisfiable schema against vocabulary fails closed with GrammarDeadlock.
    let mut dead_opts = Qwen4GenerateOptions::new(8, 0.0);
    dead_opts.json_schema = Some(
        r#"{"type":"object","properties":{"zzzz":{"type":"boolean"}},"required":["zzzz"],"additionalProperties":false}"#
            .to_string(),
    );
    assert!(matches!(
        cpu.generate_with_options("a", &dead_opts),
        Err(CoreError::GrammarDeadlock(_))
    ));

    let _ = std::fs::remove_file(&path);
}
