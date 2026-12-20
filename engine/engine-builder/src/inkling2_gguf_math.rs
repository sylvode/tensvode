fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

fn rms_norm_no_gamma(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut sum_sq = 0.0_f64;
    for &v in x {
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    let mean_sq = sum_sq / (x.len() as f64);
    let denom = (mean_sq + f64::from(eps.max(0.0))).sqrt();
    let inv = if denom.is_finite() && denom > 0.0 {
        (1.0_f64 / denom) as f32
    } else {
        0.0_f32
    };
    x.iter().map(|&v| v * inv).collect()
}

fn rms_norm_no_gamma_in_place(x: &mut [f32], eps: f32) {
    if x.is_empty() {
        return;
    }
    let mut sum_sq = 0.0_f64;
    for &v in x.iter() {
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    let mean_sq = sum_sq / (x.len() as f64);
    let denom = (mean_sq + f64::from(eps.max(0.0))).sqrt();
    let inv = if denom.is_finite() && denom > 0.0 {
        (1.0_f64 / denom) as f32
    } else {
        0.0_f32
    };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

fn rms_norm_with_weight(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut sum_sq = 0.0_f64;
    for &v in x {
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    let mean_sq = sum_sq / (x.len() as f64);
    let denom = (mean_sq + f64::from(eps.max(0.0))).sqrt();
    let inv = if denom.is_finite() && denom > 0.0 {
        (1.0_f64 / denom) as f32
    } else {
        0.0_f32
    };
    x.iter()
        .zip(w.iter())
        .map(|(&v, &wv)| v * inv * wv)
        .collect()
}

fn l2_clip_scaled_in_place(v: &mut [f32], scale: Option<&[f32]>, threshold: f32) {
    if let Some(sc) = scale {
        for (x, &s) in v.iter_mut().zip(sc.iter()) {
            *x *= s;
        }
    }
    let mut sum_sq = 0.0_f64;
    for &x in v.iter() {
        let xf = f64::from(x);
        sum_sq += xf * xf;
    }
    let norm = sum_sq.sqrt();
    let thr = f64::from(threshold);
    if norm.is_finite() && norm > thr && norm > 0.0 {
        let factor = (thr / norm) as f32;
        for x in v.iter_mut() {
            *x *= factor;
        }
    }
}

/// Depth attention over normalized block residual outputs (`blocks_norm`) and `cur`.
fn mix_depth(
    blocks_norm: &[Vec<f32>],
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    n_embd: usize,
) -> Vec<Vec<f32>> {
    let cur_norm = rms_norm_no_gamma(cur, 1e-6_f32);
    let n_states = blocks_norm.len() + 1;
    let inv_sqrt = 1.0_f32 / (n_embd as f32).sqrt();
    let mut outputs = Vec::with_capacity(n_queries);
    let mut scores = vec![0.0_f32; n_states];

    for q_idx in 0..n_queries {
        let qv = &query[q_idx * n_embd..(q_idx + 1) * n_embd];
        let mut max_s = f32::NEG_INFINITY;
        for (i, st) in blocks_norm.iter().enumerate() {
            let mut dot = 0.0_f32;
            for (&a, &b) in st.iter().zip(qv.iter()) {
                dot += a * b;
            }
            let s = dot * inv_sqrt;
            scores[i] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut cur_dot = 0.0_f32;
        for (&a, &b) in cur_norm.iter().zip(qv.iter()) {
            cur_dot += a * b;
        }
        let cur_s = cur_dot * inv_sqrt;
        scores[n_states - 1] = cur_s;
        if cur_s > max_s {
            max_s = cur_s;
        }

        let mut sum_e = 0.0_f64;
        let mut exps = vec![0.0_f64; n_states];
        for (slot, &s) in exps.iter_mut().zip(scores.iter()) {
            let e = if s.is_finite() && max_s.is_finite() {
                (f64::from(s) - f64::from(max_s)).exp()
            } else {
                0.0_f64
            };
            *slot = e;
            sum_e += e;
        }
        let inv_sum = if sum_e.is_finite() && sum_e > 0.0 {
            1.0_f64 / sum_e
        } else {
            0.0_f64
        };
        let mut acc = vec![0.0_f32; n_embd];
        for (i, st) in blocks_norm.iter().enumerate() {
            let w = (exps[i] * inv_sum) as f32;
            for (dst, &sv) in acc.iter_mut().zip(st.iter()) {
                *dst += w * sv;
            }
        }
        let w_cur = (exps[n_states - 1] * inv_sum) as f32;
        for (dst, &sv) in acc.iter_mut().zip(cur_norm.iter()) {
            *dst += w_cur * sv;
        }
        outputs.push(acc);
    }
    outputs
}

/// Low-rank cross-pass loop controller: `(1 - forget) * cur + gain * message`.
fn apply_loop_control(cur: &[f32], message: &[f32], ctrl: &LoopControllerWeights) -> Vec<f32> {
    let n_embd = cur.len();
    let cur_n = rms_norm_no_gamma(cur, 1e-6_f32);
    let msg_n = rms_norm_no_gamma(message, 1e-6_f32);
    let mut gate_in = Vec::with_capacity(2 * n_embd);
    gate_in.extend_from_slice(&cur_n);
    gate_in.extend_from_slice(&msg_n);
    let h = ctrl.ctrl_down.matvec(&gate_in);
    let gain = ctrl.ctrl_gain.matvec(&h);
    let forget = ctrl.ctrl_forget.matvec(&h);
    let mut out = vec![0.0_f32; n_embd];
    for i in 0..n_embd {
        let g = gain[i].tanh();
        let f = forget[i].tanh();
        out[i] = cur[i] - f * cur[i] + g * message[i];
    }
    out
}

fn select_top_k_sigmoid(
    logits: &[f32],
    bias: Option<&[f32]>,
    top_k: usize,
    scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid_f32(l)).collect();
    let mut scored: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let b = bias.and_then(|arr| arr.get(i).copied()).unwrap_or(0.0_f32);
            (i, p + b)
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k.min(scored.len()));

    let mut ids = Vec::with_capacity(scored.len());
    let mut weights = Vec::with_capacity(scored.len());
    let mut w_sum = 0.0_f32;
    for (idx, _) in scored {
        let p = probs[idx];
        ids.push(idx);
        weights.push(p);
        w_sum += p;
    }
    let denom = (w_sum + 1e-20_f32).max(1e-20_f32);
    for w in &mut weights {
        *w = (*w / denom) * scale;
    }
    (ids, weights)
}

fn argmax_f32(values: &[f32]) -> u32 {
    if values.is_empty() {
        return 0;
    }
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut found_finite = false;
    for (i, &v) in values.iter().enumerate() {
        if v.is_finite() && (!found_finite || v > best_val) {
            best_val = v;
            best_idx = i;
            found_finite = true;
        }
    }
    best_idx as u32
}

/// Detects runaway degenerate repetition loops: returns `true` iff the tail of `generated`
/// consists of `>= 8` exact consecutive copies of any period `p` in `4..=64` (or `>= 24` copies
/// of a 1..=3 token cycle). Zero false positives on real code/JSON/prose.
pub(crate) fn has_exact_repeat_loop(generated: &[tensvode_core_types::TokenId]) -> bool {
    let n = generated.len();
    if n < 32 {
        return false;
    }
    for p in 1..=3 {
        let reps = 24_usize;
        if n >= p * reps {
            let pat = &generated[n - p..n];
            if (1..reps).all(|k| &generated[n - (k + 1) * p..n - k * p] == pat) {
                return true;
            }
        }
    }
    for p in 4..=64 {
        let reps = 8_usize;
        if n >= p * reps {
            let pat = &generated[n - p..n];
            if (1..reps).all(|k| &generated[n - (k + 1) * p..n - k * p] == pat) {
                return true;
            }
        }
    }
    false
}

/// Applies penalties, optional JSON Schema FSM masking, and `temperature / top_p / min_p`
/// sampling over Inkling2 FP32 logits.
pub(crate) fn sample_inkling2_logits(
    logits: &mut [f32],
    generated: &[tensvode_core_types::TokenId],
    opts: &crate::qwen4_agent_cache::Qwen4GenerateOptions,
    schema_decoder: Option<&crate::json_schema_decoder::JsonSchemaDecoder>,
    rng_state: &mut u64,
) -> CoreResult<u32> {
    let rep_pen = opts.effective_repetition_penalty();
    crate::qwen4_agent_cache::apply_repetition_penalty(logits, generated, rep_pen);
    crate::qwen4_agent_cache::apply_presence_frequency_penalties(
        logits,
        generated,
        opts.presence_penalty,
        opts.frequency_penalty,
    );
    if let Some(dec) = schema_decoder {
        dec.mask_logits(logits)?;
    }
    Ok(crate::qwen4_agent_cache::sample_token_with_top_p_min_p(
        logits,
        opts.temperature,
        opts.top_p,
        opts.min_p,
        rng_state,
    )
    .0)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn causal_short_conv_matches_static_and_dynamic_taps() {
        let mut st = CausalShortConvState::new(4, 4);
        let weight = vec![0.1_f32; 16];
        let dyn_taps = vec![0.5_f32, 0.25, 0.125, 0.0625, 0.5, 0.25, 0.125, 0.0625];
        let y0 = st.step(&[1.0, 2.0, 3.0, 4.0], &weight, Some(&dyn_taps), 4);
        for (i, &val) in y0.iter().enumerate() {
            let expected = (1.6_f32 * ((i + 1) as f32)) / 3.0_f32;
            assert!(
                (val - expected).abs() < 1e-5,
                "step0 mismatch at {i}: {val} vs {expected}"
            );
        }
        let y1 = st.step(&[0.0, 0.0, 0.0, 0.0], &weight, Some(&dyn_taps), 4);
        for (i, &val) in y1.iter().enumerate() {
            let expected = (0.35_f32 * ((i + 1) as f32)) / 3.0_f32;
            assert!(
                (val - expected).abs() < 1e-5,
                "step1 mismatch at {i}: {val} vs {expected}"
            );
        }
    }

    #[test]
    fn sigmoid_top_k_uses_bias_only_for_selection_and_scales_unbiased_probs() {
        let logits = vec![-2.0_f32, 0.0, 2.0, 1.0];
        let bias = vec![5.0_f32, 0.0, 0.0, 0.0];
        let (ids, weights) = select_top_k_sigmoid(&logits, Some(&bias), 2, 8.0);
        assert_eq!(ids, vec![0, 2]);
        let p0 = sigmoid_f32(-2.0);
        let p2 = sigmoid_f32(2.0);
        let sum = p0 + p2;
        assert!((weights[0] - (p0 / sum) * 8.0).abs() < 1e-5);
        assert!((weights[1] - (p2 / sum) * 8.0).abs() < 1e-5);
    }

    #[test]
    fn depth_mix_and_l2_clip_preserve_finite_bounds() {
        let b0 = rms_norm_no_gamma(&[1.0, 2.0, 3.0, 4.0], 1e-6);
        let cur = vec![4.0, 3.0, 2.0, 1.0];
        let q = vec![0.5, -0.5, 0.25, 0.25];
        let mixed = mix_depth(&[b0], &cur, &q, 1, 4);
        assert_eq!(mixed.len(), 1);
        assert!(mixed[0].iter().all(|v| v.is_finite()));

        let mut v = vec![30.0_f32, 40.0];
        l2_clip_scaled_in_place(&mut v, None, 10.0);
        let norm = (v[0] * v[0] + v[1] * v[1]).sqrt();
        assert!((norm - 10.0).abs() < 1e-4);
    }

    #[test]
    fn exact_repeat_loop_detector_catches_runaway_periods_without_false_positives() {
        let normal: Vec<tensvode_core_types::TokenId> = (0..256)
            .map(|i| tensvode_core_types::TokenId((i % 97) as u32))
            .collect();
        assert!(!has_exact_repeat_loop(&normal));

        let mut looped = Vec::new();
        for _ in 0..8 {
            for k in 0..24_u32 {
                looped.push(tensvode_core_types::TokenId(100 + k));
            }
        }
        assert!(has_exact_repeat_loop(&looped));
    }

    #[test]
    fn tv18_inkling2_empty_host_layers_compose_returns_unsupported_without_panicking() {
        let dir = std::env::temp_dir().join(format!(
            "tv_ink2_tv18_empty_layers_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny_ink2.gguf");
        let mut w = tensvode_loader_gguf::GgufV3Writer::new();
        w.add_metadata(
            "general.architecture",
            tensvode_loader_gguf::GgufValue::Str("inkling2_loop".into()),
        );
        w.add_metadata(
            "tokenizer.ggml.tokens",
            tensvode_loader_gguf::GgufValue::Array(vec![
                tensvode_loader_gguf::GgufValue::Str("a".into()),
                tensvode_loader_gguf::GgufValue::Str("b".into()),
            ]),
        );
        w.add_f32_tensor("token_embd.weight", vec![4, 2], &[0.1; 8])
            .unwrap();
        std::fs::write(&gguf_path, w.serialize().unwrap()).unwrap();

        let reader = tensvode_loader_gguf::ShardedGgufReader::open(&gguf_path).unwrap();
        let tokenizer: std::sync::Arc<dyn tensvode_core_traits::Tokenizer> =
            std::sync::Arc::new(reader.extract_embedded_tokenizer().unwrap());
        let meta = tensvode_loader_gguf::Inkling2LoopMetadata {
            block_count: 4,
            context_length: 1_048_576,
            embedding_length: 4,
            feed_forward_length: 4,
            expert_feed_forward_length: 4,
            expert_count: 4,
            expert_used_count: 2,
            head_count: vec![1; 4],
            head_count_kv: vec![1; 4],
            key_length: 4,
            value_length: 4,
            rms_norm_eps: 1e-6,
            sliding_window: 4,
            sliding_window_pattern: vec![true; 4],
            relative_length: 4,
            relative_extent: 4,
            qk_clip: 10.0,
            relative_clip: 10.0,
            log_scale_floor: 1,
            log_scale_alpha: 0.0,
            shortconv_l_cache: 2,
            loop_start: 1,
            loop_end: 3,
            loop_count: 2,
            loop_gate_rank: 2,
            loop_varying: false,
            attn_res_block_size: 2,
            final_logit_softcapping: 0.0,
            expert_weights_scale: 1.0,
            situ_beta: 0.0,
            situ_linear_beta: 0.0,
            vocab_size: 2,
            vocab_size_unpadded: 2,
        };

        // Simulates host-slab release when GPU-resident Inkling2 session takes ownership of weights.
        let engine = Inkling2GgufEngine {
            engine_id: 999_001,
            model_path: gguf_path.clone(),
            reader,
            meta,
            tokenizer,
            json_vocab_pieces: std::sync::OnceLock::new(),
            eos_token_id: 1,
            token_embd_ggml_type: tensvode_loader_gguf::GGML_TYPE_F32,
            token_embd_row_bytes: 16,
            token_embd_norm: Vec::new(),
            output_weight: None,
            output_norm: Vec::new(),
            output_res_query: Vec::new(),
            layers: Vec::new(),
            loop_layers: Vec::new(),
            resident_gpu: None,
            gpu_mutation_epoch: std::sync::atomic::AtomicU64::new(0),
            vision_encoder: std::sync::Mutex::new(None),
            lm_head_lora: None,
        };

        let mut sess = engine.start_chat_session();
        let err = engine
            .compose_step_token(&mut sess, 0, true, false, None)
            .unwrap_err();
        assert!(
            matches!(err, CoreError::Unsupported(_)),
            "empty host layers compose_step_token must return Unsupported without panicking, got {err:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn inkling2_json_schema_fsm_enforces_valid_json_and_fails_closed() {
        let dir = std::env::temp_dir().join(format!(
            "tv_ink2_json_schema_fsm_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny_ink2_json.gguf");

        let vocab_tokens = [
            "<eos>", "x", "{", "}", "\"", ":", ",", "ok", "score", "true", "false", "1", "2", "7",
        ];
        let vocab = vocab_tokens.len();
        let embd = 4_usize;

        let mut w = tensvode_loader_gguf::GgufV3Writer::new();
        w.add_metadata(
            "general.architecture",
            tensvode_loader_gguf::GgufValue::Str("inkling2_loop".into()),
        );
        w.add_metadata(
            "tokenizer.ggml.tokens",
            tensvode_loader_gguf::GgufValue::Array(
                vocab_tokens
                    .iter()
                    .map(|s| tensvode_loader_gguf::GgufValue::Str((*s).to_string()))
                    .collect(),
            ),
        );
        w.add_metadata(
            "tokenizer.ggml.token_type",
            tensvode_loader_gguf::GgufValue::Array(
                (0..vocab)
                    .map(|i| tensvode_loader_gguf::GgufValue::I32(if i == 0 { 3 } else { 1 }))
                    .collect(),
            ),
        );
        w.add_metadata(
            "tokenizer.ggml.eos_token_id",
            tensvode_loader_gguf::GgufValue::U32(0),
        );

        // Positive unit embeddings for every token so `rms_norm(emb) == [1, 1, 1, 1]`.
        let emb_vals = vec![1.0_f32; embd * vocab];
        w.add_f32_tensor("token_embd.weight", vec![embd, vocab], &emb_vals)
            .unwrap();

        // Craft `output.weight` so unconstrained argmax strongly prefers "hello" (+10.0 per dim),
        // while JSON tokens have finite lower scores (`0.5..2.0`) that FSM masking selects cleanly.
        let mut out_vals = Vec::with_capacity(embd * vocab);
        for tok_idx in 0..vocab {
            let weight = match tok_idx {
                0 => -1.0_f32, // <eos>
                1 => 10.0_f32, // "hello" (unconstrained winner!)
                2 => 2.0_f32,  // "{"
                3 => 1.9_f32,  // "}"
                4 => 1.8_f32,  // "\""
                5 => 1.7_f32,  // ":"
                6 => 1.6_f32,  // ","
                7 => 1.5_f32,  // "ok"
                8 => 1.4_f32,  // "score"
                9 => 1.3_f32,  // "true"
                10 => 0.8_f32, // "false"
                11 => 1.2_f32, // "1"
                12 => 1.1_f32, // "2"
                _ => 1.0_f32,  // "7"
            };
            for _ in 0..embd {
                out_vals.push(weight);
            }
        }
        w.add_f32_tensor("output.weight", vec![embd, vocab], &out_vals)
            .unwrap();
        std::fs::write(&gguf_path, w.serialize().unwrap()).unwrap();

        let reader = tensvode_loader_gguf::ShardedGgufReader::open(&gguf_path).unwrap();
        let tokenizer: std::sync::Arc<dyn tensvode_core_traits::Tokenizer> =
            std::sync::Arc::new(reader.extract_embedded_tokenizer().unwrap());
        let output_weight =
            crate::qwen4_gguf::QuantizedGgmlMatrix::from_reader(&reader, "output.weight").unwrap();

        let meta = tensvode_loader_gguf::Inkling2LoopMetadata {
            block_count: 0,
            context_length: 1_048_576,
            embedding_length: embd,
            feed_forward_length: embd,
            expert_feed_forward_length: embd,
            expert_count: 1,
            expert_used_count: 1,
            head_count: Vec::new(),
            head_count_kv: Vec::new(),
            key_length: embd,
            value_length: embd,
            rms_norm_eps: 1e-6,
            sliding_window: 4,
            sliding_window_pattern: Vec::new(),
            relative_length: embd,
            relative_extent: 4,
            qk_clip: 10.0,
            relative_clip: 10.0,
            log_scale_floor: 1,
            log_scale_alpha: 0.0,
            shortconv_l_cache: 2,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            loop_gate_rank: 2,
            loop_varying: false,
            attn_res_block_size: 1,
            final_logit_softcapping: 0.0,
            expert_weights_scale: 1.0,
            situ_beta: 0.0,
            situ_linear_beta: 0.0,
            vocab_size: vocab,
            vocab_size_unpadded: vocab,
        };

        let engine = Inkling2GgufEngine {
            engine_id: 999_002,
            model_path: gguf_path.clone(),
            reader,
            meta,
            tokenizer,
            json_vocab_pieces: std::sync::OnceLock::new(),
            eos_token_id: 0,
            token_embd_ggml_type: tensvode_loader_gguf::GGML_TYPE_F32,
            token_embd_row_bytes: embd * 4,
            token_embd_norm: vec![1.0_f32; embd],
            output_weight: Some(output_weight),
            output_norm: vec![1.0_f32; embd],
            output_res_query: vec![1.0_f32; embd],
            layers: Vec::new(),
            loop_layers: Vec::new(),
            resident_gpu: None,
            gpu_mutation_epoch: std::sync::atomic::AtomicU64::new(0),
            vision_encoder: std::sync::Mutex::new(None),
            lm_head_lora: None,
        };

        let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"},"score":{"type":"integer"}},"required":["ok","score"],"additionalProperties":false}"#;
        let fsm = tensvode_decode_grammar::JsonSchemaFsm::from_schema_json(schema).unwrap();

        // 1. Unconstrained greedy emits "xxxx" (proves logits strongly prefer non-JSON).
        let un_opts = crate::qwen4_agent_cache::Qwen4GenerateOptions::new(4, 0.0);
        let mut noop = |_: &str| Ok(());
        let un_rep = engine
            .generate_with_options_fallible("x", &un_opts, &mut noop)
            .unwrap();
        assert_eq!(un_rep.text, "xxxx");
        assert!(!fsm.is_complete_valid(&un_rep.text));

        // 2. Positive: json_schema FSM forces strictly schema-valid JSON & streams identical deltas.
        let mut opts = crate::qwen4_agent_cache::Qwen4GenerateOptions::new(32, 0.0);
        opts.json_schema = Some(schema.to_string());
        let mut streamed = String::new();
        let mut cb = |d: &str| {
            streamed.push_str(d);
            Ok(())
        };
        let rep = engine
            .generate_with_options_fallible("x", &opts, &mut cb)
            .unwrap();
        assert_eq!(streamed, rep.text);
        assert_eq!(rep.finish_reason, "stop");
        assert!(
            fsm.is_complete_valid(&rep.text),
            "Inkling2 constrained output failed JsonSchemaFsm: {:?}",
            rep.text
        );
        let parsed: serde_json::Value = serde_json::from_str(&rep.text).unwrap();
        assert_eq!(parsed.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert!(parsed.get("score").and_then(|v| v.as_i64()).is_some());

        // 3. Positive: json_grammar = true emits valid JSON object `{}` (stops cleanly).
        let mut obj_opts = crate::qwen4_agent_cache::Qwen4GenerateOptions::new(16, 0.0);
        obj_opts.json_grammar = true;
        let mut noop2 = |_: &str| Ok(());
        let obj_rep = engine
            .generate_with_options_fallible("x", &obj_opts, &mut noop2)
            .unwrap();
        let obj_val: serde_json::Value = serde_json::from_str(&obj_rep.text).unwrap();
        assert!(obj_val.is_object(), "expected JSON object, got {:?}", obj_rep.text);

        // 4. Negative: malformed json_schema fails closed with CoreError::Config.
        let mut bad_opts = crate::qwen4_agent_cache::Qwen4GenerateOptions::new(8, 0.0);
        bad_opts.json_schema = Some(r#"{"type":"not_a_json_type"}"#.to_string());
        let mut noop3 = |_: &str| Ok(());
        assert!(matches!(
            engine.generate_with_options_fallible("x", &bad_opts, &mut noop3),
            Err(CoreError::Config(_))
        ));

        // 5. Negative: unsatisfiable schema against vocab fails closed with GrammarDeadlock.
        let mut dead_opts = crate::qwen4_agent_cache::Qwen4GenerateOptions::new(8, 0.0);
        dead_opts.json_schema = Some(
            r#"{"type":"object","properties":{"missing_key":{"type":"boolean"}},"required":["missing_key"],"additionalProperties":false}"#
                .to_string(),
        );
        let mut noop4 = |_: &str| Ok(());
        assert!(matches!(
            engine.generate_with_options_fallible("x", &dead_opts, &mut noop4),
            Err(CoreError::GrammarDeadlock(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
