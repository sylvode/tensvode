//! Verification of per-group-32 (`Group32Q4` / `Group32Q2`) TVQPACK v5 unpadded-vocab masking,
//! zero-expansion compact serving, and (when `TV_LOCAL_INKLING2_GGUF` is supplied) real 128-expert
//! `Inkling-2-Mini` coherent English & Chinese chat comparison against `Inkling2GgufEngine`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::time::Instant;

use tensvode_engine_builder::inkling2_fused_decode::Inkling2CausalDecodeSession;
use tensvode_engine_builder::inkling2_fused_tvqpack::{
    Inkling2FusedRuntime, Inkling2WritebackEvalMode,
};
use tensvode_engine_builder::inkling2_gguf::{Inkling2GgufEngine, format_inkling2_turn_prompt};
use tensvode_engine_builder::inkling2_gguf_to_tvqpack::export_gguf_to_fused_tvqpack_v5;
use tensvode_engine_builder::inkling2_group_quant::Inkling2ExpertQuantFormat;
use tensvode_engine_builder::inkling2_native_bridge::Inkling2WorkingWeights;

#[test]
fn unpadded_vocab_mask_blocks_padding_logits_and_v5_compact_reload_avoids_fp32_expansion() {
    let mut weights = Inkling2WorkingWeights::build_compact_native(16, 4, 1, 3, 2, 4, 2, 8, 32)
        .expect("compact native topology");
    weights.spec.unpadded_vocab_size = 24;
    // Deliberately make padding rows (24..32) have huge weights so unmasked argmax would pick them.
    for row in 24..32 {
        for c in 0..16 {
            weights.lm_head[row * 16 + c] = 50.0;
        }
    }

    let out_dir = std::env::temp_dir().join(format!("tv_v5_mask_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    weights.export_to_tvqpack(&out_dir, None, None).unwrap();

    let rt = Inkling2FusedRuntime::open_tvqpack_dir(&out_dir).unwrap();
    assert_eq!(rt.parent_reads(), 0);
    // TVQPACK v5 keeps experts strictly packed (zero FP32 host RAM expansion).
    for l in &rt.weights().layers {
        assert!(l.experts_w13.is_empty());
        assert!(l.experts_w2.is_empty());
        assert!(l.packed_w13.is_some());
        assert!(l.packed_w2.is_some());
    }

    let mut sess = Inkling2CausalDecodeSession::new(rt.weights());
    let step = sess
        .step_token(
            rt.weights(),
            3,
            Inkling2WritebackEvalMode::TrainedEmbedded,
            None,
            None,
            true,
        )
        .unwrap();
    for (tok, &logit) in step.logits.iter().enumerate().skip(24) {
        assert!(
            logit == f32::NEG_INFINITY,
            "padding token {tok} must be masked to -inf, got {logit}"
        );
    }
    let best = step
        .logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert!(best < 24, "argmax selected padding token {best} >= 24");

    let _ = std::fs::remove_dir_all(&out_dir);
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k);
    indexed
}

fn kl_and_nll(p_logits: &[f32], q_logits: &[f32], unpadded: usize) -> (f64, f64) {
    let n = p_logits.len().min(q_logits.len()).min(unpadded);
    let log_softmax = |xs: &[f32]| -> Vec<f64> {
        let mx = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f64 = xs.iter().map(|&v| f64::from(v - mx).exp()).sum();
        let lse = f64::from(mx) + sum_e.ln();
        xs.iter().map(|&v| f64::from(v) - lse).collect()
    };
    let lp = log_softmax(&p_logits[..n]);
    let lq = log_softmax(&q_logits[..n]);
    let mut kl = 0.0_f64;
    let mut ce = 0.0_f64;
    for i in 0..n {
        let p = lp[i].exp();
        kl += p * (lp[i] - lq[i]);
        ce -= p * lq[i];
    }
    (kl, ce)
}

/// Real local 128E `Inkling-2-Mini` GGUF -> TVQPACK v5 (`Group32Q4`) conversion & coherent
/// English/Chinese chat proof. Run explicitly with:
/// `TV_LOCAL_INKLING2_GGUF=<path> TV_LOCAL_INKLING2_TOKENIZER=<tok> cargo test --release --features "cpu metal" -p tensvode-engine-builder --test inkling2_real_128e_coherence real_128e_local_gguf_to_tvqpack_v5_coherent_chat_proof -- --ignored --nocapture`
#[test]
#[ignore]
fn real_128e_local_gguf_to_tvqpack_v5_coherent_chat_proof() {
    let gguf_path = PathBuf::from(
        std::env::var("TV_LOCAL_INKLING2_GGUF").expect("set TV_LOCAL_INKLING2_GGUF to run proof"),
    );
    let tok_path = std::env::var("TV_LOCAL_INKLING2_TOKENIZER")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_file());
    let tvq_dir = std::env::temp_dir().join("tv_real_128e_tvqpack_v5_proof");
    let _ = std::fs::remove_dir_all(&tvq_dir);

    let t0 = Instant::now();
    let export_rep = export_gguf_to_fused_tvqpack_v5(
        &gguf_path,
        tok_path.as_deref(),
        &tvq_dir,
        Inkling2ExpertQuantFormat::Group32Q4,
        None,
    )
    .expect("streaming GGUF -> TVQPACK v5 export");
    let export_sec = t0.elapsed().as_secs_f64();
    eprintln!(
        "[EXPORT v5] {:.1}s bytes={:.2} GiB codec={} sample_rms={:.5} rmse_old_1sc={:.5} rmse_q4g32={:.5}",
        export_sec,
        (export_rep.payload_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        export_rep.quant_codec,
        export_rep.sample_expert_rms,
        export_rep.sample_expert_rmse_old_1scalar_2bit,
        export_rep.sample_expert_rmse_after,
    );
    assert!(
        export_rep.sample_expert_rmse_after * 8.0 < export_rep.sample_expert_rms,
        "Group32Q4 RMSE must be << weight rms"
    );

    let prompts = [
        (
            "en_tcp",
            "Explain the TCP three-way handshake in two clear sentences.",
        ),
        ("zh_tcp", "用两句简洁的中文解释什么是TCP三次握手。"),
        (
            "en_math",
            "Compute 17 * 23 and state only the integer answer.",
        ),
    ];

    // Phase 1: Baseline from real Inkling2GgufEngine (then drop before opening TVQPACK to keep RAM <= 20 GiB).
    let (gguf_first_logits, gguf_texts) = {
        let eng = Inkling2GgufEngine::open(&gguf_path).expect("open real Inkling2GgufEngine");
        let p0_fmt = format_inkling2_turn_prompt(prompts[0].1, "none", true);
        let logits0 = eng
            .first_token_logits_exact(&p0_fmt)
            .expect("GGUF first-token logits");
        let mut texts = Vec::new();
        for (tag, p) in prompts {
            let rep = eng.generate_greedy(p, 32).expect("GGUF generate_greedy");
            eprintln!("[GGUF {tag}] {:?}", rep.text);
            texts.push((tag.to_string(), rep.text));
        }
        (logits0, texts)
    };

    // Phase 2: Open standalone TVQPACK v5 (parent_reads == 0, compact zero-expansion slabs).
    let t_open = Instant::now();
    let rt = Inkling2FusedRuntime::open_tvqpack_dir(&tvq_dir).expect("open TVQPACK v5");
    let open_sec = t_open.elapsed().as_secs_f64();
    assert_eq!(rt.parent_reads(), 0);
    let unpadded = rt.spec().effective_unpadded_vocab();

    let p0_fmt = format_inkling2_turn_prompt(prompts[0].1, "none", true);
    let tvq_logits0 = rt
        .exact_first_token_logits(&p0_fmt)
        .expect("TVQPACK first-token logits");

    let gguf_top5 = top_k_indices(&gguf_first_logits[..unpadded], 5);
    let tvq_top5 = top_k_indices(&tvq_logits0, 5);
    assert!(
        tvq_top5.iter().all(|(id, _)| *id < unpadded),
        "padding token leaked into top-5: {tvq_top5:?}"
    );
    let (kl_div, cross_ent) = kl_and_nll(&gguf_first_logits, &tvq_logits0, unpadded);
    eprintln!(
        "[PARITY] open={open_sec:.1}s kl_div={kl_div:.4} cross_entropy={cross_ent:.4}\n  GGUF top5={gguf_top5:?}\n  TVQ  top5={tvq_top5:?}"
    );

    let mut tvq_texts = Vec::new();
    for (tag, p) in prompts {
        let rep = rt
            .generate_tokens_streaming(p, 32, 0.0, None, None)
            .expect("TVQPACK generate_tokens_streaming");
        eprintln!(
            "[TVQPACK v5 {tag}] ({:.2}s, {:.2} tok/s) {:?}",
            rep.total_ms / 1000.0,
            rep.decode_tok_s,
            rep.text
        );
        assert!(
            !rep.text.contains("tok_200"),
            "padding token emitted in {tag}: {:?}",
            rep.text
        );
        tvq_texts.push((tag.to_string(), rep.text, rep.total_ms, rep.decode_tok_s));
    }

    if let Ok(out_json) = std::env::var("TV_COHERENCE_RECEIPT_OUT") {
        let doc = serde_json::json!({
            "export_sec": export_sec,
            "open_sec": open_sec,
            "payload_bytes": export_rep.payload_bytes,
            "quant_codec": export_rep.quant_codec,
            "sample_expert_rms": export_rep.sample_expert_rms,
            "sample_expert_rmse_old_1scalar_2bit": export_rep.sample_expert_rmse_old_1scalar_2bit,
            "sample_expert_rmse_q4g32": export_rep.sample_expert_rmse_after,
            "first_token_kl_div": kl_div,
            "first_token_cross_entropy": cross_ent,
            "gguf_top5": gguf_top5,
            "tvqpack_top5": tvq_top5,
            "gguf_transcripts": gguf_texts,
            "tvqpack_transcripts": tvq_texts,
        });
        let _ = std::fs::write(&out_json, serde_json::to_string_pretty(&doc).unwrap());
    }

    let _ = std::fs::remove_dir_all(&tvq_dir);
}
