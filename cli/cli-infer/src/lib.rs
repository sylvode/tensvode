//! `tensvode-cli-infer` -- `tv infer`, `tv serve`, `tv classify`, `tv redact`, `tv embed`,
//! and `tv rerank` local inference & OpenAI-compatible HTTP serving subcommands.

pub mod chat_repl;
#[allow(clippy::collapsible_if, clippy::chunks_exact_to_as_chunks)]
pub mod hotswap_manager;
#[allow(clippy::collapsible_if, clippy::chunks_exact_to_as_chunks)]
pub mod openai_serve;
pub mod quant_control_http;
mod quant_control_verifier;
pub use chat_repl::run_cli_chat;
pub use hotswap_manager::{
    HotSwapSnapshotManager, HotSwapStatus, ServedSnapshot, SnapshotExecutionIdentity,
};
pub use openai_serve::{
    PdServeRole, ServePdOptions, ServeRuntimeOptions, run_cli_serve_with_options,
    run_cli_serve_with_pd, run_cli_serve_with_runtime, serve_model_dir_on_listener_bounded,
    serve_tvqpack_on_listener_bounded,
};
pub use quant_control_http::{
    DEFAULT_QUANT_PLAN_CONTEXT_TOKENS, QUANT_TICKET_ALGORITHM_ED25519,
    QUANT_TICKET_DOMAIN_ACTIVATE, QUANT_TICKET_DOMAIN_ROLLBACK, QUANT_TICKET_DOMAIN_STAGE,
    QuantControlTicket, QuantEd25519Verifier, QuantTenantArtifact, QuantTicketDomain,
    derive_quant_isolation_domain_id, is_ops_role, scrub_sensitive_text, sign_quant_control_ticket,
};
pub use tensvode_server_core::{RealtimeServeConfig, TrajectoryTapConfig};

use std::path::Path;
use std::time::Instant;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_decode_dflash::DFlash2DraftSpec;
use tensvode_engine_core::{CancellationToken, TensvodeEngine};
use tensvode_engine_sdk::{create_tier0_engine, load_local_model_engine};
use tensvode_runtime_request::{
    ClassifyRequest, EmbedRequest, GenerateRequest, LengthOverflowPolicy, RedactRequest,
    RerankRequest,
};

fn load_cli_engine(model_path: Option<&Path>) -> CoreResult<TensvodeEngine> {
    match model_path {
        Some(path) => load_local_model_engine(path),
        None => Ok(create_tier0_engine()),
    }
}

pub fn run_cli_infer(prompt: &str, max_tokens: usize) -> CoreResult<String> {
    run_cli_infer_with_draft(prompt, max_tokens, 0)
}

pub fn run_cli_infer_with_draft(
    prompt: &str,
    max_tokens: usize,
    draft_k: usize,
) -> CoreResult<String> {
    run_cli_infer_with_options(None, prompt, max_tokens, draft_k, 0.0)
}

pub fn run_cli_infer_with_options(
    model_dir: Option<&Path>,
    prompt: &str,
    max_tokens: usize,
    draft_k: usize,
    temperature: f32,
) -> CoreResult<String> {
    run_cli_infer_with_draft_model(model_dir, None, prompt, max_tokens, draft_k, temperature)
}

pub fn run_cli_infer_with_draft_model(
    model_dir: Option<&Path>,
    draft_model_dir: Option<&Path>,
    prompt: &str,
    max_tokens: usize,
    draft_k: usize,
    temperature: f32,
) -> CoreResult<String> {
    run_cli_infer_with_images(
        model_dir,
        draft_model_dir,
        &[],
        None,
        prompt,
        max_tokens,
        draft_k,
        temperature,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_cli_infer_with_images(
    model_dir: Option<&Path>,
    draft_model_dir: Option<&Path>,
    images: &[String],
    mmproj_path: Option<&Path>,
    prompt: &str,
    max_tokens: usize,
    draft_k: usize,
    temperature: f32,
) -> CoreResult<String> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(CoreError::Config(
            "temperature must be a finite value >= 0.0",
        ));
    }

    let draft_spec = match draft_model_dir {
        Some(dir) => {
            if temperature != 0.0 {
                return Err(CoreError::Config(
                    "DFlash2 draft model requires deterministic greedy verification (temperature == 0.0)",
                ));
            }
            Some(DFlash2DraftSpec::load_from_directory(dir)?)
        }
        None => None,
    };

    let effective_draft_k = match &draft_spec {
        Some(spec) if draft_k == 0 => spec.block_size.min(8),
        _ => draft_k,
    };
    let dflash_suffix = match &draft_spec {
        Some(spec) => {
            let taps_csv = spec
                .target_layer_ids
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                " dflash2_block_size={} dflash2_taps=[{}]",
                spec.block_size, taps_csv
            )
        }
        None => String::new(),
    };

    if let Some(p) = model_dir {
        if tensvode_engine_sdk::is_tvqpack_dir(p) {
            let t_load = Instant::now();
            let engine = tensvode_engine_sdk::TvqPackRuntimeEngine::open(p)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let report = engine.generate_tokens(prompt, max_tokens.max(1), temperature)?;
            return Ok(format!(
                "generated_tokens={} finish_reason={} restored_prefix={} load_ms={:.1} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1} tvqpack_root={} engram_rows={} output={:?}{}",
                report.generated_token_count,
                report.finish_reason,
                report.restored_prefix,
                load_ms,
                report.ttft_ms,
                report.itl_ms,
                report.decode_tok_s,
                report.total_ms,
                engine.root_digest_hex(),
                report.verified_engram_rows_read,
                report.text,
                dflash_suffix
            ));
        }
        if tensvode_engine_sdk::Ds41RealConfig::is_ds41_hf_dir(p) {
            let t_load = Instant::now();
            let engine = tensvode_engine_sdk::Ds41RealEngine::open_hf_dir(p)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let spec =
                engine.generate_tokens_speculative(prompt, max_tokens.max(1), temperature)?;
            let report = &spec.base;
            return Ok(format!(
                "generated_tokens={} finish_reason={} restored_prefix=0 load_ms={:.1} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1} backend={} used_dspark={} verify_cycles={} mean_tok_per_cycle={:.2} draft_ms={:.2} verify_ms={:.2} metal4_nax={} engram_rows={} output={:?}{}",
                report.generated_tokens.len(),
                report.finish_reason,
                load_ms,
                report.ttft_ms,
                report.itl_ms,
                report.decode_tok_s,
                report.total_ms,
                report.backend_label,
                spec.used_dspark,
                spec.verify_cycles,
                spec.mean_tokens_per_cycle,
                spec.total_draft_ms,
                spec.total_verify_ms,
                tensvode_engine_sdk::Ds41RealEngine::metal4_nax_active(),
                report.verified_engram_rows_read,
                report.text,
                dflash_suffix
            ));
        }
        if tensvode_engine_sdk::detect_dense_gguf_arch(p).is_some() {
            let t_load = Instant::now();
            let engine = tensvode_engine_sdk::Gemma4GgufEngine::open(p)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let report = engine.generate_tokens(prompt, max_tokens.max(1), temperature)?;
            return Ok(format!(
                "generated_tokens={} finish_reason={} restored_prefix={} load_ms={:.1} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1} output={:?}{}",
                report.generated_token_count,
                report.finish_reason,
                report.restored_prefix,
                load_ms,
                report.ttft_ms,
                report.itl_ms,
                report.decode_tok_s,
                report.total_ms,
                report.text,
                dflash_suffix
            ));
        }
        if tensvode_engine_sdk::is_qwen4exp_gguf(p) {
            let t_load = Instant::now();
            let engine = tensvode_engine_sdk::Qwen4ExpGgufEngine::open(p)?;
            if let Some(spec) = &draft_spec {
                let target_vocab = engine.hyperparams().vocab_size.unwrap_or(0);
                let target_layers = engine.main_layer_count();
                spec.validate_against_target(target_vocab, target_layers)?;
            }
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let report = engine.generate_greedy(prompt, max_tokens.max(1))?;
            return Ok(format!(
                "generated_tokens={} finish_reason={} restored_prefix={} load_ms={:.1} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1} output={:?}{}",
                report.generated_token_count,
                report.finish_reason,
                report.restored_prefix,
                load_ms,
                report.ttft_ms,
                report.itl_ms,
                report.decode_tok_s,
                report.total_ms,
                report.text,
                dflash_suffix
            ));
        }
        if tensvode_engine_sdk::is_inkling2_loop_gguf(p) {
            let t_load = Instant::now();
            let engine = tensvode_engine_sdk::Inkling2GgufEngine::open(p)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
            let report = if images.is_empty() {
                engine.generate_greedy(prompt, max_tokens.max(1))?
            } else {
                engine.generate_greedy_with_images(
                    prompt,
                    images,
                    mmproj_path,
                    max_tokens.max(1),
                )?
            };
            return Ok(format!(
                "generated_tokens={} finish_reason={} restored_prefix={} load_ms={:.1} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1} output={:?}{}",
                report.generated_token_count,
                report.finish_reason,
                report.restored_prefix,
                load_ms,
                report.ttft_ms,
                report.itl_ms,
                report.decode_tok_s,
                report.total_ms,
                report.text,
                dflash_suffix
            ));
        }
    }
    if !images.is_empty() {
        return Err(CoreError::Unsupported(
            "--image multimodal input is currently supported on Inkling-2-Mini GGUF models with mmproj-F16.gguf",
        ));
    }
    let t_load = Instant::now();
    let engine = load_cli_engine(model_dir)?;
    if let Some(spec) = &draft_spec {
        let cfg = engine.model_config();
        let target_layers = cfg.num_gqa_layers + cfg.num_recurrent_layers;
        spec.validate_against_target(cfg.vocab_size, target_layers)?;
    }
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let sampling = SamplingParams {
        temperature: f64::from(temperature),
        ..SamplingParams::default()
    };
    let req = GenerateRequest {
        request_id: RequestId(1),
        domain: IsolationDomainId::authorized_public(),
        prompt: prompt.as_bytes().to_vec(),
        max_new_tokens: max_tokens.max(1),
        sampling,
        stop_strings: Vec::new(),
        draft_k: effective_draft_k,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
        priority: 0,
    };
    let cancel = CancellationToken::new();
    let t_start = Instant::now();
    let mut ttft_ms: Option<f64> = None;
    let resp = engine.generate_with_callback(&req, &cancel, |chunk| {
        if ttft_ms.is_none() && !chunk.is_empty() {
            ttft_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(())
    })?;
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let ttft = ttft_ms.unwrap_or(total_ms);
    let decode_ms = (total_ms - ttft).max(0.0);
    let decode_tokens = resp.generated_token_count.saturating_sub(1);
    let decode_tok_s = if decode_tokens > 0 && decode_ms > 0.0 {
        (decode_tokens as f64) / (decode_ms / 1000.0)
    } else if resp.generated_token_count > 0 && total_ms > 0.0 {
        (resp.generated_token_count as f64) / (total_ms / 1000.0)
    } else {
        0.0
    };
    let itl_ms = if decode_tokens > 0 {
        decode_ms / (decode_tokens as f64)
    } else {
        0.0
    };
    Ok(format!(
        "generated_tokens={} finish_reason={:?} restored_prefix={} load_ms={:.1} ttft_ms={:.1} itl_ms={:.1} decode_tok_s={:.2} total_ms={:.1} output={:?}{}",
        resp.generated_token_count,
        resp.finish_reason,
        resp.restored_prefix_tokens,
        load_ms,
        ttft,
        itl_ms,
        decode_tok_s,
        total_ms,
        resp.text,
        dflash_suffix
    ))
}

pub fn run_cli_classify(payload: &str) -> CoreResult<String> {
    run_cli_classify_with_model(None, payload)
}

pub fn run_cli_classify_with_model(model_dir: Option<&Path>, payload: &str) -> CoreResult<String> {
    let engine = load_cli_engine(model_dir)?;
    let req = ClassifyRequest {
        request_id: RequestId(2),
        payload: payload.as_bytes().to_vec(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    };
    let resp = engine.classify(&req)?;
    Ok(format!(
        "label={} anomaly_score={:.4} anomalous={} windows={}",
        resp.predicted_label,
        resp.anomaly_score,
        resp.is_anomalous,
        resp.truncation.windows_evaluated
    ))
}

pub fn run_cli_redact(payload: &str) -> CoreResult<String> {
    run_cli_redact_with_model(None, payload)
}

pub fn run_cli_redact_with_model(model_dir: Option<&Path>, payload: &str) -> CoreResult<String> {
    let engine = load_cli_engine(model_dir)?;
    let req = RedactRequest {
        request_id: RequestId(3),
        payload: payload.as_bytes().to_vec(),
        as_utf8_text: true,
        mask_replacement: "[REDACTED]".to_string(),
        overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
    };
    let resp = engine.redact(&req)?;
    Ok(format!(
        "spans={} redacted={:?}",
        resp.tagged_spans.len(),
        resp.redacted_text.unwrap_or_default()
    ))
}

pub fn run_cli_embed(payload: &str) -> CoreResult<String> {
    run_cli_embed_with_model(None, payload)
}

pub fn run_cli_embed_with_model(model_dir: Option<&Path>, payload: &str) -> CoreResult<String> {
    let engine = load_cli_engine(model_dir)?;
    let req = EmbedRequest {
        request_id: RequestId(4),
        payload: payload.as_bytes().to_vec(),
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    };
    let resp = engine.embed(&req)?;
    let norm = resp.vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    Ok(format!(
        "space={} dims={} l2_norm={:.4} head=[{:.4}, {:.4}]",
        resp.embedding_space_id,
        resp.vector.len(),
        norm,
        resp.vector.first().copied().unwrap_or(0.0),
        resp.vector.get(1).copied().unwrap_or(0.0)
    ))
}

pub fn run_cli_rerank(query: &str, candidates: &[&str]) -> CoreResult<String> {
    run_cli_rerank_with_model(None, query, candidates)
}

pub fn run_cli_rerank_with_model(
    model_dir: Option<&Path>,
    query: &str,
    candidates: &[&str],
) -> CoreResult<String> {
    let engine = load_cli_engine(model_dir)?;
    let cands: Vec<Vec<u8>> = if candidates.is_empty() {
        vec![
            b"benign systemd timer".to_vec(),
            b"suspicious uid=0 shell spawn".to_vec(),
        ]
    } else {
        candidates.iter().map(|s| s.as_bytes().to_vec()).collect()
    };
    let req = RerankRequest {
        request_id: RequestId(5),
        query: query.as_bytes().to_vec(),
        candidates: cands,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
    };
    let resp = engine.rerank(&req)?;
    let top = resp
        .ranked
        .first()
        .map_or((0, 0.0), |r| (r.candidate_index, r.relevance_score));
    Ok(format!(
        "candidates={} top_candidate={} top_score={:.4}",
        resp.ranked.len(),
        top.0,
        top.1
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn cli_infer_executes_all_five_security_subcommands() {
        assert!(
            run_cli_infer("ALERT login", 2)
                .unwrap()
                .contains("generated_tokens=")
        );
        assert!(
            run_cli_classify("SELECT 1=1")
                .unwrap()
                .contains("anomaly_score=")
        );
        assert!(run_cli_redact("key=secret").unwrap().contains("spans="));
        assert!(
            run_cli_embed("kernel panic")
                .unwrap()
                .contains("space=tv-sec-emb-v1")
        );
        assert!(
            run_cli_rerank("root shell", &["cron", "su root"])
                .unwrap()
                .contains("top_candidate=")
        );
    }

    #[test]
    fn cli_infer_with_draft_model_validates_target_and_enforces_greedy_lock() {
        let base = std::env::temp_dir().join(format!(
            "tensvode_cli_infer_dflash2_test_{}",
            std::process::id()
        ));
        let valid_dir = base.join("valid_tier0_draft");
        let mismatch_dir = base.join("mismatch_draft");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&valid_dir).unwrap();
        std::fs::create_dir_all(&mismatch_dir).unwrap();

        let valid_cfg = r#"{
  "architectures": ["DFlash2DraftModel"],
  "hidden_size": 128,
  "num_hidden_layers": 2,
  "num_target_layers": 3,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 32,
  "intermediate_size": 256,
  "vocab_size": 1024,
  "is_causal": false,
  "eos_token_id": 1023,
  "dflash_config": {
    "block_size": 4,
    "conv_group_size": 4,
    "conv_kernel_size": 2,
    "mask_token_id": 1020,
    "selector_rank": 16,
    "selector_top_k": 4,
    "target_layer_ids": [0, 2]
  }
}"#;
        std::fs::write(valid_dir.join("config.json"), valid_cfg).unwrap();
        std::fs::write(valid_dir.join("model.safetensors"), b"stub").unwrap();

        let mismatch_cfg = valid_cfg.replace("\"vocab_size\": 1024", "\"vocab_size\": 248320");
        std::fs::write(mismatch_dir.join("config.json"), mismatch_cfg).unwrap();
        std::fs::write(mismatch_dir.join("model.safetensors"), b"stub").unwrap();

        // Matching draft model succeeds in greedy mode and reports dflash2 summary fields.
        let out = run_cli_infer_with_draft_model(None, Some(&valid_dir), "ALERT login", 2, 0, 0.0)
            .unwrap();
        assert!(out.contains("generated_tokens="));
        assert!(out.contains("dflash2_block_size=4"));
        assert!(out.contains("dflash2_taps=[0,2]"));

        // Non-zero temperature is rejected with CoreError::Config.
        let temp_err =
            run_cli_infer_with_draft_model(None, Some(&valid_dir), "ALERT login", 2, 0, 0.7)
                .unwrap_err();
        assert!(matches!(temp_err, CoreError::Config(_)));

        // Target/draft vocab mismatch is rejected with CoreError::Config.
        let mismatch_err =
            run_cli_infer_with_draft_model(None, Some(&mismatch_dir), "ALERT login", 2, 0, 0.0)
                .unwrap_err();
        assert!(matches!(mismatch_err, CoreError::Config(_)));

        let _ = std::fs::remove_dir_all(&base);
    }
}
