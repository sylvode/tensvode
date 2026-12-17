//! Serving identity receipts (TV-01 / TV-02 / J1), strict real-model enforcement,
//! and verifiable LoRA candidate loading (TV-09 / J3).

use std::path::{Path, PathBuf};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    Gemma4GgufEngine, Inkling2GgufEngine, ModelIdentityReceipt, Qwen4ExpGgufEngine,
    TvqPackRuntimeEngine, compute_model_identity_receipt,
    compute_model_identity_receipt_with_any_lora, create_tier0_engine, detect_dense_gguf_arch,
    is_inkling2_loop_gguf, is_qwen4exp_gguf, is_tvqpack_dir, load_hf_engine_with_any_lora,
    load_local_model_engine,
};

use super::{ServeAccessMode, ServeBackend, ServePdOptions, ServerState, write_json_string};

/// Runtime serving options extending `tv serve` with strict real-model enforcement,
/// LoRA candidate adapter loading, security hardening, SSD KV cache, and J1/J3 run tracking.
#[derive(Clone, Debug, Default)]
pub struct ServeRuntimeOptions {
    pub pd: ServePdOptions,
    pub adapter_dir: Option<PathBuf>,
    pub require_real_model: bool,
    pub run_id: Option<String>,
    pub alias: Option<String>,
    pub access: ServeAccessMode,
    pub api_key: Option<String>,
    pub cors_origin: Option<String>,
    pub kv_cache_dir: Option<PathBuf>,
    pub kv_cache_max_mib: Option<usize>,
}

impl ServeRuntimeOptions {
    /// Returns true if either `--require-real-model` or `TV_REQUIRE_REAL_MODEL=1` /
    /// `TV_STRICT_MODEL=1` is active.
    #[must_use]
    pub fn strict_real_model(&self) -> bool {
        self.require_real_model
            || env_truthy("TV_REQUIRE_REAL_MODEL")
            || env_truthy("TV_STRICT_MODEL")
    }

    #[must_use]
    pub fn effective_run_id(&self) -> Option<String> {
        self.run_id.clone().or_else(|| {
            std::env::var("TV_RUN_ID")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
    }

    /// Returns the explicit trimmed non-empty `--alias <name>` override, if configured.
    #[must_use]
    pub fn effective_alias(&self) -> Option<&str> {
        self.alias
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }
}

fn env_truthy(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Propagates `--kv-cache-dir` and `--kv-cache-max-mib` into `TV_QWEN4_SSD_CACHE_*`
/// environment variables before backend initialization so the AEAD-encrypted 4 KiB
/// MFlashKV L2 cache activates seamlessly.
#[allow(unsafe_code)]
pub(super) fn apply_kv_cache_env_from_options(opts: &ServeRuntimeOptions) {
    if let Some(ref dir) = opts.kv_cache_dir {
        if !dir.as_os_str().is_empty() {
            // SAFETY: invoked at single-threaded `tv serve` startup before opening
            // the resident engine backend or spawning listener worker threads.
            unsafe {
                std::env::set_var("TV_QWEN4_SSD_CACHE_DIR", dir);
            }
        }
    }
    if let Some(max_mib) = opts.kv_cache_max_mib {
        let mib = max_mib.max(1);
        let max_pages = mib.saturating_mul(256);
        // SAFETY: invoked at single-threaded `tv serve` startup before opening
        // the resident engine backend or spawning listener worker threads.
        unsafe {
            std::env::set_var("TV_QWEN4_SSD_CACHE_MAX_MIB", mib.to_string());
            std::env::set_var("TV_QWEN4_SSD_CACHE_MAX_PAGES", max_pages.to_string());
        }
    }
}

pub(super) fn load_serve_backend_and_receipt(
    model_dir: Option<&Path>,
    opts: &ServeRuntimeOptions,
) -> CoreResult<(String, ServeBackend, ModelIdentityReceipt)> {
    apply_kv_cache_env_from_options(opts);
    let run_id = opts.effective_run_id();
    let alias_override = opts.effective_alias();
    if model_dir.is_none() {
        if opts.strict_real_model() {
            return Err(CoreError::Config(
                "strict/eval mode requires an explicit real --model path; demo tensvode-tier0 rejected",
            ));
        }
        if opts.adapter_dir.is_some() {
            return Err(CoreError::Config(
                "--adapter requires an explicit real --model path",
            ));
        }
        let id = alias_override.unwrap_or("tensvode-tier0").to_string();
        let backend = ServeBackend::Tier0(Box::new(create_tier0_engine()));
        let receipt = compute_model_identity_receipt(
            None,
            &id,
            backend.backend_label(),
            None,
            run_id.as_deref(),
        )?;
        return Ok((id, backend, receipt));
    }

    let path = model_dir.ok_or(CoreError::Config("missing model path"))?;
    if !path.exists() {
        return Err(CoreError::IoError(format!(
            "explicit --model path does not exist: {}",
            path.display()
        )));
    }

    if let Some(adapter_dir) = opts.adapter_dir.as_deref() {
        let (engine, adapter) = load_hf_engine_with_any_lora(path, adapter_dir)?;
        let default_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tensvode-local");
        let id = alias_override.unwrap_or(default_id).to_string();
        let backend = ServeBackend::Tier0(Box::new(engine));
        let receipt = compute_model_identity_receipt_with_any_lora(
            Some(path),
            &id,
            backend.backend_label(),
            Some(&adapter),
            run_id.as_deref(),
        )?;
        return Ok((id, backend, receipt));
    }

    if is_tvqpack_dir(path) {
        let engine = TvqPackRuntimeEngine::open(path)?;
        let default_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_else(|| engine.model_family());
        let id = alias_override.unwrap_or(default_id).to_string();
        let receipt = engine.identity_receipt(&id, run_id.as_deref());
        return Ok((id, ServeBackend::TvqPack(Box::new(engine)), receipt));
    }

    let (default_id, backend) = if let Some(dense_arch) = detect_dense_gguf_arch(path) {
        let engine = Gemma4GgufEngine::open(path)?;
        let id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(dense_arch.gguf_arch_str())
            .to_string();
        (id, ServeBackend::Gemma4(Box::new(engine)))
    } else if is_qwen4exp_gguf(path) {
        let engine = Qwen4ExpGgufEngine::open(path)?;
        let id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("qwen4-35b-a3b")
            .to_string();
        (id, ServeBackend::Qwen4(Box::new(engine)))
    } else if is_inkling2_loop_gguf(path) {
        let engine = Inkling2GgufEngine::open(path)?;
        let id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inkling2-mini")
            .to_string();
        (id, ServeBackend::Inkling2(Box::new(engine)))
    } else {
        let engine = load_local_model_engine(path)?;
        let id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tensvode-local")
            .to_string();
        (id, ServeBackend::Tier0(Box::new(engine)))
    };
    let id = alias_override.map_or(default_id, str::to_string);

    let receipt = compute_model_identity_receipt(
        Some(path),
        &id,
        backend.backend_label(),
        None,
        run_id.as_deref(),
    )?;
    Ok((id, backend, receipt))
}

pub(super) fn format_health_json(state: &ServerState) -> String {
    let snap = state.active_payload();
    let r = &snap.receipt;
    let backend_label = snap.backend.backend_label();
    let mut body = String::from("{\"status\":\"ok\",\"model\":");
    write_json_string(&mut body, &state.model_id);
    body.push_str(",\"model_id\":");
    write_json_string(&mut body, &state.model_id);
    body.push_str(",\"backend\":");
    write_json_string(&mut body, backend_label);
    body.push_str(",\"quantization\":");
    write_json_string(&mut body, &r.quantization);
    body.push_str(",\"base_sha256\":");
    write_json_string(&mut body, &r.base_sha256);
    body.push_str(",\"adapter_sha256\":");
    write_json_string(&mut body, &r.adapter_sha256);
    body.push_str(",\"tokenizer_sha256\":");
    write_json_string(&mut body, &r.tokenizer_sha256);
    body.push_str(",\"template_sha256\":");
    write_json_string(&mut body, &r.template_sha256);
    body.push_str(",\"run_id\":");
    write_json_string(&mut body, &r.run_id);
    body.push_str(&format!(
        ",\"is_demo\":{},\"is_demo_model\":{},\"multi_batches\":{},\"weight_reads_saved\":{},\"receipt\":{}}}",
        r.is_demo,
        r.is_demo,
        state.batcher.multi_batches_executed(),
        state.batcher.weight_reads_saved_total(),
        r.to_json_string(),
    ));
    body
}

pub(super) fn format_models_json(state: &ServerState) -> String {
    let snap = state.active_payload();
    let ctx = snap.backend.context_length();
    let backend_label = snap.backend.backend_label();
    let r = &snap.receipt;
    let mut body = String::from("{\"object\":\"list\",\"data\":[{\"id\":");
    write_json_string(&mut body, &state.model_id);
    body.push_str(",\"model_id\":");
    write_json_string(&mut body, &state.model_id);
    body.push_str(",\"object\":\"model\",\"owned_by\":\"tensvode\",\"backend\":");
    write_json_string(&mut body, backend_label);
    body.push_str(",\"quantization\":");
    write_json_string(&mut body, &r.quantization);
    body.push_str(",\"base_sha256\":");
    write_json_string(&mut body, &r.base_sha256);
    body.push_str(",\"adapter_sha256\":");
    write_json_string(&mut body, &r.adapter_sha256);
    body.push_str(",\"tokenizer_sha256\":");
    write_json_string(&mut body, &r.tokenizer_sha256);
    body.push_str(",\"template_sha256\":");
    write_json_string(&mut body, &r.template_sha256);
    body.push_str(",\"run_id\":");
    write_json_string(&mut body, &r.run_id);
    body.push_str(&format!(
        ",\"context_length\":{ctx},\"max_model_len\":{ctx},\"is_demo\":{},\"is_demo_model\":{},\"tensvode_receipt\":{}}}]}}",
        r.is_demo,
        r.is_demo,
        r.to_json_string(),
    ));
    body
}

pub(super) fn format_startup_banner(
    local_addr: std::net::SocketAddr,
    receipt: &ModelIdentityReceipt,
    load_ms: f64,
) -> String {
    let base_short = &receipt.base_sha256[..receipt.base_sha256.len().min(12)];
    let adp_short = if receipt.adapter_sha256.is_empty() {
        "none"
    } else {
        &receipt.adapter_sha256[..receipt.adapter_sha256.len().min(12)]
    };
    format!(
        "tensvode OpenAI server listening on http://{local_addr} | model={} | source={} | backend={} | quant={} | is_demo={} | base_sha256={base_short} | adapter_sha256={adp_short} | load_ms={load_ms:.1}",
        receipt.model_id,
        receipt.model_source,
        receipt.backend,
        receipt.quantization,
        receipt.is_demo,
    )
}
