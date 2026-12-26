//! `tensvode-cli-infer` -- `tv infer`, `tv serve`, `tv classify`, `tv redact`, `tv embed`,
//! and `tv rerank` local inference & OpenAI-compatible HTTP serving subcommands.

pub mod chat_repl;
#[allow(clippy::collapsible_if, clippy::chunks_exact_to_as_chunks)]
pub mod hotswap_manager;
#[allow(clippy::collapsible_if, clippy::chunks_exact_to_as_chunks)]
pub mod openai_serve;
pub mod quant_control_http;
mod quant_control_verifier;
pub mod serve_action_decisions_http;
pub mod serve_decisions_multiquery;
pub mod serve_native_http;
pub use chat_repl::run_cli_chat;
pub use hotswap_manager::{
    HotSwapSnapshotManager, HotSwapStatus, ServedSnapshot, SnapshotExecutionIdentity,
};
pub use openai_serve::{
    PdServeRole, ServePdOptions, ServeRuntimeOptions, current_scoped_execution_config,
    run_cli_serve_with_options, run_cli_serve_with_pd, run_cli_serve_with_runtime,
    run_cli_serve_with_runtime_and_execution, serve_model_dir_on_listener_bounded,
    serve_model_dir_on_listener_bounded_with_execution, serve_native_bundle_on_listener_bounded,
    serve_tvqpack_on_listener_bounded, with_scoped_execution_config,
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
use tensvode_engine_sdk::{
    BackendKind, BackendSelectionPolicy, DeviceExecutionMode, RequestedExecutionConfig,
    create_tier0_engine, load_local_model_engine,
};
use tensvode_runtime_request::{
    ClassifyRequest, EmbedRequest, GenerateRequest, LengthOverflowPolicy, RedactRequest,
    RerankRequest,
};

fn probe_rocm_hip_library_exists() -> bool {
    if let Ok(custom) = std::env::var("TV_ROCM_HIP_LIB") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Path::new(trimmed).exists();
        }
    }
    if let Ok(rocm_path) = std::env::var("ROCM_PATH") {
        let trimmed = rocm_path.trim().trim_end_matches('/');
        if !trimmed.is_empty()
            && (Path::new(&format!("{trimmed}/lib/libamdhip64.so")).exists()
                || Path::new(&format!("{trimmed}/lib64/libamdhip64.so")).exists())
        {
            return true;
        }
    }
    [
        "/opt/rocm/lib/libamdhip64.so",
        "/opt/rocm/lib64/libamdhip64.so",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
        "/usr/lib64/libamdhip64.so",
        "/usr/lib/libamdhip64.so",
    ]
    .iter()
    .any(|p| Path::new(p).exists())
}

fn count_visible_linux_kfd_gpu_nodes() -> Option<usize> {
    let nodes_dir = Path::new("/sys/class/kfd/kfd/topology/nodes");
    if !nodes_dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(nodes_dir).ok()?;
    let mut gpu_nodes = 0_usize;
    for entry in entries.flatten() {
        let props = entry.path().join("properties");
        if let Ok(raw) = std::fs::read_to_string(props) {
            for line in raw.lines() {
                let mut parts = line.split_whitespace();
                if parts.next() == Some("simd_count")
                    && let Some(val_str) = parts.next()
                    && let Ok(simds) = val_str.parse::<u64>()
                    && simds > 0
                {
                    gpu_nodes += 1;
                }
            }
        }
    }
    Some(gpu_nodes)
}

fn has_linux_drm_render_node() -> bool {
    let dri = Path::new("/dev/dri");
    if !dri.is_dir() {
        return false;
    }
    std::fs::read_dir(dri).ok().is_some_and(|entries| {
        entries.flatten().any(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|name| name.starts_with("renderD"))
        })
    })
}

/// Validates an explicit `--backend` / `--device` / `--execution` contract against compiled Cargo
/// features AND live host hardware availability (`D14`), failing closed without silent CPU fallback.
pub fn validate_requested_execution_config(cfg: &RequestedExecutionConfig) -> CoreResult<()> {
    match cfg.backend {
        BackendSelectionPolicy::Auto => Ok(()),
        BackendSelectionPolicy::Explicit(BackendKind::Cpu) => {
            if cfg!(not(feature = "cpu")) {
                return Err(CoreError::Unsupported(
                    "requested `--backend cpu` is not compiled into this binary (rebuild with `--features cpu`)",
                ));
            }
            if cfg.device_ordinal != 0 {
                return Err(CoreError::Config(
                    "invalid --device ordinal for `--backend cpu` (host CPU exposes ordinal 0)",
                ));
            }
            if cfg.execution_mode_explicit && cfg.execution_mode == DeviceExecutionMode::Streamed {
                return Err(CoreError::Unsupported(
                    "requested `--execution streamed` requires a discrete GPU accelerator backend, not `--backend cpu`",
                ));
            }
            Ok(())
        }
        BackendSelectionPolicy::Explicit(BackendKind::Rocm) => {
            if cfg!(not(feature = "rocm")) {
                return Err(CoreError::Unsupported(
                    "requested `--backend rocm` is not compiled into this binary (rebuild with `--features rocm`)",
                ));
            }
            if !cfg!(target_os = "linux") {
                return Err(CoreError::Unsupported(
                    "requested `--backend rocm` is unavailable on this host OS (AMD ROCm/HIP requires Linux with `/dev/kfd` and `libamdhip64.so`; silent CPU fallback forbidden)",
                ));
            }
            if !Path::new("/dev/kfd").exists() {
                return Err(CoreError::Unsupported(
                    "requested `--backend rocm` failed: `/dev/kfd` kernel fusion driver node is absent on this host (silent CPU fallback forbidden)",
                ));
            }
            if !has_linux_drm_render_node() {
                return Err(CoreError::Unsupported(
                    "requested `--backend rocm` failed: no `/dev/dri/renderD*` AMD GPU device node is present on this host",
                ));
            }
            if !probe_rocm_hip_library_exists() {
                return Err(CoreError::Unsupported(
                    "requested `--backend rocm` failed: `libamdhip64.so` runtime library was not found on this host",
                ));
            }
            for env_key in ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"] {
                if let Ok(vis) = std::env::var(env_key) {
                    let trimmed = vis.trim();
                    let count = if trimmed.is_empty() || trimmed == "-1" {
                        0
                    } else {
                        trimmed.split(',').filter(|s| !s.trim().is_empty()).count()
                    };
                    if usize::from(cfg.device_ordinal) >= count {
                        return Err(CoreError::Config(
                            "requested `--device` ordinal exceeds visible AMD ROCm devices in HIP/ROCR_VISIBLE_DEVICES",
                        ));
                    }
                }
            }
            if let Some(kfd_gpus) = count_visible_linux_kfd_gpu_nodes() {
                if kfd_gpus == 0 {
                    return Err(CoreError::Unsupported(
                        "requested `--backend rocm` failed: zero AMD KFD GPU topology nodes detected on this host",
                    ));
                }
                if usize::from(cfg.device_ordinal) >= kfd_gpus {
                    return Err(CoreError::Config(
                        "requested `--device` ordinal exceeds physical AMD KFD GPU count on this host",
                    ));
                }
            }
            Ok(())
        }
        BackendSelectionPolicy::Explicit(BackendKind::Cuda) => {
            if cfg!(not(feature = "cuda")) {
                return Err(CoreError::Unsupported(
                    "requested `--backend cuda` is not compiled into this binary (rebuild with `--features cuda`)",
                ));
            }
            if cfg!(target_os = "macos") {
                return Err(CoreError::Unsupported(
                    "requested `--backend cuda` is unavailable on macOS (silent CPU fallback forbidden)",
                ));
            }
            if cfg!(target_os = "linux") {
                if !Path::new("/dev/nvidiactl").exists()
                    && !Path::new("/proc/driver/nvidia/version").exists()
                {
                    return Err(CoreError::Unsupported(
                        "requested `--backend cuda` failed: no NVIDIA CUDA kernel driver detected on this host",
                    ));
                }
                let dev_node = format!("/dev/nvidia{}", cfg.device_ordinal);
                if Path::new("/dev/nvidiactl").exists() && !Path::new(&dev_node).exists() {
                    return Err(CoreError::Config(
                        "requested `--device` ordinal has no matching `/dev/nvidia<N>` device node on this host",
                    ));
                }
            }
            Ok(())
        }
        BackendSelectionPolicy::Explicit(BackendKind::Metal) => {
            if cfg!(not(feature = "metal")) {
                return Err(CoreError::Unsupported(
                    "requested `--backend metal` is not compiled into this binary (rebuild with `--features metal`)",
                ));
            }
            if !cfg!(target_os = "macos") {
                return Err(CoreError::Unsupported(
                    "requested `--backend metal` requires macOS Apple Metal GPU (silent CPU fallback forbidden)",
                ));
            }
            if cfg.device_ordinal != 0 {
                return Err(CoreError::Config(
                    "invalid --device ordinal for `--backend metal` (Apple Silicon unified GPU exposes ordinal 0)",
                ));
            }
            Ok(())
        }
        BackendSelectionPolicy::Explicit(BackendKind::Cann) => {
            if cfg!(not(feature = "cann")) {
                return Err(CoreError::Unsupported(
                    "requested `--backend cann` is not compiled into this binary (rebuild with `--features cann`)",
                ));
            }
            if !cfg!(target_os = "linux") {
                return Err(CoreError::Unsupported(
                    "requested `--backend cann` requires Linux with Ascend CANN driver (silent CPU fallback forbidden)",
                ));
            }
            let dev_node = format!("/dev/davinci{}", cfg.device_ordinal);
            if !Path::new("/dev/davinci_manager").exists() && !Path::new(&dev_node).exists() {
                return Err(CoreError::Unsupported(
                    "requested `--backend cann` failed: Ascend Da Vinci NPU device node is absent on this host",
                ));
            }
            Ok(())
        }
        BackendSelectionPolicy::Explicit(_) => Err(CoreError::Unsupported(
            "requested `--backend` is not compiled or hardware-verified for inference dispatch",
        )),
    }
}

/// Verifies that an opened runtime backend label strictly matches any explicit `--backend` policy,
/// catching and blocking silent fallback to CPU (`D14`).
pub fn verify_loaded_backend_matches_policy(
    actual_backend_label: &str,
    cfg: &RequestedExecutionConfig,
) -> CoreResult<()> {
    let Some(expected) = cfg.backend.explicit_kind() else {
        return Ok(());
    };
    let lower = actual_backend_label.to_ascii_lowercase();
    let detected = if lower.contains("rocm") || lower.contains("hip") || lower.contains("gfx") {
        Some(BackendKind::Rocm)
    } else if lower.contains("cuda") || lower.contains("sm_") {
        Some(BackendKind::Cuda)
    } else if lower.contains("metal") || lower.contains("apple") {
        Some(BackendKind::Metal)
    } else if lower.contains("cann") || lower.contains("ascend") {
        Some(BackendKind::Cann)
    } else if lower.contains("cpu") || lower.contains("scalar") || lower.contains("tier0") {
        Some(BackendKind::Cpu)
    } else {
        None
    };

    match expected {
        BackendKind::Cpu => {
            if let Some(kind) = detected
                && kind != BackendKind::Cpu
            {
                return Err(CoreError::Unsupported(
                    "loaded model runtime bound a hardware accelerator despite explicit `--backend cpu`",
                ));
            }
            Ok(())
        }
        accel => {
            if detected != Some(accel) {
                return Err(CoreError::Unsupported(
                    "loaded model runtime did not bind requested explicit `--backend` accelerator (silent CPU fallback forbidden)",
                ));
            }
            Ok(())
        }
    }
}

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
    run_cli_infer_with_execution(
        model_dir,
        draft_model_dir,
        images,
        mmproj_path,
        prompt,
        max_tokens,
        draft_k,
        temperature,
        RequestedExecutionConfig::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_cli_infer_with_execution(
    model_dir: Option<&Path>,
    draft_model_dir: Option<&Path>,
    images: &[String],
    mmproj_path: Option<&Path>,
    prompt: &str,
    max_tokens: usize,
    draft_k: usize,
    temperature: f32,
    execution_config: RequestedExecutionConfig,
) -> CoreResult<String> {
    validate_requested_execution_config(&execution_config)?;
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
            verify_loaded_backend_matches_policy(engine.backend_label(), &execution_config)?;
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
            verify_loaded_backend_matches_policy(engine.backend_label(), &execution_config)?;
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
            verify_loaded_backend_matches_policy(engine.serve_backend_label(), &execution_config)?;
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
            let actual_lbl = match engine.resident_backend_kind() {
                Some(kind) => kind.qwen4_serve_label(),
                None => "cpu-qwen4",
            };
            verify_loaded_backend_matches_policy(actual_lbl, &execution_config)?;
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
            let actual_lbl = match engine.resident_backend_kind() {
                Some(kind) => kind.inkling2_serve_label(),
                None => "cpu-inkling2",
            };
            verify_loaded_backend_matches_policy(actual_lbl, &execution_config)?;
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
    if model_dir.is_some() {
        let lbl = if engine.has_resident_session() {
            engine.backend_arch_tag()
        } else {
            "tier0-cpu"
        };
        verify_loaded_backend_matches_policy(lbl, &execution_config)?;
    }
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

pub fn run_cli_chat_with_execution(
    model_path: &Path,
    max_tokens: usize,
    effort: Option<&str>,
    think_budget: Option<usize>,
    execution_config: RequestedExecutionConfig,
) -> CoreResult<String> {
    validate_requested_execution_config(&execution_config)?;
    run_cli_chat(model_path, max_tokens, effort, think_budget)
}

pub fn run_cli_classify(payload: &str) -> CoreResult<String> {
    run_cli_classify_with_model(None, payload)
}

pub fn run_cli_classify_with_model(model_dir: Option<&Path>, payload: &str) -> CoreResult<String> {
    run_cli_classify_with_execution(model_dir, payload, RequestedExecutionConfig::default())
}

pub fn run_cli_classify_with_execution(
    model_dir: Option<&Path>,
    payload: &str,
    execution_config: RequestedExecutionConfig,
) -> CoreResult<String> {
    validate_requested_execution_config(&execution_config)?;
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
    run_cli_redact_with_execution(model_dir, payload, RequestedExecutionConfig::default())
}

pub fn run_cli_redact_with_execution(
    model_dir: Option<&Path>,
    payload: &str,
    execution_config: RequestedExecutionConfig,
) -> CoreResult<String> {
    validate_requested_execution_config(&execution_config)?;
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
    run_cli_embed_with_execution(model_dir, payload, RequestedExecutionConfig::default())
}

pub fn run_cli_embed_with_execution(
    model_dir: Option<&Path>,
    payload: &str,
    execution_config: RequestedExecutionConfig,
) -> CoreResult<String> {
    validate_requested_execution_config(&execution_config)?;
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
    run_cli_rerank_with_execution(
        model_dir,
        query,
        candidates,
        RequestedExecutionConfig::default(),
    )
}

pub fn run_cli_rerank_with_execution(
    model_dir: Option<&Path>,
    query: &str,
    candidates: &[&str],
    execution_config: RequestedExecutionConfig,
) -> CoreResult<String> {
    validate_requested_execution_config(&execution_config)?;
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

    #[test]
    fn d14_execution_policy_validation_blocks_unavailable_explicit_accelerators_and_silent_fallback()
     {
        let rocm_cfg =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 0, DeviceExecutionMode::Resident);
        if cfg!(not(feature = "rocm"))
            || !cfg!(target_os = "linux")
            || !Path::new("/dev/kfd").exists()
        {
            let err =
                run_cli_infer_with_execution(None, None, &[], None, "ALERT", 2, 0, 0.0, rocm_cfg)
                    .unwrap_err();
            assert!(matches!(err, CoreError::Unsupported(_)), "got {err:?}");
        }

        // Silent CPU fallback check: if explicit ROCm was requested, a runtime reporting CPU MUST fail closed.
        assert!(verify_loaded_backend_matches_policy("tier0-cpu", &rocm_cfg).is_err());
        assert!(verify_loaded_backend_matches_policy("cpu-inkling2", &rocm_cfg).is_err());
        assert!(verify_loaded_backend_matches_policy("metal-resident", &rocm_cfg).is_err());
        assert!(verify_loaded_backend_matches_policy("rocm-gfx942", &rocm_cfg).is_ok());

        // Invalid CPU ordinal > 0 or `--execution streamed` on `--backend cpu` MUST fail closed.
        let bad_cpu_ord =
            RequestedExecutionConfig::explicit(BackendKind::Cpu, 1, DeviceExecutionMode::Resident);
        assert!(validate_requested_execution_config(&bad_cpu_ord).is_err());
        let bad_cpu_stream =
            RequestedExecutionConfig::explicit(BackendKind::Cpu, 0, DeviceExecutionMode::Streamed);
        assert!(validate_requested_execution_config(&bad_cpu_stream).is_err());
    }
}

pub mod native_bundle_seal {
    use crate::serve_native_http::{
        compute_candidate_model_content_digest, compute_native_manifest_bundle_digest,
        open_verified_regular_member, stream_file_sha256_and_len,
        verify_dir_no_symlinks_or_training_leaks, write_file_atomic_synced, write_json_synced,
    };
    use serde_json::Value;
    use std::fs::{self, File};
    use std::path::Path;
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_model_head::{
        export_head_bundle_to_readout_dir, import_readout_dir_to_head_bundle,
    };
    use tensvode_model_ir::*;

    pub fn parse_native_recipe_strict(raw: &str) -> CoreResult<NativeRecipeV1> {
        reject_duplicate_json_keys(raw)?;
        serde_json::from_str(raw).map_err(|_| CoreError::Config("invalid NativeRecipeV1 JSON"))
    }

    pub fn build_native_obs_triplet_json(
        bsha: &str,
        h: usize,
        tsha: &str,
    ) -> CoreResult<([ObservationSiteContract; 3], [String; 3])> {
        let prep = sha256_hex(b"tv-native-preprocess-v1");
        let mk = |site: &str, p: usize, l: usize, v: usize, sel: &str| {
            let mut c =
                ObservationSiteContract::from_runtime_feature_mode(bsha, site, h, v, p, "cpu")?;
            (c.layer_index, c.token_selection) = (l, sel.into());
            (c.preprocess_sha256, c.template_sha256) = (prep.clone(), tsha.into());
            c.validate()?;
            let js = c.to_json_string();
            Ok::<_, CoreError>((c, js))
        };
        let (c0, r0) = mk("loop1.raw_h1", 1, 3, 4, OBS_TOKEN_STATE_BOUNDARY)?;
        let (c1, r1) = mk("loop1.raw_h1", 1, 3, 4, OBS_TOKEN_CHOICE_BOUNDARY)?;
        let (c2, r2) = mk(
            OBS_SITE_EPILOGUE_POST_MIX_NORM,
            3,
            5,
            10,
            "last_valid_causal",
        )?;
        Ok(([c0, c1, c2], [r0, r1, r2]))
    }

    pub fn ensure_tvqpack_tokenizer_64hex(bdir: &Path) -> CoreResult<String> {
        let tp = bdir.join("tokenizer.json");
        if !tp.is_file() {
            let min =
                br#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]}}"#;
            write_file_atomic_synced(&tp, min)?;
        }
        let mut tf = File::open(&tp).map_err(|e| CoreError::IoError(e.to_string()))?;
        let sha = stream_file_sha256_and_len(&mut tf, 32 << 20)?.1;
        let qmp = bdir.join("quant.manifest.json");
        if qmp.is_file() {
            let raw = fs::read(&qmp).map_err(|e| CoreError::IoError(e.to_string()))?;
            let mut qm: Value =
                serde_json::from_slice(&raw).map_err(|_| CoreError::Config("qm"))?;
            if let Some(o) = qm.as_object_mut() {
                o.insert("tokenizer_sha256".into(), Value::String(sha.clone()));
            }
            write_json_synced(bdir, "quant.manifest.json", &qm)?;
        }
        Ok(sha)
    }

    pub fn export_verified_readout_sha(bundle: &HeadBundle, dir: &Path) -> CoreResult<String> {
        let _ = export_head_bundle_to_readout_dir(bundle, dir)?;
        Ok(import_readout_dir_to_head_bundle(dir)?.0.content_sha256())
    }

    pub fn seal_native_manifest_in_place(
        dir: &Path,
        rel_id: &str,
        rec: &NativeRecipeV1,
        fc_rel: &str,
        exp_dig: &str,
    ) -> CoreResult<NativeCompositeManifestV1> {
        let actual = compute_candidate_model_content_digest(dir)?;
        if actual != exp_dig {
            return Err(CoreError::ArtifactVerify(
                "model_content_digest drifted prior to seal",
            ));
        }
        let mut files = Vec::new();
        for rel in verify_dir_no_symlinks_or_training_leaks(dir)? {
            if rel != "native.json" {
                let mut mf = open_verified_regular_member(dir, &rel)?.1;
                let (sz, sha) = stream_file_sha256_and_len(&mut mf, 64 << 30)?;
                let role = rel.split('/').next().unwrap_or("member");
                files.push(serde_json::json!({"role": role, "relative_path": rel, "size_bytes": sz, "sha256": sha}));
            }
        }
        let bb = if dir.join("backbone/quant.manifest.json").is_file() {
            "backbone/quant.manifest.json"
        } else {
            "backbone/config.json"
        };
        let (ow, fam, pred, z64) = (
            &rec.backbone_owner,
            &rec.family,
            &rec.forecast.profile,
            "0".repeat(64),
        );
        let gp = serde_json::to_string(&rec.trunk.generation_passes).unwrap_or_default();
        let fl = serde_json::to_string(&files).unwrap_or_default();
        let raw = format!(
            r#"{{"schema":"{TV_NATIVE_COMPOSITE_SCHEMA_V1}","release_id":"{rel_id}","entry":"native.forward","family":"{fam}","backbone_owner":"{ow}","components":{{"{ow}":"{bb}","direct":"heads/direct/decision_config.json","forecast":"{fc_rel}","router":"heads/router/decision_config.json","language":"{ow}#lm_head"}},"readouts":{{"state":"{}","choice":"{}","language":"{}"}},"generation_passes":{gp},"predictor":"{pred}","external_model_reads":false,"context_baseline_tokens":{DEFAULT_CONTEXT_BASELINE_1M},"model_content_digest":"{actual}","calibrator_for_model_digest":"{actual}","bundle_digest":"{z64}","capabilities":[{{"family":"{fam}","source_layout":"native_composite_v1","dtype":"fp32","backend":"cpu","scope":"inference","op":"native.forward","direction":"forward","mode":"resident"}}],"files":{fl}}}"#,
            rec.taps.state, rec.taps.choice, rec.taps.language
        );
        let mut m: NativeCompositeManifestV1 =
            serde_json::from_str(&raw).map_err(|_| CoreError::Config("manifest"))?;
        m.bundle_digest = compute_native_manifest_bundle_digest(&m)?;
        m.validate_strict()?;
        write_json_synced(dir, "native.json", &m)?;
        Ok(m)
    }
}
