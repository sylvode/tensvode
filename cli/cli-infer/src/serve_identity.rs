//! Serving identity receipts (TV-01 / TV-02 / J1), strict real-model enforcement,
//! and verifiable LoRA candidate loading (TV-09 / J3).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    Ds41RealConfig, Ds41RealEngine, Gemma4GgufEngine, Inkling2GgufEngine, ModelIdentityReceipt,
    Qwen4ExpGgufEngine, TvqPackRuntimeEngine, compute_model_identity_receipt,
    compute_model_identity_receipt_with_any_lora, create_tier0_engine, detect_dense_gguf_arch,
    is_inkling2_loop_gguf, is_qwen4exp_gguf, is_tvqpack_dir, load_hf_engine_with_any_lora,
    load_local_model_engine,
};
use tensvode_server_core::RealtimeServeConfig;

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
    pub realtime: RealtimeServeConfig,
    /// Optional explicit JEV-MoR decision head bundle directory (`--jev-head <dir>`).
    pub jev_head_path: Option<PathBuf>,
    /// Explicitly opts into the built-in calibrated dev JEV head (`--allow-builtin-jev` / `TV_ALLOW_BUILTIN_JEV=1`).
    /// Production default is `false` (fail-closed when no head bundle is mounted).
    pub allow_builtin_jev: bool,
    /// Optional immutable `tv-native-composite/v1` release bundle directory or release root (`--native-bundle <dir>`).
    pub native_bundle_path: Option<PathBuf>,
    /// Enforces strict native execution (`--strict`): forbids silent device/model fallback.
    pub strict_native: bool,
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

    /// Returns true if built-in calibrated dev JEV head fallback was explicitly opted in
    /// (`--allow-builtin-jev` or `TV_ALLOW_BUILTIN_JEV=1`).
    #[must_use]
    pub fn effective_allow_builtin_jev(&self) -> bool {
        self.allow_builtin_jev || env_truthy("TV_ALLOW_BUILTIN_JEV")
    }
}

pub(super) fn build_native_serve_identity(
    nrt: &crate::serve_native_http::NativeBundleRuntime,
    bundle_dir: &Path,
    opts: &ServeRuntimeOptions,
) -> CoreResult<(String, ServeBackend, ModelIdentityReceipt)> {
    let snap = nrt.active_snapshot().ok_or(CoreError::Config(
        "opened NativeBundleRuntime has no active snapshot",
    ))?;
    let id = opts
        .effective_alias()
        .unwrap_or(&snap.manifest.release_id)
        .to_string();
    let mut rcpt = compute_model_identity_receipt(
        None,
        &id,
        &snap.executed_backend_label,
        None,
        opts.effective_run_id().as_deref(),
    )?;
    rcpt.is_demo = false;
    rcpt.model_source = bundle_dir.display().to_string();
    rcpt.base_sha256 = snap.manifest.model_content_digest.clone();
    rcpt.artifact_id = snap.manifest.bundle_digest.clone();
    rcpt.quantization = snap.quant_label.clone();
    rcpt.tokenizer_sha256 = snap.tokenizer_sha256.clone();
    rcpt.template_sha256 = snap.generation.template.template_sha256.clone();
    Ok((
        id,
        ServeBackend::Tier0(Box::new(create_tier0_engine())),
        rcpt,
    ))
}

fn env_truthy(key: &str) -> bool {
    std::env::var(key)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Propagates `--kv-cache-dir` and `--kv-cache-max-mib` into the safe explicit
/// `SsdKvRuntimeOverride` registry (zero `unsafe`, zero process-wide `env::set_var`)
/// before backend initialization so the 4 KiB MFlashKV L2 cache activates seamlessly.
pub(super) fn apply_kv_cache_env_from_options(opts: &ServeRuntimeOptions) {
    let cache_dir = opts
        .kv_cache_dir
        .clone()
        .filter(|d| !d.as_os_str().is_empty());
    let max_mib = opts.kv_cache_max_mib.map(|m| m.max(1));
    if cache_dir.is_some() || max_mib.is_some() {
        tensvode_engine_sdk::set_ssd_kv_runtime_override(Some(
            tensvode_engine_sdk::SsdKvRuntimeOverride { cache_dir, max_mib },
        ));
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

    if Ds41RealConfig::is_ds41_hf_dir(path) {
        let engine = Ds41RealEngine::open_hf_dir(path)?;
        let default_id = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("deepseek-v4.1-flash");
        let id = alias_override.unwrap_or(default_id).to_string();
        let backend = ServeBackend::Ds41(Arc::new(engine));
        let receipt = compute_model_identity_receipt(
            Some(path),
            &id,
            backend.backend_label(),
            None,
            run_id.as_deref(),
        )?;
        return Ok((id, backend, receipt));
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
        let wants_jev_tap = opts.jev_head_path.is_some()
            || std::env::var("TV_JEV_HEAD_PATH")
                .ok()
                .is_some_and(|s| !s.trim().is_empty());
        let engine = if wants_jev_tap {
            Qwen4ExpGgufEngine::open_for_compose_tap(path)?
        } else {
            Qwen4ExpGgufEngine::open(path)?
        };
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
    let rt_health = state.realtime.health_snapshot();
    let rt_json = serde_json::to_string(&rt_health).unwrap_or_else(|_| "{}".to_string());
    let quic_port_json = rt_health
        .quic_port
        .map_or_else(|| "null".to_string(), |p| p.to_string());
    let mut quic_adv_json = String::new();
    match rt_health.quic_advertise_addr.as_deref() {
        Some(v) => write_json_string(&mut quic_adv_json, v),
        None => quic_adv_json.push_str("null"),
    }
    let mut ws_adv_json = String::new();
    match rt_health.ws_advertise_url.as_deref() {
        Some(v) => write_json_string(&mut ws_adv_json, v),
        None => ws_adv_json.push_str("null"),
    }
    let mut spki_json = String::new();
    match rt_health.cert_spki_sha256.as_deref() {
        Some(v) => write_json_string(&mut spki_json, v),
        None => spki_json.push_str("null"),
    }
    let mut der_json = String::new();
    match rt_health.cert_der_sha256.as_deref() {
        Some(v) => write_json_string(&mut der_json, v),
        None => der_json.push_str("null"),
    }
    let (ds41_verify_cycles, ds41_rollbacks) = state.realtime.ds41_metrics_snapshot();
    let ssd_kv_json = match snap.backend.ssd_kv_stats() {
        Some(s) => format!(
            "{{\"enabled\":true,\"encrypted\":{},\"hits\":{},\"misses\":{},\"persisted_snapshots\":{},\"cached_snapshots\":{},\"evictions\":{},\"evicted_pages\":{},\"eviction_skips_active_lease\":{},\"active_leases\":{},\"occupied_pages\":{},\"max_pages\":{},\"bytes_written\":{},\"bytes_read\":{}}}",
            s.encrypted,
            s.hits,
            s.misses,
            s.persisted_snapshots,
            s.cached_snapshots,
            s.evictions,
            s.evicted_pages,
            s.eviction_skips_active_lease,
            s.active_leases,
            s.occupied_pages,
            s.max_pages,
            s.bytes_written,
            s.bytes_read,
        ),
        None => "null".to_string(),
    };
    let ext_id = snap.decision_lease.identity_digests(&r.quantization);
    let push_opt_str = |dst: &mut String, opt: Option<&str>| match opt {
        Some(v) => write_json_string(dst, v),
        None => dst.push_str("null"),
    };
    body.push_str(&format!(
        ",\"generation_id\":{},\"cache_namespace\":",
        snap.decision_lease.generation_id
    ));
    write_json_string(&mut body, &snap.decision_lease.cache_namespace);
    body.push_str(",\"source\":");
    write_json_string(&mut body, &r.model_source);
    body.push_str(",\"compose_graph_sha256\":");
    push_opt_str(&mut body, ext_id.compose_graph_sha256.as_deref());
    body.push_str(",\"jev_head_sha256\":");
    push_opt_str(&mut body, ext_id.jev_head_sha256.as_deref());
    body.push_str(",\"jev_head_source\":");
    push_opt_str(&mut body, ext_id.jev_head_source);
    body.push_str(&format!(
        ",\"writeback_enabled\":{}",
        ext_id.writeback_enabled
    ));
    body.push_str(",\"writeback_site\":");
    push_opt_str(&mut body, ext_id.writeback_site.as_deref());
    body.push_str(",\"quant_codec\":");
    push_opt_str(&mut body, ext_id.quant_codec.as_deref());
    body.push_str(",\"abliteration_patch_sha256\":");
    push_opt_str(&mut body, ext_id.abliteration_patch_sha256.as_deref());
    body.push_str(",\"causal_decode_device\":");
    push_opt_str(&mut body, snap.backend.causal_decode_device());
    body.push_str(&format!(
        ",\"is_demo\":{},\"is_demo_model\":{},\"multi_batches\":{},\"weight_reads_saved\":{},\"tcp_ws_ready\":{},\"quic_udp_ready\":{},\"webtransport_ready\":{},\"tcp_port\":{},\"quic_port\":{quic_port_json},\"quic_advertise_addr\":{quic_adv_json},\"ws_advertise_url\":{ws_adv_json},\"cert_spki_sha256\":{spki_json},\"cert_der_sha256\":{der_json},\"max_datagram_payload_bytes\":{},\"active_realtime_sessions\":{},\"max_realtime_sessions\":{},\"ds41_verify_cycles\":{ds41_verify_cycles},\"ds41_rollbacks\":{ds41_rollbacks},\"ssd_kv\":{ssd_kv_json},\"realtime\":{rt_json},\"receipt\":{}}}",
        r.is_demo,
        r.is_demo,
        state.batcher.multi_batches_executed(),
        state.batcher.weight_reads_saved_total(),
        rt_health.tcp_ws_ready,
        rt_health.quic_udp_ready,
        rt_health.webtransport_ready,
        rt_health.tcp_port,
        rt_health.max_datagram_payload_bytes,
        rt_health.active_realtime_sessions,
        rt_health.max_realtime_sessions,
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
    let ext_id = snap.decision_lease.identity_digests(&r.quantization);
    let push_opt_str = |dst: &mut String, opt: Option<&str>| match opt {
        Some(v) => write_json_string(dst, v),
        None => dst.push_str("null"),
    };
    body.push_str(&format!(
        ",\"generation_id\":{},\"cache_namespace\":",
        snap.decision_lease.generation_id
    ));
    write_json_string(&mut body, &snap.decision_lease.cache_namespace);
    body.push_str(",\"source\":");
    write_json_string(&mut body, &r.model_source);
    body.push_str(",\"compose_graph_sha256\":");
    push_opt_str(&mut body, ext_id.compose_graph_sha256.as_deref());
    body.push_str(",\"jev_head_sha256\":");
    push_opt_str(&mut body, ext_id.jev_head_sha256.as_deref());
    body.push_str(",\"jev_head_source\":");
    push_opt_str(&mut body, ext_id.jev_head_source);
    body.push_str(&format!(
        ",\"writeback_enabled\":{}",
        ext_id.writeback_enabled
    ));
    body.push_str(",\"writeback_site\":");
    push_opt_str(&mut body, ext_id.writeback_site.as_deref());
    body.push_str(",\"quant_codec\":");
    push_opt_str(&mut body, ext_id.quant_codec.as_deref());
    body.push_str(",\"abliteration_patch_sha256\":");
    push_opt_str(&mut body, ext_id.abliteration_patch_sha256.as_deref());
    body.push_str(",\"causal_decode_device\":");
    push_opt_str(&mut body, snap.backend.causal_decode_device());
    body.push_str(&format!(
        ",\"context_length\":{ctx},\"max_model_len\":{ctx},\"is_demo\":{},\"is_demo_model\":{},\"tensvode_receipt\":{}",
        r.is_demo,
        r.is_demo,
        r.to_json_string(),
    ));
    if let Some(native_rt) = state.native_runtime()
        && let Some(nb) = native_rt.active_snapshot()
    {
        body.push_str(",\"native_schema\":");
        write_json_string(&mut body, &nb.manifest.schema);
        body.push_str(",\"action_schema\":\"tv-action-request/v1\"");
        body.push_str(&format!(
            ",\"max_choices\":{},\"generation_id\":{},\"activation_epoch\":{}",
            nb.direct_c1.k_max, nb.generation.generation_id, nb.generation.activation_epoch
        ));
        body.push_str(",\"profile_digest\":");
        write_json_string(&mut body, &nb.profile_digest);
        body.push_str(",\"executed_backend\":");
        write_json_string(&mut body, &nb.executed_backend_label);
        body.push_str(
            ",\"supported_tasks\":[\"text\",\"choice\",\"forecast\",\"router\",\"system_one\"]",
        );
        body.push_str(",\"calibration_coverage\":{\"model_content_digest\":");
        write_json_string(&mut body, &nb.calibrator.model_content_digest);
        body.push_str(&format!(
            ",\"min_required_samples\":{}}}",
            nb.calibrator.min_required_samples
        ));
    }
    body.push_str("}]}");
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

static SERVER_NATIVE_RUNTIMES: std::sync::OnceLock<
    std::sync::RwLock<
        std::collections::BTreeMap<usize, Arc<crate::serve_native_http::NativeBundleRuntime>>,
    >,
> = std::sync::OnceLock::new();

pub(crate) fn register_server_native_runtime(
    key: usize,
    rt: Arc<crate::serve_native_http::NativeBundleRuntime>,
) {
    if let Ok(mut g) = SERVER_NATIVE_RUNTIMES.get_or_init(Default::default).write() {
        g.insert(key, rt);
    }
}

pub(crate) fn lookup_server_native_runtime(
    key: usize,
) -> Option<Arc<crate::serve_native_http::NativeBundleRuntime>> {
    SERVER_NATIVE_RUNTIMES
        .get_or_init(Default::default)
        .read()
        .ok()?
        .get(&key)
        .cloned()
}

pub(crate) fn unregister_server_native_runtime(key: usize) {
    if let Ok(mut g) = SERVER_NATIVE_RUNTIMES.get_or_init(Default::default).write() {
        g.remove(&key);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NativeBundleLimits {
    pub max_member_file_bytes: u64,
    pub peak_dual_gen_memory_bytes: u64,
    pub drain_timeout_ms: u64,
    pub allow_example_recipe: bool,
    pub run_probes_on_open: bool,
}

impl Default for NativeBundleLimits {
    fn default() -> Self {
        Self {
            max_member_file_bytes: 64 << 30,
            peak_dual_gen_memory_bytes: 32 << 30,
            drain_timeout_ms: 2_000,
            allow_example_recipe: false,
            run_probes_on_open: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NativeOfflineVerifyReport {
    pub release_id: String,
    pub bundle_digest: String,
    pub model_content_digest: String,
    pub logical_trunks: usize,
    pub parent_reads: u64,
    pub external_model_calls: u64,
    pub trunk_handle_id: usize,
    pub same_trunk_handle_across_surfaces: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PreparedReleaseSwitch {
    pub old_release_id: Option<String>,
    pub new_release_id: String,
    pub target_epoch: u64,
    pub pointer_switched_unconfirmed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct NativeReleaseJournal {
    pub schema: String,
    pub current_release_id: String,
    pub previous_active_release_id: Option<String>,
    pub activation_epoch: u64,
    pub activation_history: Vec<(u64, String)>,
    pub prepared: Option<PreparedReleaseSwitch>,
}

#[must_use]
pub fn compute_native_profile_digest(
    family: &str,
    predictor: &str,
    max_choices: usize,
    readouts: &std::collections::BTreeMap<String, String>,
    cost_spec_digest: &str,
) -> String {
    let rd: Vec<String> = readouts.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let tag = format!(
        "tv-native-profile-v1|family={family}|pred={predictor}|kmax={max_choices}|readouts={}|cost={cost_spec_digest}",
        rd.join(",")
    );
    tensvode_model_ir::sha256_hex(tag.as_bytes())
}
