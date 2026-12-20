//! Bridge wiring `tv serve`'s `ServerState`, `ServeBackend`, `HotSwapSnapshotManager`, and
//! `ServeSecurityConfig` into `server-ws` (RFC 6455 WebSocket + raw binary TCP) and optional
//! `server-quic` (QUIC + WebTransport).

use std::collections::HashMap;
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_sdk::{
    CancellationToken, CheckpointRingLedger, ChunkedPrefillCoordinator,
    DEFAULT_REALTIME_PREFILL_CHUNK, Ds41RealtimeSession, Inkling2ChatSession,
    Inkling2DiyCheckpoint, Qwen4GenerateOptions, RealtimeDecodeOptions, RealtimeModelSession,
    StreamInputChunk,
};
use tensvode_server_core::{
    DEFAULT_MAX_CHECKPOINT_RING_MIB, DEFAULT_MAX_REALTIME_SESSIONS, MediaModalityFlags,
    RealtimeHealthStatus, RealtimeServeConfig,
};
use tensvode_server_stream::{RealtimeTrajectoryTap, RealtimeTurnParams, SessionRegistry};
use tensvode_server_ws::{
    RealtimeTurnExecutor, WS_SUBPROTOCOL_REALTIME_V1, build_ws_upgrade_response,
    serve_binary_tcp_connection, serve_ws_connection_with_prefetched,
};

use super::continuous_batch::BatchRequestSpec;
use super::serve_security::{ServeSecurityConfig, constant_time_eq};
use super::{ChatMessage, ServeBackend, ServerState, serve_voice_ext, write_json_error};

/// Persistent incremental DS41 session state kept across turns for one `rt_session_id`.
struct Ds41LiveRealtimeSlot {
    session: Ds41RealtimeSession,
    params: RealtimeTurnParams,
    first_turn_done: bool,
    chat_mode_active: bool,
    last_system_prompt: Option<String>,
    actor_emitted_total: usize,
    last_turn_actor_start: usize,
    last_turn_ds41_start: usize,
    emitted_ds41_positions: Vec<usize>,
}

/// Persistent incremental Inkling2 session state kept across turns for one `rt_session_id`.
struct Inkling2LiveRealtimeSlot {
    session: Inkling2ChatSession,
    params: RealtimeTurnParams,
    first_turn_done: bool,
    chat_mode_active: bool,
    needs_clean_reset: bool,
    restore_from_turn_start: bool,
    last_system_prompt: Option<String>,
    last_enable_thinking: Option<bool>,
    last_shared_prefix_hint: Option<String>,
    last_gpu_epoch: u64,
    actor_emitted_total: usize,
    last_turn_actor_start: usize,
    turn_start_ckpt: Option<Inkling2DiyCheckpoint>,
    turn_end_ckpt: Option<Inkling2DiyCheckpoint>,
    emitted_token_ids: Vec<u32>,
    /// Cumulative end-index into `emitted_token_ids` for each emitted visible delta (`R08`).
    delta_token_end_offsets: Vec<usize>,
    pending_replay_tokens: Vec<u32>,
    pending_video_frames: Vec<Vec<u8>>,
}

/// Formats one incremental prompt chunk for [`Inkling2LiveRealtimeSlot`]:
/// - When `system_prompt` or `enable_thinking` is supplied (or chat mode is already active),
///   Turn 1 wraps the official Inkling-2 `<|message_system|>` + `<|message_user|>` +
///   `<|message_model|>` header, while Turn 2+ appends ONLY the turn close markers + optional
///   updated system directive + next user turn so the live 1M KV/SConv state and O(1) rollback
///   remain intact.
/// - When neither `system_prompt` nor `enable_thinking` was configured, returns `prompt_text`
///   verbatim for 100% backward-compatible bare continuation (`DIY13`).
pub(super) fn format_inkling2_realtime_turn_chunk(
    prompt_text: &str,
    system_prompt: Option<&str>,
    enable_thinking: Option<bool>,
    first_turn_done: bool,
    chat_mode_active: bool,
    last_system_prompt: Option<&str>,
) -> (String, bool, Vec<String>) {
    // Preserve `system_prompt` verbatim (no `.trim()`) so Turn-1 bytes match HTTP
    // `render_inkling2_chat_prompt` 100% identically and share the 16-slot GPU-Blit L1 prefix cache.
    let sys_nonempty = system_prompt.filter(|s| !s.trim().is_empty());
    let enter_chat = chat_mode_active || sys_nonempty.is_some() || enable_thinking.is_some();
    if !enter_chat || prompt_text.contains("<|message_") {
        return (prompt_text.to_string(), chat_mode_active, Vec::new());
    }
    let effort_owned = match enable_thinking {
        Some(false) => "0".to_string(),
        Some(true) => std::env::var("TV_INKLING2_EFFORT")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("none"))
            .unwrap_or_else(|| "0.7".to_string()),
        None => std::env::var("TV_INKLING2_EFFORT")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "0".to_string()),
    };
    let direct_text = effort_owned == "0" || effort_owned.eq_ignore_ascii_case("none");

    let mut out = String::with_capacity(prompt_text.len() + 192);
    if !first_turn_done {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(&effort_owned);
        out.push_str("<|end_message|>");
        if let Some(sys) = sys_nonempty {
            out.push_str("<|message_system|><|content_text|>");
            out.push_str(sys);
            out.push_str("<|end_message|>");
        }
    } else {
        out.push_str("<|end_message|><|content_model_end_sampling|>");
        if let Some(sys) = sys_nonempty
            && last_system_prompt != Some(sys)
        {
            out.push_str("<|message_system|><|content_text|>");
            out.push_str(sys);
            out.push_str("<|end_message|>");
        }
    }
    out.push_str("<|message_user|><|content_text|>");
    out.push_str(prompt_text);
    out.push_str("<|end_message|><|message_model|>");
    if direct_text {
        out.push_str("<|content_text|>");
    }
    let stops = vec![
        "<|end_message|>".to_string(),
        "<|content_model_end_sampling|>".to_string(),
        "<|endoftext|>".to_string(),
    ];
    (out, true, stops)
}

/// Formats one incremental prompt chunk for [`Ds41LiveRealtimeSlot`]:
/// - When `system_prompt` or `enable_thinking` is supplied (or chat mode is already active),
///   Turn 1 emits canonical DeepSeek-V4.1 `<｜begin▁of▁sentence｜><｜System｜>...<｜User｜>...<｜Assistant｜></think>`
///   (or `<think>` + `Reasoning Effort: 75` when `enable_thinking == Some(true)`), while Turn 2+
///   appends ONLY `<｜end▁of▁sentence｜>[<｜System｜>...]<｜User｜>...<｜Assistant｜></think>` onto
///   the live 1M KV/Indexer/Engram/DSpark state without breaking O(1) rollback.
/// - When neither `system_prompt` nor `enable_thinking` was configured, returns `prompt_text`
///   verbatim for backward-compatible bare continuation.
#[cfg(test)]
pub(super) fn format_ds41_realtime_turn_chunk(
    prompt_text: &str,
    system_prompt: Option<&str>,
    enable_thinking: Option<bool>,
    first_turn_done: bool,
    chat_mode_active: bool,
    last_system_prompt: Option<&str>,
) -> (String, bool, Vec<String>) {
    use tensvode_engine_sdk::quant_sdk::ds41_prompt::{
        DS41_ASSISTANT_STR, DS41_BOS_STR, DS41_EOS_STR, DS41_SYSTEM_STR, DS41_THINK_CLOSE_STR,
        DS41_THINK_OPEN_STR, DS41_USER_STR, ReasoningEffort,
    };

    let sys_nonempty = system_prompt.map(str::trim).filter(|s| !s.is_empty());
    let enter_chat = chat_mode_active || sys_nonempty.is_some() || enable_thinking.is_some();
    if !enter_chat
        || prompt_text.contains(DS41_USER_STR)
        || prompt_text.contains(DS41_SYSTEM_STR)
        || prompt_text.contains(DS41_BOS_STR)
    {
        return (prompt_text.to_string(), chat_mode_active, Vec::new());
    }
    let thinking_on = enable_thinking == Some(true);
    let mut out = String::with_capacity(prompt_text.len() + 192);
    if !first_turn_done {
        out.push_str(DS41_BOS_STR);
        if sys_nonempty.is_some() || thinking_on {
            out.push_str(DS41_SYSTEM_STR);
            if let Some(sys) = sys_nonempty {
                out.push_str(sys);
            }
            if thinking_on {
                if sys_nonempty.is_some() {
                    out.push('\n');
                }
                out.push_str(&ReasoningEffort::default().format_directive());
            }
        }
    } else {
        out.push_str(DS41_EOS_STR);
        if let Some(sys) = sys_nonempty
            && last_system_prompt != Some(sys)
        {
            out.push_str(DS41_SYSTEM_STR);
            out.push_str(sys);
        }
    }
    out.push_str(DS41_USER_STR);
    out.push_str(prompt_text);
    out.push_str(DS41_ASSISTANT_STR);
    out.push_str(if thinking_on {
        DS41_THINK_OPEN_STR
    } else {
        DS41_THINK_CLOSE_STR
    });
    let stops = vec![DS41_EOS_STR.to_string(), DS41_USER_STR.to_string()];
    (out, true, stops)
}

fn merge_realtime_stops(
    arch_stops: Vec<String>,
    slot_stops: &[String],
    turn_stops: &[String],
) -> Vec<String> {
    let mut merged = Vec::with_capacity(arch_stops.len() + slot_stops.len() + turn_stops.len());
    for s in arch_stops
        .into_iter()
        .chain(slot_stops.iter().cloned())
        .chain(turn_stops.iter().cloned())
    {
        if !s.is_empty() && !merged.iter().any(|x| x == &s) {
            merged.push(s);
        }
    }
    merged
}

/// Persistent multi-turn & dual-prefix realtime session slot backing `Gemma4GgufEngine`
/// (Gemma 4 / Gemma 3 / HY-MT 1.5 / Qwen 3) and `Qwen4ExpGgufEngine` (Qwen 3.5 / Qwen 4).
///
/// Reuses the underlying engine's 16-slot GPU-Blit L1 prefix cache, 1M dynamic KV baseline,
/// `TV_SERVE_MAX_BATCH` continuous-batch slot scheduler, and native `Arc<AtomicBool>` cancel flag
/// while maintaining exact delta-aligned multi-turn history for deterministic barge-in rollback.
struct ChatLiveRealtimeSlot {
    params: RealtimeTurnParams,
    history: Vec<ChatMessage>,
    actor_emitted_total: usize,
    last_turn_actor_start: usize,
    last_turn_history_len: usize,
    last_turn_user_text: String,
    last_turn_emitted_deltas: Vec<String>,
    last_restored_prefix: usize,
}

impl ChatLiveRealtimeSlot {
    fn new() -> Self {
        Self {
            params: RealtimeTurnParams::default(),
            history: Vec::new(),
            actor_emitted_total: 0,
            last_turn_actor_start: 0,
            last_turn_history_len: 0,
            last_turn_user_text: String::new(),
            last_turn_emitted_deltas: Vec::new(),
            last_restored_prefix: 0,
        }
    }
}

/// Live realtime streaming runtime attached to [`ServerState`].
pub(crate) struct ServeRealtimeRuntime {
    pub(crate) registry: Arc<SessionRegistry>,
    pub(crate) config: Mutex<RealtimeServeConfig>,
    pub(crate) health: Mutex<RealtimeHealthStatus>,
    pub(crate) scheduler: Arc<ChunkedPrefillCoordinator>,
    pub(crate) _checkpoint_ledger: CheckpointRingLedger,
    ds41_sessions: Mutex<HashMap<String, Arc<Mutex<Ds41LiveRealtimeSlot>>>>,
    inkling2_sessions: Mutex<HashMap<String, Arc<Mutex<Inkling2LiveRealtimeSlot>>>>,
    chat_sessions: Mutex<HashMap<String, Arc<Mutex<ChatLiveRealtimeSlot>>>>,
    session_params: Mutex<HashMap<String, RealtimeTurnParams>>,
    active_cancel_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    ds41_verify_cycles_total: AtomicU64,
    ds41_rollback_count: AtomicU64,
    chat_rollback_count: AtomicU64,
    chat_prefix_cache_hits: AtomicU64,
    turn_seq: AtomicU64,
}

impl ServeRealtimeRuntime {
    /// Initializes a realtime runtime with 1M context defaults and `HotSwap` binding ID.
    #[must_use]
    pub(crate) fn new(binding_id: &str) -> Self {
        let registry = SessionRegistry::default_with_binding(binding_id).unwrap_or_else(|_| {
            SessionRegistry::new(
                DEFAULT_MAX_REALTIME_SESSIONS,
                binding_id,
                0,
                tensvode_server_stream::ResumeTokenSigner::from_secret([0x5A; 32]),
            )
        });
        Self {
            registry: Arc::new(registry),
            config: Mutex::new(RealtimeServeConfig::default()),
            health: Mutex::new(RealtimeHealthStatus::new(0, DEFAULT_MAX_REALTIME_SESSIONS)),
            scheduler: Arc::new(ChunkedPrefillCoordinator::new()),
            _checkpoint_ledger: CheckpointRingLedger::with_max_mib(DEFAULT_MAX_CHECKPOINT_RING_MIB),
            ds41_sessions: Mutex::new(HashMap::new()),
            inkling2_sessions: Mutex::new(HashMap::new()),
            chat_sessions: Mutex::new(HashMap::new()),
            session_params: Mutex::new(HashMap::new()),
            active_cancel_flags: Mutex::new(HashMap::new()),
            ds41_verify_cycles_total: AtomicU64::new(0),
            ds41_rollback_count: AtomicU64::new(0),
            chat_rollback_count: AtomicU64::new(0),
            chat_prefix_cache_hits: AtomicU64::new(0),
            turn_seq: AtomicU64::new(1),
        }
    }

    /// Returns cumulative `(dspark_verify_cycles, o1_rollbacks)` executed across live DS41 sessions.
    #[must_use]
    pub(crate) fn ds41_metrics_snapshot(&self) -> (u64, u64) {
        (
            self.ds41_verify_cycles_total.load(Ordering::Acquire),
            self.ds41_rollback_count.load(Ordering::Acquire),
        )
    }

    /// Returns cumulative `(chat_rollbacks, chat_prefix_cache_hits)` across Gemma4/Qwen4 realtime slots.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn chat_metrics_snapshot(&self) -> (u64, u64) {
        (
            self.chat_rollback_count.load(Ordering::Acquire),
            self.chat_prefix_cache_hits.load(Ordering::Acquire),
        )
    }

    fn get_saved_session_params(&self, rt_session_id: &str) -> RealtimeTurnParams {
        self.session_params
            .lock()
            .ok()
            .and_then(|m| m.get(rt_session_id).cloned())
            .unwrap_or_default()
    }

    fn get_or_create_chat_slot(
        &self,
        rt_session_id: &str,
    ) -> CoreResult<Arc<Mutex<ChatLiveRealtimeSlot>>> {
        let mut map = self
            .chat_sessions
            .lock()
            .map_err(|_| CoreError::IoError("chat_sessions lock poisoned".to_string()))?;
        Ok(Arc::clone(
            map.entry(rt_session_id.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(ChatLiveRealtimeSlot::new()))),
        ))
    }

    fn register_cancel_flag(&self, rt_session_id: &str, flag: Arc<AtomicBool>) {
        if let Ok(mut map) = self.active_cancel_flags.lock() {
            map.insert(rt_session_id.to_string(), flag);
        }
    }

    fn trigger_cancel_flag(&self, rt_session_id: &str) {
        if let Ok(map) = self.active_cancel_flags.lock()
            && let Some(flag) = map.get(rt_session_id)
        {
            flag.store(true, Ordering::Release);
        }
    }

    fn clear_cancel_flag(&self, rt_session_id: &str) {
        if let Ok(mut map) = self.active_cancel_flags.lock() {
            let _ = map.remove(rt_session_id);
        }
    }

    /// Configures runtime TCP/QUIC readiness metadata, capacity, and optional trajectory tap.
    pub(crate) fn configure(&self, tcp_port: u16, cfg: &RealtimeServeConfig) -> CoreResult<()> {
        cfg.validate()?;
        if let Ok(mut g) = self.config.lock() {
            *g = cfg.clone();
        }
        self.registry.set_max_sessions(cfg.max_realtime_sessions);
        if let Some(tap) = RealtimeTrajectoryTap::open(&cfg.trajectory)? {
            self.registry.attach_trajectory_tap(tap);
        }
        if let Ok(mut h) = self.health.lock() {
            h.tcp_ws_ready = cfg.enable_ws;
            h.tcp_port = tcp_port;
            h.quic_port = cfg.quic_port;
            h.quic_advertise_addr = cfg.quic_advertise_addr.clone();
            h.ws_advertise_url = cfg.ws_advertise_url.clone();
            h.max_realtime_sessions = cfg.max_realtime_sessions;
        }
        Ok(())
    }

    /// Updates QUIC / WebTransport readiness fields in `/health` once UDP listener binds.
    #[allow(dead_code)]
    pub(crate) fn publish_quic_health(
        &self,
        quic_port: u16,
        webtransport_ready: bool,
        cert_spki_sha256: String,
        cert_der_sha256: String,
        quic_advertise_addr: Option<String>,
    ) {
        if let Ok(mut h) = self.health.lock() {
            h.quic_udp_ready = true;
            h.webtransport_ready = webtransport_ready;
            h.quic_port = Some(quic_port);
            if quic_advertise_addr.is_some() {
                h.quic_advertise_addr = quic_advertise_addr;
            }
            h.cert_spki_sha256 = Some(cert_spki_sha256);
            h.cert_der_sha256 = Some(cert_der_sha256);
        }
    }

    /// Propagates HotSwap snapshot/adapter generation changes into the realtime epoch fence (`RT19`).
    pub(crate) fn publish_hotswap_generation(&self, binding_id: &str, generation: u64) {
        self.registry.publish_new_generation(binding_id, generation);
    }

    /// Snapshots current §2.3 `/health` realtime readiness fields with live active session count.
    #[must_use]
    pub(crate) fn health_snapshot(&self) -> RealtimeHealthStatus {
        let mut snap = self
            .health
            .lock()
            .map_or_else(|_| RealtimeHealthStatus::default(), |g| g.clone());
        snap.active_realtime_sessions = self.registry.active_session_count();
        snap
    }
}

/// Starts the isolated QUIC/WebTransport UDP listener when `--enable-quic` or
/// `--enable-webtransport` is set and the binary was built with `--features quic`.
#[cfg(feature = "quic")]
pub(crate) fn start_quic_if_enabled(
    host: &str,
    tcp_port: u16,
    opts: &super::ServeRuntimeOptions,
    security: &ServeSecurityConfig,
    state: Arc<ServerState>,
) -> CoreResult<Option<tensvode_server_quic::QuicServerHandle>> {
    if !opts.realtime.enable_quic && !opts.realtime.enable_webtransport {
        return Ok(None);
    }
    let quic_port = opts.realtime.quic_port.unwrap_or(tcp_port);
    let ip: std::net::IpAddr = host.parse().unwrap_or_else(|_| {
        if opts.access == super::ServeAccessMode::Lan {
            std::net::IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED)
        } else {
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST)
        }
    });
    let bind_addr = std::net::SocketAddr::new(ip, quic_port);
    let executor = Arc::new(ServerStateTurnExecutor::new(Arc::clone(&state)));
    let handle = tensvode_server_quic::QuicServerHandle::start(
        tensvode_server_quic::QuicServerOptions {
            bind_addr,
            access_is_lan: opts.access == super::ServeAccessMode::Lan,
            enable_webtransport: opts.realtime.enable_webtransport,
            tls_cert: opts.realtime.tls_cert.clone(),
            tls_key: opts.realtime.tls_key.clone(),
            max_frame_staleness_ms: opts.realtime.max_frame_staleness_ms,
            api_key: security.api_key.clone(),
        },
        Arc::clone(&state.realtime.registry),
        executor,
    )?;
    state.realtime.publish_quic_health(
        handle.local_addr().port(),
        opts.realtime.enable_webtransport,
        handle.cert_spki_sha256().to_string(),
        handle.cert_der_sha256().to_string(),
        opts.realtime.quic_advertise_addr.clone(),
    );
    Ok(Some(handle))
}

/// Real `RealtimeTurnExecutor` backed directly by `ServerState`'s resident `ServeBackend`.
pub(crate) struct ServerStateTurnExecutor {
    state: Arc<ServerState>,
}

impl ServerStateTurnExecutor {
    #[must_use]
    pub(crate) fn new(state: Arc<ServerState>) -> Self {
        Self { state }
    }
}

impl RealtimeTurnExecutor for ServerStateTurnExecutor {
    fn model_modalities(&self) -> MediaModalityFlags {
        let snap = self.state.active_payload();
        if snap.backend.ds41_real_engine().is_some() {
            // Honest DS41 capability advertisement: native text + 32L ViT vision_in, no audio encoder.
            return MediaModalityFlags {
                text_in: true,
                text_out: true,
                audio_in: false,
                audio_out: false,
                video_in: true,
            };
        }
        if let Some(ink2) = snap.backend.inkling2_engine() {
            return MediaModalityFlags {
                text_in: true,
                text_out: true,
                audio_in: false,
                audio_out: false,
                video_in: ink2.has_sibling_mmproj(),
            };
        }
        // Honest default: text-only unless a multimodal audio/vision encoder is explicitly loaded.
        MediaModalityFlags::text_only()
    }

    fn stream_text_turn(
        &self,
        rt_session_id: &str,
        isolation_domain: IsolationDomainId,
        prompt_text: &str,
        max_tokens: usize,
        is_cancelled: &dyn Fn() -> bool,
        on_delta: &mut dyn FnMut(&str, u64) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let params = RealtimeTurnParams {
            max_tokens: Some(max_tokens),
            ..RealtimeTurnParams::default()
        };
        self.stream_text_turn_with_params(
            rt_session_id,
            isolation_domain,
            prompt_text,
            &params,
            is_cancelled,
            on_delta,
        )
    }

    fn on_session_updated(
        &self,
        rt_session_id: &str,
        params: &RealtimeTurnParams,
    ) -> CoreResult<()> {
        {
            let mut sp = self
                .state
                .realtime
                .session_params
                .lock()
                .map_err(|_| CoreError::IoError("session_params lock poisoned".to_string()))?;
            sp.insert(rt_session_id.to_string(), params.clone());
        }
        if let Some(ds41_arc) = self
            .state
            .realtime
            .ds41_sessions
            .lock()
            .map_err(|_| CoreError::IoError("ds41_sessions lock poisoned".to_string()))?
            .get(rt_session_id)
            .map(Arc::clone)
        {
            let mut slot = ds41_arc
                .lock()
                .map_err(|_| CoreError::IoError("ds41 slot lock poisoned".to_string()))?;
            slot.params = params.clone();
        }
        if let Some(ink2_arc) = self
            .state
            .realtime
            .inkling2_sessions
            .lock()
            .map_err(|_| CoreError::IoError("inkling2_sessions lock poisoned".to_string()))?
            .get(rt_session_id)
            .map(Arc::clone)
        {
            let mut slot = ink2_arc
                .lock()
                .map_err(|_| CoreError::IoError("inkling2 slot lock poisoned".to_string()))?;
            let next_sys = params
                .system_prompt
                .as_deref()
                .filter(|s| !s.trim().is_empty());
            if slot.first_turn_done
                && (next_sys != slot.last_system_prompt.as_deref()
                    || params.enable_thinking != slot.last_enable_thinking
                    || params.shared_prefix_hint != slot.last_shared_prefix_hint)
            {
                slot.needs_clean_reset = true;
            }
            slot.params = params.clone();
        }
        let slot_arc = self.state.realtime.get_or_create_chat_slot(rt_session_id)?;
        let mut slot = slot_arc
            .lock()
            .map_err(|_| CoreError::IoError("chat slot lock poisoned".to_string()))?;
        slot.params = params.clone();
        let snap = self.state.active_payload();
        self.state.decisions.pin_session_zone_a(
            rt_session_id,
            &snap.backend,
            params.system_prompt.as_deref(),
            params.shared_prefix_hint.as_deref(),
        );
        Ok(())
    }

    fn on_interrupt_cancel(&self, rt_session_id: &str) {
        self.state.realtime.trigger_cancel_flag(rt_session_id);
    }

    fn stream_text_turn_with_params(
        &self,
        rt_session_id: &str,
        isolation_domain: IsolationDomainId,
        prompt_text: &str,
        params: &RealtimeTurnParams,
        is_cancelled: &dyn Fn() -> bool,
        on_delta: &mut dyn FnMut(&str, u64) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let snap = self.state.active_payload();
        let effective_max_tokens = params.max_tokens.unwrap_or(128).clamp(1, 4096);
        let effective_temp = params.temperature.unwrap_or(0.0);

        // Fast native persistent incremental DS41 path: reuses 1M KV/Indexer/Engram/DSpark state
        // across turns with Metal 4 NAX M=6 speculative verification and O(1) barge-in rollback!
        // Note: `Ds41RealtimeSession` itself yields during chunked prefill (`append_input_chunk`)
        // and enters high-priority decode inside `decode_until_eot`, so we must NOT hold a
        // high-priority decode guard across its own prefill step!
        if let Some(ds41_engine) = snap.backend.ds41_real_engine() {
            let saved_params = self.state.realtime.get_saved_session_params(rt_session_id);
            let slot_arc = {
                let mut map =
                    self.state.realtime.ds41_sessions.lock().map_err(|_| {
                        CoreError::IoError("ds41_sessions lock poisoned".to_string())
                    })?;
                Arc::clone(map.entry(rt_session_id.to_string()).or_insert_with(|| {
                    let sess = Ds41RealtimeSession::new(Arc::clone(&ds41_engine))
                        .with_scheduler(Arc::clone(&self.state.realtime.scheduler));
                    Arc::new(Mutex::new(Ds41LiveRealtimeSlot {
                        session: sess,
                        params: saved_params,
                        first_turn_done: false,
                        chat_mode_active: false,
                        last_system_prompt: None,
                        actor_emitted_total: 0,
                        last_turn_actor_start: 0,
                        last_turn_ds41_start: 0,
                        emitted_ds41_positions: Vec::new(),
                    }))
                }))
            };

            let mut slot_guard = slot_arc
                .lock()
                .map_err(|_| CoreError::IoError("ds41 slot lock poisoned".to_string()))?;
            let slot = &mut *slot_guard;
            let eff_sys = params
                .system_prompt
                .as_deref()
                .or(slot.params.system_prompt.as_deref());
            let eff_thinking = params.enable_thinking.or(slot.params.enable_thinking);
            let eff_temp = params
                .temperature
                .or(slot.params.temperature)
                .unwrap_or(effective_temp);
            let eff_max_tokens = params
                .max_tokens
                .or(slot.params.max_tokens)
                .unwrap_or(effective_max_tokens)
                .clamp(1, 512);
            // R05: Encode structured DS4.1 turn directly to token IDs once (no double chat-template wrap).
            let (turn_token_ids, next_chat_mode, arch_stops) =
                slot.session.tokenizer().encode_realtime_turn(
                    prompt_text,
                    eff_sys,
                    eff_thinking,
                    slot.first_turn_done,
                    slot.chat_mode_active,
                    slot.last_system_prompt.as_deref(),
                )?;
            let eff_stops = merge_realtime_stops(
                arch_stops,
                &slot.params.stop_sequences,
                &params.stop_sequences,
            );
            let next_sys_owned = eff_sys
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);

            let cycles_before = slot.session.dspark_verify_cycles();
            slot.last_turn_actor_start = slot.actor_emitted_total;
            slot.emitted_ds41_positions.clear();

            let turn_res: CoreResult<()> = (|| {
                let _ = slot.session.append_input_chunk(
                    StreamInputChunk::TextTokens(turn_token_ids),
                    DEFAULT_REALTIME_PREFILL_CHUNK,
                )?;
                slot.first_turn_done = true;
                slot.chat_mode_active = next_chat_mode;
                if next_sys_owned.is_some() {
                    slot.last_system_prompt = next_sys_owned;
                }
                slot.last_turn_ds41_start = slot.session.current_token_pos();
                let cancel_tok = CancellationToken::new();
                let opts = RealtimeDecodeOptions {
                    max_new_tokens: eff_max_tokens,
                    temperature: eff_temp,
                    ..RealtimeDecodeOptions::default()
                };
                let max_stop_len = eff_stops.iter().map(String::len).max().unwrap_or(0);
                let mut accumulated = String::new();
                let mut flushed_len = 0_usize;
                let mut last_held_pos: Option<usize> = None;
                let mut stop_triggered = false;
                let mut turn_idx = 0_u64;
                let actor_emitted = &mut slot.actor_emitted_total;
                let emitted_positions = &mut slot.emitted_ds41_positions;
                let decode_res = slot
                    .session
                    .decode_until_eot(&opts, &cancel_tok, &mut |ev| {
                        if is_cancelled() {
                            cancel_tok.cancel(1);
                            return Err(CoreError::Cancelled("realtime barge-in cancelled"));
                        }
                        if ev.is_eos {
                            return Ok(());
                        }
                        let delta = if ev.text_delta.is_empty() {
                            format!("<tok:{}>", ev.token_id)
                        } else {
                            ev.text_delta
                        };
                        if eff_stops.is_empty() {
                            turn_idx = turn_idx.saturating_add(1);
                            *actor_emitted = actor_emitted.saturating_add(1);
                            emitted_positions.push(ev.token_pos);
                            return on_delta(&delta, turn_idx.saturating_mul(40));
                        }
                        accumulated.push_str(&delta);
                        let (emit_chunk, stop_hit) = advance_ds41_stop_window(
                            &accumulated,
                            &mut flushed_len,
                            &eff_stops,
                            max_stop_len,
                        );
                        if stop_hit {
                            if !emit_chunk.is_empty() {
                                turn_idx = turn_idx.saturating_add(1);
                                *actor_emitted = actor_emitted.saturating_add(1);
                                emitted_positions.push(ev.token_pos);
                                on_delta(emit_chunk, turn_idx.saturating_mul(40))?;
                            }
                            last_held_pos = None;
                            stop_triggered = true;
                            cancel_tok.cancel(1);
                            return Err(CoreError::Cancelled("realtime stop sequence matched"));
                        }
                        if !emit_chunk.is_empty() {
                            turn_idx = turn_idx.saturating_add(1);
                            *actor_emitted = actor_emitted.saturating_add(1);
                            emitted_positions.push(ev.token_pos);
                            on_delta(emit_chunk, turn_idx.saturating_mul(40))?;
                            last_held_pos = None;
                        } else {
                            last_held_pos = Some(ev.token_pos);
                        }
                        Ok(())
                    });
                match decode_res {
                    Ok(_) => {
                        if !eff_stops.is_empty()
                            && flushed_len < accumulated.len()
                            && !is_cancelled()
                        {
                            turn_idx = turn_idx.saturating_add(1);
                            *actor_emitted = actor_emitted.saturating_add(1);
                            if let Some(pos) = last_held_pos {
                                emitted_positions.push(pos);
                            }
                            on_delta(&accumulated[flushed_len..], turn_idx.saturating_mul(40))?;
                        }
                        Ok(())
                    }
                    Err(CoreError::Cancelled(_)) if stop_triggered => Ok(()),
                    Err(e) => Err(e),
                }
            })();

            let new_cycles = slot
                .session
                .dspark_verify_cycles()
                .saturating_sub(cycles_before);
            if new_cycles > 0 {
                self.state
                    .realtime
                    .ds41_verify_cycles_total
                    .fetch_add(new_cycles as u64, Ordering::AcqRel);
            }
            return turn_res;
        }

        // Fast native persistent incremental Inkling2 path (`DIY13`): reuses 1M KV/SConv state
        // across turns, injects `mmproj` visual frames when buffered, wraps incremental Inkling-2
        // chat template when `system_prompt`/`enable_thinking` is configured, forwards `temperature`
        // and `stop_sequences`, and supports `< 20ms` O(1) exact checkpoint rollback on barge-in!
        if let Some(ink2) = snap.backend.inkling2_engine() {
            let saved_params = self.state.realtime.get_saved_session_params(rt_session_id);
            let slot_arc = {
                let mut map = self.state.realtime.inkling2_sessions.lock().map_err(|_| {
                    CoreError::IoError("inkling2_sessions lock poisoned".to_string())
                })?;
                Arc::clone(map.entry(rt_session_id.to_string()).or_insert_with(|| {
                    Arc::new(Mutex::new(Inkling2LiveRealtimeSlot {
                        session: ink2.start_chat_session(),
                        params: saved_params,
                        first_turn_done: false,
                        chat_mode_active: false,
                        needs_clean_reset: false,
                        restore_from_turn_start: false,
                        last_system_prompt: None,
                        last_enable_thinking: None,
                        last_shared_prefix_hint: None,
                        last_gpu_epoch: 0,
                        actor_emitted_total: 0,
                        last_turn_actor_start: 0,
                        turn_start_ckpt: None,
                        turn_end_ckpt: None,
                        emitted_token_ids: Vec::new(),
                        delta_token_end_offsets: Vec::new(),
                        pending_replay_tokens: Vec::new(),
                        pending_video_frames: Vec::new(),
                    }))
                }))
            };

            let mut slot_guard = slot_arc
                .lock()
                .map_err(|_| CoreError::IoError("inkling2 slot lock poisoned".to_string()))?;
            let slot = &mut *slot_guard;
            let eff_sys = params
                .system_prompt
                .as_deref()
                .or(slot.params.system_prompt.as_deref());
            let eff_thinking = params.enable_thinking.or(slot.params.enable_thinking);
            let eff_hint = params
                .shared_prefix_hint
                .as_deref()
                .or(slot.params.shared_prefix_hint.as_deref());
            let eff_temp = params
                .temperature
                .or(slot.params.temperature)
                .unwrap_or(effective_temp);
            let eff_max_tokens = params
                .max_tokens
                .or(slot.params.max_tokens)
                .unwrap_or(effective_max_tokens)
                .clamp(1, 4096);
            let next_sys_owned = eff_sys
                .filter(|s| !s.trim().is_empty())
                .map(ToString::to_string);
            let next_hint_owned = eff_hint.filter(|s| !s.is_empty()).map(ToString::to_string);

            // When `system_prompt`, `enable_thinking`, or `shared_prefix_hint` changes on a live
            // session (e.g., switching `en->zh` <-> `zh->en`), start cleanly from Turn 1 so prior
            // opposite-direction KV context never interferes and the shared 16-slot GPU-Blit L1
            // prefix cache hits immediately (matching `/v1/chat/completions` 100%).
            let mode_changed = slot.first_turn_done
                && (slot.needs_clean_reset
                    || next_sys_owned != slot.last_system_prompt
                    || eff_thinking != slot.last_enable_thinking
                    || next_hint_owned != slot.last_shared_prefix_hint);
            if mode_changed {
                slot.session = ink2.start_chat_session();
                slot.first_turn_done = false;
                slot.chat_mode_active = false;
                slot.needs_clean_reset = false;
                slot.restore_from_turn_start = false;
                slot.turn_start_ckpt = None;
                slot.turn_end_ckpt = None;
                slot.last_gpu_epoch = 0;
                slot.pending_replay_tokens.clear();
                slot.emitted_token_ids.clear();
                slot.delta_token_end_offsets.clear();
            }

            // R09: Hand restore checkpoint into `stream_realtime_incremental_turn_with_chunks` so
            // stolen-GPU restore, decode, and end-of-turn checkpoint capture execute under ONE lease.
            let mut restore_ckpt_owned: Option<(u64, Option<Inkling2DiyCheckpoint>)> = if slot
                .first_turn_done
                && slot.session.cached_tokens() > 0
                && ink2.is_resident_gpu_active()
            {
                let ckpt = if slot.restore_from_turn_start {
                    slot.turn_start_ckpt.take()
                } else {
                    slot.turn_end_ckpt.take()
                };
                if ckpt.is_none() {
                    slot.session = ink2.start_chat_session();
                    slot.first_turn_done = false;
                    slot.chat_mode_active = false;
                    slot.restore_from_turn_start = false;
                    slot.turn_start_ckpt = None;
                    slot.last_gpu_epoch = 0;
                    slot.pending_replay_tokens.clear();
                }
                Some((slot.last_gpu_epoch, ckpt))
            } else {
                None
            };

            let (formatted_chunk, next_chat_mode, arch_stops) = format_inkling2_realtime_turn_chunk(
                prompt_text,
                eff_sys,
                eff_thinking,
                slot.first_turn_done,
                slot.chat_mode_active,
                slot.last_system_prompt.as_deref(),
            );
            let eff_stops = merge_realtime_stops(
                arch_stops,
                &slot.params.stop_sequences,
                &params.stop_sequences,
            );

            slot.last_turn_actor_start = slot.actor_emitted_total;
            slot.emitted_token_ids.clear();
            slot.delta_token_end_offsets.clear();
            let pending_replay = std::mem::take(&mut slot.pending_replay_tokens);
            let pending_frames = std::mem::take(&mut slot.pending_video_frames);

            let mut turn_idx = 0_u64;
            let turn_start_slot = &mut slot.turn_start_ckpt;
            let emitted_ids = &mut slot.emitted_token_ids;
            let delta_end_offsets = &mut slot.delta_token_end_offsets;
            let actor_emitted = &mut slot.actor_emitted_total;
            let first_turn_done = &mut slot.first_turn_done;
            let chat_mode_active = &mut slot.chat_mode_active;
            let last_system_prompt = &mut slot.last_system_prompt;
            let last_enable_thinking = &mut slot.last_enable_thinking;
            let last_shared_prefix_hint = &mut slot.last_shared_prefix_hint;

            let _high_prio = self.state.realtime.scheduler.enter_high_priority_decode();
            let restore_arg = restore_ckpt_owned
                .as_ref()
                .map(|(ep, ck)| (*ep, ck.as_ref()));
            let turn_res = ink2.stream_realtime_incremental_turn_with_chunks(
                &mut slot.session,
                restore_arg,
                &pending_replay,
                &formatted_chunk,
                &pending_frames,
                eff_max_tokens,
                eff_temp,
                &eff_stops,
                is_cancelled,
                &mut |start_ckpt| {
                    *turn_start_slot = Some(start_ckpt);
                    *first_turn_done = true;
                    *chat_mode_active = next_chat_mode;
                    *last_system_prompt = next_sys_owned.clone();
                    *last_enable_thinking = eff_thinking;
                    *last_shared_prefix_hint = next_hint_owned.clone();
                },
                &mut |chunk_tok_ids, delta| {
                    if delta.is_empty() {
                        return Ok(());
                    }
                    turn_idx = turn_idx.saturating_add(1);
                    on_delta(delta, turn_idx.saturating_mul(40))?;
                    *actor_emitted = actor_emitted.saturating_add(1);
                    emitted_ids.extend_from_slice(chunk_tok_ids);
                    delta_end_offsets.push(emitted_ids.len());
                    Ok(())
                },
            );
            return match turn_res {
                Ok((post_epoch, end_ckpt)) => {
                    slot.last_gpu_epoch = post_epoch;
                    slot.restore_from_turn_start = false;
                    slot.turn_end_ckpt = end_ckpt;
                    Ok(())
                }
                Err(e) => {
                    if slot.turn_start_ckpt.is_none()
                        && let Some((_, prev_ck)) = restore_ckpt_owned.take()
                    {
                        if slot.restore_from_turn_start {
                            slot.turn_start_ckpt = prev_ck;
                        } else if slot.turn_end_ckpt.is_none() {
                            slot.turn_end_ckpt = prev_ck;
                        }
                    }
                    slot.last_gpu_epoch = ink2.resident_gpu_epoch();
                    Err(e)
                }
            };
        }

        // Persistent multi-turn & dual-prefix realtime session slot for `Gemma4GgufEngine`
        // (Gemma 4 / Gemma 3 / HY-MT 1.5 / Qwen 3) and `Qwen4ExpGgufEngine` (Qwen 3.5 / Qwen 4),
        // plus test mock backends verifying chat template, `enable_thinking`, dual-prefix L1
        // slot isolation, `TV_SERVE_MAX_BATCH` concurrency, and exact barge-in truncation!
        let use_chat_live_slot = matches!(
            *snap.backend,
            ServeBackend::Gemma4(_) | ServeBackend::Qwen4(_)
        ) || {
            #[cfg(test)]
            {
                matches!(
                    *snap.backend,
                    ServeBackend::MockWithOpts(_) | ServeBackend::MockStreaming(_)
                )
            }
            #[cfg(not(test))]
            {
                false
            }
        };

        if use_chat_live_slot {
            let slot_arc = self.state.realtime.get_or_create_chat_slot(rt_session_id)?;
            let mut slot_guard = slot_arc
                .lock()
                .map_err(|_| CoreError::IoError("chat slot lock poisoned".to_string()))?;
            let slot = &mut *slot_guard;

            // Merge per-turn overrides cleanly onto persisted session params without mutating them.
            let effective_system = params
                .system_prompt
                .as_ref()
                .or(slot.params.system_prompt.as_ref())
                .cloned();
            let effective_thinking = params.enable_thinking.or(slot.params.enable_thinking);
            let effective_hint = params
                .shared_prefix_hint
                .as_ref()
                .or(slot.params.shared_prefix_hint.as_ref())
                .cloned();
            let effective_stops = if !params.stop_sequences.is_empty() {
                params.stop_sequences.clone()
            } else {
                slot.params.stop_sequences.clone()
            };
            let turn_max_tokens = params
                .max_tokens
                .or(slot.params.max_tokens)
                .unwrap_or(128)
                .clamp(1, 4096);
            let turn_temperature = params
                .temperature
                .or(slot.params.temperature)
                .unwrap_or(0.0);

            let mut messages: Vec<ChatMessage> = Vec::with_capacity(slot.history.len() + 2);
            if let Some(ref sys) = effective_system
                && !sys.is_empty()
            {
                messages.push(ChatMessage {
                    role: "system".to_string(),
                    content: sys.clone(),
                    name: None,
                    tool_calls: Vec::new(),
                });
            }
            messages.extend(slot.history.iter().cloned());
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: prompt_text.to_string(),
                name: None,
                tool_calls: Vec::new(),
            });

            let rendered_prompt = serve_voice_ext::render_chat_prompt_for_backend(
                &snap.backend,
                &self.state.model_id,
                None,
                &messages,
                &[],
                effective_thinking,
            );
            let auto_rendered_prefix = serve_voice_ext::extract_rendered_shared_prefix(
                &snap.backend,
                &self.state.model_id,
                None,
                &messages,
                &[],
                effective_thinking,
            );

            // Resolve BOTH the L1 GPU-Blit prefix pin string AND an isolated slot tag so
            // simultaneous bidirectional translation (`zh->en` vs `en->zh`) pins two distinct
            // prefix slots inside the engine's 16-slot GPU-Blit L1 pool without cross-eviction.
            let (resolved_shared_prefix, cache_slot_key) = match effective_hint.as_deref() {
                Some(raw_hint) if !raw_hint.is_empty() => {
                    if rendered_prompt.starts_with(raw_hint) {
                        (Some(raw_hint.to_string()), format!("slot:{raw_hint}"))
                    } else if !auto_rendered_prefix.is_empty() {
                        (
                            Some(auto_rendered_prefix.clone()),
                            format!("slot:{raw_hint}"),
                        )
                    } else {
                        (Some(raw_hint.to_string()), format!("slot:{raw_hint}"))
                    }
                }
                _ => (
                    (!auto_rendered_prefix.is_empty()).then_some(auto_rendered_prefix.clone()),
                    format!("sid:{rt_session_id}"),
                ),
            };

            let cache_ctx_digest = format!(
                "rt-chat|model={}|base={}|think={:?}|{cache_slot_key}",
                self.state.model_id, snap.receipt.base_sha256, effective_thinking
            );

            let req_seq = self.state.realtime.turn_seq.fetch_add(1, Ordering::AcqRel);
            let prompt_tokens = snap.backend.count_prompt_tokens(&rendered_prompt);
            let ctx_limit = snap.backend.context_length();
            if prompt_tokens > ctx_limit
                || prompt_tokens.saturating_add(turn_max_tokens) > ctx_limit
            {
                return Err(CoreError::ResourceExhausted(
                    "realtime turn prompt_tokens + max_tokens exceeds model context_length",
                ));
            }
            let mut admitted = self
                .state
                .batch_scheduler()
                .submit_request(BatchRequestSpec {
                    request_id: req_seq,
                    isolation_domain,
                    shared_prefix: resolved_shared_prefix.clone().unwrap_or_default(),
                    prompt_tokens,
                    max_new_tokens: turn_max_tokens,
                    priority: 10,
                    wait_timeout: Some(Duration::from_secs(30)),
                })
                .map_err(|e| {
                    CoreError::realtime(
                        RealtimeErrorCode::SessionCapacityExceeded,
                        "ChatLiveRealtimeSlot",
                        e.to_string(),
                    )
                })?;

            let cancel_flag = Arc::new(AtomicBool::new(is_cancelled()));
            self.state
                .realtime
                .register_cancel_flag(rt_session_id, Arc::clone(&cancel_flag));

            let mut opts = Qwen4GenerateOptions {
                max_tokens: turn_max_tokens,
                temperature: turn_temperature,
                stop_sequences: effective_stops,
                shared_prefix_hint: resolved_shared_prefix.clone(),
                cancel: Some(Arc::clone(&cancel_flag)),
                ..Qwen4GenerateOptions::default()
            }
            .with_cache_isolation(isolation_domain.raw(), cache_ctx_digest);
            serve_voice_ext::ensure_backend_stop_sequences(
                &snap.backend,
                &self.state.model_id,
                None,
                &mut opts.stop_sequences,
            );
            if matches!(*snap.backend, ServeBackend::Qwen4(_)) {
                for marker in ["<|im_end|>", "<|endoftext|>"] {
                    if !opts.stop_sequences.iter().any(|s| s == marker) {
                        opts.stop_sequences.push(marker.to_string());
                    }
                }
            }

            let hints = serve_voice_ext::ServeExecutionHints {
                shared_prefix_hint: resolved_shared_prefix,
                cancel: Some(Arc::clone(&cancel_flag)),
                cancel_token: None,
            };

            slot.last_turn_actor_start = slot.actor_emitted_total;
            slot.last_turn_history_len = slot.history.len();
            slot.last_turn_user_text = prompt_text.to_string();
            slot.last_turn_emitted_deltas.clear();

            let mut turn_idx = 0_u64;
            let actor_emitted = &mut slot.actor_emitted_total;
            let emitted_deltas = &mut slot.last_turn_emitted_deltas;
            let cb_cancel = Arc::clone(&cancel_flag);
            let mut prefill_noted = false;

            let _high_prio = self.state.realtime.scheduler.enter_high_priority_decode();
            let gen_res = {
                let mut stream_cb = |delta: &str| -> CoreResult<()> {
                    if is_cancelled() || cb_cancel.load(Ordering::Acquire) {
                        cb_cancel.store(true, Ordering::Release);
                        return Err(CoreError::Cancelled("realtime barge-in cancelled"));
                    }
                    if !prefill_noted {
                        prefill_noted = true;
                        admitted.record_prefill_complete(prompt_tokens);
                    }
                    admitted.record_decode_step(1);
                    turn_idx = turn_idx.saturating_add(1);
                    on_delta(delta, turn_idx.saturating_mul(40))?;
                    *actor_emitted = actor_emitted.saturating_add(1);
                    emitted_deltas.push(delta.to_string());
                    Ok(())
                };
                snap.backend.generate_with_callback_and_hints(
                    &rendered_prompt,
                    &[],
                    &opts,
                    req_seq,
                    isolation_domain,
                    &hints,
                    Some(&mut stream_cb),
                )
            };
            self.state.realtime.clear_cancel_flag(rt_session_id);

            let out = gen_res?;
            if turn_idx == 0
                && !out.text.is_empty()
                && !is_cancelled()
                && !cancel_flag.load(Ordering::Acquire)
            {
                admitted.record_prefill_complete(prompt_tokens);
                admitted.record_decode_step(out.completion_tokens.max(1));
                on_delta(&out.text, 40)?;
                slot.actor_emitted_total = slot.actor_emitted_total.saturating_add(1);
                slot.last_turn_emitted_deltas.push(out.text.clone());
            }
            admitted.settle_completion(
                out.prompt_tokens,
                out.completion_tokens,
                out.restored_prefix,
            );
            slot.last_restored_prefix = out.restored_prefix;
            if out.restored_prefix > 0 {
                self.state
                    .realtime
                    .chat_prefix_cache_hits
                    .fetch_add(1, Ordering::AcqRel);
            }

            let assistant_text: String = if slot.last_turn_emitted_deltas.is_empty() {
                out.text
            } else {
                slot.last_turn_emitted_deltas.concat()
            };
            slot.history.push(ChatMessage {
                role: "user".to_string(),
                content: prompt_text.to_string(),
                name: None,
                tool_calls: Vec::new(),
            });
            slot.history.push(ChatMessage {
                role: "assistant".to_string(),
                content: assistant_text,
                name: None,
                tool_calls: Vec::new(),
            });
            return Ok(());
        }

        let _high_prio = self.state.realtime.scheduler.enter_high_priority_decode();
        let req_seq = self.state.realtime.turn_seq.fetch_add(1, Ordering::AcqRel);
        let cancel_flag = Arc::new(AtomicBool::new(is_cancelled()));
        self.state
            .realtime
            .register_cancel_flag(rt_session_id, Arc::clone(&cancel_flag));
        let mut opts = Qwen4GenerateOptions {
            max_tokens: effective_max_tokens.clamp(1, 512),
            temperature: effective_temp,
            stop_sequences: params.stop_sequences.clone(),
            shared_prefix_hint: params.shared_prefix_hint.clone(),
            cancel: Some(Arc::clone(&cancel_flag)),
            ..Qwen4GenerateOptions::default()
        };
        opts.isolation_domain_id = Some(isolation_domain.raw());

        let mut token_idx = 0_u64;
        let cb_cancel = Arc::clone(&cancel_flag);
        let gen_res = {
            let mut stream_cb = |delta: &str| -> CoreResult<()> {
                if is_cancelled() || cb_cancel.load(Ordering::Acquire) {
                    cb_cancel.store(true, Ordering::Release);
                    return Err(CoreError::Cancelled("realtime barge-in cancelled"));
                }
                token_idx = token_idx.saturating_add(1);
                on_delta(delta, token_idx.saturating_mul(40))
            };
            snap.backend.generate_with_callback_and_domain(
                prompt_text,
                &[],
                &opts,
                req_seq,
                isolation_domain,
                Some(&mut stream_cb),
            )
        };
        self.state.realtime.clear_cancel_flag(rt_session_id);
        let out = gen_res?;

        // Some non-streaming backends emit the full text without per-token callbacks; forward cleanly.
        if token_idx == 0 && !out.text.is_empty() && !is_cancelled() {
            on_delta(&out.text, 40)?;
        }
        Ok(())
    }

    fn on_interrupt_truncate(
        &self,
        rt_session_id: &str,
        target_token_pos: usize,
    ) -> CoreResult<()> {
        self.state.realtime.trigger_cancel_flag(rt_session_id);

        let slot_arc =
            {
                let map =
                    self.state.realtime.ds41_sessions.lock().map_err(|_| {
                        CoreError::IoError("ds41_sessions lock poisoned".to_string())
                    })?;
                map.get(rt_session_id).map(Arc::clone)
            };
        if let Some(slot_arc) = slot_arc {
            let mut slot = slot_arc
                .lock()
                .map_err(|_| CoreError::IoError("ds41 slot lock poisoned".to_string()))?;
            let keep_deltas = target_token_pos.saturating_sub(slot.last_turn_actor_start);
            let ds41_target = if keep_deltas == 0 {
                slot.last_turn_ds41_start
            } else {
                slot.emitted_ds41_positions
                    .get(keep_deltas - 1)
                    .copied()
                    .unwrap_or_else(|| slot.session.current_token_pos())
            }
            .min(slot.session.current_token_pos());
            let _receipt = slot.session.interrupt_and_truncate(ds41_target)?;
            slot.actor_emitted_total = target_token_pos;
            slot.emitted_ds41_positions.truncate(keep_deltas);
            self.state
                .realtime
                .ds41_rollback_count
                .fetch_add(1, Ordering::AcqRel);
            return Ok(());
        }

        let ink2_slot_arc = {
            let map =
                self.state.realtime.inkling2_sessions.lock().map_err(|_| {
                    CoreError::IoError("inkling2_sessions lock poisoned".to_string())
                })?;
            map.get(rt_session_id).map(Arc::clone)
        };
        if let Some(slot_arc) = ink2_slot_arc {
            let snap = self.state.active_payload();
            if let Some(ink2) = snap.backend.inkling2_engine() {
                let mut slot = slot_arc
                    .lock()
                    .map_err(|_| CoreError::IoError("inkling2 slot lock poisoned".to_string()))?;
                let keep_deltas = target_token_pos.saturating_sub(slot.last_turn_actor_start);
                let slot_ref = &mut *slot;
                if let Some(ref ckpt) = slot_ref.turn_start_ckpt {
                    let (_, post_epoch) =
                        ink2.restore_realtime_checkpoint_leased(&mut slot_ref.session, ckpt)?;
                    slot_ref.restore_from_turn_start = true;
                    slot_ref.turn_end_ckpt = None;
                    slot_ref.last_gpu_epoch = post_epoch;
                    let keep_tok_count = if keep_deltas == 0 {
                        0
                    } else if let Some(&end_idx) = slot_ref
                        .delta_token_end_offsets
                        .get(keep_deltas.saturating_sub(1))
                    {
                        end_idx.min(slot_ref.emitted_token_ids.len())
                    } else {
                        slot_ref.emitted_token_ids.len()
                    };
                    slot_ref.pending_replay_tokens =
                        slot_ref.emitted_token_ids[..keep_tok_count].to_vec();
                    slot_ref.emitted_token_ids.truncate(keep_tok_count);
                    slot_ref.delta_token_end_offsets.truncate(keep_deltas);
                    slot_ref.actor_emitted_total = target_token_pos;
                    self.state
                        .realtime
                        .ds41_rollback_count
                        .fetch_add(1, Ordering::AcqRel);
                }
            }
            return Ok(());
        }

        let chat_slot_arc =
            {
                let map =
                    self.state.realtime.chat_sessions.lock().map_err(|_| {
                        CoreError::IoError("chat_sessions lock poisoned".to_string())
                    })?;
                map.get(rt_session_id).map(Arc::clone)
            };
        if let Some(slot_arc) = chat_slot_arc {
            let mut slot = slot_arc
                .lock()
                .map_err(|_| CoreError::IoError("chat slot lock poisoned".to_string()))?;
            let keep_deltas = target_token_pos.saturating_sub(slot.last_turn_actor_start);
            let prev_history_len = slot.last_turn_history_len;
            slot.history.truncate(prev_history_len);
            let keep_n = keep_deltas.min(slot.last_turn_emitted_deltas.len());
            if keep_n > 0 {
                let kept_assistant: String = slot.last_turn_emitted_deltas[..keep_n].concat();
                let kept_user = slot.last_turn_user_text.clone();
                slot.history.push(ChatMessage {
                    role: "user".to_string(),
                    content: kept_user,
                    name: None,
                    tool_calls: Vec::new(),
                });
                slot.history.push(ChatMessage {
                    role: "assistant".to_string(),
                    content: kept_assistant,
                    name: None,
                    tool_calls: Vec::new(),
                });
            }
            slot.last_turn_emitted_deltas.truncate(keep_n);
            slot.actor_emitted_total = target_token_pos;
            self.state
                .realtime
                .chat_rollback_count
                .fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }

    fn on_video_frame_ingested(&self, rt_session_id: &str, payload: &[u8]) -> CoreResult<()> {
        let snap = self.state.active_payload();
        let Some(ink2) = snap.backend.inkling2_engine() else {
            return Ok(());
        };
        let saved_params = self.state.realtime.get_saved_session_params(rt_session_id);
        let slot_arc = {
            let mut map =
                self.state.realtime.inkling2_sessions.lock().map_err(|_| {
                    CoreError::IoError("inkling2_sessions lock poisoned".to_string())
                })?;
            Arc::clone(map.entry(rt_session_id.to_string()).or_insert_with(|| {
                Arc::new(Mutex::new(Inkling2LiveRealtimeSlot {
                    session: ink2.start_chat_session(),
                    params: saved_params,
                    first_turn_done: false,
                    chat_mode_active: false,
                    needs_clean_reset: false,
                    restore_from_turn_start: false,
                    last_system_prompt: None,
                    last_enable_thinking: None,
                    last_shared_prefix_hint: None,
                    last_gpu_epoch: 0,
                    actor_emitted_total: 0,
                    last_turn_actor_start: 0,
                    turn_start_ckpt: None,
                    turn_end_ckpt: None,
                    emitted_token_ids: Vec::new(),
                    delta_token_end_offsets: Vec::new(),
                    pending_replay_tokens: Vec::new(),
                    pending_video_frames: Vec::new(),
                }))
            }))
        };
        let mut slot = slot_arc
            .lock()
            .map_err(|_| CoreError::IoError("inkling2 slot lock poisoned".to_string()))?;
        // Keep only the latest 2 visual frames (matching Inkling2 `temporal_patch_size = 2`) to bound RAM.
        if slot.pending_video_frames.len() >= 2 {
            slot.pending_video_frames.remove(0);
        }
        slot.pending_video_frames.push(payload.to_vec());
        Ok(())
    }

    fn on_state_tick(
        &self,
        rt_session_id: &str,
        payload: &[u8],
    ) -> CoreResult<tensvode_server_stream::StateTickOutcome> {
        let snap = self.state.active_payload();
        self.state.decisions.evaluate_state_tick_with_lease(
            rt_session_id,
            &snap.backend,
            &snap.decision_lease,
            payload,
        )
    }

    fn on_session_closed(&self, rt_session_id: &str) {
        self.state.decisions.close_session(rt_session_id);
        self.state.realtime.clear_cancel_flag(rt_session_id);
        if let Ok(mut map) = self.state.realtime.session_params.lock() {
            let _ = map.remove(rt_session_id);
        }
        if let Ok(mut map) = self.state.realtime.ds41_sessions.lock() {
            let _ = map.remove(rt_session_id);
        }
        if let Ok(mut map) = self.state.realtime.inkling2_sessions.lock() {
            let _ = map.remove(rt_session_id);
        }
        if let Ok(mut map) = self.state.realtime.chat_sessions.lock() {
            let _ = map.remove(rt_session_id);
        }
    }
}

/// Checks if an HTTP request is an RFC 6455 WebSocket upgrade on `/v1/realtime` and serves it.
pub(crate) fn try_handle_ws_upgrade(
    method: &str,
    path: &str,
    headers: &HashMap<String, String>,
    prefetched: &[u8],
    mut stream: TcpStream,
    state: Arc<ServerState>,
) -> Option<TcpStream> {
    if method != "GET" || path != "/v1/realtime" {
        return Some(stream);
    }
    let enabled = state.realtime.config.lock().map_or(true, |c| c.enable_ws);
    if !enabled {
        write_json_error(
            &mut stream,
            503,
            "Service Unavailable",
            "WebSocket realtime endpoint is disabled",
            "realtime_error",
        );
        return None;
    }
    let (resp, selected_proto) =
        match build_ws_upgrade_response(headers, &[WS_SUBPROTOCOL_REALTIME_V1]) {
            Ok(v) => v,
            Err(e) => {
                let status = e
                    .realtime_code()
                    .map_or(400, RealtimeErrorCode::http_status);
                write_json_error(
                    &mut stream,
                    status,
                    "Bad Request",
                    &e.to_string(),
                    "realtime_handshake_error",
                );
                return None;
            }
        };
    if stream.write_all(resp.as_bytes()).is_err() || stream.flush().is_err() {
        return None;
    }
    let _ = stream.set_read_timeout(None);
    let _ = stream.set_write_timeout(None);
    let executor = Arc::new(ServerStateTurnExecutor::new(Arc::clone(&state)));
    let _ = serve_ws_connection_with_prefetched(
        stream,
        prefetched,
        IsolationDomainId::authorized_public(),
        Arc::clone(&state.realtime.registry),
        executor,
        selected_proto.is_some(),
    );
    None
}

/// Serves a same-port raw binary TCP (`tv-tcp/v1`) connection detected by `b"TV"` peek.
pub(crate) fn handle_binary_tcp(
    stream: TcpStream,
    state: Arc<ServerState>,
    security: &ServeSecurityConfig,
) {
    let _ = stream.set_read_timeout(None);
    let _ = stream.set_write_timeout(None);
    let executor = Arc::new(ServerStateTurnExecutor::new(Arc::clone(&state)));
    if let Some(expected_key) = security.api_key.as_deref() {
        let verifier = |candidate: &str| -> bool {
            constant_time_eq(candidate.as_bytes(), expected_key.as_bytes())
        };
        let _ = serve_binary_tcp_connection(
            stream,
            IsolationDomainId::authorized_public(),
            Arc::clone(&state.realtime.registry),
            executor,
            Some(&verifier),
        );
    } else {
        let _ = serve_binary_tcp_connection(
            stream,
            IsolationDomainId::authorized_public(),
            Arc::clone(&state.realtime.registry),
            executor,
            None,
        );
    }
}

#[inline]
fn floor_char_boundary_safe(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

pub(crate) fn advance_ds41_stop_window<'a>(
    accumulated: &'a str,
    flushed_len: &mut usize,
    eff_stops: &[String],
    max_stop_len: usize,
) -> (&'a str, bool) {
    let flushed = floor_char_boundary_safe(accumulated, *flushed_len);
    *flushed_len = flushed;
    let search_from = floor_char_boundary_safe(accumulated, flushed.saturating_sub(max_stop_len));
    let mut earliest_hit: Option<usize> = None;
    for stop in eff_stops {
        if let Some(rel) = accumulated[search_from..].find(stop.as_str()) {
            let abs_pos = search_from + rel;
            earliest_hit = Some(match earliest_hit {
                Some(prev) => prev.min(abs_pos),
                None => abs_pos,
            });
        }
    }
    if let Some(hit_pos) = earliest_hit {
        let hit_safe = floor_char_boundary_safe(accumulated, hit_pos);
        let chunk = if hit_safe > flushed {
            &accumulated[flushed..hit_safe]
        } else {
            ""
        };
        *flushed_len = accumulated.len();
        return (chunk, true);
    }
    let tail = &accumulated[flushed..];
    let mut hold_bytes = 0_usize;
    for stop in eff_stops {
        let max_k = tail.len().min(stop.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            let start = tail.len() - k;
            if tail.is_char_boundary(start) && stop.starts_with(&tail[start..]) {
                hold_bytes = hold_bytes.max(k);
                break;
            }
        }
    }
    let emit_end =
        floor_char_boundary_safe(accumulated, accumulated.len().saturating_sub(hold_bytes));
    if emit_end > flushed {
        let chunk = &accumulated[flushed..emit_end];
        *flushed_len = emit_end;
        (chunk, false)
    } else {
        ("", false)
    }
}

#[cfg(test)]
#[path = "serve_realtime_voice_tests.rs"]
mod serve_realtime_voice_tests;
