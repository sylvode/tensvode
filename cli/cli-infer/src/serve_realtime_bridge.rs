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
    actor_emitted_total: usize,
    last_turn_actor_start: usize,
    last_turn_ds41_start: usize,
    emitted_ds41_positions: Vec<usize>,
}

/// Persistent incremental Inkling2 session state kept across turns for one `rt_session_id`.
struct Inkling2LiveRealtimeSlot {
    session: Inkling2ChatSession,
    actor_emitted_total: usize,
    last_turn_actor_start: usize,
    turn_start_ckpt: Option<Inkling2DiyCheckpoint>,
    emitted_token_ids: Vec<u32>,
    pending_replay_tokens: Vec<u32>,
    pending_video_frames: Vec<Vec<u8>>,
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
    pub(crate) fn configure(
        &self,
        tcp_port: u16,
        cfg: &RealtimeServeConfig,
    ) -> CoreResult<()> {
        cfg.validate()?;
        if let Ok(mut g) = self.config.lock() {
            *g = cfg.clone();
        }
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
        let slot_arc = self.state.realtime.get_or_create_chat_slot(rt_session_id)?;
        let mut slot = slot_arc
            .lock()
            .map_err(|_| CoreError::IoError("chat slot lock poisoned".to_string()))?;
        slot.params = params.clone();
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
            let slot_arc = {
                let mut map = self
                    .state
                    .realtime
                    .ds41_sessions
                    .lock()
                    .map_err(|_| CoreError::IoError("ds41_sessions lock poisoned".to_string()))?;
                Arc::clone(map.entry(rt_session_id.to_string()).or_insert_with(|| {
                    let sess = Ds41RealtimeSession::new(Arc::clone(&ds41_engine))
                        .with_scheduler(Arc::clone(&self.state.realtime.scheduler));
                    Arc::new(Mutex::new(Ds41LiveRealtimeSlot {
                        session: sess,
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
            let cycles_before = slot.session.dspark_verify_cycles();
            slot.last_turn_actor_start = slot.actor_emitted_total;
            slot.emitted_ds41_positions.clear();

            let turn_res: CoreResult<()> = (|| {
                let _ = slot.session.append_input_chunk(
                    StreamInputChunk::TextUtf8(prompt_text.to_string()),
                    DEFAULT_REALTIME_PREFILL_CHUNK,
                )?;
                slot.last_turn_ds41_start = slot.session.current_token_pos();
                let cancel_tok = CancellationToken::new();
                let opts = RealtimeDecodeOptions {
                    max_new_tokens: effective_max_tokens.clamp(1, 512),
                    temperature: effective_temp,
                    ..RealtimeDecodeOptions::default()
                };
                let mut turn_idx = 0_u64;
                let actor_emitted = &mut slot.actor_emitted_total;
                let emitted_positions = &mut slot.emitted_ds41_positions;
                let _ = slot.session.decode_until_eot(&opts, &cancel_tok, &mut |ev| {
                    if is_cancelled() {
                        cancel_tok.cancel(1);
                        return Err(CoreError::Cancelled("realtime barge-in cancelled"));
                    }
                    let delta = if ev.text_delta.is_empty() {
                        format!("<tok:{}>", ev.token_id)
                    } else {
                        ev.text_delta
                    };
                    turn_idx = turn_idx.saturating_add(1);
                    *actor_emitted = actor_emitted.saturating_add(1);
                    emitted_positions.push(ev.token_pos);
                    on_delta(&delta, turn_idx.saturating_mul(40))
                })?;
                Ok(())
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
        // across turns, injects `mmproj` visual frames when buffered, and supports `< 20ms` O(1)
        // exact checkpoint rollback on barge-in truncation!
        if let Some(ink2) = snap.backend.inkling2_engine() {
            let slot_arc = {
                let mut map = self
                    .state
                    .realtime
                    .inkling2_sessions
                    .lock()
                    .map_err(|_| CoreError::IoError("inkling2_sessions lock poisoned".to_string()))?;
                Arc::clone(map.entry(rt_session_id.to_string()).or_insert_with(|| {
                    Arc::new(Mutex::new(Inkling2LiveRealtimeSlot {
                        session: ink2.start_chat_session(),
                        actor_emitted_total: 0,
                        last_turn_actor_start: 0,
                        turn_start_ckpt: None,
                        emitted_token_ids: Vec::new(),
                        pending_replay_tokens: Vec::new(),
                        pending_video_frames: Vec::new(),
                    }))
                }))
            };

            let mut slot_guard = slot_arc
                .lock()
                .map_err(|_| CoreError::IoError("inkling2 slot lock poisoned".to_string()))?;
            let slot = &mut *slot_guard;
            slot.last_turn_actor_start = slot.actor_emitted_total;
            slot.emitted_token_ids.clear();
            let pending_replay = std::mem::take(&mut slot.pending_replay_tokens);
            let pending_frames = std::mem::take(&mut slot.pending_video_frames);

            let mut turn_idx = 0_u64;
            let turn_start_slot = &mut slot.turn_start_ckpt;
            let emitted_ids = &mut slot.emitted_token_ids;
            let actor_emitted = &mut slot.actor_emitted_total;

            let _high_prio = self.state.realtime.scheduler.enter_high_priority_decode();
            return ink2.stream_realtime_incremental_turn(
                &mut slot.session,
                &pending_replay,
                prompt_text,
                &pending_frames,
                effective_max_tokens.clamp(1, 512),
                is_cancelled,
                &mut |start_ckpt| {
                    *turn_start_slot = Some(start_ckpt);
                },
                &mut |tok_id, delta| {
                    let emit_str = if delta.is_empty() {
                        format!("<tok:{tok_id}>")
                    } else {
                        delta.to_string()
                    };
                    turn_idx = turn_idx.saturating_add(1);
                    on_delta(&emit_str, turn_idx.saturating_mul(40))?;
                    *actor_emitted = actor_emitted.saturating_add(1);
                    emitted_ids.push(tok_id);
                    Ok(())
                },
            );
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
                        (Some(auto_rendered_prefix.clone()), format!("slot:{raw_hint}"))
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
            if turn_idx == 0 && !out.text.is_empty() && !is_cancelled() && !cancel_flag.load(Ordering::Acquire) {
                admitted.record_prefill_complete(prompt_tokens);
                admitted.record_decode_step(out.completion_tokens.max(1));
                on_delta(&out.text, 40)?;
                slot.actor_emitted_total = slot.actor_emitted_total.saturating_add(1);
                slot.last_turn_emitted_deltas.push(out.text.clone());
            }
            admitted.settle_completion(out.prompt_tokens, out.completion_tokens, out.restored_prefix);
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

    fn on_interrupt_truncate(&self, rt_session_id: &str, target_token_pos: usize) -> CoreResult<()> {
        self.state.realtime.trigger_cancel_flag(rt_session_id);

        let slot_arc = {
            let map = self
                .state
                .realtime
                .ds41_sessions
                .lock()
                .map_err(|_| CoreError::IoError("ds41_sessions lock poisoned".to_string()))?;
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
            let map = self
                .state
                .realtime
                .inkling2_sessions
                .lock()
                .map_err(|_| CoreError::IoError("inkling2_sessions lock poisoned".to_string()))?;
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
                    let _ = ink2.restore_realtime_checkpoint(&mut slot_ref.session, ckpt)?;
                    let keep_n = keep_deltas.min(slot_ref.emitted_token_ids.len());
                    slot_ref.pending_replay_tokens = slot_ref.emitted_token_ids[..keep_n].to_vec();
                    slot_ref.emitted_token_ids.truncate(keep_n);
                    slot_ref.actor_emitted_total = target_token_pos;
                    self.state
                        .realtime
                        .ds41_rollback_count
                        .fetch_add(1, Ordering::AcqRel);
                }
            }
            return Ok(());
        }

        let chat_slot_arc = {
            let map = self
                .state
                .realtime
                .chat_sessions
                .lock()
                .map_err(|_| CoreError::IoError("chat_sessions lock poisoned".to_string()))?;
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
        let slot_arc = {
            let mut map = self
                .state
                .realtime
                .inkling2_sessions
                .lock()
                .map_err(|_| CoreError::IoError("inkling2_sessions lock poisoned".to_string()))?;
            Arc::clone(map.entry(rt_session_id.to_string()).or_insert_with(|| {
                Arc::new(Mutex::new(Inkling2LiveRealtimeSlot {
                    session: ink2.start_chat_session(),
                    actor_emitted_total: 0,
                    last_turn_actor_start: 0,
                    turn_start_ckpt: None,
                    emitted_token_ids: Vec::new(),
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

    fn on_session_closed(&self, rt_session_id: &str) {
        self.state.realtime.clear_cancel_flag(rt_session_id);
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
    let enabled = state
        .realtime
        .config
        .lock()
        .map_or(true, |c| c.enable_ws);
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

#[cfg(test)]
#[path = "serve_realtime_voice_tests.rs"]
mod serve_realtime_voice_tests;
