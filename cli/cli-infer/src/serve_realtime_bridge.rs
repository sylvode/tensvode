//! Bridge wiring `tv serve`'s `ServerState`, `ServeBackend`, `HotSwapSnapshotManager`, and
//! `ServeSecurityConfig` into `server-ws` (RFC 6455 WebSocket + raw binary TCP) and optional
//! `server-quic` (QUIC + WebTransport).

use std::collections::HashMap;
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_sdk::{ChunkedPrefillCoordinator, CheckpointRingLedger, Qwen4GenerateOptions};
use tensvode_server_core::{
    DEFAULT_MAX_CHECKPOINT_RING_MIB, DEFAULT_MAX_REALTIME_SESSIONS, MediaModalityFlags,
    RealtimeHealthStatus, RealtimeServeConfig,
};
use tensvode_server_stream::{RealtimeTrajectoryTap, SessionRegistry};
use tensvode_server_ws::{
    RealtimeTurnExecutor, WS_SUBPROTOCOL_REALTIME_V1, build_ws_upgrade_response,
    serve_binary_tcp_connection, serve_ws_connection,
};

use super::serve_security::{ServeSecurityConfig, constant_time_eq};
use super::{ServerState, write_json_error};

/// Live realtime streaming runtime attached to [`ServerState`].
pub(crate) struct ServeRealtimeRuntime {
    pub(crate) registry: Arc<SessionRegistry>,
    pub(crate) config: Mutex<RealtimeServeConfig>,
    pub(crate) health: Mutex<RealtimeHealthStatus>,
    pub(crate) scheduler: Arc<ChunkedPrefillCoordinator>,
    pub(crate) _checkpoint_ledger: CheckpointRingLedger,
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
            turn_seq: AtomicU64::new(1),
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
        // Honest default: text-only unless a multimodal audio/vision encoder is explicitly loaded.
        MediaModalityFlags::text_only()
    }

    fn stream_text_turn(
        &self,
        _rt_session_id: &str,
        isolation_domain: IsolationDomainId,
        prompt_text: &str,
        max_tokens: usize,
        is_cancelled: &dyn Fn() -> bool,
        on_delta: &mut dyn FnMut(&str, u64) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let _high_prio = self.state.realtime.scheduler.enter_high_priority_decode();
        let snap = self.state.active_payload();
        let req_seq = self.state.realtime.turn_seq.fetch_add(1, Ordering::AcqRel);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut opts = Qwen4GenerateOptions {
            max_tokens: max_tokens.clamp(1, 512),
            temperature: 0.0,
            cancel: Some(Arc::clone(&cancel_flag)),
            ..Qwen4GenerateOptions::default()
        };
        opts.isolation_domain_id = Some(isolation_domain.raw());

        let mut token_idx = 0_u64;
        let mut stream_cb = |delta: &str| -> CoreResult<()> {
            if is_cancelled() {
                cancel_flag.store(true, Ordering::Release);
                return Err(CoreError::Cancelled("realtime barge-in cancelled"));
            }
            token_idx = token_idx.saturating_add(1);
            on_delta(delta, token_idx.saturating_mul(40))
        };

        let out = snap.backend.generate_with_callback_and_domain(
            prompt_text,
            &[],
            &opts,
            req_seq,
            isolation_domain,
            Some(&mut stream_cb),
        )?;

        // Some non-streaming backends emit the full text without per-token callbacks; forward cleanly.
        if token_idx == 0 && !out.text.is_empty() && !is_cancelled() {
            on_delta(&out.text, 40)?;
        }
        Ok(())
    }
}

/// Checks if an HTTP request is an RFC 6455 WebSocket upgrade on `/v1/realtime` and serves it.
pub(crate) fn try_handle_ws_upgrade(
    method: &str,
    path: &str,
    headers: &HashMap<String, String>,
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
    let _ = serve_ws_connection(
        stream,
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
