//! Isolated QUIC (`ALPN tv-rt/1`) and HTTP/3 WebTransport (`ALPN h3`) server endpoint built on
//! `quinn` + private `tokio` runtime strictly contained inside `server/server-quic`.
//!
//! 4-Channel Isolation (Spec §3.3):
//! - Channel 1 (BiDi Stream 0, Priority 0): Control (`SessionInit`, `SessionResume`, `ControlInterrupt`, `Ping`, `ActionProposal`)
//! - Channel 2 (Server Uni Stream, Priority 1): Streaming text/audio/action outputs
//! - Channel 3 (RFC 9221 Unreliable Datagram): 20 ms low-latency audio (`<= min(1150, max_datagram_size)`)
//! - Channel 4 (Per-Frame Client Uni Stream): Video frames with `STOP_SENDING(0x1001 = STOP_CODE_STALE_FRAME)`

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use quinn::{Connection, Endpoint, RecvStream, SendStream, VarInt};
use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_server_core::{
    DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES, DEFAULT_REALTIME_MAX_CONTEXT_TOKENS, RealtimeTransportKind,
    VisualRetentionPolicy,
};
use tensvode_server_stream::{
    ActionProposalPayload, CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameHeader, FrameKind,
    PRX_TRAJECTORY_SCHEMA_V1, QuicAppCode, RealtimeSessionActor, RealtimeTurnExecutor,
    SessionRegistry, TRACK_CONTROL, TrajectoryRecord, WIRE_HEADER_LEN, WireFrame,
};

use crate::tls::{ALPN_HTTP3, QuicTlsMaterial, build_quinn_server_config, resolve_server_tls};
use crate::webtransport_h3::{
    H3_STREAM_TYPE_CONTROL, H3_STREAM_TYPE_WEBTRANSPORT_UNI, WT_BIDI_STREAM_TYPE,
    accept_webtransport_session, read_varint_async,
};

struct PendingQuicStateTick {
    ticket: u64,
    session_id: String,
    seq: u32,
    payload: Vec<u8>,
    enqueued_at: Instant,
}

/// Non-blocking latest-frame coalescing `StateTick` coordinator for QUIC/WebTransport control
/// streams so slow ticks never block `ControlInterrupt` and superseded results are never written.
struct QuicStateTickWorker {
    latest_ticket: Arc<AtomicU64>,
    pending: Arc<Mutex<Option<PendingQuicStateTick>>>,
    notify: Arc<tokio::sync::Notify>,
    task: tokio::task::JoinHandle<()>,
}

fn attach_quic_tick_timing_json(raw: &str, queue_wait_ms: f64, compute_ms: f64) -> String {
    match serde_json::from_str::<Value>(raw) {
        Ok(mut v) => {
            if let Some(obj) = v.as_object_mut() {
                obj.insert("queue_wait_ms".to_string(), json!(queue_wait_ms));
                obj.insert("compute_ms".to_string(), json!(compute_ms));
            }
            v.to_string()
        }
        Err(_) => raw.to_string(),
    }
}

impl QuicStateTickWorker {
    fn spawn(
        executor: Arc<dyn RealtimeTurnExecutor>,
        send: Arc<tokio::sync::Mutex<SendStream>>,
    ) -> Self {
        let latest_ticket = Arc::new(AtomicU64::new(0));
        let pending: Arc<Mutex<Option<PendingQuicStateTick>>> = Arc::new(Mutex::new(None));
        let notify = Arc::new(tokio::sync::Notify::new());
        let lt_cl = Arc::clone(&latest_ticket);
        let p_cl = Arc::clone(&pending);
        let n_cl = Arc::clone(&notify);
        let task = tokio::spawn(async move {
            loop {
                n_cl.notified().await;
                let item = p_cl.lock().ok().and_then(|mut g| g.take());
                let Some(item) = item else {
                    continue;
                };
                let queue_wait_ms = item.enqueued_at.elapsed().as_secs_f64() * 1000.0;
                if lt_cl.load(Ordering::Acquire) != item.ticket {
                    continue;
                }
                let exec_cl = Arc::clone(&executor);
                let sid = item.session_id.clone();
                let payload = item.payload;
                let t_compute = Instant::now();
                let res =
                    tokio::task::spawn_blocking(move || exec_cl.on_state_tick(&sid, &payload))
                        .await;
                let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
                if lt_cl.load(Ordering::Acquire) != item.ticket {
                    continue;
                }
                match res {
                    Ok(Ok(outcome)) => {
                        let pj_json = attach_quic_tick_timing_json(
                            &outcome.prejudge_json,
                            queue_wait_ms,
                            compute_ms,
                        );
                        if let Ok(pj_frame) = WireFrame::text(
                            FrameKind::JevPreJudge,
                            0,
                            TRACK_CONTROL,
                            item.seq,
                            now_us(),
                            pj_json,
                        ) {
                            let mut s = send.lock().await;
                            let _ = write_quic_wire_frame(&mut s, &pj_frame).await;
                            if let Some(action_json) = outcome.action_line_json
                                && lt_cl.load(Ordering::Acquire) == item.ticket
                                && let Ok(act_frame) = WireFrame::text(
                                    FrameKind::ActionStreamLine,
                                    0,
                                    tensvode_server_stream::TRACK_TEXT_OUT,
                                    item.seq,
                                    now_us(),
                                    action_json,
                                )
                            {
                                let _ = write_quic_wire_frame(&mut s, &act_frame).await;
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        let _ = send_quic_error(&send, &e, item.seq).await;
                    }
                    Err(_) => {}
                }
            }
        });
        Self {
            latest_ticket,
            pending,
            notify,
            task,
        }
    }

    fn submit(&self, session_id: String, seq: u32, payload: Vec<u8>) {
        let ticket = self.latest_ticket.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(mut guard) = self.pending.lock() {
            *guard = Some(PendingQuicStateTick {
                ticket,
                session_id,
                seq,
                payload,
                enqueued_at: Instant::now(),
            });
        }
        self.notify.notify_one();
    }

    fn cancel_pending(&self) {
        self.latest_ticket.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.pending.lock() {
            *guard = None;
        }
    }

    fn abort(self) {
        self.cancel_pending();
        self.task.abort();
    }
}

/// Configuration for starting the isolated QUIC/WebTransport server.
#[derive(Clone, Debug)]
pub struct QuicServerOptions {
    pub bind_addr: SocketAddr,
    pub access_is_lan: bool,
    pub enable_webtransport: bool,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub max_frame_staleness_ms: u64,
    pub api_key: Option<String>,
}

/// Handle to a running isolated QUIC/WebTransport server (100% synchronous public API).
pub struct QuicServerHandle {
    local_addr: SocketAddr,
    tls: QuicTlsMaterial,
    shutdown_flag: Arc<AtomicBool>,
    endpoint: Endpoint,
    runtime: Option<tokio::runtime::Runtime>,
}

impl QuicServerHandle {
    /// Starts the isolated QUIC/WebTransport UDP listener on a dedicated 2-thread tokio runtime.
    pub fn start(
        opts: QuicServerOptions,
        registry: Arc<SessionRegistry>,
        executor: Arc<dyn RealtimeTurnExecutor>,
    ) -> CoreResult<Self> {
        let tls = resolve_server_tls(
            opts.access_is_lan,
            opts.tls_cert.as_deref(),
            opts.tls_key.as_deref(),
        )?;
        let server_cfg = build_quinn_server_config(&tls, opts.enable_webtransport)?;

        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("tv-quic-rt")
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| {
                CoreError::IoError(format!("failed to create isolated QUIC runtime: {e}"))
            })?;

        let endpoint = {
            let _guard = runtime.enter();
            Endpoint::server(server_cfg, opts.bind_addr).map_err(|e| {
                CoreError::IoError(format!("QUIC UDP bind {} failed: {e}", opts.bind_addr))
            })?
        };
        let local_addr = endpoint
            .local_addr()
            .map_err(|e| CoreError::IoError(e.to_string()))?;

        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let ep_accept = endpoint.clone();
        let flag_accept = Arc::clone(&shutdown_flag);
        let staleness_ms = opts.max_frame_staleness_ms.max(1);
        let api_key = opts.api_key.clone();

        runtime.spawn(async move {
            while !flag_accept.load(Ordering::Acquire) {
                let Some(incoming) = ep_accept.accept().await else {
                    break;
                };
                let reg = Arc::clone(&registry);
                let exec = Arc::clone(&executor);
                let key = api_key.clone();
                tokio::spawn(async move {
                    let conn = match incoming.accept() {
                        Ok(connecting) => match connecting.into_0rtt() {
                            Ok((c, _zero_rtt_accepted)) => c,
                            Err(connecting) => match connecting.await {
                                Ok(c) => c,
                                Err(_) => return,
                            },
                        },
                        Err(_) => return,
                    };
                    let alpn = conn
                        .handshake_data()
                        .and_then(|d| {
                            d.downcast::<quinn::crypto::rustls::HandshakeData>()
                                .ok()
                                .and_then(|hd| hd.protocol)
                        })
                        .unwrap_or_default();

                    if alpn.as_slice() == ALPN_HTTP3 {
                        let _ = handle_webtransport_connection(conn, reg, exec, staleness_ms, key)
                            .await;
                    } else {
                        let _ =
                            handle_native_quic_connection(conn, reg, exec, staleness_ms, key).await;
                    }
                });
            }
        });

        Ok(Self {
            local_addr,
            tls,
            shutdown_flag,
            endpoint,
            runtime: Some(runtime),
        })
    }

    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    pub fn cert_der_sha256(&self) -> &str {
        &self.tls.cert_der_sha256
    }

    #[must_use]
    pub fn cert_spki_sha256(&self) -> &str {
        &self.tls.cert_spki_sha256
    }

    /// Gracefully shuts down the QUIC endpoint and isolated tokio runtime.
    pub fn shutdown(mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.endpoint.close(
            VarInt::from_u32(QuicAppCode::CloseNormal.as_u32()),
            b"shutdown",
        );
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_timeout(std::time::Duration::from_millis(250));
        }
    }
}

impl Drop for QuicServerHandle {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.endpoint
            .close(VarInt::from_u32(QuicAppCode::CloseNormal.as_u32()), b"drop");
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_background();
        }
    }
}

async fn handle_native_quic_connection(
    conn: Connection,
    registry: Arc<SessionRegistry>,
    executor: Arc<dyn RealtimeTurnExecutor>,
    staleness_ms: u64,
    expected_api_key: Option<String>,
) -> CoreResult<()> {
    let (mut ctrl_send, mut ctrl_recv) = conn
        .accept_bi()
        .await
        .map_err(|e| CoreError::IoError(format!("QUIC control stream accept failed: {e}")))?;
    let _ = ctrl_send.set_priority(10); // Highest priority for Control Stream 0

    let first_frame = read_quic_wire_frame(&mut ctrl_recv).await?;
    if let Some(ref expected) = expected_api_key {
        let parsed: Value = serde_json::from_slice(&first_frame.payload).unwrap_or(Value::Null);
        let provided = parsed
            .get("api_key")
            .or_else(|| parsed.get("bearer"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if provided != expected.as_str() {
            conn.close(
                VarInt::from_u32(QuicAppCode::CloseAuthFailed.as_u32()),
                b"unauthorized",
            );
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "quic-native",
                "invalid api_key",
            ));
        }
    }

    let (actor, resume_token) = match registry.create_session(
        IsolationDomainId::authorized_public(),
        RealtimeTransportKind::QuicNative,
        executor.model_modalities(),
        DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
        staleness_ms,
        VisualRetentionPolicy::default(),
    ) {
        Ok(v) => v,
        Err(e) => {
            conn.close(
                VarInt::from_u32(QuicAppCode::CloseCapacity.as_u32()),
                b"capacity",
            );
            return Err(e);
        }
    };

    let peer_max_dgram = conn.max_datagram_size();
    let effective_dgram_payload = peer_max_dgram.map_or(DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES, |m| {
        m.saturating_sub(WIRE_HEADER_LEN)
            .min(DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES)
    });

    let active_sid = actor
        .lock()
        .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?
        .config
        .rt_session_id
        .clone();

    let ready_res: CoreResult<()> = async {
        let ready = {
            let mut guard = actor
                .lock()
                .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
            guard.mark_ready(&resume_token, effective_dgram_payload)?
        };
        write_quic_wire_frame(&mut ctrl_send, &ready).await
    }
    .await;
    if let Err(err) = ready_res {
        executor.on_session_closed(&active_sid);
        registry.close_session(&active_sid);
        return Err(err);
    }

    // Spawn Channel 3: RFC 9221 Unreliable Audio Datagram loop (zero HoL blocking!)
    let conn_dgram = conn.clone();
    let actor_dgram = Arc::clone(&actor);
    let dgram_task = tokio::spawn(async move {
        let max_dgram = conn_dgram.max_datagram_size();
        while let Ok(dgram) = conn_dgram.read_datagram().await {
            match WireFrame::decode_datagram(&dgram, max_dgram) {
                Ok(frame) => {
                    let allowed = actor_dgram
                        .lock()
                        .is_ok_and(|g| g.check_modality_allowed(frame.header.kind).is_ok());
                    if allowed || frame.header.kind == FrameKind::Ping {
                        let ack_kind = if frame.header.kind == FrameKind::Ping {
                            FrameKind::Pong
                        } else {
                            FrameKind::AudioOutputChunk
                        };
                        if let Ok(reply) = WireFrame::new(
                            ack_kind,
                            frame.header.flags,
                            frame.header.track_id,
                            frame.header.codec_id,
                            frame.header.seq,
                            now_us(),
                            frame.payload,
                        ) && let Ok(raw) = reply.encode_datagram(max_dgram)
                        {
                            let _ = conn_dgram.send_datagram(Bytes::from(raw));
                        }
                    } else if let Ok(err_f) = WireFrame::text(
                        FrameKind::ErrorFrame,
                        FLAG_URGENT_CTRL,
                        TRACK_CONTROL,
                        frame.header.seq,
                        now_us(),
                        json!({"code": 74, "message": "E_RT_UNSUPPORTED_MODALITY"}).to_string(),
                    ) && let Ok(raw) = err_f.encode_datagram(max_dgram)
                    {
                        let _ = conn_dgram.send_datagram(Bytes::from(raw));
                    }
                }
                Err(e) => {
                    let code = e.realtime_code().map_or(73, RealtimeErrorCode::exit_code);
                    if let Ok(err_f) = WireFrame::text(
                        FrameKind::ErrorFrame,
                        FLAG_URGENT_CTRL,
                        TRACK_CONTROL,
                        0,
                        now_us(),
                        json!({"code": code, "message": e.to_string()}).to_string(),
                    ) && let Ok(raw) = err_f.encode_datagram(max_dgram)
                    {
                        let _ = conn_dgram.send_datagram(Bytes::from(raw));
                    }
                }
            }
        }
    });

    // Spawn Channel 4: Per-Frame Client Uni Video Stream acceptor with STOP_CODE_STALE_FRAME (0x1001)
    let conn_uni = conn.clone();
    let actor_uni = Arc::clone(&actor);
    let exec_uni = Arc::clone(&executor);
    let sid_uni = active_sid.clone();
    let uni_task = tokio::spawn(async move {
        while let Ok(mut recv) = conn_uni.accept_uni().await {
            let act = Arc::clone(&actor_uni);
            let exec = Arc::clone(&exec_uni);
            let sid = sid_uni.clone();
            tokio::spawn(async move {
                let mut hdr_bytes = [0_u8; WIRE_HEADER_LEN];
                if recv.read_exact(&mut hdr_bytes).await.is_err() {
                    return;
                }
                let Ok(hdr) = FrameHeader::decode(&hdr_bytes) else {
                    let _ = recv.stop(VarInt::from_u32(QuicAppCode::CloseProtocolErr.as_u32()));
                    return;
                };
                let age_us = now_us().saturating_sub(hdr.pts_us);
                if age_us > staleness_ms.saturating_mul(1_000) {
                    // Immediately signal STOP_SENDING(0x1001) to discard stale video frame in flight!
                    let _ = recv.stop(VarInt::from_u32(QuicAppCode::StopStaleFrame.as_u32()));
                    return;
                }
                let mut payload = vec![0_u8; hdr.payload_len as usize];
                if !payload.is_empty() && recv.read_exact(&mut payload).await.is_err() {
                    return;
                }
                if let Ok(wf) = WireFrame::new(
                    hdr.kind,
                    hdr.flags,
                    hdr.track_id,
                    hdr.codec_id,
                    hdr.seq,
                    hdr.pts_us,
                    payload,
                ) {
                    let payload_copy = wf.payload.clone();
                    let ok = act
                        .lock()
                        .ok()
                        .is_some_and(|mut guard| guard.ingest_video_frame(wf, now_us()).is_ok());
                    if ok {
                        let _ = exec.on_video_frame_ingested(&sid, &payload_copy);
                    }
                }
            });
        }
    });

    // Channel 1 + Channel 2: Process Control Stream 0 frames & stream responses
    let ctrl_send = Arc::new(tokio::sync::Mutex::new(ctrl_send));
    let tick_worker = QuicStateTickWorker::spawn(Arc::clone(&executor), Arc::clone(&ctrl_send));
    let mut actor_cur = actor;
    let mut sid_cur = active_sid;
    let mut pending_text = String::new();

    let loop_res: CoreResult<()> = async {
        if !process_quic_control_frame(
            first_frame,
            RealtimeTransportKind::QuicNative,
            &registry,
            &executor,
            &ctrl_send,
            &mut actor_cur,
            &mut sid_cur,
            &mut pending_text,
            &tick_worker,
        )
        .await?
        {
            loop {
                let frame = match read_quic_wire_frame(&mut ctrl_recv).await {
                    Ok(f) => f,
                    Err(_) => break,
                };
                if process_quic_control_frame(
                    frame,
                    RealtimeTransportKind::QuicNative,
                    &registry,
                    &executor,
                    &ctrl_send,
                    &mut actor_cur,
                    &mut sid_cur,
                    &mut pending_text,
                    &tick_worker,
                )
                .await?
                {
                    break;
                }
            }
        }
        Ok(())
    }
    .await;

    tick_worker.abort();
    dgram_task.abort();
    uni_task.abort();
    if let Ok(guard) = actor_cur.lock() {
        guard.cancel.cancel(1);
    }
    executor.on_session_closed(&sid_cur);
    registry.close_session(&sid_cur);
    loop_res
}

async fn handle_webtransport_connection(
    conn: Connection,
    registry: Arc<SessionRegistry>,
    executor: Arc<dyn RealtimeTurnExecutor>,
    staleness_ms: u64,
    expected_api_key: Option<String>,
) -> CoreResult<()> {
    let verifier_fn = expected_api_key.as_ref().map(|k| {
        let key_owned = k.clone();
        move |cand: &str| cand == key_owned.as_str()
    });
    let verifier_ref: Option<&(dyn Fn(&str) -> bool + Send + Sync)> = verifier_fn
        .as_ref()
        .map(|f| f as &(dyn Fn(&str) -> bool + Send + Sync));

    let wt_session = Arc::new(
        accept_webtransport_session(&conn, registry.max_sessions() as u64, verifier_ref).await?,
    );

    let (actor, resume_token) = registry.create_session(
        IsolationDomainId::authorized_public(),
        RealtimeTransportKind::WebTransportH3,
        executor.model_modalities(),
        DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
        staleness_ms,
        VisualRetentionPolicy::default(),
    )?;
    let sid_cur = {
        let mut guard = actor
            .lock()
            .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
        let _ = guard.mark_ready(&resume_token, DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES)?;
        guard.config.rt_session_id.clone()
    };

    // WebTransport H3 Quarter-Stream-ID Datagram loop
    let conn_dgram = conn.clone();
    let wt_dgram = Arc::clone(&wt_session);
    let dgram_task = tokio::spawn(async move {
        let max_dgram = conn_dgram.max_datagram_size();
        while let Ok(raw) = conn_dgram.read_datagram().await {
            if let Ok(inner) = wt_dgram.unwrap_datagram(&raw)
                && let Ok(frame) = WireFrame::decode_datagram(inner, max_dgram)
            {
                let ack_kind = if frame.header.kind == FrameKind::Ping {
                    FrameKind::Pong
                } else {
                    FrameKind::AudioOutputChunk
                };
                if let Ok(reply) = WireFrame::new(
                    ack_kind,
                    frame.header.flags,
                    frame.header.track_id,
                    frame.header.codec_id,
                    frame.header.seq,
                    now_us(),
                    frame.payload,
                ) && let Ok(enc) = reply.encode_datagram(max_dgram)
                {
                    let wrapped = wt_dgram.wrap_datagram(&enc);
                    let _ = conn_dgram.send_datagram(wrapped);
                }
            }
        }
    });

    // WebTransport Uni stream loop (skips client H3 Control Stream 0x00, handles WT Uni 0x54)
    let conn_uni = conn.clone();
    let actor_uni = Arc::clone(&actor);
    let exec_uni = Arc::clone(&executor);
    let sid_uni = sid_cur.clone();
    let uni_task = tokio::spawn(async move {
        while let Ok(mut recv) = conn_uni.accept_uni().await {
            let act = Arc::clone(&actor_uni);
            let exec = Arc::clone(&exec_uni);
            let sid = sid_uni.clone();
            tokio::spawn(async move {
                let Ok(stream_type) = read_varint_async(&mut recv).await else {
                    return;
                };
                if stream_type == H3_STREAM_TYPE_CONTROL {
                    // Client H3 SETTINGS stream; keep open.
                    let mut sink = [0_u8; 256];
                    let _ = recv.read(&mut sink).await;
                    return;
                }
                if stream_type != H3_STREAM_TYPE_WEBTRANSPORT_UNI {
                    return;
                }
                let Ok(_sess_id) = read_varint_async(&mut recv).await else {
                    return;
                };
                let mut hdr_bytes = [0_u8; WIRE_HEADER_LEN];
                if recv.read_exact(&mut hdr_bytes).await.is_err() {
                    return;
                }
                let Ok(hdr) = FrameHeader::decode(&hdr_bytes) else {
                    return;
                };
                if now_us().saturating_sub(hdr.pts_us) > staleness_ms.saturating_mul(1_000) {
                    let _ = recv.stop(VarInt::from_u32(QuicAppCode::StopStaleFrame.as_u32()));
                    return;
                }
                let mut payload = vec![0_u8; hdr.payload_len as usize];
                if !payload.is_empty() && recv.read_exact(&mut payload).await.is_err() {
                    return;
                }
                if let Ok(wf) = WireFrame::new(
                    hdr.kind,
                    hdr.flags,
                    hdr.track_id,
                    hdr.codec_id,
                    hdr.seq,
                    hdr.pts_us,
                    payload,
                ) {
                    let payload_copy = wf.payload.clone();
                    let ok = act
                        .lock()
                        .ok()
                        .is_some_and(|mut guard| guard.ingest_video_frame(wf, now_us()).is_ok());
                    if ok {
                        let _ = exec.on_video_frame_ingested(&sid, &payload_copy);
                    }
                }
            });
        }
    });

    // WebTransport BiDi Control Stream (0x41 + session_id + tv-rt/v1 frames)
    let mut actor_cur = actor;
    let mut sid_mut = sid_cur;
    let wt_res: CoreResult<()> = async {
        if let Ok((mut bi_send, mut bi_recv)) = conn.accept_bi().await {
            let _ = bi_send.set_priority(10);
            let stype = read_varint_async(&mut bi_recv).await?;
            let _wsid = read_varint_async(&mut bi_recv).await?;
            if stype == WT_BIDI_STREAM_TYPE {
                let ready = WireFrame::text(
                    FrameKind::SessionReady,
                    0,
                    TRACK_CONTROL,
                    1,
                    now_us(),
                    json!({
                        "rt_session_id": sid_mut,
                        "resume_token": resume_token,
                        "transport": "webtransport_h3",
                    })
                    .to_string(),
                )?;
                write_quic_wire_frame(&mut bi_send, &ready).await?;

                let bi_send = Arc::new(tokio::sync::Mutex::new(bi_send));
                let wt_tick_worker =
                    QuicStateTickWorker::spawn(Arc::clone(&executor), Arc::clone(&bi_send));
                let mut pending = String::new();
                while let Ok(frame) = read_quic_wire_frame(&mut bi_recv).await {
                    if process_quic_control_frame(
                        frame,
                        RealtimeTransportKind::WebTransportH3,
                        &registry,
                        &executor,
                        &bi_send,
                        &mut actor_cur,
                        &mut sid_mut,
                        &mut pending,
                        &wt_tick_worker,
                    )
                    .await?
                    {
                        break;
                    }
                }
                wt_tick_worker.abort();
            }
        }
        Ok(())
    }
    .await;

    dgram_task.abort();
    uni_task.abort();
    if let Ok(guard) = actor_cur.lock() {
        guard.cancel.cancel(1);
    }
    executor.on_session_closed(&sid_mut);
    registry.close_session(&sid_mut);
    wt_res
}

#[allow(clippy::too_many_arguments)]
async fn process_quic_control_frame(
    frame: WireFrame,
    transport: RealtimeTransportKind,
    registry: &Arc<SessionRegistry>,
    executor: &Arc<dyn RealtimeTurnExecutor>,
    send: &Arc<tokio::sync::Mutex<SendStream>>,
    actor: &mut Arc<Mutex<RealtimeSessionActor>>,
    active_sid: &mut String,
    pending_text: &mut String,
    tick_worker: &QuicStateTickWorker,
) -> CoreResult<bool> {
    match frame.header.kind {
        FrameKind::Ping => {
            let pong = WireFrame::new(
                FrameKind::Pong,
                FLAG_URGENT_CTRL,
                TRACK_CONTROL,
                CodecId::Utf8Json,
                frame.header.seq,
                now_us(),
                frame.payload,
            )?;
            let mut s = send.lock().await;
            write_quic_wire_frame(&mut s, &pong).await?;
            Ok(false)
        }
        FrameKind::SessionInit => {
            let update_res = {
                let mut guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                guard.apply_session_update(&frame.payload)
            };
            match update_res {
                Ok((_updated, params)) => {
                    if let Err(e) = executor.on_session_updated(active_sid, &params) {
                        send_quic_error(send, &e, frame.header.seq).await?;
                    }
                }
                Err(e) => {
                    send_quic_error(send, &e, frame.header.seq).await?;
                }
            }
            Ok(false)
        }
        FrameKind::SessionClose => {
            let ack = WireFrame::new(
                FrameKind::SessionClose,
                0,
                TRACK_CONTROL,
                CodecId::Utf8Json,
                frame.header.seq,
                now_us(),
                Vec::new(),
            )?;
            let mut s = send.lock().await;
            let _ = write_quic_wire_frame(&mut s, &ack).await;
            Ok(true)
        }
        FrameKind::SessionResume => {
            let body: Value = serde_json::from_slice(&frame.payload).unwrap_or(Value::Null);
            let req_id = body
                .get("rt_session_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let tok = body
                .get("resume_token")
                .and_then(Value::as_str)
                .unwrap_or("");
            let last_acked = body
                .get("last_acked_seq")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            match registry.resume_session(
                req_id,
                tok,
                IsolationDomainId::authorized_public(),
                transport,
                last_acked,
                true,
            ) {
                Ok((resumed, missed)) => {
                    let old_id = active_sid.clone();
                    *actor = resumed;
                    *active_sid = req_id.to_string();
                    if old_id != *active_sid {
                        executor.on_session_closed(&old_id);
                        registry.close_session(&old_id);
                    }
                    let mut s = send.lock().await;
                    for mf in missed {
                        write_quic_wire_frame(&mut s, &mf).await?;
                    }
                }
                Err(e) => {
                    send_quic_error(send, &e, frame.header.seq).await?;
                }
            }
            Ok(false)
        }
        FrameKind::ControlInterrupt => {
            let t_barge = Instant::now();
            tick_worker.cancel_pending();
            let body: Value = serde_json::from_slice(&frame.payload).unwrap_or(Value::Null);
            let audio_end_ms = body.get("audio_end_ms").and_then(Value::as_u64);
            let (res, turn_idx) = {
                let mut guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                (guard.trigger_interrupt(audio_end_ms), guard.turn_index)
            };
            executor.on_interrupt_cancel(active_sid);
            match res {
                Ok(pos) => {
                    if let Err(e) = executor.on_interrupt_truncate(active_sid, pos) {
                        send_quic_error(send, &e, frame.header.seq).await?;
                    } else {
                        registry.tap_event(TrajectoryRecord {
                            schema: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                            rt_session_id: active_sid.clone(),
                            isolation_domain: IsolationDomainId::authorized_public().raw(),
                            turn_index: turn_idx,
                            event_kind: "barge_in_truncated".to_string(),
                            ts_us: now_us(),
                            transport,
                            token_count: pos,
                            ttft_ms: None,
                            barge_in_latency_ms: Some(t_barge.elapsed().as_secs_f64() * 1000.0),
                            stale_frames_dropped: 0,
                            action_status: None,
                            summary_redacted: format!("truncate_to_pos={pos}"),
                            media_debug_b64: None,
                        });
                        let ack = WireFrame::text(
                            FrameKind::TextOutputDelta,
                            FLAG_END_OF_TURN,
                            TRACK_CONTROL,
                            frame.header.seq,
                            now_us(),
                            String::new(),
                        )?;
                        let mut s = send.lock().await;
                        write_quic_wire_frame(&mut s, &ack).await?;
                    }
                }
                Err(e) => {
                    send_quic_error(send, &e, frame.header.seq).await?;
                }
            }
            Ok(false)
        }
        FrameKind::ActionProposal => {
            let prop: ActionProposalPayload =
                serde_json::from_slice(&frame.payload).map_err(|e| {
                    CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "quic-action",
                        format!("invalid ActionProposal: {e}"),
                    )
                })?;
            let (_, fb) = {
                let mut guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                guard.evaluate_action_proposal(&prop, now_us())?
            };
            let mut s = send.lock().await;
            write_quic_wire_frame(&mut s, &fb).await?;
            Ok(false)
        }
        FrameKind::StateTick => {
            tick_worker.submit(active_sid.clone(), frame.header.seq, frame.payload);
            Ok(false)
        }
        FrameKind::TextInputDelta => {
            let text = frame.payload_as_str()?;
            let mut turn_override: Option<Value> = None;
            if text.starts_with('{') && text.contains("\"op\":\"response.create\"") {
                if let Ok(v) = serde_json::from_str::<Value>(text) {
                    turn_override = Some(v);
                }
            } else if !text.is_empty() {
                pending_text.push_str(text);
            }
            if (frame.header.flags & FLAG_END_OF_TURN) != 0 {
                let prompt = std::mem::take(pending_text);
                let actor_cl = Arc::clone(actor);
                let exec_cl = Arc::clone(executor);
                let send_cl = Arc::clone(send);
                let reg_cl = Arc::clone(registry);
                let sid_cl = active_sid.clone();
                let (cancel_tok, turn_idx, base_params) = {
                    let mut guard = actor_cl
                        .lock()
                        .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                    guard.turn_index = guard.turn_index.saturating_add(1);
                    let start = guard.active_context_tokens;
                    guard.playback_cursor.reset_for_turn(start);
                    (
                        guard.cancel.clone(),
                        guard.turn_index,
                        guard.turn_params.clone(),
                    )
                };
                let effective_params = match turn_override {
                    Some(ref ov) => match base_params.with_json_overrides(ov) {
                        Ok(p) => p,
                        Err(e) => {
                            send_quic_error(send, &e, frame.header.seq).await?;
                            return Ok(false);
                        }
                    },
                    None => base_params,
                };
                // Run synchronous model executor on blocking pool, forwarding deltas on async stream.
                let (tx, mut rx) = tokio::sync::mpsc::channel::<WireFrame>(64);
                tokio::task::spawn_blocking(move || {
                    let t_turn = Instant::now();
                    let mut ttft_ms: Option<f64> = None;
                    let mut emitted_count = 0_usize;
                    let mut char_end = 0_usize;
                    let mut audio_ms = 0_u64;
                    let is_cancelled = || cancel_tok.is_cancelled();
                    let turn_res = exec_cl.stream_text_turn_with_params(
                        &sid_cl,
                        IsolationDomainId::authorized_public(),
                        &prompt,
                        &effective_params,
                        &is_cancelled,
                        &mut |delta, ms| {
                            if cancel_tok.is_cancelled() {
                                return Err(CoreError::Cancelled("cancelled"));
                            }
                            if ttft_ms.is_none() {
                                ttft_ms = Some(t_turn.elapsed().as_secs_f64() * 1000.0);
                            }
                            emitted_count = emitted_count.saturating_add(1);
                            char_end += delta.chars().count();
                            audio_ms = audio_ms.max(ms);
                            if let Ok(mut guard) = actor_cl.lock()
                                && let Ok(wf) = guard.emit_text_delta(
                                    delta,
                                    audio_ms,
                                    char_end,
                                    false,
                                    now_us(),
                                )
                            {
                                let _ = tx.blocking_send(wf);
                            }
                            Ok(())
                        },
                    );
                    if turn_res.is_ok() {
                        reg_cl.tap_event(TrajectoryRecord {
                            schema: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                            rt_session_id: sid_cl.clone(),
                            isolation_domain: IsolationDomainId::authorized_public().raw(),
                            turn_index: turn_idx,
                            event_kind: "assistant_turn".to_string(),
                            ts_us: now_us(),
                            transport,
                            token_count: emitted_count,
                            ttft_ms,
                            barge_in_latency_ms: None,
                            stale_frames_dropped: 0,
                            action_status: None,
                            summary_redacted: prompt.chars().take(128).collect(),
                            media_debug_b64: None,
                        });
                    }
                    if !cancel_tok.is_cancelled()
                        && let Ok(mut guard) = actor_cl.lock()
                        && let Ok(done) =
                            guard.emit_text_delta("", audio_ms, char_end, true, now_us())
                    {
                        let _ = tx.blocking_send(done);
                    }
                });
                tokio::spawn(async move {
                    while let Some(wf) = rx.recv().await {
                        let mut s = send_cl.lock().await;
                        if write_quic_wire_frame(&mut s, &wf).await.is_err() {
                            break;
                        }
                    }
                });
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

async fn send_quic_error(
    send: &Arc<tokio::sync::Mutex<SendStream>>,
    err: &CoreError,
    seq: u32,
) -> CoreResult<()> {
    let code = err.realtime_code().map_or(73, RealtimeErrorCode::exit_code);
    let wf = WireFrame::text(
        FrameKind::ErrorFrame,
        FLAG_URGENT_CTRL,
        TRACK_CONTROL,
        seq,
        now_us(),
        json!({"code": code, "message": err.to_string()}).to_string(),
    )?;
    let mut s = send.lock().await;
    write_quic_wire_frame(&mut s, &wf).await
}

pub(crate) async fn read_quic_wire_frame(recv: &mut RecvStream) -> CoreResult<WireFrame> {
    let mut hdr_bytes = [0_u8; WIRE_HEADER_LEN];
    recv.read_exact(&mut hdr_bytes)
        .await
        .map_err(|e| CoreError::IoError(format!("QUIC stream header read failed: {e}")))?;
    let hdr = FrameHeader::decode(&hdr_bytes)?;
    let mut payload = vec![0_u8; hdr.payload_len as usize];
    if !payload.is_empty() {
        recv.read_exact(&mut payload)
            .await
            .map_err(|e| CoreError::IoError(format!("QUIC stream payload read failed: {e}")))?;
    }
    WireFrame::new(
        hdr.kind,
        hdr.flags,
        hdr.track_id,
        hdr.codec_id,
        hdr.seq,
        hdr.pts_us,
        payload,
    )
}

pub(crate) async fn write_quic_wire_frame(
    send: &mut SendStream,
    frame: &WireFrame,
) -> CoreResult<()> {
    let raw = frame.encode()?;
    send.write_all(&raw)
        .await
        .map_err(|e| CoreError::IoError(format!("QUIC stream write failed: {e}")))?;
    Ok(())
}

pub(crate) fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}
