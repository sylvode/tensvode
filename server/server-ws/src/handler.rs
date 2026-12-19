//! Full-duplex WebSocket (`/v1/realtime`) and Binary TCP (`tv-tcp/v1`) session dispatch loop.
//!
//! Uses a synchronized outbound writer handle + concurrent per-turn generation worker so
//! incoming `ControlInterrupt` / `conversation.item.truncate` / `Ping` frames immediately cancel
//! active streaming decode without waiting for the current response to finish!

use std::io::{Cursor, Read};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_server_core::{
    DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES, DEFAULT_MAX_FRAME_STALENESS_MS,
    DEFAULT_REALTIME_MAX_CONTEXT_TOKENS, RealtimeTransportKind, VisualRetentionPolicy,
};
use tensvode_server_stream::{
    ActionProposalPayload, CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind,
    PRX_TRAJECTORY_SCHEMA_V1, RealtimeSessionActor, RealtimeTurnParams, SessionRegistry,
    TRACK_CONTROL, TrajectoryRecord, WireFrame, openai_event_to_wire_frame,
    parse_openai_client_json, wire_frame_to_openai_json,
};

use crate::binary_tcp::{read_wire_frame, write_wire_frame};
use crate::rfc6455::{
    MAX_WS_MESSAGE_BYTES, WsMessage, WsOpcode, read_ws_message, write_ws_close, write_ws_frame,
};

pub use tensvode_server_stream::RealtimeTurnExecutor;

/// Wire encoding mode of an active TCP realtime connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConnectionWireMode {
    WebSocketJson,
    WebSocketBinary,
    RawBinaryTcp,
}

struct SharedWriter {
    stream: Mutex<TcpStream>,
    mode: Mutex<ConnectionWireMode>,
    rt_session_id: Mutex<String>,
}

impl SharedWriter {
    fn new(stream: TcpStream, initial_mode: ConnectionWireMode) -> Self {
        Self {
            stream: Mutex::new(stream),
            mode: Mutex::new(initial_mode),
            rt_session_id: Mutex::new(String::new()),
        }
    }

    fn set_mode(&self, mode: ConnectionWireMode) {
        if let Ok(mut g) = self.mode.lock() {
            *g = mode;
        }
    }

    fn is_ws_json_mode(&self) -> bool {
        self.mode
            .lock()
            .is_ok_and(|g| *g == ConnectionWireMode::WebSocketJson)
    }

    fn set_session_id(&self, id: &str) {
        if let Ok(mut g) = self.rt_session_id.lock() {
            *g = id.to_string();
        }
    }

    fn send_wire_frame(&self, frame: &WireFrame) -> CoreResult<()> {
        let mode = self
            .mode
            .lock()
            .map_or(ConnectionWireMode::WebSocketBinary, |g| *g);
        let sid = self
            .rt_session_id
            .lock()
            .map_or_else(|_| String::new(), |g| g.clone());
        let mut s = self
            .stream
            .lock()
            .map_err(|_| CoreError::IoError("writer mutex poisoned".to_string()))?;
        match mode {
            ConnectionWireMode::RawBinaryTcp => write_wire_frame(&mut *s, frame),
            ConnectionWireMode::WebSocketBinary => {
                let raw = frame.encode()?;
                write_ws_frame(&mut *s, WsOpcode::Binary, &raw, true, None)
            }
            ConnectionWireMode::WebSocketJson => {
                let text = wire_frame_to_openai_json(frame, &sid)?;
                write_ws_frame(&mut *s, WsOpcode::Text, text.as_bytes(), true, None)
            }
        }
    }

    fn send_ws_pong(&self, payload: &[u8]) -> CoreResult<()> {
        let mut s = self
            .stream
            .lock()
            .map_err(|_| CoreError::IoError("writer mutex poisoned".to_string()))?;
        write_ws_frame(&mut *s, WsOpcode::Pong, payload, true, None)
    }

    fn send_ws_close(&self, code: u16, reason: &str) {
        if let Ok(mut s) = self.stream.lock() {
            let _ = write_ws_close(&mut *s, code, reason, None);
            let _ = s.shutdown(std::net::Shutdown::Write);
        }
    }
}

/// Serves an already-upgraded RFC 6455 WebSocket connection on `/v1/realtime`.
pub fn serve_ws_connection(
    stream: TcpStream,
    isolation_domain: IsolationDomainId,
    registry: Arc<SessionRegistry>,
    executor: Arc<dyn RealtimeTurnExecutor>,
    prefer_binary: bool,
) -> CoreResult<()> {
    serve_ws_connection_with_prefetched(
        stream,
        &[],
        isolation_domain,
        registry,
        executor,
        prefer_binary,
    )
}

/// Serves an already-upgraded RFC 6455 WebSocket connection on `/v1/realtime`, prepending any
/// `prefetched` client bytes that were already read into an HTTP upgrade `BufReader` (preventing
/// coalesced/pipelined client frames from ever being lost across the HTTP 101 boundary).
pub fn serve_ws_connection_with_prefetched(
    stream: TcpStream,
    prefetched: &[u8],
    isolation_domain: IsolationDomainId,
    registry: Arc<SessionRegistry>,
    executor: Arc<dyn RealtimeTurnExecutor>,
    prefer_binary: bool,
) -> CoreResult<()> {
    let write_clone = stream
        .try_clone()
        .map_err(|e| CoreError::IoError(format!("TcpStream clone failed: {e}")))?;
    let mut reader = Cursor::new(prefetched.to_vec()).chain(stream);
    let initial_mode = if prefer_binary {
        ConnectionWireMode::WebSocketBinary
    } else {
        ConnectionWireMode::WebSocketJson
    };
    let writer = Arc::new(SharedWriter::new(write_clone, initial_mode));

    let (mut actor, resume_token) = match registry.create_session(
        isolation_domain,
        RealtimeTransportKind::TcpWebSocket,
        executor.model_modalities(),
        DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
        DEFAULT_MAX_FRAME_STALENESS_MS,
        VisualRetentionPolicy::default(),
    ) {
        Ok(pair) => pair,
        Err(err) => {
            let _ = send_error_frame(&writer, &err, 0);
            writer.send_ws_close(1013, "session capacity exceeded");
            return Err(err);
        }
    };
    let mut active_session_id = actor
        .lock()
        .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?
        .config
        .rt_session_id
        .clone();
    let mut decode_worker: Option<thread::JoinHandle<()>> = None;

    let session_result: CoreResult<()> = (|| {
        {
            let mut guard = actor
                .lock()
                .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
            let ready = guard.mark_ready(&resume_token, DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES)?;
            writer.set_session_id(&active_session_id);
            writer.send_wire_frame(&ready)?;
        }

        let mut in_seq = 0_u32;
        let mut pending_text = String::new();

        loop {
            let msg = match read_ws_message(&mut reader, true, MAX_WS_MESSAGE_BYTES) {
                Ok(m) => m,
                Err(err) => {
                    if err.realtime_code().is_some() {
                        let _ = send_error_frame(&writer, &err, in_seq);
                        writer.send_ws_close(1002, "protocol error");
                        // Drain any remaining bytes from peer so TCP FIN (not RST) delivers ErrorFrame.
                        let (_, raw_stream) = reader.get_mut();
                        let _ =
                            raw_stream.set_read_timeout(Some(std::time::Duration::from_millis(20)));
                        let mut sink = [0_u8; 512];
                        let _ = Read::read(raw_stream, &mut sink);
                    }
                    break;
                }
            };

            let frame = match msg {
                WsMessage::Ping(payload) => {
                    let _ = writer.send_ws_pong(&payload);
                    continue;
                }
                WsMessage::Pong(_) => continue,
                WsMessage::Close { .. } => {
                    writer.send_ws_close(1000, "closed");
                    break;
                }
                WsMessage::Binary(raw) => {
                    writer.set_mode(ConnectionWireMode::WebSocketBinary);
                    match WireFrame::decode_exact(&raw) {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = send_error_frame(&writer, &e, in_seq);
                            writer.send_ws_close(1002, "tv-rt/v1 protocol error");
                            break;
                        }
                    }
                }
                WsMessage::Text(json_str) => {
                    writer.set_mode(ConnectionWireMode::WebSocketJson);
                    in_seq = in_seq.wrapping_add(1);
                    match parse_openai_client_json(&json_str)
                        .and_then(|ev| openai_event_to_wire_frame(&ev, in_seq, now_us()))
                    {
                        Ok(f) => f,
                        Err(e) => {
                            let _ = send_error_frame(&writer, &e, in_seq);
                            continue;
                        }
                    }
                }
            };

            if handle_inbound_wire_frame(
                frame,
                isolation_domain,
                RealtimeTransportKind::TcpWebSocket,
                &registry,
                &executor,
                &writer,
                &mut actor,
                &mut active_session_id,
                &mut pending_text,
                &mut decode_worker,
            )? {
                break;
            }
        }
        Ok(())
    })();

    if let Ok(guard) = actor.lock() {
        guard.cancel.cancel(1);
    }
    if let Some(h) = decode_worker.take() {
        let _ = h.join();
    }
    executor.on_session_closed(&active_session_id);
    registry.close_session(&active_session_id);
    session_result
}

/// Serves a raw binary TCP (`tv-tcp/v1`) connection detected via `b"TV"` magic peek.
/// When `api_key_verifier` is provided, the first frame (`SessionInit` or `SessionResume`) MUST
/// present a valid `api_key` / `bearer` token or `resume_token` before inference proceeds.
pub fn serve_binary_tcp_connection(
    mut stream: TcpStream,
    isolation_domain: IsolationDomainId,
    registry: Arc<SessionRegistry>,
    executor: Arc<dyn RealtimeTurnExecutor>,
    api_key_verifier: Option<&dyn Fn(&str) -> bool>,
) -> CoreResult<()> {
    let write_clone = stream
        .try_clone()
        .map_err(|e| CoreError::IoError(format!("TcpStream clone failed: {e}")))?;
    let writer = Arc::new(SharedWriter::new(
        write_clone,
        ConnectionWireMode::RawBinaryTcp,
    ));

    let first_frame = match read_wire_frame(&mut stream) {
        Ok(f) => f,
        Err(e) => {
            let _ = send_error_frame(&writer, &e, 0);
            return Err(e);
        }
    };

    // Enforce API key verification if configured (e.g. `--access lan` / `--api-key`).
    if let Some(verify) = api_key_verifier {
        let parsed: Value = serde_json::from_slice(&first_frame.payload).unwrap_or(Value::Null);
        let provided = parsed
            .get("api_key")
            .or_else(|| parsed.get("bearer"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !verify(provided) {
            let err = CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "tv-tcp/v1",
                "unauthorized binary TCP session: invalid or missing api_key",
            );
            let _ = send_error_frame(&writer, &err, first_frame.header.seq);
            return Err(err);
        }
    }

    let (mut actor, resume_token) = match registry.create_session(
        isolation_domain,
        RealtimeTransportKind::TcpBinary,
        executor.model_modalities(),
        DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
        DEFAULT_MAX_FRAME_STALENESS_MS,
        VisualRetentionPolicy::default(),
    ) {
        Ok(pair) => pair,
        Err(err) => {
            let _ = send_error_frame(&writer, &err, first_frame.header.seq);
            return Err(err);
        }
    };
    let mut active_session_id = actor
        .lock()
        .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?
        .config
        .rt_session_id
        .clone();
    let mut decode_worker: Option<thread::JoinHandle<()>> = None;

    let session_result: CoreResult<()> = (|| {
        {
            let mut guard = actor
                .lock()
                .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
            let ready = guard.mark_ready(&resume_token, DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES)?;
            writer.set_session_id(&active_session_id);
            writer.send_wire_frame(&ready)?;
        }

        let mut pending_text = String::new();

        if !handle_inbound_wire_frame(
            first_frame,
            isolation_domain,
            RealtimeTransportKind::TcpBinary,
            &registry,
            &executor,
            &writer,
            &mut actor,
            &mut active_session_id,
            &mut pending_text,
            &mut decode_worker,
        )? {
            loop {
                let frame = match read_wire_frame(&mut stream) {
                    Ok(f) => f,
                    Err(e) => {
                        if e.realtime_code().is_some() {
                            let _ = send_error_frame(&writer, &e, 0);
                        }
                        break;
                    }
                };
                if handle_inbound_wire_frame(
                    frame,
                    isolation_domain,
                    RealtimeTransportKind::TcpBinary,
                    &registry,
                    &executor,
                    &writer,
                    &mut actor,
                    &mut active_session_id,
                    &mut pending_text,
                    &mut decode_worker,
                )? {
                    break;
                }
            }
        }
        Ok(())
    })();

    if let Ok(guard) = actor.lock() {
        guard.cancel.cancel(1);
    }
    if let Some(h) = decode_worker.take() {
        let _ = h.join();
    }
    executor.on_session_closed(&active_session_id);
    registry.close_session(&active_session_id);
    session_result
}

#[allow(clippy::too_many_arguments)]
fn handle_inbound_wire_frame(
    frame: WireFrame,
    isolation_domain: IsolationDomainId,
    transport: RealtimeTransportKind,
    registry: &Arc<SessionRegistry>,
    executor: &Arc<dyn RealtimeTurnExecutor>,
    writer: &Arc<SharedWriter>,
    actor: &mut Arc<Mutex<RealtimeSessionActor>>,
    active_session_id: &mut String,
    pending_text: &mut String,
    decode_worker: &mut Option<thread::JoinHandle<()>>,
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
            writer.send_wire_frame(&pong)?;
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
                Ok((updated, params)) => {
                    if let Err(e) = executor.on_session_updated(active_session_id, &params) {
                        send_error_frame(writer, &e, frame.header.seq)?;
                    } else if updated && writer.is_ws_json_mode() {
                        let ack = {
                            let mut guard = actor.lock().map_err(|_| {
                                CoreError::IoError("actor lock poisoned".to_string())
                            })?;
                            guard.emit_session_updated(now_us())?
                        };
                        writer.send_wire_frame(&ack)?;
                    }
                }
                Err(e) => {
                    send_error_frame(writer, &e, frame.header.seq)?;
                }
            }
            Ok(false)
        }
        FrameKind::SessionClose => {
            let close_ack = WireFrame::new(
                FrameKind::SessionClose,
                0,
                TRACK_CONTROL,
                CodecId::Utf8Json,
                frame.header.seq,
                now_us(),
                Vec::new(),
            )?;
            let _ = writer.send_wire_frame(&close_ack);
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
                isolation_domain,
                transport,
                last_acked,
                true,
            ) {
                Ok((resumed_actor, missed_frames)) => {
                    let old_id = active_session_id.clone();
                    *actor = resumed_actor;
                    *active_session_id = req_id.to_string();
                    writer.set_session_id(active_session_id);
                    if old_id != *active_session_id {
                        executor.on_session_closed(&old_id);
                        registry.close_session(&old_id);
                    }
                    for mf in missed_frames {
                        writer.send_wire_frame(&mf)?;
                    }
                }
                Err(e) => {
                    send_error_frame(writer, &e, frame.header.seq)?;
                }
            }
            Ok(false)
        }
        FrameKind::ControlInterrupt => {
            let t_barge = Instant::now();
            let body: Value = serde_json::from_slice(&frame.payload).unwrap_or(Value::Null);
            let audio_end_ms = body.get("audio_end_ms").and_then(Value::as_u64);
            let (target_pos, turn_idx) = {
                let mut guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                (guard.trigger_interrupt(audio_end_ms), guard.turn_index)
            };
            executor.on_interrupt_cancel(active_session_id);
            if let Some(h) = decode_worker.take() {
                let _ = h.join();
            }
            match target_pos {
                Ok(pos) => {
                    if let Err(e) = executor.on_interrupt_truncate(active_session_id, pos) {
                        send_error_frame(writer, &e, frame.header.seq)?;
                    } else {
                        let barge_ms = t_barge.elapsed().as_secs_f64() * 1000.0;
                        registry.tap_event(TrajectoryRecord {
                            schema: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                            rt_session_id: active_session_id.clone(),
                            isolation_domain: isolation_domain.raw(),
                            turn_index: turn_idx,
                            event_kind: "barge_in_truncated".to_string(),
                            ts_us: now_us(),
                            transport,
                            token_count: pos,
                            ttft_ms: None,
                            barge_in_latency_ms: Some(barge_ms),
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
                        writer.send_wire_frame(&ack)?;
                    }
                }
                Err(e) => {
                    send_error_frame(writer, &e, frame.header.seq)?;
                }
            }
            Ok(false)
        }
        FrameKind::AudioInputChunk => {
            let check = {
                let guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                guard.check_modality_allowed(FrameKind::AudioInputChunk)
            };
            if let Err(e) = check {
                send_error_frame(writer, &e, frame.header.seq)?;
            }
            Ok(false)
        }
        FrameKind::VideoFrameChunk => {
            let res = {
                let mut guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                guard.ingest_video_frame(frame.clone(), now_us())
            };
            match res {
                Ok(()) => {
                    if let Err(e) =
                        executor.on_video_frame_ingested(active_session_id, &frame.payload)
                    {
                        send_error_frame(writer, &e, frame.header.seq)?;
                    }
                }
                Err(e) => {
                    send_error_frame(writer, &e, frame.header.seq)?;
                }
            }
            Ok(false)
        }
        FrameKind::ActionProposal => {
            let proposal: ActionProposalPayload = match serde_json::from_slice(&frame.payload) {
                Ok(p) => p,
                Err(e) => {
                    let err = CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "ActionProposal",
                        format!("invalid ActionProposal JSON: {e}"),
                    );
                    send_error_frame(writer, &err, frame.header.seq)?;
                    return Ok(false);
                }
            };
            let (_, fb_frame) = {
                let mut guard = actor
                    .lock()
                    .map_err(|_| CoreError::IoError("actor lock poisoned".to_string()))?;
                guard.evaluate_action_proposal(&proposal, now_us())?
            };
            writer.send_wire_frame(&fb_frame)?;
            Ok(false)
        }
        FrameKind::StateTick => {
            match executor.on_state_tick(active_session_id, &frame.payload) {
                Ok(outcome) => {
                    let pj_frame = WireFrame::text(
                        FrameKind::JevPreJudge,
                        0,
                        TRACK_CONTROL,
                        frame.header.seq,
                        now_us(),
                        outcome.prejudge_json,
                    )?;
                    writer.send_wire_frame(&pj_frame)?;
                    if let Some(action_json) = outcome.action_line_json {
                        let act_frame = WireFrame::text(
                            FrameKind::ActionStreamLine,
                            0,
                            tensvode_server_stream::TRACK_TEXT_OUT,
                            frame.header.seq,
                            now_us(),
                            action_json,
                        )?;
                        writer.send_wire_frame(&act_frame)?;
                    }
                }
                Err(e) => {
                    send_error_frame(writer, &e, frame.header.seq)?;
                }
            }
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
                if let Some(h) = decode_worker.take() {
                    let _ = h.join();
                }
                let prompt = std::mem::take(pending_text);
                let actor_cl = Arc::clone(actor);
                let exec_cl = Arc::clone(executor);
                let writer_cl = Arc::clone(writer);
                let reg_cl = Arc::clone(registry);
                let sid_cl = active_session_id.clone();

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
                let effective_params: RealtimeTurnParams = match turn_override {
                    Some(ref ov) => match base_params.with_json_overrides(ov) {
                        Ok(p) => p,
                        Err(e) => {
                            send_error_frame(writer, &e, frame.header.seq)?;
                            return Ok(false);
                        }
                    },
                    None => base_params,
                };

                let handle = thread::spawn(move || {
                    let t_turn = Instant::now();
                    let mut ttft_ms: Option<f64> = None;
                    let mut emitted_count = 0_usize;
                    let mut char_end = 0_usize;
                    let mut audio_ms = 0_u64;
                    let is_cancelled = || cancel_tok.is_cancelled();
                    let res = exec_cl.stream_text_turn_with_params(
                        &sid_cl,
                        isolation_domain,
                        &prompt,
                        &effective_params,
                        &is_cancelled,
                        &mut |delta, step_audio_ms| {
                            if cancel_tok.is_cancelled() {
                                return Err(CoreError::Cancelled("barge-in cancelled"));
                            }
                            if ttft_ms.is_none() {
                                ttft_ms = Some(t_turn.elapsed().as_secs_f64() * 1000.0);
                            }
                            emitted_count = emitted_count.saturating_add(1);
                            char_end += delta.chars().count();
                            audio_ms = audio_ms.max(step_audio_ms);
                            let out_frame = {
                                let mut guard = actor_cl.lock().map_err(|_| {
                                    CoreError::IoError("actor lock poisoned".to_string())
                                })?;
                                guard.emit_text_delta(delta, audio_ms, char_end, false, now_us())?
                            };
                            writer_cl.send_wire_frame(&out_frame)
                        },
                    );
                    match res {
                        Ok(()) => {
                            reg_cl.tap_event(TrajectoryRecord {
                                schema: PRX_TRAJECTORY_SCHEMA_V1.to_string(),
                                rt_session_id: sid_cl.clone(),
                                isolation_domain: isolation_domain.raw(),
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
                            if !cancel_tok.is_cancelled()
                                && let Ok(mut guard) = actor_cl.lock()
                                && let Ok(done) =
                                    guard.emit_text_delta("", audio_ms, char_end, true, now_us())
                            {
                                let _ = writer_cl.send_wire_frame(&done);
                            }
                        }
                        Err(CoreError::Cancelled(_)) => {}
                        Err(e) => {
                            let _ = send_error_frame(&writer_cl, &e, 0);
                        }
                    }
                });
                *decode_worker = Some(handle);
            }
            Ok(false)
        }
        _ => Ok(false),
    }
}

fn send_error_frame(writer: &SharedWriter, err: &CoreError, seq: u32) -> CoreResult<()> {
    let code = err.realtime_code().map_or(73, RealtimeErrorCode::exit_code);
    let body = json!({
        "code": code,
        "message": err.to_string(),
    })
    .to_string();
    let frame = WireFrame::text(
        FrameKind::ErrorFrame,
        FLAG_URGENT_CTRL,
        TRACK_CONTROL,
        seq,
        now_us(),
        body,
    )?;
    writer.send_wire_frame(&frame)
}

fn now_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}
