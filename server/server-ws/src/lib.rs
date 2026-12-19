//! `tensvode-server-ws` — Pure `std::net` RFC 6455 WebSocket (`/v1/realtime`) and raw binary
//! TCP (`tv-tcp/v1`) full-duplex real-time transport server (zero `tokio`, zero `unsafe`).

pub mod binary_tcp;
pub mod handler;
pub mod rfc6455;
pub mod sha1;

pub use binary_tcp::{
    BinaryTcpClient, is_raw_binary_tcp_stream, read_wire_frame, write_wire_frame,
};
pub use handler::{
    RealtimeTurnExecutor, serve_binary_tcp_connection, serve_ws_connection,
    serve_ws_connection_with_prefetched,
};
pub use rfc6455::{
    MAX_WS_MESSAGE_BYTES, RFC6455_GUID, WsClientStream, WsMessage, WsOpcode,
    build_ws_upgrade_response, compute_ws_accept_key, read_ws_message, write_ws_close,
    write_ws_frame,
};
pub use tensvode_server_stream::RealtimeTurnParams;

/// Canonical WebSocket subprotocol identifier for binary `tv-rt/v1` framing.
pub const WS_SUBPROTOCOL_REALTIME_V1: &str = "tv-rt.v1";

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::Duration;
    use tensvode_core_error::CoreResult;
    use tensvode_core_types::IsolationDomainId;
    use tensvode_server_core::MediaModalityFlags;
    use tensvode_server_stream::{
        CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind, SessionRegistry, TRACK_CONTROL,
        TRACK_TEXT_OUT, WireFrame,
    };

    struct SlowEchoExecutor {
        truncated_to: Arc<AtomicUsize>,
    }

    impl RealtimeTurnExecutor for SlowEchoExecutor {
        fn model_modalities(&self) -> MediaModalityFlags {
            MediaModalityFlags::text_only()
        }

        fn stream_text_turn(
            &self,
            _rt_session_id: &str,
            _isolation_domain: IsolationDomainId,
            prompt_text: &str,
            _max_tokens: usize,
            is_cancelled: &dyn Fn() -> bool,
            on_delta: &mut dyn FnMut(&str, u64) -> CoreResult<()>,
        ) -> CoreResult<()> {
            for idx in 1..=20_u64 {
                if is_cancelled() {
                    break;
                }
                let piece = if idx == 1 {
                    format!("echo:{prompt_text}")
                } else {
                    format!(" t{idx}")
                };
                on_delta(&piece, idx * 40)?;
                thread::sleep(Duration::from_millis(8));
            }
            Ok(())
        }

        fn on_interrupt_truncate(
            &self,
            _rt_session_id: &str,
            target_token_pos: usize,
        ) -> CoreResult<()> {
            self.truncated_to.store(target_token_pos, Ordering::Release);
            Ok(())
        }
    }

    #[test]
    fn rt03_rt07_live_loopback_websocket_json_binary_fragment_ping_barge_in_and_raw_tcp() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let registry = Arc::new(SessionRegistry::default_with_binding("test-g0").unwrap());
        let trunc_seen = Arc::new(AtomicUsize::new(0));
        let executor = Arc::new(SlowEchoExecutor {
            truncated_to: Arc::clone(&trunc_seen),
        });

        let reg_srv = Arc::clone(&registry);
        let exec_srv = Arc::clone(&executor);
        let srv = thread::spawn(move || {
            for _ in 0..3 {
                let (mut stream, _) = listener.accept().unwrap();
                let r = Arc::clone(&reg_srv);
                let e = Arc::clone(&exec_srv);
                thread::spawn(move || {
                    if is_raw_binary_tcp_stream(&stream) {
                        let _ = serve_binary_tcp_connection(
                            stream,
                            IsolationDomainId::authorized_public(),
                            r,
                            e,
                            None,
                        );
                        return;
                    }
                    let mut reader = BufReader::new(&mut stream);
                    let mut req_line = String::new();
                    let _ = reader.read_line(&mut req_line);
                    let mut hdrs = HashMap::new();
                    loop {
                        let mut line = String::new();
                        let n = reader.read_line(&mut line).unwrap_or(0);
                        if n == 0 || line == "\r\n" || line == "\n" {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':') {
                            hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                        }
                    }
                    let (resp, proto) =
                        build_ws_upgrade_response(&hdrs, &[WS_SUBPROTOCOL_REALTIME_V1]).unwrap();
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                    let _ = serve_ws_connection(
                        stream,
                        IsolationDomainId::authorized_public(),
                        r,
                        e,
                        proto.is_some(),
                    );
                });
            }
        });

        // 1. Live WebSocket OpenAI Realtime JSON + Ping/Pong + Barge-In Truncate
        let mut ws =
            WsClientStream::connect(&addr.to_string(), "/v1/realtime", None, None).unwrap();
        let created = ws.recv_message().unwrap();
        assert!(matches!(created, WsMessage::Text(ref s) if s.contains("session.created")));

        // Ping/Pong
        ws.send_ping(b"hb").unwrap();
        assert_eq!(ws.recv_message().unwrap(), WsMessage::Pong(b"hb".to_vec()));

        // Send user item + response.create
        ws.send_text(r#"{"type":"conversation.item.create","text":"hello"}"#)
            .unwrap();
        ws.send_text(r#"{"type":"response.create"}"#).unwrap();

        // Read 2 deltas then immediately barge-in truncate at audio_end_ms = 40!
        let d1 = ws.recv_message().unwrap();
        assert!(matches!(d1, WsMessage::Text(ref s) if s.contains("echo:hello")));
        let _d2 = ws.recv_message().unwrap();
        ws.send_text(r#"{"type":"conversation.item.truncate","item_id":"resp_1","content_index":0,"audio_end_ms":40}"#).unwrap();
        // Drain until response.done arrives from barge-in ack
        let mut got_done = false;
        for _ in 0..25 {
            if let WsMessage::Text(s) = ws.recv_message().unwrap()
                && s.contains("response.done")
            {
                got_done = true;
                break;
            }
        }
        assert!(got_done);
        assert_eq!(trunc_seen.load(Ordering::Acquire), 1);
        ws.close().unwrap();

        // 2. Live WebSocket binary fragmented `tv-rt/v1` frame + unmasked frame violation -> 73
        let mut ws_bin = WsClientStream::connect(
            &addr.to_string(),
            "/v1/realtime",
            None,
            Some(WS_SUBPROTOCOL_REALTIME_V1),
        )
        .unwrap();
        let ready_bin = ws_bin.recv_message().unwrap();
        assert!(matches!(ready_bin, WsMessage::Binary(_)));
        let ping_wire = WireFrame::new(
            FrameKind::Ping,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            7,
            1_000_000,
            b"frag".to_vec(),
        )
        .unwrap()
        .encode()
        .unwrap();
        ws_bin
            .send_fragmented_binary(&ping_wire[..10], &ping_wire[10..])
            .unwrap();
        let pong_bin = ws_bin.recv_message().unwrap();
        match pong_bin {
            WsMessage::Binary(raw) => {
                let wf = WireFrame::decode_exact(&raw).unwrap();
                assert_eq!(wf.header.kind, FrameKind::Pong);
                assert_eq!(wf.payload, b"frag");
            }
            other => panic!("expected binary Pong, got {other:?}"),
        }
        // Unmasked client frame MUST trigger error 73!
        ws_bin
            .send_raw_unmasked(WsOpcode::Binary, &ping_wire)
            .unwrap();
        let err_msg = ws_bin.recv_message().unwrap();
        match err_msg {
            WsMessage::Binary(raw) => {
                let wf = WireFrame::decode_exact(&raw).unwrap();
                assert_eq!(wf.header.kind, FrameKind::ErrorFrame);
                assert!(wf.payload_as_str().unwrap().contains("73"));
            }
            other => panic!("expected ErrorFrame 73, got {other:?}"),
        }

        // 3. Same-port raw binary TCP (`tv-tcp/v1`, magic `b"TV"`)
        let mut raw_cli = BinaryTcpClient::connect(&addr.to_string()).unwrap();
        let init = WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, 100, "{}").unwrap();
        raw_cli.send_frame(&init).unwrap();
        let ready = raw_cli.recv_frame().unwrap();
        assert_eq!(ready.header.kind, FrameKind::SessionReady);

        let ask = WireFrame::text(
            FrameKind::TextInputDelta,
            FLAG_END_OF_TURN,
            TRACK_TEXT_OUT,
            2,
            200,
            "tcp-fast",
        )
        .unwrap();
        raw_cli.send_frame(&ask).unwrap();
        let first_delta = raw_cli.recv_frame().unwrap();
        assert_eq!(first_delta.header.kind, FrameKind::TextOutputDelta);
        assert!(
            first_delta
                .payload_as_str()
                .unwrap()
                .contains("echo:tcp-fast")
        );
        let close_f = WireFrame::new(
            FrameKind::SessionClose,
            0,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            3,
            300,
            Vec::new(),
        )
        .unwrap();
        raw_cli.send_frame(&close_f).unwrap();

        srv.join().unwrap();
    }

    #[test]
    fn rt03_pipelined_ws_upgrade_preserves_prefetched_client_frame() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let registry = Arc::new(SessionRegistry::default_with_binding("test-pipe").unwrap());
        let executor: Arc<dyn RealtimeTurnExecutor> = Arc::new(SlowEchoExecutor {
            truncated_to: Arc::new(AtomicUsize::new(0)),
        });

        let srv = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);
            let mut hdrs = HashMap::new();
            loop {
                let mut l = String::new();
                let n = reader.read_line(&mut l).unwrap_or(0);
                if n == 0 || l == "\r\n" || l == "\n" {
                    break;
                }
                if let Some((k, v)) = l.split_once(':') {
                    hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                }
            }
            let leftover = reader.buffer().to_vec();
            drop(reader);
            let (resp, proto) =
                build_ws_upgrade_response(&hdrs, &[WS_SUBPROTOCOL_REALTIME_V1]).unwrap();
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
            let _ = serve_ws_connection_with_prefetched(
                stream,
                &leftover,
                IsolationDomainId::authorized_public(),
                registry,
                executor,
                proto.is_some(),
            );
        });

        // Pipeline HTTP 101 Upgrade + masked Ping frame inside ONE single TCP write_all!
        let mut cli = std::net::TcpStream::connect(addr).unwrap();
        let _ = cli.set_read_timeout(Some(Duration::from_secs(5)));
        let mut coalesced = Vec::from(
            format!(
                "GET /v1/realtime HTTP/1.1\r\n\
                 Host: {addr}\r\n\
                 Upgrade: websocket\r\n\
                 Connection: Upgrade\r\n\
                 Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
                 Sec-WebSocket-Version: 13\r\n\r\n"
            )
            .as_bytes(),
        );
        write_ws_frame(
            &mut coalesced,
            WsOpcode::Ping,
            b"coalesced-ok",
            true,
            Some([0x12, 0x34, 0x56, 0x78]),
        )
        .unwrap();
        cli.write_all(&coalesced).unwrap();
        cli.flush().unwrap();

        let mut cli_reader = BufReader::new(cli);
        let mut status = String::new();
        cli_reader.read_line(&mut status).unwrap();
        assert!(status.contains(" 101 "), "expected 101, got {status}");
        loop {
            let mut l = String::new();
            let n = cli_reader.read_line(&mut l).unwrap();
            if n == 0 || l == "\r\n" || l == "\n" {
                break;
            }
        }
        // Server sends session.created first, then MUST reply with Pong("coalesced-ok")!
        let m1 = read_ws_message(&mut cli_reader, false, MAX_WS_MESSAGE_BYTES).unwrap();
        assert!(matches!(m1, WsMessage::Text(ref s) if s.contains("session.created")));
        let m2 = read_ws_message(&mut cli_reader, false, MAX_WS_MESSAGE_BYTES).unwrap();
        assert_eq!(m2, WsMessage::Pong(b"coalesced-ok".to_vec()));
        write_ws_close(cli_reader.get_mut(), 1000, "done", Some([1, 2, 3, 4])).unwrap();
        let _ = srv.join();
    }
}
