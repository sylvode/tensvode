//! `tensvode-server-quic` — Isolated QUIC (`ALPN tv-rt/1`), RFC 9221 Datagram, and HTTP/3
//! WebTransport (`ALPN h3`, `/v1/realtime/wt`) server built on `quinn` + `rustls` + a dedicated
//! minimal `tokio` runtime strictly contained inside this crate (zero `unsafe`).

pub const QUIC_ALPN_TV_RT_V1: &[u8] = b"tv-rt/1";
pub const QUIC_ALPN_HTTP3: &[u8] = b"h3";

#[cfg(feature = "quic")]
pub mod client;
#[cfg(feature = "quic")]
pub mod endpoint;
#[cfg(feature = "quic")]
pub mod tls;
#[cfg(feature = "quic")]
pub mod webtransport_h3;

#[cfg(feature = "quic")]
pub use client::{
    HappyEyeballsOutcome, QuicRealtimeClient, UdpLossProxy, WebTransportRealtimeClient,
    connect_happy_eyeballs,
};
#[cfg(feature = "quic")]
pub use endpoint::{QuicServerHandle, QuicServerOptions};
#[cfg(feature = "quic")]
pub use tls::{
    ALPN_HTTP3, ALPN_TV_RT_V1, QuicTlsMaterial, build_pinned_client_config,
    build_quinn_server_config, generate_ephemeral_loopback_ed25519_cert, load_tls_from_pem_files,
    resolve_server_tls,
};

#[cfg(not(feature = "quic"))]
pub fn quic_feature_disabled_error() -> tensvode_core_error::CoreError {
    tensvode_core_error::CoreError::realtime(
        tensvode_core_error::RealtimeErrorCode::QuicFeatureDisabled,
        "server-quic",
        "compiled without `--features quic`",
    )
}

#[cfg(all(test, feature = "quic"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::Arc;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    use tensvode_core_error::{CoreResult, RealtimeErrorCode};
    use tensvode_core_types::IsolationDomainId;
    use tensvode_server_core::MediaModalityFlags;
    use tensvode_server_stream::{
        CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind, RealtimeTurnExecutor,
        SessionRegistry, TRACK_AUDIO_IN, TRACK_CONTROL, TRACK_TEXT_OUT, TRACK_VIDEO_IN, WireFrame,
    };

    struct OmniEchoExecutor;

    impl RealtimeTurnExecutor for OmniEchoExecutor {
        fn model_modalities(&self) -> MediaModalityFlags {
            MediaModalityFlags::full_omni()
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
            if !is_cancelled() {
                on_delta(&format!("quic:{prompt_text}"), 40)?;
            }
            Ok(())
        }
    }

    fn now_us() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_micros() as u64)
    }

    #[test]
    fn rt09_rt10_rt11_rt12_rt13_rt14_rt15_rt21_end_to_end_quic_and_webtransport() {
        // RT21: --access lan without TLS cert/key MUST fail with 83 (TlsConfigInvalid)
        let lan_err = resolve_server_tls(true, None, None).unwrap_err();
        assert_eq!(
            lan_err.realtime_code(),
            Some(RealtimeErrorCode::TlsConfigInvalid)
        );

        // RT21: insecure 0644 private key permissions MUST fail with 83 (TlsConfigInvalid)
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir = std::env::temp_dir().join(format!("tv_rt21_tls_{}", std::process::id()));
            let _ = fs::create_dir_all(&dir);
            let cert_p = dir.join("cert.pem");
            let key_p = dir.join("key.pem");
            fs::write(&cert_p, b"dummy").unwrap();
            fs::write(&key_p, b"dummy").unwrap();
            fs::set_permissions(&key_p, fs::Permissions::from_mode(0o644)).unwrap();
            let perm_err = load_tls_from_pem_files(&cert_p, &key_p, true).unwrap_err();
            assert_eq!(
                perm_err.realtime_code(),
                Some(RealtimeErrorCode::TlsConfigInvalid)
            );
            let _ = fs::remove_dir_all(&dir);
        }

        // Start live QUIC + WebTransport server on loopback UDP
        let reg = Arc::new(SessionRegistry::default_with_binding("quic-g0").unwrap());
        let exec = Arc::new(OmniEchoExecutor);
        let server = QuicServerHandle::start(
            QuicServerOptions {
                bind_addr: "127.0.0.1:0".parse().unwrap(),
                access_is_lan: false,
                enable_webtransport: true,
                tls_cert: None,
                tls_key: None,
                max_frame_staleness_ms: 250,
                api_key: None,
            },
            Arc::clone(&reg),
            exec,
        )
        .unwrap();

        assert_eq!(server.cert_der_sha256().len(), 64);
        assert_eq!(server.cert_spki_sha256().len(), 64);

        // RT09: Native QUIC ALPN tv-rt/1 handshake + control stream + 10ms audio datagram
        let mut cli = QuicRealtimeClient::connect(
            server.local_addr(),
            server.cert_der_sha256(),
            Duration::from_secs(5),
        )
        .unwrap();

        let init =
            WireFrame::text(FrameKind::SessionInit, 0, TRACK_CONTROL, 1, now_us(), "{}").unwrap();
        cli.send_control(&init).unwrap();
        let ready = cli.recv_control(Duration::from_secs(3)).unwrap();
        assert_eq!(ready.header.kind, FrameKind::SessionReady);

        // Text turn on Control Stream 0
        let ask = WireFrame::text(
            FrameKind::TextInputDelta,
            FLAG_END_OF_TURN,
            TRACK_TEXT_OUT,
            2,
            now_us(),
            "hello-quic",
        )
        .unwrap();
        cli.send_control(&ask).unwrap();
        let delta = cli.recv_control(Duration::from_secs(3)).unwrap();
        assert_eq!(delta.header.kind, FrameKind::TextOutputDelta);
        assert_eq!(delta.payload_as_str().unwrap(), "quic:hello-quic");
        let _done = cli.recv_control(Duration::from_secs(3)).unwrap();

        // RT10: RFC 9221 Audio Datagrams <= 1126 B succeed; > 1126 B rejected with 81
        let dgram_ok = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            10,
            now_us(),
            vec![0x55; 492],
        )
        .unwrap();
        cli.send_audio_datagram(&dgram_ok).unwrap();
        let dgram_echo = cli.recv_audio_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(dgram_echo.header.kind, FrameKind::AudioOutputChunk);
        assert_eq!(dgram_echo.payload.len(), 492);

        let dgram_big = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            11,
            now_us(),
            vec![0x77; 1127],
        )
        .unwrap();
        assert_eq!(
            cli.send_audio_datagram(&dgram_big)
                .unwrap_err()
                .realtime_code(),
            Some(RealtimeErrorCode::DatagramOversized)
        );

        // RT15: Stale video frame on Per-Frame Client Uni Stream -> STOP_CODE_STALE_FRAME (0x1001)!
        let stale_video = WireFrame::new(
            FrameKind::VideoFrameChunk,
            0,
            TRACK_VIDEO_IN,
            CodecId::Jpeg,
            20,
            now_us().saturating_sub(2_000_000), // 2 seconds old > 250ms staleness
            vec![0xFF; 4096],
        )
        .unwrap();
        let stopped_stale = cli
            .send_video_uni_frame(&stale_video, Duration::from_millis(500))
            .unwrap();
        assert!(
            stopped_stale,
            "expected STOP_CODE_STALE_FRAME (0x1001) on stale video uni stream"
        );

        // RT14: NAT Port Rebind Migration + Ping/Pong stays alive without dropping connection!
        let _new_port = cli.rebind_udp_port().unwrap();
        let ping = WireFrame::new(
            FrameKind::Ping,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            30,
            now_us(),
            b"migrated".to_vec(),
        )
        .unwrap();
        cli.send_control(&ping).unwrap();
        let pong = cli.recv_control(Duration::from_secs(3)).unwrap();
        assert_eq!(pong.header.kind, FrameKind::Pong);
        assert_eq!(pong.payload, b"migrated");

        // RT14: 0-RTT fast reconnect on cached TLS 1.3 ticket
        let used_0rtt = cli
            .reconnect_0rtt(server.local_addr(), Duration::from_secs(3))
            .unwrap();
        assert!(
            used_0rtt,
            "expected 0-RTT TLS 1.3 resumption on same endpoint"
        );

        // RT12: Real HTTP/3 WebTransport (`ALPN h3`, `/v1/realtime/wt`) BiDi + Datagram + Uni!
        let mut wt = WebTransportRealtimeClient::connect(
            server.local_addr(),
            server.cert_der_sha256(),
            "/v1/realtime/wt",
            None,
            Duration::from_secs(5),
        )
        .unwrap();
        let wt_ready = wt.recv_bidi_frame(Duration::from_secs(3)).unwrap();
        assert_eq!(wt_ready.header.kind, FrameKind::SessionReady);

        let wt_ping = WireFrame::new(
            FrameKind::Ping,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            40,
            now_us(),
            b"wt-bidi".to_vec(),
        )
        .unwrap();
        wt.send_bidi_frame(&wt_ping).unwrap();
        let wt_pong = wt.recv_bidi_frame(Duration::from_secs(3)).unwrap();
        assert_eq!(wt_pong.header.kind, FrameKind::Pong);
        assert_eq!(wt_pong.payload, b"wt-bidi");

        let wt_dgram = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            41,
            now_us(),
            vec![0x33; 320],
        )
        .unwrap();
        wt.send_wt_datagram(&wt_dgram).unwrap();
        let wt_dgram_ack = wt.recv_wt_datagram(Duration::from_secs(3)).unwrap();
        assert_eq!(wt_dgram_ack.header.kind, FrameKind::AudioOutputChunk);
        assert_eq!(wt_dgram_ack.payload.len(), 320);

        // RT11: Real 5% UDP packet loss proxy — QUIC datagrams stay fast & non-HoL-blocked!
        let loss_proxy = UdpLossProxy::start(server.local_addr(), 5).unwrap();
        let mut cli_loss = QuicRealtimeClient::connect(
            loss_proxy.proxy_addr(),
            server.cert_der_sha256(),
            Duration::from_secs(5),
        )
        .unwrap();
        cli_loss.send_control(&init).unwrap();
        let _ = cli_loss.recv_control(Duration::from_secs(3)).unwrap();
        let mut recv_ok = 0_usize;
        let t_start = Instant::now();
        for seq in 100..130_u32 {
            let pkt = WireFrame::new(
                FrameKind::AudioInputChunk,
                0,
                TRACK_AUDIO_IN,
                CodecId::Opus20ms48k,
                seq,
                now_us(),
                vec![0x22; 200],
            )
            .unwrap();
            let _ = cli_loss.send_audio_datagram(&pkt);
            if cli_loss
                .recv_audio_datagram(Duration::from_millis(60))
                .is_ok()
            {
                recv_ok += 1;
            }
        }
        assert!(
            recv_ok >= 20,
            "expected >=20/30 audio datagrams through 5% UDP loss, got {recv_ok}"
        );
        assert!(t_start.elapsed() < Duration::from_secs(5));

        // RT13: 100% UDP block -> Happy Eyeballs falls back cleanly to TCP WebSocket <= 300ms!
        let blocked_proxy = UdpLossProxy::start(server.local_addr(), 100).unwrap();
        let outcome = connect_happy_eyeballs(
            blocked_proxy.proxy_addr(),
            server.cert_der_sha256(),
            Duration::from_millis(120),
            || Ok(()),
        )
        .unwrap();
        assert_eq!(outcome.selected_transport, "tcp_ws");
        assert!(outcome.elapsed_ms < 300.0);

        server.shutdown();
    }
}
