//! Synchronous QUIC (`tv-rt/1`), HTTP/3 WebTransport (`h3`), real UDP packet-loss proxy
//! (`UdpLossProxy`), and Happy Eyeballs probe clients for `tv bench realtime` and RT09–RT15
//! live loopback verification (zero `tokio` leakage outside `server-quic`).

use std::net::{SocketAddr, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bytes::Bytes;
use quinn::{Connection, Endpoint, RecvStream, SendStream, WriteError};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_server_stream::{QuicAppCode, WireFrame};

use crate::endpoint::{read_quic_wire_frame, write_quic_wire_frame};
use crate::tls::{ALPN_HTTP3, ALPN_TV_RT_V1, build_pinned_client_config};
use crate::webtransport_h3::{
    EstablishedWebTransportSession, connect_webtransport_session, write_wt_bidi_prefix,
    write_wt_uni_prefix,
};

/// Real loopback UDP packet-loss & block proxy used for RT11 (5%–10% loss HoL benchmark) and
/// RT13 (100% UDP block -> WebSocket Happy Eyeballs fallback).
pub struct UdpLossProxy {
    proxy_addr: SocketAddr,
    stop: Arc<AtomicBool>,
    dropped_packets: Arc<AtomicU64>,
    forwarded_packets: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
}

impl UdpLossProxy {
    /// Starts a live UDP forwarding proxy targeting `upstream` with `loss_pct` (`0..=100`).
    pub fn start(upstream: SocketAddr, loss_pct: u8) -> CoreResult<Self> {
        let client_side = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| CoreError::IoError(format!("UDP proxy bind failed: {e}")))?;
        let upstream_side = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| CoreError::IoError(format!("UDP proxy upstream bind failed: {e}")))?;
        let proxy_addr = client_side
            .local_addr()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let _ = client_side.set_read_timeout(Some(Duration::from_millis(5)));
        let _ = upstream_side.set_read_timeout(Some(Duration::from_millis(5)));

        let stop = Arc::new(AtomicBool::new(false));
        let stop_cl = Arc::clone(&stop);
        let dropped = Arc::new(AtomicU64::new(0));
        let dropped_cl = Arc::clone(&dropped);
        let forwarded = Arc::new(AtomicU64::new(0));
        let forwarded_cl = Arc::clone(&forwarded);

        let worker = thread::spawn(move || {
            let mut last_client: Option<SocketAddr> = None;
            let mut buf = [0_u8; 4096];
            let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
            while !stop_cl.load(Ordering::Acquire) {
                if let Ok((n, src)) = client_side.recv_from(&mut buf) {
                    last_client = Some(src);
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let pct = ((rng >> 33) % 100) as u8;
                    if pct < loss_pct {
                        dropped_cl.fetch_add(1, Ordering::AcqRel);
                    } else {
                        let _ = upstream_side.send_to(&buf[..n], upstream);
                        forwarded_cl.fetch_add(1, Ordering::AcqRel);
                    }
                }
                if let Ok((n, _)) = upstream_side.recv_from(&mut buf)
                    && let Some(cli) = last_client
                {
                    rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let pct = ((rng >> 33) % 100) as u8;
                    if pct < loss_pct {
                        dropped_cl.fetch_add(1, Ordering::AcqRel);
                    } else {
                        let _ = client_side.send_to(&buf[..n], cli);
                        forwarded_cl.fetch_add(1, Ordering::AcqRel);
                    }
                }
            }
        });

        Ok(Self {
            proxy_addr,
            stop,
            dropped_packets: dropped,
            forwarded_packets: forwarded,
            worker: Some(worker),
        })
    }

    #[must_use]
    pub const fn proxy_addr(&self) -> SocketAddr {
        self.proxy_addr
    }

    #[must_use]
    pub fn dropped_packets(&self) -> u64 {
        self.dropped_packets.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn forwarded_packets(&self) -> u64 {
        self.forwarded_packets.load(Ordering::Acquire)
    }
}

impl Drop for UdpLossProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Synchronous Native QUIC (`ALPN tv-rt/1`) client encapsulating its own lightweight tokio runtime.
pub struct QuicRealtimeClient {
    rt: tokio::runtime::Runtime,
    endpoint: Endpoint,
    conn: Connection,
    ctrl_send: SendStream,
    ctrl_recv: RecvStream,
    used_0rtt: bool,
}

impl QuicRealtimeClient {
    /// Connects to a `tv-rt/1` QUIC endpoint verifying `expected_cert_der_sha256` with timeout.
    pub fn connect(
        server_addr: SocketAddr,
        expected_cert_der_sha256: &str,
        connect_timeout: Duration,
    ) -> CoreResult<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let client_cfg = build_pinned_client_config(expected_cert_der_sha256, ALPN_TV_RT_V1)?;
        let (endpoint, conn, ctrl_send, ctrl_recv) = rt.block_on(async {
            let mut ep = Endpoint::client(
                "127.0.0.1:0"
                    .parse()
                    .map_err(|_| CoreError::Config("invalid client loopback addr"))?,
            )
            .map_err(|e| CoreError::IoError(format!("QUIC client bind failed: {e}")))?;
            ep.set_default_client_config(client_cfg);
            let connecting = ep.connect(server_addr, "localhost").map_err(|e| {
                CoreError::realtime(
                    RealtimeErrorCode::HandshakeFailed,
                    "quic-client",
                    format!("QUIC connect start failed: {e}"),
                )
            })?;
            let conn = tokio::time::timeout(connect_timeout, connecting)
                .await
                .map_err(|_| {
                    CoreError::realtime(
                        RealtimeErrorCode::HandshakeFailed,
                        "quic-client",
                        "QUIC handshake timed out",
                    )
                })?
                .map_err(|e| {
                    CoreError::realtime(
                        RealtimeErrorCode::HandshakeFailed,
                        "quic-client",
                        format!("QUIC handshake failed: {e}"),
                    )
                })?;
            let (s, r) = conn.open_bi().await.map_err(|e| {
                CoreError::realtime(
                    RealtimeErrorCode::HandshakeFailed,
                    "quic-client",
                    format!("open_bi failed: {e}"),
                )
            })?;
            Ok::<_, CoreError>((ep, conn, s, r))
        })?;
        Ok(Self {
            rt,
            endpoint,
            conn,
            ctrl_send,
            ctrl_recv,
            used_0rtt: false,
        })
    }

    /// Reconnects on the same `Endpoint` (reusing cached TLS 1.3 session tickets) attempting 0-RTT!
    pub fn reconnect_0rtt(
        &mut self,
        server_addr: SocketAddr,
        connect_timeout: Duration,
    ) -> CoreResult<bool> {
        let ep = self.endpoint.clone();
        let (conn, s, r, is_0rtt) = self.rt.block_on(async {
            let connecting = ep.connect(server_addr, "localhost").map_err(|e| {
                CoreError::realtime(
                    RealtimeErrorCode::HandshakeFailed,
                    "quic-0rtt",
                    format!("reconnect failed: {e}"),
                )
            })?;
            let (conn, is_0rtt) = match connecting.into_0rtt() {
                Ok((c, accepted)) => {
                    let _ = tokio::time::timeout(connect_timeout, accepted).await;
                    (c, true)
                }
                Err(connecting) => {
                    let c = tokio::time::timeout(connect_timeout, connecting)
                        .await
                        .map_err(|_| {
                            CoreError::realtime(
                                RealtimeErrorCode::HandshakeFailed,
                                "quic-0rtt",
                                "reconnect timeout",
                            )
                        })?
                        .map_err(|e| {
                            CoreError::realtime(
                                RealtimeErrorCode::HandshakeFailed,
                                "quic-0rtt",
                                format!("reconnect failed: {e}"),
                            )
                        })?;
                    (c, false)
                }
            };
            let (s, r) = conn
                .open_bi()
                .await
                .map_err(|e| CoreError::IoError(format!("open_bi on reconnect failed: {e}")))?;
            Ok::<_, CoreError>((conn, s, r, is_0rtt))
        })?;
        self.conn = conn;
        self.ctrl_send = s;
        self.ctrl_recv = r;
        self.used_0rtt = is_0rtt;
        Ok(is_0rtt)
    }

    /// Rebinds the underlying local client UDP socket to a brand-new ephemeral port to test
    /// QUIC connection migration without dropping the connection (`RT14`)!
    pub fn rebind_udp_port(&self) -> CoreResult<SocketAddr> {
        let fresh_sock = UdpSocket::bind("127.0.0.1:0")
            .map_err(|e| CoreError::IoError(format!("rebind UDP failed: {e}")))?;
        let new_addr = fresh_sock
            .local_addr()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let _guard = self.rt.enter();
        self.endpoint
            .rebind(fresh_sock)
            .map_err(|e| CoreError::IoError(format!("quinn endpoint rebind failed: {e}")))?;
        Ok(new_addr)
    }

    pub fn max_datagram_size(&self) -> Option<usize> {
        self.conn.max_datagram_size()
    }

    pub fn send_control(&mut self, frame: &WireFrame) -> CoreResult<()> {
        let send = &mut self.ctrl_send;
        self.rt
            .block_on(async { write_quic_wire_frame(send, frame).await })
    }

    pub fn recv_control(&mut self, timeout: Duration) -> CoreResult<WireFrame> {
        let recv = &mut self.ctrl_recv;
        self.rt.block_on(async {
            tokio::time::timeout(timeout, read_quic_wire_frame(recv))
                .await
                .map_err(|_| CoreError::IoError("QUIC control recv timeout".to_string()))?
        })
    }

    pub fn send_audio_datagram(&self, frame: &WireFrame) -> CoreResult<()> {
        let max_sz = self.conn.max_datagram_size();
        let raw = frame.encode_datagram(max_sz)?;
        self.conn
            .send_datagram(Bytes::from(raw))
            .map_err(|e| CoreError::IoError(format!("QUIC send_datagram failed: {e}")))
    }

    pub fn recv_audio_datagram(&self, timeout: Duration) -> CoreResult<WireFrame> {
        let max_sz = self.conn.max_datagram_size();
        self.rt.block_on(async {
            let bytes = tokio::time::timeout(timeout, self.conn.read_datagram())
                .await
                .map_err(|_| CoreError::IoError("QUIC datagram recv timeout".to_string()))?
                .map_err(|e| CoreError::IoError(format!("QUIC datagram read failed: {e}")))?;
            WireFrame::decode_datagram(&bytes, max_sz)
        })
    }

    /// Sends one video frame on its own Uni stream and returns `Ok(true)` if the server aborted
    /// it with `STOP_CODE_STALE_FRAME (0x1001)` (`RT15`).
    pub fn send_video_uni_frame(&self, frame: &WireFrame, wait_stop: Duration) -> CoreResult<bool> {
        let raw = frame.encode()?;
        self.rt.block_on(async {
            let mut uni = self
                .conn
                .open_uni()
                .await
                .map_err(|e| CoreError::IoError(format!("open_uni failed: {e}")))?;
            // Write header first, pause briefly so server can inspect pts_us and issue STOP_SENDING.
            let hdr_len = tensvode_server_stream::WIRE_HEADER_LEN.min(raw.len());
            if let Err(WriteError::Stopped(code)) = uni.write_all(&raw[..hdr_len]).await {
                return Ok(code.into_inner() == QuicAppCode::StopStaleFrame.as_u64());
            }
            if let Ok(Ok(Some(code))) = tokio::time::timeout(wait_stop, uni.stopped()).await {
                return Ok(code.into_inner() == QuicAppCode::StopStaleFrame.as_u64());
            }
            if raw.len() > hdr_len {
                if let Err(WriteError::Stopped(code)) = uni.write_all(&raw[hdr_len..]).await {
                    return Ok(code.into_inner() == QuicAppCode::StopStaleFrame.as_u64());
                }
            }
            let _ = uni.finish();
            Ok(false)
        })
    }

    #[must_use]
    pub const fn used_0rtt(&self) -> bool {
        self.used_0rtt
    }
}

/// Synchronous HTTP/3 WebTransport (`/v1/realtime/wt`, `ALPN h3`) client (`RT12`).
pub struct WebTransportRealtimeClient {
    rt: tokio::runtime::Runtime,
    _endpoint: Endpoint,
    conn: Connection,
    session: EstablishedWebTransportSession,
    bidi_send: SendStream,
    bidi_recv: RecvStream,
}

impl WebTransportRealtimeClient {
    pub fn connect(
        server_addr: SocketAddr,
        expected_cert_der_sha256: &str,
        path: &str,
        bearer_token: Option<&str>,
        timeout: Duration,
    ) -> CoreResult<Self> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        let client_cfg = build_pinned_client_config(expected_cert_der_sha256, ALPN_HTTP3)?;
        let (endpoint, conn, session, bidi_send, bidi_recv) = rt.block_on(async {
            let mut ep = Endpoint::client(
                "127.0.0.1:0"
                    .parse()
                    .map_err(|_| CoreError::Config("invalid loopback addr"))?,
            )
            .map_err(|e| CoreError::IoError(e.to_string()))?;
            ep.set_default_client_config(client_cfg);
            let connecting = ep.connect(server_addr, "localhost").map_err(|e| {
                CoreError::realtime(
                    RealtimeErrorCode::HandshakeFailed,
                    "wt-client",
                    format!("WT connect failed: {e}"),
                )
            })?;
            let conn = tokio::time::timeout(timeout, connecting)
                .await
                .map_err(|_| {
                    CoreError::realtime(
                        RealtimeErrorCode::HandshakeFailed,
                        "wt-client",
                        "WT handshake timeout",
                    )
                })?
                .map_err(|e| {
                    CoreError::realtime(
                        RealtimeErrorCode::HandshakeFailed,
                        "wt-client",
                        format!("WT handshake failed: {e}"),
                    )
                })?;
            let session =
                connect_webtransport_session(&conn, &server_addr.to_string(), path, bearer_token)
                    .await?;
            let (mut s, r) = conn
                .open_bi()
                .await
                .map_err(|e| CoreError::IoError(format!("WT BiDi open failed: {e}")))?;
            write_wt_bidi_prefix(&mut s, session.session_id).await?;
            Ok::<_, CoreError>((ep, conn, session, s, r))
        })?;
        Ok(Self {
            rt,
            _endpoint: endpoint,
            conn,
            session,
            bidi_send,
            bidi_recv,
        })
    }

    pub fn send_bidi_frame(&mut self, frame: &WireFrame) -> CoreResult<()> {
        let send = &mut self.bidi_send;
        self.rt
            .block_on(async { write_quic_wire_frame(send, frame).await })
    }

    pub fn recv_bidi_frame(&mut self, timeout: Duration) -> CoreResult<WireFrame> {
        let recv = &mut self.bidi_recv;
        self.rt.block_on(async {
            tokio::time::timeout(timeout, read_quic_wire_frame(recv))
                .await
                .map_err(|_| CoreError::IoError("WT BiDi recv timeout".to_string()))?
        })
    }

    pub fn send_wt_datagram(&self, frame: &WireFrame) -> CoreResult<()> {
        let max_sz = self.conn.max_datagram_size();
        let raw = frame.encode_datagram(max_sz)?;
        let wrapped = self.session.wrap_datagram(&raw);
        self.conn
            .send_datagram(wrapped)
            .map_err(|e| CoreError::IoError(format!("WT send_datagram failed: {e}")))
    }

    pub fn recv_wt_datagram(&self, timeout: Duration) -> CoreResult<WireFrame> {
        let max_sz = self.conn.max_datagram_size();
        self.rt.block_on(async {
            let bytes = tokio::time::timeout(timeout, self.conn.read_datagram())
                .await
                .map_err(|_| CoreError::IoError("WT datagram recv timeout".to_string()))?
                .map_err(|e| CoreError::IoError(format!("WT datagram read failed: {e}")))?;
            let inner = self.session.unwrap_datagram(&bytes)?;
            WireFrame::decode_datagram(inner, max_sz)
        })
    }

    pub fn send_wt_uni_video(&self, frame: &WireFrame, wait_stop: Duration) -> CoreResult<bool> {
        let raw = frame.encode()?;
        let sid = self.session.session_id;
        self.rt.block_on(async {
            let mut uni = self
                .conn
                .open_uni()
                .await
                .map_err(|e| CoreError::IoError(format!("WT open_uni failed: {e}")))?;
            write_wt_uni_prefix(&mut uni, sid).await?;
            let hdr_len = tensvode_server_stream::WIRE_HEADER_LEN.min(raw.len());
            if let Err(WriteError::Stopped(code)) = uni.write_all(&raw[..hdr_len]).await {
                return Ok(code.into_inner() == QuicAppCode::StopStaleFrame.as_u64());
            }
            if let Ok(Ok(Some(code))) = tokio::time::timeout(wait_stop, uni.stopped()).await {
                return Ok(code.into_inner() == QuicAppCode::StopStaleFrame.as_u64());
            }
            if raw.len() > hdr_len {
                let _ = uni.write_all(&raw[hdr_len..]).await;
            }
            let _ = uni.finish();
            Ok(false)
        })
    }
}

/// Happy Eyeballs probe result selecting QUIC when UDP succeeds within `udp_timeout`, or
/// automatically falling back to WebSocket within `<= 300 ms` when UDP is blocked (`RT13`).
#[derive(Clone, Debug, PartialEq)]
pub struct HappyEyeballsOutcome {
    pub selected_transport: &'static str,
    pub elapsed_ms: f64,
    pub quic_failed_reason: Option<String>,
}

/// Races QUIC handshake with `udp_timeout` (e.g. `250 ms`); on UDP block/timeout immediately
/// falls back to `ws_fallback()` (`RT13`).
pub fn connect_happy_eyeballs(
    quic_addr: SocketAddr,
    expected_cert_der_sha256: &str,
    udp_timeout: Duration,
    ws_fallback: impl FnOnce() -> CoreResult<()>,
) -> CoreResult<HappyEyeballsOutcome> {
    let t0 = Instant::now();
    match QuicRealtimeClient::connect(quic_addr, expected_cert_der_sha256, udp_timeout) {
        Ok(_client) => Ok(HappyEyeballsOutcome {
            selected_transport: "quic_native",
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            quic_failed_reason: None,
        }),
        Err(err) => {
            ws_fallback()?;
            Ok(HappyEyeballsOutcome {
                selected_transport: "tcp_ws",
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                quic_failed_reason: Some(err.to_string()),
            })
        }
    }
}
