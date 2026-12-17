//! RFC 9114 / RFC 9220 / RFC 9297 / WebTransport-over-HTTP/3 framing directly on `quinn`
//! (`ALPN h3`, `/v1/realtime/wt`).
//!
//! Implements:
//! - QUIC variable-length integer codec (RFC 9000 §16)
//! - HTTP/3 Control Stream (`0x00`) `SETTINGS` (`0x04`) with `ENABLE_CONNECT_PROTOCOL=1`,
//!   `H3_DATAGRAM=1`, `ENABLE_WEBTRANSPORT=1`, `WEBTRANSPORT_MAX_SESSIONS=N`
//! - QPACK literal `HEADERS` (`0x01`) for `Extended CONNECT :protocol=webtransport` & `:status`
//! - WebTransport BiDi stream (`0x41 + session_id`), Uni stream (`0x54 + session_id`), and
//!   Quarter-Stream-ID HTTP/3 Datagrams (`session_id / 4` + payload).

use bytes::Bytes;
use quinn::{Connection, RecvStream, SendStream};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};

/// HTTP/3 unidirectional stream types.
pub const H3_STREAM_TYPE_CONTROL: u64 = 0x00;
pub const H3_STREAM_TYPE_WEBTRANSPORT_UNI: u64 = 0x54;

/// WebTransport bidirectional stream prefix type.
pub const WT_BIDI_STREAM_TYPE: u64 = 0x41;

/// HTTP/3 frame types.
pub const H3_FRAME_HEADERS: u64 = 0x01;
pub const H3_FRAME_SETTINGS: u64 = 0x04;

/// HTTP/3 WebTransport & Extended CONNECT SETTINGS IDs.
pub const SETTINGS_ENABLE_CONNECT_PROTOCOL: u64 = 0x08;
pub const SETTINGS_H3_DATAGRAM: u64 = 0x33;
pub const SETTINGS_ENABLE_WEBTRANSPORT: u64 = 0x2b60_3742;
pub const SETTINGS_WEBTRANSPORT_MAX_SESSIONS: u64 = 0xc671_706a;

/// Encodes an RFC 9000 variable-length integer (`0..2^62`).
pub fn encode_varint(val: u64, out: &mut Vec<u8>) {
    if val < 64 {
        out.push(val as u8);
    } else if val < 16_384 {
        let v = (val as u16) | 0x4000;
        out.extend_from_slice(&v.to_be_bytes());
    } else if val < 1_073_741_824 {
        let v = (val as u32) | 0x8000_0000;
        out.extend_from_slice(&v.to_be_bytes());
    } else {
        let v = val | 0xC000_0000_0000_0000;
        out.extend_from_slice(&v.to_be_bytes());
    }
}

/// Decodes one RFC 9000 variable-length integer from `bytes`, returning `(value, bytes_consumed)`.
pub fn decode_varint(bytes: &[u8]) -> CoreResult<(u64, usize)> {
    let Some(&first) = bytes.first() else {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "h3-varint",
            "empty varint slice",
        ));
    };
    let len = 1_usize << (first >> 6);
    if bytes.len() < len {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "h3-varint",
            "truncated varint",
        ));
    }
    let mut val = u64::from(first & 0x3F);
    for &b in &bytes[1..len] {
        val = (val << 8) | u64::from(b);
    }
    Ok((val, len))
}

/// Reads one RFC 9000 variable-length integer asynchronously from a `quinn::RecvStream`.
pub async fn read_varint_async(recv: &mut RecvStream) -> CoreResult<u64> {
    let mut first = [0_u8; 1];
    recv.read_exact(&mut first).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "h3-varint",
            format!("varint first byte read failed: {e}"),
        )
    })?;
    let len = 1_usize << (first[0] >> 6);
    let mut buf = [0_u8; 8];
    buf[0] = first[0];
    if len > 1 {
        recv.read_exact(&mut buf[1..len]).await.map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-varint",
                format!("varint trailing bytes read failed: {e}"),
            )
        })?;
    }
    let (v, _) = decode_varint(&buf[..len])?;
    Ok(v)
}

/// Builds an HTTP/3 Control Stream payload containing `H3_STREAM_TYPE_CONTROL` + `SETTINGS`.
#[must_use]
pub fn encode_h3_control_settings(max_sessions: u64) -> Vec<u8> {
    let mut settings_body = Vec::with_capacity(32);
    for (k, v) in [
        (SETTINGS_ENABLE_CONNECT_PROTOCOL, 1_u64),
        (SETTINGS_H3_DATAGRAM, 1_u64),
        (SETTINGS_ENABLE_WEBTRANSPORT, 1_u64),
        (SETTINGS_WEBTRANSPORT_MAX_SESSIONS, max_sessions.max(1)),
    ] {
        encode_varint(k, &mut settings_body);
        encode_varint(v, &mut settings_body);
    }
    let mut out = Vec::with_capacity(16 + settings_body.len());
    encode_varint(H3_STREAM_TYPE_CONTROL, &mut out);
    encode_varint(H3_FRAME_SETTINGS, &mut out);
    encode_varint(settings_body.len() as u64, &mut out);
    out.extend_from_slice(&settings_body);
    out
}

/// Encodes a minimal QPACK literal `HEADERS` frame (Required Insert Count = 0, Delta Base = 0).
#[must_use]
pub fn encode_qpack_headers_frame(headers: &[(&str, &str)]) -> Vec<u8> {
    let mut block = Vec::with_capacity(128);
    // QPACK field section prefix: RIC=0, Delta Base=0
    block.push(0x00);
    block.push(0x00);
    for &(name, value) in headers {
        // RFC 9204 §4.5.6 Literal Field Line with Literal Name (001 N H NameLen(3+))
        encode_qpack_prefixed_int(0x20, 3, name.len() as u64, &mut block);
        block.extend_from_slice(name.as_bytes());
        // Value string (H=0, ValueLen(7+))
        encode_qpack_prefixed_int(0x00, 7, value.len() as u64, &mut block);
        block.extend_from_slice(value.as_bytes());
    }
    let mut frame = Vec::with_capacity(16 + block.len());
    encode_varint(H3_FRAME_HEADERS, &mut frame);
    encode_varint(block.len() as u64, &mut frame);
    frame.extend_from_slice(&block);
    frame
}

/// Decodes a QPACK literal `HEADERS` payload into `(name, value)` pairs.
pub fn decode_qpack_literal_headers(block: &[u8]) -> CoreResult<Vec<(String, String)>> {
    if block.len() < 2 {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "h3-qpack",
            "short QPACK header block",
        ));
    }
    let mut pos = 2_usize; // skip RIC + Delta Base
    let mut out = Vec::new();
    while pos < block.len() {
        let (name_len, consumed_n) = decode_qpack_prefixed_int(&block[pos..], 3)?;
        pos += consumed_n;
        let name_end = pos.saturating_add(name_len as usize);
        if name_end > block.len() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-qpack",
                "truncated QPACK header name",
            ));
        }
        let name = String::from_utf8(block[pos..name_end].to_vec()).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-qpack",
                "non-UTF8 QPACK header name",
            )
        })?;
        pos = name_end;

        let (val_len, consumed_v) = decode_qpack_prefixed_int(&block[pos..], 7)?;
        pos += consumed_v;
        let val_end = pos.saturating_add(val_len as usize);
        if val_end > block.len() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-qpack",
                "truncated QPACK header value",
            ));
        }
        let val = String::from_utf8(block[pos..val_end].to_vec()).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-qpack",
                "non-UTF8 QPACK header value",
            )
        })?;
        pos = val_end;
        out.push((name.to_ascii_lowercase(), val));
    }
    Ok(out)
}

fn encode_qpack_prefixed_int(prefix_bits: u8, prefix_len: u8, mut val: u64, out: &mut Vec<u8>) {
    let max_prefix = (1_u64 << prefix_len) - 1;
    if val < max_prefix {
        out.push(prefix_bits | (val as u8));
    } else {
        out.push(prefix_bits | (max_prefix as u8));
        val -= max_prefix;
        while val >= 128 {
            out.push(((val as u8) & 0x7F) | 0x80);
            val >>= 7;
        }
        out.push(val as u8);
    }
}

fn decode_qpack_prefixed_int(bytes: &[u8], prefix_len: u8) -> CoreResult<(u64, usize)> {
    let Some(&first) = bytes.first() else {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "h3-qpack",
            "empty QPACK integer",
        ));
    };
    let mask = ((1_u16 << prefix_len) - 1) as u8;
    let mut val = u64::from(first & mask);
    if val < u64::from(mask) {
        return Ok((val, 1));
    }
    let mut shift = 0_u32;
    let mut idx = 1_usize;
    loop {
        let Some(&b) = bytes.get(idx) else {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-qpack",
                "truncated QPACK varint",
            ));
        };
        idx += 1;
        val = val.saturating_add(u64::from(b & 0x7F) << shift);
        if (b & 0x80) == 0 {
            return Ok((val, idx));
        }
        shift = shift.saturating_add(7);
        if shift > 56 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "h3-qpack",
                "QPACK integer overflow",
            ));
        }
    }
}

/// Active HTTP/3 WebTransport session established via `Extended CONNECT :protocol=webtransport`.
pub struct EstablishedWebTransportSession {
    pub session_id: u64,
    pub path: String,
    pub _connect_send: SendStream,
    pub _connect_recv: RecvStream,
    pub _control_send: SendStream,
}

impl EstablishedWebTransportSession {
    #[must_use]
    pub const fn quarter_stream_id(&self) -> u64 {
        self.session_id / 4
    }

    /// Wraps a `tv-rt/v1` datagram with HTTP/3 WebTransport `quarter_stream_id` prefix.
    #[must_use]
    pub fn wrap_datagram(&self, payload: &[u8]) -> Bytes {
        let mut buf = Vec::with_capacity(8 + payload.len());
        encode_varint(self.quarter_stream_id(), &mut buf);
        buf.extend_from_slice(payload);
        Bytes::from(buf)
    }

    /// Unwraps an HTTP/3 WebTransport datagram verifying matching `quarter_stream_id`.
    pub fn unwrap_datagram<'a>(&self, raw: &'a [u8]) -> CoreResult<&'a [u8]> {
        let (qsid, consumed) = decode_varint(raw)?;
        if qsid != self.quarter_stream_id() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "webtransport-dgram",
                format!(
                    "quarter_stream_id mismatch: got {qsid}, expected {}",
                    self.quarter_stream_id()
                ),
            ));
        }
        Ok(&raw[consumed..])
    }
}

/// Server-side HTTP/3 WebTransport handshake (`SETTINGS` + `Extended CONNECT :protocol=webtransport`).
pub async fn accept_webtransport_session(
    conn: &Connection,
    max_sessions: u64,
    auth_verifier: Option<&(dyn Fn(&str) -> bool + Send + Sync)>,
) -> CoreResult<EstablishedWebTransportSession> {
    // 1. Send server HTTP/3 Control Stream SETTINGS
    let mut ctrl_send = conn.open_uni().await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("failed to open H3 control stream: {e}"),
        )
    })?;
    let settings_bytes = encode_h3_control_settings(max_sessions);
    ctrl_send.write_all(&settings_bytes).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("failed to write H3 SETTINGS: {e}"),
        )
    })?;

    // 2. Accept the Extended CONNECT request BiDi stream
    let (mut connect_send, mut connect_recv) = conn.accept_bi().await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("failed to accept H3 CONNECT stream: {e}"),
        )
    })?;
    let session_id = connect_send.id().index() * 4; // Client BiDi stream ID = 4*k

    let frame_type = read_varint_async(&mut connect_recv).await?;
    let frame_len = read_varint_async(&mut connect_recv).await? as usize;
    if frame_type != H3_FRAME_HEADERS || frame_len > 65_536 {
        return Err(CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("expected H3 HEADERS frame (0x01), got 0x{frame_type:x}"),
        ));
    }
    let mut hdr_buf = vec![0_u8; frame_len];
    connect_recv.read_exact(&mut hdr_buf).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("failed to read H3 HEADERS payload: {e}"),
        )
    })?;
    let headers = decode_qpack_literal_headers(&hdr_buf)?;
    let find_hdr = |k: &str| -> Option<&str> {
        headers
            .iter()
            .find(|(name, _)| name == k)
            .map(|(_, v)| v.as_str())
    };

    let method = find_hdr(":method").unwrap_or("");
    let protocol = find_hdr(":protocol").unwrap_or("");
    let path = find_hdr(":path").unwrap_or("");

    if method != "CONNECT" || !protocol.eq_ignore_ascii_case("webtransport") {
        let resp = encode_qpack_headers_frame(&[(":status", "400")]);
        let _ = connect_send.write_all(&resp).await;
        return Err(CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            "expected Extended CONNECT with :protocol=webtransport",
        ));
    }
    if !path.starts_with("/v1/realtime/wt") {
        let resp = encode_qpack_headers_frame(&[(":status", "404")]);
        let _ = connect_send.write_all(&resp).await;
        return Err(CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("unknown WebTransport path `{path}`"),
        ));
    }
    if let Some(verify) = auth_verifier {
        let auth_raw = find_hdr("authorization").unwrap_or("");
        let token = auth_raw
            .strip_prefix("Bearer ")
            .or_else(|| auth_raw.strip_prefix("bearer "))
            .unwrap_or(auth_raw)
            .trim();
        if !verify(token) {
            let resp = encode_qpack_headers_frame(&[(":status", "401")]);
            let _ = connect_send.write_all(&resp).await;
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "webtransport-h3",
                "unauthorized WebTransport session",
            ));
        }
    }

    // 3. Respond with HTTP/3 200 OK keeping CONNECT stream open as WebTransport session anchor!
    let ok_resp = encode_qpack_headers_frame(&[
        (":status", "200"),
        ("sec-webtransport-http3-draft", "draft02"),
    ]);
    connect_send.write_all(&ok_resp).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-h3",
            format!("failed to send H3 200 OK: {e}"),
        )
    })?;

    Ok(EstablishedWebTransportSession {
        session_id,
        path: path.to_string(),
        _connect_send: connect_send,
        _connect_recv: connect_recv,
        _control_send: ctrl_send,
    })
}

/// Client-side HTTP/3 WebTransport handshake (`SETTINGS` + `Extended CONNECT :protocol=webtransport`).
pub async fn connect_webtransport_session(
    conn: &Connection,
    authority: &str,
    path: &str,
    bearer_token: Option<&str>,
) -> CoreResult<EstablishedWebTransportSession> {
    // 1. Send client HTTP/3 Control Stream SETTINGS
    let mut ctrl_send = conn.open_uni().await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-client",
            format!("failed to open H3 control stream: {e}"),
        )
    })?;
    let settings_bytes = encode_h3_control_settings(16);
    ctrl_send.write_all(&settings_bytes).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-client",
            format!("failed to write client H3 SETTINGS: {e}"),
        )
    })?;

    // 2. Open Extended CONNECT BiDi stream
    let (mut connect_send, mut connect_recv) = conn.open_bi().await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-client",
            format!("failed to open H3 CONNECT stream: {e}"),
        )
    })?;
    let session_id = connect_send.id().index() * 4;

    let auth_header = bearer_token.map(|t| format!("Bearer {t}"));
    let mut hdrs: Vec<(&str, &str)> = vec![
        (":method", "CONNECT"),
        (":protocol", "webtransport"),
        (":scheme", "https"),
        (":authority", authority),
        (":path", path),
    ];
    if let Some(ref ah) = auth_header {
        hdrs.push(("authorization", ah.as_str()));
    }
    let req_bytes = encode_qpack_headers_frame(&hdrs);
    connect_send.write_all(&req_bytes).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-client",
            format!("failed to write H3 Extended CONNECT: {e}"),
        )
    })?;

    // 3. Read server HEADERS response (:status == 200)
    let frame_type = read_varint_async(&mut connect_recv).await?;
    let frame_len = read_varint_async(&mut connect_recv).await? as usize;
    if frame_type != H3_FRAME_HEADERS || frame_len > 65_536 {
        return Err(CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-client",
            "expected H3 HEADERS response",
        ));
    }
    let mut resp_buf = vec![0_u8; frame_len];
    connect_recv.read_exact(&mut resp_buf).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "webtransport-client",
            format!("failed to read H3 HEADERS response: {e}"),
        )
    })?;
    let resp_hdrs = decode_qpack_literal_headers(&resp_buf)?;
    let status = resp_hdrs
        .iter()
        .find(|(k, _)| k == ":status")
        .map_or("", |(_, v)| v.as_str());
    if status != "200" {
        let code = if status == "401" || status == "403" {
            RealtimeErrorCode::UnauthorizedSession
        } else {
            RealtimeErrorCode::HandshakeFailed
        };
        return Err(CoreError::realtime(
            code,
            "webtransport-client",
            format!("WebTransport CONNECT rejected with HTTP/3 status {status}"),
        ));
    }

    Ok(EstablishedWebTransportSession {
        session_id,
        path: path.to_string(),
        _connect_send: connect_send,
        _connect_recv: connect_recv,
        _control_send: ctrl_send,
    })
}

/// Writes the WebTransport BiDi stream header (`0x41 + session_id`).
pub async fn write_wt_bidi_prefix(send: &mut SendStream, session_id: u64) -> CoreResult<()> {
    let mut buf = Vec::with_capacity(16);
    encode_varint(WT_BIDI_STREAM_TYPE, &mut buf);
    encode_varint(session_id, &mut buf);
    send.write_all(&buf).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "webtransport-bidi",
            format!("failed to write WT BiDi prefix: {e}"),
        )
    })
}

/// Writes the WebTransport Uni stream header (`0x54 + session_id`).
pub async fn write_wt_uni_prefix(send: &mut SendStream, session_id: u64) -> CoreResult<()> {
    let mut buf = Vec::with_capacity(16);
    encode_varint(H3_STREAM_TYPE_WEBTRANSPORT_UNI, &mut buf);
    encode_varint(session_id, &mut buf);
    send.write_all(&buf).await.map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "webtransport-uni",
            format!("failed to write WT Uni prefix: {e}"),
        )
    })
}
