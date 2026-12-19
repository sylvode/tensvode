//! Pure `std::net` RFC 6455 WebSocket handshake, framing (masking, fragmentation, Ping/Pong,
//! Close, UTF-8 validation), and synchronous blocking WebSocket client (zero `tokio`, zero `unsafe`).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::Duration;

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_server_stream::base64_encode;

use crate::sha1::sha1_digest;

/// Official RFC 6455 §1.3 WebSocket handshake GUID.
pub const RFC6455_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Default maximum WebSocket message payload (`4 MiB`).
pub const MAX_WS_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// RFC 6455 frame opcodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WsOpcode {
    Continuation = 0x0,
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA,
}

impl WsOpcode {
    pub fn from_u8(raw: u8) -> CoreResult<Self> {
        match raw {
            0x0 => Ok(Self::Continuation),
            0x1 => Ok(Self::Text),
            0x2 => Ok(Self::Binary),
            0x8 => Ok(Self::Close),
            0x9 => Ok(Self::Ping),
            0xA => Ok(Self::Pong),
            _ => Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "rfc6455",
                format!("unsupported WebSocket opcode 0x{raw:x}"),
            )),
        }
    }

    #[must_use]
    pub const fn is_control(self) -> bool {
        matches!(self, Self::Close | Self::Ping | Self::Pong)
    }
}

/// High-level assembled RFC 6455 WebSocket message (post-defragmentation).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WsMessage {
    Text(String),
    Binary(Vec<u8>),
    Ping(Vec<u8>),
    Pong(Vec<u8>),
    Close { code: u16, reason: String },
}

/// Computes `Sec-WebSocket-Accept` from `Sec-WebSocket-Key` per RFC 6455 §4.2.2.
#[must_use]
pub fn compute_ws_accept_key(client_key: &str) -> String {
    let mut input = String::with_capacity(client_key.len() + RFC6455_GUID.len());
    input.push_str(client_key.trim());
    input.push_str(RFC6455_GUID);
    base64_encode(&sha1_digest(input.as_bytes()))
}

/// Validates HTTP WebSocket upgrade request headers and builds the `101 Switching Protocols` response.
pub fn build_ws_upgrade_response(
    headers: &HashMap<String, String>,
    preferred_subprotocols: &[&str],
) -> CoreResult<(String, Option<String>)> {
    let upgrade_ok = headers
        .get("upgrade")
        .is_some_and(|v| v.eq_ignore_ascii_case("websocket"));
    let conn_ok = headers
        .get("connection")
        .is_some_and(|v| v.to_ascii_lowercase().contains("upgrade"));
    let version_ok = headers
        .get("sec-websocket-version")
        .is_some_and(|v| v.trim() == "13");
    let client_key = headers
        .get("sec-websocket-key")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());

    if !upgrade_ok || !conn_ok || !version_ok {
        return Err(CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "rfc6455",
            "missing or invalid Upgrade/Connection/Sec-WebSocket-Version: 13 headers",
        ));
    }
    let Some(key) = client_key else {
        return Err(CoreError::realtime(
            RealtimeErrorCode::HandshakeFailed,
            "rfc6455",
            "missing Sec-WebSocket-Key header",
        ));
    };

    let selected_proto = headers.get("sec-websocket-protocol").and_then(|offered| {
        offered
            .split(',')
            .map(str::trim)
            .find(|tok| preferred_subprotocols.contains(tok))
            .map(ToOwned::to_owned)
    });

    let accept = compute_ws_accept_key(key);
    let mut resp = format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Accept: {accept}\r\n"
    );
    if let Some(ref proto) = selected_proto {
        resp.push_str("Sec-WebSocket-Protocol: ");
        resp.push_str(proto);
        resp.push_str("\r\n");
    }
    resp.push_str("\r\n");
    Ok((resp, selected_proto))
}

/// Reads one complete RFC 6455 message (handling multi-fragment Continuation reassembly, masking,
/// control frames, and strict protocol violation checks returning `73`).
pub fn read_ws_message(
    reader: &mut impl Read,
    expect_masked: bool,
    max_message_bytes: usize,
) -> CoreResult<WsMessage> {
    let mut fragmented_kind: Option<WsOpcode> = None;
    let mut assembled = Vec::new();

    loop {
        let mut head = [0_u8; 2];
        reader
            .read_exact(&mut head)
            .map_err(|e| CoreError::IoError(format!("WebSocket header read failed: {e}")))?;
        let fin = (head[0] & 0x80) != 0;
        let rsv = head[0] & 0x70;
        if rsv != 0 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "rfc6455",
                format!("non-zero WebSocket RSV bits: 0x{rsv:02x}"),
            ));
        }
        let opcode = WsOpcode::from_u8(head[0] & 0x0F)?;
        let masked = (head[1] & 0x80) != 0;
        if expect_masked && !masked {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "rfc6455",
                "RFC 6455 requires all client-to-server WebSocket frames to be masked",
            ));
        }
        if !expect_masked && masked {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "rfc6455",
                "RFC 6455 forbids masked server-to-client WebSocket frames",
            ));
        }

        let len_tag = head[1] & 0x7F;
        let payload_len: usize = match len_tag {
            0..=125 => usize::from(len_tag),
            126 => {
                let mut ext = [0_u8; 2];
                reader.read_exact(&mut ext).map_err(|e| {
                    CoreError::IoError(format!("WebSocket 16-bit len read failed: {e}"))
                })?;
                usize::from(u16::from_be_bytes(ext))
            }
            127 => {
                let mut ext = [0_u8; 8];
                reader.read_exact(&mut ext).map_err(|e| {
                    CoreError::IoError(format!("WebSocket 64-bit len read failed: {e}"))
                })?;
                let len_u64 = u64::from_be_bytes(ext);
                if (len_u64 & (1_u64 << 63)) != 0 {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "rfc6455",
                        "WebSocket 64-bit length MSB must be 0",
                    ));
                }
                usize::try_from(len_u64).map_err(|_| {
                    CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "rfc6455",
                        "WebSocket payload length overflows usize",
                    )
                })?
            }
            _ => unreachable!(),
        };

        if opcode.is_control() {
            if !fin || payload_len > 125 {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "rfc6455",
                    "WebSocket control frames must not be fragmented or exceed 125 bytes",
                ));
            }
        }
        if assembled.len().saturating_add(payload_len) > max_message_bytes {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "rfc6455",
                format!("WebSocket message size exceeds limit {max_message_bytes} bytes"),
            ));
        }

        let mask_key = if masked {
            let mut key = [0_u8; 4];
            reader
                .read_exact(&mut key)
                .map_err(|e| CoreError::IoError(format!("WebSocket mask key read failed: {e}")))?;
            Some(key)
        } else {
            None
        };

        let mut payload = vec![0_u8; payload_len];
        if payload_len > 0 {
            reader
                .read_exact(&mut payload)
                .map_err(|e| CoreError::IoError(format!("WebSocket payload read failed: {e}")))?;
            if let Some(key) = mask_key {
                for (i, byte) in payload.iter_mut().enumerate() {
                    *byte ^= key[i & 3];
                }
            }
        }

        match opcode {
            WsOpcode::Ping => return Ok(WsMessage::Ping(payload)),
            WsOpcode::Pong => return Ok(WsMessage::Pong(payload)),
            WsOpcode::Close => {
                let (code, reason) = if payload.len() >= 2 {
                    let code = u16::from_be_bytes([payload[0], payload[1]]);
                    let reason = String::from_utf8(payload[2..].to_vec()).map_err(|_| {
                        CoreError::realtime(
                            RealtimeErrorCode::FrameProtocolViolation,
                            "rfc6455",
                            "invalid UTF-8 in WebSocket Close reason",
                        )
                    })?;
                    (code, reason)
                } else {
                    (1000, String::new())
                };
                return Ok(WsMessage::Close { code, reason });
            }
            WsOpcode::Text | WsOpcode::Binary => {
                if fragmented_kind.is_some() {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "rfc6455",
                        "interleaved data opcode during unfinished fragmented message",
                    ));
                }
                if fin {
                    return finalize_data_message(opcode, payload);
                }
                fragmented_kind = Some(opcode);
                assembled.extend_from_slice(&payload);
            }
            WsOpcode::Continuation => {
                let Some(kind) = fragmented_kind else {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "rfc6455",
                        "unexpected WebSocket Continuation frame without initial fragment",
                    ));
                };
                assembled.extend_from_slice(&payload);
                if fin {
                    return finalize_data_message(kind, assembled);
                }
            }
        }
    }
}

fn finalize_data_message(opcode: WsOpcode, data: Vec<u8>) -> CoreResult<WsMessage> {
    match opcode {
        WsOpcode::Text => {
            let text = String::from_utf8(data).map_err(|_| {
                CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "rfc6455",
                    "WebSocket Text frame contains invalid UTF-8",
                )
            })?;
            Ok(WsMessage::Text(text))
        }
        WsOpcode::Binary => Ok(WsMessage::Binary(data)),
        _ => Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "rfc6455",
            "invalid data opcode",
        )),
    }
}

/// Writes one RFC 6455 WebSocket frame (single fragment or explicit `fin` flag).
pub fn write_ws_frame(
    writer: &mut impl Write,
    opcode: WsOpcode,
    payload: &[u8],
    fin: bool,
    mask: Option<[u8; 4]>,
) -> CoreResult<()> {
    let b0 = (if fin { 0x80 } else { 0x00 }) | (opcode as u8);
    let mask_bit = if mask.is_some() { 0x80 } else { 0x00 };
    let mut header = Vec::with_capacity(14);
    header.push(b0);
    if payload.len() <= 125 {
        header.push(mask_bit | (payload.len() as u8));
    } else if payload.len() <= u16::MAX as usize {
        header.push(mask_bit | 126);
        header.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        header.push(mask_bit | 127);
        header.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    if let Some(key) = mask {
        header.extend_from_slice(&key);
    }
    writer
        .write_all(&header)
        .map_err(|e| CoreError::IoError(format!("WebSocket header write failed: {e}")))?;

    if let Some(key) = mask {
        let mut masked = Vec::with_capacity(payload.len());
        for (i, &b) in payload.iter().enumerate() {
            masked.push(b ^ key[i & 3]);
        }
        writer.write_all(&masked).map_err(|e| {
            CoreError::IoError(format!("WebSocket masked payload write failed: {e}"))
        })?;
    } else if !payload.is_empty() {
        writer
            .write_all(payload)
            .map_err(|e| CoreError::IoError(format!("WebSocket payload write failed: {e}")))?;
    }
    writer
        .flush()
        .map_err(|e| CoreError::IoError(format!("WebSocket flush failed: {e}")))?;
    Ok(())
}

/// Writes an RFC 6455 Close frame with status code and UTF-8 reason.
pub fn write_ws_close(
    writer: &mut impl Write,
    code: u16,
    reason: &str,
    mask: Option<[u8; 4]>,
) -> CoreResult<()> {
    let mut payload = Vec::with_capacity(2 + reason.len().min(123));
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(&reason.as_bytes()[..reason.len().min(123)]);
    write_ws_frame(writer, WsOpcode::Close, &payload, true, mask)
}

/// Pure `std::net::TcpStream` synchronous RFC 6455 WebSocket client (for tests & `tv bench realtime`).
///
/// Retains the [`BufReader`] used during the HTTP 101 upgrade handshake so any immediately-coalesced
/// server WebSocket frames (such as `SessionReady` arriving in the same TCP segment as `101`) are
/// never lost.
pub struct WsClientStream {
    reader: BufReader<TcpStream>,
    mask_seq: u32,
}

impl WsClientStream {
    /// Connects to `host_port` (e.g. `"127.0.0.1:8080"`), performs RFC 6455 upgrade on `path`
    /// (e.g. `"/v1/realtime"`), and validates `101 Switching Protocols` + `Sec-WebSocket-Accept`.
    pub fn connect(
        host_port: &str,
        path: &str,
        bearer_token: Option<&str>,
        subprotocol: Option<&str>,
    ) -> CoreResult<Self> {
        let mut stream = TcpStream::connect(host_port)
            .map_err(|e| CoreError::IoError(format!("WS TCP connect failed: {e}")))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

        let client_key = "dGhlIHNhbXBsZSBub25jZQ==";
        let expected_accept = compute_ws_accept_key(client_key);
        let mut req = format!(
            "GET {path} HTTP/1.1\r\n\
             Host: {host_port}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {client_key}\r\n\
             Sec-WebSocket-Version: 13\r\n"
        );
        if let Some(tok) = bearer_token {
            req.push_str("Authorization: Bearer ");
            req.push_str(tok);
            req.push_str("\r\n");
        }
        if let Some(proto) = subprotocol {
            req.push_str("Sec-WebSocket-Protocol: ");
            req.push_str(proto);
            req.push_str("\r\n");
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| CoreError::IoError(format!("WS upgrade write failed: {e}")))?;
        stream
            .flush()
            .map_err(|e| CoreError::IoError(format!("WS upgrade flush failed: {e}")))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        let n = reader
            .read_line(&mut status_line)
            .map_err(|e| CoreError::IoError(format!("WS status read failed: {e}")))?;
        if n == 0 || !status_line.contains(" 101 ") {
            return Err(CoreError::realtime(
                if status_line.contains(" 401 ") || status_line.contains(" 403 ") {
                    RealtimeErrorCode::UnauthorizedSession
                } else {
                    RealtimeErrorCode::HandshakeFailed
                },
                "ws-client",
                format!("WebSocket upgrade rejected: {}", status_line.trim()),
            ));
        }
        let mut accept_ok = false;
        loop {
            let mut line = String::new();
            let k = reader
                .read_line(&mut line)
                .map_err(|e| CoreError::IoError(format!("WS header read failed: {e}")))?;
            if k == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((name, val)) = line.split_once(':')
                && name.trim().eq_ignore_ascii_case("sec-websocket-accept")
                && val.trim() == expected_accept
            {
                accept_ok = true;
            }
        }
        if !accept_ok {
            return Err(CoreError::realtime(
                RealtimeErrorCode::HandshakeFailed,
                "ws-client",
                "server Sec-WebSocket-Accept mismatch",
            ));
        }

        Ok(Self {
            reader,
            mask_seq: 0x1357_9BDF,
        })
    }

    fn next_mask(&mut self) -> [u8; 4] {
        self.mask_seq = self
            .mask_seq
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.mask_seq.to_be_bytes()
    }

    pub fn send_text(&mut self, text: &str) -> CoreResult<()> {
        let mask = self.next_mask();
        write_ws_frame(
            self.reader.get_mut(),
            WsOpcode::Text,
            text.as_bytes(),
            true,
            Some(mask),
        )
    }

    pub fn send_binary(&mut self, data: &[u8]) -> CoreResult<()> {
        let mask = self.next_mask();
        write_ws_frame(
            self.reader.get_mut(),
            WsOpcode::Binary,
            data,
            true,
            Some(mask),
        )
    }

    pub fn send_fragmented_binary(&mut self, part1: &[u8], part2: &[u8]) -> CoreResult<()> {
        let m1 = self.next_mask();
        let m2 = self.next_mask();
        write_ws_frame(
            self.reader.get_mut(),
            WsOpcode::Binary,
            part1,
            false,
            Some(m1),
        )?;
        write_ws_frame(
            self.reader.get_mut(),
            WsOpcode::Continuation,
            part2,
            true,
            Some(m2),
        )
    }

    pub fn send_ping(&mut self, payload: &[u8]) -> CoreResult<()> {
        let mask = self.next_mask();
        write_ws_frame(
            self.reader.get_mut(),
            WsOpcode::Ping,
            payload,
            true,
            Some(mask),
        )
    }

    pub fn send_raw_unmasked(&mut self, opcode: WsOpcode, payload: &[u8]) -> CoreResult<()> {
        write_ws_frame(self.reader.get_mut(), opcode, payload, true, None)
    }

    pub fn recv_message(&mut self) -> CoreResult<WsMessage> {
        read_ws_message(&mut self.reader, false, MAX_WS_MESSAGE_BYTES)
    }

    pub fn close(&mut self) -> CoreResult<()> {
        let mask = self.next_mask();
        write_ws_close(self.reader.get_mut(), 1000, "normal", Some(mask))
    }

    pub fn set_read_timeout(&self, dur: Option<Duration>) -> CoreResult<()> {
        self.reader
            .get_ref()
            .set_read_timeout(dur)
            .map_err(|e| CoreError::IoError(e.to_string()))
    }
}
