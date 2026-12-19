//! `tv-rt/v1` 24-byte binary wire protocol codec, frame validation, and QUIC application codes.
//!
//! Wire layout (big-endian, fixed 24-byte header):
//! - `0..2`   : magic `[0x54, 0x56]` (`"TV"`)
//! - `2`      : version (`0x01`)
//! - `3`      : `frame_kind` (`0x01..=0x10`)
//! - `4..6`   : `flags: u16` (bits 0..=3 defined; bits 4..=15 MUST be 0)
//! - `6`      : `track_id` (`0=ctrl, 1=text/out, 2=audio_in, 3=video_in, 4=audio_out`)
//! - `7`      : `codec_id` (`0..=7`)
//! - `8..12`  : `seq: u32`
//! - `12..16` : `payload_len: u32`
//! - `16..24` : `pts_us: u64`

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_server_core::{
    DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES, DEFAULT_MAX_DATAGRAM_WIRE_BYTES,
    MAX_CONTROL_FRAME_PAYLOAD_BYTES, MAX_VIDEO_FRAME_PAYLOAD_BYTES,
};

/// Fixed binary header size in bytes.
pub const WIRE_HEADER_LEN: usize = 24;

/// Magic bytes identifying `tv-rt/v1` and raw binary TCP (`tv-tcp/v1`).
pub const WIRE_MAGIC: [u8; 2] = *b"TV";

/// Wire protocol version `1`.
pub const WIRE_VERSION_V1: u8 = 0x01;

/// Track IDs inside `tv-rt/v1`.
pub const TRACK_CONTROL: u8 = 0;
pub const TRACK_TEXT_OUT: u8 = 1;
pub const TRACK_AUDIO_IN: u8 = 2;
pub const TRACK_VIDEO_IN: u8 = 3;
pub const TRACK_AUDIO_OUT: u8 = 4;

/// Bit flags for `FrameHeader::flags`.
pub const FLAG_END_OF_TURN: u16 = 0x0001;
pub const FLAG_KEYFRAME: u16 = 0x0002;
pub const FLAG_URGENT_CTRL: u16 = 0x0004;
pub const FLAG_COMPRESSED: u16 = 0x0008;
pub const FLAG_RESERVED_MASK: u16 = !0x000F;

/// Canonical `tv-rt/v1` frame types (`0x01..=0x10` core + `0x11..=0x13` System-1 pre-judgment).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FrameKind {
    SessionInit = 0x01,
    SessionReady = 0x02,
    TextInputDelta = 0x03,
    AudioInputChunk = 0x04,
    VideoFrameChunk = 0x05,
    ControlInterrupt = 0x06,
    TextOutputDelta = 0x07,
    AudioOutputChunk = 0x08,
    ActionProposal = 0x09,
    ActionFeedback = 0x0A,
    Ping = 0x0B,
    Pong = 0x0C,
    ErrorFrame = 0x0D,
    SessionResume = 0x0E,
    ContextPressure = 0x0F,
    SessionClose = 0x10,
    /// Client -> Server ephemeral perception / ASR / AX tick (`frame_rev`) updating Zone C KV.
    StateTick = 0x11,
    /// Server -> Client Loop-1 System-1 JEV-MoR pre-judgment returned in `< 10 ms`.
    JevPreJudge = 0x12,
    /// Server -> Client 1-line-per-action streaming dispatch.
    ActionStreamLine = 0x13,
}

impl FrameKind {
    /// Decodes a wire byte into [`FrameKind`], failing closed with `73 (FrameProtocolViolation)`.
    pub fn from_u8(raw: u8) -> CoreResult<Self> {
        match raw {
            0x01 => Ok(Self::SessionInit),
            0x02 => Ok(Self::SessionReady),
            0x03 => Ok(Self::TextInputDelta),
            0x04 => Ok(Self::AudioInputChunk),
            0x05 => Ok(Self::VideoFrameChunk),
            0x06 => Ok(Self::ControlInterrupt),
            0x07 => Ok(Self::TextOutputDelta),
            0x08 => Ok(Self::AudioOutputChunk),
            0x09 => Ok(Self::ActionProposal),
            0x0A => Ok(Self::ActionFeedback),
            0x0B => Ok(Self::Ping),
            0x0C => Ok(Self::Pong),
            0x0D => Ok(Self::ErrorFrame),
            0x0E => Ok(Self::SessionResume),
            0x0F => Ok(Self::ContextPressure),
            0x10 => Ok(Self::SessionClose),
            0x11 => Ok(Self::StateTick),
            0x12 => Ok(Self::JevPreJudge),
            0x13 => Ok(Self::ActionStreamLine),
            _ => Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("unknown frame_kind 0x{raw:02x}"),
            )),
        }
    }

    /// Returns whether this frame requires valid UTF-8 (JSON or text payload).
    #[must_use]
    pub const fn requires_utf8_payload(self) -> bool {
        matches!(
            self,
            Self::SessionInit
                | Self::SessionReady
                | Self::TextInputDelta
                | Self::ControlInterrupt
                | Self::TextOutputDelta
                | Self::ActionProposal
                | Self::ActionFeedback
                | Self::ErrorFrame
                | Self::SessionResume
                | Self::ContextPressure
                | Self::SessionClose
                | Self::StateTick
                | Self::JevPreJudge
                | Self::ActionStreamLine
        )
    }

    /// Returns the hard payload byte limit for this frame category.
    #[must_use]
    pub const fn max_payload_bytes(self) -> usize {
        match self {
            Self::VideoFrameChunk => MAX_VIDEO_FRAME_PAYLOAD_BYTES,
            Self::AudioInputChunk | Self::AudioOutputChunk => MAX_CONTROL_FRAME_PAYLOAD_BYTES,
            _ => MAX_CONTROL_FRAME_PAYLOAD_BYTES,
        }
    }
}

/// Canonical `tv-rt/v1` media/control payload codecs (`0..=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CodecId {
    Utf8Json = 0,
    Pcm16_16k = 1,
    Pcm16_24k = 2,
    Opus20ms48k = 3,
    Rgb24Raw = 4,
    Jpeg = 5,
    Webp = 6,
    Png = 7,
}

impl CodecId {
    /// Decodes a wire byte into [`CodecId`], failing closed with `73 (FrameProtocolViolation)`.
    pub fn from_u8(raw: u8) -> CoreResult<Self> {
        match raw {
            0 => Ok(Self::Utf8Json),
            1 => Ok(Self::Pcm16_16k),
            2 => Ok(Self::Pcm16_24k),
            3 => Ok(Self::Opus20ms48k),
            4 => Ok(Self::Rgb24Raw),
            5 => Ok(Self::Jpeg),
            6 => Ok(Self::Webp),
            7 => Ok(Self::Png),
            _ => Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("unknown codec_id {raw}"),
            )),
        }
    }
}

/// Standard QUIC / WebTransport `STOP_SENDING`, `RESET_STREAM`, and `CONNECTION_CLOSE` codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum QuicAppCode {
    StopStaleFrame = 0x1001,
    StopBackpressure = 0x1002,
    CloseAuthFailed = 0x1003,
    CloseProtocolErr = 0x1004,
    CloseCapacity = 0x1005,
    CloseIdleTimeout = 0x1006,
    CloseNormal = 0x1007,
}

impl QuicAppCode {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self as u64
    }
}

/// Fixed 24-byte `tv-rt/v1` binary header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub kind: FrameKind,
    pub flags: u16,
    pub track_id: u8,
    pub codec_id: CodecId,
    pub seq: u32,
    pub payload_len: u32,
    pub pts_us: u64,
}

impl FrameHeader {
    /// Encodes the header into its canonical 24-byte big-endian wire representation.
    pub fn encode(&self) -> CoreResult<[u8; WIRE_HEADER_LEN]> {
        if (self.flags & FLAG_RESERVED_MASK) != 0 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("reserved flag bits set: 0x{:04x}", self.flags),
            ));
        }
        if (self.payload_len as usize) > self.kind.max_payload_bytes() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!(
                    "payload_len {} exceeds max {} for {:?}",
                    self.payload_len,
                    self.kind.max_payload_bytes(),
                    self.kind
                ),
            ));
        }
        let mut out = [0_u8; WIRE_HEADER_LEN];
        out[0..2].copy_from_slice(&WIRE_MAGIC);
        out[2] = WIRE_VERSION_V1;
        out[3] = self.kind as u8;
        out[4..6].copy_from_slice(&self.flags.to_be_bytes());
        out[6] = self.track_id;
        out[7] = self.codec_id as u8;
        out[8..12].copy_from_slice(&self.seq.to_be_bytes());
        out[12..16].copy_from_slice(&self.payload_len.to_be_bytes());
        out[16..24].copy_from_slice(&self.pts_us.to_be_bytes());
        Ok(out)
    }

    /// Decodes and validates a 24-byte `tv-rt/v1` header, rejecting bad magic, version,
    /// non-zero reserved flag bits, unknown kinds/codecs, or oversized payloads with `73`.
    pub fn decode(bytes: &[u8]) -> CoreResult<Self> {
        if bytes.len() < WIRE_HEADER_LEN {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("short header: {} < {WIRE_HEADER_LEN}", bytes.len()),
            ));
        }
        if bytes[0..2] != WIRE_MAGIC {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("invalid magic: {:02x} {:02x}", bytes[0], bytes[1]),
            ));
        }
        if bytes[2] != WIRE_VERSION_V1 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("unsupported wire version: {}", bytes[2]),
            ));
        }
        let kind = FrameKind::from_u8(bytes[3])?;
        let flags = u16::from_be_bytes([bytes[4], bytes[5]]);
        if (flags & FLAG_RESERVED_MASK) != 0 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("non-zero reserved flags: 0x{flags:04x}"),
            ));
        }
        let track_id = bytes[6];
        let codec_id = CodecId::from_u8(bytes[7])?;
        let seq = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let payload_len = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        if (payload_len as usize) > kind.max_payload_bytes() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!(
                    "payload_len {payload_len} exceeds max {} for {kind:?}",
                    kind.max_payload_bytes()
                ),
            ));
        }
        let pts_us = u64::from_be_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        Ok(Self {
            kind,
            flags,
            track_id,
            codec_id,
            seq,
            payload_len,
            pts_us,
        })
    }
}

/// Complete decoded `tv-rt/v1` wire frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WireFrame {
    pub header: FrameHeader,
    pub payload: Vec<u8>,
}

impl WireFrame {
    /// Builds a validated `WireFrame` with `payload_len` synchronized to `payload.len()`.
    pub fn new(
        kind: FrameKind,
        flags: u16,
        track_id: u8,
        codec_id: CodecId,
        seq: u32,
        pts_us: u64,
        payload: Vec<u8>,
    ) -> CoreResult<Self> {
        let payload_len = u32::try_from(payload.len()).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                "payload length overflows u32",
            )
        })?;
        let header = FrameHeader {
            kind,
            flags,
            track_id,
            codec_id,
            seq,
            payload_len,
            pts_us,
        };
        let _ = header.encode()?;
        if kind.requires_utf8_payload() && std::str::from_utf8(&payload).is_err() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("non-UTF8 payload on text/control frame {kind:?}"),
            ));
        }
        Ok(Self { header, payload })
    }

    /// Convenience builder for UTF-8 JSON/text frames.
    pub fn text(
        kind: FrameKind,
        flags: u16,
        track_id: u8,
        seq: u32,
        pts_us: u64,
        body: impl Into<String>,
    ) -> CoreResult<Self> {
        Self::new(
            kind,
            flags,
            track_id,
            CodecId::Utf8Json,
            seq,
            pts_us,
            body.into().into_bytes(),
        )
    }

    /// Encodes header + payload into contiguous bytes.
    pub fn encode(&self) -> CoreResult<Vec<u8>> {
        if self.payload.len() != (self.header.payload_len as usize) {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                "header.payload_len does not match payload.len()",
            ));
        }
        let hdr = self.header.encode()?;
        let mut buf = Vec::with_capacity(WIRE_HEADER_LEN + self.payload.len());
        buf.extend_from_slice(&hdr);
        buf.extend_from_slice(&self.payload);
        Ok(buf)
    }

    /// Encodes as an RFC 9221 QUIC Datagram enforcing `wire_len <= min(1150, peer_max_datagram_size)`.
    pub fn encode_datagram(&self, peer_max_datagram_size: Option<usize>) -> CoreResult<Vec<u8>> {
        let effective_wire_max = match peer_max_datagram_size {
            Some(peer_max) => DEFAULT_MAX_DATAGRAM_WIRE_BYTES.min(peer_max),
            None => DEFAULT_MAX_DATAGRAM_WIRE_BYTES,
        };
        let effective_payload_max = effective_wire_max.saturating_sub(WIRE_HEADER_LEN);
        if self.payload.len() > effective_payload_max
            || self.payload.len() > DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES
        {
            return Err(CoreError::realtime(
                RealtimeErrorCode::DatagramOversized,
                "tv-rt/v1/datagram",
                format!(
                    "datagram payload {} B exceeds effective safe limit {} B (wire cap {} B)",
                    self.payload.len(),
                    effective_payload_max.min(DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES),
                    effective_wire_max
                ),
            ));
        }
        self.encode()
    }

    /// Decodes a complete `WireFrame` from an exact byte slice (WebSocket binary message or QUIC Datagram).
    pub fn decode_exact(bytes: &[u8]) -> CoreResult<Self> {
        let header = FrameHeader::decode(bytes)?;
        let expected_total = WIRE_HEADER_LEN.saturating_add(header.payload_len as usize);
        if bytes.len() != expected_total {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!(
                    "frame length mismatch: got {} bytes, header expects {expected_total}",
                    bytes.len()
                ),
            ));
        }
        let payload = bytes[WIRE_HEADER_LEN..expected_total].to_vec();
        if header.kind.requires_utf8_payload() && std::str::from_utf8(&payload).is_err() {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                format!("invalid UTF-8 in {:?} payload", header.kind),
            ));
        }
        Ok(Self { header, payload })
    }

    /// Decodes a QUIC Datagram enforcing both `1150 B` MTU safety (`81`) and exact wire framing (`73`).
    pub fn decode_datagram(
        bytes: &[u8],
        peer_max_datagram_size: Option<usize>,
    ) -> CoreResult<Self> {
        let effective_wire_max = match peer_max_datagram_size {
            Some(peer_max) => DEFAULT_MAX_DATAGRAM_WIRE_BYTES.min(peer_max),
            None => DEFAULT_MAX_DATAGRAM_WIRE_BYTES,
        };
        if bytes.len() > effective_wire_max || bytes.len() > DEFAULT_MAX_DATAGRAM_WIRE_BYTES {
            return Err(CoreError::realtime(
                RealtimeErrorCode::DatagramOversized,
                "tv-rt/v1/datagram",
                format!(
                    "datagram wire size {} B exceeds cap {} B",
                    bytes.len(),
                    effective_wire_max
                ),
            ));
        }
        Self::decode_exact(bytes)
    }

    /// Returns the payload as `&str` if valid UTF-8.
    pub fn payload_as_str(&self) -> CoreResult<&str> {
        std::str::from_utf8(&self.payload).map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "tv-rt/v1",
                "payload is not valid UTF-8",
            )
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rt02_golden_vector_ping_header_matches_spec_verbatim() {
        let hdr = FrameHeader {
            kind: FrameKind::Ping,
            flags: FLAG_URGENT_CTRL,
            track_id: TRACK_CONTROL,
            codec_id: CodecId::Utf8Json,
            seq: 1,
            payload_len: 0,
            pts_us: 1_000_000,
        };
        let encoded = hdr.encode().unwrap();
        let expected: [u8; 24] = [
            0x54, 0x56, 0x01, 0x0b, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x42, 0x40,
        ];
        assert_eq!(encoded, expected);
        let decoded = FrameHeader::decode(&expected).unwrap();
        assert_eq!(decoded, hdr);
    }

    #[test]
    fn rt02_rejects_bad_magic_version_reserved_flags_and_oversized_datagram() {
        let mut raw = [0_u8; 24];
        raw[0..2].copy_from_slice(b"XX");
        assert_eq!(
            FrameHeader::decode(&raw).unwrap_err().realtime_code(),
            Some(RealtimeErrorCode::FrameProtocolViolation)
        );

        raw[0..2].copy_from_slice(b"TV");
        raw[2] = 0x02;
        raw[3] = 0x0B;
        assert_eq!(
            FrameHeader::decode(&raw).unwrap_err().realtime_code(),
            Some(RealtimeErrorCode::FrameProtocolViolation)
        );

        // Reserved flag bit 4 set -> error 73
        raw[2] = 0x01;
        raw[4..6].copy_from_slice(&0x0010_u16.to_be_bytes());
        assert_eq!(
            FrameHeader::decode(&raw).unwrap_err().realtime_code(),
            Some(RealtimeErrorCode::FrameProtocolViolation)
        );

        // Oversized datagram payload (1127 > 1126) -> error 81
        let big = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            1,
            0,
            vec![0xAA; 1127],
        )
        .unwrap();
        assert_eq!(
            big.encode_datagram(None).unwrap_err().realtime_code(),
            Some(RealtimeErrorCode::DatagramOversized)
        );

        // Tight peer max_datagram_size=600 -> rejects 600-byte payload with 81
        let mid = WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Opus20ms48k,
            2,
            0,
            vec![0xBB; 600],
        )
        .unwrap();
        assert_eq!(
            mid.encode_datagram(Some(600)).unwrap_err().realtime_code(),
            Some(RealtimeErrorCode::DatagramOversized)
        );
    }
}
