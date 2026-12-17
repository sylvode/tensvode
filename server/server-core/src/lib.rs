//! `tensvode-server-core` — Shared real-time streaming DTOs, transport capability descriptors,
//! 1M context baseline defaults, and `/health` telemetry schemas shared across `server-stream`,
//! `server-ws`, `server-quic`, `cli-infer`, and `cli-bench`.
//!
//! Strictly pure `std` + `serde` with zero `tokio` and zero `unsafe`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};

/// Default baseline context window for all realtime streaming sessions (`1M` tokens).
pub const DEFAULT_REALTIME_MAX_CONTEXT_TOKENS: usize = 1_048_576;

/// Initial dynamically-grown KV allocation per realtime session (`4K` tokens, grows on demand to `1M`).
pub const DEFAULT_REALTIME_INITIAL_KV_TOKENS: usize = 4_096;

/// Context pressure warning threshold (`85%` of active context ceiling).
pub const DEFAULT_CONTEXT_PRESSURE_RATIO: f32 = 0.85;

/// Safe cross-WAN IPv4/IPv6 QUIC Datagram wire size ceiling (`1,150 B` <= 1200 B QUIC MTU).
pub const DEFAULT_MAX_DATAGRAM_WIRE_BYTES: usize = 1_150;

/// Safe payload ceiling inside a `tv-rt/v1` 24-byte header QUIC Datagram (`1,150 - 24 = 1,126 B`).
pub const DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES: usize = 1_126;

/// Default maximum control frame payload (`256 KiB`).
pub const MAX_CONTROL_FRAME_PAYLOAD_BYTES: usize = 262_144;

/// Default maximum video frame payload (`2 MiB`).
pub const MAX_VIDEO_FRAME_PAYLOAD_BYTES: usize = 2_097_152;

/// Default hard memory ledger for DeltaNet/SSM/MTP state checkpoint rings (`512 MiB`).
pub const DEFAULT_MAX_CHECKPOINT_RING_MIB: usize = 512;

/// Default chunked prefill slice size (`512` tokens, configurable `256..=2048`).
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;

/// Default video/media frame staleness deadline (`250 ms`).
pub const DEFAULT_MAX_FRAME_STALENESS_MS: u64 = 250;

/// Default maximum concurrent realtime streaming sessions.
pub const DEFAULT_MAX_REALTIME_SESSIONS: usize = 16;

/// Default local self-signed Ed25519 certificate lifetime (`14` days max for WebTransport hash pinning).
pub const MAX_SELF_SIGNED_CERT_DAYS: u16 = 14;

/// Active media modalities negotiated for a realtime session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaModalityFlags {
    pub text_in: bool,
    pub text_out: bool,
    pub audio_in: bool,
    pub audio_out: bool,
    pub video_in: bool,
}

impl MediaModalityFlags {
    /// Text-only bidirectional streaming capabilities.
    #[must_use]
    pub const fn text_only() -> Self {
        Self {
            text_in: true,
            text_out: true,
            audio_in: false,
            audio_out: false,
            video_in: false,
        }
    }

    /// Full omni-modal (text + audio + video) streaming capabilities.
    #[must_use]
    pub const fn full_omni() -> Self {
        Self {
            text_in: true,
            text_out: true,
            audio_in: true,
            audio_out: true,
            video_in: true,
        }
    }
}

/// Transport protocol identifier reported in receipts, telemetry, and PRX trajectories.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RealtimeTransportKind {
    #[default]
    TcpWebSocket,
    TcpBinary,
    QuicNative,
    WebTransportH3,
    InProcess,
}

impl RealtimeTransportKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TcpWebSocket => "tcp_ws",
            Self::TcpBinary => "tcp_binary",
            Self::QuicNative => "quic_native",
            Self::WebTransportH3 => "webtransport_h3",
            Self::InProcess => "in_process",
        }
    }
}

/// Voice Activity Detection operating mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VadMode {
    #[default]
    None,
    ClientVad,
    ServerVad,
}

/// Rolling visual KV retention policy preventing silent 1M-context OOM in long desktop/video sessions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualRetentionPolicy {
    pub enabled: bool,
    pub max_active_visual_frames: usize,
    pub keep_anchor_keyframes: usize,
    pub pressure_trigger_ratio: f32,
}

impl Default for VisualRetentionPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            max_active_visual_frames: 12,
            keep_anchor_keyframes: 4,
            pressure_trigger_ratio: DEFAULT_CONTEXT_PRESSURE_RATIO,
        }
    }
}

/// Normalized `[0, 1000]` desktop/GUI action coordinate (Qwen-VL / Computer-Use standard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoordNorm1000 {
    pub x: u16,
    pub y: u16,
}

impl CoordNorm1000 {
    /// Constructs a validated normalized coordinate in `[0, 1000]`.
    pub fn new(x: u16, y: u16) -> CoreResult<Self> {
        if x > 1000 || y > 1000 {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "CoordNorm1000",
                format!("coordinate ({x}, {y}) exceeds [0, 1000] normalized range"),
            ));
        }
        Ok(Self { x, y })
    }

    /// Maps normalized `[0, 1000]` coordinates back to physical pixel coordinates.
    #[must_use]
    pub const fn to_pixels(self, width: u32, height: u32) -> (u32, u32) {
        let px = ((self.x as u64) * (width as u64) / 1000) as u32;
        let py = ((self.y as u64) * (height as u64) / 1000) as u32;
        (px, py)
    }
}

/// Optional PRX RSI trajectory tap configuration (`--trajectory-out`, `--record-media-debug`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryTapConfig {
    pub output_path: Option<PathBuf>,
    pub record_media_debug: bool,
    pub ring_capacity: usize,
}

impl TrajectoryTapConfig {
    /// Default bounded ring capacity (`1024` events).
    pub const DEFAULT_RING_CAPACITY: usize = 1024;

    #[must_use]
    pub fn with_path(path: PathBuf, record_media_debug: bool) -> Self {
        Self {
            output_path: Some(path),
            record_media_debug,
            ring_capacity: Self::DEFAULT_RING_CAPACITY,
        }
    }
}

/// Runtime realtime streaming configuration parsed from `tv serve` CLI flags.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeServeConfig {
    pub enable_ws: bool,
    pub enable_quic: bool,
    pub enable_webtransport: bool,
    pub quic_port: Option<u16>,
    pub quic_advertise_addr: Option<String>,
    pub ws_advertise_url: Option<String>,
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    pub max_realtime_sessions: usize,
    pub max_checkpoint_ring_mib: usize,
    pub prefill_chunk_tokens: usize,
    pub max_frame_staleness_ms: u64,
    pub max_context_tokens: usize,
    pub trajectory: TrajectoryTapConfig,
}

impl Default for RealtimeServeConfig {
    fn default() -> Self {
        Self {
            enable_ws: true,
            enable_quic: false,
            enable_webtransport: false,
            quic_port: None,
            quic_advertise_addr: None,
            ws_advertise_url: None,
            tls_cert: None,
            tls_key: None,
            max_realtime_sessions: DEFAULT_MAX_REALTIME_SESSIONS,
            max_checkpoint_ring_mib: DEFAULT_MAX_CHECKPOINT_RING_MIB,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
            max_frame_staleness_ms: DEFAULT_MAX_FRAME_STALENESS_MS,
            max_context_tokens: DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
            trajectory: TrajectoryTapConfig::default(),
        }
    }
}

impl RealtimeServeConfig {
    /// Validates bounds on chunked prefill, staleness deadline, and session limits.
    pub fn validate(&self) -> CoreResult<()> {
        if !(256..=2048).contains(&self.prefill_chunk_tokens) {
            return Err(CoreError::Config(
                "--prefill-chunk-tokens must be within 256..=2048",
            ));
        }
        if self.max_realtime_sessions == 0 {
            return Err(CoreError::Config("--max-realtime-sessions must be >= 1"));
        }
        if self.max_checkpoint_ring_mib == 0 {
            return Err(CoreError::Config("--max-checkpoint-ring-mib must be >= 1"));
        }
        if self.max_frame_staleness_ms == 0 {
            return Err(CoreError::Config("--max-frame-staleness-ms must be >= 1"));
        }
        Ok(())
    }
}

/// Realtime readiness fields merged into `GET /health` JSON (Spec §2.3).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeHealthStatus {
    pub tcp_ws_ready: bool,
    pub quic_udp_ready: bool,
    pub webtransport_ready: bool,
    pub tcp_port: u16,
    pub quic_port: Option<u16>,
    pub quic_advertise_addr: Option<String>,
    pub ws_advertise_url: Option<String>,
    pub cert_spki_sha256: Option<String>,
    pub cert_der_sha256: Option<String>,
    pub max_datagram_payload_bytes: usize,
    pub active_realtime_sessions: usize,
    pub max_realtime_sessions: usize,
}

impl RealtimeHealthStatus {
    /// Initializes a `/health` realtime status snapshot with spec defaults.
    #[must_use]
    pub fn new(tcp_port: u16, max_realtime_sessions: usize) -> Self {
        Self {
            tcp_ws_ready: true,
            quic_udp_ready: false,
            webtransport_ready: false,
            tcp_port,
            quic_port: None,
            quic_advertise_addr: None,
            ws_advertise_url: None,
            cert_spki_sha256: None,
            cert_der_sha256: None,
            max_datagram_payload_bytes: DEFAULT_MAX_DATAGRAM_PAYLOAD_BYTES,
            active_realtime_sessions: 0,
            max_realtime_sessions,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_1m_context_and_validates() {
        let cfg = RealtimeServeConfig::default();
        assert_eq!(cfg.max_context_tokens, 1_048_576);
        assert_eq!(cfg.prefill_chunk_tokens, 512);
        assert_eq!(cfg.max_checkpoint_ring_mib, 512);
        assert_eq!(cfg.max_frame_staleness_ms, 250);
        assert!(cfg.validate().is_ok());

        let bad = RealtimeServeConfig {
            prefill_chunk_tokens: 64,
            ..RealtimeServeConfig::default()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn coord_norm_1000_validates_and_projects_pixels() {
        let pt = CoordNorm1000::new(500, 250).expect("valid coord");
        assert_eq!(pt.to_pixels(1920, 1080), (960, 270));
        assert!(CoordNorm1000::new(1001, 0).is_err());
    }
}
