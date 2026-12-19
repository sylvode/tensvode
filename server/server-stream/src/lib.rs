//! `tensvode-server-stream` — Full-duplex real-time streaming protocol (`tv-rt/v1`), OpenAI
//! Realtime JSON compatibility layer, HMAC-SHA256 `ResumeToken`, `RealtimeSessionActor` state
//! machine, `DeadlineFrameQueue`, `PlaybackCursor`, `StaleFrameActionGuard`, PRX RSI
//! `RealtimeTrajectoryTap`, audio packetizer/PLC, and bounded-backpressure SSE channels.
//!
//! Strictly pure `std` + crypto/serde crates: zero `tokio`, zero `unsafe`.

pub mod actor;
pub mod openai_realtime;
pub mod opus_codec;
pub mod resume;
pub mod trajectory;
pub mod wire;

pub use actor::{
    ActionFeedbackPayload, ActionProposalPayload, DeadlineFrameQueue, PlaybackCursor,
    PlaybackTokenMark, RealtimeSessionActor, RealtimeSessionConfig, RealtimeTurnExecutor,
    RealtimeTurnParams, SessionPhase, SessionRegistry, StaleFrameActionGuard, StateTickOutcome,
};
pub use openai_realtime::{
    OpenAiClientEvent, base64_decode, base64_encode, openai_event_to_wire_frame,
    parse_openai_client_json, wire_frame_to_openai_json,
};
pub use opus_codec::{
    FRAME_SAMPLES_16K_20MS, FRAME_SAMPLES_24K_20MS, FRAME_SAMPLES_48K_20MS, StreamingAudioCodec,
    f32_to_pcm16_le, pcm16_le_to_f32,
};
pub use resume::{
    DEFAULT_RESUME_TOKEN_TTL_SECS, ResumeTokenClaims, ResumeTokenSigner, unix_timestamp_secs,
};
pub use trajectory::{
    PRX_TRAJECTORY_SCHEMA_V1, RealtimeTrajectoryTap, TrajectoryDatasetManifest, TrajectoryRecord,
    redact_sensitive_text, validate_non_holdout_path,
};
pub use wire::{
    CodecId, FLAG_COMPRESSED, FLAG_END_OF_TURN, FLAG_KEYFRAME, FLAG_RESERVED_MASK,
    FLAG_URGENT_CTRL, FrameHeader, FrameKind, QuicAppCode, TRACK_AUDIO_IN, TRACK_AUDIO_OUT,
    TRACK_CONTROL, TRACK_TEXT_OUT, TRACK_VIDEO_IN, WIRE_HEADER_LEN, WIRE_MAGIC, WIRE_VERSION_V1,
    WireFrame,
};

use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_runtime_cancel::CancellationToken;

/// Bounded-backpressure Server-Sent Events (SSE) producer paired with [`SseClientReceiver`].
pub struct SseProducer {
    tx: SyncSender<String>,
    cancel: CancellationToken,
}

/// Client receiver that immediately fires `CancellationToken::cancel` on drop/disconnect.
pub struct SseClientReceiver {
    rx: Receiver<String>,
    cancel: CancellationToken,
}

#[must_use]
pub fn bounded_sse_channel(max_buffered_events: usize) -> (SseProducer, SseClientReceiver) {
    let (tx, rx) = mpsc::sync_channel(max_buffered_events.max(1));
    let cancel = CancellationToken::new();
    (
        SseProducer {
            tx,
            cancel: cancel.clone(),
        },
        SseClientReceiver { rx, cancel },
    )
}

impl SseProducer {
    #[must_use]
    pub const fn cancel_token(&self) -> &CancellationToken {
        &self.cancel
    }

    /// Formats `data: <json>\n\n` and pushes with bounded backpressure; if client disconnected
    /// or buffer saturated under non-blocking check, cancels generation immediately!
    pub fn push_sse_data(&self, payload: &str) -> CoreResult<()> {
        let frame = format!("data: {payload}\n\n");
        match self.tx.try_send(frame) {
            Ok(()) => Ok(()),
            Err(TrySendError::Disconnected(_)) => {
                self.cancel.cancel(1);
                Err(CoreError::Cancelled(
                    "SSE client disconnected; sequence cancelled",
                ))
            }
            Err(TrySendError::Full(_)) => {
                Err(CoreError::ResourceExhausted("SSE backpressure buffer full"))
            }
        }
    }
}

impl SseClientReceiver {
    pub fn try_recv(&self) -> Option<String> {
        self.rx.try_recv().ok()
    }
}

impl Drop for SseClientReceiver {
    fn drop(&mut self) {
        self.cancel.cancel(1);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn dropping_sse_client_receiver_immediately_cancels_sequence_token() {
        let (prod, client) = bounded_sse_channel(2);
        assert!(prod.push_sse_data(r#"{"delta":"hi"}"#).is_ok());
        assert!(!prod.cancel_token().is_cancelled());

        drop(client);
        assert!(prod.cancel_token().is_cancelled());
        assert!(matches!(
            prod.push_sse_data(r#"{"delta":"more"}"#),
            Err(CoreError::Cancelled(_))
        ));
    }
}
