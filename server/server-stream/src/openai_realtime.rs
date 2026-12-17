//! Bidirectional OpenAI Realtime JSON <-> `tv-rt/v1` translator and zero-dependency base64 codec.
//!
//! Supports:
//! - Client -> Server: `session.update`, `input_audio_buffer.append`, `input_audio_buffer.commit`,
//!   `conversation.item.create`, `conversation.item.truncate`, `response.create`, `response.cancel`
//! - Server -> Client: `session.created`, `session.updated`, `response.created`,
//!   `response.text.delta`, `response.audio.delta`, `response.done`, `error`

use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};

use crate::wire::{
    CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind, TRACK_AUDIO_IN, TRACK_CONTROL,
    TRACK_TEXT_OUT, WireFrame,
};

/// Parsed OpenAI Realtime client event.
#[derive(Clone, Debug, PartialEq)]
pub enum OpenAiClientEvent {
    SessionUpdate(Value),
    InputAudioBufferAppend {
        pcm_bytes: Vec<u8>,
    },
    InputAudioBufferCommit,
    ConversationItemCreate {
        text: String,
    },
    ConversationItemTruncate {
        item_id: String,
        content_index: usize,
        audio_end_ms: u64,
    },
    ResponseCreate {
        modalities: Vec<String>,
        max_output_tokens: Option<usize>,
    },
    ResponseCancel,
}

/// Pure-Rust RFC 4648 standard Base64 encoder (zero dependencies, zero `unsafe`).
#[must_use]
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i];
        let b1 = if i + 1 < input.len() { input[i + 1] } else { 0 };
        let b2 = if i + 2 < input.len() { input[i + 2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if i + 1 < input.len() {
            out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(TABLE[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

/// Pure-Rust RFC 4648 standard Base64 decoder (ignores ASCII whitespace; rejects malformed input).
pub fn base64_decode(input: &str) -> CoreResult<Vec<u8>> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.len() % 4 != 0 {
        return Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "base64",
            "base64 input length must be a multiple of 4",
        ));
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks_exact(4) {
        let v0 = decode_b64_char(chunk[0])?;
        let v1 = decode_b64_char(chunk[1])?;
        out.push((v0 << 2) | (v1 >> 4));
        if chunk[2] != b'=' {
            let v2 = decode_b64_char(chunk[2])?;
            out.push((v1 << 4) | (v2 >> 2));
            if chunk[3] != b'=' {
                let v3 = decode_b64_char(chunk[3])?;
                out.push((v2 << 6) | v3);
            }
        } else if chunk[3] != b'=' {
            return Err(CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "base64",
                "invalid base64 padding",
            ));
        }
    }
    Ok(out)
}

fn decode_b64_char(b: u8) -> CoreResult<u8> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' | b'-' => Ok(62),
        b'/' | b'_' => Ok(63),
        _ => Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "base64",
            format!("invalid base64 byte 0x{b:02x}"),
        )),
    }
}

/// Parses an OpenAI Realtime client JSON message into a typed [`OpenAiClientEvent`].
pub fn parse_openai_client_json(raw: &str) -> CoreResult<OpenAiClientEvent> {
    let val: Value = serde_json::from_str(raw).map_err(|e| {
        CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "openai-realtime",
            format!("invalid JSON event: {e}"),
        )
    })?;
    let event_type = val.get("type").and_then(Value::as_str).ok_or_else(|| {
        CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "openai-realtime",
            "missing `type` field in OpenAI Realtime event",
        )
    })?;
    match event_type {
        "session.update" => Ok(OpenAiClientEvent::SessionUpdate(
            val.get("session").cloned().unwrap_or_else(|| json!({})),
        )),
        "input_audio_buffer.append" => {
            let b64 = val.get("audio").and_then(Value::as_str).ok_or_else(|| {
                CoreError::realtime(
                    RealtimeErrorCode::FrameProtocolViolation,
                    "openai-realtime",
                    "input_audio_buffer.append missing `audio` base64 field",
                )
            })?;
            let pcm_bytes = base64_decode(b64)?;
            Ok(OpenAiClientEvent::InputAudioBufferAppend { pcm_bytes })
        }
        "input_audio_buffer.commit" => Ok(OpenAiClientEvent::InputAudioBufferCommit),
        "conversation.item.create" => {
            let mut text = String::new();
            if let Some(arr) = val
                .pointer("/item/content")
                .and_then(Value::as_array)
            {
                for part in arr {
                    if let Some(t) = part.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                }
            } else if let Some(t) = val.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
            Ok(OpenAiClientEvent::ConversationItemCreate { text })
        }
        "conversation.item.truncate" => {
            let item_id = val
                .get("item_id")
                .and_then(Value::as_str)
                .unwrap_or("resp_current")
                .to_string();
            let content_index = val
                .get("content_index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let audio_end_ms = val
                .get("audio_end_ms")
                .and_then(Value::as_u64)
                .ok_or_else(|| {
                    CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "openai-realtime",
                        "conversation.item.truncate missing `audio_end_ms`",
                    )
                })?;
            Ok(OpenAiClientEvent::ConversationItemTruncate {
                item_id,
                content_index,
                audio_end_ms,
            })
        }
        "response.create" => {
            let modalities = val
                .pointer("/response/modalities")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_else(|| vec!["text".to_string()]);
            let max_output_tokens = val
                .pointer("/response/max_output_tokens")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            Ok(OpenAiClientEvent::ResponseCreate {
                modalities,
                max_output_tokens,
            })
        }
        "response.cancel" => Ok(OpenAiClientEvent::ResponseCancel),
        other => Err(CoreError::realtime(
            RealtimeErrorCode::FrameProtocolViolation,
            "openai-realtime",
            format!("unsupported OpenAI Realtime event type `{other}`"),
        )),
    }
}

/// Converts a parsed OpenAI Realtime client JSON event into a `tv-rt/v1` [`WireFrame`].
pub fn openai_event_to_wire_frame(
    event: &OpenAiClientEvent,
    seq: u32,
    pts_us: u64,
) -> CoreResult<WireFrame> {
    match event {
        OpenAiClientEvent::SessionUpdate(session_val) => WireFrame::text(
            FrameKind::SessionInit,
            0,
            TRACK_CONTROL,
            seq,
            pts_us,
            session_val.to_string(),
        ),
        OpenAiClientEvent::InputAudioBufferAppend { pcm_bytes } => WireFrame::new(
            FrameKind::AudioInputChunk,
            0,
            TRACK_AUDIO_IN,
            CodecId::Pcm16_24k,
            seq,
            pts_us,
            pcm_bytes.clone(),
        ),
        OpenAiClientEvent::InputAudioBufferCommit => WireFrame::new(
            FrameKind::AudioInputChunk,
            FLAG_END_OF_TURN,
            TRACK_AUDIO_IN,
            CodecId::Pcm16_24k,
            seq,
            pts_us,
            Vec::new(),
        ),
        OpenAiClientEvent::ConversationItemCreate { text } => WireFrame::text(
            FrameKind::TextInputDelta,
            0,
            TRACK_TEXT_OUT,
            seq,
            pts_us,
            text.clone(),
        ),
        OpenAiClientEvent::ConversationItemTruncate {
            item_id,
            content_index,
            audio_end_ms,
        } => {
            let body = json!({
                "op": "truncate",
                "item_id": item_id,
                "content_index": content_index,
                "audio_end_ms": audio_end_ms,
            })
            .to_string();
            WireFrame::text(
                FrameKind::ControlInterrupt,
                FLAG_URGENT_CTRL,
                TRACK_CONTROL,
                seq,
                pts_us,
                body,
            )
        }
        OpenAiClientEvent::ResponseCreate {
            modalities,
            max_output_tokens,
        } => {
            let body = json!({
                "op": "response.create",
                "modalities": modalities,
                "max_output_tokens": max_output_tokens,
            })
            .to_string();
            WireFrame::text(
                FrameKind::TextInputDelta,
                FLAG_END_OF_TURN,
                TRACK_TEXT_OUT,
                seq,
                pts_us,
                body,
            )
        }
        OpenAiClientEvent::ResponseCancel => WireFrame::text(
            FrameKind::ControlInterrupt,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            seq,
            pts_us,
            r#"{"op":"cancel"}"#,
        ),
    }
}

/// Converts a server-emitted `tv-rt/v1` [`WireFrame`] into an OpenAI Realtime JSON event string.
pub fn wire_frame_to_openai_json(frame: &WireFrame, rt_session_id: &str) -> CoreResult<String> {
    let val = match frame.header.kind {
        FrameKind::SessionReady => {
            let parsed: Value = serde_json::from_slice(&frame.payload).unwrap_or_else(|_| json!({}));
            json!({
                "type": "session.created",
                "session": {
                    "id": rt_session_id,
                    "details": parsed,
                }
            })
        }
        FrameKind::TextOutputDelta => {
            let delta = frame.payload_as_str()?;
            if (frame.header.flags & FLAG_END_OF_TURN) != 0 && delta.is_empty() {
                json!({
                    "type": "response.done",
                    "response": { "id": format!("resp_{}", frame.header.seq), "status": "completed" }
                })
            } else {
                json!({
                    "type": "response.text.delta",
                    "delta": delta,
                    "seq": frame.header.seq,
                    "pts_us": frame.header.pts_us,
                })
            }
        }
        FrameKind::AudioOutputChunk => {
            let b64 = base64_encode(&frame.payload);
            json!({
                "type": "response.audio.delta",
                "delta": b64,
                "seq": frame.header.seq,
                "pts_us": frame.header.pts_us,
            })
        }
        FrameKind::ErrorFrame => {
            let parsed: Value = serde_json::from_slice(&frame.payload)
                .unwrap_or_else(|_| json!({ "message": String::from_utf8_lossy(&frame.payload) }));
            json!({
                "type": "error",
                "error": parsed,
            })
        }
        FrameKind::ContextPressure => {
            let parsed: Value = serde_json::from_slice(&frame.payload).unwrap_or_else(|_| json!({}));
            json!({
                "type": "tensvode.context_pressure",
                "pressure": parsed,
            })
        }
        FrameKind::ActionProposal => {
            let parsed: Value = serde_json::from_slice(&frame.payload).unwrap_or_else(|_| json!({}));
            json!({
                "type": "tensvode.action_proposal",
                "proposal": parsed,
            })
        }
        FrameKind::ActionFeedback => {
            let parsed: Value = serde_json::from_slice(&frame.payload).unwrap_or_else(|_| json!({}));
            json!({
                "type": "tensvode.action_feedback",
                "feedback": parsed,
            })
        }
        FrameKind::Pong => json!({
            "type": "tensvode.pong",
            "seq": frame.header.seq,
            "pts_us": frame.header.pts_us,
        }),
        FrameKind::SessionClose => json!({
            "type": "session.closed",
            "session_id": rt_session_id,
        }),
        _ => json!({
            "type": "response.done",
            "seq": frame.header.seq,
        }),
    };
    Ok(val.to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn openai_realtime_roundtrip_audio_append_and_truncate() {
        let pcm = vec![0x01, 0x02, 0xFE, 0xFF, 0x10, 0x20];
        let b64 = base64_encode(&pcm);
        assert_eq!(base64_decode(&b64).unwrap(), pcm);

        let raw_append = format!(r#"{{"type":"input_audio_buffer.append","audio":"{b64}"}}"#);
        let ev = parse_openai_client_json(&raw_append).unwrap();
        let wire = openai_event_to_wire_frame(&ev, 7, 123_456).unwrap();
        assert_eq!(wire.header.kind, FrameKind::AudioInputChunk);
        assert_eq!(wire.payload, pcm);

        let raw_trunc = r#"{"type":"conversation.item.truncate","item_id":"item_1","content_index":0,"audio_end_ms":420}"#;
        let ev_t = parse_openai_client_json(raw_trunc).unwrap();
        let wire_t = openai_event_to_wire_frame(&ev_t, 8, 200_000).unwrap();
        assert_eq!(wire_t.header.kind, FrameKind::ControlInterrupt);
        assert_eq!(wire_t.header.flags, FLAG_URGENT_CTRL);

        let out_frame = WireFrame::text(FrameKind::TextOutputDelta, 0, TRACK_TEXT_OUT, 9, 300, "hi").unwrap();
        let out_json = wire_frame_to_openai_json(&out_frame, "rt_sess_1").unwrap();
        assert!(out_json.contains("\"response.text.delta\""));
        assert!(out_json.contains("\"hi\""));
    }
}
