//! Full-duplex `RealtimeSessionActor` state machine, `PlaybackCursor`, `DeadlineFrameQueue`,
//! `StaleFrameActionGuard`, multi-tenant `SessionRegistry`, 1M context governance, and
//! `HotSwapOverlay` generation epoch fencing (Spec §5).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::json;
use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
use tensvode_core_types::IsolationDomainId;
use tensvode_runtime_cancel::CancellationToken;
use tensvode_server_core::{
    CoordNorm1000, DEFAULT_MAX_FRAME_STALENESS_MS, DEFAULT_MAX_REALTIME_SESSIONS,
    DEFAULT_REALTIME_MAX_CONTEXT_TOKENS, MediaModalityFlags, RealtimeTransportKind, VadMode,
    VisualRetentionPolicy,
};

use crate::resume::{
    DEFAULT_RESUME_TOKEN_TTL_SECS, ResumeTokenClaims, ResumeTokenSigner, unix_timestamp_secs,
};
use crate::trajectory::{RealtimeTrajectoryTap, TrajectoryRecord};
use crate::wire::{
    CodecId, FLAG_END_OF_TURN, FLAG_URGENT_CTRL, FrameKind, TRACK_CONTROL, TRACK_TEXT_OUT,
    WireFrame,
};

/// Per-session and per-turn inference control parameters carried over `SessionInit` /
/// `session.update` and per-turn control frames (`tv-rt/v1`, `tv-tcp/v1`, WebSocket, QUIC).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RealtimeTurnParams {
    /// Optional system prompt rendered through the active model's canonical chat template.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Explicit reasoning/thinking toggle (`Some(false)` disables `<think>` on Qwen3/3.5/Gemma4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    /// Sampling temperature (`0.0` = greedy deterministic decode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Maximum new tokens to generate for a turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    /// Shared prefix hint (rendered system prefix or logical slot tag such as `"zh->en"` /
    /// `"en->zh"`) for dual-prefix L1 GPU-Blit KV cache pinning and isolation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_prefix_hint: Option<String>,
    /// Additional user stop sequences appended to architecture-canonical turn stop markers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
}

impl RealtimeTurnParams {
    /// Parses a fresh [`RealtimeTurnParams`] from a JSON object (accepts canonical field names
    /// as well as OpenAI Realtime aliases `instructions`, `max_output_tokens`, `stop`, and
    /// `chat_template_kwargs.enable_thinking`).
    pub fn from_json_value(val: &serde_json::Value) -> CoreResult<Self> {
        let mut params = Self::default();
        let _ = params.merge_from_json_value(val)?;
        Ok(params)
    }

    /// Merges any present fields from `val` into `self`, returning `true` if at least one field
    /// was specified. Fails closed with `73 (FrameProtocolViolation)` on invalid numeric values.
    pub fn merge_from_json_value(&mut self, val: &serde_json::Value) -> CoreResult<bool> {
        let obj = if let Some(s) = val.get("session").and_then(serde_json::Value::as_object) {
            s
        } else if let Some(r) = val.get("response").and_then(serde_json::Value::as_object) {
            r
        } else if let Some(o) = val.as_object() {
            o
        } else {
            return Ok(false);
        };

        let mut updated = false;
        if let Some(v) = obj.get("system_prompt").or_else(|| obj.get("instructions")) {
            updated = true;
            match v {
                serde_json::Value::String(s) => {
                    self.system_prompt = (!s.is_empty()).then(|| s.clone());
                }
                serde_json::Value::Null => self.system_prompt = None,
                _ => {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "RealtimeTurnParams",
                        "system_prompt/instructions must be a string or null",
                    ));
                }
            }
        }

        let think_val = obj.get("enable_thinking").or_else(|| {
            obj.get("chat_template_kwargs")
                .and_then(|kw| kw.get("enable_thinking"))
        });
        if let Some(v) = think_val {
            updated = true;
            match v {
                serde_json::Value::Bool(b) => self.enable_thinking = Some(*b),
                serde_json::Value::Null => self.enable_thinking = None,
                _ => {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "RealtimeTurnParams",
                        "enable_thinking must be a boolean or null",
                    ));
                }
            }
        }

        if let Some(v) = obj.get("temperature") {
            updated = true;
            match v {
                serde_json::Value::Number(n) => {
                    let Some(t) = n.as_f64() else {
                        return Err(CoreError::realtime(
                            RealtimeErrorCode::FrameProtocolViolation,
                            "RealtimeTurnParams",
                            "temperature is not representable as f64",
                        ));
                    };
                    if !t.is_finite() || !(0.0..=10.0).contains(&t) {
                        return Err(CoreError::realtime(
                            RealtimeErrorCode::FrameProtocolViolation,
                            "RealtimeTurnParams",
                            format!("temperature {t} out of valid range [0.0, 10.0]"),
                        ));
                    }
                    self.temperature = Some(t as f32);
                }
                serde_json::Value::Null => self.temperature = None,
                _ => {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "RealtimeTurnParams",
                        "temperature must be a finite number or null",
                    ));
                }
            }
        }

        if let Some(v) = obj
            .get("max_tokens")
            .or_else(|| obj.get("max_output_tokens"))
        {
            updated = true;
            match v {
                serde_json::Value::Number(n) => {
                    let Some(m) = n.as_u64() else {
                        return Err(CoreError::realtime(
                            RealtimeErrorCode::FrameProtocolViolation,
                            "RealtimeTurnParams",
                            "max_tokens/max_output_tokens must be a positive integer",
                        ));
                    };
                    self.max_tokens = Some((m as usize).clamp(1, 65_536));
                }
                serde_json::Value::Null => self.max_tokens = None,
                _ => {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "RealtimeTurnParams",
                        "max_tokens/max_output_tokens must be an integer or null",
                    ));
                }
            }
        }

        if let Some(v) = obj.get("shared_prefix_hint") {
            updated = true;
            match v {
                serde_json::Value::String(s) => {
                    self.shared_prefix_hint = (!s.is_empty()).then(|| s.clone());
                }
                serde_json::Value::Null => self.shared_prefix_hint = None,
                _ => {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "RealtimeTurnParams",
                        "shared_prefix_hint must be a string or null",
                    ));
                }
            }
        }

        if let Some(v) = obj.get("stop_sequences").or_else(|| obj.get("stop")) {
            updated = true;
            match v {
                serde_json::Value::Array(arr) => {
                    let mut stops = Vec::with_capacity(arr.len());
                    for item in arr {
                        let Some(s) = item.as_str() else {
                            return Err(CoreError::realtime(
                                RealtimeErrorCode::FrameProtocolViolation,
                                "RealtimeTurnParams",
                                "stop_sequences array elements must be strings",
                            ));
                        };
                        if !s.is_empty() && !stops.iter().any(|x| x == s) {
                            stops.push(s.to_string());
                        }
                    }
                    self.stop_sequences = stops;
                }
                serde_json::Value::String(s) => {
                    self.stop_sequences = if s.is_empty() {
                        Vec::new()
                    } else {
                        vec![s.clone()]
                    };
                }
                serde_json::Value::Null => self.stop_sequences.clear(),
                _ => {
                    return Err(CoreError::realtime(
                        RealtimeErrorCode::FrameProtocolViolation,
                        "RealtimeTurnParams",
                        "stop_sequences/stop must be an array of strings, a string, or null",
                    ));
                }
            }
        }

        Ok(updated)
    }

    /// Returns a copy of `self` with per-turn JSON overrides merged in (without mutating `self`).
    pub fn with_json_overrides(&self, overrides: &serde_json::Value) -> CoreResult<Self> {
        let mut copy = self.clone();
        let _ = copy.merge_from_json_value(overrides)?;
        Ok(copy)
    }
}

/// Output of evaluating an incoming `StateTick` (`0x11`) ephemeral perception frame on Loop-1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateTickOutcome {
    /// Canonical JSON payload for `FrameKind::JevPreJudge` (`0x12`).
    pub prejudge_json: String,
    /// Optional 1-line-per-action JSON payload for `FrameKind::ActionStreamLine` (`0x13`).
    pub action_line_json: Option<String>,
}

/// Backend hook implemented by `tv serve` (or tests) to execute real model decode and truncate
/// operations across WebSocket, Binary TCP, Native QUIC, and HTTP/3 WebTransport transports.
pub trait RealtimeTurnExecutor: Send + Sync + 'static {
    /// Honest capabilities of the mounted resident model.
    fn model_modalities(&self) -> MediaModalityFlags;

    /// Executes one streaming turn for `prompt_text`, invoking `on_delta(text, audio_ms)` for
    /// every generated token while polling `is_cancelled()` before every step.
    fn stream_text_turn(
        &self,
        rt_session_id: &str,
        isolation_domain: IsolationDomainId,
        prompt_text: &str,
        max_tokens: usize,
        is_cancelled: &dyn Fn() -> bool,
        on_delta: &mut dyn FnMut(&str, u64) -> CoreResult<()>,
    ) -> CoreResult<()>;

    /// Parameterized streaming turn entrypoint receiving full session/turn controls
    /// (`system_prompt`, `enable_thinking`, `temperature`, `max_tokens`, `shared_prefix_hint`,
    /// `stop_sequences`). Defaults to [`Self::stream_text_turn`] for backward compatibility.
    #[allow(clippy::too_many_arguments)]
    fn stream_text_turn_with_params(
        &self,
        rt_session_id: &str,
        isolation_domain: IsolationDomainId,
        prompt_text: &str,
        params: &RealtimeTurnParams,
        is_cancelled: &dyn Fn() -> bool,
        on_delta: &mut dyn FnMut(&str, u64) -> CoreResult<()>,
    ) -> CoreResult<()> {
        self.stream_text_turn(
            rt_session_id,
            isolation_domain,
            prompt_text,
            params.max_tokens.unwrap_or(128),
            is_cancelled,
            on_delta,
        )
    }

    /// Notifies the engine when session control parameters are updated via `SessionInit` /
    /// `session.update`.
    fn on_session_updated(
        &self,
        _rt_session_id: &str,
        _params: &RealtimeTurnParams,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Notifies the engine immediately when a barge-in interrupt arrives (before joining the
    /// active decode worker) so native engine `Arc<AtomicBool>` cancel flags flip in `< 0.1ms`.
    fn on_interrupt_cancel(&self, _rt_session_id: &str) {}

    /// Notifies the engine to roll back KV/recurrent state to `target_token_pos`.
    fn on_interrupt_truncate(
        &self,
        _rt_session_id: &str,
        _target_token_pos: usize,
    ) -> CoreResult<()> {
        Ok(())
    }

    /// Optional hook invoked when a fresh visual frame (`VideoFrameChunk`) is accepted into the
    /// session so multimodal engines (e.g. Inkling2 `mmproj` / DS41 ViT) can encode it cleanly.
    fn on_video_frame_ingested(&self, _rt_session_id: &str, _payload: &[u8]) -> CoreResult<()> {
        Ok(())
    }

    /// Evaluates an incoming `StateTick` (`0x11`) ephemeral perception frame (carrying `frame_rev`,
    /// partial ASR text, and/or AX/ViewHierarchy delta) via the System-1 `JevMoRDecisionHead`
    /// and Zone C ephemeral perception ring, returning `JevPreJudge` (`0x12`) and optional
    /// `ActionStreamLine` (`0x13`) frames.
    fn on_state_tick(&self, _rt_session_id: &str, payload: &[u8]) -> CoreResult<StateTickOutcome> {
        let parsed: serde_json::Value = serde_json::from_slice(payload).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "StateTick",
                format!("invalid StateTick JSON: {e}"),
            )
        })?;
        let frame_rev = parsed
            .get("frame_rev")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let prejudge_json = json!({
            "schema": "tv-compose-jev-v2",
            "frame_rev": frame_rev,
            "best_index": 0,
            "confidence": 1.0,
            "entropy_nats": 0.0,
            "should_abstain": false,
            "escalate_loops": false,
            "decision_ms": 0.05
        })
        .to_string();
        Ok(StateTickOutcome {
            prejudge_json,
            action_line_json: None,
        })
    }

    /// Notifies the engine that a realtime session closed so persistent KV state can be released.
    fn on_session_closed(&self, _rt_session_id: &str) {}
}

/// Finite state machine phases of a live full-duplex realtime session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionPhase {
    Initializing,
    Idle,
    Prefilling,
    Decoding,
    Interrupting,
    Resuming,
    Closed,
}

/// Recorded playback alignment entry linking emitted assistant token index to client audio/text offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaybackTokenMark {
    pub token_pos: usize,
    pub audio_end_ms: u64,
    pub char_end: usize,
}

/// Maps client playback timestamps (`audio_end_ms`) or character offsets back to the exact
/// KV/recurrent rollback token position (Spec §5.2).
#[derive(Clone, Debug, Default)]
pub struct PlaybackCursor {
    turn_start_token_pos: usize,
    marks: Vec<PlaybackTokenMark>,
}

impl PlaybackCursor {
    /// Starts tracking a new assistant response beginning at `turn_start_token_pos`.
    pub fn reset_for_turn(&mut self, turn_start_token_pos: usize) {
        self.turn_start_token_pos = turn_start_token_pos;
        self.marks.clear();
    }

    /// Appends one emitted assistant token mark with cumulative playback audio ms and UTF-8 char offset.
    pub fn push_token(&mut self, token_pos: usize, audio_end_ms: u64, char_end: usize) {
        self.marks.push(PlaybackTokenMark {
            token_pos,
            audio_end_ms,
            char_end,
        });
    }

    /// Resolves `audio_end_ms` to the exact last token fully heard by the user (`<= audio_end_ms`).
    /// Rejects negative/out-of-range offsets beyond total emitted playback + tolerance with `78`.
    pub fn resolve_audio_end_ms(&self, audio_end_ms: u64) -> CoreResult<usize> {
        let Some(last) = self.marks.last() else {
            if audio_end_ms == 0 {
                return Ok(self.turn_start_token_pos);
            }
            return Err(CoreError::realtime(
                RealtimeErrorCode::TruncateOutOfRange,
                "PlaybackCursor",
                format!("audio_end_ms={audio_end_ms} exceeds empty response playback"),
            ));
        };
        if audio_end_ms > last.audio_end_ms {
            return Err(CoreError::realtime(
                RealtimeErrorCode::TruncateOutOfRange,
                "PlaybackCursor",
                format!(
                    "audio_end_ms={audio_end_ms} exceeds emitted response duration {} ms",
                    last.audio_end_ms
                ),
            ));
        }
        let mut target = self.turn_start_token_pos;
        for mark in &self.marks {
            if mark.audio_end_ms <= audio_end_ms {
                target = mark.token_pos;
            } else {
                break;
            }
        }
        Ok(target)
    }

    /// Truncates internal cursor marks to `<= target_token_pos` after rollback completes.
    pub fn truncate_to_token_pos(&mut self, target_token_pos: usize) {
        self.marks.retain(|m| m.token_pos <= target_token_pos);
    }

    #[must_use]
    pub fn mark_count(&self) -> usize {
        self.marks.len()
    }
}

/// Bounded media frame queue that automatically evicts stale frames exceeding `max_staleness_ms`.
#[derive(Clone, Debug)]
pub struct DeadlineFrameQueue {
    max_capacity: usize,
    max_staleness_us: u64,
    queue: VecDeque<WireFrame>,
    stale_dropped_count: u64,
}

impl DeadlineFrameQueue {
    /// Creates a deadline-aware media frame queue.
    #[must_use]
    pub fn new(max_capacity: usize, max_staleness_ms: u64) -> Self {
        Self {
            max_capacity: max_capacity.max(1),
            max_staleness_us: max_staleness_ms.max(1).saturating_mul(1_000),
            queue: VecDeque::with_capacity(max_capacity.max(1)),
            stale_dropped_count: 0,
        }
    }

    /// Pushes a media frame if fresh relative to `now_us`; stale frames are dropped immediately
    /// returning `Err(77 StaleMediaDropped)`. Full queue returns `Err(76 InputQueueBackpressure)`.
    pub fn push(&mut self, frame: WireFrame, now_us: u64) -> CoreResult<()> {
        if now_us.saturating_sub(frame.header.pts_us) > self.max_staleness_us {
            self.stale_dropped_count = self.stale_dropped_count.saturating_add(1);
            return Err(CoreError::realtime(
                RealtimeErrorCode::StaleMediaDropped,
                "DeadlineFrameQueue",
                format!(
                    "media seq {} stale by {} ms (> {} ms)",
                    frame.header.seq,
                    now_us.saturating_sub(frame.header.pts_us) / 1_000,
                    self.max_staleness_us / 1_000
                ),
            ));
        }
        // Evict any queued frames that have already expired before checking capacity.
        self.evict_expired(now_us);
        if self.queue.len() >= self.max_capacity {
            return Err(CoreError::realtime(
                RealtimeErrorCode::InputQueueBackpressure,
                "DeadlineFrameQueue",
                format!("input queue full ({} frames)", self.max_capacity),
            ));
        }
        self.queue.push_back(frame);
        Ok(())
    }

    /// Pops the next non-stale frame, automatically dropping any expired head frames.
    pub fn pop_fresh(&mut self, now_us: u64) -> Option<WireFrame> {
        self.evict_expired(now_us);
        self.queue.pop_front()
    }

    /// Drops all queued frames whose age exceeds `max_staleness_us`, returning drop count.
    pub fn evict_expired(&mut self, now_us: u64) -> u64 {
        let mut dropped = 0_u64;
        while let Some(front) = self.queue.front() {
            if now_us.saturating_sub(front.header.pts_us) > self.max_staleness_us {
                let _ = self.queue.pop_front();
                self.stale_dropped_count = self.stale_dropped_count.saturating_add(1);
                dropped = dropped.saturating_add(1);
            } else {
                break;
            }
        }
        dropped
    }

    /// Clears all buffered media frames (e.g., on barge-in interrupt).
    pub fn clear(&mut self) {
        self.queue.clear();
    }

    #[must_use]
    pub fn stale_dropped_count(&self) -> u64 {
        self.stale_dropped_count
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

/// Computer-use / robotics action proposal payload (`FrameKind::ActionProposal`, Spec §5.5).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionProposalPayload {
    pub action_id: String,
    pub observed_frame_seq: u32,
    pub action_lease_ms: u64,
    pub action_kind: String,
    pub coord: Option<CoordNorm1000>,
}

/// Guard verdict returned via `FrameKind::ActionFeedback`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionFeedbackPayload {
    pub action_id: String,
    pub status: String,
    pub observed_frame_seq: u32,
    pub latest_frame_seq: u32,
    pub frame_age_ms: u64,
}

/// Prevents stale desktop/camera observations from dispatching outdated mouse/keyboard/robot actions.
#[derive(Clone, Debug, Default)]
pub struct StaleFrameActionGuard {
    latest_frame_seq: u32,
    latest_frame_pts_us: u64,
    has_frame: bool,
}

impl StaleFrameActionGuard {
    /// Updates the guard with the newest observed video frame sequence & timestamp.
    pub fn observe_frame(&mut self, seq: u32, pts_us: u64) {
        if !self.has_frame || seq >= self.latest_frame_seq {
            self.latest_frame_seq = seq;
            self.latest_frame_pts_us = pts_us;
            self.has_frame = true;
        }
    }

    /// Evaluates an `ActionProposal` against the newest frame sequence and `action_lease_ms`.
    #[must_use]
    pub fn evaluate(&self, proposal: &ActionProposalPayload, now_us: u64) -> ActionFeedbackPayload {
        let age_ms = now_us.saturating_sub(self.latest_frame_pts_us) / 1_000;
        let is_stale_seq = self.has_frame && proposal.observed_frame_seq < self.latest_frame_seq;
        let is_expired_lease = self.has_frame && age_ms > proposal.action_lease_ms;
        let status = if is_stale_seq || is_expired_lease {
            "rejected_stale_frame"
        } else {
            "accepted"
        };
        ActionFeedbackPayload {
            action_id: proposal.action_id.clone(),
            status: status.to_string(),
            observed_frame_seq: proposal.observed_frame_seq,
            latest_frame_seq: self.latest_frame_seq,
            frame_age_ms: age_ms,
        }
    }

    #[must_use]
    pub const fn latest_frame_seq(&self) -> u32 {
        self.latest_frame_seq
    }
}

/// Configuration for creating a [`RealtimeSessionActor`].
#[derive(Clone, Debug)]
pub struct RealtimeSessionConfig {
    pub rt_session_id: String,
    pub isolation_domain: IsolationDomainId,
    pub binding_id: String,
    pub generation: u64,
    pub transport: RealtimeTransportKind,
    pub model_modalities: MediaModalityFlags,
    pub vad_mode: VadMode,
    pub max_context_tokens: usize,
    pub max_frame_staleness_ms: u64,
    pub visual_retention: VisualRetentionPolicy,
}

impl Default for RealtimeSessionConfig {
    fn default() -> Self {
        Self {
            rt_session_id: "rt_default".to_string(),
            isolation_domain: IsolationDomainId::authorized_public(),
            binding_id: "base-g0".to_string(),
            generation: 0,
            transport: RealtimeTransportKind::TcpWebSocket,
            model_modalities: MediaModalityFlags::text_only(),
            vad_mode: VadMode::None,
            max_context_tokens: DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
            max_frame_staleness_ms: DEFAULT_MAX_FRAME_STALENESS_MS,
            visual_retention: VisualRetentionPolicy::default(),
        }
    }
}

/// Core transport-agnostic state machine for one full-duplex realtime session.
pub struct RealtimeSessionActor {
    pub config: RealtimeSessionConfig,
    pub turn_params: RealtimeTurnParams,
    pub phase: SessionPhase,
    pub cancel: CancellationToken,
    pub playback_cursor: PlaybackCursor,
    pub media_queue: DeadlineFrameQueue,
    pub action_guard: StaleFrameActionGuard,
    pub active_context_tokens: usize,
    pub active_visual_frames: usize,
    pub turn_index: u32,
    pub last_emitted_seq: u32,
    pub last_acked_seq: u32,
    replay_ring: VecDeque<(Option<usize>, WireFrame)>,
    pressure_notified: bool,
}

impl RealtimeSessionActor {
    /// Creates a new actor initialized to the 1M (`1,048,576`) baseline context ceiling.
    #[must_use]
    pub fn new(config: RealtimeSessionConfig) -> Self {
        let staleness = config.max_frame_staleness_ms;
        Self {
            config,
            turn_params: RealtimeTurnParams::default(),
            phase: SessionPhase::Initializing,
            cancel: CancellationToken::new(),
            playback_cursor: PlaybackCursor::default(),
            media_queue: DeadlineFrameQueue::new(64, staleness),
            action_guard: StaleFrameActionGuard::default(),
            active_context_tokens: 0,
            active_visual_frames: 0,
            turn_index: 0,
            last_emitted_seq: 0,
            last_acked_seq: 0,
            replay_ring: VecDeque::with_capacity(128),
            pressure_notified: false,
        }
    }

    /// Applies JSON control parameters from a `SessionInit` / `session.update` frame payload onto
    /// `self.turn_params` and returns `(updated, cloned_params)`.
    pub fn apply_session_update(
        &mut self,
        payload: &[u8],
    ) -> CoreResult<(bool, RealtimeTurnParams)> {
        if payload.is_empty() {
            return Ok((false, self.turn_params.clone()));
        }
        let val: serde_json::Value = serde_json::from_slice(payload).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "SessionUpdate",
                format!("invalid JSON in SessionInit/SessionUpdate payload: {e}"),
            )
        })?;
        // R03: Validate & apply into a staged clone so rejected updates never partially mutate state.
        let mut candidate = self.turn_params.clone();
        let updated = candidate.merge_from_json_value(&val)?;
        self.turn_params = candidate;
        Ok((updated, self.turn_params.clone()))
    }

    /// Emits a `SessionReady` acknowledgment carrying `"updated": true` and the active
    /// `turn_params` snapshot for OpenAI Realtime `session.updated` events.
    pub fn emit_session_updated(&mut self, pts_us: u64) -> CoreResult<WireFrame> {
        let payload = json!({
            "updated": true,
            "rt_session_id": self.config.rt_session_id,
            "max_context_tokens": self.config.max_context_tokens,
            "turn_params": self.turn_params,
        })
        .to_string();
        self.emit_outbound(
            FrameKind::SessionReady,
            0,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            pts_us,
            payload.into_bytes(),
        )
    }

    /// Marks handshake complete and transitions `Initializing -> Idle`.
    pub fn mark_ready(
        &mut self,
        resume_token: &str,
        max_datagram_payload_bytes: usize,
    ) -> CoreResult<WireFrame> {
        self.phase = SessionPhase::Idle;
        let payload = json!({
            "rt_session_id": self.config.rt_session_id,
            "binding_id": self.config.binding_id,
            "generation": self.config.generation,
            "max_context_tokens": self.config.max_context_tokens,
            "max_datagram_payload_bytes": max_datagram_payload_bytes,
            "resume_token": resume_token,
            "modalities": self.config.model_modalities,
        })
        .to_string();
        self.emit_outbound(
            FrameKind::SessionReady,
            0,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            0,
            payload.into_bytes(),
        )
    }

    /// Enforces honest modality gating (`74 UnsupportedModality` on audio/video for text-only models).
    pub fn check_modality_allowed(&self, kind: FrameKind) -> CoreResult<()> {
        match kind {
            FrameKind::AudioInputChunk if !self.config.model_modalities.audio_in => {
                Err(CoreError::realtime(
                    RealtimeErrorCode::UnsupportedModality,
                    "RealtimeSessionActor",
                    "model has no audio encoder capability; audio_in rejected honestly",
                ))
            }
            FrameKind::VideoFrameChunk if !self.config.model_modalities.video_in => {
                Err(CoreError::realtime(
                    RealtimeErrorCode::UnsupportedModality,
                    "RealtimeSessionActor",
                    "model has no vision/video encoder capability; video_in rejected honestly",
                ))
            }
            _ => Ok(()),
        }
    }

    /// Accounts newly appended context tokens against the 1M baseline ceiling:
    /// - Emits `Some(ContextPressure)` when utilization crosses `85%`.
    /// - Returns `Err(84 ContextCeilingReached)` if exceeding ceiling without `VisualRetentionPolicy`.
    pub fn account_context_tokens(
        &mut self,
        added_tokens: usize,
        pts_us: u64,
    ) -> CoreResult<Option<WireFrame>> {
        let next_total = self.active_context_tokens.saturating_add(added_tokens);
        if next_total > self.config.max_context_tokens {
            if !self.config.visual_retention.enabled || self.active_visual_frames == 0 {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::ContextCeilingReached,
                    "RealtimeSessionActor",
                    format!(
                        "context tokens {next_total} exceeds baseline ceiling {} with no visual retention compaction",
                        self.config.max_context_tokens
                    ),
                ));
            }
            // Visual rolling policy active: caller should invoke `compact_visual_frames`.
            self.active_context_tokens = self.config.max_context_tokens;
        } else {
            self.active_context_tokens = next_total;
        }

        let ratio =
            (self.active_context_tokens as f32) / (self.config.max_context_tokens.max(1) as f32);
        let threshold = self.config.visual_retention.pressure_trigger_ratio;
        if ratio >= threshold && !self.pressure_notified {
            self.pressure_notified = true;
            let body = json!({
                "active_context_tokens": self.active_context_tokens,
                "max_context_tokens": self.config.max_context_tokens,
                "utilization_ratio": ratio,
                "visual_retention_enabled": self.config.visual_retention.enabled,
            })
            .to_string();
            let frame = self.emit_outbound(
                FrameKind::ContextPressure,
                0,
                TRACK_CONTROL,
                CodecId::Utf8Json,
                pts_us,
                body.into_bytes(),
            )?;
            return Ok(Some(frame));
        }
        Ok(None)
    }

    /// Triggers immediate barge-in interruption: fires `CancellationToken`, clears queued stale
    /// media, and resolves rollback target token position from optional `audio_end_ms`.
    pub fn trigger_interrupt(&mut self, audio_end_ms: Option<u64>) -> CoreResult<usize> {
        // R01: Resolve and validate target bounds BEFORE mutating phase or firing cancel token.
        let target_pos = match audio_end_ms {
            Some(ms) => self.playback_cursor.resolve_audio_end_ms(ms)?,
            None => self.active_context_tokens,
        };
        if target_pos > self.active_context_tokens {
            return Err(CoreError::realtime(
                RealtimeErrorCode::TruncateOutOfRange,
                "RealtimeSessionActor",
                format!(
                    "target_pos {target_pos} exceeds active_context_tokens {}",
                    self.active_context_tokens
                ),
            ));
        }
        self.phase = SessionPhase::Interrupting;
        self.cancel.cancel(1);
        self.media_queue.clear();
        self.active_context_tokens = target_pos;
        self.playback_cursor.truncate_to_token_pos(target_pos);
        // R02: Evict rolled-back output frames from the resume replay ring so reconnect never
        // replays truncated output.
        self.replay_ring
            .retain(|(tok_pos, _)| tok_pos.is_none_or(|p| p <= target_pos));
        // Reset cancellation token for the new user turn after rollback completes.
        self.cancel = CancellationToken::new();
        self.phase = SessionPhase::Idle;
        Ok(target_pos)
    }

    /// Ingests an incoming `VideoFrameChunk`, checking modality, deadline staleness, and updating
    /// `StaleFrameActionGuard`.
    pub fn ingest_video_frame(&mut self, frame: WireFrame, now_us: u64) -> CoreResult<()> {
        self.check_modality_allowed(FrameKind::VideoFrameChunk)?;
        let seq = frame.header.seq;
        let pts = frame.header.pts_us;
        self.media_queue.push(frame, now_us)?;
        self.action_guard.observe_frame(seq, pts);
        self.active_visual_frames = self.active_visual_frames.saturating_add(1);
        Ok(())
    }

    /// Evaluates a proposed agent GUI/robot action against `StaleFrameActionGuard` and emits an
    /// `ActionFeedback` wire frame.
    pub fn evaluate_action_proposal(
        &mut self,
        proposal: &ActionProposalPayload,
        now_us: u64,
    ) -> CoreResult<(ActionFeedbackPayload, WireFrame)> {
        let feedback = self.action_guard.evaluate(proposal, now_us);
        let payload = serde_json::to_vec(&feedback).map_err(|e| {
            CoreError::realtime(
                RealtimeErrorCode::FrameProtocolViolation,
                "ActionFeedback",
                format!("serialize failed: {e}"),
            )
        })?;
        let frame = self.emit_outbound(
            FrameKind::ActionFeedback,
            FLAG_URGENT_CTRL,
            TRACK_CONTROL,
            CodecId::Utf8Json,
            now_us,
            payload,
        )?;
        Ok((feedback, frame))
    }

    /// Records an outbound frame in the bounded resume replay ring (`128` frames) for zero-loss
    /// `QUIC <-> WebSocket` migration.
    pub fn emit_outbound(
        &mut self,
        kind: FrameKind,
        flags: u16,
        track_id: u8,
        codec_id: CodecId,
        pts_us: u64,
        payload: Vec<u8>,
    ) -> CoreResult<WireFrame> {
        self.emit_outbound_tagged(kind, flags, track_id, codec_id, pts_us, payload, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_outbound_tagged(
        &mut self,
        kind: FrameKind,
        flags: u16,
        track_id: u8,
        codec_id: CodecId,
        pts_us: u64,
        payload: Vec<u8>,
        token_pos: Option<usize>,
    ) -> CoreResult<WireFrame> {
        let next_seq = self.last_emitted_seq.wrapping_add(1);
        let frame = WireFrame::new(kind, flags, track_id, codec_id, next_seq, pts_us, payload)?;
        self.last_emitted_seq = next_seq;
        if self.replay_ring.len() >= 128 {
            let _ = self.replay_ring.pop_front();
        }
        self.replay_ring.push_back((token_pos, frame.clone()));
        Ok(frame)
    }

    /// Migrates this live actor onto `new_transport` and returns all unacknowledged outbound
    /// frames with `seq > last_acked_seq`.
    pub fn resume_on_transport(
        &mut self,
        new_transport: RealtimeTransportKind,
        last_acked_seq: u32,
    ) -> Vec<WireFrame> {
        self.phase = SessionPhase::Resuming;
        self.config.transport = new_transport;
        self.last_acked_seq = self.last_acked_seq.max(last_acked_seq);
        let missed: Vec<WireFrame> = self
            .replay_ring
            .iter()
            .filter(|(_, f)| f.header.seq > last_acked_seq)
            .map(|(_, f)| f.clone())
            .collect();
        self.phase = SessionPhase::Idle;
        missed
    }

    /// Emits a text output delta and records its playback mark.
    ///
    /// Empty end-of-turn terminator frames (`delta.is_empty() && end_of_turn`) signal turn
    /// completion (`response.done`) without consuming a generated token or pushing a phantom
    /// `PlaybackCursor` mark, keeping `active_context_tokens` aligned with engine token counts.
    pub fn emit_text_delta(
        &mut self,
        delta: &str,
        audio_end_ms: u64,
        char_end: usize,
        end_of_turn: bool,
        pts_us: u64,
    ) -> CoreResult<WireFrame> {
        let consumes_token = !(delta.is_empty() && end_of_turn);
        let next_pos = if consumes_token {
            // R04: Enforce max_context_tokens (1,048,576 baseline) strictly on output deltas.
            let next_total = self.active_context_tokens.saturating_add(1);
            if next_total > self.config.max_context_tokens {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::ContextCeilingReached,
                    "RealtimeSessionActor",
                    format!(
                        "emit_text_delta would exceed max_context_tokens ceiling {}",
                        self.config.max_context_tokens
                    ),
                ));
            }
            next_total
        } else {
            self.active_context_tokens
        };
        let flags = if end_of_turn { FLAG_END_OF_TURN } else { 0 };
        let frame = self.emit_outbound_tagged(
            FrameKind::TextOutputDelta,
            flags,
            TRACK_TEXT_OUT,
            CodecId::Utf8Json,
            pts_us,
            delta.as_bytes().to_vec(),
            Some(next_pos),
        )?;
        if consumes_token {
            self.active_context_tokens = next_pos;
            self.playback_cursor
                .push_token(self.active_context_tokens, audio_end_ms, char_end);
        }
        Ok(frame)
    }
}

/// Multi-tenant realtime session registry with capacity limits (`75`), HotSwap generation
/// fencing (`80`), HMAC-SHA256 `ResumeToken` migration, and optional PRX trajectory tap.
pub struct SessionRegistry {
    max_sessions: AtomicUsize,
    active_generation: AtomicU64,
    active_binding_id: Mutex<String>,
    next_session_seq: AtomicU64,
    signer: ResumeTokenSigner,
    sessions: Mutex<HashMap<String, Arc<Mutex<RealtimeSessionActor>>>>,
    trajectory_tap: Mutex<Option<RealtimeTrajectoryTap>>,
}

impl SessionRegistry {
    /// Creates a registry with explicit capacity, binding ID, initial generation, and signer.
    #[must_use]
    pub fn new(
        max_sessions: usize,
        binding_id: impl Into<String>,
        initial_generation: u64,
        signer: ResumeTokenSigner,
    ) -> Self {
        Self {
            max_sessions: AtomicUsize::new(max_sessions.max(1)),
            active_generation: AtomicU64::new(initial_generation),
            active_binding_id: Mutex::new(binding_id.into()),
            next_session_seq: AtomicU64::new(1),
            signer,
            sessions: Mutex::new(HashMap::new()),
            trajectory_tap: Mutex::new(None),
        }
    }

    /// Creates a registry using default capacity (`16`) and CSPRNG HMAC signer.
    pub fn default_with_binding(binding_id: impl Into<String>) -> CoreResult<Self> {
        let signer = ResumeTokenSigner::generate_random()?;
        Ok(Self::new(
            DEFAULT_MAX_REALTIME_SESSIONS,
            binding_id,
            0,
            signer,
        ))
    }

    /// Attaches an optional PRX RSI [`RealtimeTrajectoryTap`].
    pub fn attach_trajectory_tap(&self, tap: RealtimeTrajectoryTap) {
        if let Ok(mut guard) = self.trajectory_tap.lock() {
            *guard = Some(tap);
        }
    }

    /// Advances the HotSwap generation epoch atomically (existing live sessions keep their leased
    /// generation; new sessions and resume handshakes validate against epoch boundaries).
    pub fn publish_new_generation(&self, new_binding_id: impl Into<String>, new_generation: u64) {
        self.active_generation
            .store(new_generation, Ordering::Release);
        if let Ok(mut guard) = self.active_binding_id.lock() {
            *guard = new_binding_id.into();
        }
    }

    #[must_use]
    pub fn active_generation(&self) -> u64 {
        self.active_generation.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.sessions.lock().map_or(0, |m| m.len())
    }

    #[must_use]
    pub fn max_sessions(&self) -> usize {
        self.max_sessions.load(Ordering::Acquire)
    }

    /// Updates the enforced concurrent session capacity (`--max-realtime-sessions`).
    pub fn set_max_sessions(&self, max_sessions: usize) {
        self.max_sessions
            .store(max_sessions.max(1), Ordering::Release);
    }

    /// Allocates and registers a new realtime session, returning `(actor, resume_token)`.
    /// Rejects when `active_sessions >= max_sessions` with `75 (SessionCapacityExceeded)`.
    pub fn create_session(
        &self,
        isolation_domain: IsolationDomainId,
        transport: RealtimeTransportKind,
        model_modalities: MediaModalityFlags,
        max_context_tokens: usize,
        max_frame_staleness_ms: u64,
        visual_retention: VisualRetentionPolicy,
    ) -> CoreResult<(Arc<Mutex<RealtimeSessionActor>>, String)> {
        let mut map = self.sessions.lock().map_err(|_| {
            CoreError::realtime(
                RealtimeErrorCode::SessionCapacityExceeded,
                "SessionRegistry",
                "session registry lock poisoned",
            )
        })?;
        let limit = self.max_sessions.load(Ordering::Acquire);
        if map.len() >= limit {
            return Err(CoreError::realtime(
                RealtimeErrorCode::SessionCapacityExceeded,
                "SessionRegistry",
                format!("max_realtime_sessions ({limit}) reached"),
            ));
        }
        let seq = self.next_session_seq.fetch_add(1, Ordering::AcqRel);
        let rt_session_id = format!("rt_{seq:06}");
        let generation = self.active_generation.load(Ordering::Acquire);
        let binding_id = self
            .active_binding_id
            .lock()
            .map_or_else(|_| "base-g0".to_string(), |g| g.clone());

        let claims = ResumeTokenClaims {
            rt_session_id: rt_session_id.clone(),
            isolation_domain: isolation_domain.raw(),
            binding_id: binding_id.clone(),
            generation,
            expires_at_unix_s: unix_timestamp_secs().saturating_add(DEFAULT_RESUME_TOKEN_TTL_SECS),
        };
        let resume_token = self.signer.issue(&claims)?;

        let cfg = RealtimeSessionConfig {
            rt_session_id: rt_session_id.clone(),
            isolation_domain,
            binding_id,
            generation,
            transport,
            model_modalities,
            vad_mode: VadMode::None,
            max_context_tokens: max_context_tokens.max(1),
            max_frame_staleness_ms: max_frame_staleness_ms.max(1),
            visual_retention,
        };
        let actor = Arc::new(Mutex::new(RealtimeSessionActor::new(cfg)));
        map.insert(rt_session_id, Arc::clone(&actor));
        Ok((actor, resume_token))
    }

    /// Resumes an existing session across transports (`QUIC <-> WebSocket`) after verifying
    /// HMAC-SHA256 `ResumeToken`, tenant `IsolationDomainId`, and active HotSwap generation epoch.
    pub fn resume_session(
        &self,
        rt_session_id: &str,
        resume_token: &str,
        caller_domain: IsolationDomainId,
        new_transport: RealtimeTransportKind,
        last_acked_seq: u32,
        require_current_generation: bool,
    ) -> CoreResult<(Arc<Mutex<RealtimeSessionActor>>, Vec<WireFrame>)> {
        let expected_gen = if require_current_generation {
            Some(self.active_generation.load(Ordering::Acquire))
        } else {
            None
        };
        let claims = self.signer.verify(
            resume_token,
            caller_domain,
            expected_gen,
            unix_timestamp_secs(),
        )?;
        if claims.rt_session_id != rt_session_id {
            return Err(CoreError::realtime(
                RealtimeErrorCode::UnauthorizedSession,
                "SessionRegistry",
                "resume token session id mismatch",
            ));
        }
        let actor = {
            let map = self.sessions.lock().map_err(|_| {
                CoreError::realtime(
                    RealtimeErrorCode::SessionNotFound,
                    "SessionRegistry",
                    "session registry lock poisoned",
                )
            })?;
            map.get(rt_session_id).cloned().ok_or_else(|| {
                CoreError::realtime(
                    RealtimeErrorCode::SessionNotFound,
                    "SessionRegistry",
                    format!("unknown realtime session `{rt_session_id}`"),
                )
            })?
        };
        let missed = {
            let mut guard = actor.lock().map_err(|_| {
                CoreError::realtime(
                    RealtimeErrorCode::SessionNotFound,
                    "SessionRegistry",
                    "session actor mutex poisoned",
                )
            })?;
            if guard.config.isolation_domain != caller_domain {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::UnauthorizedSession,
                    "SessionRegistry",
                    "cross-tenant session access denied",
                ));
            }
            guard.resume_on_transport(new_transport, last_acked_seq)
        };
        Ok((actor, missed))
    }

    /// Closes and removes a session from the registry, reclaiming capacity immediately.
    pub fn close_session(&self, rt_session_id: &str) {
        if let Ok(mut map) = self.sessions.lock()
            && let Some(actor) = map.remove(rt_session_id)
            && let Ok(mut guard) = actor.lock()
        {
            guard.phase = SessionPhase::Closed;
            guard.cancel.cancel(1);
            guard.media_queue.clear();
        }
    }

    /// Records a trajectory event if a PRX tap is attached (strictly non-blocking).
    pub fn tap_event(&self, record: TrajectoryRecord) {
        if let Ok(guard) = self.trajectory_tap.lock()
            && let Some(ref tap) = *guard
        {
            tap.record_nonblocking(record);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::wire::TRACK_VIDEO_IN;

    #[test]
    fn rt05_context_pressure_and_1m_ceiling_fail_closed_without_retention() {
        let mut cfg = RealtimeSessionConfig::default();
        assert_eq!(cfg.max_context_tokens, 1_048_576);
        cfg.visual_retention.enabled = false;
        let mut actor = RealtimeSessionActor::new(cfg);

        // 80% -> no warning yet
        assert!(
            actor
                .account_context_tokens(838_000, 100)
                .unwrap()
                .is_none()
        );
        // Cross 85% -> emits ContextPressure frame
        let warn = actor.account_context_tokens(60_000, 200).unwrap();
        assert_eq!(warn.unwrap().header.kind, FrameKind::ContextPressure);
        // Exceed 1M ceiling -> error 84 ContextCeilingReached
        let err = actor.account_context_tokens(200_000, 300).unwrap_err();
        assert_eq!(
            err.realtime_code(),
            Some(RealtimeErrorCode::ContextCeilingReached)
        );
    }

    #[test]
    fn rt07_playback_cursor_and_barge_in_truncate_precision() {
        let mut actor = RealtimeSessionActor::new(RealtimeSessionConfig::default());
        actor.active_context_tokens = 100;
        actor.playback_cursor.reset_for_turn(100);
        actor.emit_text_delta("Hello", 120, 5, false, 1).unwrap();
        actor.emit_text_delta(" world", 250, 11, false, 2).unwrap();
        actor.emit_text_delta(" today", 400, 17, false, 3).unwrap();

        // Client interrupts at audio_end_ms = 260 -> keeps tokens up to 250 ms (pos 102)
        let target = actor.trigger_interrupt(Some(260)).unwrap();
        assert_eq!(target, 102);
        assert_eq!(actor.active_context_tokens, 102);

        // Out of range audio_end_ms = 9999 -> error 78
        let oob = actor.trigger_interrupt(Some(9999)).unwrap_err();
        assert_eq!(
            oob.realtime_code(),
            Some(RealtimeErrorCode::TruncateOutOfRange)
        );
    }

    #[test]
    fn rt15_rt18_rt19_rt20_stale_frame_guard_modality_gate_hotswap_and_isolation() {
        let signer = ResumeTokenSigner::from_secret([0x11; 32]);
        let reg = SessionRegistry::new(2, "bind-g0", 0, signer);
        let dom_a = IsolationDomainId::try_private(1).unwrap();
        let dom_b = IsolationDomainId::try_private(2).unwrap();

        // Text-only session rejects audio/video with 74 UnsupportedModality (RT18)
        let (sess_a, tok_a) = reg
            .create_session(
                dom_a,
                RealtimeTransportKind::QuicNative,
                MediaModalityFlags::text_only(),
                1_048_576,
                250,
                VisualRetentionPolicy::default(),
            )
            .unwrap();
        {
            let guard = sess_a.lock().unwrap();
            assert_eq!(
                guard
                    .check_modality_allowed(FrameKind::AudioInputChunk)
                    .unwrap_err()
                    .realtime_code(),
                Some(RealtimeErrorCode::UnsupportedModality)
            );
            assert_eq!(
                guard
                    .check_modality_allowed(FrameKind::VideoFrameChunk)
                    .unwrap_err()
                    .realtime_code(),
                Some(RealtimeErrorCode::UnsupportedModality)
            );
        }

        // Omni session tests DeadlineFrameQueue (RT15) + StaleFrameActionGuard (RT17)
        let (sess_b, _tok_b) = reg
            .create_session(
                dom_b,
                RealtimeTransportKind::WebTransportH3,
                MediaModalityFlags::full_omni(),
                1_048_576,
                250,
                VisualRetentionPolicy::default(),
            )
            .unwrap();
        {
            let mut guard = sess_b.lock().unwrap();
            // Stale video frame (age 500ms > 250ms) -> dropped with 77
            let stale_v = WireFrame::new(
                FrameKind::VideoFrameChunk,
                0,
                TRACK_VIDEO_IN,
                CodecId::Jpeg,
                1,
                1_000_000,
                vec![0xFF, 0xD8],
            )
            .unwrap();
            assert_eq!(
                guard
                    .ingest_video_frame(stale_v, 1_500_000)
                    .unwrap_err()
                    .realtime_code(),
                Some(RealtimeErrorCode::StaleMediaDropped)
            );
            // Fresh video frame seq=2 at 1_500_000 us
            let fresh_v = WireFrame::new(
                FrameKind::VideoFrameChunk,
                0,
                TRACK_VIDEO_IN,
                CodecId::Jpeg,
                2,
                1_500_000,
                vec![0xFF, 0xD8],
            )
            .unwrap();
            guard.ingest_video_frame(fresh_v, 1_550_000).unwrap();

            // Action targeting old seq=1 -> rejected_stale_frame!
            let prop = ActionProposalPayload {
                action_id: "act_1".to_string(),
                observed_frame_seq: 1,
                action_lease_ms: 500,
                action_kind: "click".to_string(),
                coord: Some(CoordNorm1000::new(500, 500).unwrap()),
            };
            let (fb, _wire) = guard.evaluate_action_proposal(&prop, 1_560_000).unwrap();
            assert_eq!(fb.status, "rejected_stale_frame");
            assert_eq!(fb.latest_frame_seq, 2);
        }

        // Capacity cap exceeded (3rd session when max=2) -> 75 SessionCapacityExceeded
        assert_eq!(
            reg.create_session(
                dom_a,
                RealtimeTransportKind::TcpWebSocket,
                MediaModalityFlags::text_only(),
                1_048_576,
                250,
                VisualRetentionPolicy::default(),
            )
            .err()
            .and_then(|e| e.realtime_code()),
            Some(RealtimeErrorCode::SessionCapacityExceeded)
        );

        // Dynamic capacity update (`--max-realtime-sessions`) enforces new cap immediately.
        reg.set_max_sessions(3);
        assert_eq!(reg.max_sessions(), 3);
        let (sess_c, _) = reg
            .create_session(
                dom_a,
                RealtimeTransportKind::TcpWebSocket,
                MediaModalityFlags::text_only(),
                1_048_576,
                250,
                VisualRetentionPolicy::default(),
            )
            .unwrap();
        let rt_id_c = sess_c.lock().unwrap().config.rt_session_id.clone();
        assert_eq!(
            reg.create_session(
                dom_a,
                RealtimeTransportKind::TcpWebSocket,
                MediaModalityFlags::text_only(),
                1_048_576,
                250,
                VisualRetentionPolicy::default(),
            )
            .err()
            .and_then(|e| e.realtime_code()),
            Some(RealtimeErrorCode::SessionCapacityExceeded)
        );
        reg.close_session(&rt_id_c);
        reg.set_max_sessions(2);

        // Emit frame on sess_a, then migrate QUIC -> WS with ResumeToken (RT13)
        let rt_id_a = {
            let mut guard = sess_a.lock().unwrap();
            guard.emit_text_delta("delta1", 50, 6, false, 100).unwrap();
            guard
                .emit_text_delta("delta2", 100, 12, false, 200)
                .unwrap();
            guard.config.rt_session_id.clone()
        };

        // Cross-tenant resume attempt fails closed with 71 (RT20)
        assert_eq!(
            reg.resume_session(
                &rt_id_a,
                &tok_a,
                dom_b,
                RealtimeTransportKind::TcpWebSocket,
                0,
                true,
            )
            .err()
            .and_then(|e| e.realtime_code()),
            Some(RealtimeErrorCode::UnauthorizedSession)
        );

        // Same-tenant resume replays missed frames after last_acked_seq=1
        let (_resumed, missed) = reg
            .resume_session(
                &rt_id_a,
                &tok_a,
                dom_a,
                RealtimeTransportKind::TcpWebSocket,
                1,
                true,
            )
            .unwrap();
        assert_eq!(missed.len(), 1);
        assert_eq!(missed[0].payload_as_str().unwrap(), "delta2");

        // HotSwap generation advances to 1 -> strict generation check fails with 80 (RT19)
        reg.publish_new_generation("bind-g1", 1);
        assert_eq!(
            reg.resume_session(
                &rt_id_a,
                &tok_a,
                dom_a,
                RealtimeTransportKind::TcpWebSocket,
                2,
                true,
            )
            .err()
            .and_then(|e| e.realtime_code()),
            Some(RealtimeErrorCode::GenerationEpochMismatch)
        );
    }

    #[test]
    fn phase0_session_update_turn_params_merge_override_and_reject_invalid() {
        let mut actor = RealtimeSessionActor::new(RealtimeSessionConfig::default());
        assert_eq!(
            actor.config.max_context_tokens,
            DEFAULT_REALTIME_MAX_CONTEXT_TOKENS
        );

        let init_payload = json!({
            "system_prompt": "Translate Chinese to English concisely.",
            "enable_thinking": false,
            "temperature": 0.15,
            "max_tokens": 192,
            "shared_prefix_hint": "dir:zh->en",
            "stop_sequences": ["</translation>", "\n\n"]
        })
        .to_string();
        let (updated, params) = actor.apply_session_update(init_payload.as_bytes()).unwrap();
        assert!(updated);
        assert_eq!(
            params.system_prompt.as_deref(),
            Some("Translate Chinese to English concisely.")
        );
        assert_eq!(params.enable_thinking, Some(false));
        assert!((params.temperature.unwrap() - 0.15).abs() < 1e-4);
        assert_eq!(params.max_tokens, Some(192));
        assert_eq!(params.shared_prefix_hint.as_deref(), Some("dir:zh->en"));
        assert_eq!(
            params.stop_sequences,
            vec!["</translation>".to_string(), "\n\n".to_string()]
        );

        // OpenAI Realtime aliases inside nested `session` envelope + partial merge preserves untouched fields
        let alias_payload = json!({
            "session": {
                "instructions": "Translate English to Chinese concisely.",
                "chat_template_kwargs": { "enable_thinking": false },
                "max_output_tokens": 256,
                "stop": "</zh>"
            }
        })
        .to_string();
        let (updated2, params2) = actor
            .apply_session_update(alias_payload.as_bytes())
            .unwrap();
        assert!(updated2);
        assert_eq!(
            params2.system_prompt.as_deref(),
            Some("Translate English to Chinese concisely.")
        );
        assert_eq!(params2.max_tokens, Some(256));
        assert_eq!(params2.shared_prefix_hint.as_deref(), Some("dir:zh->en"));
        assert_eq!(params2.stop_sequences, vec!["</zh>".to_string()]);

        // Per-turn override does not mutate actor.turn_params
        let effective = actor
            .turn_params
            .with_json_overrides(&json!({
                "response": {
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "enable_thinking": true,
                    "shared_prefix_hint": "dir:en->zh"
                }
            }))
            .unwrap();
        assert_eq!(effective.temperature, Some(0.0));
        assert_eq!(effective.max_tokens, Some(64));
        assert_eq!(effective.enable_thinking, Some(true));
        assert_eq!(effective.shared_prefix_hint.as_deref(), Some("dir:en->zh"));
        assert_eq!(actor.turn_params.max_tokens, Some(256));
        assert_eq!(actor.turn_params.enable_thinking, Some(false));

        // emit_session_updated marks updated=true and carries turn_params snapshot
        let ack = actor.emit_session_updated(42_000).unwrap();
        assert_eq!(ack.header.kind, FrameKind::SessionReady);
        let ack_json: serde_json::Value = serde_json::from_slice(&ack.payload).unwrap();
        assert_eq!(ack_json["updated"], serde_json::Value::Bool(true));
        assert_eq!(ack_json["turn_params"]["enable_thinking"], json!(false));

        // Invalid temperature / wrong field types fail closed with code 73
        for bad in [
            json!({ "temperature": -0.1 }),
            json!({ "temperature": 12.5 }),
            json!({ "enable_thinking": "false" }),
            json!({ "max_tokens": -5 }),
            json!({ "stop_sequences": [123] }),
        ] {
            let err = actor
                .apply_session_update(bad.to_string().as_bytes())
                .unwrap_err();
            assert_eq!(
                err.realtime_code(),
                Some(RealtimeErrorCode::FrameProtocolViolation)
            );
        }
    }

    #[test]
    fn audit19_r01_r02_r03_r04_actor_interrupt_replay_atomic_update_and_1m_ceiling() {
        let mut actor = RealtimeSessionActor::new(RealtimeSessionConfig::default());
        let _ = actor.mark_ready("tok", 1200).unwrap();

        // R03: Rejected session.update containing valid instructions + invalid temperature 11
        // MUST leave previous system_prompt completely untouched!
        actor
            .apply_session_update(
                json!({ "instructions": "Original system prompt", "temperature": 0.4 })
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        let bad_update = json!({
            "instructions": "Corrupted system prompt",
            "temperature": 11.0
        });
        assert!(
            actor
                .apply_session_update(bad_update.to_string().as_bytes())
                .is_err()
        );
        assert_eq!(
            actor.turn_params.system_prompt.as_deref(),
            Some("Original system prompt"),
            "R03: rejected session.update must not partially overwrite instructions"
        );
        assert_eq!(actor.turn_params.temperature, Some(0.4));

        // R01: Emit 40ms then request invalid truncate at 41ms -> phase remains Idle & cancel un-cancelled!
        let f_a = actor.emit_text_delta("A", 40, 1, false, 1000).unwrap();
        let err_41 = actor.trigger_interrupt(Some(41)).unwrap_err();
        assert_eq!(
            err_41.realtime_code(),
            Some(RealtimeErrorCode::TruncateOutOfRange)
        );
        assert_eq!(
            actor.phase,
            SessionPhase::Idle,
            "R01: invalid truncate must not leave actor stuck in Interrupting"
        );
        assert!(
            !actor.cancel.is_cancelled(),
            "R01: invalid truncate must not cancel active token"
        );

        // R02: Emit B (80ms), truncate back to A (40ms), then reconnect acking A -> MUST NOT replay B!
        let _f_b = actor.emit_text_delta("B", 80, 2, false, 2000).unwrap();
        let pos_after_rb = actor.trigger_interrupt(Some(40)).unwrap();
        assert_eq!(pos_after_rb, 1);
        let replayed =
            actor.resume_on_transport(RealtimeTransportKind::TcpWebSocket, f_a.header.seq);
        assert!(
            replayed.iter().all(|f| f.payload != b"B"),
            "R02: reconnect must never replay truncated output B, got {replayed:?}"
        );

        // R04: active_context_tokens at 1,048,576 ceiling -> emit_text_delta MUST fail closed & not increment!
        actor.active_context_tokens = DEFAULT_REALTIME_MAX_CONTEXT_TOKENS;
        let err_1m = actor.emit_text_delta("X", 120, 3, false, 3000).unwrap_err();
        assert_eq!(
            err_1m.realtime_code(),
            Some(RealtimeErrorCode::ContextCeilingReached)
        );
        assert_eq!(
            actor.active_context_tokens, DEFAULT_REALTIME_MAX_CONTEXT_TOKENS,
            "R04: failed emit_text_delta must not increment active_context_tokens past 1M"
        );
    }
}
