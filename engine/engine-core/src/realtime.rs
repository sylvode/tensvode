//! Engine-level incremental full-duplex session trait (`RealtimeModelSession`), checkpoint
//! memory ledger, 1M context governance types, and rollback receipts (Spec §4).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tensvode_core_error::{CoreError, CoreResult, RealtimeErrorCode};
pub use tensvode_runtime_cancel::CancellationToken;

/// Canonical 1M baseline context window (`1,048,576` tokens).
pub const REALTIME_BASELINE_CONTEXT_1M: usize = 1_048_576;

/// Initial dynamically allocated KV window per realtime session (`4K` tokens, grows on demand).
pub const REALTIME_INITIAL_KV_WINDOW: usize = 4_096;

/// Default periodic DeltaNet/SSM/MTP state checkpoint stride (`16` decode tokens).
pub const DEFAULT_STATE_CHECKPOINT_STRIDE: usize = 16;

/// Default chunked prefill slice size (`512` tokens).
pub const DEFAULT_REALTIME_PREFILL_CHUNK: usize = 512;

/// Honest hardware & modality capabilities reported by a [`RealtimeModelSession`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RealtimeModelCapabilities {
    pub model_family: String,
    pub supports_audio_in: bool,
    pub supports_audio_out: bool,
    pub supports_video_in: bool,
    pub supports_zero_copy_kv_truncate: bool,
    pub requires_recurrent_state_checkpoint: bool,
    pub max_context_tokens: usize,
    pub initial_kv_tokens: usize,
    pub checkpoint_stride_tokens: usize,
}

impl RealtimeModelCapabilities {
    /// Text-only 1M-baseline capability profile.
    #[must_use]
    pub fn text_only(model_family: impl Into<String>, requires_recurrent: bool) -> Self {
        Self {
            model_family: model_family.into(),
            supports_audio_in: false,
            supports_audio_out: false,
            supports_video_in: false,
            supports_zero_copy_kv_truncate: true,
            requires_recurrent_state_checkpoint: requires_recurrent,
            max_context_tokens: REALTIME_BASELINE_CONTEXT_1M,
            initial_kv_tokens: REALTIME_INITIAL_KV_WINDOW,
            checkpoint_stride_tokens: DEFAULT_STATE_CHECKPOINT_STRIDE,
        }
    }
}

/// One incremental multimodal or token input chunk appended to a live [`RealtimeModelSession`].
#[derive(Clone, Debug)]
pub enum StreamInputChunk {
    /// Pre-tokenized integer token IDs.
    TextTokens(Vec<u32>),
    /// Raw UTF-8 text to tokenize and prefill incrementally.
    TextUtf8(String),
    /// Streaming Log-Mel audio feature frames (`[n_mels, n_frames]`).
    AudioFeatures {
        mel_frames: Vec<f32>,
        n_mels: usize,
        n_frames: usize,
        pts_us: u64,
    },
    /// Streaming video / desktop dirty-rect projected visual tokens with 3D M-RoPE grid.
    VideoEmbeddings {
        frame_seq: u32,
        is_keyframe: bool,
        token_embeddings: Vec<f32>,
        n_tokens: usize,
        grid_thw: [u32; 3],
        pts_us: u64,
    },
}

/// Receipt emitted after incrementally prefilling a [`StreamInputChunk`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppendReceipt {
    pub appended_tokens: usize,
    pub current_context_tokens: usize,
    pub allocated_kv_capacity: usize,
    pub prefill_chunks_executed: usize,
    pub visual_frames_compacted: usize,
    pub context_pressure_triggered: bool,
}

/// Sampling and chunked-prefill execution parameters for one realtime decode turn.
#[derive(Clone, Debug, PartialEq)]
pub struct RealtimeDecodeOptions {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub prefill_chunk_tokens: usize,
    pub stop_token_ids: Vec<u32>,
}

impl Default for RealtimeDecodeOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            temperature: 0.0,
            top_p: 1.0,
            prefill_chunk_tokens: DEFAULT_REALTIME_PREFILL_CHUNK,
            stop_token_ids: Vec::new(),
        }
    }
}

/// Single emitted token event yielded during incremental decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeStepEvent {
    pub token_id: u32,
    pub text_delta: String,
    pub token_pos: usize,
    pub is_eos: bool,
}

/// Completion summary for one `decode_until_eot` turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodeTurnSummary {
    pub emitted_tokens: usize,
    pub cancelled: bool,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub final_context_tokens: usize,
}

/// Exact audit receipt returned by `interrupt_and_truncate` / `restore_anchor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TruncateReceipt {
    pub old_token_pos: usize,
    pub new_token_pos: usize,
    pub restored_anchor_pos: usize,
    pub replayed_tokens: usize,
    pub cuda_graph_invalidated: bool,
    pub rollback_ms: f64,
}

/// Snapshot anchor recorded at turn boundaries and every `K` decode tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionAnchor {
    pub token_pos: usize,
    pub turn_index: u32,
    pub state_bytes: usize,
    pub checksum_u64: u64,
}

/// Hard global memory ledger governing DeltaNet/SSM/MTP State Ring Checkpoints across sessions
/// (`--max-checkpoint-ring-mib`, default `512 MiB`, Spec §4.3).
#[derive(Clone, Debug)]
pub struct CheckpointRingLedger {
    max_bytes: usize,
    used_bytes: Arc<AtomicUsize>,
}

impl CheckpointRingLedger {
    /// Creates a checkpoint ring memory ledger capped at `max_mib` MiB.
    #[must_use]
    pub fn with_max_mib(max_mib: usize) -> Self {
        Self::with_max_bytes(max_mib.max(1).saturating_mul(1024 * 1024))
    }

    /// Creates a checkpoint ring memory ledger with an exact byte cap.
    #[must_use]
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            max_bytes: max_bytes.max(1),
            used_bytes: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Attempts to reserve `bytes` atomically; returns `75 (SessionCapacityExceeded)` if budget
    /// would be exceeded.
    pub fn try_reserve(&self, bytes: usize) -> CoreResult<()> {
        loop {
            let cur = self.used_bytes.load(Ordering::Acquire);
            let next = cur.saturating_add(bytes);
            if next > self.max_bytes {
                return Err(CoreError::realtime(
                    RealtimeErrorCode::SessionCapacityExceeded,
                    "CheckpointRingLedger",
                    format!(
                        "checkpoint ring reservation {bytes} B would exceed budget {} B (used {} B)",
                        self.max_bytes, cur
                    ),
                ));
            }
            if self
                .used_bytes
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(());
            }
        }
    }

    /// Releases previously reserved checkpoint bytes back into the ledger.
    pub fn release(&self, bytes: usize) {
        let _ = self
            .used_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_sub(bytes))
            });
    }

    #[must_use]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes.load(Ordering::Acquire)
    }

    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }
}

/// Core engine-level incremental full-duplex session trait implemented across all Tensvode model
/// families (`Dense GQA`, `Gemma4 Global+SWA`, `Qwen3.5/Qwen4 DeltaNet`, `Inkling2`, `DS41`).
pub trait RealtimeModelSession: Send {
    /// Reports honest model family, modality, KV truncation, and 1M context capabilities.
    fn capabilities(&self) -> RealtimeModelCapabilities;

    /// Current logical sequence length in tokens.
    fn current_token_pos(&self) -> usize;

    /// Currently allocated dynamic KV capacity in tokens (`4K -> 1M`).
    fn allocated_kv_capacity(&self) -> usize;

    /// Appends incremental text/audio/video inputs using chunked prefill (`prefill_chunk_tokens`).
    fn append_input_chunk(
        &mut self,
        chunk: StreamInputChunk,
        prefill_chunk_tokens: usize,
    ) -> CoreResult<AppendReceipt>;

    /// Runs incremental autoregressive decode yielding tokens to `on_step`, checking `cancel`
    /// before every decode step for immediate barge-in preemption.
    fn decode_until_eot(
        &mut self,
        opts: &RealtimeDecodeOptions,
        cancel: &CancellationToken,
        on_step: &mut dyn FnMut(DecodeStepEvent) -> CoreResult<()>,
    ) -> CoreResult<DecodeTurnSummary>;

    /// Precisely interrupts and rolls back KV + recurrent state to `target_token_pos`
    /// (`<= current_token_pos`), invalidating any stale CUDA Graph capture.
    fn interrupt_and_truncate(&mut self, target_token_pos: usize) -> CoreResult<TruncateReceipt>;

    /// Records a state checkpoint anchor at the current `token_pos`.
    fn snapshot_anchor(&mut self) -> CoreResult<SessionAnchor>;

    /// Restores the state checkpoint at or immediately prior to `anchor_pos`.
    fn restore_anchor(&mut self, anchor_pos: usize) -> CoreResult<TruncateReceipt>;

    /// Compacts non-anchor visual frames when a rolling `VisualRetentionPolicy` is enabled,
    /// returning the number of evicted frames.
    fn compact_visual_frames(
        &mut self,
        max_active_frames: usize,
        keep_anchor_keyframes: usize,
    ) -> CoreResult<usize>;
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_ring_ledger_enforces_hard_budget_and_releases() {
        let ledger = CheckpointRingLedger::with_max_bytes(1024);
        assert!(ledger.try_reserve(600).is_ok());
        assert_eq!(ledger.used_bytes(), 600);
        let err = ledger.try_reserve(500).unwrap_err();
        assert_eq!(
            err.realtime_code(),
            Some(RealtimeErrorCode::SessionCapacityExceeded)
        );
        ledger.release(400);
        assert_eq!(ledger.used_bytes(), 200);
        assert!(ledger.try_reserve(500).is_ok());
    }
}
