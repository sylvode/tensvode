//! Real-time full-duplex incremental streaming C ABI extensions (Spec §8):
//! - `tv_session_open_realtime`
//! - `tv_session_append_tokens`
//! - `tv_session_append_audio`
//! - `tv_session_append_video_frame`
//! - `tv_session_interrupt_truncate`
//!
//! Uses `engine-ffi`'s generational `TvHandle` table (`catch_unwind` + handle poisoning +
//! `tv_handle_close` / `tv_handle_drain` safety) and honest `RealtimeErrorCode` mapping.

#![allow(unsafe_code)]

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, OnceLock};

use tensvode_core_error::RealtimeErrorCode;
use tensvode_engine_core::{
    CheckpointRingLedger, RealtimeModelSession, StreamInputChunk,
};
use tensvode_engine_sdk::{
    AudioMelConfig, HybridRealtimeModelSession, StreamingAudioMelFrontend, StreamingVideoFrontend,
    VideoFrameMeta, VideoGateOutcome, create_tier0_engine,
};

use crate::{
    SessionPayload, TV_ERR_INVALID_HANDLE, TV_ERR_NULL_PTR, TV_ERR_POISONED, TV_ERR_RUNTIME,
    TV_INVALID_HANDLE, TV_OK, TvHandle, acquire_session_call_lease, insert_session_payload,
    release_call_lease, set_last_error,
};

/// Real-time incremental session error code returned by `tv_session_append_*` / `truncate`:
/// `-74` unsupported modality, `-78` truncate out of range, `-84` context ceiling reached.
pub const TV_ERR_UNSUPPORTED_MODALITY: i32 = -74;
pub const TV_ERR_TRUNCATE_OUT_OF_RANGE: i32 = -78;
pub const TV_ERR_CONTEXT_CEILING: i32 = -84;

struct RealtimeFfiState {
    session: HybridRealtimeModelSession,
    audio_fe: Option<StreamingAudioMelFrontend>,
    video_fe: StreamingVideoFrontend,
}

impl RealtimeFfiState {
    fn new(enable_audio: bool, enable_video: bool) -> Self {
        let ledger = CheckpointRingLedger::with_max_mib(64);
        let session = HybridRealtimeModelSession::new_dense_gqa(
            "ffi-realtime-gqa",
            128,
            (enable_audio, enable_audio, enable_video),
            ledger,
        );
        let audio_fe = StreamingAudioMelFrontend::new(AudioMelConfig::whisper_80(), 160).ok();
        let video_fe = StreamingVideoFrontend::new(16, 2.0);
        Self {
            session,
            audio_fe,
            video_fe,
        }
    }
}

static REALTIME_STATES: OnceLock<Mutex<HashMap<TvHandle, Arc<Mutex<RealtimeFfiState>>>>> =
    OnceLock::new();

fn rt_map() -> &'static Mutex<HashMap<TvHandle, Arc<Mutex<RealtimeFfiState>>>> {
    REALTIME_STATES.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn remove_realtime_state_for_handle(handle: TvHandle) {
    if let Ok(mut map) = rt_map().lock() {
        let _ = map.remove(&handle);
    }
}

fn get_or_init_realtime_state(handle: TvHandle) -> Result<Arc<Mutex<RealtimeFfiState>>, i32> {
    let Ok(mut map) = rt_map().lock() else {
        set_last_error("realtime FFI state map mutex poisoned");
        return Err(TV_ERR_POISONED);
    };
    Ok(Arc::clone(
        map.entry(handle)
            .or_insert_with(|| Arc::new(Mutex::new(RealtimeFfiState::new(false, false)))),
    ))
}

fn map_realtime_err(err: &tensvode_core_error::CoreError) -> i32 {
    set_last_error(&err.to_string());
    match err.realtime_code() {
        Some(RealtimeErrorCode::UnsupportedModality) => TV_ERR_UNSUPPORTED_MODALITY,
        Some(RealtimeErrorCode::TruncateOutOfRange) => TV_ERR_TRUNCATE_OUT_OF_RANGE,
        Some(RealtimeErrorCode::ContextCeilingReached) => TV_ERR_CONTEXT_CEILING,
        Some(code) => -(i32::from(code.exit_code())),
        None => TV_ERR_RUNTIME,
    }
}

/// Opens a generational `TvHandle` pre-configured for incremental real-time streaming with
/// optional audio (`enable_audio != 0`) and video (`enable_video != 0`) encoders.
#[unsafe(no_mangle)]
pub extern "C" fn tv_session_open_realtime(enable_audio: u8, enable_video: u8) -> TvHandle {
    match catch_unwind(AssertUnwindSafe(|| {
        let handle = match insert_session_payload(SessionPayload::Tier0(create_tier0_engine())) {
            Ok(h) => h,
            Err(_) => return TV_INVALID_HANDLE,
        };
        if let Ok(mut map) = rt_map().lock() {
            map.insert(
                handle,
                Arc::new(Mutex::new(RealtimeFfiState::new(
                    enable_audio != 0,
                    enable_video != 0,
                ))),
            );
        }
        handle
    })) {
        Ok(h) => h,
        Err(_) => {
            set_last_error("panic caught in tv_session_open_realtime");
            TV_INVALID_HANDLE
        }
    }
}

/// Appends incremental token IDs to a live session (`Spec §8`).
///
/// # Safety
/// `token_ids` must point to `len` readable `u32` elements when `len > 0`; `out_context_tokens`
/// may be null or a valid writable pointer to `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_append_tokens(
    handle: TvHandle,
    token_ids: *const u32,
    len: usize,
    out_context_tokens: *mut usize,
) -> i32 {
    if len > 0 && token_ids.is_null() {
        set_last_error("token_ids is null with non-zero len");
        return TV_ERR_NULL_PTR;
    }
    let (slot_idx, _payload, _cancel) = match acquire_session_call_lease(handle, false) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let res = catch_unwind(AssertUnwindSafe(|| {
        let tokens = if len == 0 {
            Vec::new()
        } else {
            // SAFETY: caller guarantees `token_ids` points to `len` valid `u32` values.
            unsafe { std::slice::from_raw_parts(token_ids, len) }.to_vec()
        };
        let state = get_or_init_realtime_state(handle)?;
        let Ok(mut guard) = state.lock() else {
            set_last_error("realtime state mutex poisoned");
            return Err(TV_ERR_POISONED);
        };
        let receipt = guard
            .session
            .append_input_chunk(StreamInputChunk::TextTokens(tokens), 512)
            .map_err(|e| map_realtime_err(&e))?;
        if !out_context_tokens.is_null() {
            // SAFETY: caller passed a valid writable pointer.
            unsafe { *out_context_tokens = receipt.current_context_tokens };
        }
        Ok(TV_OK)
    }));
    match res {
        Ok(Ok(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Ok(Err(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Err(_) => {
            release_call_lease(slot_idx, true);
            set_last_error("panic caught in tv_session_append_tokens");
            TV_ERR_POISONED
        }
    }
}

/// Appends streaming mono `f32` PCM audio samples (`[-1.0, 1.0]`) to a live session (`Spec §8`).
/// Fails closed with `TV_ERR_UNSUPPORTED_MODALITY (-74)` on text-only models.
///
/// # Safety
/// `pcm_f32` must point to `sample_count` readable `f32` samples when `sample_count > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_append_audio(
    handle: TvHandle,
    pcm_f32: *const f32,
    sample_count: usize,
    _sample_rate: u32,
    pts_us: u64,
) -> i32 {
    if sample_count > 0 && pcm_f32.is_null() {
        set_last_error("pcm_f32 is null with non-zero sample_count");
        return TV_ERR_NULL_PTR;
    }
    let (slot_idx, _payload, _cancel) = match acquire_session_call_lease(handle, false) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let res = catch_unwind(AssertUnwindSafe(|| {
        let samples = if sample_count == 0 {
            &[]
        } else {
            // SAFETY: caller guarantees `pcm_f32` points to `sample_count` valid `f32` samples.
            unsafe { std::slice::from_raw_parts(pcm_f32, sample_count) }
        };
        let state = get_or_init_realtime_state(handle)?;
        let Ok(mut guard) = state.lock() else {
            set_last_error("realtime state mutex poisoned");
            return Err(TV_ERR_POISONED);
        };
        if !guard.session.capabilities().supports_audio_in {
            set_last_error("E_RT_UNSUPPORTED_MODALITY: session has no audio_in capability");
            return Err(TV_ERR_UNSUPPORTED_MODALITY);
        }
        let chunks = guard
            .audio_fe
            .as_mut()
            .map_or_else(Vec::new, |fe| fe.push_pcm_samples(samples));
        for c in chunks {
            let _ = guard
                .session
                .append_input_chunk(
                    StreamInputChunk::AudioFeatures {
                        mel_frames: c.normalized_data,
                        n_mels: c.n_mels,
                        n_frames: c.n_frames,
                        pts_us,
                    },
                    512,
                )
                .map_err(|e| map_realtime_err(&e))?;
        }
        Ok(TV_OK)
    }));
    match res {
        Ok(Ok(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Ok(Err(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Err(_) => {
            release_call_lease(slot_idx, true);
            set_last_error("panic caught in tv_session_append_audio");
            TV_ERR_POISONED
        }
    }
}

/// Appends one streaming RGB24 video/desktop frame through the Change-Delta Gate (`Spec §8`).
/// Fails closed with `TV_ERR_UNSUPPORTED_MODALITY (-74)` on text-only models.
///
/// # Safety
/// `rgb_bytes` must point to `byte_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_append_video_frame(
    handle: TvHandle,
    rgb_bytes: *const u8,
    byte_len: usize,
    width: u32,
    height: u32,
    frame_seq: u32,
    is_keyframe: u8,
    pts_us: u64,
) -> i32 {
    if rgb_bytes.is_null() || byte_len == 0 {
        set_last_error("rgb_bytes is null or empty");
        return TV_ERR_NULL_PTR;
    }
    let (slot_idx, _payload, _cancel) = match acquire_session_call_lease(handle, false) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `rgb_bytes` points to `byte_len` readable bytes.
        let rgb = unsafe { std::slice::from_raw_parts(rgb_bytes, byte_len) };
        let state = get_or_init_realtime_state(handle)?;
        let Ok(mut guard) = state.lock() else {
            set_last_error("realtime state mutex poisoned");
            return Err(TV_ERR_POISONED);
        };
        let supports_video = guard.session.capabilities().supports_video_in;
        let meta = VideoFrameMeta {
            frame_seq,
            pts_us,
            is_keyframe: is_keyframe != 0,
            width,
            height,
            dirty_rects: Vec::new(),
        };
        match guard
            .video_fe
            .ingest_rgb_frame(&meta, rgb, supports_video)
            .map_err(|e| map_realtime_err(&e))?
        {
            VideoGateOutcome::SkippedStatic { .. } => Ok(TV_OK),
            VideoGateOutcome::Encoded {
                frame_seq,
                is_keyframe,
                grid_thw,
                mrope_coords,
                patch_embeddings,
                ..
            } => {
                let _ = guard
                    .session
                    .append_input_chunk(
                        StreamInputChunk::VideoEmbeddings {
                            frame_seq,
                            is_keyframe,
                            token_embeddings: patch_embeddings,
                            n_tokens: mrope_coords.len(),
                            grid_thw,
                            pts_us,
                        },
                        512,
                    )
                    .map_err(|e| map_realtime_err(&e))?;
                Ok(TV_OK)
            }
        }
    }));
    match res {
        Ok(Ok(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Ok(Err(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Err(_) => {
            release_call_lease(slot_idx, true);
            set_last_error("panic caught in tv_session_append_video_frame");
            TV_ERR_POISONED
        }
    }
}

/// Immediately interrupts active generation on `handle` and truncates KV/state back to
/// `target_token_pos` (`Spec §8`).
///
/// # Safety
/// `out_new_pos` may be null or a valid writable pointer to `usize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_interrupt_truncate(
    handle: TvHandle,
    target_token_pos: usize,
    out_new_pos: *mut usize,
) -> i32 {
    if handle == TV_INVALID_HANDLE {
        return TV_ERR_INVALID_HANDLE;
    }
    let (slot_idx, _payload, cancel) = match acquire_session_call_lease(handle, false) {
        Ok(v) => v,
        Err(rc) => return rc,
    };
    cancel.cancel(1);
    let res = catch_unwind(AssertUnwindSafe(|| {
        let state = get_or_init_realtime_state(handle)?;
        let Ok(mut guard) = state.lock() else {
            set_last_error("realtime state mutex poisoned");
            return Err(TV_ERR_POISONED);
        };
        let receipt = guard
            .session
            .interrupt_and_truncate(target_token_pos)
            .map_err(|e| map_realtime_err(&e))?;
        if !out_new_pos.is_null() {
            // SAFETY: caller passed a valid writable pointer.
            unsafe { *out_new_pos = receipt.new_token_pos };
        }
        Ok(TV_OK)
    }));
    match res {
        Ok(Ok(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Ok(Err(rc)) => {
            release_call_lease(slot_idx, false);
            rc
        }
        Err(_) => {
            release_call_lease(slot_idx, true);
            set_last_error("panic caught in tv_session_interrupt_truncate");
            TV_ERR_POISONED
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{tv_handle_close, tv_handle_drain};

    #[test]
    fn ffi_realtime_append_tokens_audio_video_truncate_and_modality_gate() {
        // Text-only handle rejects audio/video with -74
        let h_txt = tv_session_open_realtime(0, 0);
        assert_ne!(h_txt, TV_INVALID_HANDLE);
        let toks = [1_u32, 2, 3, 4, 5, 6];
        let mut ctx_len = 0_usize;
        unsafe {
            assert_eq!(
                tv_session_append_tokens(h_txt, toks.as_ptr(), toks.len(), &mut ctx_len),
                TV_OK
            );
            assert_eq!(ctx_len, 6);
            let pcm = [0.1_f32; 320];
            assert_eq!(
                tv_session_append_audio(h_txt, pcm.as_ptr(), pcm.len(), 16_000, 1000),
                TV_ERR_UNSUPPORTED_MODALITY
            );
            let mut new_pos = 0_usize;
            assert_eq!(tv_session_interrupt_truncate(h_txt, 3, &mut new_pos), TV_OK);
            assert_eq!(new_pos, 3);
            assert_eq!(
                tv_session_interrupt_truncate(h_txt, 99, &mut new_pos),
                TV_ERR_TRUNCATE_OUT_OF_RANGE
            );
        }
        assert_eq!(tv_handle_close(h_txt), TV_OK);
        assert_eq!(tv_handle_drain(h_txt), TV_OK);

        // Omni handle accepts audio + video cleanly
        let h_omni = tv_session_open_realtime(1, 1);
        let pcm = [0.25_f32; 3200];
        let rgb = vec![128_u8; 32 * 32 * 3];
        unsafe {
            assert_eq!(
                tv_session_append_audio(h_omni, pcm.as_ptr(), pcm.len(), 16_000, 1000),
                TV_OK
            );
            assert_eq!(
                tv_session_append_video_frame(h_omni, rgb.as_ptr(), rgb.len(), 32, 32, 1, 1, 2000),
                TV_OK
            );
        }
        assert_eq!(tv_handle_close(h_omni), TV_OK);
        assert_eq!(tv_handle_drain(h_omni), TV_OK);
    }
}
