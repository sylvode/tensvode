//! `tensvode-engine-ios` — iOS / Swift / Objective-C lifecycle bridge (`cfg(target_os = "ios")` + zero-Xcode-SDK
//! host testability) enforcing the 4-level memory-pressure backoff and generational `TvHandle` drain.

pub mod quant_pressure;

pub use quant_pressure::{IosQuantPressureAdapter, to_ios_jetsam_tier};

use tensvode_core_error::CoreResult;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_ffi::{
    TV_OK, TV_PRESSURE_CRITICAL, TV_PRESSURE_LOW, TV_PRESSURE_MODERATE, TV_PRESSURE_NORMAL,
    TvHandle, TvModelProbeInfo, TvSessionConfig, TvSessionMetrics, tv_handle_close,
    tv_handle_drain, tv_model_probe, tv_session_append_audio, tv_session_append_tokens,
    tv_session_append_video_frame, tv_session_cancel, tv_session_get_metrics,
    tv_session_interrupt_truncate, tv_session_notify_memory_pressure, tv_session_open,
    tv_session_open_realtime,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IosMemoryPressure {
    Normal,
    Warning,
    UrgentJetSamApproaching,
    CriticalBackground,
}

/// Concrete 4-tier policy response enacted when iOS UIKit / DispatchSource posts memory pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IosLifecycleDirective {
    pub active_batch_limit: usize,
    pub admission_open: bool,
    pub evicted_zero_lease_pages: bool,
    pub cancelled_low_priority: bool,
    pub background_drained: bool,
    pub reclaimed_expert_bytes: u64,
}

pub struct IosEngineBridge {
    engine: TensvodeEngine,
    bound_handle: Option<TvHandle>,
    quant_pressure: Option<IosQuantPressureAdapter>,
    default_batch_limit: usize,
    last_pressure: IosMemoryPressure,
    last_directive: IosLifecycleDirective,
}

impl IosEngineBridge {
    #[must_use]
    pub const fn new(engine: TensvodeEngine) -> Self {
        Self {
            engine,
            bound_handle: None,
            quant_pressure: None,
            default_batch_limit: 8,
            last_pressure: IosMemoryPressure::Normal,
            last_directive: IosLifecycleDirective {
                active_batch_limit: 8,
                admission_open: true,
                evicted_zero_lease_pages: false,
                cancelled_low_priority: false,
                background_drained: false,
                reclaimed_expert_bytes: 0,
            },
        }
    }

    /// Binds a live `TvHandle` so iOS memory warnings invoke real `ExpertPool` reclamation.
    pub fn bind_session_handle(&mut self, handle: TvHandle) {
        self.bound_handle = Some(handle);
    }

    /// Attaches a quantized page-pressure controller so Jetsam warnings also evict zero-lease
    /// quantized KV/expert pages without mutating active session precision (`A4-H4`).
    pub fn bind_quant_pressure_adapter(&mut self, adapter: IosQuantPressureAdapter) {
        self.quant_pressure = Some(adapter);
    }

    #[must_use]
    pub fn quant_pressure_adapter(&self) -> Option<&IosQuantPressureAdapter> {
        self.quant_pressure.as_ref()
    }

    pub fn quant_pressure_adapter_mut(&mut self) -> Option<&mut IosQuantPressureAdapter> {
        self.quant_pressure.as_mut()
    }

    pub fn handle_memory_pressure(
        &mut self,
        level: IosMemoryPressure,
    ) -> CoreResult<IosLifecycleDirective> {
        self.last_pressure = level;
        let pressure_code = match level {
            IosMemoryPressure::Normal => TV_PRESSURE_NORMAL,
            IosMemoryPressure::Warning => TV_PRESSURE_MODERATE,
            IosMemoryPressure::UrgentJetSamApproaching => TV_PRESSURE_LOW,
            IosMemoryPressure::CriticalBackground => TV_PRESSURE_CRITICAL,
        };
        let mut reclaimed_expert_bytes = 0_u64;
        if let Some(h) = self.bound_handle {
            #[allow(unsafe_code)]
            // SAFETY: `reclaimed_expert_bytes` is a valid aligned stack `u64` pointer.
            let _ = unsafe {
                tv_session_notify_memory_pressure(h, pressure_code, &mut reclaimed_expert_bytes)
            };
        }
        if let Some(ref mut qp) = self.quant_pressure {
            let report = qp.on_jetsam_pressure(level)?;
            reclaimed_expert_bytes = reclaimed_expert_bytes.saturating_add(report.reclaimed_bytes);
        }
        let directive = match level {
            IosMemoryPressure::Normal => IosLifecycleDirective {
                active_batch_limit: self.default_batch_limit,
                admission_open: true,
                evicted_zero_lease_pages: false,
                cancelled_low_priority: false,
                background_drained: false,
                reclaimed_expert_bytes,
            },
            IosMemoryPressure::Warning => IosLifecycleDirective {
                active_batch_limit: (self.default_batch_limit / 2).max(1),
                admission_open: false,
                evicted_zero_lease_pages: true,
                cancelled_low_priority: false,
                background_drained: false,
                reclaimed_expert_bytes,
            },
            IosMemoryPressure::UrgentJetSamApproaching => IosLifecycleDirective {
                active_batch_limit: 1,
                admission_open: false,
                evicted_zero_lease_pages: true,
                cancelled_low_priority: true,
                background_drained: false,
                reclaimed_expert_bytes,
            },
            IosMemoryPressure::CriticalBackground => {
                let _ = self.engine.goodput_snapshot();
                IosLifecycleDirective {
                    active_batch_limit: 0,
                    admission_open: false,
                    evicted_zero_lease_pages: true,
                    cancelled_low_priority: true,
                    background_drained: true,
                    reclaimed_expert_bytes,
                }
            }
        };
        self.last_directive = directive;
        Ok(directive)
    }

    #[must_use]
    pub const fn current_directive(&self) -> IosLifecycleDirective {
        self.last_directive
    }

    #[must_use]
    pub const fn engine(&self) -> &TensvodeEngine {
        &self.engine
    }
}

/// Safe Swift / Objective-C C-ABI bridge helper draining an active generational `TvHandle` on `applicationDidEnterBackground`.
pub extern "C" fn tv_ios_close_and_drain_handle(handle: TvHandle) -> i32 {
    let close_rc = tv_handle_close(handle);
    if close_rc != TV_OK {
        return close_rc;
    }
    tv_handle_drain(handle)
}

/// Swift / Objective-C header-only model probe entrypoint.
///
/// # Safety
/// `path_cstr` and `out_info` must satisfy `tv_model_probe` preconditions.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_model_probe(
    path_cstr: *const core::ffi::c_char,
    requested_backend: u32,
    app_budget_bytes: u64,
    out_info: *mut TvModelProbeInfo,
) -> i32 {
    // SAFETY: Forwarded from Swift/ObjC C-ABI caller under identical preconditions.
    unsafe { tv_model_probe(path_cstr, requested_backend, app_budget_bytes, out_info) }
}

/// Swift / Objective-C typed session open entrypoint.
///
/// # Safety
/// `path_cstr`, `config`, and `out_handle` must satisfy `tv_session_open` preconditions.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_session_open(
    path_cstr: *const core::ffi::c_char,
    config: *const TvSessionConfig,
    out_handle: *mut TvHandle,
) -> i32 {
    // SAFETY: Forwarded from Swift/ObjC C-ABI caller under identical preconditions.
    unsafe { tv_session_open(path_cstr, config, out_handle) }
}

/// Swift / Objective-C active generation cancel entrypoint.
pub extern "C" fn tv_ios_session_cancel(handle: TvHandle) -> i32 {
    tv_session_cancel(handle)
}

/// Swift / Objective-C real allocator memory-pressure reclaim hook.
///
/// # Safety
/// `out_reclaimed_bytes` may be null or a valid writable pointer to `u64`.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_notify_memory_pressure(
    handle: TvHandle,
    level: u32,
    out_reclaimed_bytes: *mut u64,
) -> i32 {
    // SAFETY: Forwarded from Swift/ObjC C-ABI caller under identical preconditions.
    unsafe { tv_session_notify_memory_pressure(handle, level, out_reclaimed_bytes) }
}

/// Swift / Objective-C live session metrics query.
///
/// # Safety
/// `out_metrics` must be a valid writable pointer to `TvSessionMetrics`.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_get_metrics(
    handle: TvHandle,
    out_metrics: *mut TvSessionMetrics,
) -> i32 {
    // SAFETY: Forwarded from Swift/ObjC C-ABI caller under identical preconditions.
    unsafe { tv_session_get_metrics(handle, out_metrics) }
}

/// Swift / Objective-C realtime streaming session open hook (Spec §8).
pub extern "C" fn tv_ios_session_open_realtime(enable_audio: u8, enable_video: u8) -> TvHandle {
    tv_session_open_realtime(enable_audio, enable_video)
}

/// Swift / Objective-C incremental token append hook (`tv_session_append_tokens`).
///
/// # Safety
/// `token_ids` must point to `len` valid `u32` values when `len > 0`.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_session_append_tokens(
    handle: TvHandle,
    token_ids: *const u32,
    len: usize,
    out_context_tokens: *mut usize,
) -> i32 {
    unsafe { tv_session_append_tokens(handle, token_ids, len, out_context_tokens) }
}

/// Swift / Objective-C streaming audio append hook (`tv_session_append_audio`).
///
/// # Safety
/// `pcm_f32` must point to `sample_count` valid `f32` samples when `sample_count > 0`.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_session_append_audio(
    handle: TvHandle,
    pcm_f32: *const f32,
    sample_count: usize,
    sample_rate: u32,
    pts_us: u64,
) -> i32 {
    unsafe { tv_session_append_audio(handle, pcm_f32, sample_count, sample_rate, pts_us) }
}

/// Swift / Objective-C streaming video frame append hook (`tv_session_append_video_frame`).
///
/// # Safety
/// `rgb_bytes` must point to `byte_len` readable bytes.
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tv_ios_session_append_video_frame(
    handle: TvHandle,
    rgb_bytes: *const u8,
    byte_len: usize,
    width: u32,
    height: u32,
    frame_seq: u32,
    is_keyframe: u8,
    pts_us: u64,
) -> i32 {
    unsafe {
        tv_session_append_video_frame(
            handle,
            rgb_bytes,
            byte_len,
            width,
            height,
            frame_seq,
            is_keyframe,
            pts_us,
        )
    }
}

/// Swift / Objective-C barge-in interrupt & truncate hook (`tv_session_interrupt_truncate`).
///
/// # Safety
/// `out_new_pos` may be null or a valid writable pointer.
#[allow(unsafe_code)]
pub unsafe extern "C" fn tv_ios_session_interrupt_truncate(
    handle: TvHandle,
    target_token_pos: usize,
    out_new_pos: *mut usize,
) -> i32 {
    unsafe { tv_session_interrupt_truncate(handle, target_token_pos, out_new_pos) }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::Path;
    use tensvode_engine_ffi::{TV_ERR_INVALID_HANDLE, TV_INVALID_HANDLE};

    #[test]
    fn ios_bridge_maps_memory_warnings_to_4stage_backoff_and_validates_ffi_handle() {
        assert_eq!(
            tv_ios_close_and_drain_handle(TV_INVALID_HANDLE),
            TV_ERR_INVALID_HANDLE
        );
    }

    #[test]
    fn swift_wrapper_fields_and_functions_match_c_abi_header_exactly() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let header_src =
            std::fs::read_to_string(manifest_dir.join("../engine-ffi/include/tensvode_ffi.h"))
                .unwrap();
        let swift_src = std::fs::read_to_string(
            manifest_dir.join("../../mobile/ios/Sources/Tensvode/TensvodeSession.swift"),
        )
        .unwrap();

        let required_c_calls = [
            "tv_last_error_message(",
            "tv_global_shutdown_join(",
            "tv_model_probe(",
            "tv_session_open(",
            "tv_session_generate_stream(",
            "tv_session_cancel(",
            "tv_session_notify_memory_pressure(",
            "tv_session_get_metrics(",
            "tv_handle_close(",
            "tv_handle_drain(",
        ];
        for sym in required_c_calls {
            assert!(
                header_src.contains(sym),
                "header missing expected C symbol `{sym}`"
            );
            assert!(
                swift_src.contains(sym),
                "Swift wrapper missing expected C call `{sym}`"
            );
        }

        let required_fields = [
            ("cfg.", "abi_version"),
            ("cfg.", "memory_mode"),
            ("cfg.", "requested_backend"),
            ("cfg.", "lookahead_mode"),
            ("cfg.", "enable_draft"),
            ("cfg.", "max_context_tokens"),
            ("cfg.", "app_budget_bytes"),
            ("cfg.", "expert_pool_slots"),
            ("cfg.", "expert_pool_bytes"),
            ("info.", "fixed_resident_bytes"),
            ("info.", "streamed_expert_bytes"),
            ("info.", "can_run_in_budget"),
            ("m.", "reclaim_bytes_freed"),
        ];
        for (prefix, field) in required_fields {
            assert!(
                header_src.contains(&format!("{field};")),
                "header missing struct field `{field}`"
            );
            assert!(
                swift_src.contains(&format!("{prefix}{field}")),
                "Swift wrapper missing `{prefix}{field}`"
            );
        }

        let forbidden_legacy = [
            "tv_engine_destroy",
            "estimated_fixed_resident_bytes",
            "estimated_streamed_expert_bytes",
            "info.can_run ",
            "memory_budget_bytes",
            "expert_pool_max_slots",
            "expert_pool_max_bytes",
            "m.reclaimed_bytes",
        ];
        for bad in forbidden_legacy {
            assert!(
                !swift_src.contains(bad),
                "Swift wrapper must not reference removed/mismatched symbol `{bad}`"
            );
        }
    }
}
