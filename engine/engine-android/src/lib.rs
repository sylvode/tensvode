//! `tensvode-engine-android` — Android JNI lifecycle & `ComponentCallbacks2.onTrimMemory` adapter
//! sharing the exact `engine-ffi` 64-bit generational `TvHandle` & drain contract with zero NDK build dependency.

use tensvode_core_error::CoreResult;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_ffi::{
    TV_OK, TV_PRESSURE_CRITICAL, TV_PRESSURE_LOW, TV_PRESSURE_MODERATE, TvHandle, TvModelProbeInfo,
    TvSessionConfig, TvSessionMetrics, tv_global_shutdown_join, tv_handle_close, tv_handle_drain,
    tv_model_probe, tv_session_cancel, tv_session_get_metrics, tv_session_notify_memory_pressure,
    tv_session_open,
};

/// Android `ComponentCallbacks2` memory trim constants (`TRIM_MEMORY_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AndroidTrimLevel {
    RunningModerate = 5,
    RunningLow = 10,
    RunningCritical = 15,
    UiHidden = 20,
    BackgroundComplete = 80,
}

impl AndroidTrimLevel {
    #[must_use]
    pub const fn from_android_code(code: i32) -> Self {
        match code {
            0..=7 => Self::RunningModerate,
            8..=12 => Self::RunningLow,
            13..=17 => Self::RunningCritical,
            18..=39 => Self::UiHidden,
            _ => Self::BackgroundComplete,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AndroidTrimAction {
    pub level: AndroidTrimLevel,
    pub max_batch_size: usize,
    pub evict_idle_kv_pages: bool,
    pub suspend_background_workers: bool,
    pub reclaimed_expert_bytes: u64,
}

pub struct AndroidEngineBridge {
    engine: TensvodeEngine,
    bound_handle: Option<TvHandle>,
    last_trim: Option<AndroidTrimLevel>,
    last_action: Option<AndroidTrimAction>,
}

impl AndroidEngineBridge {
    #[must_use]
    pub const fn new(engine: TensvodeEngine) -> Self {
        Self {
            engine,
            bound_handle: None,
            last_trim: None,
            last_action: None,
        }
    }

    /// Binds a live `TvHandle` so `on_trim_memory` triggers real `ExpertPool` reclamation.
    pub fn bind_session_handle(&mut self, handle: TvHandle) {
        self.bound_handle = Some(handle);
    }

    pub fn on_trim_memory(&mut self, level: AndroidTrimLevel) -> CoreResult<AndroidTrimAction> {
        self.last_trim = Some(level);
        let pressure_code = match level {
            AndroidTrimLevel::RunningModerate => TV_PRESSURE_MODERATE,
            AndroidTrimLevel::RunningLow => TV_PRESSURE_LOW,
            AndroidTrimLevel::RunningCritical
            | AndroidTrimLevel::UiHidden
            | AndroidTrimLevel::BackgroundComplete => TV_PRESSURE_CRITICAL,
        };
        let mut reclaimed_expert_bytes = 0_u64;
        if let Some(h) = self.bound_handle {
            #[allow(unsafe_code)]
            // SAFETY: `reclaimed_expert_bytes` is a valid aligned stack `u64` pointer.
            let _ = unsafe {
                tv_session_notify_memory_pressure(h, pressure_code, &mut reclaimed_expert_bytes)
            };
        }
        let action = match level {
            AndroidTrimLevel::RunningModerate => AndroidTrimAction {
                level,
                max_batch_size: 4,
                evict_idle_kv_pages: false,
                suspend_background_workers: false,
                reclaimed_expert_bytes,
            },
            AndroidTrimLevel::RunningLow => AndroidTrimAction {
                level,
                max_batch_size: 2,
                evict_idle_kv_pages: true,
                suspend_background_workers: false,
                reclaimed_expert_bytes,
            },
            AndroidTrimLevel::RunningCritical | AndroidTrimLevel::UiHidden => AndroidTrimAction {
                level,
                max_batch_size: 1,
                evict_idle_kv_pages: true,
                suspend_background_workers: false,
                reclaimed_expert_bytes,
            },
            AndroidTrimLevel::BackgroundComplete => AndroidTrimAction {
                level,
                max_batch_size: 0,
                evict_idle_kv_pages: true,
                suspend_background_workers: true,
                reclaimed_expert_bytes,
            },
        };
        self.last_action = Some(action);
        Ok(action)
    }

    #[must_use]
    pub const fn last_action(&self) -> Option<AndroidTrimAction> {
        self.last_action
    }

    #[must_use]
    pub const fn engine(&self) -> &TensvodeEngine {
        &self.engine
    }
}

/// JNI-signature-compatible C-ABI lifecycle teardown (`jlong` handle -> close + drain) avoiding cross-ABI exceptions.
#[allow(non_snake_case)]
pub extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeCloseAndDrain(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
    handle: u64,
) -> i32 {
    let h: TvHandle = handle;
    let rc = tv_handle_close(h);
    if rc != TV_OK {
        return rc;
    }
    tv_handle_drain(h)
}

/// JNI C-ABI global worker join gate required prior to `System.unload` / `dlclose`.
#[allow(non_snake_case)]
pub extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeGlobalShutdownJoin(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
) -> i32 {
    tv_global_shutdown_join()
}

/// JNI C-ABI header-only model probe.
///
/// # Safety
/// `path_cstr` must be a valid NUL-terminated UTF-8 string and `out_info` must be writable.
#[allow(non_snake_case, unsafe_code)]
pub unsafe extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeProbeModel(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
    path_cstr: *const core::ffi::c_char,
    requested_backend: u32,
    app_budget_bytes: u64,
    out_info: *mut TvModelProbeInfo,
) -> i32 {
    // SAFETY: Forwarded from JNI C-ABI caller under identical pointer preconditions.
    unsafe { tv_model_probe(path_cstr, requested_backend, app_budget_bytes, out_info) }
}

/// JNI C-ABI typed session open.
///
/// # Safety
/// `path_cstr`, `config`, and `out_handle` must satisfy `tv_session_open` preconditions.
#[allow(non_snake_case, unsafe_code)]
pub unsafe extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeSessionOpen(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
    path_cstr: *const core::ffi::c_char,
    config: *const TvSessionConfig,
    out_handle: *mut TvHandle,
) -> i32 {
    // SAFETY: Forwarded from JNI C-ABI caller under identical pointer preconditions.
    unsafe { tv_session_open(path_cstr, config, out_handle) }
}

/// JNI C-ABI active generation cancel (keeps session reusable for subsequent turns).
#[allow(non_snake_case)]
pub extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeSessionCancel(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
    handle: u64,
) -> i32 {
    tv_session_cancel(handle)
}

/// JNI C-ABI `ComponentCallbacks2.onTrimMemory` real allocator reclaim hook.
///
/// # Safety
/// `out_reclaimed_bytes` may be null or a valid writable pointer to `u64`.
#[allow(non_snake_case, unsafe_code)]
pub unsafe extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeOnTrimMemory(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
    handle: u64,
    android_trim_code: i32,
    out_reclaimed_bytes: *mut u64,
) -> i32 {
    let pressure = match AndroidTrimLevel::from_android_code(android_trim_code) {
        AndroidTrimLevel::RunningModerate => TV_PRESSURE_MODERATE,
        AndroidTrimLevel::RunningLow => TV_PRESSURE_LOW,
        AndroidTrimLevel::RunningCritical
        | AndroidTrimLevel::UiHidden
        | AndroidTrimLevel::BackgroundComplete => TV_PRESSURE_CRITICAL,
    };
    // SAFETY: Forwarded from JNI C-ABI caller under identical pointer preconditions.
    unsafe { tv_session_notify_memory_pressure(handle, pressure, out_reclaimed_bytes) }
}

/// JNI C-ABI live session metrics query.
///
/// # Safety
/// `out_metrics` must be a valid writable pointer to `TvSessionMetrics`.
#[allow(non_snake_case, unsafe_code)]
pub unsafe extern "C" fn Java_org_sylvode_tensvode_TensvodeNative_nativeGetMetrics(
    _jni_env_opaque: *mut core::ffi::c_void,
    _jclass_opaque: *mut core::ffi::c_void,
    handle: u64,
    out_metrics: *mut TvSessionMetrics,
) -> i32 {
    // SAFETY: Forwarded from JNI C-ABI caller under identical pointer preconditions.
    unsafe { tv_session_get_metrics(handle, out_metrics) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensvode_engine_ffi::TV_ERR_INVALID_HANDLE;

    #[test]
    fn maps_android_trim_codes_and_validates_jni_generational_handle_teardown() {
        assert_eq!(
            AndroidTrimLevel::from_android_code(15),
            AndroidTrimLevel::RunningCritical
        );
        assert_eq!(
            AndroidTrimLevel::from_android_code(80),
            AndroidTrimLevel::BackgroundComplete
        );
        let rc = Java_org_sylvode_tensvode_TensvodeNative_nativeCloseAndDrain(
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0,
        );
        assert_eq!(rc, TV_ERR_INVALID_HANDLE);
    }
}
