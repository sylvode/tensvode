//! `tensvode-engine-android` — Android JNI lifecycle & `ComponentCallbacks2.onTrimMemory` adapter
//! sharing the exact `engine-ffi` 64-bit generational `TvHandle` & drain contract with zero NDK build dependency.

use tensvode_core_error::CoreResult;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_ffi::{
    TV_OK, TvHandle, tv_global_shutdown_join, tv_handle_close, tv_handle_drain,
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
}

pub struct AndroidEngineBridge {
    engine: TensvodeEngine,
    last_trim: Option<AndroidTrimLevel>,
    last_action: Option<AndroidTrimAction>,
}

impl AndroidEngineBridge {
    #[must_use]
    pub const fn new(engine: TensvodeEngine) -> Self {
        Self {
            engine,
            last_trim: None,
            last_action: None,
        }
    }

    pub fn on_trim_memory(&mut self, level: AndroidTrimLevel) -> CoreResult<AndroidTrimAction> {
        self.last_trim = Some(level);
        let action = match level {
            AndroidTrimLevel::RunningModerate => AndroidTrimAction {
                level,
                max_batch_size: 4,
                evict_idle_kv_pages: false,
                suspend_background_workers: false,
            },
            AndroidTrimLevel::RunningLow => AndroidTrimAction {
                level,
                max_batch_size: 2,
                evict_idle_kv_pages: true,
                suspend_background_workers: false,
            },
            AndroidTrimLevel::RunningCritical | AndroidTrimLevel::UiHidden => AndroidTrimAction {
                level,
                max_batch_size: 1,
                evict_idle_kv_pages: true,
                suspend_background_workers: false,
            },
            AndroidTrimLevel::BackgroundComplete => AndroidTrimAction {
                level,
                max_batch_size: 0,
                evict_idle_kv_pages: true,
                suspend_background_workers: true,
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
