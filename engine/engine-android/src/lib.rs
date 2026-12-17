//! `tensvode-engine-android` — Android JNI lifecycle & `ComponentCallbacks2.onTrimMemory` adapter
//! sharing the exact `engine-ffi` 64-bit generational `TvHandle` & drain contract with full
//! host-side testability and 1-to-1 `Java_org_sylvode_tensvode_TensvodeSession_*` JNI exports.

pub mod quant_pressure;

pub use quant_pressure::{AndroidQuantPressureAdapter, to_android_trim_tier};

use std::ffi::{CString, c_char, c_void};

use tensvode_core_error::CoreResult;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_ffi::{
    TV_ERR_INVALID_HANDLE, TV_OK, TV_PRESSURE_CRITICAL, TV_PRESSURE_LOW, TV_PRESSURE_MODERATE,
    TV_SESSION_ABI_VERSION, TvHandle, TvModelProbeInfo, TvSessionConfig, TvSessionMetrics,
    tv_global_shutdown_join, tv_handle_close, tv_handle_drain, tv_last_error_message,
    tv_model_probe, tv_session_append_audio, tv_session_append_tokens,
    tv_session_append_video_frame, tv_session_cancel, tv_session_generate_stream,
    tv_session_get_metrics, tv_session_interrupt_truncate, tv_session_notify_memory_pressure,
    tv_session_open, tv_session_open_realtime,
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

    #[must_use]
    pub const fn to_tv_pressure(self) -> u32 {
        match self {
            Self::RunningModerate => TV_PRESSURE_MODERATE,
            Self::RunningLow => TV_PRESSURE_LOW,
            Self::RunningCritical | Self::UiHidden | Self::BackgroundComplete => {
                TV_PRESSURE_CRITICAL
            }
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
    quant_pressure: Option<AndroidQuantPressureAdapter>,
    last_trim: Option<AndroidTrimLevel>,
    last_action: Option<AndroidTrimAction>,
}

impl AndroidEngineBridge {
    #[must_use]
    pub const fn new(engine: TensvodeEngine) -> Self {
        Self {
            engine,
            bound_handle: None,
            quant_pressure: None,
            last_trim: None,
            last_action: None,
        }
    }

    /// Binds a live `TvHandle` so `on_trim_memory` triggers real `ExpertPool` reclamation.
    pub fn bind_session_handle(&mut self, handle: TvHandle) {
        self.bound_handle = Some(handle);
    }

    /// Attaches a quantized page-pressure controller so `on_trim_memory` also evicts zero-lease
    /// quantized KV/expert pages deterministically (`A4-H4`).
    pub fn bind_quant_pressure_adapter(&mut self, adapter: AndroidQuantPressureAdapter) {
        self.quant_pressure = Some(adapter);
    }

    #[must_use]
    pub fn quant_pressure_adapter(&self) -> Option<&AndroidQuantPressureAdapter> {
        self.quant_pressure.as_ref()
    }

    pub fn quant_pressure_adapter_mut(&mut self) -> Option<&mut AndroidQuantPressureAdapter> {
        self.quant_pressure.as_mut()
    }

    pub fn on_trim_memory(&mut self, level: AndroidTrimLevel) -> CoreResult<AndroidTrimAction> {
        self.last_trim = Some(level);
        let pressure_code = level.to_tv_pressure();
        let mut reclaimed_expert_bytes = 0_u64;
        if let Some(h) = self.bound_handle {
            #[allow(unsafe_code)]
            // SAFETY: `reclaimed_expert_bytes` is a valid aligned stack `u64` pointer.
            let _ = unsafe {
                tv_session_notify_memory_pressure(h, pressure_code, &mut reclaimed_expert_bytes)
            };
        }
        if let Some(ref mut qp) = self.quant_pressure {
            let report = qp.on_trim_memory(level)?;
            reclaimed_expert_bytes = reclaimed_expert_bytes.saturating_add(report.reclaimed_bytes);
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

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn fixed_cstr_to_string(buf: &[c_char; 128]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Reads the thread-local last FFI error string from `tensvode-engine-ffi`.
#[must_use]
pub fn android_last_error_message() -> String {
    let mut buf = [0_u8; 512];
    #[allow(unsafe_code)]
    // SAFETY: `buf` is a writable stack buffer of length `buf.len()`.
    let n = unsafe { tv_last_error_message(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
    if n == 0 {
        return String::new();
    }
    let len = n.min(buf.len().saturating_sub(1));
    String::from_utf8_lossy(&buf[..len]).into_owned()
}

/// Host-testable Android probe bridge backing `TensvodeSession.nativeProbeModel`.
#[must_use]
pub fn android_probe_model_json(
    model_path: &str,
    requested_backend: u32,
    memory_budget_bytes: u64,
) -> String {
    let Ok(c_path) = CString::new(model_path) else {
        return r#"{"ok":false,"error":"model_path contains interior NUL byte"}"#.to_string();
    };
    let mut info = TvModelProbeInfo {
        model_family: 0,
        shard_count: 0,
        vocab_size: 0,
        layer_count: 0,
        hidden_dim: 0,
        expert_count: 0,
        expert_used_count: 0,
        recommended_mode: 0,
        effective_backend: 0,
        can_run_in_budget: 0,
        total_tensor_bytes: 0,
        fixed_resident_bytes: 0,
        streamed_expert_bytes: 0,
        single_expert_bytes: 0,
        fallback_reason: [0; 128],
    };
    #[allow(unsafe_code)]
    // SAFETY: `c_path` is a valid NUL-terminated UTF-8 string and `info` is a stack struct.
    let rc = unsafe {
        tv_model_probe(
            c_path.as_ptr(),
            requested_backend,
            memory_budget_bytes,
            &mut info,
        )
    };
    if rc != TV_OK {
        let err = json_escape(&android_last_error_message());
        return format!(r#"{{"ok":false,"code":{rc},"error":"{err}"}}"#);
    }
    let fallback = json_escape(&fixed_cstr_to_string(&info.fallback_reason));
    format!(
        concat!(
            r#"{{"ok":true,"model_family":{},"shard_count":{},"vocab_size":{},"layer_count":{},"#,
            r#""hidden_dim":{},"expert_count":{},"expert_used_count":{},"recommended_mode":{},"#,
            r#""effective_backend":{},"can_run_in_budget":{},"total_tensor_bytes":{},"#,
            r#""fixed_resident_bytes":{},"streamed_expert_bytes":{},"single_expert_bytes":{},"#,
            r#""fallback_reason":"{}"}}"#
        ),
        info.model_family,
        info.shard_count,
        info.vocab_size,
        info.layer_count,
        info.hidden_dim,
        info.expert_count,
        info.expert_used_count,
        info.recommended_mode,
        info.effective_backend,
        info.can_run_in_budget != 0,
        info.total_tensor_bytes,
        info.fixed_resident_bytes,
        info.streamed_expert_bytes,
        info.single_expert_bytes,
        fallback
    )
}

/// Host-testable Android session open bridge backing `TensvodeSession.nativeSessionOpen`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn android_session_open(
    model_path: &str,
    memory_budget_bytes: u64,
    expert_pool_slots: u32,
    expert_pool_bytes: u64,
    lookahead_mode: u32,
    requested_backend: u32,
    memory_mode: u32,
    max_context_tokens: u32,
) -> TvHandle {
    let Ok(c_path) = CString::new(model_path) else {
        return 0;
    };
    let cfg = TvSessionConfig {
        abi_version: TV_SESSION_ABI_VERSION,
        memory_mode,
        requested_backend,
        lookahead_mode,
        enable_draft: 0,
        max_context_tokens,
        app_budget_bytes: memory_budget_bytes,
        expert_pool_slots,
        _reserved: 0,
        expert_pool_bytes,
    };
    let mut handle: TvHandle = 0;
    #[allow(unsafe_code)]
    // SAFETY: `c_path`, `cfg`, and `handle` are valid stack-backed pointers.
    let rc = unsafe { tv_session_open(c_path.as_ptr(), &cfg, &mut handle) };
    if rc == TV_OK { handle } else { 0 }
}

/// Host-testable Android realtime session open bridge (Spec §8).
#[must_use]
pub fn android_session_open_realtime(enable_audio: bool, enable_video: bool) -> TvHandle {
    tv_session_open_realtime(u8::from(enable_audio), u8::from(enable_video))
}

/// Host-testable Android incremental token append bridge (`tv_session_append_tokens`).
pub fn android_session_append_tokens(handle: TvHandle, tokens: &[u32]) -> Result<usize, i32> {
    let mut ctx_len = 0_usize;
    #[allow(unsafe_code)]
    // SAFETY: `tokens` and `ctx_len` are valid Rust slice/stack pointers.
    let rc = unsafe {
        tv_session_append_tokens(handle, tokens.as_ptr(), tokens.len(), &mut ctx_len)
    };
    if rc == TV_OK { Ok(ctx_len) } else { Err(rc) }
}

/// Host-testable Android streaming audio append bridge (`tv_session_append_audio`).
pub fn android_session_append_audio(
    handle: TvHandle,
    pcm: &[f32],
    sample_rate: u32,
    pts_us: u64,
) -> i32 {
    #[allow(unsafe_code)]
    // SAFETY: `pcm` is a valid Rust slice.
    unsafe {
        tv_session_append_audio(handle, pcm.as_ptr(), pcm.len(), sample_rate, pts_us)
    }
}

/// Host-testable Android streaming video frame append bridge (`tv_session_append_video_frame`).
#[allow(clippy::too_many_arguments)]
pub fn android_session_append_video_frame(
    handle: TvHandle,
    rgb: &[u8],
    width: u32,
    height: u32,
    frame_seq: u32,
    is_keyframe: bool,
    pts_us: u64,
) -> i32 {
    #[allow(unsafe_code)]
    // SAFETY: `rgb` is a valid Rust slice.
    unsafe {
        tv_session_append_video_frame(
            handle,
            rgb.as_ptr(),
            rgb.len(),
            width,
            height,
            frame_seq,
            u8::from(is_keyframe),
            pts_us,
        )
    }
}

/// Host-testable Android barge-in interrupt & truncate bridge (`tv_session_interrupt_truncate`).
pub fn android_session_interrupt_truncate(
    handle: TvHandle,
    target_token_pos: usize,
) -> Result<usize, i32> {
    let mut new_pos = 0_usize;
    #[allow(unsafe_code)]
    // SAFETY: `new_pos` is a valid writable stack variable.
    let rc = unsafe { tv_session_interrupt_truncate(handle, target_token_pos, &mut new_pos) };
    if rc == TV_OK { Ok(new_pos) } else { Err(rc) }
}

/// Host-testable Android streaming generation bridge backing `TensvodeSession.nativeSessionGenerateStream`.
pub fn android_session_generate_stream<F>(
    handle: TvHandle,
    prompt: &str,
    max_new_tokens: usize,
    mut on_token: F,
) -> i32
where
    F: FnMut(&str),
{
    let Ok(c_prompt) = CString::new(prompt) else {
        return TV_ERR_INVALID_HANDLE;
    };

    #[allow(unsafe_code)]
    unsafe extern "C" fn trampoline<F: FnMut(&str)>(
        utf8_ptr: *const u8,
        len: usize,
        userdata: *mut c_void,
    ) {
        if utf8_ptr.is_null() || len == 0 || userdata.is_null() {
            return;
        }
        // SAFETY: `utf8_ptr` is valid for `len` bytes and `userdata` points to `F` for this call.
        let slice = unsafe { core::slice::from_raw_parts(utf8_ptr, len) };
        // SAFETY: `userdata` is a valid mutable pointer to `F` owned by `android_session_generate_stream`.
        let cb = unsafe { &mut *userdata.cast::<F>() };
        if let Ok(text) = core::str::from_utf8(slice) {
            cb(text);
        } else {
            let lossy = String::from_utf8_lossy(slice);
            cb(&lossy);
        }
    }

    let userdata = (&mut on_token as *mut F).cast::<c_void>();
    #[allow(unsafe_code)]
    // SAFETY: `c_prompt` and `userdata` remain alive for the entire synchronous C ABI call.
    unsafe {
        tv_session_generate_stream(
            handle,
            c_prompt.as_ptr(),
            max_new_tokens.max(1),
            Some(trampoline::<F>),
            userdata,
        )
    }
}

/// Host-testable cancel bridge backing `TensvodeSession.nativeSessionCancel`.
#[must_use]
pub fn android_session_cancel(handle: TvHandle) -> i32 {
    tv_session_cancel(handle)
}

/// Host-testable `onTrimMemory` bridge backing `TensvodeSession.nativeOnTrimMemory`.
#[must_use]
pub fn android_on_trim_memory(handle: TvHandle, android_trim_code: i32) -> i64 {
    let pressure = AndroidTrimLevel::from_android_code(android_trim_code).to_tv_pressure();
    let mut reclaimed = 0_u64;
    #[allow(unsafe_code)]
    // SAFETY: `reclaimed` is a valid writable stack `u64`.
    let rc = unsafe { tv_session_notify_memory_pressure(handle, pressure, &mut reclaimed) };
    if rc == TV_OK {
        i64::try_from(reclaimed).unwrap_or(i64::MAX)
    } else {
        i64::from(rc)
    }
}

/// Host-testable metrics JSON bridge backing `TensvodeSession.nativeGetMetrics`.
#[must_use]
pub fn android_get_metrics_json(handle: TvHandle) -> String {
    let mut m = TvSessionMetrics {
        model_family: 0,
        effective_backend: 0,
        resident_bytes: 0,
        streamed_bytes: 0,
        logical_reads: 0,
        physical_reads: 0,
        logical_bytes_read: 0,
        physical_bytes_read: 0,
        cache_hits: 0,
        cache_misses: 0,
        prefetch_hits_on_time: 0,
        prefetch_hits_late: 0,
        prefetch_wasted_bytes: 0,
        temp_expert_allocs: 0,
        reclaim_events: 0,
        reclaim_bytes_freed: 0,
        peak_pool_bytes: 0,
        fallback_reason: [0; 128],
    };
    #[allow(unsafe_code)]
    // SAFETY: `m` is a valid writable stack struct.
    let rc = unsafe { tv_session_get_metrics(handle, &mut m) };
    if rc != TV_OK {
        let err = json_escape(&android_last_error_message());
        return format!(r#"{{"ok":false,"code":{rc},"error":"{err}"}}"#);
    }
    let fallback = json_escape(&fixed_cstr_to_string(&m.fallback_reason));
    format!(
        concat!(
            r#"{{"ok":true,"model_family":{},"effective_backend":{},"resident_bytes":{},"#,
            r#""streamed_bytes":{},"logical_reads":{},"physical_reads":{},"#,
            r#""logical_bytes_read":{},"physical_bytes_read":{},"cache_hits":{},"#,
            r#""cache_misses":{},"prefetch_hits_on_time":{},"prefetch_hits_late":{},"#,
            r#""prefetch_wasted_bytes":{},"temp_expert_allocs":{},"reclaim_events":{},"#,
            r#""reclaim_bytes_freed":{},"peak_pool_bytes":{},"fallback_reason":"{}"}}"#
        ),
        m.model_family,
        m.effective_backend,
        m.resident_bytes,
        m.streamed_bytes,
        m.logical_reads,
        m.physical_reads,
        m.logical_bytes_read,
        m.physical_bytes_read,
        m.cache_hits,
        m.cache_misses,
        m.prefetch_hits_on_time,
        m.prefetch_hits_late,
        m.prefetch_wasted_bytes,
        m.temp_expert_allocs,
        m.reclaim_events,
        m.reclaim_bytes_freed,
        m.peak_pool_bytes,
        fallback
    )
}

/// Host-testable close + drain bridge backing `TensvodeSession.nativeSessionClose`.
#[must_use]
pub fn android_session_close(handle: TvHandle) -> i32 {
    let rc = tv_handle_close(handle);
    if rc != TV_OK {
        return rc;
    }
    tv_handle_drain(handle)
}

/// Host-testable global worker join gate backing `TensvodeSession.nativeGlobalShutdownJoin`.
#[must_use]
pub fn android_global_shutdown_join() -> i32 {
    tv_global_shutdown_join()
}

#[cfg(all(target_os = "android", feature = "android"))]
#[allow(unsafe_code, non_snake_case)]
mod jni_exports {
    use super::*;
    use jni_sys::{JNIEnv, jclass, jint, jlong, jobject, jstring};
    use std::ffi::CStr;

    unsafe fn jstring_to_rust(env: *mut JNIEnv, jstr: jstring) -> Option<String> {
        if env.is_null() || jstr.is_null() {
            return None;
        }
        // SAFETY: Caller supplies a valid Android JVM `JNIEnv*` and non-null `jstring`.
        let vtbl = unsafe { *env };
        let get_fn = unsafe { (*vtbl).v1_2.GetStringUTFChars };
        let rel_fn = unsafe { (*vtbl).v1_2.ReleaseStringUTFChars };
        let raw = unsafe { get_fn(env, jstr, core::ptr::null_mut()) };
        if raw.is_null() {
            return None;
        }
        let owned = unsafe { CStr::from_ptr(raw) }
            .to_string_lossy()
            .into_owned();
        unsafe { rel_fn(env, jstr, raw) };
        Some(owned)
    }

    unsafe fn rust_to_jstring(env: *mut JNIEnv, s: &str) -> jstring {
        if env.is_null() {
            return core::ptr::null_mut();
        }
        let sanitized = s.replace('\0', " ");
        let Ok(cstr) = CString::new(sanitized) else {
            return core::ptr::null_mut();
        };
        // SAFETY: Caller supplies a valid Android JVM `JNIEnv*`.
        let vtbl = unsafe { *env };
        let new_fn = unsafe { (*vtbl).v1_2.NewStringUTF };
        unsafe { new_fn(env, cstr.as_ptr()) }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeProbeModel(
        env: *mut JNIEnv,
        _class: jclass,
        model_path: jstring,
        requested_backend: jint,
        memory_budget_bytes: jlong,
    ) -> jstring {
        let Some(path) = (unsafe { jstring_to_rust(env, model_path) }) else {
            return unsafe { rust_to_jstring(env, r#"{"ok":false,"error":"model_path is null"}"#) };
        };
        let req = u32::try_from(requested_backend).unwrap_or(0);
        let budget = u64::try_from(memory_budget_bytes).unwrap_or(0);
        let json = android_probe_model_json(&path, req, budget);
        unsafe { rust_to_jstring(env, &json) }
    }

    #[allow(clippy::too_many_arguments)]
    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeSessionOpen(
        env: *mut JNIEnv,
        _class: jclass,
        model_path: jstring,
        memory_budget_bytes: jlong,
        expert_pool_slots: jint,
        expert_pool_bytes: jlong,
        lookahead_mode: jint,
        requested_backend: jint,
        memory_mode: jint,
        max_context_tokens: jint,
    ) -> jlong {
        let Some(path) = (unsafe { jstring_to_rust(env, model_path) }) else {
            return 0;
        };
        let handle = android_session_open(
            &path,
            u64::try_from(memory_budget_bytes).unwrap_or(0),
            u32::try_from(expert_pool_slots).unwrap_or(0),
            u64::try_from(expert_pool_bytes).unwrap_or(0),
            u32::try_from(lookahead_mode).unwrap_or(0),
            u32::try_from(requested_backend).unwrap_or(0),
            u32::try_from(memory_mode).unwrap_or(0),
            u32::try_from(max_context_tokens).unwrap_or(0),
        );
        handle as jlong
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeSessionGenerateStream(
        env: *mut JNIEnv,
        _class: jclass,
        handle: jlong,
        prompt: jstring,
        max_new_tokens: jint,
        listener: jobject,
    ) -> jint {
        let Some(prompt_str) = (unsafe { jstring_to_rust(env, prompt) }) else {
            return TV_ERR_INVALID_HANDLE;
        };
        let h = handle as TvHandle;
        let max_toks = usize::try_from(max_new_tokens).unwrap_or(1).max(1);
        if env.is_null() || listener.is_null() {
            return android_session_generate_stream(h, &prompt_str, max_toks, |_| {});
        }
        // SAFETY: Valid JNIEnv and non-null Kotlin `TokenListener` object.
        let vtbl = unsafe { *env };
        let get_cls = unsafe { (*vtbl).v1_2.GetObjectClass };
        let get_mid = unsafe { (*vtbl).v1_2.GetMethodID };
        let call_void = unsafe { (*vtbl).v1_2.CallVoidMethod };
        let del_ref = unsafe { (*vtbl).v1_2.DeleteLocalRef };
        let exc_check = unsafe { (*vtbl).v1_2.ExceptionCheck };
        let exc_clear = unsafe { (*vtbl).v1_2.ExceptionClear };

        let cls = unsafe { get_cls(env, listener) };
        if cls.is_null() {
            return TV_ERR_INVALID_HANDLE;
        }
        let Ok(m_name) = CString::new("onToken") else {
            unsafe { del_ref(env, cls) };
            return TV_ERR_INVALID_HANDLE;
        };
        let Ok(m_sig) = CString::new("(Ljava/lang/String;)V") else {
            unsafe { del_ref(env, cls) };
            return TV_ERR_INVALID_HANDLE;
        };
        let mid = unsafe { get_mid(env, cls, m_name.as_ptr(), m_sig.as_ptr()) };
        unsafe { del_ref(env, cls) };
        if mid.is_null() {
            unsafe { exc_clear(env) };
            return TV_ERR_INVALID_HANDLE;
        }

        android_session_generate_stream(h, &prompt_str, max_toks, |delta| {
            let jdelta = unsafe { rust_to_jstring(env, delta) };
            if !jdelta.is_null() {
                unsafe { call_void(env, listener, mid, jdelta) };
                unsafe { del_ref(env, jdelta) };
                if unsafe { exc_check(env) } {
                    let _ = android_session_cancel(h);
                    unsafe { exc_clear(env) };
                }
            }
        })
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeSessionCancel(
        _env: *mut JNIEnv,
        _class: jclass,
        handle: jlong,
    ) -> jint {
        android_session_cancel(handle as TvHandle)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeOnTrimMemory(
        _env: *mut JNIEnv,
        _class: jclass,
        handle: jlong,
        trim_level: jint,
    ) -> jlong {
        android_on_trim_memory(handle as TvHandle, trim_level)
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeGetMetrics(
        env: *mut JNIEnv,
        _class: jclass,
        handle: jlong,
    ) -> jstring {
        let json = android_get_metrics_json(handle as TvHandle);
        unsafe { rust_to_jstring(env, &json) }
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeSessionClose(
        _env: *mut JNIEnv,
        _class: jclass,
        handle: jlong,
    ) -> jint {
        android_session_close(handle as TvHandle)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeGlobalShutdownJoin(
        _env: *mut JNIEnv,
        _class: jclass,
    ) -> jint {
        android_global_shutdown_join()
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "system" fn Java_org_sylvode_tensvode_TensvodeSession_nativeLastErrorMessage(
        env: *mut JNIEnv,
        _class: jclass,
    ) -> jstring {
        let msg = android_last_error_message();
        unsafe { rust_to_jstring(env, &msg) }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn maps_android_trim_codes_and_validates_lifecycle_stream_and_teardown() {
        assert_eq!(
            AndroidTrimLevel::from_android_code(15),
            AndroidTrimLevel::RunningCritical
        );
        assert_eq!(
            AndroidTrimLevel::from_android_code(80),
            AndroidTrimLevel::BackgroundComplete
        );
        assert_eq!(android_session_close(0), TV_ERR_INVALID_HANDLE);

        let h = android_session_open("tier0://builtin", 0, 0, 0, 0, 0, 0, 2048);
        assert_ne!(h, 0);

        let mut chunks = Vec::new();
        let rc = android_session_generate_stream(h, "Hello Android JNI", 4, |delta| {
            chunks.push(delta.to_string());
        });
        assert_eq!(rc, TV_OK);
        assert!(!chunks.is_empty());

        let reclaimed = android_on_trim_memory(h, 80);
        assert!(reclaimed >= 0);

        let metrics_json = android_get_metrics_json(h);
        assert!(metrics_json.contains(r#""ok":true"#));
        assert!(metrics_json.contains(r#""reclaim_bytes_freed":"#));

        assert_eq!(android_session_close(h), TV_OK);
        assert_eq!(android_session_close(h), TV_ERR_INVALID_HANDLE);
    }

    #[test]
    fn kotlin_external_fun_declarations_match_rust_jni_exports_one_to_one() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let kt_path = manifest_dir
            .join("../../mobile/android/src/main/kotlin/org/sylvode/tensvode/TensvodeSession.kt");
        let rs_path = manifest_dir.join("src/lib.rs");
        let kt_src = std::fs::read_to_string(&kt_path).unwrap();
        let rs_src = std::fs::read_to_string(&rs_path).unwrap();

        let mut kotlin_externals = Vec::new();
        for line in kt_src.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("external fun ") {
                let name = rest.split('(').next().unwrap().trim();
                kotlin_externals.push(name.to_string());
            }
        }
        assert!(
            !kotlin_externals.is_empty(),
            "expected Kotlin external fun declarations in TensvodeSession.kt"
        );
        for method in &kotlin_externals {
            let expected_jni = format!("Java_org_sylvode_tensvode_TensvodeSession_{method}(");
            assert!(
                rs_src.contains(&expected_jni),
                "missing Rust JNI symbol `{expected_jni}` for Kotlin `external fun {method}`"
            );
        }
        let legacy_prefix = ["Java_org_sylvode_tensvode_", "TensvodeNative_"].concat();
        assert!(
            !rs_src.contains(&legacy_prefix),
            "legacy mismatched TensvodeNative JNI symbols must not remain"
        );
    }
}
