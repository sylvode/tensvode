//! Typed mobile inference session C ABI (`tv_model_probe`, `tv_session_open`,
//! `tv_session_generate_stream`, `tv_session_cancel`, `tv_session_notify_memory_pressure`,
//! `tv_session_get_metrics`) wired directly to zero-FP32-expansion `Qwen4ExpGgufEngine`,
//! `Inkling2GgufEngine`, and Tier-0 models.

use std::ffi::{CStr, c_char, c_void};
use std::num::NonZeroU64;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use tensvode_core_error::CoreError;
use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_sdk::{
    ExecutionBackendKind, Inkling2GgufEngine, LookaheadMode, MobileModelFamily, Qwen4ExpGgufEngine,
    Qwen4GenerateOptions, Qwen4MemoryMode, ReclaimOutcome, RequestedMobileBackend,
    create_tier0_engine, probe_local_model, resolve_mobile_backend,
};
use tensvode_runtime_cancel::CancellationToken;
use tensvode_runtime_request::{GenerateRequest, LengthOverflowPolicy};

use crate::{
    CallbackScopeGuard, SessionPayload, TV_ERR_INVALID_HANDLE, TV_ERR_NULL_PTR, TV_ERR_POISONED,
    TV_ERR_RESOURCE_EXHAUSTED, TV_ERR_RUNTIME, TV_ERR_UNSUPPORTED_ABI, TV_OK, TvHandle,
    TvTokenCallback, acquire_session_call_lease, insert_session_payload, release_call_lease,
    set_last_error, table, unpack_handle,
};

pub const TV_SESSION_ABI_VERSION: u32 = 1;

pub const TV_MODEL_FAMILY_TIER0: u32 = 0;
pub const TV_MODEL_FAMILY_QWEN4EXP: u32 = 1;
pub const TV_MODEL_FAMILY_INKLING2: u32 = 2;
pub const TV_MODEL_FAMILY_DENSE_GGUF: u32 = 3;
pub const TV_MODEL_FAMILY_HF_DIR: u32 = 4;
pub const TV_MODEL_FAMILY_UNKNOWN: u32 = 255;

pub const TV_BACKEND_AUTO: u32 = 0;
pub const TV_BACKEND_CPU: u32 = 1;
pub const TV_BACKEND_METAL: u32 = 2;
pub const TV_BACKEND_VULKAN: u32 = 3;

pub const TV_EFFECTIVE_METAL_FULL_RESIDENT: u32 = 1;
pub const TV_EFFECTIVE_METAL_HYBRID_STREAMING: u32 = 2;
pub const TV_EFFECTIVE_CPU_QUANT_STREAMING: u32 = 3;
pub const TV_EFFECTIVE_CPU_FULL_RESIDENT: u32 = 4;

pub const TV_MEMORY_MODE_AUTO: u32 = 0;
pub const TV_MEMORY_MODE_FULL_RESIDENT: u32 = 1;
pub const TV_MEMORY_MODE_STREAMING_EXPERTS: u32 = 2;

pub const TV_LES_MODE_OFF: u32 = 0;
pub const TV_LES_MODE_SHADOW_OBSERVE: u32 = 1;
pub const TV_LES_MODE_ACTIVE_ONE_LAYER: u32 = 2;

pub const TV_PRESSURE_NORMAL: u32 = 0;
pub const TV_PRESSURE_MODERATE: u32 = 1;
pub const TV_PRESSURE_LOW: u32 = 2;
pub const TV_PRESSURE_CRITICAL: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TvSessionConfig {
    pub abi_version: u32,
    pub memory_mode: u32,
    pub requested_backend: u32,
    pub lookahead_mode: u32,
    pub enable_draft: u32,
    pub max_context_tokens: u32,
    pub app_budget_bytes: u64,
    pub expert_pool_slots: u32,
    pub _reserved: u32,
    pub expert_pool_bytes: u64,
}

impl Default for TvSessionConfig {
    fn default() -> Self {
        Self {
            abi_version: TV_SESSION_ABI_VERSION,
            memory_mode: TV_MEMORY_MODE_AUTO,
            requested_backend: TV_BACKEND_AUTO,
            lookahead_mode: TV_LES_MODE_OFF,
            enable_draft: 0,
            max_context_tokens: 2048,
            app_budget_bytes: 0,
            expert_pool_slots: 0,
            _reserved: 0,
            expert_pool_bytes: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TvModelProbeInfo {
    pub model_family: u32,
    pub shard_count: u32,
    pub vocab_size: u32,
    pub layer_count: u32,
    pub hidden_dim: u32,
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub recommended_mode: u32,
    pub effective_backend: u32,
    pub can_run_in_budget: u32,
    pub total_tensor_bytes: u64,
    pub fixed_resident_bytes: u64,
    pub streamed_expert_bytes: u64,
    pub single_expert_bytes: u64,
    pub fallback_reason: [c_char; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TvSessionMetrics {
    pub model_family: u32,
    pub effective_backend: u32,
    pub resident_bytes: u64,
    pub streamed_bytes: u64,
    pub logical_reads: u64,
    pub physical_reads: u64,
    pub logical_bytes_read: u64,
    pub physical_bytes_read: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub prefetch_hits_on_time: u64,
    pub prefetch_hits_late: u64,
    pub prefetch_wasted_bytes: u64,
    pub temp_expert_allocs: u64,
    pub reclaim_events: u64,
    pub reclaim_bytes_freed: u64,
    pub peak_pool_bytes: u64,
    pub fallback_reason: [c_char; 128],
}

pub(crate) struct Qwen4MobileSession {
    pub engine: Qwen4ExpGgufEngine,
    pub fallback_reason: Option<String>,
}

pub(crate) struct Inkling2MobileSession {
    pub engine: Inkling2GgufEngine,
    pub fallback_reason: Option<String>,
}

fn backend_kind_to_u32(kind: ExecutionBackendKind) -> u32 {
    match kind {
        ExecutionBackendKind::FullResidentMetal => TV_EFFECTIVE_METAL_FULL_RESIDENT,
        ExecutionBackendKind::HybridMetalStreaming => TV_EFFECTIVE_METAL_HYBRID_STREAMING,
        ExecutionBackendKind::CpuQuantStreaming => TV_EFFECTIVE_CPU_QUANT_STREAMING,
        ExecutionBackendKind::CpuFullResident => TV_EFFECTIVE_CPU_FULL_RESIDENT,
    }
}

fn memory_mode_to_u32(mode: Qwen4MemoryMode) -> u32 {
    match mode {
        Qwen4MemoryMode::FullResident => TV_MEMORY_MODE_FULL_RESIDENT,
        Qwen4MemoryMode::StreamingExperts32Gb => TV_MEMORY_MODE_STREAMING_EXPERTS,
    }
}

fn lookahead_from_u32(code: u32) -> LookaheadMode {
    match code {
        TV_LES_MODE_SHADOW_OBSERVE => LookaheadMode::ShadowObserve,
        TV_LES_MODE_ACTIVE_ONE_LAYER => LookaheadMode::ActiveOneLayer,
        _ => LookaheadMode::Off,
    }
}

fn copy_cstr_fixed(dst: &mut [c_char; 128], msg: Option<&str>) {
    dst.fill(0);
    if let Some(s) = msg {
        for (slot, &b) in dst.iter_mut().take(127).zip(s.as_bytes().iter()) {
            *slot = if b == 0 { b' ' as c_char } else { b as c_char };
        }
    }
}

/// Header-only model probe over C ABI (zero weight payload read, zero FP32 expansion).
///
/// # Safety
/// `path_cstr` must be a valid NUL-terminated UTF-8 path string and `out_info` must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_model_probe(
    path_cstr: *const c_char,
    requested_backend: u32,
    app_budget_bytes: u64,
    out_info: *mut TvModelProbeInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if path_cstr.is_null() || out_info.is_null() {
            set_last_error("null pointer argument in tv_model_probe");
            return TV_ERR_NULL_PTR;
        }
        // SAFETY: Caller guarantees valid NUL-terminated string.
        let path_str = match unsafe { CStr::from_ptr(path_cstr) }.to_str() {
            Ok(s) => s,
            Err(_) => {
                set_last_error("path_cstr is not valid UTF-8");
                return TV_ERR_RUNTIME;
            }
        };
        let req_backend = RequestedMobileBackend::from_u32(requested_backend);
        let budget = usize::try_from(app_budget_bytes).unwrap_or(usize::MAX);
        let rep = match probe_local_model(Path::new(path_str), req_backend, budget) {
            Ok(r) => r,
            Err(e) => {
                set_last_error(&e.to_string());
                return TV_ERR_RUNTIME;
            }
        };
        let mut info = TvModelProbeInfo {
            model_family: rep.model_family.as_u32(),
            shard_count: rep.shard_count as u32,
            vocab_size: rep.vocab_size as u32,
            layer_count: rep.layer_count as u32,
            hidden_dim: rep.hidden_dim as u32,
            expert_count: rep.expert_count as u32,
            expert_used_count: rep.expert_used_count as u32,
            recommended_mode: memory_mode_to_u32(rep.recommended_mode),
            effective_backend: backend_kind_to_u32(rep.effective_backend),
            can_run_in_budget: u32::from(rep.can_run_in_budget),
            total_tensor_bytes: rep.total_tensor_bytes as u64,
            fixed_resident_bytes: rep.estimated_fixed_resident_bytes as u64,
            streamed_expert_bytes: rep.estimated_streamed_expert_bytes as u64,
            single_expert_bytes: rep.single_expert_bytes as u64,
            fallback_reason: [0; 128],
        };
        copy_cstr_fixed(
            &mut info.fallback_reason,
            rep.fallback_reason
                .as_deref()
                .or(rep.budget_error.as_deref()),
        );
        // SAFETY: `out_info` checked non-null above.
        unsafe {
            *out_info = info;
        }
        TV_OK
    }));
    res.unwrap_or_else(|_| {
        set_last_error("panic caught in tv_model_probe");
        TV_ERR_POISONED
    })
}

/// Opens a typed inference session (`Qwen4Exp`, `Inkling2Loop`, or `"tier0://builtin"`).
/// Routes directly to the zero-FP32-expansion engine matching the probed model family.
///
/// # Safety
/// `path_cstr` must be a valid NUL-terminated UTF-8 string; `config` may be null for defaults;
/// `out_handle` must be a valid writable pointer to `TvHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_open(
    path_cstr: *const c_char,
    config: *const TvSessionConfig,
    out_handle: *mut TvHandle,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if path_cstr.is_null() || out_handle.is_null() {
            set_last_error("null pointer argument in tv_session_open");
            return TV_ERR_NULL_PTR;
        }
        let cfg = if config.is_null() {
            TvSessionConfig::default()
        } else {
            // SAFETY: Caller guarantees readable `TvSessionConfig`.
            let c = unsafe { *config };
            if c.abi_version != TV_SESSION_ABI_VERSION {
                set_last_error("unsupported TvSessionConfig abi_version");
                return TV_ERR_UNSUPPORTED_ABI;
            }
            c
        };
        // SAFETY: Caller guarantees valid NUL-terminated string.
        let path_str = match unsafe { CStr::from_ptr(path_cstr) }.to_str() {
            Ok(s) => s,
            Err(_) => {
                set_last_error("path_cstr is not valid UTF-8");
                return TV_ERR_RUNTIME;
            }
        };

        let payload = if path_str == "tier0://builtin" {
            SessionPayload::Tier0(create_tier0_engine())
        } else {
            let req_backend = RequestedMobileBackend::from_u32(cfg.requested_backend);
            let budget = usize::try_from(cfg.app_budget_bytes).unwrap_or(usize::MAX);
            let probe = match probe_local_model(Path::new(path_str), req_backend, budget) {
                Ok(p) => p,
                Err(e) => {
                    set_last_error(&e.to_string());
                    return TV_ERR_RUNTIME;
                }
            };
            if cfg.app_budget_bytes > 0 && !probe.can_run_in_budget {
                set_last_error(
                    probe
                        .budget_error
                        .as_deref()
                        .unwrap_or("model exceeds mobile memory budget"),
                );
                return TV_ERR_RESOURCE_EXHAUSTED;
            }
            match probe.model_family {
                MobileModelFamily::Qwen4Exp => {
                    let mode = match cfg.memory_mode {
                        TV_MEMORY_MODE_FULL_RESIDENT => Qwen4MemoryMode::FullResident,
                        TV_MEMORY_MODE_STREAMING_EXPERTS => Qwen4MemoryMode::StreamingExperts32Gb,
                        _ => probe.recommended_mode,
                    };
                    let (_, fallback_reason) = resolve_mobile_backend(req_backend, mode);
                    let engine = match Qwen4ExpGgufEngine::open_with_mode(Path::new(path_str), mode)
                    {
                        Ok(e) => e,
                        Err(e) => {
                            set_last_error(&e.to_string());
                            return TV_ERR_RUNTIME;
                        }
                    };
                    let les = lookahead_from_u32(cfg.lookahead_mode);
                    if mode == Qwen4MemoryMode::StreamingExperts32Gb {
                        if cfg.expert_pool_slots > 0 && cfg.expert_pool_bytes > 0 {
                            let bytes =
                                usize::try_from(cfg.expert_pool_bytes).unwrap_or(usize::MAX);
                            if let Err(e) = engine.configure_expert_pool(
                                cfg.expert_pool_slots as usize,
                                bytes,
                                les,
                            ) {
                                set_last_error(&e.to_string());
                                return TV_ERR_RESOURCE_EXHAUSTED;
                            }
                        } else if let Some(plan) = probe.budget_plan {
                            let _ = engine.configure_expert_pool(
                                plan.expert_cache_slots,
                                plan.expert_cache_available_bytes,
                                les,
                            );
                        } else {
                            engine.set_lookahead_mode(les);
                        }
                    }
                    SessionPayload::Qwen4(Arc::new(Qwen4MobileSession {
                        engine,
                        fallback_reason,
                    }))
                }
                MobileModelFamily::Inkling2Loop => {
                    let (_, fallback_reason) =
                        resolve_mobile_backend(req_backend, Qwen4MemoryMode::FullResident);
                    let engine = match Inkling2GgufEngine::open(Path::new(path_str)) {
                        Ok(e) => e,
                        Err(e) => {
                            set_last_error(&e.to_string());
                            return TV_ERR_RUNTIME;
                        }
                    };
                    SessionPayload::Inkling2(Arc::new(Inkling2MobileSession {
                        engine,
                        fallback_reason,
                    }))
                }
                _ => {
                    set_last_error(
                        "mobile session refuses unverified full-FP32 GGUF expansion; use a supported qwen4exp, inkling2, or tier0://builtin model",
                    );
                    return TV_ERR_RUNTIME;
                }
            }
        };

        let handle = match insert_session_payload(payload) {
            Ok(h) => h,
            Err(code) => return code,
        };
        // SAFETY: `out_handle` was verified non-null above.
        unsafe {
            *out_handle = handle;
        }
        TV_OK
    }));
    res.unwrap_or_else(|_| {
        set_last_error("panic caught in tv_session_open");
        TV_ERR_POISONED
    })
}

/// Streams tokens from any typed session handle (`Qwen4`, `Inkling2`, or `Tier0`) with live
/// per-token cancellation checking via `tv_session_cancel`.
///
/// # Safety
/// `prompt_cstr` must be a valid NUL-terminated UTF-8 string and `userdata` must remain valid
/// for the synchronous callback duration.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_generate_stream(
    handle: TvHandle,
    prompt_cstr: *const c_char,
    max_new_tokens: usize,
    callback: TvTokenCallback,
    userdata: *mut c_void,
) -> i32 {
    if prompt_cstr.is_null() {
        set_last_error("prompt_cstr is null");
        return TV_ERR_NULL_PTR;
    }
    let (slot_idx, payload, cancel) = match acquire_session_call_lease(handle, true) {
        Ok(v) => v,
        Err(code) => return code,
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees valid NUL-terminated C string.
        let prompt_bytes = unsafe { CStr::from_ptr(prompt_cstr).to_bytes().to_vec() };
        let prompt_str = String::from_utf8_lossy(&prompt_bytes).into_owned();
        let max_toks = max_new_tokens.max(1);

        let emit = |chunk: &str| -> Result<(), CoreError> {
            cancel.check()?;
            if let Some(cb) = callback {
                let _guard = CallbackScopeGuard::enter(slot_idx, handle);
                // SAFETY: `chunk` is valid UTF-8 alive across synchronous `cb`.
                unsafe {
                    cb(chunk.as_ptr(), chunk.len(), userdata);
                }
            }
            cancel.check()
        };

        let run_res = match &payload {
            SessionPayload::Tier0(eng) => {
                run_tier0_stream(eng, prompt_bytes, max_toks, &cancel, emit)
            }
            SessionPayload::Qwen4(sess) => {
                let opts = Qwen4GenerateOptions {
                    max_tokens: max_toks,
                    ..Qwen4GenerateOptions::default()
                };
                sess.engine
                    .generate_with_callback(&prompt_str, &opts, emit)
                    .map(|_| ())
            }
            SessionPayload::Inkling2(sess) => {
                let mut cb = emit;
                sess.engine
                    .generate_with_fallible_callback(&prompt_str, max_toks, &[], &mut cb)
                    .map(|_| ())
            }
        };

        match run_res {
            Ok(()) | Err(CoreError::Cancelled(_)) => TV_OK,
            Err(e) => {
                set_last_error(&e.to_string());
                TV_ERR_RUNTIME
            }
        }
    }));

    match outcome {
        Ok(code) => {
            release_call_lease(slot_idx, false);
            code
        }
        Err(_) => {
            set_last_error("panic caught in tv_session_generate_stream; handle poisoned");
            release_call_lease(slot_idx, true);
            TV_ERR_POISONED
        }
    }
}

fn run_tier0_stream<F>(
    eng: &TensvodeEngine,
    prompt_bytes: Vec<u8>,
    max_new_tokens: usize,
    cancel: &CancellationToken,
    mut emit: F,
) -> Result<(), CoreError>
where
    F: FnMut(&str) -> Result<(), CoreError>,
{
    let tenant = NonZeroU64::new(1).map_or(
        IsolationDomainId::authorized_public(),
        IsolationDomainId::private_tenant,
    );
    let req = GenerateRequest {
        request_id: RequestId(1),
        domain: tenant,
        prompt: prompt_bytes,
        max_new_tokens,
        sampling: SamplingParams::default(),
        stop_strings: Vec::new(),
        draft_k: 0,
        overflow_policy: LengthOverflowPolicy::RejectOverflow,
        priority: 0,
    };
    eng.generate_with_callback(&req, cancel, |delta| emit(delta))
        .map(|_| ())
}

/// Cancels the currently active generation on `handle` without closing the session, allowing
/// subsequent `tv_session_generate_stream` calls to reuse the loaded weights cleanly.
#[unsafe(no_mangle)]
pub extern "C" fn tv_session_cancel(handle: TvHandle) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some((idx, gen_id)) = unpack_handle(handle) else {
            set_last_error("invalid TvHandle in tv_session_cancel");
            return TV_ERR_INVALID_HANDLE;
        };
        let Ok(st) = table().mu.lock() else {
            return TV_ERR_POISONED;
        };
        let Some(slot) = st.slots.get(idx) else {
            return TV_ERR_INVALID_HANDLE;
        };
        if slot.generation != gen_id {
            return TV_ERR_INVALID_HANDLE;
        }
        slot.cancel.cancel(1);
        TV_OK
    }));
    res.unwrap_or(TV_ERR_POISONED)
}

/// Delivers OS memory-pressure notifications directly to the live session's `ExpertPool`
/// allocator, pausing prefetch and reclaiming zero-lease cached expert slots immediately.
///
/// # Safety
/// `out_reclaimed_bytes` may be null, or a valid writable pointer to `uint64_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_notify_memory_pressure(
    handle: TvHandle,
    pressure_level: u32,
    out_reclaimed_bytes: *mut u64,
) -> i32 {
    let (slot_idx, payload, _cancel) = match acquire_session_call_lease(handle, false) {
        Ok(v) => v,
        Err(code) => return code,
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let reclaimed: u64 = match &payload {
            SessionPayload::Qwen4(sess) => {
                // `0` target frees all unpinned cached slots under low/critical pressure.
                let target = match pressure_level {
                    TV_PRESSURE_NORMAL => return TV_OK,
                    TV_PRESSURE_MODERATE => 1,
                    _ => 0,
                };
                match sess.engine.notify_memory_pressure(target) {
                    ReclaimOutcome::Reclaimed { bytes, .. } => bytes as u64,
                    _ => 0,
                }
            }
            SessionPayload::Tier0(_) | SessionPayload::Inkling2(_) => 0,
        };
        if !out_reclaimed_bytes.is_null() {
            // SAFETY: Checked non-null above.
            unsafe {
                *out_reclaimed_bytes = reclaimed;
            }
        }
        TV_OK
    }));

    match outcome {
        Ok(code) => {
            release_call_lease(slot_idx, false);
            code
        }
        Err(_) => {
            release_call_lease(slot_idx, true);
            TV_ERR_POISONED
        }
    }
}

/// Copies live session observability counters (active backend, fallback reason, memory footprint,
/// expert pool hits/misses/reclaims) into `out_metrics`.
///
/// # Safety
/// `out_metrics` must be a valid writable pointer to `TvSessionMetrics`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_session_get_metrics(
    handle: TvHandle,
    out_metrics: *mut TvSessionMetrics,
) -> i32 {
    if out_metrics.is_null() {
        set_last_error("out_metrics is null");
        return TV_ERR_NULL_PTR;
    }
    let (slot_idx, payload, _cancel) = match acquire_session_call_lease(handle, false) {
        Ok(v) => v,
        Err(code) => return code,
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let mut metrics = TvSessionMetrics {
            model_family: TV_MODEL_FAMILY_UNKNOWN,
            effective_backend: TV_EFFECTIVE_CPU_FULL_RESIDENT,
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
        match &payload {
            SessionPayload::Tier0(_) => {
                metrics.model_family = TV_MODEL_FAMILY_TIER0;
                metrics.effective_backend = TV_EFFECTIVE_CPU_FULL_RESIDENT;
            }
            SessionPayload::Qwen4(sess) => {
                metrics.model_family = TV_MODEL_FAMILY_QWEN4EXP;
                metrics.effective_backend = backend_kind_to_u32(sess.engine.effective_backend());
                let (res_b, str_b) = sess.engine.memory_footprint_bytes();
                metrics.resident_bytes = res_b as u64;
                metrics.streamed_bytes = str_b as u64;
                let sm = sess.engine.streaming_metrics();
                metrics.logical_reads = sm.logical_reads;
                metrics.physical_reads = sm.physical_reads;
                metrics.logical_bytes_read = sm.logical_bytes_read;
                metrics.physical_bytes_read = sm.physical_bytes_read;
                metrics.cache_hits = sm.cache_hits;
                metrics.cache_misses = sm.cache_misses;
                metrics.prefetch_hits_on_time = sm.prefetch_hits_on_time;
                metrics.prefetch_hits_late = sm.prefetch_hits_late;
                metrics.prefetch_wasted_bytes = sm.prefetch_wasted_bytes;
                metrics.temp_expert_allocs = sm.temp_expert_allocs;
                metrics.reclaim_events = sm.reclaim_events;
                metrics.reclaim_bytes_freed = sm.reclaim_bytes_freed;
                metrics.peak_pool_bytes = sm.peak_pool_bytes as u64;
                copy_cstr_fixed(
                    &mut metrics.fallback_reason,
                    sess.fallback_reason.as_deref(),
                );
            }
            SessionPayload::Inkling2(sess) => {
                metrics.model_family = TV_MODEL_FAMILY_INKLING2;
                metrics.effective_backend = TV_EFFECTIVE_CPU_FULL_RESIDENT;
                copy_cstr_fixed(
                    &mut metrics.fallback_reason,
                    sess.fallback_reason.as_deref(),
                );
            }
        }
        // SAFETY: `out_metrics` was verified non-null above.
        unsafe {
            *out_metrics = metrics;
        }
        TV_OK
    }));

    match outcome {
        Ok(code) => {
            release_call_lease(slot_idx, false);
            code
        }
        Err(_) => {
            release_call_lease(slot_idx, true);
            TV_ERR_POISONED
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::{tv_handle_close, tv_handle_drain};
    use std::ffi::CString;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CancelAfterFirst {
        handle: TvHandle,
        chunks: AtomicUsize,
        cancel_after: usize,
    }

    unsafe extern "C" fn cb_count_and_maybe_cancel(
        _ptr: *const u8,
        len: usize,
        userdata: *mut c_void,
    ) {
        if len == 0 || userdata.is_null() {
            return;
        }
        // SAFETY: Test passes valid `&CancelAfterFirst` pointer across synchronous stream.
        let ctx = unsafe { &*(userdata.cast::<CancelAfterFirst>()) };
        let seen = ctx.chunks.fetch_add(1, Ordering::SeqCst) + 1;
        if ctx.cancel_after > 0 && seen >= ctx.cancel_after {
            let _ = tv_session_cancel(ctx.handle);
        }
    }

    #[test]
    fn mobile_ffi_session_open_stream_cancel_regenerate_reclaim_and_close() {
        let builtin = CString::new("tier0://builtin").unwrap();

        // 1) Wrong ABI version rejected cleanly.
        let bad_cfg = TvSessionConfig {
            abi_version: 99,
            ..TvSessionConfig::default()
        };
        let mut bad_h: TvHandle = 0;
        // SAFETY: Valid C strings and stack pointers.
        let bad_rc = unsafe { tv_session_open(builtin.as_ptr(), &bad_cfg, &mut bad_h) };
        assert_eq!(bad_rc, TV_ERR_UNSUPPORTED_ABI);
        assert_eq!(bad_h, 0);

        // 2) Open typed session -> generate & cancel on chunk 1 -> regenerate on same handle!
        let cfg = TvSessionConfig::default();
        let mut h: TvHandle = 0;
        // SAFETY: Valid pointers.
        assert_eq!(
            unsafe { tv_session_open(builtin.as_ptr(), &cfg, &mut h) },
            TV_OK
        );
        assert_ne!(h, 0);

        let prompt = CString::new("Hello mobile session").unwrap();
        let ctx1 = CancelAfterFirst {
            handle: h,
            chunks: AtomicUsize::new(0),
            cancel_after: 1,
        };
        // SAFETY: Valid pointers and synchronous callback lifetime.
        let rc1 = unsafe {
            tv_session_generate_stream(
                h,
                prompt.as_ptr(),
                8,
                Some(cb_count_and_maybe_cancel),
                (&ctx1 as *const CancelAfterFirst)
                    .cast_mut()
                    .cast::<c_void>(),
            )
        };
        assert_eq!(rc1, TV_OK);
        assert_eq!(ctx1.chunks.load(Ordering::SeqCst), 1);

        // Regenerate on the SAME handle after cancel (verifies turn cancellation resets cleanly!).
        let ctx2 = CancelAfterFirst {
            handle: h,
            chunks: AtomicUsize::new(0),
            cancel_after: 0,
        };
        // SAFETY: Valid pointers and synchronous callback lifetime.
        let rc2 = unsafe {
            tv_session_generate_stream(
                h,
                prompt.as_ptr(),
                4,
                Some(cb_count_and_maybe_cancel),
                (&ctx2 as *const CancelAfterFirst)
                    .cast_mut()
                    .cast::<c_void>(),
            )
        };
        assert_eq!(rc2, TV_OK);
        assert!(ctx2.chunks.load(Ordering::SeqCst) >= 1);

        // Notify memory pressure & read metrics cleanly.
        let mut reclaimed = u64::MAX;
        // SAFETY: Valid stack pointer.
        assert_eq!(
            unsafe { tv_session_notify_memory_pressure(h, TV_PRESSURE_CRITICAL, &mut reclaimed) },
            TV_OK
        );
        let mut metrics = TvSessionMetrics {
            model_family: 99,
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
        // SAFETY: Valid stack pointer.
        assert_eq!(unsafe { tv_session_get_metrics(h, &mut metrics) }, TV_OK);
        assert_eq!(metrics.model_family, TV_MODEL_FAMILY_TIER0);

        assert_eq!(tv_handle_close(h), TV_OK);
        assert_eq!(tv_handle_drain(h), TV_OK);
    }
}
