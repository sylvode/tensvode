//! `tensvode-engine-ffi` — Host-safe C ABI with 64-bit `(slot, NonZeroU32)` generational handle
//! table, `catch_unwind` handle poisoning, callback-reentrant non-blocking `tv_handle_close`,
//! and two-level `tv_handle_drain` (`userdata` barrier) vs `tv_global_shutdown_join` (`dlclose` barrier).

#![allow(unsafe_code)]

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char, c_void};
use std::num::{NonZeroU32, NonZeroU64};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

use tensvode_core_types::{IsolationDomainId, RequestId};
use tensvode_decode_core::SamplingParams;
use tensvode_engine_core::TensvodeEngine;
use tensvode_engine_sdk::create_tier0_engine;
use tensvode_runtime_cancel::CancellationToken;
use tensvode_runtime_request::{ClassifyRequest, GenerateRequest, LengthOverflowPolicy};

pub mod mobile_session;
pub mod quant_pressure;
pub mod realtime_ffi;
pub use realtime_ffi::{
    TV_ERR_CONTEXT_CEILING, TV_ERR_TRUNCATE_OUT_OF_RANGE, TV_ERR_UNSUPPORTED_MODALITY,
    tv_session_append_audio, tv_session_append_tokens, tv_session_append_video_frame,
    tv_session_interrupt_truncate, tv_session_open_realtime,
};
pub use mobile_session::{
    TV_BACKEND_AUTO, TV_BACKEND_CPU, TV_BACKEND_METAL, TV_BACKEND_VULKAN,
    TV_EFFECTIVE_CPU_FULL_RESIDENT, TV_EFFECTIVE_CPU_QUANT_STREAMING,
    TV_EFFECTIVE_METAL_FULL_RESIDENT, TV_EFFECTIVE_METAL_HYBRID_STREAMING,
    TV_LES_MODE_ACTIVE_ONE_LAYER, TV_LES_MODE_OFF, TV_LES_MODE_SHADOW_OBSERVE, TV_MEMORY_MODE_AUTO,
    TV_MEMORY_MODE_FULL_RESIDENT, TV_MEMORY_MODE_STREAMING_EXPERTS, TV_MODEL_FAMILY_DENSE_GGUF,
    TV_MODEL_FAMILY_HF_DIR, TV_MODEL_FAMILY_INKLING2, TV_MODEL_FAMILY_QWEN4EXP,
    TV_MODEL_FAMILY_TIER0, TV_MODEL_FAMILY_UNKNOWN, TV_PRESSURE_CRITICAL, TV_PRESSURE_LOW,
    TV_PRESSURE_MODERATE, TV_PRESSURE_NORMAL, TV_SESSION_ABI_VERSION, TvModelProbeInfo,
    TvSessionConfig, TvSessionMetrics, tv_model_probe, tv_session_cancel,
    tv_session_generate_stream, tv_session_get_metrics, tv_session_notify_memory_pressure,
    tv_session_open,
};
pub use quant_pressure::{
    AndroidTrimTier, IosJetsamTier, MobileMemoryPressureManager, MobilePressureSignal,
    PressureEvictionReport, QuantPageEntry, QuantPageKind, SessionPrecisionSnapshot, TvQuantHandle,
};

pub type TvHandle = u64;
pub const TV_INVALID_HANDLE: TvHandle = 0;

pub const TV_OK: i32 = 0;
pub const TV_ERR_INVALID_HANDLE: i32 = -1;
pub const TV_ERR_NULL_PTR: i32 = -2;
pub const TV_ERR_RUNTIME: i32 = -3;
pub const TV_ERR_POISONED: i32 = -4;
pub const TV_ERR_WOULD_DEADLOCK: i32 = -5;
pub const TV_ERR_SHUTTING_DOWN: i32 = -6;
pub const TV_ERR_UNSUPPORTED_ABI: i32 = -7;
pub const TV_ERR_RESOURCE_EXHAUSTED: i32 = -8;

/// C streaming delta callback: `void (*cb)(const uint8_t* utf8_ptr, size_t len, void* userdata)`.
pub type TvTokenCallback = Option<unsafe extern "C" fn(*const u8, usize, *mut c_void)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotPhase {
    Vacant,
    Active,
    Closing,
    Poisoned,
}

#[derive(Clone)]
pub(crate) enum SessionPayload {
    Tier0(TensvodeEngine),
    Qwen4(Arc<mobile_session::Qwen4MobileSession>),
    Inkling2(Arc<mobile_session::Inkling2MobileSession>),
}

impl SessionPayload {
    fn shutdown_if_tier0(self) {
        if let Self::Tier0(eng) = self {
            let _ = eng.shutdown();
        }
    }
}

pub(crate) struct HandleSlot {
    pub(crate) generation: NonZeroU32,
    phase: SlotPhase,
    in_flight_calls: usize,
    in_flight_callbacks: usize,
    engine: Option<SessionPayload>,
    pub(crate) cancel: CancellationToken,
}

pub(crate) struct GlobalFfiState {
    shutting_down: bool,
    pub(crate) slots: Vec<HandleSlot>,
    worker_threads: Vec<JoinHandle<()>>,
}

pub(crate) struct GlobalFfiTable {
    pub(crate) mu: Mutex<GlobalFfiState>,
    cv: Condvar,
}

static FFI_TABLE: OnceLock<GlobalFfiTable> = OnceLock::new();

thread_local! {
    static ACTIVE_CALLBACK_HANDLES: RefCell<Vec<TvHandle>> = const { RefCell::new(Vec::new()) };
    static IS_FFI_WORKER: Cell<bool> = const { Cell::new(false) };
    static LAST_FFI_ERROR: RefCell<Vec<u8>> = RefCell::new(vec![0]);
}

pub(crate) fn table() -> &'static GlobalFfiTable {
    FFI_TABLE.get_or_init(|| GlobalFfiTable {
        mu: Mutex::new(GlobalFfiState {
            shutting_down: false,
            slots: Vec::new(),
            worker_threads: Vec::new(),
        }),
        cv: Condvar::new(),
    })
}

pub(crate) fn set_last_error(msg: &str) {
    LAST_FFI_ERROR.with(|buf| {
        let mut b = buf.borrow_mut();
        b.clear();
        for &byte in msg.as_bytes() {
            if byte != 0 {
                b.push(byte);
            }
        }
        b.push(0);
    });
}

#[inline]
fn pack_handle(slot_idx: u32, generation: NonZeroU32) -> TvHandle {
    ((generation.get() as u64) << 32) | (slot_idx as u64)
}

#[inline]
pub(crate) fn unpack_handle(h: TvHandle) -> Option<(usize, NonZeroU32)> {
    let gen_raw = (h >> 32) as u32;
    let slot_idx = (h & 0xFFFF_FFFF) as usize;
    NonZeroU32::new(gen_raw).map(|g| (slot_idx, g))
}

#[inline]
fn next_nonzero_gen(cur: NonZeroU32) -> NonZeroU32 {
    let next = cur.get().wrapping_add(1);
    NonZeroU32::new(next).unwrap_or(NonZeroU32::MIN)
}

/// Retires slot when `Closing` and `in_flight_calls == 0 && in_flight_callbacks == 0`.
/// Returns any `SessionPayload` so the caller drops it OUTSIDE the table mutex!
fn maybe_finalize_slot_locked(slot: &mut HandleSlot) -> Option<SessionPayload> {
    if slot.phase == SlotPhase::Closing
        && slot.in_flight_calls == 0
        && slot.in_flight_callbacks == 0
    {
        let payload = slot.engine.take();
        slot.phase = SlotPhase::Vacant;
        slot.generation = next_nonzero_gen(slot.generation);
        slot.cancel = CancellationToken::new();
        return payload;
    }
    None
}

pub(crate) fn insert_session_payload(payload: SessionPayload) -> Result<TvHandle, i32> {
    let tbl = table();
    let Ok(mut st) = tbl.mu.lock() else {
        set_last_error("global FFI table mutex poisoned");
        return Err(TV_ERR_POISONED);
    };
    if st.shutting_down && st.worker_threads.is_empty() {
        st.shutting_down = false;
    }
    if st.shutting_down {
        set_last_error("cannot create engine while global shutdown is in progress");
        return Err(TV_ERR_SHUTTING_DOWN);
    }
    let handle = if let Some((idx, slot)) = st
        .slots
        .iter_mut()
        .enumerate()
        .find(|(_, s)| s.phase == SlotPhase::Vacant)
    {
        slot.phase = SlotPhase::Active;
        slot.in_flight_calls = 0;
        slot.in_flight_callbacks = 0;
        slot.engine = Some(payload);
        slot.cancel = CancellationToken::new();
        pack_handle(idx as u32, slot.generation)
    } else {
        let idx = st.slots.len();
        let gen_init = NonZeroU32::MIN;
        st.slots.push(HandleSlot {
            generation: gen_init,
            phase: SlotPhase::Active,
            in_flight_calls: 0,
            in_flight_callbacks: 0,
            engine: Some(payload),
            cancel: CancellationToken::new(),
        });
        pack_handle(idx as u32, gen_init)
    };
    Ok(handle)
}

/// Acquires an in-flight call lease on any typed session handle. When `reset_turn_cancel` is true
/// and no other calls are active on this slot, installs a fresh `CancellationToken` for the turn.
pub(crate) fn acquire_session_call_lease(
    handle: TvHandle,
    reset_turn_cancel: bool,
) -> Result<(usize, SessionPayload, CancellationToken), i32> {
    let Some((idx, gen_id)) = unpack_handle(handle) else {
        set_last_error("malformed or zero TvHandle");
        return Err(TV_ERR_INVALID_HANDLE);
    };
    let tbl = table();
    let Ok(mut st) = tbl.mu.lock() else {
        set_last_error("global FFI table mutex poisoned");
        return Err(TV_ERR_POISONED);
    };
    if st.shutting_down {
        set_last_error("global FFI runtime is shutting down");
        return Err(TV_ERR_SHUTTING_DOWN);
    }
    let Some(slot) = st.slots.get_mut(idx) else {
        set_last_error("TvHandle slot out of range");
        return Err(TV_ERR_INVALID_HANDLE);
    };
    if slot.generation != gen_id {
        set_last_error("stale TvHandle generation");
        return Err(TV_ERR_INVALID_HANDLE);
    }
    match slot.phase {
        SlotPhase::Vacant | SlotPhase::Closing => {
            set_last_error("TvHandle is closed or closing");
            Err(TV_ERR_INVALID_HANDLE)
        }
        SlotPhase::Poisoned => {
            set_last_error("TvHandle is poisoned after a prior caught panic");
            Err(TV_ERR_POISONED)
        }
        SlotPhase::Active => {
            let Some(payload) = slot.engine.clone() else {
                set_last_error("missing engine payload");
                return Err(TV_ERR_INVALID_HANDLE);
            };
            if reset_turn_cancel && slot.in_flight_calls == 0 {
                slot.cancel = CancellationToken::new();
            }
            slot.in_flight_calls += 1;
            Ok((idx, payload, slot.cancel.clone()))
        }
    }
}

/// Acquires an in-flight call lease on a Tier-0 `handle`, returning `(slot_idx, engine_clone, cancel_clone)`.
fn acquire_call_lease(handle: TvHandle) -> Result<(usize, TensvodeEngine, CancellationToken), i32> {
    let (idx, payload, cancel) = acquire_session_call_lease(handle, false)?;
    match payload {
        SessionPayload::Tier0(eng) => Ok((idx, eng, cancel)),
        SessionPayload::Qwen4(_) | SessionPayload::Inkling2(_) => {
            release_call_lease(idx, false);
            set_last_error("handle is a typed mobile session; use tv_session_* APIs");
            Err(TV_ERR_INVALID_HANDLE)
        }
    }
}

pub(crate) fn release_call_lease(slot_idx: usize, panicked: bool) {
    let tbl = table();
    let mut to_drop = None;
    if let Ok(mut st) = tbl.mu.lock() {
        if let Some(slot) = st.slots.get_mut(slot_idx) {
            slot.in_flight_calls = slot.in_flight_calls.saturating_sub(1);
            if panicked && slot.phase == SlotPhase::Active {
                slot.phase = SlotPhase::Poisoned;
                slot.cancel.cancel(1);
            }
            to_drop = maybe_finalize_slot_locked(slot);
        }
        tbl.cv.notify_all();
    }
    drop(to_drop);
}

pub(crate) struct CallbackScopeGuard {
    slot_idx: usize,
}

impl CallbackScopeGuard {
    pub(crate) fn enter(slot_idx: usize, handle: TvHandle) -> Self {
        if let Ok(mut st) = table().mu.lock()
            && let Some(slot) = st.slots.get_mut(slot_idx)
        {
            slot.in_flight_callbacks += 1;
        }
        ACTIVE_CALLBACK_HANDLES.with(|stack| stack.borrow_mut().push(handle));
        Self { slot_idx }
    }
}

impl Drop for CallbackScopeGuard {
    fn drop(&mut self) {
        ACTIVE_CALLBACK_HANDLES.with(|stack| {
            let _ = stack.borrow_mut().pop();
        });
        let tbl = table();
        let mut to_drop = None;
        if let Ok(mut st) = tbl.mu.lock() {
            if let Some(slot) = st.slots.get_mut(self.slot_idx) {
                slot.in_flight_callbacks = slot.in_flight_callbacks.saturating_sub(1);
                to_drop = maybe_finalize_slot_locked(slot);
            }
            tbl.cv.notify_all();
        }
        drop(to_drop);
    }
}

/// Copies the thread-local last error message as a NUL-terminated UTF-8 C string into `out_buf`.
///
/// # Safety
/// If `out_buf` is non-null and `buf_cap > 0`, `out_buf` must point to at least `buf_cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_last_error_message(out_buf: *mut c_char, buf_cap: usize) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        LAST_FFI_ERROR.with(|b| {
            let src = b.borrow();
            let msg_len = src.len().saturating_sub(1);
            if !out_buf.is_null() && buf_cap > 0 {
                let copy_n = msg_len.min(buf_cap - 1);
                // SAFETY: Caller guarantees `out_buf` points to at least `buf_cap` writable bytes.
                unsafe {
                    ptr::copy_nonoverlapping(src.as_ptr(), out_buf.cast::<u8>(), copy_n);
                    *out_buf.add(copy_n) = 0;
                }
            }
            msg_len
        })
    }));
    res.unwrap_or(0)
}

/// Creates a deterministic in-memory Tier-0 (`tv-micro-sec-hybrid`) engine handle.
///
/// # Safety
/// `out_handle` must be either null (returns `TV_ERR_NULL_PTR`) or a valid aligned writable pointer to `TvHandle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_engine_create_tier0(out_handle: *mut TvHandle) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if out_handle.is_null() {
            set_last_error("out_handle pointer is null");
            return TV_ERR_NULL_PTR;
        }
        let engine = create_tier0_engine();
        let handle = match insert_session_payload(SessionPayload::Tier0(engine)) {
            Ok(h) => h,
            Err(code) => return code,
        };

        // SAFETY: `out_handle` was verified non-null above and points to a writable `TvHandle`.
        unsafe {
            *out_handle = handle;
        }
        TV_OK
    }));
    res.unwrap_or_else(|_| {
        set_last_error("panic caught in tv_engine_create_tier0");
        TV_ERR_POISONED
    })
}

/// Runs streaming generation, invoking `callback(ptr, len, userdata)` for each UTF-8 chunk.
/// Callback-reentrant safe: `callback` MAY call `tv_handle_close(handle)` without deadlocking!
///
/// # Safety
/// `prompt_cstr` must be a valid NUL-terminated C string for the call duration, and `userdata` must remain valid across synchronous `callback` invocations.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_engine_generate_stream(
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
    let (slot_idx, engine, cancel) = match acquire_call_lease(handle) {
        Ok(v) => v,
        Err(code) => return code,
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `prompt_cstr` is a valid NUL-terminated C string for the call duration.
        let prompt_bytes = unsafe { CStr::from_ptr(prompt_cstr).to_bytes().to_vec() };
        let tenant = NonZeroU64::new(1).map_or(
            IsolationDomainId::authorized_public(),
            IsolationDomainId::private_tenant,
        );
        let req = GenerateRequest {
            request_id: RequestId(1),
            domain: tenant,
            prompt: prompt_bytes,
            max_new_tokens: max_new_tokens.max(1),
            sampling: SamplingParams::default(),
            stop_strings: Vec::new(),
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        };

        let gen_res = engine.generate_with_callback(&req, &cancel, |delta| {
            if let Some(cb) = callback {
                let _cb_guard = CallbackScopeGuard::enter(slot_idx, handle);
                // SAFETY: `delta` is valid UTF-8 bytes alive across synchronous `cb`, and `userdata` is owned by host until `tv_handle_drain`.
                unsafe {
                    cb(delta.as_ptr(), delta.len(), userdata);
                }
            }
            cancel.check()
        });

        match gen_res {
            Ok(_) | Err(tensvode_core_error::CoreError::Cancelled(_)) => TV_OK,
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
            set_last_error("panic caught across FFI boundary; handle poisoned");
            release_call_lease(slot_idx, true);
            TV_ERR_POISONED
        }
    }
}

/// Spawns an asynchronous background streaming task tracked by the global FFI worker registry
/// so `tv_handle_drain` and `tv_global_shutdown_join` can deterministically join it!
///
/// # Safety
/// `prompt_cstr` must be a valid NUL-terminated C string for the call duration, and `userdata` must remain valid until `tv_handle_drain(handle)` returns `TV_OK`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_engine_generate_async(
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
    let (slot_idx, engine, cancel) = match acquire_call_lease(handle) {
        Ok(v) => v,
        Err(code) => return code,
    };
    // SAFETY: Copy prompt bytes synchronously before returning to C caller!
    let prompt_bytes = unsafe { CStr::from_ptr(prompt_cstr).to_bytes().to_vec() };
    let userdata_addr = userdata as usize;

    let spawn_res = thread::Builder::new()
        .name("tv-ffi-async-stream".to_string())
        .spawn(move || {
            IS_FFI_WORKER.with(|f| f.set(true));
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                let tenant = NonZeroU64::new(1).map_or(
                    IsolationDomainId::authorized_public(),
                    IsolationDomainId::private_tenant,
                );
                let req = GenerateRequest {
                    request_id: RequestId(2),
                    domain: tenant,
                    prompt: prompt_bytes,
                    max_new_tokens: max_new_tokens.max(1),
                    sampling: SamplingParams::default(),
                    stop_strings: Vec::new(),
                    draft_k: 0,
                    overflow_policy: LengthOverflowPolicy::RejectOverflow,
                    priority: 0,
                };
                let _ = engine.generate_with_callback(&req, &cancel, |delta| {
                    if let Some(cb) = callback {
                        let _cb_guard = CallbackScopeGuard::enter(slot_idx, handle);
                        // SAFETY: Host contract keeps `userdata` alive until `tv_handle_drain(handle)` returns `TV_OK`.
                        unsafe {
                            cb(delta.as_ptr(), delta.len(), userdata_addr as *mut c_void);
                        }
                    }
                    cancel.check()
                });
            }));
            release_call_lease(slot_idx, outcome.is_err());
        });

    match spawn_res {
        Ok(jh) => {
            if let Ok(mut st) = table().mu.lock() {
                st.worker_threads.push(jh);
            }
            TV_OK
        }
        Err(e) => {
            set_last_error(&e.to_string());
            release_call_lease(slot_idx, false);
            TV_ERR_RUNTIME
        }
    }
}

/// Synchronous security classification over C ABI writing `predicted_label` and `anomaly_score`.
///
/// # Safety
/// `payload_ptr` must be readable for `payload_len` bytes, and `out_label` / `out_anomaly_score` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tv_engine_classify(
    handle: TvHandle,
    payload_ptr: *const u8,
    payload_len: usize,
    out_label: *mut u32,
    out_anomaly_score: *mut f32,
) -> i32 {
    if payload_ptr.is_null() || out_label.is_null() || out_anomaly_score.is_null() {
        set_last_error("null pointer argument in tv_engine_classify");
        return TV_ERR_NULL_PTR;
    }
    let (slot_idx, engine, _cancel) = match acquire_call_lease(handle) {
        Ok(v) => v,
        Err(code) => return code,
    };

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `payload_ptr` is readable for `payload_len` bytes.
        let payload = unsafe { std::slice::from_raw_parts(payload_ptr, payload_len).to_vec() };
        let req = ClassifyRequest {
            request_id: RequestId(3),
            payload,
            overflow_policy: LengthOverflowPolicy::default_for_security_scan(128),
        };
        match engine.classify(&req) {
            Ok(resp) => {
                // SAFETY: `out_label` and `out_anomaly_score` were verified non-null above.
                unsafe {
                    *out_label = resp.predicted_label as u32;
                    *out_anomaly_score = resp.anomaly_score;
                }
                TV_OK
            }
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
            set_last_error("panic caught in tv_engine_classify; handle poisoned");
            release_call_lease(slot_idx, true);
            TV_ERR_POISONED
        }
    }
}

/// Deterministic fault-injection entrypoint verifying `catch_unwind` transitions `handle` to
/// `Poisoned` (`TV_ERR_POISONED`) without unwinding across the C ABI boundary!
#[unsafe(no_mangle)]
pub extern "C" fn tv_inject_panic_for_test(handle: TvHandle) -> i32 {
    let (slot_idx, _engine, _cancel) = match acquire_call_lease(handle) {
        Ok(v) => v,
        Err(code) => return code,
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        panic!("intentional FFI fault-injection panic");
    }));
    match outcome {
        Ok(()) => {
            release_call_lease(slot_idx, false);
            TV_OK
        }
        Err(_) => {
            set_last_error("caught intentional fault-injection panic; handle is now Poisoned");
            release_call_lease(slot_idx, true);
            TV_ERR_POISONED
        }
    }
}

/// Callback-reentrant non-blocking close:
/// - Atomically marks `Active/Poisoned -> Closing` and signals cancellation.
/// - If `in_flight_calls + in_flight_callbacks > 0` (e.g. called from inside a token callback!),
///   returns `TV_OK` IMMEDIATELY without blocking; the last exiting lease retires the slot!
#[unsafe(no_mangle)]
pub extern "C" fn tv_handle_close(handle: TvHandle) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some((idx, gen_id)) = unpack_handle(handle) else {
            set_last_error("invalid TvHandle in tv_handle_close");
            return TV_ERR_INVALID_HANDLE;
        };
        let tbl = table();
        let to_drop;
        {
            let Ok(mut st) = tbl.mu.lock() else {
                return TV_ERR_POISONED;
            };
            let Some(slot) = st.slots.get_mut(idx) else {
                set_last_error("TvHandle slot out of range");
                return TV_ERR_INVALID_HANDLE;
            };
            if slot.generation != gen_id || slot.phase == SlotPhase::Vacant {
                set_last_error("stale or already-closed TvHandle");
                return TV_ERR_INVALID_HANDLE;
            }
            slot.cancel.cancel(1);
            slot.phase = SlotPhase::Closing;
            to_drop = maybe_finalize_slot_locked(slot);
            tbl.cv.notify_all();
        }
        drop(to_drop);
        realtime_ffi::remove_realtime_state_for_handle(handle);
        TV_OK
    }));
    res.unwrap_or(TV_ERR_POISONED)
}

/// Level-1 Barrier (`userdata` lifetime barrier):
/// - If called from inside an active callback for `handle`, returns `TV_ERR_WOULD_DEADLOCK` immediately!
/// - Otherwise ensures `handle` is closing/closed and blocks until `in_flight_calls == 0` AND
///   `in_flight_callbacks == 0`, guaranteeing zero further access to `userdata`!
#[unsafe(no_mangle)]
pub extern "C" fn tv_handle_drain(handle: TvHandle) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let in_same_cb = ACTIVE_CALLBACK_HANDLES.with(|stack| stack.borrow().contains(&handle));
        if in_same_cb {
            set_last_error("calling tv_handle_drain inside its own callback would deadlock");
            return TV_ERR_WOULD_DEADLOCK;
        }
        let Some((idx, gen_id)) = unpack_handle(handle) else {
            set_last_error("invalid TvHandle in tv_handle_drain");
            return TV_ERR_INVALID_HANDLE;
        };
        let tbl = table();
        let mut to_drop = None;
        {
            let Ok(mut st) = tbl.mu.lock() else {
                return TV_ERR_POISONED;
            };
            let Some(slot) = st.slots.get_mut(idx) else {
                return TV_ERR_INVALID_HANDLE;
            };
            // If `tv_handle_close` already retired this handle and bumped generation, drain is trivially satisfied!
            if slot.generation != gen_id {
                return TV_OK;
            }
            if slot.phase == SlotPhase::Active || slot.phase == SlotPhase::Poisoned {
                slot.cancel.cancel(1);
                slot.phase = SlotPhase::Closing;
                to_drop = maybe_finalize_slot_locked(slot);
            }
            while st.slots[idx].generation == gen_id
                && (st.slots[idx].in_flight_calls > 0 || st.slots[idx].in_flight_callbacks > 0)
            {
                st = match tbl.cv.wait(st) {
                    Ok(g) => g,
                    Err(_) => return TV_ERR_POISONED,
                };
            }
            if st.slots[idx].generation == gen_id {
                let extra = maybe_finalize_slot_locked(&mut st.slots[idx]);
                if to_drop.is_none() {
                    to_drop = extra;
                }
            }
        }
        drop(to_drop);
        realtime_ffi::remove_realtime_state_for_handle(handle);
        TV_OK
    }));
    res.unwrap_or(TV_ERR_POISONED)
}

/// Level-2 Barrier (module `dlclose` safety barrier):
/// Cancels all remaining handles, waits for all handle leases to drain, and synchronously `join()`s
/// every background FFI worker OS thread so zero Tensvode instructions remain in flight!
#[unsafe(no_mangle)]
pub extern "C" fn tv_global_shutdown_join() -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let in_cb = ACTIVE_CALLBACK_HANDLES.with(|s| !s.borrow().is_empty());
        let in_worker = IS_FFI_WORKER.with(Cell::get);
        if in_cb || in_worker {
            set_last_error(
                "tv_global_shutdown_join cannot be called from inside a callback or FFI worker thread",
            );
            return TV_ERR_WOULD_DEADLOCK;
        }

        let tbl = table();
        let mut engines_to_drop = Vec::new();
        let workers_to_join: Vec<JoinHandle<()>> = {
            let Ok(mut st) = tbl.mu.lock() else {
                return TV_ERR_POISONED;
            };
            st.shutting_down = true;
            for slot in &mut st.slots {
                if slot.phase != SlotPhase::Vacant {
                    slot.cancel.cancel(1);
                    slot.phase = SlotPhase::Closing;
                    if let Some(eng) = maybe_finalize_slot_locked(slot) {
                        engines_to_drop.push(eng);
                    }
                }
            }
            std::mem::take(&mut st.worker_threads)
        };

        for jh in workers_to_join {
            let _ = jh.join();
        }

        if let Ok(mut st) = tbl.mu.lock() {
            while st
                .slots
                .iter()
                .any(|s| s.in_flight_calls > 0 || s.in_flight_callbacks > 0)
            {
                st = match tbl.cv.wait(st) {
                    Ok(g) => g,
                    Err(_) => return TV_ERR_POISONED,
                };
            }
            for slot in &mut st.slots {
                if let Some(eng) = maybe_finalize_slot_locked(slot) {
                    engines_to_drop.push(eng);
                }
            }
        }
        for eng in engines_to_drop {
            eng.shutdown_if_tier0();
        }
        TV_OK
    }));
    res.unwrap_or(TV_ERR_POISONED)
}
