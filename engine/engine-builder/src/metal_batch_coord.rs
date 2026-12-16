//! Deadlock-free single-lock continuous batching coordinator for Metal multi-slot decode and
//! coalesced multi-slot prefill.
//!
//! Concurrent worker threads each own a live GPU slot (`S`) and submit per-step decode or prefill
//! requests by moving `S` into the coordinator. When only a single session is active, requests
//! dispatch with zero wait (`0 us`) so single-stream latency has zero regression. When `2..=8`
//! sessions are active concurrently, the first thread to claim GPU leadership briefly coalesces
//! sibling slots (waking immediately as soon as all active peers arrive, bounded by a sub-ms
//! deadline) and executes a single shared-weight GPU batch (`1x` DRAM weight read across all
//! active slots), then returns every `S` unconditionally to its owner.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const DEFAULT_DECODE_WAIT_US: u64 = 500;
const DEFAULT_PREFILL_WAIT_US: u64 = 3_500;
const MAX_COORDINATOR_BATCH: usize = 8;

/// Trait implemented by Metal resident session types supporting coalesced prefill and lock-step
/// shared-weight batched decode across `1..=8` slots.
pub(crate) trait MetalBatchExecutor: Sized {
    type PrefillReq;
    type DecodeReq;
    type DecodeOut;

    /// Returns `true` if `req` may be coalesced with sibling prefill segments without changing
    /// numerical precision (for example, keeping short `< 8`-token FP32 segments separate from
    /// FP16 NAX GEMM batches).
    fn can_coalesce_prefill(_req: &Self::PrefillReq) -> bool {
        true
    }

    fn exec_prefill_batch(
        sessions: &mut [&mut Self],
        reqs: &[Self::PrefillReq],
    ) -> Result<(), String>;

    fn exec_decode_batch(
        sessions: &mut [&mut Self],
        reqs: &[Self::DecodeReq],
    ) -> Result<Vec<Self::DecodeOut>, String>;
}

struct ReplySlot<S, Out> {
    ready: AtomicBool,
    payload: Mutex<Option<(S, Result<Out, String>)>>,
}

impl<S, Out> ReplySlot<S, Out> {
    fn new() -> Self {
        Self {
            ready: AtomicBool::new(false),
            payload: Mutex::new(None),
        }
    }

    fn complete(&self, session: S, res: Result<Out, String>) {
        if let Ok(mut guard) = self.payload.lock() {
            *guard = Some((session, res));
        }
        self.ready.store(true, Ordering::Release);
    }

    fn take(&self) -> Option<(S, Result<Out, String>)> {
        if !self.ready.load(Ordering::Acquire) {
            return None;
        }
        self.payload.lock().ok().and_then(|mut g| g.take())
    }
}

struct PendingWork<S, Req, Out> {
    session: S,
    req: Req,
    reply: Arc<ReplySlot<S, Out>>,
}

struct CoordState<E: MetalBatchExecutor> {
    gpu_busy: bool,
    prefer_prefill: bool,
    active_sessions: usize,
    active_prefill: usize,
    active_decode: usize,
    pending_prefill: VecDeque<PendingWork<E, E::PrefillReq, ()>>,
    pending_decode: VecDeque<PendingWork<E, E::DecodeReq, E::DecodeOut>>,
}

enum DrainedBatch<E: MetalBatchExecutor> {
    Prefill(Vec<PendingWork<E, E::PrefillReq, ()>>),
    Decode(Vec<PendingWork<E, E::DecodeReq, E::DecodeOut>>),
}

struct GpuBusyGuard<'a, E: MetalBatchExecutor> {
    coord: &'a MetalBatchCoordinator<E>,
    armed: bool,
}

impl<E: MetalBatchExecutor> Drop for GpuBusyGuard<'_, E> {
    fn drop(&mut self) {
        if self.armed {
            if let Ok(mut st) = self.coord.state.lock() {
                st.gpu_busy = false;
                self.coord.cv.notify_all();
            }
        }
    }
}

/// RAII guard tracking an active concurrent request holding a Metal slot.
pub(crate) struct SessionGuard<'a, E: MetalBatchExecutor> {
    coord: &'a MetalBatchCoordinator<E>,
}

impl<E: MetalBatchExecutor> Drop for SessionGuard<'_, E> {
    fn drop(&mut self) {
        if let Ok(mut st) = self.coord.state.lock() {
            st.active_sessions = st.active_sessions.saturating_sub(1);
            self.coord.cv.notify_all();
        }
    }
}

/// Execution phase for a live slot, used to wake waiting leaders immediately when a peer finishes
/// prefill, completes EOS decode, or aborts on SSE cancellation.
#[derive(Clone, Copy)]
enum PhaseKind {
    Prefill,
    Decode,
}

/// RAII guard tracking whether an active slot is currently inside its prefill or decode loop.
pub(crate) struct PhaseGuard<'a, E: MetalBatchExecutor> {
    coord: &'a MetalBatchCoordinator<E>,
    kind: PhaseKind,
}

impl<E: MetalBatchExecutor> Drop for PhaseGuard<'_, E> {
    fn drop(&mut self) {
        if let Ok(mut st) = self.coord.state.lock() {
            match self.kind {
                PhaseKind::Prefill => st.active_prefill = st.active_prefill.saturating_sub(1),
                PhaseKind::Decode => st.active_decode = st.active_decode.saturating_sub(1),
            }
            self.coord.cv.notify_all();
        }
    }
}

fn env_flag_enabled(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Ok(v) => {
            let t = v.trim();
            if t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("no")
                || t.eq_ignore_ascii_case("off")
            {
                false
            } else if t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("yes")
                || t.eq_ignore_ascii_case("on")
            {
                true
            } else {
                default
            }
        }
        Err(_) => default,
    }
}

fn env_duration_us(name: &str, default_us: u64) -> Duration {
    let us = std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default_us)
        .min(50_000);
    Duration::from_micros(us)
}

/// Single-lock deadlock-free continuous batching coordinator shared across all live slots of a
/// Metal resident driver.
pub(crate) struct MetalBatchCoordinator<E: MetalBatchExecutor> {
    max_batch: usize,
    decode_wait: Duration,
    prefill_wait: Duration,
    batch_decode_enabled: bool,
    batch_prefill_enabled: bool,
    state: Mutex<CoordState<E>>,
    cv: Condvar,
}

impl<E: MetalBatchExecutor> MetalBatchCoordinator<E> {
    pub(crate) fn from_env(max_slots: usize) -> Self {
        Self::with_config(
            max_slots,
            env_duration_us("TV_BATCH_DECODE_WAIT_US", DEFAULT_DECODE_WAIT_US),
            env_duration_us("TV_BATCH_PREFILL_WAIT_US", DEFAULT_PREFILL_WAIT_US),
            env_flag_enabled("TV_BATCH_DECODE", true),
            env_flag_enabled("TV_BATCH_PREFILL", true),
        )
    }

    pub(crate) fn with_config(
        max_slots: usize,
        decode_wait: Duration,
        prefill_wait: Duration,
        batch_decode_enabled: bool,
        batch_prefill_enabled: bool,
    ) -> Self {
        Self {
            max_batch: max_slots.clamp(1, MAX_COORDINATOR_BATCH),
            decode_wait,
            prefill_wait,
            batch_decode_enabled,
            batch_prefill_enabled,
            state: Mutex::new(CoordState {
                gpu_busy: false,
                prefer_prefill: false,
                active_sessions: 0,
                active_prefill: 0,
                active_decode: 0,
                pending_prefill: VecDeque::new(),
                pending_decode: VecDeque::new(),
            }),
            cv: Condvar::new(),
        }
    }

    pub(crate) fn enter_session(&self) -> SessionGuard<'_, E> {
        if let Ok(mut st) = self.state.lock() {
            st.active_sessions = st.active_sessions.saturating_add(1);
        }
        SessionGuard { coord: self }
    }

    pub(crate) fn enter_prefill(&self) -> PhaseGuard<'_, E> {
        if let Ok(mut st) = self.state.lock() {
            st.active_prefill = st.active_prefill.saturating_add(1);
        }
        PhaseGuard {
            coord: self,
            kind: PhaseKind::Prefill,
        }
    }

    pub(crate) fn enter_decode(&self) -> PhaseGuard<'_, E> {
        if let Ok(mut st) = self.state.lock() {
            st.active_decode = st.active_decode.saturating_add(1);
        }
        PhaseGuard {
            coord: self,
            kind: PhaseKind::Decode,
        }
    }

    /// Submits one prefill segment and returns `(session, result)` unconditionally so the caller
    /// never leaks a GPU slot on error.
    pub(crate) fn submit_prefill(&self, session: E, req: E::PrefillReq) -> (E, Result<(), String>) {
        let reply = Arc::new(ReplySlot::new());
        {
            let Ok(mut st) = self.state.lock() else {
                return (
                    session,
                    Err("Metal batch coordinator mutex poisoned".to_string()),
                );
            };
            st.pending_prefill.push_back(PendingWork {
                session,
                req,
                reply: Arc::clone(&reply),
            });
            self.cv.notify_all();
        }
        self.drive_until_ready(&reply)
    }

    /// Submits one decode step and returns `(session, result)` unconditionally so the caller
    /// never leaks a GPU slot on error.
    pub(crate) fn submit_decode(
        &self,
        session: E,
        req: E::DecodeReq,
    ) -> (E, Result<E::DecodeOut, String>) {
        let reply = Arc::new(ReplySlot::new());
        {
            let Ok(mut st) = self.state.lock() else {
                return (
                    session,
                    Err("Metal batch coordinator mutex poisoned".to_string()),
                );
            };
            st.pending_decode.push_back(PendingWork {
                session,
                req,
                reply: Arc::clone(&reply),
            });
            self.cv.notify_all();
        }
        self.drive_until_ready(&reply)
    }

    fn drive_until_ready<Out>(&self, reply: &ReplySlot<E, Out>) -> (E, Result<Out, String>) {
        loop {
            if let Some(done) = reply.take() {
                return done;
            }
            let batch_opt = self.try_claim_next_batch(reply);
            if let Some(batch) = batch_opt {
                self.execute_batch(batch);
            }
        }
    }

    fn try_claim_next_batch<Out>(&self, reply: &ReplySlot<E, Out>) -> Option<DrainedBatch<E>> {
        let mut st = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };

        if reply.ready.load(Ordering::Acquire) {
            return None;
        }
        if st.gpu_busy || (st.pending_decode.is_empty() && st.pending_prefill.is_empty()) {
            let _ = self.cv.wait_timeout(st, Duration::from_millis(2));
            return None;
        }

        // Claim GPU leadership before any short coalescing wait so sibling threads never launch
        // competing GPU work concurrently.
        st.gpu_busy = true;
        let has_dec = !st.pending_decode.is_empty();
        let has_pre = !st.pending_prefill.is_empty();
        let choose_prefill = if has_pre && has_dec {
            st.prefer_prefill
        } else {
            has_pre
        };

        if choose_prefill {
            let front_coal = self.batch_prefill_enabled
                && self.max_batch > 1
                && st
                    .pending_prefill
                    .front()
                    .is_some_and(|w| E::can_coalesce_prefill(&w.req));
            if front_coal && !self.prefill_wait.is_zero() {
                let deadline = Instant::now() + self.prefill_wait;
                loop {
                    let expected = st
                        .active_sessions
                        .saturating_sub(st.active_decode)
                        .max(st.active_prefill)
                        .min(self.max_batch);
                    if st.pending_prefill.len() >= expected || expected <= 1 {
                        break;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (next_st, timeout) = match self.cv.wait_timeout(st, deadline - now) {
                        Ok(res) => res,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    st = next_st;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            let Some(first) = st.pending_prefill.pop_front() else {
                st.gpu_busy = false;
                self.cv.notify_all();
                return None;
            };
            let mut batch = Vec::with_capacity(self.max_batch);
            let can_coal = self.batch_prefill_enabled
                && self.max_batch > 1
                && E::can_coalesce_prefill(&first.req);
            batch.push(first);
            if can_coal {
                let mut deferred = VecDeque::new();
                while let Some(item) = st.pending_prefill.pop_front() {
                    if batch.len() < self.max_batch && E::can_coalesce_prefill(&item.req) {
                        batch.push(item);
                    } else {
                        deferred.push_back(item);
                    }
                }
                st.pending_prefill = deferred;
            }
            st.prefer_prefill = false;
            Some(DrainedBatch::Prefill(batch))
        } else {
            if self.batch_decode_enabled && self.max_batch > 1 && !self.decode_wait.is_zero() {
                let deadline = Instant::now() + self.decode_wait;
                loop {
                    let target = st.active_decode.min(self.max_batch);
                    if st.pending_decode.len() >= target || target <= 1 {
                        break;
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (next_st, timeout) = match self.cv.wait_timeout(st, deadline - now) {
                        Ok(res) => res,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    st = next_st;
                    if timeout.timed_out() {
                        break;
                    }
                }
            }

            let cap = if self.batch_decode_enabled {
                self.max_batch
            } else {
                1
            };
            let take_n = st.pending_decode.len().min(cap);
            let mut batch = Vec::with_capacity(take_n);
            for _ in 0..take_n {
                if let Some(item) = st.pending_decode.pop_front() {
                    batch.push(item);
                }
            }
            if batch.is_empty() {
                st.gpu_busy = false;
                self.cv.notify_all();
                return None;
            }
            st.prefer_prefill = true;
            Some(DrainedBatch::Decode(batch))
        }
    }

    fn execute_batch(&self, batch: DrainedBatch<E>) {
        let mut busy_guard = GpuBusyGuard {
            coord: self,
            armed: true,
        };
        match batch {
            DrainedBatch::Prefill(mut items) => {
                let mut sessions: Vec<E> = Vec::with_capacity(items.len());
                let mut reqs: Vec<E::PrefillReq> = Vec::with_capacity(items.len());
                let mut replies: Vec<Arc<ReplySlot<E, ()>>> = Vec::with_capacity(items.len());
                for item in items.drain(..) {
                    sessions.push(item.session);
                    reqs.push(item.req);
                    replies.push(item.reply);
                }
                let res = {
                    let mut refs: Vec<&mut E> = sessions.iter_mut().collect();
                    E::exec_prefill_batch(&mut refs, &reqs)
                };
                for (session, reply) in sessions.into_iter().zip(replies) {
                    reply.complete(session, res.clone());
                }
            }
            DrainedBatch::Decode(mut items) => {
                let mut sessions: Vec<E> = Vec::with_capacity(items.len());
                let mut reqs: Vec<E::DecodeReq> = Vec::with_capacity(items.len());
                let mut replies: Vec<Arc<ReplySlot<E, E::DecodeOut>>> =
                    Vec::with_capacity(items.len());
                for item in items.drain(..) {
                    sessions.push(item.session);
                    reqs.push(item.req);
                    replies.push(item.reply);
                }
                let res = {
                    let mut refs: Vec<&mut E> = sessions.iter_mut().collect();
                    E::exec_decode_batch(&mut refs, &reqs)
                };
                match res {
                    Ok(outs) if outs.len() == sessions.len() => {
                        for ((session, reply), out) in sessions.into_iter().zip(replies).zip(outs) {
                            reply.complete(session, Ok(out));
                        }
                    }
                    Ok(outs) => {
                        let msg = format!(
                            "exec_decode_batch returned {} outputs for {} sessions",
                            outs.len(),
                            sessions.len()
                        );
                        for (session, reply) in sessions.into_iter().zip(replies) {
                            reply.complete(session, Err(msg.clone()));
                        }
                    }
                    Err(err) => {
                        for (session, reply) in sessions.into_iter().zip(replies) {
                            reply.complete(session, Err(err.clone()));
                        }
                    }
                }
            }
        }
        // Explicitly release GPU leadership and wake all waiting peers AFTER replies are marked
        // ready so completed callers immediately observe `ready == true`.
        busy_guard.armed = false;
        if let Ok(mut st) = self.state.lock() {
            st.gpu_busy = false;
            self.cv.notify_all();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    struct DummySlot {
        id: usize,
        steps: usize,
        fail_decode: bool,
    }

    static MAX_DECODE_BATCH_SEEN: AtomicUsize = AtomicUsize::new(0);
    static MAX_PREFILL_BATCH_SEEN: AtomicUsize = AtomicUsize::new(0);

    impl MetalBatchExecutor for DummySlot {
        type PrefillReq = usize;
        type DecodeReq = usize;
        type DecodeOut = (usize, usize);

        fn can_coalesce_prefill(req: &Self::PrefillReq) -> bool {
            *req >= 8
        }

        fn exec_prefill_batch(
            sessions: &mut [&mut Self],
            reqs: &[Self::PrefillReq],
        ) -> Result<(), String> {
            MAX_PREFILL_BATCH_SEEN.fetch_max(sessions.len(), Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(2));
            for (s, &len) in sessions.iter_mut().zip(reqs) {
                s.steps += len;
            }
            Ok(())
        }

        fn exec_decode_batch(
            sessions: &mut [&mut Self],
            reqs: &[Self::DecodeReq],
        ) -> Result<Vec<Self::DecodeOut>, String> {
            MAX_DECODE_BATCH_SEEN.fetch_max(sessions.len(), Ordering::SeqCst);
            if sessions.iter().any(|s| s.fail_decode) {
                return Err("injected decode error".to_string());
            }
            std::thread::sleep(Duration::from_millis(1));
            let mut outs = Vec::with_capacity(sessions.len());
            for (s, &tok) in sessions.iter_mut().zip(reqs) {
                s.steps += 1;
                outs.push((s.id, tok + s.steps));
            }
            Ok(outs)
        }
    }

    #[test]
    fn four_way_concurrent_coalesces_prefill_and_decode_and_recovers_on_error() {
        MAX_DECODE_BATCH_SEEN.store(0, Ordering::SeqCst);
        MAX_PREFILL_BATCH_SEEN.store(0, Ordering::SeqCst);

        let coord = Arc::new(MetalBatchCoordinator::<DummySlot>::with_config(
            4,
            Duration::from_millis(5),
            Duration::from_millis(10),
            true,
            true,
        ));
        let barrier = Arc::new(Barrier::new(4));
        let mut handles = Vec::new();
        for tid in 0..4 {
            let c = Arc::clone(&coord);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                let mut slot = DummySlot {
                    id: tid,
                    steps: 0,
                    fail_decode: false,
                };
                let _sess = c.enter_session();
                b.wait();
                {
                    let _pre = c.enter_prefill();
                    let (s, r) = c.submit_prefill(slot, 16);
                    slot = s;
                    assert!(r.is_ok());
                }
                {
                    let _dec = c.enter_decode();
                    for step in 0..6 {
                        let (s, r) = c.submit_decode(slot, step * 10);
                        slot = s;
                        let (out_id, out_val) = r.unwrap();
                        assert_eq!(out_id, tid);
                        assert_eq!(out_val, step * 10 + 16 + step + 1);
                    }
                }
                slot
            }));
        }
        for (tid, h) in handles.into_iter().enumerate() {
            let slot = h.join().unwrap();
            assert_eq!(slot.id, tid);
            assert_eq!(slot.steps, 22);
        }
        assert!(
            MAX_PREFILL_BATCH_SEEN.load(Ordering::SeqCst) >= 2,
            "expected multi-slot coalesced prefill"
        );
        assert!(
            MAX_DECODE_BATCH_SEEN.load(Ordering::SeqCst) >= 3,
            "expected multi-slot coalesced decode"
        );

        // Verify short (< 8) prefill never coalesces and error always returns owned slot.
        let slot_short = DummySlot {
            id: 9,
            steps: 0,
            fail_decode: true,
        };
        let (slot_short, r_pre) = coord.submit_prefill(slot_short, 3);
        assert!(r_pre.is_ok());
        assert_eq!(slot_short.steps, 3);
        let (slot_after_err, r_err) = coord.submit_decode(slot_short, 1);
        assert!(r_err.is_err());
        assert_eq!(slot_after_err.id, 9);
    }
}
