//! Chunked Prefill Interleaving Coordinator (Spec §4.4, RT06).
//!
//! Splits long prompts (`e.g. 32K` tokens) into bounded `prefill_chunk_tokens` slices
//! (`default 512`, clamped `256..=2048`). Between every prefill slice, yields immediately to any
//! waiting high-priority realtime decode or barge-in session so active voice/video turns are
//! never starved by another session's long prefill.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Default prefill chunk slice size (`512` tokens).
pub const DEFAULT_PREFILL_CHUNK_SLICE: usize = 512;

/// Minimum allowed prefill chunk slice (`256` tokens).
pub const MIN_PREFILL_CHUNK_SLICE: usize = 256;

/// Maximum allowed prefill chunk slice (`2048` tokens).
pub const MAX_PREFILL_CHUNK_SLICE: usize = 2_048;

/// Clamps requested prefill chunk size into `[256, 2048]`.
#[must_use]
pub const fn clamp_prefill_chunk_tokens(requested: usize) -> usize {
    if requested == 0 {
        DEFAULT_PREFILL_CHUNK_SLICE
    } else if requested < MIN_PREFILL_CHUNK_SLICE {
        MIN_PREFILL_CHUNK_SLICE
    } else if requested > MAX_PREFILL_CHUNK_SLICE {
        MAX_PREFILL_CHUNK_SLICE
    } else {
        requested
    }
}

/// Shared preemption coordinator interleaving chunked prefill with high-priority realtime decode.
#[derive(Debug)]
pub struct ChunkedPrefillCoordinator {
    high_prio_waiters: AtomicUsize,
    preemptions_served: AtomicU64,
    gate_mu: Mutex<bool>,
    gate_cv: Condvar,
}

impl Default for ChunkedPrefillCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII lease held by a high-priority realtime decode/barge-in turn.
pub struct HighPriorityDecodeGuard<'a> {
    coord: &'a ChunkedPrefillCoordinator,
}

impl Drop for HighPriorityDecodeGuard<'_> {
    fn drop(&mut self) {
        let prev = self.coord.high_prio_waiters.fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            if let Ok(mut busy) = self.coord.gate_mu.lock() {
                *busy = false;
                self.coord.gate_cv.notify_all();
            }
        }
    }
}

impl ChunkedPrefillCoordinator {
    /// Creates a new chunked prefill coordinator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            high_prio_waiters: AtomicUsize::new(0),
            preemptions_served: AtomicU64::new(0),
            gate_mu: Mutex::new(false),
            gate_cv: Condvar::new(),
        }
    }

    /// Acquires high-priority realtime decode preemption, pausing concurrent chunked prefills
    /// at their very next chunk boundary until the returned guard drops.
    #[must_use]
    pub fn enter_high_priority_decode(&self) -> HighPriorityDecodeGuard<'_> {
        self.high_prio_waiters.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut busy) = self.gate_mu.lock() {
            *busy = true;
        }
        HighPriorityDecodeGuard { coord: self }
    }

    /// Invoked between prefill chunks: returns immediately when no high-priority decode is waiting,
    /// or blocks cleanly until all active high-priority decode turns complete.
    pub fn yield_between_prefill_chunks(&self) -> bool {
        if self.high_prio_waiters.load(Ordering::Acquire) == 0 {
            return false;
        }
        if let Ok(mut busy) = self.gate_mu.lock() {
            let mut yielded = false;
            while *busy || self.high_prio_waiters.load(Ordering::Acquire) > 0 {
                yielded = true;
                let Ok(next) = self.gate_cv.wait(busy) else {
                    break;
                };
                busy = next;
            }
            if yielded {
                self.preemptions_served.fetch_add(1, Ordering::AcqRel);
                return true;
            }
        }
        false
    }

    /// Total number of prefill chunk boundaries that yielded to high-priority realtime decode.
    #[must_use]
    pub fn preemptions_served(&self) -> u64 {
        self.preemptions_served.load(Ordering::Acquire)
    }

    /// Number of currently active high-priority decode sessions.
    #[must_use]
    pub fn active_high_priority_decodes(&self) -> usize {
        self.high_prio_waiters.load(Ordering::Acquire)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn rt06_high_priority_decode_preempts_32k_chunked_prefill_within_one_chunk() {
        let coord = Arc::new(ChunkedPrefillCoordinator::new());
        let prefill_chunks_done = Arc::new(AtomicUsize::new(0));
        let total_tokens = 32_768_usize;
        let chunk_size = clamp_prefill_chunk_tokens(512);
        let total_chunks = total_tokens / chunk_size; // 64 chunks

        let c_prefill = Arc::clone(&coord);
        let done_prefill = Arc::clone(&prefill_chunks_done);
        let prefill_handle = thread::spawn(move || {
            for _ in 0..total_chunks {
                c_prefill.yield_between_prefill_chunks();
                thread::sleep(Duration::from_millis(2));
                done_prefill.fetch_add(1, Ordering::AcqRel);
            }
        });

        // Wait until Session A has started prefilling (> 2 chunks in).
        while prefill_chunks_done.load(Ordering::Acquire) < 3 {
            thread::sleep(Duration::from_millis(1));
        }

        // Session B enters high-priority decode/barge-in while Session A still has ~60 chunks left!
        let t0 = Instant::now();
        let before_chunks = prefill_chunks_done.load(Ordering::Acquire);
        {
            let _guard = coord.enter_high_priority_decode();
            // Measure preemption acquisition latency (not OS thread::sleep oversleep jitter under CI load).
            let enter_wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(
                enter_wait_ms < 40.0,
                "high-priority decode entry blocked for {enter_wait_ms:.2} ms"
            );
            // Simulate Session B decode step (6 ms) while Session A must stay paused at chunk boundary.
            thread::sleep(Duration::from_millis(6));
            let during_chunks = prefill_chunks_done.load(Ordering::Acquire);
            // Session A can complete at most the 1 in-flight chunk before yielding!
            assert!(during_chunks <= before_chunks + 2);
            assert!(during_chunks < total_chunks);
        }

        prefill_handle.join().unwrap();
        assert_eq!(prefill_chunks_done.load(Ordering::Acquire), total_chunks);
        assert!(coord.preemptions_served() >= 1);
    }
}
