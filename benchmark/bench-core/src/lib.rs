//! `tensvode-bench-core` — Monotonic latency percentiles (`p50`, `p95`, `p99`), monotonic timer,
//! and hot-path allocation delta auditing protocol.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use tensvode_core_error::{CoreError, CoreResult};

pub mod evidence;
pub mod model_grouping;
pub mod trial;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatencySummaryUs {
    pub samples: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub p99_us: f64,
    pub mean_us: f64,
}

#[must_use]
pub fn summarize_latencies_us(raw_us: &[u64]) -> LatencySummaryUs {
    if raw_us.is_empty() {
        return LatencySummaryUs {
            samples: 0,
            p50_us: 0.0,
            p95_us: 0.0,
            p99_us: 0.0,
            mean_us: 0.0,
        };
    }
    let mut sorted = raw_us.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let pct = |q: f64| -> f64 {
        let idx = (((n - 1) as f64) * q).round() as usize;
        sorted[idx.min(n - 1)] as f64
    };
    let sum: u64 = sorted.iter().sum();
    LatencySummaryUs {
        samples: n,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
        mean_us: (sum as f64) / (n as f64),
    }
}

/// Thread-safe allocation event counter used by pre-allocated arena/ring hot paths to assert zero unexpected heap growth.
#[derive(Debug, Default)]
pub struct AllocationAuditCounter {
    alloc_events: AtomicU64,
    realloc_events: AtomicU64,
    allocated_bytes: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationDeltaSnapshot {
    pub alloc_events: u64,
    pub realloc_events: u64,
    pub allocated_bytes: u64,
}

impl AllocationAuditCounter {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            alloc_events: AtomicU64::new(0),
            realloc_events: AtomicU64::new(0),
            allocated_bytes: AtomicU64::new(0),
        }
    }

    pub fn record_alloc(&self, bytes: u64, is_realloc: bool) {
        if is_realloc {
            self.realloc_events.fetch_add(1, Ordering::Relaxed);
        } else {
            self.alloc_events.fetch_add(1, Ordering::Relaxed);
        }
        self.allocated_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> AllocationDeltaSnapshot {
        AllocationDeltaSnapshot {
            alloc_events: self.alloc_events.load(Ordering::Relaxed),
            realloc_events: self.realloc_events.load(Ordering::Relaxed),
            allocated_bytes: self.allocated_bytes.load(Ordering::Relaxed),
        }
    }

    /// Measures `(result, elapsed_us, delta_allocations)` across `f` and optionally asserts zero hot-path allocations.
    pub fn measure_hot_path<T, F>(
        &self,
        enforce_zero_alloc: bool,
        f: F,
    ) -> CoreResult<(T, u64, AllocationDeltaSnapshot)>
    where
        F: FnOnce() -> T,
    {
        let before = self.snapshot();
        let t0 = Instant::now();
        let out = f();
        let elapsed_us = t0.elapsed().as_micros().max(1) as u64;
        let after = self.snapshot();
        let delta = AllocationDeltaSnapshot {
            alloc_events: after.alloc_events.saturating_sub(before.alloc_events),
            realloc_events: after.realloc_events.saturating_sub(before.realloc_events),
            allocated_bytes: after.allocated_bytes.saturating_sub(before.allocated_bytes),
        };
        if enforce_zero_alloc && (delta.alloc_events > 0 || delta.realloc_events > 0) {
            return Err(CoreError::ResourceExhausted(
                "unexpected heap allocation or Vec reallocation detected on zero-alloc hot path",
            ));
        }
        Ok((out, elapsed_us, delta))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_percentiles_and_detects_hot_path_allocation_violations() {
        let sum = summarize_latencies_us(&[10, 20, 30, 40, 100]);
        assert_eq!(sum.samples, 5);
        assert!((sum.p50_us - 30.0).abs() < 1e-6);

        let tracker = AllocationAuditCounter::new();
        let (val, _, delta) = tracker.measure_hot_path(true, || 6 * 7).unwrap();
        assert_eq!(val, 42);
        assert_eq!(delta.alloc_events, 0);

        let err = tracker.measure_hot_path(true, || {
            tracker.record_alloc(128, true);
        });
        assert!(err.is_err());
    }
}
