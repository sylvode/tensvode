//! `tensvode-runtime-metrics` — Dual-denominator SLO Goodput (`submitted_total` vs `admitted_total`),
//! TTFT / TPOT latency counters, and cancellation page-reclaim latency tracking.

use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub struct RuntimeMetrics {
    pub submitted_total: AtomicU64,
    pub admitted_total: AtomicU64,
    pub rejected_overload_total: AtomicU64,
    pub completed_within_slo_total: AtomicU64,
    pub cancelled_total: AtomicU64,
    pub last_ttft_us: AtomicU64,
    pub last_tpot_us: AtomicU64,
    pub max_cancel_reclaim_ns: AtomicU64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualGoodputSnapshot {
    pub submitted: u64,
    pub admitted: u64,
    pub rejected_overload: u64,
    pub completed_within_slo: u64,
    /// Primary system Goodput denominator: `completed_within_slo / submitted_total`.
    pub system_goodput_ratio: f64,
    /// Admitted service ratio: `completed_within_slo / admitted_total`.
    pub admitted_slo_ratio: f64,
}

impl RuntimeMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_submitted(&self) {
        self.submitted_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_admitted(&self) {
        self.admitted_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_rejected_overload(&self) {
        self.rejected_overload_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_completion(&self, ttft_us: u64, tpot_us: u64, met_slo: bool) {
        self.last_ttft_us.store(ttft_us, Ordering::Relaxed);
        self.last_tpot_us.store(tpot_us, Ordering::Relaxed);
        if met_slo {
            self.completed_within_slo_total
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_cancel_reclaim_latency(&self, elapsed_ns: u64) {
        self.cancelled_total.fetch_add(1, Ordering::Relaxed);
        let _ = self
            .max_cancel_reclaim_ns
            .fetch_max(elapsed_ns, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot_goodput(&self) -> DualGoodputSnapshot {
        let submitted = self.submitted_total.load(Ordering::Relaxed);
        let admitted = self.admitted_total.load(Ordering::Relaxed);
        let rejected_overload = self.rejected_overload_total.load(Ordering::Relaxed);
        let completed_within_slo = self.completed_within_slo_total.load(Ordering::Relaxed);
        let system_goodput_ratio = if submitted == 0 {
            1.0
        } else {
            (completed_within_slo as f64) / (submitted as f64)
        };
        let admitted_slo_ratio = if admitted == 0 {
            1.0
        } else {
            (completed_within_slo as f64) / (admitted as f64)
        };
        DualGoodputSnapshot {
            submitted,
            admitted,
            rejected_overload,
            completed_within_slo,
            system_goodput_ratio,
            admitted_slo_ratio,
        }
    }
}
