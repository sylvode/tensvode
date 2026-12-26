//! Unified-clock compute-vs-transfer interval union overlap accounting (`|U_compute ∩ U_transfer| / |U_transfer|`)
//! and [`StreamStepReceipt`] (`D12`, `§13.3.5`).

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_ir::StreamExecutionMode;

/// Half-open nanosecond interval `[start_ns, end_ns)` on a single monotonic host/device reference clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeIntervalNs {
    pub start_ns: u64,
    pub end_ns: u64,
}

impl TimeIntervalNs {
    pub fn new(start_ns: u64, end_ns: u64) -> CoreResult<Self> {
        if end_ns < start_ns {
            return Err(CoreError::InvalidLayout(
                "TimeIntervalNs end_ns cannot be < start_ns",
            ));
        }
        Ok(Self { start_ns, end_ns })
    }

    #[must_use]
    pub const fn duration_ns(self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
}

/// Merges arbitrary (potentially overlapping or unsorted) intervals into their disjoint sorted union.
pub fn merge_intervals_union(intervals: &[TimeIntervalNs]) -> CoreResult<Vec<TimeIntervalNs>> {
    let mut non_empty: Vec<TimeIntervalNs> = Vec::with_capacity(intervals.len());
    for iv in intervals {
        if iv.end_ns < iv.start_ns {
            return Err(CoreError::InvalidLayout(
                "TimeIntervalNs has inverted start_ns > end_ns",
            ));
        }
        if iv.end_ns > iv.start_ns {
            non_empty.push(*iv);
        }
    }
    if non_empty.is_empty() {
        return Ok(Vec::new());
    }
    non_empty.sort_unstable_by_key(|iv| (iv.start_ns, iv.end_ns));

    let mut merged = Vec::with_capacity(non_empty.len());
    let mut cur = non_empty[0];
    for next in non_empty.into_iter().skip(1) {
        if next.start_ns <= cur.end_ns {
            cur.end_ns = cur.end_ns.max(next.end_ns);
        } else {
            merged.push(cur);
            cur = next;
        }
    }
    merged.push(cur);
    Ok(merged)
}

/// Sums total duration across already-merged disjoint intervals using checked arithmetic.
pub fn disjoint_union_duration_ns(merged: &[TimeIntervalNs]) -> CoreResult<u64> {
    let mut total = 0_u64;
    for iv in merged {
        total = total
            .checked_add(iv.duration_ns())
            .ok_or(CoreError::ResourceExhausted(
                "interval union duration_ns overflowed u64",
            ))?;
    }
    Ok(total)
}

/// Computes `(|U_compute|, |U_transfer|, |U_compute ∩ U_transfer|, overlap_ratio)` per `§13.3.5`:
/// `overlap_ratio = |U_compute ∩ U_transfer| / |U_transfer|` (`0.0` when `|U_transfer| == 0`).
pub fn compute_interval_union_overlap(
    compute_intervals: &[TimeIntervalNs],
    transfer_intervals: &[TimeIntervalNs],
) -> CoreResult<(u64, u64, u64, f64)> {
    let u_comp = merge_intervals_union(compute_intervals)?;
    let u_xfer = merge_intervals_union(transfer_intervals)?;
    let comp_ns = disjoint_union_duration_ns(&u_comp)?;
    let xfer_ns = disjoint_union_duration_ns(&u_xfer)?;

    let mut inter_ns = 0_u64;
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < u_comp.len() && j < u_xfer.len() {
        let a = u_comp[i];
        let b = u_xfer[j];
        let lo = a.start_ns.max(b.start_ns);
        let hi = a.end_ns.min(b.end_ns);
        if hi > lo {
            inter_ns = inter_ns
                .checked_add(hi - lo)
                .ok_or(CoreError::ResourceExhausted(
                    "interval intersection duration_ns overflowed u64",
                ))?;
        }
        if a.end_ns < b.end_ns {
            i += 1;
        } else {
            j += 1;
        }
    }

    let ratio = if xfer_ns == 0 {
        0.0
    } else {
        (inter_ns as f64) / (xfer_ns as f64)
    };
    Ok((comp_ns, xfer_ns, inter_ns, ratio))
}

/// Machine-readable execution receipt emitted by `StreamStepExecutor` (`D12`, `§13.3.5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StreamStepReceipt {
    pub run_id: String,
    pub step: u64,
    pub mode: StreamExecutionMode,
    pub math_plan_digest: String,
    pub stream_plan_digest: String,
    pub param_version: u64,
    pub visits_executed: usize,
    pub forward_visits: usize,
    pub recompute_backward_visits: usize,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub loop_core_reuses: u64,
    pub cancelled_speculative_prefetches: u64,
    pub stale_callbacks_ignored: u64,
    pub compute_union_ns: u64,
    pub transfer_union_ns: u64,
    pub overlap_intersection_ns: u64,
    pub compute_transfer_overlap_ratio: f64,
    pub drained_tickets_on_exit: usize,
    pub replay_verified: bool,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn interval_union_overlap_deduplicates_overlapping_transfers_and_bounds_ratio() {
        // Two overlapping DMA transfers [0, 100] and [50, 150] have union [0, 150] (150 ns, NOT 200 ns!).
        // Compute runs [50, 200] -> intersection with transfer union is [50, 150] = 100 ns.
        // Overlap ratio MUST be 100 / 150 = 2/3!
        let comp = [TimeIntervalNs::new(50, 200).unwrap()];
        let xfer = [
            TimeIntervalNs::new(0, 100).unwrap(),
            TimeIntervalNs::new(50, 150).unwrap(),
        ];
        let (c_ns, x_ns, i_ns, ratio) = compute_interval_union_overlap(&comp, &xfer).unwrap();
        assert_eq!(c_ns, 150);
        assert_eq!(x_ns, 150);
        assert_eq!(i_ns, 100);
        assert!((ratio - (2.0 / 3.0)).abs() < 1e-12);
    }
}
