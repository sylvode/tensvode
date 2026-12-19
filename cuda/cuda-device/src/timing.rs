//! Hardware CUDA event timing & multi-rank clock aggregation (`U10`).
//!
//! Enforces strict anti-fake-green rules:
//! - Missing GPU (`SKIP`) is normalized to `BlockedNoGpu` (never scored or passed).
//! - Missing timing events, zero async completions, missing ranks, or unjoined multi-stream
//!   executions produce `BlockedMissingEvent` / `BlockedIncompleteRanks` with `slowest_rank_ms = None`.

use std::collections::BTreeSet;

/// Formal hardware timing verdict separating true GPU event measurements from blocked runs (`U10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaTimingStatus {
    Measured,
    BlockedNoGpu,
    BlockedMissingEvent,
    BlockedIncompleteRanks,
    Failed,
}

/// Raw per-rank hardware timing observation from CUDA timing events (`CU_EVENT_DEFAULT = 0`).
#[derive(Clone, Debug, PartialEq)]
pub struct CudaRankTimingRecord {
    pub rank: usize,
    pub device_ordinal: u16,
    pub gpu_elapsed_ms: Option<f64>,
    pub implementation_hit: String,
    pub fallback_triggered: bool,
    pub async_completions: u64,
    pub joined_streams: usize,
    pub multi_stream_joined: bool,
}

/// Aggregated multi-rank CUDA hardware clock report (`U10`, `cuda-clocks.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct CudaHardwareClockReport {
    pub status: CudaTimingStatus,
    pub expected_ranks: usize,
    pub ranks: Vec<CudaRankTimingRecord>,
    pub slowest_rank_ms: Option<f64>,
    pub mean_rank_ms: Option<f64>,
    pub any_fallback: bool,
    pub blocked_reason: Option<String>,
}

/// Normalizes a missing-GPU skip into an explicit `BlockedNoGpu` report (`U10`).
#[must_use]
pub fn blocked_no_gpu_report(
    expected_ranks: usize,
    reason: impl Into<String>,
) -> CudaHardwareClockReport {
    CudaHardwareClockReport {
        status: CudaTimingStatus::BlockedNoGpu,
        expected_ranks,
        ranks: Vec::new(),
        slowest_rank_ms: None,
        mean_rank_ms: None,
        any_fallback: false,
        blocked_reason: Some(reason.into()),
    }
}

/// Aggregates raw per-rank CUDA timing event observations into a validated hardware clock report.
#[must_use]
pub fn aggregate_cuda_clock_report(
    expected_ranks: usize,
    records: Vec<CudaRankTimingRecord>,
) -> CudaHardwareClockReport {
    if expected_ranks == 0 || records.is_empty() {
        return blocked_no_gpu_report(
            expected_ranks,
            "no CUDA GPU timing records captured (missing device SKIP converted to BLOCKED)",
        );
    }

    let mut seen_ranks = BTreeSet::new();
    let mut any_fallback = false;
    let mut sum_ms = 0.0_f64;
    let mut max_ms = 0.0_f64;

    for rec in &records {
        any_fallback |= rec.fallback_triggered;
        if rec.rank >= expected_ranks || !seen_ranks.insert(rec.rank) {
            return CudaHardwareClockReport {
                status: CudaTimingStatus::BlockedIncompleteRanks,
                expected_ranks,
                ranks: records,
                slowest_rank_ms: None,
                mean_rank_ms: None,
                any_fallback,
                blocked_reason: Some(
                    "duplicate or out-of-range rank in CUDA timing records".to_string(),
                ),
            };
        }
        let Some(ms) = rec.gpu_elapsed_ms else {
            return CudaHardwareClockReport {
                status: CudaTimingStatus::BlockedMissingEvent,
                expected_ranks,
                ranks: records,
                slowest_rank_ms: None,
                mean_rank_ms: None,
                any_fallback,
                blocked_reason: Some("rank missing GPU hardware event elapsed time".to_string()),
            };
        };
        if !ms.is_finite() || ms < 0.0 || rec.async_completions == 0 {
            return CudaHardwareClockReport {
                status: CudaTimingStatus::BlockedMissingEvent,
                expected_ranks,
                ranks: records,
                slowest_rank_ms: None,
                mean_rank_ms: None,
                any_fallback,
                blocked_reason: Some(
                    "non-finite/negative event timing or zero async completions".to_string(),
                ),
            };
        }
        if rec.joined_streams > 1 && !rec.multi_stream_joined {
            return CudaHardwareClockReport {
                status: CudaTimingStatus::BlockedMissingEvent,
                expected_ranks,
                ranks: records,
                slowest_rank_ms: None,
                mean_rank_ms: None,
                any_fallback,
                blocked_reason: Some(
                    "multi-stream GPU workload lacked cross-stream event join before stop event"
                        .to_string(),
                ),
            };
        }
        sum_ms += ms;
        if ms > max_ms {
            max_ms = ms;
        }
    }

    if seen_ranks.len() != expected_ranks {
        return CudaHardwareClockReport {
            status: CudaTimingStatus::BlockedIncompleteRanks,
            expected_ranks,
            ranks: records,
            slowest_rank_ms: None,
            mean_rank_ms: None,
            any_fallback,
            blocked_reason: Some(format!(
                "incomplete rank coverage: observed {} of {} expected ranks",
                seen_ranks.len(),
                expected_ranks
            )),
        };
    }

    let mean_ms = sum_ms / (expected_ranks as f64);
    CudaHardwareClockReport {
        status: CudaTimingStatus::Measured,
        expected_ranks,
        ranks: records,
        slowest_rank_ms: Some(max_ms),
        mean_rank_ms: Some(mean_ms),
        any_fallback,
        blocked_reason: None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk(
        rank: usize,
        ms: Option<f64>,
        completions: u64,
        streams: usize,
        joined: bool,
    ) -> CudaRankTimingRecord {
        CudaRankTimingRecord {
            rank,
            device_ordinal: rank as u16,
            gpu_elapsed_ms: ms,
            implementation_hit: "cublaslt_fp8".to_string(),
            fallback_triggered: false,
            async_completions: completions,
            joined_streams: streams,
            multi_stream_joined: joined,
        }
    }

    #[test]
    fn u10_aggregates_slowest_rank_and_blocks_missing_events_ranks_unjoined_or_nogpu() {
        // 1. Valid 4-rank multi-stream joined measurement -> slowest rank reported.
        let rep = aggregate_cuda_clock_report(
            4,
            vec![
                mk(0, Some(1.2), 1, 2, true),
                mk(1, Some(1.5), 1, 2, true),
                mk(2, Some(1.9), 1, 2, true),
                mk(3, Some(1.4), 1, 2, true),
            ],
        );
        assert_eq!(rep.status, CudaTimingStatus::Measured);
        assert_eq!(rep.slowest_rank_ms, Some(1.9));

        // 2. Missing event on any rank -> BlockedMissingEvent (never scored).
        let miss = aggregate_cuda_clock_report(
            2,
            vec![mk(0, Some(1.0), 1, 1, true), mk(1, None, 1, 1, true)],
        );
        assert_eq!(miss.status, CudaTimingStatus::BlockedMissingEvent);
        assert!(miss.slowest_rank_ms.is_none());

        // 3. Missing rank (3 of 4) -> BlockedIncompleteRanks.
        let short = aggregate_cuda_clock_report(
            4,
            vec![
                mk(0, Some(1.0), 1, 1, true),
                mk(1, Some(1.1), 1, 1, true),
                mk(2, Some(1.2), 1, 1, true),
            ],
        );
        assert_eq!(short.status, CudaTimingStatus::BlockedIncompleteRanks);
        assert!(short.slowest_rank_ms.is_none());

        // 4. Multi-stream without join -> BlockedMissingEvent.
        let unjoined = aggregate_cuda_clock_report(1, vec![mk(0, Some(0.8), 1, 2, false)]);
        assert_eq!(unjoined.status, CudaTimingStatus::BlockedMissingEvent);

        // 5. Missing GPU SKIP -> BlockedNoGpu.
        let nogpu = aggregate_cuda_clock_report(1, vec![]);
        assert_eq!(nogpu.status, CudaTimingStatus::BlockedNoGpu);
    }
}
