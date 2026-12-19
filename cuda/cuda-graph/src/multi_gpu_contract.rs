//! Multi-GPU 4-card verification contract (`U18`, `ranks.json`).
//!
//! Enforces strict separation between `TP4`, `EP4`, and `HybridTpEp` (EP4 can NEVER output TP4),
//! measures authoritative latency as the slowest rank (`max(elapsed_ms)`), and fails closed on
//! per-rank faults, interrupts, missing device reduce completions, or missing GPUs (`BLOCKED`).

use std::collections::BTreeSet;

/// Explicitly separated distributed execution topologies (`U18`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelismTopologyKind {
    SingleGpu,
    TensorParallel4,
    ExpertParallel4,
    HybridTpEp,
}

/// Per-rank execution & collective reduction receipt (`U18`).
#[derive(Clone, Debug, PartialEq)]
pub struct RankExecutionReceipt {
    pub rank: usize,
    pub device_ordinal: u16,
    pub elapsed_ms: Option<f64>,
    pub device_reduce_completed: bool,
    pub interrupted: bool,
    pub fault_reason: Option<String>,
}

/// Multi-GPU verification outcome (`U18`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiGpuVerificationVerdict {
    Verified,
    BlockedMissingDevices,
    FailedRankFault,
    FailedDesync,
    FailedTopologyMismatch,
}

/// Complete multi-GPU verification report (`U18`, `ranks.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiGpuContractReport {
    pub verdict: MultiGpuVerificationVerdict,
    pub declared_topology: ParallelismTopologyKind,
    pub actual_topology: ParallelismTopologyKind,
    pub expected_ranks: usize,
    pub observed_ranks: usize,
    pub slowest_rank_ms: Option<f64>,
    pub rank_receipts: Vec<RankExecutionReceipt>,
    pub detail: String,
}

/// Validates multi-GPU 4-card execution receipts strictly against declared topology & collective rules.
#[must_use]
pub fn verify_multi_gpu_contract(
    declared_topology: ParallelismTopologyKind,
    actual_topology: ParallelismTopologyKind,
    expected_ranks: usize,
    receipts: Vec<RankExecutionReceipt>,
) -> MultiGpuContractReport {
    // 1. Strict topology check: EP4 must NEVER report as TP4.
    if declared_topology != actual_topology {
        return MultiGpuContractReport {
            verdict: MultiGpuVerificationVerdict::FailedTopologyMismatch,
            declared_topology,
            actual_topology,
            expected_ranks,
            observed_ranks: receipts.len(),
            slowest_rank_ms: None,
            rank_receipts: receipts,
            detail: format!(
                "topology mismatch: declared {:?} but executed {:?}",
                declared_topology, actual_topology
            ),
        };
    }

    if expected_ranks == 0 || receipts.len() < expected_ranks {
        return MultiGpuContractReport {
            verdict: MultiGpuVerificationVerdict::BlockedMissingDevices,
            declared_topology,
            actual_topology,
            expected_ranks,
            observed_ranks: receipts.len(),
            slowest_rank_ms: None,
            rank_receipts: receipts,
            detail: "insufficient physical GPUs present for multi-GPU contract (BLOCKED)"
                .to_string(),
        };
    }

    let mut seen_ranks = BTreeSet::new();
    let mut seen_devs = BTreeSet::new();
    let mut slowest = 0.0_f64;

    for r in &receipts {
        if r.fault_reason.is_some() || r.interrupted {
            return MultiGpuContractReport {
                verdict: MultiGpuVerificationVerdict::FailedRankFault,
                declared_topology,
                actual_topology,
                expected_ranks,
                observed_ranks: receipts.len(),
                slowest_rank_ms: None,
                rank_receipts: receipts.clone(),
                detail: format!("rank {} faulted or interrupted", r.rank),
            };
        }
        if r.rank >= expected_ranks
            || !seen_ranks.insert(r.rank)
            || !seen_devs.insert(r.device_ordinal)
            || !r.device_reduce_completed
        {
            return MultiGpuContractReport {
                verdict: MultiGpuVerificationVerdict::FailedDesync,
                declared_topology,
                actual_topology,
                expected_ranks,
                observed_ranks: receipts.len(),
                slowest_rank_ms: None,
                rank_receipts: receipts.clone(),
                detail: format!(
                    "rank {} desync, duplicate device/rank, or missing device reduce completion",
                    r.rank
                ),
            };
        }
        let Some(ms) = r.elapsed_ms else {
            return MultiGpuContractReport {
                verdict: MultiGpuVerificationVerdict::FailedDesync,
                declared_topology,
                actual_topology,
                expected_ranks,
                observed_ranks: receipts.len(),
                slowest_rank_ms: None,
                rank_receipts: receipts.clone(),
                detail: format!("rank {} missing hardware elapsed_ms", r.rank),
            };
        };
        if !ms.is_finite() || ms < 0.0 {
            return MultiGpuContractReport {
                verdict: MultiGpuVerificationVerdict::FailedDesync,
                declared_topology,
                actual_topology,
                expected_ranks,
                observed_ranks: receipts.len(),
                slowest_rank_ms: None,
                rank_receipts: receipts.clone(),
                detail: format!("rank {} non-finite/negative elapsed_ms", r.rank),
            };
        }
        if ms > slowest {
            slowest = ms;
        }
    }

    MultiGpuContractReport {
        verdict: MultiGpuVerificationVerdict::Verified,
        declared_topology,
        actual_topology,
        expected_ranks,
        observed_ranks: receipts.len(),
        slowest_rank_ms: Some(slowest),
        rank_receipts: receipts,
        detail: "all ranks synchronized and verified on distinct GPUs".to_string(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn ok_rank(r: usize, ms: f64) -> RankExecutionReceipt {
        RankExecutionReceipt {
            rank: r,
            device_ordinal: r as u16,
            elapsed_ms: Some(ms),
            device_reduce_completed: true,
            interrupted: false,
            fault_reason: None,
        }
    }

    #[test]
    fn u18_enforces_slowest_rank_ep4_not_tp4_and_rejects_fault_desync_or_missing_gpus() {
        // 1. Valid 4-card TP4 -> slowest rank is authoritative.
        let tp4 = verify_multi_gpu_contract(
            ParallelismTopologyKind::TensorParallel4,
            ParallelismTopologyKind::TensorParallel4,
            4,
            vec![
                ok_rank(0, 2.1),
                ok_rank(1, 2.8),
                ok_rank(2, 2.3),
                ok_rank(3, 2.4),
            ],
        );
        assert_eq!(tp4.verdict, MultiGpuVerificationVerdict::Verified);
        assert_eq!(tp4.slowest_rank_ms, Some(2.8));

        // 2. EP4 declared as TP4 -> FailedTopologyMismatch!
        let ep_as_tp = verify_multi_gpu_contract(
            ParallelismTopologyKind::TensorParallel4,
            ParallelismTopologyKind::ExpertParallel4,
            4,
            vec![
                ok_rank(0, 2.0),
                ok_rank(1, 2.0),
                ok_rank(2, 2.0),
                ok_rank(3, 2.0),
            ],
        );
        assert_eq!(
            ep_as_tp.verdict,
            MultiGpuVerificationVerdict::FailedTopologyMismatch
        );
        assert!(ep_as_tp.slowest_rank_ms.is_none());

        // 3. Only 2 GPUs for 4-card contract -> BlockedMissingDevices.
        let missing = verify_multi_gpu_contract(
            ParallelismTopologyKind::ExpertParallel4,
            ParallelismTopologyKind::ExpertParallel4,
            4,
            vec![ok_rank(0, 2.0), ok_rank(1, 2.0)],
        );
        assert_eq!(
            missing.verdict,
            MultiGpuVerificationVerdict::BlockedMissingDevices
        );

        // 4. Rank 2 interrupted -> FailedRankFault.
        let mut ranks = vec![
            ok_rank(0, 2.0),
            ok_rank(1, 2.0),
            ok_rank(2, 2.0),
            ok_rank(3, 2.0),
        ];
        ranks[2].interrupted = true;
        let intr = verify_multi_gpu_contract(
            ParallelismTopologyKind::HybridTpEp,
            ParallelismTopologyKind::HybridTpEp,
            4,
            ranks,
        );
        assert_eq!(intr.verdict, MultiGpuVerificationVerdict::FailedRankFault);

        // 5. Missing device reduce -> FailedDesync.
        let mut desync_ranks = vec![
            ok_rank(0, 2.0),
            ok_rank(1, 2.0),
            ok_rank(2, 2.0),
            ok_rank(3, 2.0),
        ];
        desync_ranks[3].device_reduce_completed = false;
        let ds = verify_multi_gpu_contract(
            ParallelismTopologyKind::TensorParallel4,
            ParallelismTopologyKind::TensorParallel4,
            4,
            desync_ranks,
        );
        assert_eq!(ds.verdict, MultiGpuVerificationVerdict::FailedDesync);
    }
}
