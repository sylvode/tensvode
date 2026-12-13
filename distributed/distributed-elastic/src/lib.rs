//! `tensvode-distributed-elastic` — Rank heartbeat lease detector, unanimously committed checkpoint
//! rollback selector, and fixed vs cross-topology reshard planner.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopologySignature {
    pub dp_size: usize,
    pub tp_size: usize,
    pub cp_size: usize,
}

impl TopologySignature {
    #[must_use]
    pub const fn world_size(self) -> usize {
        self.dp_size * self.tp_size * self.cp_size
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryStrategy {
    /// Identical `(dp, tp, cp)` topology: direct per-rank shard reload with zero resharding.
    FixedTopologyDirectReload { rollback_step: u64 },
    /// `dp_size` changed while `(tp_size, cp_size)` match: invoke `optimizer-state` ZeRO resharding.
    ElasticDpZeroReshard {
        rollback_step: u64,
        old_dp_size: usize,
        new_dp_size: usize,
    },
}

/// Tracks rank heartbeats (`last_seen_ms`) and per-rank durably committed checkpoint steps.
#[derive(Clone, Debug)]
pub struct ElasticFaultCoordinator {
    pub lease_timeout_ms: u64,
    last_heartbeat_ms: BTreeMap<usize, u64>,
    committed_ckpt_step: BTreeMap<usize, u64>,
}

impl ElasticFaultCoordinator {
    #[must_use]
    pub fn new(world_size: usize, lease_timeout_ms: u64, boot_ms: u64) -> Self {
        let mut hb = BTreeMap::new();
        let mut ck = BTreeMap::new();
        for r in 0..world_size {
            hb.insert(r, boot_ms);
            ck.insert(r, 0);
        }
        Self {
            lease_timeout_ms: lease_timeout_ms.max(1),
            last_heartbeat_ms: hb,
            committed_ckpt_step: ck,
        }
    }

    pub fn record_heartbeat(&mut self, rank: usize, now_ms: u64, latest_committed_step: u64) {
        self.last_heartbeat_ms.insert(rank, now_ms);
        self.committed_ckpt_step.insert(rank, latest_committed_step);
    }

    /// Returns all ranks whose heartbeat lease has expired relative to `now_ms`.
    #[must_use]
    pub fn expired_ranks(&self, now_ms: u64) -> Vec<usize> {
        self.last_heartbeat_ms
            .iter()
            .filter_map(|(&rank, &seen)| {
                if now_ms.saturating_sub(seen) > self.lease_timeout_ms {
                    Some(rank)
                } else {
                    None
                }
            })
            .collect()
    }

    /// Highest checkpoint step durably committed by ALL ranks before fault (`min_r committed_step[r]`),
    /// preventing partial/torn checkpoint recovery!
    #[must_use]
    pub fn highest_unanimous_checkpoint_step(&self) -> u64 {
        self.committed_ckpt_step
            .values()
            .copied()
            .min()
            .unwrap_or(0)
    }

    pub fn plan_recovery(
        &self,
        old_topo: TopologySignature,
        new_topo: TopologySignature,
    ) -> CoreResult<RecoveryStrategy> {
        if old_topo.world_size() == 0 || new_topo.world_size() == 0 {
            return Err(CoreError::Config("invalid zero-sized TopologySignature"));
        }
        let step = self.highest_unanimous_checkpoint_step();
        if old_topo == new_topo {
            return Ok(RecoveryStrategy::FixedTopologyDirectReload {
                rollback_step: step,
            });
        }
        if old_topo.tp_size == new_topo.tp_size && old_topo.cp_size == new_topo.cp_size {
            return Ok(RecoveryStrategy::ElasticDpZeroReshard {
                rollback_step: step,
                old_dp_size: old_topo.dp_size,
                new_dp_size: new_topo.dp_size,
            });
        }
        Err(CoreError::Unsupported(
            "online TP/CP tensor dimension resharding requires offline checkpoint conversion",
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn elastic_coordinator_detects_stale_rank_rolls_back_to_unanimous_step_and_plans_dp_reshard() {
        let mut coord = ElasticFaultCoordinator::new(4, 5_000, 1_000);
        coord.record_heartbeat(0, 4_000, 200);
        coord.record_heartbeat(1, 4_100, 200);
        coord.record_heartbeat(2, 4_200, 150); // Rank 2 only finished writing ckpt 150 before rank 3 died!
        // Rank 3 stuck at boot_ms = 1_000 (recorded ckpt 150 before crash)
        coord.record_heartbeat(3, 1_000, 150);

        assert_eq!(coord.expired_ranks(7_000), vec![3]);
        assert_eq!(coord.highest_unanimous_checkpoint_step(), 150);

        let old_t = TopologySignature {
            dp_size: 4,
            tp_size: 2,
            cp_size: 1,
        };
        let new_t = TopologySignature {
            dp_size: 3,
            tp_size: 2,
            cp_size: 1,
        };
        assert_eq!(
            coord.plan_recovery(old_t, new_t).unwrap(),
            RecoveryStrategy::ElasticDpZeroReshard {
                rollback_step: 150,
                old_dp_size: 4,
                new_dp_size: 3,
            }
        );
    }
}
