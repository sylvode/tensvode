//! `tensvode-distributed-ddp` — Distributed Data Parallel gradient synchronization with mandatory
//! **Post-Reduction Global Finiteness Voting** (`3e38_f32 + 3e38_f32 -> +Inf` unanimously detected
//! across all ranks so zero rank divergence occurs).

use tensvode_core_error::CoreResult;
use tensvode_distributed_core::CollectiveCommunicator;

#[derive(Clone, Debug, PartialEq)]
pub struct DdpSyncResult {
    pub synced_grads: Vec<Vec<f32>>,
    /// Unanimous post-reduction finiteness decision across all ranks!
    pub global_all_finite: bool,
}

/// Synchronizes parameter gradient buffers via FP32 `AllReduce` sum AND runs unanimous
/// **post-reduction** finiteness voting via `all_reduce_min_u32`!
/// Note: If `already_globally_normalized` is true (e.g. loss already scaled by `1 / D_global`),
/// gradients are summed without dividing by `world_size`; otherwise averaged by `1 / world_size`.
pub fn ddp_allreduce_and_vote_finite(
    local_grads: &[Vec<f32>],
    already_globally_normalized: bool,
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<DdpSyncResult> {
    let mut synced = Vec::with_capacity(local_grads.len());
    let mut local_post_reduce_finite = true;
    let inv_w = if already_globally_normalized {
        1.0_f32
    } else {
        1.0_f32 / (comm.world_size().max(1) as f32)
    };

    for g in local_grads {
        let mut reduced = comm.all_reduce_sum_f32(g)?;
        if !already_globally_normalized && comm.world_size() > 1 {
            for val in &mut reduced {
                *val *= inv_w;
            }
        }
        // Inspect POST-REDUCTION finiteness, catching `3e38 + 3e38 = Inf`!
        if reduced.iter().any(|x| !x.is_finite()) {
            local_post_reduce_finite = false;
        }
        synced.push(reduced);
    }

    let vote_u32 = u32::from(local_post_reduce_finite);
    let unanimous = comm.all_reduce_min_u32(vote_u32)? == 1;

    Ok(DdpSyncResult {
        synced_grads: synced,
        global_all_finite: unanimous,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::thread;
    use tensvode_distributed_ccl::InProcessRankComm;

    #[test]
    fn two_ranks_with_finite_3e38_detect_post_reduction_inf_unanimously() {
        // Both ranks hold locally finite 3.0e38_f32; pre-AllReduce check would falsely say finite!
        // Post-AllReduce sum in FP32 overflows to +Inf, and both ranks vote global_all_finite == false!
        let comms = InProcessRankComm::create_world(2);
        let mut handles = Vec::new();
        for comm in comms {
            handles.push(thread::spawn(move || {
                let local = vec![vec![3.0e38_f32, 1.25_f32]];
                ddp_allreduce_and_vote_finite(&local, true, &comm).unwrap()
            }));
        }
        for h in handles {
            let res = h.join().unwrap();
            assert!(!res.global_all_finite);
            assert!(res.synced_grads[0][0].is_infinite());
        }
    }
}
