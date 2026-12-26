//! `tensvode-distributed-ddp` — Distributed Data Parallel & homogeneous multi-GPU bucket
//! synchronization (`D19`, `§6.2`, `§8.2`, `V02`, `V09`):
//! - Mandatory **Post-Reduction Global Finiteness Voting** (`3e38_f32 + 3e38_f32 -> +Inf`
//!   unanimously detected across all ranks so zero rank divergence occurs).
//! - Per-task global denominator `AllReduce(SUM)` (`N_j = sum_{r,b,i} m_{j,rbi} w_{j,rbi}`).
//! - Replicated small-adapter `AllReduce(SUM)` (NO `/ world_size` division after SUM).
//! - Sharded large-bucket `ReduceScatter(SUM)` with deterministic owner assignment, zero-bucket
//!   emission for empty ranks, tail-padding exclusion from L2 norm (`V09`), and `AllGather`
//!   re-materialization.
//! - Bounded collective timeout & peer-disconnect group destruction guard (`D19`).

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{DeviceId, ParamId};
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
    let mut global_all_finite = true;
    let inv_w = if already_globally_normalized {
        1.0_f32
    } else {
        1.0_f32 / (comm.world_size().max(1) as f32)
    };

    if local_grads.is_empty() {
        let _ = comm.all_reduce_sum_f64(&[0.0])?;
        let unanimous = comm.all_reduce_min_u32(1)? == 1;
        return Ok(DdpSyncResult {
            synced_grads: Vec::new(),
            global_all_finite: unanimous,
        });
    }

    for g in local_grads {
        let mut reduced = comm.all_reduce_sum_f32(g)?;
        if !already_globally_normalized && comm.world_size() > 1 {
            for val in &mut reduced {
                *val *= inv_w;
            }
        }
        // Inspect POST-REDUCTION finiteness, catching `3e38 + 3e38 = Inf`, and alternate f32 -> u32!
        let finite_here = reduced.iter().all(|x| x.is_finite());
        let unanimous_here = comm.all_reduce_min_u32(u32::from(finite_here))? == 1;
        if !unanimous_here {
            global_all_finite = false;
        }
        synced.push(reduced);
    }

    Ok(DdpSyncResult {
        synced_grads: synced,
        global_all_finite,
    })
}

/// Result of per-task global valid-weight denominator reduction (`§6.2`, `V02`).
#[derive(Clone, Debug, PartialEq)]
pub struct PerTaskDenominatorSync {
    pub global_denoms: Vec<f64>,
    pub all_tasks_empty: bool,
}

/// Reduces per-task valid-weight sums `N_j = sum_{r,b,i} m_{j,rbi} w_{j,rbi}` across all ranks
/// ONCE via `AllReduce(SUM)` in `f64` (`§6.2`, `V02`).
pub fn reduce_per_task_denominators_sum(
    local_task_denoms: &[f64],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<PerTaskDenominatorSync> {
    if local_task_denoms.is_empty() {
        return Err(CoreError::Config(
            "reduce_per_task_denominators_sum requires at least one task slot",
        ));
    }
    let local_valid = local_task_denoms.iter().all(|&d| d.is_finite() && d >= 0.0);
    let sanitized: Vec<f64> = if local_valid {
        local_task_denoms.to_vec()
    } else {
        vec![0.0_f64; local_task_denoms.len()]
    };

    // Strict `{f64} -> {u32}` collective pair prevents back-to-back single-buffer overwrite races.
    let global_denoms = comm.all_reduce_sum_f64(&sanitized)?;
    let post_valid = local_valid && global_denoms.iter().all(|&d| d.is_finite() && d >= 0.0);
    if comm.all_reduce_min_u32(u32::from(post_valid))? != 1 {
        return Err(CoreError::NumericalFault(
            "negative or non-finite task denominator rejected unanimously across ranks",
        ));
    }

    let all_tasks_empty = global_denoms.iter().all(|&d| d == 0.0);
    Ok(PerTaskDenominatorSync {
        global_denoms,
        all_tasks_empty,
    })
}

/// Replicated small-adapter bucket descriptor (`D19`, `§8.2`).
#[derive(Clone, Debug, PartialEq)]
pub struct ReplicatedAdapterBucketInput {
    pub bucket_ordinal: usize,
    pub param_id: ParamId,
    pub expected_len: usize,
    /// `None` when this rank had zero hits / empty microbatch; emits an exact-length zero vector.
    pub local_grad: Option<Vec<f32>>,
}

/// Output of `allreduce_small_adapter_bucket_sum` (`D19`, `V09`).
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterBucketSyncResult {
    pub summed_buckets: Vec<(ParamId, Vec<f32>)>,
    pub global_all_finite: bool,
}

impl AdapterBucketSyncResult {
    /// Fails closed if any rank observed a non-finite post-sum element (`V09`).
    pub fn into_verified_buckets(self) -> CoreResult<Vec<(ParamId, Vec<f32>)>> {
        if !self.global_all_finite {
            return Err(CoreError::NumericalFault(
                "unanimous post-AllReduce adapter bucket finiteness vote failed",
            ));
        }
        Ok(self.summed_buckets)
    }
}

/// Sums replicated small-adapter gradient buckets across ranks via `AllReduce(SUM)` **WITHOUT**
/// dividing by `world_size` (`§6.2`, `§8.2`), emitting zero buckets in matching ordinal sequence
/// for empty ranks and voting unanimously on post-sum finiteness (`V09`).
pub fn allreduce_small_adapter_bucket_sum(
    buckets: &[ReplicatedAdapterBucketInput],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<AdapterBucketSyncResult> {
    let mut layout_ok = true;
    for (idx, b) in buckets.iter().enumerate() {
        if b.bucket_ordinal != idx || b.expected_len == 0 {
            layout_ok = false;
            break;
        }
        if let Some(ref g) = b.local_grad
            && g.len() != b.expected_len
        {
            layout_ok = false;
            break;
        }
    }
    let _ = comm.all_reduce_sum_f64(&[buckets.len() as f64])?;
    if comm.all_reduce_min_u32(u32::from(layout_ok))? != 1 {
        return Err(CoreError::InvalidLayout(
            "adapter bucket ordinal or length mismatch across ranks",
        ));
    }

    let mut summed = Vec::with_capacity(buckets.len());
    let mut global_all_finite = true;
    for b in buckets {
        let local_buf: Vec<f32> = match &b.local_grad {
            Some(g) => g.clone(),
            None => vec![0.0_f32; b.expected_len],
        };
        let reduced = comm.all_reduce_sum_f32(&local_buf)?;
        let finite_here = reduced.iter().all(|v| v.is_finite());
        let vote_here = comm.all_reduce_min_u32(u32::from(finite_here))? == 1;
        if !vote_here {
            global_all_finite = false;
        }
        summed.push((b.param_id, reduced));
    }

    Ok(AdapterBucketSyncResult {
        summed_buckets: summed,
        global_all_finite,
    })
}

/// Sharded large-parameter bucket input for `ReduceScatter(SUM)` (`D19`, `§8.2`, `V09`).
#[derive(Clone, Debug, PartialEq)]
pub struct ShardedParamBucketInput {
    pub bucket_ordinal: usize,
    pub param_id: ParamId,
    pub true_param_len: usize,
    /// Full parameter gradient buffer (`len == true_param_len` or `len == padded_total_len`),
    /// or `None` for an empty rank (which emits an all-zero buffer in matching ordinal order).
    pub local_full_grad: Option<Vec<f32>>,
}

/// Owned shard output produced on each rank by [`reduce_scatter_sharded_bucket_sum`].
#[derive(Clone, Debug, PartialEq)]
pub struct OwnedParamShardGrad {
    pub bucket_ordinal: usize,
    pub param_id: ParamId,
    pub owner_rank: usize,
    pub true_param_len: usize,
    pub shard_chunk_len: usize,
    pub global_elem_start: usize,
    /// Number of genuine parameter elements in `owner_shard` (`0..=shard_chunk_len`);
    /// elements at `owner_valid_len..shard_chunk_len` are shard tail padding (`V09`)!
    pub owner_valid_len: usize,
    pub tail_padding_len: usize,
    /// Scattered FP32 sum of length `shard_chunk_len` with tail padding explicitly zeroed.
    pub owner_shard: Vec<f32>,
    /// Local owner squared L2 norm computed strictly over `0..owner_valid_len` (tail excluded!).
    pub owner_sq_norm_f64: f64,
}

/// Aggregate result of [`reduce_scatter_sharded_bucket_sum`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShardedBucketSyncResult {
    pub owned_shards: Vec<OwnedParamShardGrad>,
    pub global_all_finite: bool,
    /// Global squared L2 norm across all owned valid elements (excluding all shard tail padding!).
    pub global_sq_norm_f64: f64,
}

impl ShardedBucketSyncResult {
    pub fn into_verified_shards(self) -> CoreResult<(Vec<OwnedParamShardGrad>, f64)> {
        if !self.global_all_finite || !self.global_sq_norm_f64.is_finite() {
            return Err(CoreError::NumericalFault(
                "unanimous post-ReduceScatter sharded bucket finiteness vote failed",
            ));
        }
        Ok((self.owned_shards, self.global_sq_norm_f64))
    }
}

/// Computes squared L2 norm over a sharded slice while strictly excluding tail padding elements
/// beyond `owner_valid_len` (`V09`).
pub fn sharded_grad_sq_norm_excluding_tail(
    owner_shard: &[f32],
    owner_valid_len: usize,
) -> CoreResult<f64> {
    if owner_valid_len > owner_shard.len() {
        return Err(CoreError::InvalidLayout(
            "owner_valid_len exceeds owner_shard buffer length",
        ));
    }
    let mut sq = 0.0_f64;
    for &g in &owner_shard[..owner_valid_len] {
        if !g.is_finite() {
            return Ok(f64::INFINITY);
        }
        let g64 = f64::from(g);
        sq += g64 * g64;
    }
    Ok(sq)
}

/// Runs `ReduceScatter(SUM)` over sharded parameter buckets (`D19`, `§8.2`, `V09`):
/// - Deterministic shard geometry: `shard_chunk_len = true_param_len.div_ceil(world_size)`,
///   assigning slice `[rank * shard_chunk_len .. (rank + 1) * shard_chunk_len]` to `owner_rank = rank`.
/// - Empty ranks (`local_full_grad: None`) emit zero buffers in exact `bucket_ordinal` sequence.
/// - Any tail padding elements at indices `>= true_param_len` are zeroed before reduction and
///   excluded from both local and global squared L2 norms (`V09`).
/// - Unanimous `all_reduce_min_u32` vote guarantees that if cross-rank summation overflows
///   `f32::MAX` on ANY rank's owned shard, **ALL ranks unanimously reject** (`V09`).
pub fn reduce_scatter_sharded_bucket_sum(
    buckets: &[ShardedParamBucketInput],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<ShardedBucketSyncResult> {
    let world_size = comm.world_size();
    let rank = comm.rank();
    if world_size == 0 || rank >= world_size {
        return Err(CoreError::Config(
            "invalid communicator rank/world_size in reduce_scatter_sharded_bucket_sum",
        ));
    }

    let mut layout_ok = true;
    for (idx, b) in buckets.iter().enumerate() {
        if b.bucket_ordinal != idx || b.true_param_len == 0 {
            layout_ok = false;
            break;
        }
        let chunk = b.true_param_len.div_ceil(world_size);
        let Some(padded_total) = chunk.checked_mul(world_size) else {
            layout_ok = false;
            break;
        };
        if let Some(ref g) = b.local_full_grad
            && g.len() != b.true_param_len
            && g.len() != padded_total
        {
            layout_ok = false;
            break;
        }
    }
    let _ = comm.all_reduce_sum_f64(&[buckets.len() as f64])?;
    if comm.all_reduce_min_u32(u32::from(layout_ok))? != 1 {
        return Err(CoreError::InvalidLayout(
            "sharded bucket ordinal or length mismatch across ranks",
        ));
    }

    let mut owned_shards = Vec::with_capacity(buckets.len());
    let mut global_all_finite = true;
    let mut local_total_sq_norm = 0.0_f64;

    for b in buckets {
        let shard_chunk_len = b.true_param_len.div_ceil(world_size);
        let padded_total = shard_chunk_len
            .checked_mul(world_size)
            .ok_or(CoreError::InvalidLayout("sharded padded_total overflow"))?;
        let mut padded_input = vec![0.0_f32; padded_total];
        if let Some(ref g) = b.local_full_grad {
            padded_input[..b.true_param_len].copy_from_slice(&g[..b.true_param_len]);
        }

        let mut scattered = comm.reduce_scatter_sum_f32(&padded_input)?;
        if scattered.len() != shard_chunk_len {
            return Err(CoreError::InvalidLayout(
                "reduce_scatter_sum_f32 returned unexpected shard length",
            ));
        }

        let global_elem_start = rank
            .checked_mul(shard_chunk_len)
            .ok_or(CoreError::InvalidLayout("global_elem_start overflow"))?;
        let global_elem_end = global_elem_start
            .checked_add(shard_chunk_len)
            .ok_or(CoreError::InvalidLayout("global_elem_end overflow"))?
            .min(b.true_param_len);
        let owner_valid_len = global_elem_end.saturating_sub(global_elem_start);
        let tail_padding_len = shard_chunk_len - owner_valid_len;

        // Zero tail padding unconditionally so padding never leaks into norms or updates (`V09`).
        for pad in &mut scattered[owner_valid_len..] {
            *pad = 0.0_f32;
        }

        let local_shard_finite = scattered[..owner_valid_len].iter().all(|v| v.is_finite());
        let sq = if local_shard_finite {
            sharded_grad_sq_norm_excluding_tail(&scattered, owner_valid_len)?
        } else {
            f64::INFINITY
        };
        let shard_ok = local_shard_finite && sq.is_finite();
        let unanimous_shard_ok = comm.all_reduce_min_u32(u32::from(shard_ok))? == 1;
        if !unanimous_shard_ok {
            global_all_finite = false;
        } else {
            local_total_sq_norm += sq;
        }

        owned_shards.push(OwnedParamShardGrad {
            bucket_ordinal: b.bucket_ordinal,
            param_id: b.param_id,
            owner_rank: rank,
            true_param_len: b.true_param_len,
            shard_chunk_len,
            global_elem_start,
            owner_valid_len,
            tail_padding_len,
            owner_shard: scattered,
            owner_sq_norm_f64: if shard_ok { sq } else { f64::INFINITY },
        });
    }

    let sq_to_reduce = if global_all_finite {
        local_total_sq_norm
    } else {
        0.0
    };
    let reduced_sq = comm.all_reduce_sum_f64(&[sq_to_reduce])?[0];
    let norm_ok = global_all_finite && reduced_sq.is_finite();
    let final_unanimous = comm.all_reduce_min_u32(u32::from(norm_ok))? == 1;
    let global_sq_norm_f64 = if final_unanimous {
        reduced_sq
    } else {
        f64::INFINITY
    };

    Ok(ShardedBucketSyncResult {
        owned_shards,
        global_all_finite: final_unanimous,
        global_sq_norm_f64,
    })
}

/// Re-materializes full updated weights `[0..true_param_len)` across all ranks from each owner's
/// updated shard via `AllGather` (`§8.2` step 2, `D19`).
pub fn all_gather_updated_shards(
    local_owner_shard: &[f32],
    true_param_len: usize,
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<Vec<f32>> {
    let world_size = comm.world_size();
    if world_size == 0 || true_param_len == 0 {
        return Err(CoreError::Config(
            "invalid world_size or true_param_len in all_gather_updated_shards",
        ));
    }
    let expected_chunk = true_param_len.div_ceil(world_size);
    let ok = local_owner_shard.len() == expected_chunk
        && local_owner_shard.iter().all(|v| v.is_finite());
    let _ = comm.all_reduce_sum_f64(&[true_param_len as f64])?;
    if comm.all_reduce_min_u32(u32::from(ok))? != 1 {
        return Err(CoreError::NumericalFault(
            "invalid or non-finite owner shard rejected before AllGather",
        ));
    }
    let mut gathered = comm.all_gather_f32(local_owner_shard)?;
    let gather_ok = gathered.len() >= true_param_len
        && gathered[..true_param_len].iter().all(|v| v.is_finite());
    if comm.all_reduce_min_u32(u32::from(gather_ok))? != 1 {
        return Err(CoreError::InvalidLayout(
            "all_gather_f32 returned invalid or non-finite elements",
        ));
    }
    gathered.truncate(true_param_len);
    Ok(gathered)
}

/// Deterministic `PadMasked` sample partitioner across `world_size` ranks (`§7.1` row 5, `V09`):
/// assigns each sample in `0..total_samples` to **exactly one** `(rank, slot)` and pads ragged
/// trailing rank slots with `None` so no tail samples are dropped and every rank executes the
/// exact same microbatch/collective count.
pub fn pad_masked_rank_sample_partition(
    total_samples: usize,
    world_size: usize,
    rank: usize,
) -> CoreResult<Vec<Option<usize>>> {
    if world_size == 0 || rank >= world_size {
        return Err(CoreError::Config(
            "invalid world_size or rank in pad_masked_rank_sample_partition",
        ));
    }
    if total_samples == 0 {
        return Ok(Vec::new());
    }
    let slots_per_rank = total_samples.div_ceil(world_size);
    let mut out = Vec::with_capacity(slots_per_rank);
    for slot in 0..slots_per_rank {
        let global_idx = slot
            .checked_mul(world_size)
            .and_then(|v| v.checked_add(rank))
            .ok_or(CoreError::InvalidLayout("sample partition index overflow"))?;
        if global_idx < total_samples {
            out.push(Some(global_idx));
        } else {
            out.push(None);
        }
    }
    Ok(out)
}

/// Homogeneous multi-GPU collective health & timeout guard (`D19`, `§8.2` step 5).
///
/// Once a timeout or peer disconnect occurs, `group_destroyed` is latched permanently so
/// surviving ranks CANNOT advance solo; recovery must re-initialize from the last durable
/// checkpoint root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollectiveGroupGuard {
    pub timeout_ms: u64,
    pub device: DeviceId,
    group_destroyed: bool,
    abort_reason: Option<&'static str>,
}

impl CollectiveGroupGuard {
    pub fn new(timeout_ms: u64, device: DeviceId) -> CoreResult<Self> {
        if timeout_ms == 0 {
            return Err(CoreError::Config(
                "CollectiveGroupGuard timeout_ms must be > 0",
            ));
        }
        Ok(Self {
            timeout_ms,
            device,
            group_destroyed: false,
            abort_reason: None,
        })
    }

    #[must_use]
    pub const fn is_destroyed(&self) -> bool {
        self.group_destroyed
    }

    #[must_use]
    pub const fn abort_reason(&self) -> Option<&'static str> {
        self.abort_reason
    }

    /// Synchronizes step health across ranks with bounded timeout & disconnect abort (`D19`).
    pub fn check_step_barrier(
        &mut self,
        local_elapsed_ms: u64,
        peer_disconnected: bool,
        comm: &dyn CollectiveCommunicator,
    ) -> CoreResult<()> {
        if self.group_destroyed {
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "collective group already destroyed; solo rank advance forbidden",
            });
        }
        if peer_disconnected {
            self.group_destroyed = true;
            self.abort_reason = Some("peer_rank_disconnected");
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "peer rank disconnected; collective group destroyed",
            });
        }
        let local_within_timeout = local_elapsed_ms <= self.timeout_ms;
        // Strict `{f64} -> {u32}` pair avoids single-buffer back-to-back barrier races.
        if comm.all_reduce_sum_f64(&[local_elapsed_ms as f64]).is_err() {
            self.group_destroyed = true;
            self.abort_reason = Some("collective_transport_error");
            return Err(CoreError::DeviceFault {
                device: self.device,
                reason: "collective transport error; collective group destroyed",
            });
        }
        let vote = match comm.all_reduce_min_u32(u32::from(local_within_timeout)) {
            Ok(v) => v,
            Err(_) => {
                self.group_destroyed = true;
                self.abort_reason = Some("collective_transport_error");
                return Err(CoreError::DeviceFault {
                    device: self.device,
                    reason: "collective transport error; collective group destroyed",
                });
            }
        };
        if vote != 1 {
            self.group_destroyed = true;
            self.abort_reason = Some("collective_timeout_exceeded");
            return Err(CoreError::Cancelled(
                "collective step exceeded timeout_ms; collective group destroyed across all ranks",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct GenBarrierState {
    f32_vecs: BTreeMap<(u64, usize), Vec<f32>>,
    f64_vecs: BTreeMap<(u64, usize), Vec<f64>>,
    u32_vals: BTreeMap<(u64, usize), u32>,
    generation: u64,
    arrived: usize,
}

/// Generation-indexed in-memory barrier communicator for deterministic multi-GPU simulation (`D19`).
#[derive(Clone, Debug)]
pub struct InMemoryBarrierComm {
    rank: usize,
    world_size: usize,
    shared: Arc<(Mutex<GenBarrierState>, Condvar)>,
}

impl InMemoryBarrierComm {
    #[must_use]
    pub fn create_world(world_size: usize) -> Vec<Self> {
        let w = world_size.max(1);
        let shared = Arc::new((Mutex::new(GenBarrierState::default()), Condvar::new()));
        (0..w)
            .map(|r| Self {
                rank: r,
                world_size: w,
                shared: Arc::clone(&shared),
            })
            .collect()
    }

    fn sync_gen<F, R>(
        &self,
        mut insert_fn: F,
        extract_fn: impl FnOnce(&GenBarrierState, u64) -> CoreResult<R>,
    ) -> CoreResult<R>
    where
        F: FnMut(&mut GenBarrierState, u64),
    {
        let (mu, cv) = &*self.shared;
        let mut st = mu
            .lock()
            .map_err(|_| CoreError::HandlePoisoned("InMemoryBarrierComm mutex poisoned"))?;
        let g = st.generation;
        insert_fn(&mut st, g);
        st.arrived += 1;
        if st.arrived == self.world_size {
            st.arrived = 0;
            st.generation += 1;
            cv.notify_all();
        } else {
            while st.generation == g {
                st = cv.wait(st).map_err(|_| {
                    CoreError::HandlePoisoned("InMemoryBarrierComm condvar poisoned")
                })?;
            }
        }
        extract_fn(&st, g)
    }
}

impl CollectiveCommunicator for InMemoryBarrierComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn all_reduce_sum_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let gathered = self.all_gather_f32(local)?;
        let n = local.len();
        let mut out = vec![0.0_f32; n];
        for r in 0..self.world_size {
            for (d, &v) in out.iter_mut().zip(&gathered[r * n..(r + 1) * n]) {
                *d += v;
            }
        }
        Ok(out)
    }

    fn all_reduce_sum_f64(&self, local: &[f64]) -> CoreResult<Vec<f64>> {
        let (r, w) = (self.rank, self.world_size);
        self.sync_gen(
            |st, g| {
                st.f64_vecs.insert((g, r), local.to_vec());
            },
            |st, g| {
                let mut out = vec![0.0_f64; local.len()];
                for idx in 0..w {
                    let v = st
                        .f64_vecs
                        .get(&(g, idx))
                        .ok_or(CoreError::InvalidLayout("missing f64 rank slot"))?;
                    if v.len() != local.len() {
                        return Err(CoreError::InvalidLayout("f64 rank length mismatch"));
                    }
                    for (d, &x) in out.iter_mut().zip(v.iter()) {
                        *d += x;
                    }
                }
                Ok(out)
            },
        )
    }

    fn all_reduce_min_u32(&self, local: u32) -> CoreResult<u32> {
        let (r, w) = (self.rank, self.world_size);
        self.sync_gen(
            |st, g| {
                st.u32_vals.insert((g, r), local);
            },
            |st, g| {
                let mut acc = u32::MAX;
                for idx in 0..w {
                    let v = st
                        .u32_vals
                        .get(&(g, idx))
                        .copied()
                        .ok_or(CoreError::InvalidLayout("missing u32 rank slot"))?;
                    acc = acc.min(v);
                }
                Ok(acc)
            },
        )
    }

    fn all_gather_f32(&self, local: &[f32]) -> CoreResult<Vec<f32>> {
        let (r, w) = (self.rank, self.world_size);
        self.sync_gen(
            |st, g| {
                st.f32_vecs.insert((g, r), local.to_vec());
            },
            |st, g| {
                let mut out = Vec::with_capacity(w * local.len());
                for idx in 0..w {
                    let v = st
                        .f32_vecs
                        .get(&(g, idx))
                        .ok_or(CoreError::InvalidLayout("missing f32 rank slot"))?;
                    if v.len() != local.len() {
                        return Err(CoreError::InvalidLayout("f32 rank length mismatch"));
                    }
                    out.extend_from_slice(v);
                }
                Ok(out)
            },
        )
    }

    fn reduce_scatter_sum_f32(&self, full: &[f32]) -> CoreResult<Vec<f32>> {
        if full.len() % self.world_size != 0 {
            return Err(CoreError::InvalidLayout(
                "reduce_scatter_sum_f32 length not divisible by world_size",
            ));
        }
        let summed = self.all_reduce_sum_f32(full)?;
        let chunk = full.len() / self.world_size;
        Ok(summed[self.rank * chunk..(self.rank + 1) * chunk].to_vec())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::thread;
    use tensvode_distributed_ccl::InProcessRankComm;

    #[test]
    fn two_ranks_with_finite_3e38_detect_post_reduction_inf_unanimously() {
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

    #[test]
    fn v09_pad_masked_5_samples_on_2_ranks_and_len5_sharded_norm_excludes_tail_padding() {
        let r0_samples = pad_masked_rank_sample_partition(5, 2, 0).unwrap();
        let r1_samples = pad_masked_rank_sample_partition(5, 2, 1).unwrap();
        assert_eq!(r0_samples.len(), r1_samples.len());
        assert_eq!(r0_samples.len(), 3);
        let all_valid: Vec<usize> = r0_samples
            .iter()
            .chain(r1_samples.iter())
            .filter_map(|&x| x)
            .collect();
        assert_eq!(all_valid.len(), 5);
        let unique: BTreeSet<usize> = all_valid.into_iter().collect();
        assert_eq!(unique, BTreeSet::from([0, 1, 2, 3, 4]));

        let comms = InProcessRankComm::create_world(2);
        let mut handles = Vec::new();
        for (r, comm) in comms.into_iter().enumerate() {
            handles.push(thread::spawn(move || {
                let local_full = if r == 0 {
                    Some(vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 9_999.0])
                } else {
                    None
                };
                let input = vec![ShardedParamBucketInput {
                    bucket_ordinal: 0,
                    param_id: ParamId(7),
                    true_param_len: 5,
                    local_full_grad: local_full,
                }];
                let res = reduce_scatter_sharded_bucket_sum(&input, &comm).unwrap();
                let (shards, global_sq) = res.into_verified_shards().unwrap();
                let full_regathered =
                    all_gather_updated_shards(&shards[0].owner_shard, 5, &comm).unwrap();
                (shards, global_sq, full_regathered)
            }));
        }
        let (s0, gsq0, full0) = handles.remove(0).join().unwrap();
        let (s1, gsq1, full1) = handles.remove(0).join().unwrap();

        assert_eq!(s0[0].owner_valid_len, 3);
        assert_eq!(s0[0].tail_padding_len, 0);
        assert!((s0[0].owner_sq_norm_f64 - 14.0).abs() < 1e-12);

        assert_eq!(s1[0].owner_valid_len, 2);
        assert_eq!(s1[0].tail_padding_len, 1);
        assert_eq!(s1[0].owner_shard[2], 0.0_f32);
        assert!((s1[0].owner_sq_norm_f64 - 41.0).abs() < 1e-12);

        assert!((gsq0 - 55.0).abs() < 1e-12);
        assert!((gsq1 - 55.0).abs() < 1e-12);
        assert_eq!(full0, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(full1, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn v09_sharded_and_adapter_cross_rank_sum_overflow_unanimously_rejected_and_d19_timeout_locks_group()
     {
        let comms = InProcessRankComm::create_world(2);
        let mut handles = Vec::new();
        for comm in comms {
            handles.push(thread::spawn(move || {
                let input = vec![ShardedParamBucketInput {
                    bucket_ordinal: 0,
                    param_id: ParamId(11),
                    true_param_len: 5,
                    local_full_grad: Some(vec![1.0_f32, 1.0, 1.0, 2.5e38_f32, 1.0]),
                }];
                let sync = reduce_scatter_sharded_bucket_sum(&input, &comm).unwrap();
                assert!(!sync.global_all_finite);
                assert!(sync.into_verified_shards().is_err());

                let ad_in = vec![ReplicatedAdapterBucketInput {
                    bucket_ordinal: 0,
                    param_id: ParamId(12),
                    expected_len: 2,
                    local_grad: Some(vec![2.5e38_f32, 1.5_f32]),
                }];
                let ad_sync = allreduce_small_adapter_bucket_sum(&ad_in, &comm).unwrap();
                assert!(!ad_sync.global_all_finite);
                assert!(ad_sync.into_verified_buckets().is_err());
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let comms2 = InProcessRankComm::create_world(2);
        let mut h2 = Vec::new();
        for (r, comm) in comms2.into_iter().enumerate() {
            h2.push(thread::spawn(move || {
                let mut guard = CollectiveGroupGuard::new(1_000, DeviceId(r as u16)).unwrap();
                guard.check_step_barrier(250, false, &comm).unwrap();
                let elapsed = if r == 1 { 1_500 } else { 200 };
                assert!(guard.check_step_barrier(elapsed, false, &comm).is_err());
                assert!(guard.is_destroyed());
                assert!(guard.check_step_barrier(10, false, &comm).is_err());

                let mut disc_guard = CollectiveGroupGuard::new(1_000, DeviceId(r as u16)).unwrap();
                assert!(disc_guard.check_step_barrier(10, true, &comm).is_err());
                assert_eq!(disc_guard.abort_reason(), Some("peer_rank_disconnected"));
            }));
        }
        for h in h2 {
            h.join().unwrap();
        }
    }
}
