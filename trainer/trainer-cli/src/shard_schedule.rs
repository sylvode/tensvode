//! Deterministic global sharding (`TV-23`), cross-process weight consistency verification &
//! rank-0-only atomic publish coordination (`TV-22`), and honest requested-vs-actual distributed
//! topology tracking (`TV-28`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_trainer_checkpoint::sha256_bytes;

pub const SHARD_POLICY_VERSION: u32 = 1;
static GEN_PUBLISH_SEQ: AtomicU64 = AtomicU64::new(1);

/// Explicit distributed parallel topology descriptor distinguishing requested vs actual execution (`TV-28`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DistributedTopologySpec {
    pub world_size: usize,
    pub dp_size: usize,
    pub cp_size: usize,
    pub tp_size: usize,
    pub ep_size: usize,
}

impl DistributedTopologySpec {
    #[must_use]
    pub const fn new(
        world_size: usize,
        dp_size: usize,
        cp_size: usize,
        tp_size: usize,
        ep_size: usize,
    ) -> Self {
        Self {
            world_size,
            dp_size,
            cp_size,
            tp_size,
            ep_size,
        }
    }

    #[must_use]
    pub fn format_compact(&self) -> String {
        format!(
            "world={},dp={},cp={},tp={},ep={}",
            self.world_size, self.dp_size, self.cp_size, self.tp_size, self.ep_size
        )
    }
}

/// Remainder handling policy when `dataset_len % world_size != 0` (`TV-23`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RemainderPolicy {
    /// Drop the trailing incomplete micro-batch (`dataset_len % world_size` samples) at epoch end.
    DropLast,
    /// Pad trailing ranks with masked `None` slots (0 supervised tokens, 0 gradient contribution)
    /// so every sample is visited identically once per epoch with zero duplicate upweighting.
    #[default]
    PadMasked,
    /// Advance a single global epoch-permuted stream by `world_size` real items per step across
    /// epoch boundaries so all samples keep uniform weights over full cycles.
    WeightedCycle,
}

impl RemainderPolicy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DropLast => "drop_last",
            Self::PadMasked => "pad_masked",
            Self::WeightedCycle => "weighted_cycle",
        }
    }

    pub fn parse(raw: &str) -> CoreResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "drop_last" => Ok(Self::DropLast),
            "pad_masked" => Ok(Self::PadMasked),
            "weighted_cycle" => Ok(Self::WeightedCycle),
            _ => Err(CoreError::Config(
                "unknown RemainderPolicy (expected drop_last | pad_masked | weighted_cycle)",
            )),
        }
    }
}

/// Policy when resuming a checkpoint whose saved `world_size` differs from the live `world_size` (`TV-23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldSizeResumePolicy {
    /// Deterministically re-shard from `global_cursor` without skipping or duplicating samples.
    DeterministicReshard,
    /// Refuse to resume when `saved.world_size != live_world_size`.
    FailClosed,
}

/// Checkpoint-bound sharding state (`TV-23`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardScheduleState {
    pub global_cursor: usize,
    pub epoch: u64,
    pub in_epoch_cursor: usize,
    pub world_size: usize,
    pub shard_policy_version: u32,
    pub remainder_policy: RemainderPolicy,
}

impl ShardScheduleState {
    #[must_use]
    pub fn encode_tag(&self) -> String {
        format!(
            "v{}:ws={}:ep={}:cur={}:in={}:rem={}",
            self.shard_policy_version,
            self.world_size,
            self.epoch,
            self.global_cursor,
            self.in_epoch_cursor,
            self.remainder_policy.as_str()
        )
    }

    pub fn decode_tag(tag: &str) -> CoreResult<Self> {
        let mut parts = tag.split(':');
        let ver_s = parts
            .next()
            .and_then(|s| s.strip_prefix('v'))
            .ok_or(CoreError::ArtifactCorrupted("malformed shard tag version"))?;
        let shard_policy_version = ver_s
            .parse::<u32>()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard_policy_version"))?;
        let mut world_size = None;
        let mut epoch = None;
        let mut global_cursor = None;
        let mut in_epoch_cursor = None;
        let mut remainder_policy = None;
        for kv in parts {
            let (k, v) = kv
                .split_once('=')
                .ok_or(CoreError::ArtifactCorrupted("malformed shard tag kv"))?;
            match k {
                "ws" => {
                    world_size = Some(
                        v.parse::<usize>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard ws"))?,
                    );
                }
                "ep" => {
                    epoch = Some(
                        v.parse::<u64>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard ep"))?,
                    );
                }
                "cur" => {
                    global_cursor = Some(
                        v.parse::<usize>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard cur"))?,
                    );
                }
                "in" => {
                    in_epoch_cursor = Some(
                        v.parse::<usize>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard in_cur"))?,
                    );
                }
                "rem" => remainder_policy = Some(RemainderPolicy::parse(v)?),
                _ => return Err(CoreError::ArtifactCorrupted("unknown shard tag field")),
            }
        }
        Ok(Self {
            global_cursor: global_cursor
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing cur"))?,
            epoch: epoch.ok_or(CoreError::ArtifactCorrupted("shard tag missing ep"))?,
            in_epoch_cursor: in_epoch_cursor
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing in"))?,
            world_size: world_size.ok_or(CoreError::ArtifactCorrupted("shard tag missing ws"))?,
            shard_policy_version,
            remainder_policy: remainder_policy
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing rem"))?,
        })
    }
}

/// Global deterministic per-epoch permutation & micro-batch shard scheduler preventing unequal
/// rank wrap-around double-weighting (`TV-23`).
#[derive(Clone, Debug)]
pub struct GlobalShardSchedule {
    dataset_len: usize,
    seed: u64,
    dataset_sha256: String,
    state: ShardScheduleState,
}

impl GlobalShardSchedule {
    pub fn new(
        dataset_len: usize,
        world_size: usize,
        seed: u64,
        dataset_sha256: impl Into<String>,
        remainder_policy: RemainderPolicy,
    ) -> CoreResult<Self> {
        if dataset_len == 0 || world_size == 0 {
            return Err(CoreError::Config(
                "GlobalShardSchedule requires dataset_len >= 1 and world_size >= 1",
            ));
        }
        if remainder_policy == RemainderPolicy::DropLast && dataset_len < world_size {
            return Err(CoreError::Config(
                "RemainderPolicy::DropLast requires dataset_len >= world_size",
            ));
        }
        Ok(Self {
            dataset_len,
            seed,
            dataset_sha256: dataset_sha256.into(),
            state: ShardScheduleState {
                global_cursor: 0,
                epoch: 0,
                in_epoch_cursor: 0,
                world_size,
                shard_policy_version: SHARD_POLICY_VERSION,
                remainder_policy,
            },
        })
    }

    pub fn resume_from_state(
        dataset_len: usize,
        live_world_size: usize,
        seed: u64,
        dataset_sha256: impl Into<String>,
        saved: &ShardScheduleState,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<Self> {
        if dataset_len == 0 || live_world_size == 0 {
            return Err(CoreError::Config(
                "GlobalShardSchedule resume requires dataset_len >= 1 and world_size >= 1",
            ));
        }
        if saved.shard_policy_version != SHARD_POLICY_VERSION {
            return Err(CoreError::ArtifactVerify(
                "unsupported checkpoint shard_policy_version",
            ));
        }
        if saved.remainder_policy == RemainderPolicy::DropLast && dataset_len < live_world_size {
            return Err(CoreError::Config(
                "RemainderPolicy::DropLast requires dataset_len >= live_world_size on resume",
            ));
        }
        if saved.world_size != live_world_size {
            match world_size_policy {
                WorldSizeResumePolicy::FailClosed => {
                    return Err(CoreError::Config(
                        "checkpoint world_size differs from live world_size under FailClosed shard resume policy",
                    ));
                }
                WorldSizeResumePolicy::DeterministicReshard => {
                    let epoch = (saved.global_cursor / dataset_len) as u64;
                    let in_epoch_cursor = saved.global_cursor % dataset_len;
                    return Ok(Self {
                        dataset_len,
                        seed,
                        dataset_sha256: dataset_sha256.into(),
                        state: ShardScheduleState {
                            global_cursor: saved.global_cursor,
                            epoch,
                            in_epoch_cursor,
                            world_size: live_world_size,
                            shard_policy_version: SHARD_POLICY_VERSION,
                            remainder_policy: saved.remainder_policy,
                        },
                    });
                }
            }
        }
        Ok(Self {
            dataset_len,
            seed,
            dataset_sha256: dataset_sha256.into(),
            state: saved.clone(),
        })
    }

    #[must_use]
    pub fn state(&self) -> &ShardScheduleState {
        &self.state
    }

    /// Generates the deterministic Fisher-Yates permutation for `(epoch, seed, dataset_sha256)`.
    #[must_use]
    pub fn epoch_permutation(&self, epoch: u64) -> Vec<usize> {
        let mut key_buf = Vec::with_capacity(48 + self.dataset_sha256.len());
        key_buf.extend_from_slice(b"tv-global-shard-perm-v1|");
        key_buf.extend_from_slice(&self.seed.to_le_bytes());
        key_buf.extend_from_slice(&epoch.to_le_bytes());
        key_buf.extend_from_slice(self.dataset_sha256.as_bytes());
        let h = sha256_bytes(&key_buf);
        let mut st = u64::from_le_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]]);
        let mut perm: Vec<usize> = (0..self.dataset_len).collect();
        for i in (1..perm.len()).rev() {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let j = ((z ^ (z >> 31)) as usize) % (i + 1);
            perm.swap(i, j);
        }
        perm
    }

    /// Emits the next global step's per-rank sample indices (`len == world_size`).
    /// `None` denotes a zero-weight masked padding slot (0 supervised tokens, 0 gradient).
    pub fn next_step_assignments(&mut self) -> CoreResult<Vec<Option<usize>>> {
        let w = self.state.world_size;
        let mut out = Vec::with_capacity(w);
        match self.state.remainder_policy {
            RemainderPolicy::PadMasked => {
                if self.state.in_epoch_cursor >= self.dataset_len {
                    self.state.in_epoch_cursor = 0;
                    self.state.epoch += 1;
                }
                let perm = self.epoch_permutation(self.state.epoch);
                for _ in 0..w {
                    if self.state.in_epoch_cursor < self.dataset_len {
                        out.push(Some(perm[self.state.in_epoch_cursor]));
                        self.state.in_epoch_cursor += 1;
                        self.state.global_cursor += 1;
                    } else {
                        out.push(None);
                    }
                }
                if self.state.in_epoch_cursor >= self.dataset_len {
                    self.state.in_epoch_cursor = 0;
                    self.state.epoch += 1;
                }
            }
            RemainderPolicy::WeightedCycle => {
                let mut cur_epoch = self.state.epoch;
                let mut perm = self.epoch_permutation(cur_epoch);
                for _ in 0..w {
                    if self.state.in_epoch_cursor >= self.dataset_len {
                        self.state.in_epoch_cursor = 0;
                        self.state.epoch += 1;
                        cur_epoch = self.state.epoch;
                        perm = self.epoch_permutation(cur_epoch);
                    }
                    out.push(Some(perm[self.state.in_epoch_cursor]));
                    self.state.in_epoch_cursor += 1;
                    self.state.global_cursor += 1;
                }
                if self.state.in_epoch_cursor >= self.dataset_len {
                    self.state.in_epoch_cursor = 0;
                    self.state.epoch += 1;
                }
            }
            RemainderPolicy::DropLast => {
                if self.dataset_len < w {
                    return Err(CoreError::Config(
                        "RemainderPolicy::DropLast requires dataset_len >= world_size",
                    ));
                }
                if self.dataset_len.saturating_sub(self.state.in_epoch_cursor) < w {
                    self.state.in_epoch_cursor = 0;
                    self.state.epoch += 1;
                }
                let perm = self.epoch_permutation(self.state.epoch);
                for _ in 0..w {
                    out.push(Some(perm[self.state.in_epoch_cursor]));
                    self.state.in_epoch_cursor += 1;
                    self.state.global_cursor += 1;
                }
                if self.dataset_len.saturating_sub(self.state.in_epoch_cursor) < w {
                    self.state.in_epoch_cursor = 0;
                    self.state.epoch += 1;
                }
            }
        }
        Ok(out)
    }
}

/// Maps a finite non-negative `f32` monotonically to `u32` so `MIN u32` on `!encoded` computes global MAX.
#[must_use]
pub fn nonneg_f32_to_ordered_u32(v: f32) -> u32 {
    if !v.is_finite() {
        return u32::MAX;
    }
    v.max(0.0).to_bits()
}

/// Inverse of [`nonneg_f32_to_ordered_u32`].
#[must_use]
pub fn ordered_u32_to_nonneg_f32(bits: u32) -> f32 {
    if bits == u32::MAX {
        return f32::INFINITY;
    }
    f32::from_bits(bits)
}

/// Cross-process global weight consistency report verified via collectives across ALL `world_size` ranks (`TV-22`).
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalRankParityReport {
    pub world_size: usize,
    pub verified_across_all_ranks: bool,
    pub bit_exact_across_all_ranks: bool,
    /// Verified global upper/exact bound on `max_{r1, r2, i} |w_{r1}[i] - w_{r2}[i]|`.
    /// `None` if global verification could not be executed (NEVER fake `0.0`!).
    pub max_rank_weight_diff: Option<f64>,
    pub rms_rank_deviation: Option<f64>,
}

/// Computes exact global bit-identity (SHA-256 digest consensus) AND cross-rank weight deviation
/// across ALL `world_size` ranks via `CollectiveCommunicator` (`TV-22`).
/// Works identically for multi-process (`local_ranks == 1`) and single-process multi-rank setups!
pub fn compute_global_weight_consistency_with_comm(
    local_weights: &[f32],
    comm: &dyn CollectiveCommunicator,
) -> CoreResult<GlobalRankParityReport> {
    let w = comm.world_size();
    if w == 0 {
        return Err(CoreError::Config("world_size must be >= 1"));
    }

    // 1. Exact SHA-256 consensus across ALL ranks in ONE `all_gather_f32` call
    //    (each of the 16 `u16` chunks of the 32-byte digest is exact in IEEE-754 `f32`).
    let mut raw_bytes = Vec::with_capacity(local_weights.len() * 4);
    for &v in local_weights {
        raw_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    let digest = sha256_bytes(&raw_bytes);
    let mut digest_f32 = [0.0_f32; 16];
    for (idx, chunk) in digest.chunks_exact(2).enumerate() {
        digest_f32[idx] = f32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    let gathered_digests = comm.all_gather_f32(&digest_f32)?;
    if gathered_digests.len() != w * 16 {
        return Err(CoreError::InvalidLayout(
            "global weight digest gather length mismatch",
        ));
    }
    let ref_digest = &gathered_digests[..16];
    let bit_exact = (1..w).all(|r| {
        let slice = &gathered_digests[r * 16..(r + 1) * 16];
        slice
            .iter()
            .zip(ref_digest.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    });

    // 2. Global finiteness consensus across ALL ranks (also acts as a full cross-rank barrier
    //    before any subsequent f32 collective on in-process communicators!).
    let local_all_finite = u32::from(local_weights.iter().all(|v| v.is_finite()));
    let global_all_finite = comm.all_reduce_min_u32(local_all_finite)?;
    if global_all_finite == 0 {
        return Ok(GlobalRankParityReport {
            world_size: w,
            verified_across_all_ranks: true,
            bit_exact_across_all_ranks: false,
            max_rank_weight_diff: Some(f64::INFINITY),
            rms_rank_deviation: Some(f64::INFINITY),
        });
    }
    if bit_exact {
        return Ok(GlobalRankParityReport {
            world_size: w,
            verified_across_all_ranks: true,
            bit_exact_across_all_ranks: true,
            max_rank_weight_diff: Some(0.0),
            rms_rank_deviation: Some(0.0),
        });
    }

    // 3. Global elementwise mean via `all_reduce_sum_f32` -> local deviation from mean -> global max & RMS!
    let summed = comm.all_reduce_sum_f32(local_weights)?;
    let inv_w = 1.0_f64 / (w as f64);
    let mut local_max_dev = 0.0_f64;
    let mut local_sum_sq = 0.0_f64;
    for (&lw, &sw) in local_weights.iter().zip(&summed) {
        let mean = f64::from(sw) * inv_w;
        let dev = (f64::from(lw) - mean).abs();
        if dev > local_max_dev {
            local_max_dev = dev;
        }
        local_sum_sq += dev * dev;
    }

    let global_sum_sq = comm.all_reduce_sum_f64(&[local_sum_sq])?[0];
    let gathered_max = comm.all_gather_f32(&[local_max_dev as f32])?;
    let global_max_dev = gathered_max
        .into_iter()
        .fold(0.0_f64, |acc, v| acc.max(f64::from(v.max(0.0))));
    let rms_dev = (global_sum_sq / ((w * local_weights.len().max(1)) as f64)).sqrt();

    // For world_size == 2, `2 * max_i |w_r[i] - mean[i]| == max_i |w_0[i] - w_1[i]|` exactly;
    // for world_size > 2 it is a tight non-zero upper bound guaranteed > 0 when any rank differs.
    let max_diff = (2.0 * global_max_dev)
        .max(rms_dev)
        .max(f64::from(f32::EPSILON));

    Ok(GlobalRankParityReport {
        world_size: w,
        verified_across_all_ranks: true,
        bit_exact_across_all_ranks: false,
        max_rank_weight_diff: Some(max_diff),
        rms_rank_deviation: Some(rms_dev),
    })
}

/// Coordinates rank-0-only atomic publish with collective `MIN u32` commit-status broadcast (`TV-22`).
/// Non-zero ranks NEVER write to shared output/checkpoint directories and ALWAYS observe failure if rank 0 fails.
pub fn execute_rank0_atomic_publish_with_comm<T, F>(
    global_rank: usize,
    comm: &dyn CollectiveCommunicator,
    publish_fn: F,
) -> CoreResult<Option<T>>
where
    F: FnOnce() -> CoreResult<T>,
{
    // Pre-write synchronization barrier across all ranks (f64 slot, distinct from u32 commit status).
    let _ = comm.all_reduce_sum_f64(&[1.0])?;

    let (local_ok, rank0_result) = if global_rank == 0 {
        match publish_fn() {
            Ok(v) => (1_u32, Ok(Some(v))),
            Err(e) => (0_u32, Err(e)),
        }
    } else {
        (1_u32, Ok(None))
    };

    let global_commit_ok = comm.all_reduce_min_u32(local_ok)?;
    if global_commit_ok == 0 {
        return match rank0_result {
            Err(e) => Err(e),
            Ok(_) => Err(CoreError::IoError(
                "global rank 0 atomic publish failed (aborted on all ranks via collective commit status)"
                    .to_string(),
            )),
        };
    }
    rank0_result
}

/// Allocates a unique generation-stamped staging directory inside `target_dir` for rank-0-only
/// atomic bundle publication (`TV-22`).
pub fn create_generation_staging_dir(
    target_dir: &Path,
    generation_step: u64,
) -> CoreResult<PathBuf> {
    fs::create_dir_all(target_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", target_dir.display())))?;
    let seq = GEN_PUBLISH_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging = target_dir.join(format!(
        ".staging_gen_{generation_step}_{}_{seq}",
        std::process::id()
    ));
    fs::create_dir_all(&staging)
        .map_err(|e| CoreError::IoError(format!("mkdir staging {}: {e}", staging.display())))?;
    Ok(staging)
}

/// Atomically publishes staged files from `staging_dir` into `target_dir` and records the
/// committed generation marker (`CURRENT_GENERATION`), then removes the temporary staging dir.
pub fn commit_generation_staging_dir(
    staging_dir: &Path,
    target_dir: &Path,
    generation_step: u64,
) -> CoreResult<()> {
    let entries = fs::read_dir(staging_dir).map_err(|e| {
        CoreError::IoError(format!("read_dir staging {}: {e}", staging_dir.display()))
    })?;
    for ent in entries {
        let ent = ent.map_err(|e| CoreError::IoError(format!("staging entry: {e}")))?;
        let src = ent.path();
        let dst = target_dir.join(ent.file_name());
        if dst.is_dir() {
            let _ = fs::remove_dir_all(&dst);
        }
        fs::rename(&src, &dst).map_err(|e| {
            CoreError::IoError(format!(
                "atomic publish {} -> {}: {e}",
                src.display(),
                dst.display()
            ))
        })?;
    }
    let gen_marker = format!("generation={generation_step}\n");
    let marker_tmp = target_dir.join(format!(
        ".CURRENT_GENERATION.{}.{}.tmp",
        std::process::id(),
        GEN_PUBLISH_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::write(&marker_tmp, gen_marker.as_bytes())
        .map_err(|e| CoreError::IoError(format!("write generation marker: {e}")))?;
    fs::rename(&marker_tmp, target_dir.join("CURRENT_GENERATION"))
        .map_err(|e| CoreError::IoError(format!("commit generation marker: {e}")))?;
    let _ = fs::remove_dir_all(staging_dir);
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use tensvode_distributed_ccl::InProcessRankComm;

    #[test]
    fn t_tv23_uniform_sample_weights_and_resume_reshard_and_fail_closed() {
        let ds_sha = "abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234abcd1234";

        // 1. 3 samples / 2 ranks over 6 steps:
        //    - WeightedCycle gives exact [4, 4, 4] (12 rank-slots / 3 samples = 4 visits each!)
        //    - PadMasked gives exact [3, 3, 3] + 3 masked None slots (zero double-weighting!)
        let mut sched_wc =
            GlobalShardSchedule::new(3, 2, 42, ds_sha, RemainderPolicy::WeightedCycle).unwrap();
        let mut counts_wc = [0_usize; 3];
        for _ in 0..6 {
            for slot in sched_wc.next_step_assignments().unwrap() {
                counts_wc[slot.unwrap()] += 1;
            }
        }
        assert_eq!(
            counts_wc,
            [4, 4, 4],
            "WeightedCycle must yield exact [4, 4, 4]"
        );

        let mut sched_pm =
            GlobalShardSchedule::new(3, 2, 42, ds_sha, RemainderPolicy::PadMasked).unwrap();
        let mut counts_pm = [0_usize; 3];
        let mut masked_slots = 0_usize;
        for _ in 0..6 {
            for slot in sched_pm.next_step_assignments().unwrap() {
                match slot {
                    Some(idx) => counts_pm[idx] += 1,
                    None => masked_slots += 1,
                }
            }
        }
        assert_eq!(
            counts_pm,
            [3, 3, 3],
            "PadMasked must yield uniform [3, 3, 3]"
        );
        assert_eq!(masked_slots, 3);

        // 2. 5 samples / 4 ranks: PadMasked gives exact [2, 2, 2, 2, 2] over 4 steps (2 epochs);
        //    WeightedCycle gives exact [4, 4, 4, 4, 4] over 5 steps (4 epochs).
        let mut s54_pm =
            GlobalShardSchedule::new(5, 4, 7, ds_sha, RemainderPolicy::PadMasked).unwrap();
        let mut c54_pm = [0_usize; 5];
        for _ in 0..4 {
            for slot in s54_pm
                .next_step_assignments()
                .unwrap()
                .into_iter()
                .flatten()
            {
                c54_pm[slot] += 1;
            }
        }
        assert_eq!(c54_pm, [2, 2, 2, 2, 2]);

        let mut s54_wc =
            GlobalShardSchedule::new(5, 4, 7, ds_sha, RemainderPolicy::WeightedCycle).unwrap();
        let mut c54_wc = [0_usize; 5];
        for _ in 0..5 {
            for slot in s54_wc.next_step_assignments().unwrap() {
                c54_wc[slot.unwrap()] += 1;
            }
        }
        assert_eq!(c54_wc, [4, 4, 4, 4, 4]);

        // 3. 1 sample / 2 ranks (fewer samples than ranks): PadMasked assigns rank 0 = Some(0), rank 1 = None!
        let mut s12 =
            GlobalShardSchedule::new(1, 2, 99, ds_sha, RemainderPolicy::PadMasked).unwrap();
        for _ in 0..4 {
            assert_eq!(s12.next_step_assignments().unwrap(), vec![Some(0), None]);
        }
        // DropLast with fewer samples than ranks MUST fail closed!
        assert!(GlobalShardSchedule::new(1, 2, 99, ds_sha, RemainderPolicy::DropLast).is_err());

        // 4. Unequal-length samples with global token denominator: masked slots contribute 0 tokens!
        let sample_token_lens = [10_usize, 30, 5];
        let mut sched_un =
            GlobalShardSchedule::new(3, 2, 13, ds_sha, RemainderPolicy::PadMasked).unwrap();
        let mut token_weighted_visits = [0_usize; 3];
        for _ in 0..4 {
            let step = sched_un.next_step_assignments().unwrap();
            let d_global: usize = step
                .iter()
                .map(|o| o.map_or(0, |idx| sample_token_lens[idx]))
                .sum();
            assert!(d_global > 0);
            for idx in step.into_iter().flatten() {
                token_weighted_visits[idx] += sample_token_lens[idx];
            }
        }
        assert_eq!(token_weighted_visits, [20, 60, 10]);

        // 5. Exact resume continuation + world_size change policy (`FailClosed` vs `DeterministicReshard`)!
        let mut cont =
            GlobalShardSchedule::new(5, 2, 123, ds_sha, RemainderPolicy::PadMasked).unwrap();
        let mut expected_all = Vec::new();
        for _ in 0..2 {
            expected_all.push(cont.next_step_assignments().unwrap());
        }
        let saved_state = cont.state().clone();
        let encoded_tag = saved_state.encode_tag();
        let decoded_state = ShardScheduleState::decode_tag(&encoded_tag).unwrap();
        assert_eq!(decoded_state, saved_state);

        let next_cont = cont.next_step_assignments().unwrap();
        let mut resumed_same = GlobalShardSchedule::resume_from_state(
            5,
            2,
            123,
            ds_sha,
            &decoded_state,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap();
        assert_eq!(resumed_same.next_step_assignments().unwrap(), next_cont);

        // Changing world_size 2 -> 4 under FailClosed MUST fail!
        assert!(
            GlobalShardSchedule::resume_from_state(
                5,
                4,
                123,
                ds_sha,
                &decoded_state,
                WorldSizeResumePolicy::FailClosed,
            )
            .is_err()
        );

        // Changing world_size 2 -> 4 under DeterministicReshard completes epoch 0 with zero skips/dups!
        let mut resharded = GlobalShardSchedule::resume_from_state(
            5,
            4,
            123,
            ds_sha,
            &decoded_state,
            WorldSizeResumePolicy::DeterministicReshard,
        )
        .unwrap();
        let mut seen_epoch0 = [0_usize; 5];
        for step in &expected_all {
            for idx in step.iter().copied().flatten() {
                seen_epoch0[idx] += 1;
            }
        }
        let finish_step = resharded.next_step_assignments().unwrap();
        for idx in finish_step.into_iter().flatten() {
            seen_epoch0[idx] += 1;
        }
        assert_eq!(
            seen_epoch0,
            [1, 1, 1, 1, 1],
            "DeterministicReshard across world_size 2->4 must visit every sample exactly once"
        );
    }

    #[test]
    fn t_tv22_cross_process_global_parity_and_rank0_only_publish_status_propagation() {
        // 1. Two logical processes (1 local rank each, world_size=2) with weight 1.0 vs 2.0:
        //    Global parity check MUST detect exact diff ~1.0 (NEVER report 0.0!).
        let comms = InProcessRankComm::create_world(2);
        let reports: Vec<GlobalRankParityReport> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms.into_iter().enumerate() {
                let w = if r == 0 {
                    vec![1.0_f32; 8]
                } else {
                    vec![2.0_f32; 8]
                };
                hs.push(s.spawn(move || {
                    compute_global_weight_consistency_with_comm(&w, &comm).unwrap()
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for rep in &reports {
            assert!(rep.verified_across_all_ranks);
            assert!(!rep.bit_exact_across_all_ranks);
            let diff = rep.max_rank_weight_diff.unwrap();
            assert!((diff - 1.0).abs() < 1e-5, "expected diff=1.0, got {diff}");
            assert!((rep.rms_rank_deviation.unwrap() - 0.5).abs() < 1e-5);
        }

        // Identical weights across both processes -> bit_exact == true and max_diff == 0.0.
        let comms_eq = InProcessRankComm::create_world(2);
        let eq_reps: Vec<GlobalRankParityReport> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for comm in comms_eq {
                let w = vec![1.5_f32; 8];
                hs.push(s.spawn(move || {
                    compute_global_weight_consistency_with_comm(&w, &comm).unwrap()
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for rep in &eq_reps {
            assert!(rep.bit_exact_across_all_ranks);
            assert_eq!(rep.max_rank_weight_diff, Some(0.0));
        }

        // 2. Rank-0-only shared-directory publish: only rank 0 writes; failure propagates to rank 1!
        let out_dir = std::env::temp_dir().join(format!("tv22_pub_{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);
        let write_calls = Arc::new(AtomicUsize::new(0));
        let comms_pub = InProcessRankComm::create_world(2);
        let pub_res: Vec<CoreResult<Option<()>>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms_pub.into_iter().enumerate() {
                let dir = out_dir.clone();
                let wc = Arc::clone(&write_calls);
                hs.push(s.spawn(move || {
                    execute_rank0_atomic_publish_with_comm(r, &comm, || {
                        wc.fetch_add(1, Ordering::SeqCst);
                        let stg = create_generation_staging_dir(&dir, 7)?;
                        fs::write(stg.join("weights.bin"), b"rank0-committed-payload")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        commit_generation_staging_dir(&stg, &dir, 7)?;
                        Ok(())
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(pub_res[0].as_ref().unwrap().is_some());
        assert!(pub_res[1].as_ref().unwrap().is_none());
        assert_eq!(
            write_calls.load(Ordering::SeqCst),
            1,
            "ONLY global rank 0 may write"
        );
        assert!(out_dir.join("weights.bin").is_file());
        assert!(out_dir.join("CURRENT_GENERATION").is_file());

        // Inject rank-0 publish failure -> BOTH rank 0 AND rank 1 MUST return Err!
        let comms_fail = InProcessRankComm::create_world(2);
        let fail_res: Vec<CoreResult<Option<()>>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms_fail.into_iter().enumerate() {
                hs.push(s.spawn(move || {
                    execute_rank0_atomic_publish_with_comm(r, &comm, || -> CoreResult<()> {
                        Err(CoreError::IoError("simulated rank 0 disk full".to_string()))
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(fail_res[0].is_err());
        assert!(
            fail_res[1].is_err(),
            "rank 0 commit failure MUST propagate to non-zero ranks"
        );

        let _ = fs::remove_dir_all(&out_dir);
    }
}
