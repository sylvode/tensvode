//! Deterministic global sharding (`TV-23`), cross-process weight consistency verification &
//! rank-0-only atomic publish coordination (`TV-22`), and honest requested-vs-actual distributed
//! topology tracking (`TV-28`).

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_distributed_core::CollectiveCommunicator;
use tensvode_trainer_checkpoint::sha256_bytes;

pub const SHARD_POLICY_VERSION: u32 = 1;
pub const CURRENT_GENERATION_FILE: &str = "current_generation.json";
pub const CURRENT_GENERATION_TMP_FILE: &str = "current_generation.json.tmp";
static GEN_PUBLISH_SEQ: AtomicU64 = AtomicU64::new(1);

/// Safe short-SHA display helper (`TV-22`): NEVER panics on empty or short digests!
#[must_use]
pub fn short_sha(s: &str) -> &str {
    s.get(..12).unwrap_or(s)
}

/// Decodes a 64-character hex SHA-256 string into 32 raw bytes (`TV-22`).
pub fn decode_sha256_hex_32(hex: &str) -> CoreResult<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(CoreError::ArtifactVerify(
            "expected 64-char hex SHA-256 digest for multi-rank broadcast",
        ));
    }
    let hex_val = |b: u8| -> CoreResult<u8> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(CoreError::ArtifactVerify("non-hex byte in SHA-256 digest")),
        }
    };
    let mut out = [0_u8; 32];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_val(bytes[i * 2])?;
        let lo = hex_val(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Ok(out)
}

/// Encodes 32 raw SHA-256 bytes into a 64-character lowercase hex string (`TV-22`).
#[must_use]
pub fn encode_sha256_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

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
/// Persists seed, dataset identity/length, remainder policy, shard policy version, world size,
/// epoch, cursor (`global_cursor` / `in_epoch_cursor`), and `step` so resume strictly validates
/// every parameter instead of silently reshuffling remaining samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardScheduleState {
    pub seed: u64,
    pub dataset_sha256: String,
    pub dataset_len: usize,
    pub global_cursor: usize,
    pub epoch: u64,
    pub in_epoch_cursor: usize,
    pub step: u64,
    pub world_size: usize,
    pub shard_policy_version: u32,
    pub remainder_policy: RemainderPolicy,
}

impl ShardScheduleState {
    /// Returns the next global sample cursor to be consumed on resume.
    #[must_use]
    pub const fn next_sample_cursor(&self) -> usize {
        self.global_cursor
    }

    /// Strictly validates that this persisted schedule state is compatible with live resume
    /// parameters (`TV-23`). Fails closed with `CoreError::Config` on ANY mismatch in
    /// `seed`, `dataset_sha256`, `dataset_len`, `remainder_policy`, `shard_policy_version`,
    /// `world_size` (under `FailClosed`), or inconsistent `(epoch, in_epoch_cursor, global_cursor)`.
    pub fn validate_compatibility(
        &self,
        dataset_len: usize,
        live_world_size: usize,
        live_seed: u64,
        live_dataset_sha256: &str,
        expected_remainder_policy: Option<RemainderPolicy>,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<()> {
        if dataset_len == 0 || live_world_size == 0 {
            return Err(CoreError::Config(
                "GlobalShardSchedule resume requires dataset_len >= 1 and world_size >= 1",
            ));
        }
        if self.shard_policy_version != SHARD_POLICY_VERSION {
            return Err(CoreError::Config(
                "unsupported checkpoint shard_policy_version",
            ));
        }
        if self.world_size == 0 {
            return Err(CoreError::Config(
                "checkpoint shard world_size must be >= 1",
            ));
        }
        if self.seed != live_seed {
            return Err(CoreError::Config(
                "checkpoint seed differs from live seed; refusing shard resume",
            ));
        }
        if self.dataset_sha256.is_empty()
            || live_dataset_sha256.is_empty()
            || self.dataset_sha256 != live_dataset_sha256
        {
            return Err(CoreError::Config(
                "checkpoint dataset_sha256 differs from live dataset_sha256; refusing shard resume",
            ));
        }
        if self.dataset_len != dataset_len {
            return Err(CoreError::Config(
                "checkpoint dataset_len differs from live dataset_len; refusing shard resume",
            ));
        }
        if let Some(exp_rem) = expected_remainder_policy {
            if self.remainder_policy != exp_rem {
                return Err(CoreError::Config(
                    "checkpoint remainder_policy differs from live remainder_policy; refusing shard resume",
                ));
            }
        }
        if self.remainder_policy == RemainderPolicy::DropLast && dataset_len < live_world_size {
            return Err(CoreError::Config(
                "RemainderPolicy::DropLast requires dataset_len >= live_world_size on resume",
            ));
        }
        let samples_per_epoch: usize = match self.remainder_policy {
            RemainderPolicy::PadMasked | RemainderPolicy::WeightedCycle => dataset_len,
            RemainderPolicy::DropLast => {
                let usable = (dataset_len / self.world_size) * self.world_size;
                if usable == 0 {
                    return Err(CoreError::Config(
                        "checkpoint DropLast state has dataset_len < saved world_size",
                    ));
                }
                usable
            }
        };
        if self.in_epoch_cursor >= samples_per_epoch {
            return Err(CoreError::Config(
                "checkpoint in_epoch_cursor out of bounds for dataset_len and remainder_policy",
            ));
        }
        let expected_global = self
            .epoch
            .checked_mul(samples_per_epoch as u64)
            .and_then(|v| v.checked_add(self.in_epoch_cursor as u64))
            .ok_or(CoreError::Config(
                "checkpoint epoch/cursor arithmetic overflow",
            ))?;
        if expected_global != self.global_cursor as u64 {
            return Err(CoreError::Config(
                "checkpoint epoch and cursor are inconsistent with dataset_len",
            ));
        }
        if self.world_size != live_world_size
            && world_size_policy == WorldSizeResumePolicy::FailClosed
        {
            return Err(CoreError::Config(
                "checkpoint world_size differs from live world_size under FailClosed shard resume policy",
            ));
        }
        Ok(())
    }

    /// Strict resume validation entrypoint (alias of [`Self::validate_compatibility`]).
    pub fn validate_resume(
        &self,
        dataset_len: usize,
        live_world_size: usize,
        live_seed: u64,
        live_dataset_sha256: &str,
        expected_remainder_policy: Option<RemainderPolicy>,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<()> {
        self.validate_compatibility(
            dataset_len,
            live_world_size,
            live_seed,
            live_dataset_sha256,
            expected_remainder_policy,
            world_size_policy,
        )
    }

    #[must_use]
    pub fn encode_tag(&self) -> String {
        format!(
            "v{}:seed={}:dlen={}:ws={}:ep={}:cur={}:in={}:step={}:rem={}:ds={}",
            self.shard_policy_version,
            self.seed,
            self.dataset_len,
            self.world_size,
            self.epoch,
            self.global_cursor,
            self.in_epoch_cursor,
            self.step,
            self.remainder_policy.as_str(),
            self.dataset_sha256,
        )
    }

    pub fn decode_tag(tag: &str) -> CoreResult<Self> {
        let mut parts = tag.splitn(10, ':');
        let ver_s = parts
            .next()
            .and_then(|s| s.strip_prefix('v'))
            .ok_or(CoreError::ArtifactCorrupted("malformed shard tag version"))?;
        let shard_policy_version = ver_s
            .parse::<u32>()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard_policy_version"))?;
        let mut seed = None;
        let mut dataset_len = None;
        let mut world_size = None;
        let mut epoch = None;
        let mut global_cursor = None;
        let mut in_epoch_cursor = None;
        let mut step = None;
        let mut remainder_policy = None;
        let mut dataset_sha256 = None;
        for kv in parts {
            let (k, v) = kv
                .split_once('=')
                .ok_or(CoreError::ArtifactCorrupted("malformed shard tag kv"))?;
            match k {
                "seed" => {
                    seed = Some(
                        v.parse::<u64>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard seed"))?,
                    );
                }
                "dlen" => {
                    dataset_len = Some(
                        v.parse::<usize>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard dlen"))?,
                    );
                }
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
                "step" => {
                    step = Some(
                        v.parse::<u64>()
                            .map_err(|_| CoreError::ArtifactCorrupted("invalid shard step"))?,
                    );
                }
                "rem" => remainder_policy = Some(RemainderPolicy::parse(v)?),
                "ds" => {
                    if v.is_empty() {
                        return Err(CoreError::ArtifactCorrupted("empty shard tag ds"));
                    }
                    dataset_sha256 = Some(v.to_string());
                }
                _ => return Err(CoreError::ArtifactCorrupted("unknown shard tag field")),
            }
        }
        Ok(Self {
            seed: seed.ok_or(CoreError::ArtifactCorrupted("shard tag missing seed"))?,
            dataset_sha256: dataset_sha256
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing ds"))?,
            dataset_len: dataset_len
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing dlen"))?,
            global_cursor: global_cursor
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing cur"))?,
            epoch: epoch.ok_or(CoreError::ArtifactCorrupted("shard tag missing ep"))?,
            in_epoch_cursor: in_epoch_cursor
                .ok_or(CoreError::ArtifactCorrupted("shard tag missing in"))?,
            step: step.ok_or(CoreError::ArtifactCorrupted("shard tag missing step"))?,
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
        let ds = dataset_sha256.into();
        if dataset_len == 0 || world_size == 0 {
            return Err(CoreError::Config(
                "GlobalShardSchedule requires dataset_len >= 1 and world_size >= 1",
            ));
        }
        if ds.is_empty() {
            return Err(CoreError::Config(
                "GlobalShardSchedule requires non-empty dataset_sha256",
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
            dataset_sha256: ds.clone(),
            state: ShardScheduleState {
                seed,
                dataset_sha256: ds,
                dataset_len,
                global_cursor: 0,
                epoch: 0,
                in_epoch_cursor: 0,
                step: 0,
                world_size,
                shard_policy_version: SHARD_POLICY_VERSION,
                remainder_policy,
            },
        })
    }

    pub fn validate_resume(
        dataset_len: usize,
        live_world_size: usize,
        seed: u64,
        dataset_sha256: &str,
        expected_remainder_policy: Option<RemainderPolicy>,
        saved: &ShardScheduleState,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<()> {
        saved.validate_compatibility(
            dataset_len,
            live_world_size,
            seed,
            dataset_sha256,
            expected_remainder_policy,
            world_size_policy,
        )
    }

    pub fn resume_from_state(
        dataset_len: usize,
        live_world_size: usize,
        seed: u64,
        dataset_sha256: impl Into<String>,
        saved: &ShardScheduleState,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<Self> {
        Self::resume_from_state_inner(
            dataset_len,
            live_world_size,
            seed,
            dataset_sha256.into(),
            None,
            saved,
            world_size_policy,
        )
    }

    pub fn resume_from_state_strict(
        dataset_len: usize,
        live_world_size: usize,
        seed: u64,
        dataset_sha256: impl Into<String>,
        expected_remainder_policy: RemainderPolicy,
        saved: &ShardScheduleState,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<Self> {
        Self::resume_from_state_inner(
            dataset_len,
            live_world_size,
            seed,
            dataset_sha256.into(),
            Some(expected_remainder_policy),
            saved,
            world_size_policy,
        )
    }

    fn resume_from_state_inner(
        dataset_len: usize,
        live_world_size: usize,
        seed: u64,
        ds: String,
        expected_remainder_policy: Option<RemainderPolicy>,
        saved: &ShardScheduleState,
        world_size_policy: WorldSizeResumePolicy,
    ) -> CoreResult<Self> {
        saved.validate_compatibility(
            dataset_len,
            live_world_size,
            seed,
            &ds,
            expected_remainder_policy,
            world_size_policy,
        )?;
        if saved.world_size != live_world_size {
            let epoch = (saved.global_cursor / dataset_len) as u64;
            let in_epoch_cursor = saved.global_cursor % dataset_len;
            return Ok(Self {
                dataset_len,
                seed,
                dataset_sha256: ds.clone(),
                state: ShardScheduleState {
                    seed,
                    dataset_sha256: ds,
                    dataset_len,
                    global_cursor: saved.global_cursor,
                    epoch,
                    in_epoch_cursor,
                    step: saved.step,
                    world_size: live_world_size,
                    shard_policy_version: SHARD_POLICY_VERSION,
                    remainder_policy: saved.remainder_policy,
                },
            });
        }
        Ok(Self {
            dataset_len,
            seed,
            dataset_sha256: ds,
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
        self.state.step += 1;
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

/// Minimal collective interface required by the multi-rank atomic publish coordinator (`TV-22`).
/// Implemented identically for CPU `CollectiveCommunicator` (`CommPublishAdapter`) and GPU
/// `CudaNcclCluster` so host tests exercise the exact same coordination logic as NCCL!
pub trait PublishCoordinatorComm {
    fn barrier_pre_publish(&self) -> CoreResult<()>;
    fn all_reduce_commit_vote(&self, local_ok: bool) -> CoreResult<bool>;
    fn broadcast_digest_from_writer(
        &self,
        is_writer: bool,
        digest: Option<[u8; 32]>,
    ) -> CoreResult<[u8; 32]>;
}

/// Adapts any [`CollectiveCommunicator`] into [`PublishCoordinatorComm`] using distinct collective
/// slots (`f64` pre-barrier -> `u32` commit vote -> `f32` all-gather digest broadcast) so
/// back-to-back calls on `InProcessRankComm` are 100% race-free (`TV-22`).
pub struct CommPublishAdapter<'a>(pub &'a dyn CollectiveCommunicator);

impl PublishCoordinatorComm for CommPublishAdapter<'_> {
    fn barrier_pre_publish(&self) -> CoreResult<()> {
        let _ = self.0.all_reduce_sum_f64(&[1.0])?;
        Ok(())
    }

    fn all_reduce_commit_vote(&self, local_ok: bool) -> CoreResult<bool> {
        Ok(self.0.all_reduce_min_u32(u32::from(local_ok))? == 1)
    }

    fn broadcast_digest_from_writer(
        &self,
        is_writer: bool,
        digest: Option<[u8; 32]>,
    ) -> CoreResult<[u8; 32]> {
        let mut local = [0.0_f32; 17];
        if is_writer {
            let bytes = digest.ok_or(CoreError::ArtifactVerify(
                "writer rank missing 32-byte digest for collective broadcast",
            ))?;
            local[0] = 1.0_f32;
            for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                local[idx + 1] = f32::from(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        let gathered = self.0.all_gather_f32(&local)?;
        let w = self.0.world_size();
        if gathered.len() != w * 17 {
            return Err(CoreError::InvalidLayout(
                "publish digest gather length mismatch across ranks",
            ));
        }
        let mut found: Option<[u8; 32]> = None;
        for r in 0..w {
            let row = &gathered[r * 17..(r + 1) * 17];
            if row[0] >= 0.5_f32 {
                if found.is_some() {
                    return Err(CoreError::Config(
                        "multiple writer ranks attempted digest broadcast",
                    ));
                }
                let mut out = [0_u8; 32];
                for idx in 0..16 {
                    let word = row[idx + 1].round() as u16;
                    let le = word.to_le_bytes();
                    out[idx * 2] = le[0];
                    out[idx * 2 + 1] = le[1];
                }
                found = Some(out);
            }
        }
        found.ok_or(CoreError::ArtifactVerify(
            "no writer rank supplied digest during collective broadcast",
        ))
    }
}

/// Outcome returned to EVERY rank after a successful coordinated rank-0 publish (`TV-22`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoordinatedPublishOutcome {
    pub bundle_sha256: String,
    pub published_by_this_rank: bool,
}

/// Coordinates rank-0-only status publish (`TV-22`): captures ALL writer operations inside a
/// `Result` closure BEFORE entering the collective commit vote so no local writer error can
/// bypass the collective and hang non-writer ranks!
pub fn coordinate_rank0_publish_status<C, F>(
    is_writer: bool,
    comm: &C,
    writer_fn: F,
) -> CoreResult<()>
where
    C: PublishCoordinatorComm + ?Sized,
    F: FnOnce() -> CoreResult<()>,
{
    comm.barrier_pre_publish()?;
    let writer_res: CoreResult<()> = if is_writer { writer_fn() } else { Ok(()) };
    let commit_ok = comm.all_reduce_commit_vote(writer_res.is_ok())?;
    if !commit_ok {
        writer_res?;
        return Err(CoreError::IoError(
            "global rank 0 atomic publish failed (aborted unanimously across all ranks)"
                .to_string(),
        ));
    }
    Ok(())
}

/// Coordinates rank-0-only bundle publish WITH 32-byte digest broadcast (`TV-22`):
/// 1. Synchronizes all ranks prior to write.
/// 2. Captures ALL writer operations inside `writer_fn` BEFORE the collective vote.
/// 3. Broadcasts unanimous commit status (`MIN u32`); on failure ALL ranks exit cleanly with `Err`.
/// 4. On success, broadcasts the exact 32-byte `bundle_sha256` from writer to ALL ranks so
///    non-writer ranks receive the real 64-char hex digest (never empty string!).
pub fn coordinate_rank0_publish_with_digest<C, F>(
    is_writer: bool,
    comm: &C,
    writer_fn: F,
) -> CoreResult<CoordinatedPublishOutcome>
where
    C: PublishCoordinatorComm + ?Sized,
    F: FnOnce() -> CoreResult<String>,
{
    comm.barrier_pre_publish()?;
    let writer_res: CoreResult<Option<[u8; 32]>> = if is_writer {
        writer_fn().and_then(|hex| decode_sha256_hex_32(&hex).map(Some))
    } else {
        Ok(None)
    };
    let commit_ok = comm.all_reduce_commit_vote(writer_res.is_ok())?;
    if !commit_ok {
        return match writer_res {
            Err(e) => Err(e),
            Ok(_) => Err(CoreError::IoError(
                "global rank 0 LoRA publish failed (aborted unanimously across all ranks)"
                    .to_string(),
            )),
        };
    }
    let local_bytes = writer_res.unwrap_or(None);
    let broadcast_bytes = comm.broadcast_digest_from_writer(is_writer, local_bytes)?;
    Ok(CoordinatedPublishOutcome {
        bundle_sha256: encode_sha256_hex_32(&broadcast_bytes),
        published_by_this_rank: is_writer,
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
    let adapter = CommPublishAdapter(comm);
    let mut rank0_value: Option<T> = None;
    coordinate_rank0_publish_status(global_rank == 0, &adapter, || {
        rank0_value = Some(publish_fn()?);
        Ok(())
    })?;
    Ok(rank0_value)
}

/// Pointer record stored atomically in `<target_dir>/current_generation.json` (`TV-22`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedGenerationPointer {
    pub schema_version: u32,
    pub generation: u64,
    pub generation_dir: String,
    pub bundle_sha256: String,
}

impl PublishedGenerationPointer {
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\"schema_version\":{},\"generation\":{},\"generation_dir\":\"{}\",\"bundle_sha256\":\"{}\"}}\n",
            self.schema_version,
            self.generation,
            escape_json_ascii(&self.generation_dir),
            escape_json_ascii(&self.bundle_sha256),
        )
    }

    pub fn from_json(raw: &str) -> CoreResult<Self> {
        let trimmed = raw.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return Err(CoreError::ArtifactCorrupted(
                "malformed current_generation.json object",
            ));
        }
        let schema_version = extract_json_u64(trimmed, "schema_version")?
            .try_into()
            .map_err(|_| CoreError::ArtifactCorrupted("invalid schema_version in pointer"))?;
        if schema_version != 1 {
            return Err(CoreError::ArtifactVerify(
                "unsupported current_generation.json schema_version",
            ));
        }
        let generation = extract_json_u64(trimmed, "generation")?;
        let generation_dir = extract_json_str(trimmed, "generation_dir")?;
        if !is_safe_generation_dir_name(&generation_dir) {
            return Err(CoreError::ArtifactCorrupted(
                "unsafe or invalid generation_dir in current_generation.json",
            ));
        }
        let bundle_sha256 = extract_json_str(trimmed, "bundle_sha256")?;
        Ok(Self {
            schema_version,
            generation,
            generation_dir,
            bundle_sha256,
        })
    }
}

fn escape_json_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn is_safe_generation_dir_name(name: &str) -> bool {
    name.starts_with("gen_")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn find_json_field_value<'a>(json: &'a str, key: &str) -> CoreResult<&'a str> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle).ok_or(CoreError::ArtifactCorrupted(
        "missing field in current_generation.json",
    ))?;
    let rest = &json[idx + needle.len()..];
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':').ok_or(CoreError::ArtifactCorrupted(
        "missing colon in current_generation.json",
    ))?;
    Ok(rest.trim_start())
}

fn extract_json_u64(json: &str, key: &str) -> CoreResult<u64> {
    let rest = find_json_field_value(json, key)?;
    let end = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if end == 0 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid integer field in current_generation.json",
        ));
    }
    rest[..end]
        .parse::<u64>()
        .map_err(|_| CoreError::ArtifactCorrupted("u64 overflow in current_generation.json"))
}

fn extract_json_str(json: &str, key: &str) -> CoreResult<String> {
    let rest = find_json_field_value(json, key)?;
    let rest = rest.strip_prefix('"').ok_or(CoreError::ArtifactCorrupted(
        "expected string in current_generation.json",
    ))?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Ok(out),
            '\\' => {
                let esc = chars.next().ok_or(CoreError::ArtifactCorrupted(
                    "unterminated escape in current_generation.json",
                ))?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    _ => {
                        return Err(CoreError::ArtifactCorrupted(
                            "unsupported escape in current_generation.json",
                        ));
                    }
                }
            }
            c => out.push(c),
        }
    }
    Err(CoreError::ArtifactCorrupted(
        "unterminated string in current_generation.json",
    ))
}

fn next_generation_nonce() -> u64 {
    let seq = GEN_PUBLISH_SEQ.fetch_add(1, Ordering::Relaxed);
    (u64::from(std::process::id()) << 32) | (seq & 0xFFFF_FFFF)
}

fn sync_dir(dir: &Path) -> CoreResult<()> {
    #[cfg(unix)]
    {
        let f = fs::File::open(dir).map_err(|e| {
            CoreError::IoError(format!("open dir for fsync {}: {e}", dir.display()))
        })?;
        f.sync_all()
            .map_err(|e| CoreError::IoError(format!("fsync dir {}: {e}", dir.display())))?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

fn sync_tree_recursive(root: &Path) -> CoreResult<()> {
    let entries = fs::read_dir(root)
        .map_err(|e| CoreError::IoError(format!("read_dir {}: {e}", root.display())))?;
    for ent in entries {
        let ent = ent.map_err(|e| CoreError::IoError(format!("dir entry: {e}")))?;
        let path = ent.path();
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| CoreError::IoError(format!("metadata {}: {e}", path.display())))?;
        if meta.is_dir() {
            sync_tree_recursive(&path)?;
        } else if meta.is_file() {
            let f = fs::File::open(&path).map_err(|e| {
                CoreError::IoError(format!("open file for fsync {}: {e}", path.display()))
            })?;
            f.sync_all()
                .map_err(|e| CoreError::IoError(format!("fsync file {}: {e}", path.display())))?;
        }
    }
    sync_dir(root)
}

/// Reads and validates `<target_dir>/current_generation.json` and returns the pointer plus the
/// resolved immutable generation directory path (`TV-22`).
pub fn read_current_generation(
    target_dir: &Path,
) -> CoreResult<(PublishedGenerationPointer, PathBuf)> {
    let marker = target_dir.join(CURRENT_GENERATION_FILE);
    let raw = fs::read_to_string(&marker)
        .map_err(|e| CoreError::IoError(format!("read {}: {e}", marker.display())))?;
    let ptr = PublishedGenerationPointer::from_json(&raw)?;
    let gen_dir = target_dir.join(&ptr.generation_dir);
    if !gen_dir.is_dir() {
        return Err(CoreError::ArtifactCorrupted(
            "current_generation.json points to missing generation directory",
        ));
    }
    Ok((ptr, gen_dir))
}

/// Allocates a unique hidden generation-stamped staging directory inside `target_dir` for
/// rank-0-only immutable generation publication (`TV-22`).
pub fn create_generation_staging_dir(
    target_dir: &Path,
    generation_step: u64,
) -> CoreResult<PathBuf> {
    fs::create_dir_all(target_dir)
        .map_err(|e| CoreError::IoError(format!("mkdir {}: {e}", target_dir.display())))?;
    let nonce = next_generation_nonce();
    let staging = target_dir.join(format!(".staging_gen_{generation_step:08}_{nonce:016x}"));
    fs::create_dir(&staging)
        .map_err(|e| CoreError::IoError(format!("mkdir staging {}: {e}", staging.display())))?;
    Ok(staging)
}

/// Atomically publishes `staging_dir` as an immutable generation directory
/// (`gen_{generation:08}_{nonce:016x}/`) containing all weights & manifests, fsyncs every file and
/// directory, and ONLY AS THE FINAL ATOMIC STEP switches `current_generation.json` via
/// `current_generation.json.tmp` -> `sync_all()` -> `rename` -> parent dir fsync (`TV-22`).
/// NEVER overwrites previous generation weights in-place!
pub fn commit_generation_staging_dir_with_digest(
    staging_dir: &Path,
    target_dir: &Path,
    generation_step: u64,
    bundle_sha256: Option<&str>,
) -> CoreResult<PublishedGenerationPointer> {
    if !staging_dir.is_dir() {
        return Err(CoreError::IoError(format!(
            "generation staging dir missing: {}",
            staging_dir.display()
        )));
    }
    sync_tree_recursive(staging_dir)?;

    let nonce = next_generation_nonce();
    let gen_dir_name = format!("gen_{generation_step:08}_{nonce:016x}");
    let gen_dir = target_dir.join(&gen_dir_name);
    if gen_dir.exists() {
        return Err(CoreError::IoError(format!(
            "immutable generation dir collision: {}",
            gen_dir.display()
        )));
    }
    fs::rename(staging_dir, &gen_dir).map_err(|e| {
        CoreError::IoError(format!(
            "promote immutable generation {} -> {}: {e}",
            staging_dir.display(),
            gen_dir.display()
        ))
    })?;
    sync_dir(&gen_dir)?;
    sync_dir(target_dir)?;

    let pointer = PublishedGenerationPointer {
        schema_version: 1,
        generation: generation_step,
        generation_dir: gen_dir_name,
        bundle_sha256: bundle_sha256.unwrap_or("").to_string(),
    };
    let json_payload = pointer.to_json();
    let marker_tmp = target_dir.join(CURRENT_GENERATION_TMP_FILE);
    let marker_final = target_dir.join(CURRENT_GENERATION_FILE);

    let write_tmp_res = (|| -> CoreResult<()> {
        let mut f = fs::File::create(&marker_tmp).map_err(|e| {
            CoreError::IoError(format!(
                "create generation pointer temp {}: {e}",
                marker_tmp.display()
            ))
        })?;
        f.write_all(json_payload.as_bytes()).map_err(|e| {
            CoreError::IoError(format!(
                "write generation pointer temp {}: {e}",
                marker_tmp.display()
            ))
        })?;
        f.sync_all().map_err(|e| {
            CoreError::IoError(format!(
                "fsync generation pointer temp {}: {e}",
                marker_tmp.display()
            ))
        })?;
        Ok(())
    })();
    if let Err(e) = write_tmp_res {
        if marker_tmp.is_file() {
            let _ = fs::remove_file(&marker_tmp);
        }
        let _ = fs::remove_dir_all(&gen_dir);
        return Err(e);
    }

    if let Err(e) = fs::rename(&marker_tmp, &marker_final) {
        if marker_tmp.is_file() {
            let _ = fs::remove_file(&marker_tmp);
        }
        let _ = fs::remove_dir_all(&gen_dir);
        return Err(CoreError::IoError(format!(
            "commit generation pointer {} -> {}: {e}",
            marker_tmp.display(),
            marker_final.display()
        )));
    }
    sync_dir(target_dir)?;
    Ok(pointer)
}

/// Backwards-compatible immutable generation commit wrapper (`TV-22`).
pub fn commit_generation_staging_dir(
    staging_dir: &Path,
    target_dir: &Path,
    generation_step: u64,
) -> CoreResult<()> {
    let _ =
        commit_generation_staging_dir_with_digest(staging_dir, target_dir, generation_step, None)?;
    Ok(())
}

/// Stages, validates digest, and atomically commits an immutable generation directory, cleaning up
/// staging artifacts on any error (`TV-22`).
pub fn publish_generation_dir<F>(
    target_dir: &Path,
    generation_step: u64,
    write_staging_fn: F,
) -> CoreResult<PublishedGenerationPointer>
where
    F: FnOnce(&Path) -> CoreResult<String>,
{
    let staging = create_generation_staging_dir(target_dir, generation_step)?;
    let digest = match write_staging_fn(&staging) {
        Ok(d) => d,
        Err(e) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(e);
        }
    };
    if let Err(e) = decode_sha256_hex_32(&digest) {
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }
    match commit_generation_staging_dir_with_digest(
        &staging,
        target_dir,
        generation_step,
        Some(&digest),
    ) {
        Ok(ptr) => Ok(ptr),
        Err(e) => {
            if staging.exists() {
                let _ = fs::remove_dir_all(&staging);
            }
            Err(e)
        }
    }
}

/// End-to-end multi-rank generation publish coordinator combining rank-0-only immutable generation
/// publishing, collective commit voting, and 32-byte digest broadcast (`TV-22`).
pub fn coordinate_rank0_generation_publish<C, F>(
    is_writer: bool,
    comm: &C,
    target_dir: &Path,
    generation_step: u64,
    write_staging_fn: F,
) -> CoreResult<CoordinatedPublishOutcome>
where
    C: PublishCoordinatorComm + ?Sized,
    F: FnOnce(&Path) -> CoreResult<String>,
{
    coordinate_rank0_publish_with_digest(is_writer, comm, || {
        let ptr = publish_generation_dir(target_dir, generation_step, write_staging_fn)?;
        Ok(ptr.bundle_sha256)
    })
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
        let (ptr, gen_dir) = read_current_generation(&out_dir).unwrap();
        assert_eq!(ptr.generation, 7);
        assert!(ptr.generation_dir.starts_with("gen_00000007_"));
        assert_eq!(
            fs::read(gen_dir.join("weights.bin")).unwrap(),
            b"rank0-committed-payload"
        );
        assert!(out_dir.join(CURRENT_GENERATION_FILE).is_file());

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

    #[test]
    fn t_tv23_resume_rejects_seed_dataset_policy_epoch_cursor_mismatches() {
        // Exact audit repro: 5 samples, 2 ranks, PadMasked, seed=42, ds="ds".
        let mut uninterrupted =
            GlobalShardSchedule::new(5, 2, 42, "ds", RemainderPolicy::PadMasked).unwrap();
        let step0 = uninterrupted.next_step_assignments().unwrap();
        assert_eq!(step0, vec![Some(1), Some(3)]);
        let saved = uninterrupted.state().clone();
        assert_eq!(saved.seed, 42);
        assert_eq!(saved.dataset_sha256, "ds");
        assert_eq!(saved.dataset_len, 5);
        assert_eq!(saved.epoch, 0);
        assert_eq!(saved.global_cursor, 2);
        assert_eq!(saved.in_epoch_cursor, 2);
        assert_eq!(saved.step, 1);
        assert_eq!(saved.next_sample_cursor(), 2);

        let expected_rest = vec![
            uninterrupted.next_step_assignments().unwrap(),
            uninterrupted.next_step_assignments().unwrap(),
        ];
        assert_eq!(
            expected_rest,
            vec![vec![Some(2), Some(4)], vec![Some(0), None]]
        );

        // Tag encode/decode round-trip preserves all persisted fields; legacy tag fails closed.
        let encoded = saved.encode_tag();
        let decoded = ShardScheduleState::decode_tag(&encoded).unwrap();
        assert_eq!(decoded, saved);
        assert!(ShardScheduleState::decode_tag("v1:ws=2:ep=0:cur=2:in=2:rem=pad_masked").is_err());

        // 1. Resume with seed=43 MUST fail closed with CoreError::Config (no silent [1,2,0] reshuffle!).
        let err_seed = GlobalShardSchedule::resume_from_state(
            5,
            2,
            43,
            "ds",
            &decoded,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(
            matches!(err_seed, CoreError::Config(_)),
            "expected CoreError::Config on seed mismatch, got {err_seed:?}"
        );

        // 2. Resume with mismatched dataset_sha256 MUST fail closed with CoreError::Config.
        let err_ds = GlobalShardSchedule::resume_from_state(
            5,
            2,
            42,
            "ds-v2",
            &decoded,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_ds, CoreError::Config(_)));

        // 3. Resume with mismatched remainder_policy MUST fail closed with CoreError::Config.
        let err_rem = GlobalShardSchedule::resume_from_state_strict(
            5,
            2,
            42,
            "ds",
            RemainderPolicy::WeightedCycle,
            &decoded,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_rem, CoreError::Config(_)));

        // 4. Resume with mismatched world_size under FailClosed MUST fail closed with CoreError::Config.
        let err_ws = GlobalShardSchedule::resume_from_state(
            5,
            4,
            42,
            "ds",
            &decoded,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap_err();
        assert!(matches!(err_ws, CoreError::Config(_)));

        // 5. Resume with tampered epoch or cursor or dataset_len MUST fail closed with CoreError::Config.
        let mut bad_epoch = decoded.clone();
        bad_epoch.epoch = 1;
        assert!(matches!(
            GlobalShardSchedule::resume_from_state(
                5,
                2,
                42,
                "ds",
                &bad_epoch,
                WorldSizeResumePolicy::FailClosed,
            ),
            Err(CoreError::Config(_))
        ));
        let mut bad_cursor = decoded.clone();
        bad_cursor.in_epoch_cursor = 3;
        assert!(matches!(
            GlobalShardSchedule::resume_from_state(
                5,
                2,
                42,
                "ds",
                &bad_cursor,
                WorldSizeResumePolicy::FailClosed,
            ),
            Err(CoreError::Config(_))
        ));
        assert!(matches!(
            GlobalShardSchedule::resume_from_state(
                6,
                2,
                42,
                "ds",
                &decoded,
                WorldSizeResumePolicy::FailClosed,
            ),
            Err(CoreError::Config(_))
        ));

        // 6. Resume with exact matching seed=42 yields EXACT remaining sequence [2, 4, 0]!
        let mut resumed = GlobalShardSchedule::resume_from_state_strict(
            5,
            2,
            42,
            "ds",
            RemainderPolicy::PadMasked,
            &decoded,
            WorldSizeResumePolicy::FailClosed,
        )
        .unwrap();
        let resumed_rest = vec![
            resumed.next_step_assignments().unwrap(),
            resumed.next_step_assignments().unwrap(),
        ];
        assert_eq!(resumed_rest, expected_rest);
        let flat_remaining: Vec<usize> = resumed_rest.into_iter().flatten().flatten().collect();
        assert_eq!(flat_remaining, vec![2, 4, 0]);
    }

    #[test]
    fn t_tv22_multirank_publish_coordinator_fault_injection_and_digest_broadcast() {
        assert_eq!(short_sha(""), "");
        assert_eq!(short_sha("abc"), "abc");
        assert_eq!(short_sha("0123456789abcdef"), "0123456789ab");

        let root = std::env::temp_dir().join(format!(
            "tv22_coord_faults_{}_{}",
            std::process::id(),
            next_generation_nonce()
        ));
        let _ = fs::remove_dir_all(&root);

        // 1. Happy path Gen 1 across 3 ranks: writer writes immutable dir & broadcasts 64-char digest!
        let gen1_digest = encode_sha256_hex_32(&sha256_bytes(b"gen1-bundle-payload"));
        let comms1 = InProcessRankComm::create_world(3);
        let write_count = Arc::new(AtomicUsize::new(0));
        let out1: Vec<CoreResult<CoordinatedPublishOutcome>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms1.into_iter().enumerate() {
                let dir = root.clone();
                let wc = Arc::clone(&write_count);
                let dig = gen1_digest.clone();
                hs.push(s.spawn(move || {
                    let adapter = CommPublishAdapter(&comm);
                    coordinate_rank0_generation_publish(r == 0, &adapter, &dir, 1, |stg| {
                        wc.fetch_add(1, Ordering::SeqCst);
                        fs::write(stg.join("weights"), b"gen1-weights")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        fs::write(stg.join("manifest.json"), b"{\"gen\":1}")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        Ok(dig)
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(write_count.load(Ordering::SeqCst), 1);
        for (r, res) in out1.iter().enumerate() {
            let outcome = res.as_ref().unwrap();
            assert_eq!(outcome.bundle_sha256, gen1_digest);
            assert_eq!(outcome.published_by_this_rank, r == 0);
            assert_eq!(short_sha(&outcome.bundle_sha256).len(), 12);
        }
        let (ptr1, dir1) = read_current_generation(&root).unwrap();
        assert_eq!(ptr1.generation, 1);
        assert_eq!(ptr1.bundle_sha256, gen1_digest);
        assert!(ptr1.generation_dir.starts_with("gen_00000001_"));
        assert_eq!(
            fs::read_to_string(dir1.join("weights")).unwrap(),
            "gen1-weights"
        );

        // 2. Fault injection at mkdir: out_dir is an existing regular file -> ALL ranks fail cleanly, NO hang!
        let bad_target = root.join("regular_file_not_dir");
        fs::write(&bad_target, b"blocker").unwrap();
        let comms_mkdir = InProcessRankComm::create_world(3);
        let mkdir_res: Vec<CoreResult<CoordinatedPublishOutcome>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms_mkdir.into_iter().enumerate() {
                let target = bad_target.clone();
                hs.push(s.spawn(move || {
                    let adapter = CommPublishAdapter(&comm);
                    coordinate_rank0_generation_publish(r == 0, &adapter, &target, 2, |_| {
                        Ok("b".repeat(64))
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(
            mkdir_res.iter().all(Result::is_err),
            "all ranks must return Err on writer mkdir failure without hanging"
        );

        // 3. Fault injection at weight write during Gen 2 -> ALL ranks fail cleanly, Gen 1 100% intact!
        let comms_w = InProcessRankComm::create_world(3);
        let w_res: Vec<CoreResult<CoordinatedPublishOutcome>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms_w.into_iter().enumerate() {
                let dir = root.clone();
                hs.push(s.spawn(move || {
                    let adapter = CommPublishAdapter(&comm);
                    coordinate_rank0_generation_publish(r == 0, &adapter, &dir, 2, |stg| {
                        fs::write(stg.join("weights"), b"partial-gen2")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        Err(CoreError::IoError(
                            "injected weight write fault".to_string(),
                        ))
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(w_res.iter().all(Result::is_err));
        let (ptr_after_w, dir_after_w) = read_current_generation(&root).unwrap();
        assert_eq!(ptr_after_w, ptr1);
        assert_eq!(
            fs::read_to_string(dir_after_w.join("weights")).unwrap(),
            "gen1-weights"
        );

        // 4. Fault injection at marker write during Gen 2 (occupy current_generation.json.tmp with a dir):
        //    ALL ranks fail cleanly AND reader STILL reads Gen 1 marker + Gen 1 weights (NEVER mixed!).
        let marker_blocker = root.join(CURRENT_GENERATION_TMP_FILE);
        fs::create_dir(&marker_blocker).unwrap();
        let gen2_digest = encode_sha256_hex_32(&sha256_bytes(b"gen2-bundle-payload"));
        let comms_m = InProcessRankComm::create_world(3);
        let m_res: Vec<CoreResult<CoordinatedPublishOutcome>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms_m.into_iter().enumerate() {
                let dir = root.clone();
                let dig = gen2_digest.clone();
                hs.push(s.spawn(move || {
                    let adapter = CommPublishAdapter(&comm);
                    coordinate_rank0_generation_publish(r == 0, &adapter, &dir, 2, |stg| {
                        fs::write(stg.join("weights"), b"gen2-weights")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        fs::write(stg.join("manifest.json"), b"{\"gen\":2}")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        Ok(dig)
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(m_res.iter().all(Result::is_err));
        let (ptr_after_m, dir_after_m) = read_current_generation(&root).unwrap();
        assert_eq!(ptr_after_m, ptr1);
        assert_eq!(
            fs::read_to_string(dir_after_m.join("weights")).unwrap(),
            "gen1-weights",
            "marker write failure MUST NEVER mix gen-1 marker with gen-2 weights"
        );

        // 5. Clear marker blocker and publish Gen 2 cleanly -> all ranks get Gen 2 digest & pointer flips!
        fs::remove_dir(&marker_blocker).unwrap();
        let comms_ok2 = InProcessRankComm::create_world(3);
        let ok2_res: Vec<CoreResult<CoordinatedPublishOutcome>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (r, comm) in comms_ok2.into_iter().enumerate() {
                let dir = root.clone();
                let dig = gen2_digest.clone();
                hs.push(s.spawn(move || {
                    let adapter = CommPublishAdapter(&comm);
                    coordinate_rank0_generation_publish(r == 0, &adapter, &dir, 2, |stg| {
                        fs::write(stg.join("weights"), b"gen2-weights")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        fs::write(stg.join("manifest.json"), b"{\"gen\":2}")
                            .map_err(|e| CoreError::IoError(e.to_string()))?;
                        Ok(dig)
                    })
                }));
            }
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for res in &ok2_res {
            assert_eq!(res.as_ref().unwrap().bundle_sha256, gen2_digest);
        }
        let (ptr2, dir2) = read_current_generation(&root).unwrap();
        assert_eq!(ptr2.generation, 2);
        assert_eq!(ptr2.bundle_sha256, gen2_digest);
        assert!(ptr2.generation_dir.starts_with("gen_00000002_"));
        assert_eq!(
            fs::read_to_string(dir2.join("weights")).unwrap(),
            "gen2-weights"
        );
        assert_eq!(
            fs::read_to_string(dir1.join("weights")).unwrap(),
            "gen1-weights",
            "Gen 1 immutable directory must remain unmodified"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
