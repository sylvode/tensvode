//! `tensvode-trainer-checkpoint` — Atomic `write_temp + rename` training checkpointing of
//! FP32 master weights, AdamW moments, AMP loss scaler, sampler cursor, and purpose-separated
//! `TrainerRngSuite` enabling byte-exact `N -> N+10` deterministic resume, plus full sharded
//! SHA-256 verified manifests (`A4.05`).

pub mod native_checkpoint;
pub mod sharded;
pub use native_checkpoint::{
    CanonicalMasterTensor, DURABILITY_UNCONFIRMED_MARKER_FILE, DurabilityUnconfirmedMarker,
    FoldOnceExportReceipt, LogicalLoraDeltaCandidate, LoraAliasViewTransform,
    LoraFoldComponentRole, NATIVE_STREAM_ROOT_FILE, NativeCheckpointSaveOutcome,
    NativeExactResumeExpectation, NativeReshardMigrationReceipt, NativeResumeMode,
    NativeResumeOutcome, NativeStreamCheckpointRoot, NativeWarmStartProvenance,
    NativeWarmStartTargetSpec, RecoveredNativeCheckpoint, TV_DURABILITY_UNCONFIRMED_SCHEMA_V1,
    TV_NATIVE_RESHARD_RECEIPT_SCHEMA_V1, TV_NATIVE_STREAM_CKPT_SCHEMA_V1,
    fold_lora_deltas_into_fp32_master_once, inspect_or_recover_native_checkpoint,
    read_durability_unconfirmed_marker, reconcile_durability_unconfirmed_explicit,
    resume_native_stream_checkpoint, save_native_stream_checkpoint,
    save_native_stream_checkpoint_with_fault,
};
pub use sharded::{
    CheckpointRestoreBinding, CheckpointShardEntry, CheckpointShardKind, CheckpointTopology,
    DEFAULT_REQUIRED_SLOTS, QuantCheckpointState, QuantOptimizer8BitMoments,
    SHARDED_MANIFEST_MAGIC, ShardedCheckpointManifest, ShardedCheckpointState,
    ShardedSaveCommitState, ShardedSaveFaultPoint, ShardedSaveOutcome, TVCKPT17_MAGIC,
    TVCKPT17_MANIFEST_FILE, Tvckpt17Manifest, Tvckpt17ShardEntry, classify_sharded_save_error,
    hex_lower, load_tvckpt17_verified, save_tvckpt17_atomic, sha256_bytes,
};

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use tensvode_core_error::{CoreError, CoreResult};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
const MAX_CHECKPOINT_TENSORS: usize = 1_000_000;
const MAX_CHECKPOINT_BYTES: usize = 8 * 1024 * 1024 * 1024;
use tensvode_core_types::ParamId;
use tensvode_optimizer_state::{OptimizerStateSnapshot, ParamMomentState};
use tensvode_trainer_rng::{SplitMixStream, TrainerRngSuite};

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingCheckpoint {
    pub global_step: u64,
    pub epoch: u64,
    pub sampler_cursor: usize,
    pub loss_scaler_scale: f64,
    pub loss_scaler_consecutive_finite: u64,
    pub rng_states: [u64; 4],
    pub master_weights: BTreeMap<ParamId, Vec<f32>>,
    pub optimizer: OptimizerStateSnapshot,
}

impl TrainingCheckpoint {
    #[must_use]
    pub fn capture_rng(rng: &TrainerRngSuite) -> [u64; 4] {
        [
            rng.sampler.raw_state(),
            rng.dropout.raw_state(),
            rng.augment.raw_state(),
            rng.init.raw_state(),
        ]
    }

    #[must_use]
    pub const fn restore_rng(&self) -> TrainerRngSuite {
        TrainerRngSuite {
            sampler: SplitMixStream::from_raw_state(self.rng_states[0]),
            dropout: SplitMixStream::from_raw_state(self.rng_states[1]),
            augment: SplitMixStream::from_raw_state(self.rng_states[2]),
            init: SplitMixStream::from_raw_state(self.rng_states[3]),
        }
    }

    /// Encodes the checkpoint payload in memory without touching disk.
    #[must_use]
    pub fn encode_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"TVCKPT16");
        buf.extend_from_slice(&self.global_step.to_le_bytes());
        buf.extend_from_slice(&self.epoch.to_le_bytes());
        buf.extend_from_slice(&(self.sampler_cursor as u64).to_le_bytes());
        buf.extend_from_slice(&self.loss_scaler_scale.to_bits().to_le_bytes());
        buf.extend_from_slice(&self.loss_scaler_consecutive_finite.to_le_bytes());
        for &r in &self.rng_states {
            buf.extend_from_slice(&r.to_le_bytes());
        }
        buf.extend_from_slice(&(self.master_weights.len() as u32).to_le_bytes());
        for (&pid, w) in &self.master_weights {
            buf.extend_from_slice(&pid.0.to_le_bytes());
            buf.extend_from_slice(&(w.len() as u32).to_le_bytes());
            for &val in w {
                buf.extend_from_slice(&val.to_bits().to_le_bytes());
            }
        }
        buf.extend_from_slice(&self.optimizer.step_count.to_le_bytes());
        buf.extend_from_slice(&(self.optimizer.moments.len() as u32).to_le_bytes());
        for (&pid, mom) in &self.optimizer.moments {
            buf.extend_from_slice(&pid.0.to_le_bytes());
            buf.extend_from_slice(&(mom.exp_avg.len() as u32).to_le_bytes());
            for &m in &mom.exp_avg {
                buf.extend_from_slice(&m.to_bits().to_le_bytes());
            }
            for &v in &mom.exp_avg_sq {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        buf
    }

    pub fn save_atomic(&self, dst_path: &Path) -> CoreResult<()> {
        let buf = self.encode_bytes();
        let tmp = unique_sibling_tmp(dst_path, "ckpt.tmp");
        durable_write_atomic(&tmp, dst_path, &buf)?;
        Ok(())
    }

    /// Decodes a `TVCKPT16` checkpoint strictly from memory, validating bounds, duplicate IDs,
    /// float finiteness, and exact trailing-byte consumption.
    pub fn decode_bytes(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() > MAX_CHECKPOINT_BYTES {
            return Err(CoreError::ArtifactCorrupted(
                "TVCKPT16 checkpoint exceeds maximum allowed byte size",
            ));
        }
        if raw.len() < 84 || &raw[..8] != b"TVCKPT16" {
            return Err(CoreError::ArtifactCorrupted("invalid TVCKPT16 header"));
        }
        let mut pos = 8_usize;
        let read_u64 = |p: &mut usize| -> CoreResult<u64> {
            let end = p
                .checked_add(8)
                .ok_or(CoreError::ArtifactCorrupted("checkpoint offset overflow"))?;
            if end > raw.len() {
                return Err(CoreError::ArtifactCorrupted("truncated u64 in checkpoint"));
            }
            let v = u64::from_le_bytes([
                raw[*p],
                raw[*p + 1],
                raw[*p + 2],
                raw[*p + 3],
                raw[*p + 4],
                raw[*p + 5],
                raw[*p + 6],
                raw[*p + 7],
            ]);
            *p = end;
            Ok(v)
        };
        let read_u32 = |p: &mut usize| -> CoreResult<u32> {
            let end = p
                .checked_add(4)
                .ok_or(CoreError::ArtifactCorrupted("checkpoint offset overflow"))?;
            if end > raw.len() {
                return Err(CoreError::ArtifactCorrupted("truncated u32 in checkpoint"));
            }
            let v = u32::from_le_bytes([raw[*p], raw[*p + 1], raw[*p + 2], raw[*p + 3]]);
            *p = end;
            Ok(v)
        };

        let global_step = read_u64(&mut pos)?;
        let epoch = read_u64(&mut pos)?;
        let sampler_cursor = read_u64(&mut pos)? as usize;
        let loss_scaler_scale = f64::from_bits(read_u64(&mut pos)?);
        if !loss_scaler_scale.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite loss_scaler_scale in checkpoint",
            ));
        }
        let loss_scaler_consecutive_finite = read_u64(&mut pos)?;
        let rng_states = [
            read_u64(&mut pos)?,
            read_u64(&mut pos)?,
            read_u64(&mut pos)?,
            read_u64(&mut pos)?,
        ];

        let nw = read_u32(&mut pos)? as usize;
        if nw > MAX_CHECKPOINT_TENSORS {
            return Err(CoreError::ArtifactCorrupted(
                "checkpoint master_weights count exceeds bound",
            ));
        }
        let mut master_weights = BTreeMap::new();
        for _ in 0..nw {
            let pid = ParamId(read_u32(&mut pos)?);
            let len = read_u32(&mut pos)? as usize;
            let bytes_needed = len
                .checked_mul(4)
                .ok_or(CoreError::ArtifactCorrupted("tensor byte size overflow"))?;
            if pos.checked_add(bytes_needed).is_none_or(|e| e > raw.len()) {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated master_weights payload in checkpoint",
                ));
            }
            let mut vec = Vec::with_capacity(len);
            for _ in 0..len {
                let val = f32::from_bits(read_u32(&mut pos)?);
                if !val.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite master weight in checkpoint",
                    ));
                }
                vec.push(val);
            }
            if master_weights.insert(pid, vec).is_some() {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate ParamId in checkpoint master_weights",
                ));
            }
        }

        let step_count = read_u64(&mut pos)?;
        let nm = read_u32(&mut pos)? as usize;
        if nm > MAX_CHECKPOINT_TENSORS {
            return Err(CoreError::ArtifactCorrupted(
                "checkpoint moments count exceeds bound",
            ));
        }
        let mut moments = BTreeMap::new();
        for _ in 0..nm {
            let pid = ParamId(read_u32(&mut pos)?);
            let len = read_u32(&mut pos)? as usize;
            let bytes_needed = len
                .checked_mul(8)
                .ok_or(CoreError::ArtifactCorrupted("moment byte size overflow"))?;
            if pos.checked_add(bytes_needed).is_none_or(|e| e > raw.len()) {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated optimizer moment payload in checkpoint",
                ));
            }
            let mut exp_avg = Vec::with_capacity(len);
            let mut exp_avg_sq = Vec::with_capacity(len);
            for _ in 0..len {
                let val = f32::from_bits(read_u32(&mut pos)?);
                if !val.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite exp_avg in checkpoint",
                    ));
                }
                exp_avg.push(val);
            }
            for _ in 0..len {
                let val = f32::from_bits(read_u32(&mut pos)?);
                if !val.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite exp_avg_sq in checkpoint",
                    ));
                }
                exp_avg_sq.push(val);
            }
            if moments
                .insert(
                    pid,
                    ParamMomentState {
                        exp_avg,
                        exp_avg_sq,
                    },
                )
                .is_some()
            {
                return Err(CoreError::ArtifactCorrupted(
                    "duplicate ParamId in checkpoint moments",
                ));
            }
        }

        if pos != raw.len() {
            return Err(CoreError::ArtifactCorrupted(
                "unexpected trailing bytes in TVCKPT16 checkpoint",
            ));
        }

        Ok(Self {
            global_step,
            epoch,
            sampler_cursor,
            loss_scaler_scale,
            loss_scaler_consecutive_finite,
            rng_states,
            master_weights,
            optimizer: OptimizerStateSnapshot {
                step_count,
                moments,
            },
        })
    }

    pub fn load_readonly(path: &Path) -> CoreResult<Self> {
        let raw = fs::read(path).map_err(|e| CoreError::IoError(e.to_string()))?;
        Self::decode_bytes(&raw)
    }
}

fn unique_sibling_tmp(dst_path: &Path, suffix: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let base_name = dst_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("checkpoint");
    let file_name = format!(".{base_name}.{pid}.{seq}.{suffix}");
    match dst_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

fn durable_write_atomic(tmp_path: &Path, dst_path: &Path, data: &[u8]) -> CoreResult<()> {
    {
        let mut file = fs::File::create(tmp_path).map_err(|e| CoreError::IoError(e.to_string()))?;
        file.write_all(data)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        file.sync_all()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
    }
    fs::rename(tmp_path, dst_path).map_err(|e| CoreError::IoError(e.to_string()))?;
    sync_parent_dir(dst_path)?;
    Ok(())
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> CoreResult<()> {
    if let Some(parent) = path.parent() {
        let dir_path = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let dir = fs::File::open(dir_path).map_err(|e| CoreError::IoError(e.to_string()))?;
        dir.sync_all()
            .map_err(|e| CoreError::IoError(e.to_string()))?;
    }
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> CoreResult<()> {
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_checkpoint(step: u64) -> TrainingCheckpoint {
        let mut master_weights = BTreeMap::new();
        master_weights.insert(ParamId(1), vec![1.25, -0.5, step as f32]);
        let mut moments = BTreeMap::new();
        moments.insert(
            ParamId(1),
            ParamMomentState {
                exp_avg: vec![0.1, 0.2, 0.3],
                exp_avg_sq: vec![0.01, 0.04, 0.09],
            },
        );
        TrainingCheckpoint {
            global_step: step,
            epoch: 2,
            sampler_cursor: 42,
            loss_scaler_scale: 1024.0,
            loss_scaler_consecutive_finite: 7,
            rng_states: [11, 22, 33, 44],
            master_weights,
            optimizer: OptimizerStateSnapshot {
                step_count: step,
                moments,
            },
        }
    }

    #[test]
    fn save_atomic_durably_writes_overwrites_and_cleans_temp_file() {
        let dir = std::env::temp_dir().join(format!(
            "tv_trainer_ckpt_durability_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let ckpt_path = dir.join("latest.ckpt");
        let tmp_path = ckpt_path.with_extension("ckpt.tmp");

        let ckpt_v1 = sample_checkpoint(10);
        ckpt_v1.save_atomic(&ckpt_path).unwrap();
        assert!(!tmp_path.exists());
        assert_eq!(
            TrainingCheckpoint::load_readonly(&ckpt_path).unwrap(),
            ckpt_v1
        );

        let ckpt_v2 = sample_checkpoint(20);
        ckpt_v2.save_atomic(&ckpt_path).unwrap();
        assert!(!tmp_path.exists());
        assert_eq!(
            TrainingCheckpoint::load_readonly(&ckpt_path).unwrap(),
            ckpt_v2
        );

        let missing_dst = dir.join("missing_parent").join("latest.ckpt");
        assert!(ckpt_v2.save_atomic(&missing_dst).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
