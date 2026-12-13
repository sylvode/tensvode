//! `tensvode-trainer-checkpoint` — Atomic `write_temp + rename` training checkpointing of
//! FP32 master weights, AdamW moments, AMP loss scaler, sampler cursor, and purpose-separated
//! `TrainerRngSuite` enabling byte-exact `N -> N+10` deterministic resume.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use tensvode_core_error::{CoreError, CoreResult};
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

    pub fn save_atomic(&self, dst_path: &Path) -> CoreResult<()> {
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

        let tmp = dst_path.with_extension("ckpt.tmp");
        durable_write_atomic(&tmp, dst_path, &buf)?;
        Ok(())
    }

    pub fn load_readonly(path: &Path) -> CoreResult<Self> {
        let raw = fs::read(path).map_err(|e| CoreError::IoError(e.to_string()))?;
        if raw.len() < 84 || &raw[..8] != b"TVCKPT16" {
            return Err(CoreError::ArtifactCorrupted("invalid TVCKPT16 header"));
        }
        let mut pos = 8_usize;
        let read_u64 = |p: &mut usize| -> CoreResult<u64> {
            if *p + 8 > raw.len() {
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
            *p += 8;
            Ok(v)
        };
        let read_u32 = |p: &mut usize| -> CoreResult<u32> {
            if *p + 4 > raw.len() {
                return Err(CoreError::ArtifactCorrupted("truncated u32 in checkpoint"));
            }
            let v = u32::from_le_bytes([raw[*p], raw[*p + 1], raw[*p + 2], raw[*p + 3]]);
            *p += 4;
            Ok(v)
        };

        let global_step = read_u64(&mut pos)?;
        let epoch = read_u64(&mut pos)?;
        let sampler_cursor = read_u64(&mut pos)? as usize;
        let loss_scaler_scale = f64::from_bits(read_u64(&mut pos)?);
        let loss_scaler_consecutive_finite = read_u64(&mut pos)?;
        let rng_states = [
            read_u64(&mut pos)?,
            read_u64(&mut pos)?,
            read_u64(&mut pos)?,
            read_u64(&mut pos)?,
        ];

        let nw = read_u32(&mut pos)? as usize;
        let mut master_weights = BTreeMap::new();
        for _ in 0..nw {
            let pid = ParamId(read_u32(&mut pos)?);
            let len = read_u32(&mut pos)? as usize;
            let mut vec = Vec::with_capacity(len);
            for _ in 0..len {
                vec.push(f32::from_bits(read_u32(&mut pos)?));
            }
            master_weights.insert(pid, vec);
        }

        let step_count = read_u64(&mut pos)?;
        let nm = read_u32(&mut pos)? as usize;
        let mut moments = BTreeMap::new();
        for _ in 0..nm {
            let pid = ParamId(read_u32(&mut pos)?);
            let len = read_u32(&mut pos)? as usize;
            let mut exp_avg = Vec::with_capacity(len);
            let mut exp_avg_sq = Vec::with_capacity(len);
            for _ in 0..len {
                exp_avg.push(f32::from_bits(read_u32(&mut pos)?));
            }
            for _ in 0..len {
                exp_avg_sq.push(f32::from_bits(read_u32(&mut pos)?));
            }
            moments.insert(
                pid,
                ParamMomentState {
                    exp_avg,
                    exp_avg_sq,
                },
            );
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
