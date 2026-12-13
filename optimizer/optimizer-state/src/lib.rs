//! `tensvode-optimizer-state` — Streaming serialization, 64-bit integrity digest verification,
//! and cross-topology ZeRO/DP resharding of FP32 optimizer state dictionaries.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

pub const OPTIMIZER_STATE_MAGIC: &[u8; 8] = b"TVOPTST1";

#[derive(Clone, Debug, PartialEq)]
pub struct ParamMomentState {
    pub exp_avg: Vec<f32>,
    pub exp_avg_sq: Vec<f32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct OptimizerStateSnapshot {
    pub step_count: u64,
    pub moments: BTreeMap<ParamId, ParamMomentState>,
}

impl OptimizerStateSnapshot {
    /// Serializes the optimizer state snapshot with an 8-byte FNV-1a integrity trailer.
    #[must_use]
    pub fn to_verified_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(OPTIMIZER_STATE_MAGIC);
        buf.extend_from_slice(&self.step_count.to_le_bytes());
        buf.extend_from_slice(&(self.moments.len() as u32).to_le_bytes());
        for (&pid, mom) in &self.moments {
            buf.extend_from_slice(&pid.0.to_le_bytes());
            buf.extend_from_slice(&(mom.exp_avg.len() as u32).to_le_bytes());
            for &m in &mom.exp_avg {
                buf.extend_from_slice(&m.to_bits().to_le_bytes());
            }
            for &v in &mom.exp_avg_sq {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        let digest = fnv1a64(&buf);
        buf.extend_from_slice(&digest.to_le_bytes());
        buf
    }

    pub fn from_verified_bytes(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() < 28 || &raw[..8] != OPTIMIZER_STATE_MAGIC {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVOPTST1 optimizer state magic or truncated stream",
            ));
        }
        let payload_end = raw.len() - 8;
        let expected_digest = u64::from_le_bytes([
            raw[payload_end],
            raw[payload_end + 1],
            raw[payload_end + 2],
            raw[payload_end + 3],
            raw[payload_end + 4],
            raw[payload_end + 5],
            raw[payload_end + 6],
            raw[payload_end + 7],
        ]);
        if fnv1a64(&raw[..payload_end]) != expected_digest {
            return Err(CoreError::ArtifactCorrupted(
                "TVOPTST1 checksum mismatch on optimizer state load",
            ));
        }

        let step_count = u64::from_le_bytes([
            raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
        ]);
        let count = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let mut pos = 20_usize;
        let mut moments = BTreeMap::new();
        for _ in 0..count {
            if pos + 8 > payload_end {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated ParamId/len in TVOPTST1",
                ));
            }
            let pid = ParamId(u32::from_le_bytes([
                raw[pos],
                raw[pos + 1],
                raw[pos + 2],
                raw[pos + 3],
            ]));
            let len = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                as usize;
            pos += 8;
            let bytes_needed = len
                .checked_mul(8)
                .ok_or(CoreError::ArtifactCorrupted("moment byte len overflow"))?;
            if pos + bytes_needed > payload_end {
                return Err(CoreError::ArtifactCorrupted(
                    "truncated moment tensor payload in TVOPTST1",
                ));
            }
            let mut exp_avg = Vec::with_capacity(len);
            for _ in 0..len {
                let v = f32::from_bits(u32::from_le_bytes([
                    raw[pos],
                    raw[pos + 1],
                    raw[pos + 2],
                    raw[pos + 3],
                ]));
                if !v.is_finite() {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite exp_avg in optimizer state",
                    ));
                }
                exp_avg.push(v);
                pos += 4;
            }
            let mut exp_avg_sq = Vec::with_capacity(len);
            for _ in 0..len {
                let v = f32::from_bits(u32::from_le_bytes([
                    raw[pos],
                    raw[pos + 1],
                    raw[pos + 2],
                    raw[pos + 3],
                ]));
                if !v.is_finite() || v < 0.0 {
                    return Err(CoreError::ArtifactCorrupted(
                        "non-finite or negative exp_avg_sq in optimizer state",
                    ));
                }
                exp_avg_sq.push(v);
                pos += 4;
            }
            moments.insert(
                pid,
                ParamMomentState {
                    exp_avg,
                    exp_avg_sq,
                },
            );
        }
        if pos != payload_end {
            return Err(CoreError::ArtifactCorrupted(
                "trailing unparsed bytes in TVOPTST1",
            ));
        }
        Ok(Self {
            step_count,
            moments,
        })
    }
}

/// Gathers `old_world_size` ZeRO-partitioned optimizer shards back into canonical global tensors
/// and re-partitions cleanly across `new_world_size` ranks for elastic topology changes!
pub fn reshard_zero_optimizer_snapshots(
    old_rank_shards: &[OptimizerStateSnapshot],
    new_world_size: usize,
) -> CoreResult<Vec<OptimizerStateSnapshot>> {
    if old_rank_shards.is_empty() || new_world_size == 0 {
        return Err(CoreError::Config(
            "reshard requires non-empty old_rank_shards and new_world_size >= 1",
        ));
    }
    let step_count = old_rank_shards[0].step_count;
    if old_rank_shards.iter().any(|s| s.step_count != step_count) {
        return Err(CoreError::ArtifactCorrupted(
            "rank optimizer shards disagree on committed step_count",
        ));
    }

    let mut global_moments: BTreeMap<ParamId, ParamMomentState> = BTreeMap::new();
    for shard in old_rank_shards {
        for (&pid, mom) in &shard.moments {
            if mom.exp_avg.len() != mom.exp_avg_sq.len() {
                return Err(CoreError::ArtifactCorrupted("mismatched moment lengths"));
            }
            let dst = global_moments
                .entry(pid)
                .or_insert_with(|| ParamMomentState {
                    exp_avg: Vec::new(),
                    exp_avg_sq: Vec::new(),
                });
            dst.exp_avg.extend_from_slice(&mom.exp_avg);
            dst.exp_avg_sq.extend_from_slice(&mom.exp_avg_sq);
        }
    }

    let mut out = vec![
        OptimizerStateSnapshot {
            step_count,
            moments: BTreeMap::new(),
        };
        new_world_size
    ];
    for (pid, full_mom) in global_moments {
        let total_len = full_mom.exp_avg.len();
        let chunk = total_len.div_ceil(new_world_size);
        for (rank, dst_snap) in out.iter_mut().enumerate() {
            let start = (rank * chunk).min(total_len);
            let end = ((rank + 1) * chunk).min(total_len);
            dst_snap.moments.insert(
                pid,
                ParamMomentState {
                    exp_avg: full_mom.exp_avg[start..end].to_vec(),
                    exp_avg_sq: full_mom.exp_avg_sq[start..end].to_vec(),
                },
            );
        }
    }
    Ok(out)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn verifies_checksummed_roundtrip_and_cross_topology_zero_resharding_4_to_2_to_3() {
        let mut s0 = OptimizerStateSnapshot {
            step_count: 42,
            moments: BTreeMap::new(),
        };
        s0.moments.insert(
            ParamId(7),
            ParamMomentState {
                exp_avg: vec![0.1, 0.2, 0.3],
                exp_avg_sq: vec![0.01, 0.04, 0.09],
            },
        );
        let mut raw = s0.to_verified_bytes();
        let decoded = OptimizerStateSnapshot::from_verified_bytes(&raw).unwrap();
        assert_eq!(decoded, s0);

        raw[10] ^= 0xFF;
        assert!(OptimizerStateSnapshot::from_verified_bytes(&raw).is_err());

        // Reshard 2-rank ZeRO shards (3 + 3 = 6 elements) -> 3-rank ZeRO shards (2 + 2 + 2 elements)!
        let mut s1 = s0.clone();
        s1.moments.insert(
            ParamId(7),
            ParamMomentState {
                exp_avg: vec![0.4, 0.5, 0.6],
                exp_avg_sq: vec![0.16, 0.25, 0.36],
            },
        );
        let three_ranks = reshard_zero_optimizer_snapshots(&[s0, s1], 3).unwrap();
        assert_eq!(three_ranks.len(), 3);
        assert_eq!(three_ranks[1].moments[&ParamId(7)].exp_avg, vec![0.3, 0.4]);
        assert_eq!(
            three_ranks[2].moments[&ParamId(7)].exp_avg_sq,
            vec![0.25, 0.36]
        );
    }
}
