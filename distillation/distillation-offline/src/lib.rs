// Modified for the Tensvode 0.4 audit draft, 2026-12-15. Unreleased. See the accompanying patches.
//! `tensvode-distillation-offline` — Compressed Top-K + residual-mass teacher distribution
//! shard encoder & checksummed reader (`TVTKDST1` & signed `TVTKDST2`).

pub mod teacher_shard;
pub use teacher_shard::{
    MAX_TOPK_V2, TEACHER_SHARD_V2_MAGIC, TeacherPositionTargetV2, TeacherShardV2,
    TeacherShardV2Record, TeacherTargetMode, evaluate_offline_position_kl_and_grad, hex_lower,
    sha256_bytes,
};

use tensvode_core_error::{CoreError, CoreResult};

pub const OFFLINE_TEACHER_SHARD_MAGIC: &[u8; 8] = b"TVTKDST1";

#[derive(Clone, Debug, PartialEq)]
pub struct SparseTeacherTargets {
    pub token_ids: Vec<u32>,
    pub log_probs: Vec<f32>,
    pub residual_mass: f32,
}

impl SparseTeacherTargets {
    /// Encode the Top-K log probabilities and pooled tail, rounded to TVTKDST1 f32.
    pub fn compress_from_logits(
        logits: &[f32],
        top_k: usize,
        temperature: f64,
    ) -> CoreResult<Self> {
        if logits.is_empty()
            || logits.iter().any(|x| !x.is_finite())
            || u32::try_from(logits.len() - 1).is_err()
            || top_k == 0
            || !temperature.is_finite()
            || temperature <= 0.0
        {
            return Err(CoreError::Config(
                "invalid teacher logits, top_k or temperature",
            ));
        }
        let k = top_k.min(logits.len());
        if u16::try_from(k).is_err() {
            return Err(CoreError::Config("TVTKDST1 cannot encode K > 65535"));
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let centered = |x: f32| (f64::from(x) - f64::from(max_l)) / temperature;
        let log_sum = logits.iter().map(|&x| centered(x).exp()).sum::<f64>().ln();
        let mut indexed: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .map(|(idx, &v)| (idx as u32, centered(v) - log_sum))
            .collect();
        // Deterministic descending sort by log_prob (ties broken by ascending token_id)
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut token_ids = Vec::with_capacity(k);
        let mut log_probs = Vec::with_capacity(k);
        for &(tid, lp) in &indexed[..k] {
            if !(lp as f32).is_finite() {
                return Err(CoreError::Config(
                    "teacher log probability exceeds TVTKDST1 range",
                ));
            }
            token_ids.push(tid);
            log_probs.push(lp as f32);
        }
        // Sum the excluded probabilities directly. 1 - kept_mass can round to zero.
        let residual_mass = indexed[k..].iter().map(|(_, lp)| lp.exp()).sum::<f64>() as f32;
        Ok(Self {
            token_ids,
            log_probs,
            residual_mass,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OfflineTeacherRecord {
    pub sample_id: u64,
    pub temperature: f32,
    pub positions: Vec<SparseTeacherTargets>,
}

// TVTKDST1 omits vocabulary size, so token range checks require a separate model binding.
fn valid_target(target: &SparseTeacherTargets) -> bool {
    let k = target.token_ids.len();
    if k == 0
        || k != target.log_probs.len()
        || u16::try_from(k).is_err()
        || !(0.0..=1.0).contains(&target.residual_mass)
    {
        return false;
    }
    let mut ids = std::collections::HashSet::with_capacity(k);
    let mut total = f64::from(target.residual_mass);
    for (&id, &lp) in target.token_ids.iter().zip(&target.log_probs) {
        if !ids.insert(id) || !lp.is_finite() || lp > 0.0 {
            return false;
        }
        total += f64::from(lp).exp();
    }
    // Rounding the stored log probabilities and residual to f32 changes their sum.
    (total - 1.0).abs() <= 1.0e-6
}

/// Write the original TVTKDST1 layout. Reject invalid records before returning bytes.
pub fn serialize_offline_teacher_shard(records: &[OfflineTeacherRecord]) -> CoreResult<Vec<u8>> {
    let mut buf = Vec::new();
    buf.extend_from_slice(OFFLINE_TEACHER_SHARD_MAGIC);
    let count = u32::try_from(records.len())
        .map_err(|_| CoreError::InvalidLayout("too many teacher records"))?;
    buf.extend_from_slice(&count.to_le_bytes());

    for rec in records {
        if !rec.temperature.is_finite() || rec.temperature <= 0.0 {
            return Err(CoreError::InvalidLayout("invalid teacher temperature"));
        }
        let positions = u32::try_from(rec.positions.len())
            .map_err(|_| CoreError::InvalidLayout("too many teacher positions"))?;
        buf.extend_from_slice(&rec.sample_id.to_le_bytes());
        buf.extend_from_slice(&rec.temperature.to_bits().to_le_bytes());
        buf.extend_from_slice(&positions.to_le_bytes());
        for pos in &rec.positions {
            if !valid_target(pos) {
                return Err(CoreError::InvalidLayout("invalid TVTKDST1 target"));
            }
            buf.extend_from_slice(&(pos.token_ids.len() as u16).to_le_bytes());
            buf.extend_from_slice(&pos.residual_mass.to_bits().to_le_bytes());
            for &tid in &pos.token_ids {
                buf.extend_from_slice(&tid.to_le_bytes());
            }
            for &lp in &pos.log_probs {
                buf.extend_from_slice(&lp.to_bits().to_le_bytes());
            }
        }
    }
    let crc = fnv1a64(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(buf)
}

pub fn deserialize_offline_teacher_shard(raw: &[u8]) -> CoreResult<Vec<OfflineTeacherRecord>> {
    if raw.len() < 20 || &raw[..8] != OFFLINE_TEACHER_SHARD_MAGIC {
        return Err(CoreError::ArtifactCorrupted("invalid TVTKDST1 header"));
    }
    let payload_end = raw.len() - 8;
    let stored_crc = u64::from_le_bytes([
        raw[payload_end],
        raw[payload_end + 1],
        raw[payload_end + 2],
        raw[payload_end + 3],
        raw[payload_end + 4],
        raw[payload_end + 5],
        raw[payload_end + 6],
        raw[payload_end + 7],
    ]);
    if fnv1a64(&raw[..payload_end]) != stored_crc {
        return Err(CoreError::ArtifactCorrupted("TVTKDST1 checksum mismatch"));
    }

    let mut off = 8_usize;
    let num_recs = read_u32(raw, &mut off, payload_end)? as usize;
    if num_recs > (payload_end - off) / 16 {
        return Err(CoreError::ArtifactCorrupted(
            "impossible TVTKDST1 record count",
        ));
    }
    let mut out = Vec::with_capacity(num_recs);
    for _ in 0..num_recs {
        if payload_end - off < 16 {
            return Err(CoreError::ArtifactCorrupted("truncated TVTKDST1 record"));
        }
        let sample_id = u64::from_le_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]);
        off += 8;
        let temperature = f32::from_bits(read_u32(raw, &mut off, payload_end)?);
        let num_pos = read_u32(raw, &mut off, payload_end)? as usize;
        // Each accepted position has at least one (id, log_prob) pair.
        if !temperature.is_finite() || temperature <= 0.0 || num_pos > (payload_end - off) / 14 {
            return Err(CoreError::ArtifactCorrupted(
                "invalid TVTKDST1 temperature or position count",
            ));
        }
        let mut positions = Vec::with_capacity(num_pos);
        for _ in 0..num_pos {
            if payload_end - off < 6 {
                return Err(CoreError::ArtifactCorrupted("truncated TVTKDST1 position"));
            }
            let k = u16::from_le_bytes([raw[off], raw[off + 1]]) as usize;
            off += 2;
            let residual_mass = f32::from_bits(read_u32(raw, &mut off, payload_end)?);
            if k == 0 || k > (payload_end - off) / 8 {
                return Err(CoreError::ArtifactCorrupted("invalid TVTKDST1 K"));
            }
            let mut token_ids = Vec::with_capacity(k);
            for _ in 0..k {
                token_ids.push(read_u32(raw, &mut off, payload_end)?);
            }
            let mut log_probs = Vec::with_capacity(k);
            for _ in 0..k {
                log_probs.push(f32::from_bits(read_u32(raw, &mut off, payload_end)?));
            }
            let target = SparseTeacherTargets {
                token_ids,
                log_probs,
                residual_mass,
            };
            if !valid_target(&target) {
                return Err(CoreError::ArtifactCorrupted("invalid TVTKDST1 target"));
            }
            positions.push(target);
        }
        out.push(OfflineTeacherRecord {
            sample_id,
            temperature,
            positions,
        });
    }
    if off != payload_end {
        return Err(CoreError::ArtifactCorrupted(
            "trailing unparsed bytes in TVTKDST1",
        ));
    }
    Ok(out)
}

fn read_u32(raw: &[u8], off: &mut usize, end: usize) -> CoreResult<u32> {
    if end - *off < 4 {
        return Err(CoreError::ArtifactCorrupted("truncated u32 in TVTKDST1"));
    }
    let v = u32::from_le_bytes([raw[*off], raw[*off + 1], raw[*off + 2], raw[*off + 3]]);
    *off += 4;
    Ok(v)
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
    fn offline_topk_teacher_shard_conserves_probability_mass_and_roundtrips_binary() {
        let logits = vec![4.0_f32, 2.5, 1.0, -1.0, -2.0, -3.0];
        let sp = SparseTeacherTargets::compress_from_logits(&logits, 2, 1.5).unwrap();
        assert_eq!(sp.token_ids, vec![0, 1]);
        let top2_mass: f32 = sp.log_probs.iter().map(|lp| lp.exp()).sum();
        assert!((top2_mass + sp.residual_mass - 1.0).abs() < 1e-6);

        let rec = OfflineTeacherRecord {
            sample_id: 88,
            temperature: 1.5,
            positions: vec![sp],
        };
        let bytes = serialize_offline_teacher_shard(std::slice::from_ref(&rec)).unwrap();
        let loaded = deserialize_offline_teacher_shard(&bytes).unwrap();
        assert_eq!(loaded, vec![rec]);
    }

    fn record(target: SparseTeacherTargets) -> OfflineTeacherRecord {
        OfflineTeacherRecord {
            sample_id: 42,
            temperature: 1.,
            positions: vec![target],
        }
    }

    #[test]
    fn tvtkdst1_k_boundary_and_manual_overflow() {
        let compress = SparseTeacherTargets::compress_from_logits;
        let logits = vec![0.0; 65_536];
        let target = compress(&logits, 65_535, 1.0).unwrap();
        let bytes = serialize_offline_teacher_shard(&[record(target.clone())]).unwrap();
        assert_eq!(
            deserialize_offline_teacher_shard(&bytes).unwrap()[0].positions[0],
            target
        );
        assert!(compress(&logits, 65_536, 1.0).is_err());
        let mut invalid = target;
        invalid.token_ids.push(65_535);
        invalid.log_probs.push(invalid.log_probs[0]);
        invalid.residual_mass = 0.0;
        assert!(serialize_offline_teacher_shard(&[record(invalid)]).is_err());
    }

    #[test]
    fn tiny_tail_and_non_finite_inputs() {
        let compress = SparseTeacherTargets::compress_from_logits;
        let t = compress(&[50., 0.], 1, 1.).unwrap();
        assert_eq!(t.residual_mass, (-50.0_f64).exp() as f32);
        assert!(compress(&[f32::NAN, 0.], 1, 1.).is_err());
        assert!(compress(&[0., 1.], 1, f64::INFINITY).is_err());
        let mut rec = record(t);
        rec.temperature = f32::NAN;
        assert!(serialize_offline_teacher_shard(std::slice::from_ref(&rec)).is_err());
        rec.temperature = 1.;
        rec.positions[0].log_probs.clear();
        assert!(serialize_offline_teacher_shard(&[rec]).is_err());
    }

    #[test]
    fn valid_checksum_does_not_override_payload_validation() {
        let t = SparseTeacherTargets::compress_from_logits(&[0., 0.], 2, 1.).unwrap();
        let raw = serialize_offline_teacher_shard(&[record(t.clone())]).unwrap();
        // Rewrite one wire field at a time and refresh the original FNV checksum.
        for (offset, value) in [
            (8, u32::MAX),
            (20, f32::NAN.to_bits()),
            (24, u32::MAX),
            (30, 0.8f32.to_bits()),
            (38, 0),
            (42, f32::NAN.to_bits()),
        ] {
            let mut changed = raw[..raw.len() - 8].to_vec();
            changed[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            changed.extend_from_slice(&fnv1a64(&changed).to_le_bytes());
            assert!(
                deserialize_offline_teacher_shard(&changed).is_err(),
                "offset {offset}"
            );
        }
        let mut invalid = t;
        invalid.token_ids[1] = invalid.token_ids[0];
        assert!(serialize_offline_teacher_shard(&[record(invalid)]).is_err());
    }
}
