//! `tensvode-distillation-offline` — Compressed Top-K + exact residual-mass teacher distribution
//! shard encoder & checksummed streaming reader (`TVTKDST1`).

use tensvode_core_error::{CoreError, CoreResult};

pub const OFFLINE_TEACHER_SHARD_MAGIC: &[u8; 8] = b"TVTKDST1";

#[derive(Clone, Debug, PartialEq)]
pub struct SparseTeacherTargets {
    pub token_ids: Vec<u32>,
    pub log_probs: Vec<f32>,
    pub residual_mass: f32,
}

impl SparseTeacherTargets {
    /// Compresses a single full-vocabulary `[vocab_size]` teacher logit slice at `temperature`
    /// into its Top-K `(token_ids, log_probs)` plus exact residual probability mass $1 - \sum_{i \in K} p_i$.
    pub fn compress_from_logits(
        logits: &[f32],
        top_k: usize,
        temperature: f64,
    ) -> CoreResult<Self> {
        if logits.is_empty() || top_k == 0 || !temperature.is_finite() || temperature <= 0.0 {
            return Err(CoreError::Config(
                "invalid logits/top_k/temperature in SparseTeacherTargets::compress_from_logits",
            ));
        }
        let k = top_k.min(logits.len());
        let inv_t = 1.0 / temperature;
        let max_l = logits
            .iter()
            .map(|&x| f64::from(x) * inv_t)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_exp: f64 = logits
            .iter()
            .map(|&x| (f64::from(x) * inv_t - max_l).exp())
            .sum();
        let lse = max_l + sum_exp.ln();

        let mut indexed: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .map(|(idx, &v)| (idx as u32, f64::from(v) * inv_t - lse))
            .collect();
        // Deterministic descending sort by log_prob (ties broken by ascending token_id)
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut token_ids = Vec::with_capacity(k);
        let mut log_probs = Vec::with_capacity(k);
        let mut kept_mass = 0.0_f64;
        for &(tid, lp) in &indexed[..k] {
            token_ids.push(tid);
            log_probs.push(lp as f32);
            kept_mass += lp.exp();
        }
        let residual_mass = (1.0 - kept_mass).max(0.0) as f32;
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

#[must_use]
pub fn serialize_offline_teacher_shard(records: &[OfflineTeacherRecord]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(OFFLINE_TEACHER_SHARD_MAGIC);
    buf.extend_from_slice(&(records.len() as u32).to_le_bytes());

    for rec in records {
        buf.extend_from_slice(&rec.sample_id.to_le_bytes());
        buf.extend_from_slice(&rec.temperature.to_bits().to_le_bytes());
        buf.extend_from_slice(&(rec.positions.len() as u32).to_le_bytes());
        for pos in &rec.positions {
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
    buf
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
    let mut out = Vec::with_capacity(num_recs);
    for _ in 0..num_recs {
        if off + 16 > payload_end {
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
        let mut positions = Vec::with_capacity(num_pos);
        for _ in 0..num_pos {
            if off + 6 > payload_end {
                return Err(CoreError::ArtifactCorrupted("truncated TVTKDST1 position"));
            }
            let k = u16::from_le_bytes([raw[off], raw[off + 1]]) as usize;
            off += 2;
            let residual_mass = f32::from_bits(read_u32(raw, &mut off, payload_end)?);
            let mut token_ids = Vec::with_capacity(k);
            for _ in 0..k {
                token_ids.push(read_u32(raw, &mut off, payload_end)?);
            }
            let mut log_probs = Vec::with_capacity(k);
            for _ in 0..k {
                log_probs.push(f32::from_bits(read_u32(raw, &mut off, payload_end)?));
            }
            positions.push(SparseTeacherTargets {
                token_ids,
                log_probs,
                residual_mass,
            });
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
    if *off + 4 > end {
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
        let bytes = serialize_offline_teacher_shard(std::slice::from_ref(&rec));
        let loaded = deserialize_offline_teacher_shard(&bytes).unwrap();
        assert_eq!(loaded, vec![rec]);
    }
}
