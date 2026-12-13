//! `tensvode-finetune-adapter` — Multi-LoRA / DoRA adapter bundle packaging, SHA-256 base-model
//! cryptographic binding, and binary serialization (`TVADAPT1`).

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_finetune_lora::LoraBranch;
use tensvode_loader_manifest::hex_encode;
use tensvode_loader_manifest::sha2::sha256;

pub const ADAPTER_BUNDLE_MAGIC: &[u8; 8] = b"TVADAPT1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterDescriptor {
    pub adapter_id: String,
    pub target_base_arch: String,
    pub rank: usize,
}

pub fn verify_adapter_compatibility(desc: &AdapterDescriptor, active_arch: &str) -> CoreResult<()> {
    if desc.target_base_arch != active_arch {
        return Err(CoreError::Config(
            "LoRA adapter architecture mismatch with base model",
        ));
    }
    if desc.rank == 0 {
        return Err(CoreError::Config("LoRA adapter rank must be >= 1"));
    }
    Ok(())
}

/// Self-contained adapter artifact binding module-keyed `LoraBranch` tensors strictly to both
/// `target_base_arch` AND `base_model_sha256_hex` so stale adapters cannot silently load onto a wrong checkpoint!
#[derive(Clone, Debug)]
pub struct BoundAdapterPackage {
    pub descriptor: AdapterDescriptor,
    pub base_model_sha256_hex: String,
    pub module_branches: BTreeMap<String, (usize, usize, LoraBranch)>,
}

impl BoundAdapterPackage {
    #[must_use]
    pub fn compute_base_digest_hex(base_bytes: &[u8]) -> String {
        hex_encode(&sha256(base_bytes))
    }

    pub fn verify_against_base(
        &self,
        active_arch: &str,
        active_base_sha256_hex: &str,
    ) -> CoreResult<()> {
        verify_adapter_compatibility(&self.descriptor, active_arch)?;
        if self.base_model_sha256_hex != active_base_sha256_hex {
            return Err(CoreError::ArtifactVerify(
                "LoRA adapter base_model_sha256_hex mismatch with loaded base model",
            ));
        }
        for (in_f, out_f, br) in self.module_branches.values() {
            if br.lora_a.len() != (*in_f) * br.rank || br.lora_b.len() != br.rank * (*out_f) {
                return Err(CoreError::InvalidLayout(
                    "adapter module A/B tensor shape mismatch",
                ));
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(ADAPTER_BUNDLE_MAGIC);
        write_str(&mut buf, &self.descriptor.adapter_id);
        write_str(&mut buf, &self.descriptor.target_base_arch);
        buf.extend_from_slice(&(self.descriptor.rank as u32).to_le_bytes());
        write_str(&mut buf, &self.base_model_sha256_hex);
        buf.extend_from_slice(&(self.module_branches.len() as u32).to_le_bytes());

        for (mod_name, (in_f, out_f, br)) in &self.module_branches {
            write_str(&mut buf, mod_name);
            buf.extend_from_slice(&(*in_f as u32).to_le_bytes());
            buf.extend_from_slice(&(*out_f as u32).to_le_bytes());
            buf.extend_from_slice(&(br.rank as u32).to_le_bytes());
            buf.extend_from_slice(&br.scaling.to_bits().to_le_bytes());
            for &v in &br.lora_a {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            for &v in &br.lora_b {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
            match &br.dora_magnitude {
                Some(mag) => {
                    buf.push(1_u8);
                    for &m in mag {
                        buf.extend_from_slice(&m.to_bits().to_le_bytes());
                    }
                }
                None => buf.push(0_u8),
            }
        }
        let digest = sha256(&buf);
        buf.extend_from_slice(&digest);
        buf
    }

    pub fn from_bytes(raw: &[u8]) -> CoreResult<Self> {
        if raw.len() < 48 || &raw[..8] != ADAPTER_BUNDLE_MAGIC {
            return Err(CoreError::ArtifactCorrupted("invalid TVADAPT1 header"));
        }
        let payload_end = raw.len() - 32;
        if sha256(&raw[..payload_end]) != raw[payload_end..] {
            return Err(CoreError::ArtifactCorrupted(
                "TVADAPT1 SHA-256 trailer mismatch",
            ));
        }
        let mut pos = 8_usize;
        let adapter_id = read_str(raw, &mut pos, payload_end)?;
        let target_base_arch = read_str(raw, &mut pos, payload_end)?;
        let rank = read_u32(raw, &mut pos, payload_end)? as usize;
        let base_model_sha256_hex = read_str(raw, &mut pos, payload_end)?;
        let num_mods = read_u32(raw, &mut pos, payload_end)? as usize;

        let mut module_branches = BTreeMap::new();
        for _ in 0..num_mods {
            let mod_name = read_str(raw, &mut pos, payload_end)?;
            let in_f = read_u32(raw, &mut pos, payload_end)? as usize;
            let out_f = read_u32(raw, &mut pos, payload_end)? as usize;
            let br_rank = read_u32(raw, &mut pos, payload_end)? as usize;
            let scaling = f32::from_bits(read_u32(raw, &mut pos, payload_end)?);
            let a_len = in_f
                .checked_mul(br_rank)
                .ok_or(CoreError::ArtifactCorrupted("lora_a size overflow"))?;
            let b_len = br_rank
                .checked_mul(out_f)
                .ok_or(CoreError::ArtifactCorrupted("lora_b size overflow"))?;
            let mut lora_a = Vec::with_capacity(a_len);
            for _ in 0..a_len {
                lora_a.push(f32::from_bits(read_u32(raw, &mut pos, payload_end)?));
            }
            let mut lora_b = Vec::with_capacity(b_len);
            for _ in 0..b_len {
                lora_b.push(f32::from_bits(read_u32(raw, &mut pos, payload_end)?));
            }
            if pos >= payload_end {
                return Err(CoreError::ArtifactCorrupted("missing DoRA flag byte"));
            }
            let has_dora = raw[pos] == 1;
            pos += 1;
            let dora_magnitude = if has_dora {
                let mut m = Vec::with_capacity(out_f);
                for _ in 0..out_f {
                    m.push(f32::from_bits(read_u32(raw, &mut pos, payload_end)?));
                }
                Some(m)
            } else {
                None
            };
            let mut br = LoraBranch::new(&adapter_id, br_rank, scaling, lora_a, lora_b);
            br.dora_magnitude = dora_magnitude;
            module_branches.insert(mod_name, (in_f, out_f, br));
        }

        Ok(Self {
            descriptor: AdapterDescriptor {
                adapter_id,
                target_base_arch,
                rank,
            },
            base_model_sha256_hex,
            module_branches,
        })
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn read_u32(raw: &[u8], pos: &mut usize, end: usize) -> CoreResult<u32> {
    if *pos + 4 > end {
        return Err(CoreError::ArtifactCorrupted("truncated u32 in TVADAPT1"));
    }
    let v = u32::from_le_bytes([raw[*pos], raw[*pos + 1], raw[*pos + 2], raw[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_str(raw: &[u8], pos: &mut usize, end: usize) -> CoreResult<String> {
    let len = read_u32(raw, pos, end)? as usize;
    if *pos + len > end {
        return Err(CoreError::ArtifactCorrupted("truncated string in TVADAPT1"));
    }
    let s = std::str::from_utf8(&raw[*pos..*pos + len])
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in TVADAPT1"))?
        .to_string();
    *pos += len;
    Ok(s)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn adapter_package_enforces_base_model_sha256_binding_and_roundtrips_sha256_checked_binary() {
        let base_sha = BoundAdapterPackage::compute_base_digest_hex(b"tier0-weights-v1");
        let mut mods = BTreeMap::new();
        let mut br = LoraBranch::new("waf-sqli", 2, 2.0, vec![0.1; 8], vec![0.0; 6]);
        br.dora_magnitude = Some(vec![1.0, 1.0, 1.0]);
        mods.insert("blk.0.q_proj".to_string(), (4, 3, br));

        let pkg = BoundAdapterPackage {
            descriptor: AdapterDescriptor {
                adapter_id: "waf-sqli".to_string(),
                target_base_arch: "tv-micro-sec-hybrid".to_string(),
                rank: 2,
            },
            base_model_sha256_hex: base_sha.clone(),
            module_branches: mods,
        };
        let bytes = pkg.to_bytes();
        let loaded = BoundAdapterPackage::from_bytes(&bytes).unwrap();
        loaded
            .verify_against_base("tv-micro-sec-hybrid", &base_sha)
            .unwrap();
        assert!(
            loaded
                .verify_against_base("tv-micro-sec-hybrid", "0000deadbeef")
                .is_err()
        );
    }
}
