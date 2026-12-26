//! `CandidateStagingStore` supporting `RamBounded` (`12 * U` budget) and `SsdBounded`
//! (free-space, write-amplification, and per-chunk SHA-256 verification), with atomic CAS
//! `commit_candidate_version` (`v -> v + 1`) and rollback `discard_candidates` (`D11`, `§7.4`, `§8.2`, `V05`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::ParamId;
use tensvode_model_ir::sha256_hex;
use tensvode_optimizer_adamw::{AdamWMoments, StagedParamUpdate};

use crate::admission::{checked_add_u64, checked_mul_u64};
use crate::host::VersionedHostStore;

const CANDIDATE_CHUNK_MAGIC: &[u8; 8] = b"TVCAND01";

/// Physical staging backend policy for uncommitted `(next_w, next_m, next_v)` candidates (`§7.4`).
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateBackendPolicy {
    /// Holds staged `(next_w, next_m, next_v)` in host RAM under a strict `12 * U` byte ceiling.
    RamBounded { max_bytes: u64 },
    /// Stages each parameter's `(next_w, next_m, next_v)` chunk to SSD after checking free space,
    /// block-aligned write amplification factor, and per-chunk SHA-256 integrity.
    SsdBounded {
        dir: PathBuf,
        max_bytes: u64,
        available_free_bytes: u64,
        max_write_amplification: f64,
        block_align_bytes: u64,
    },
}

impl CandidateBackendPolicy {
    pub fn validate(&self) -> CoreResult<()> {
        match self {
            Self::RamBounded { max_bytes } => {
                if *max_bytes == 0 {
                    return Err(CoreError::Config("RamBounded max_bytes must be > 0"));
                }
            }
            Self::SsdBounded {
                max_bytes,
                available_free_bytes,
                max_write_amplification,
                block_align_bytes,
                ..
            } => {
                if *max_bytes == 0
                    || *available_free_bytes == 0
                    || !max_write_amplification.is_finite()
                    || *max_write_amplification < 1.0
                    || *block_align_bytes == 0
                {
                    return Err(CoreError::Config("invalid SsdBounded staging parameters"));
                }
            }
        }
        Ok(())
    }
}

/// Verified metadata for a single staged parameter candidate chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateChunkMeta {
    pub param_id: ParamId,
    pub base_version: u64,
    pub target_version: u64,
    pub numel: usize,
    pub logical_12u_bytes: u64,
    pub physical_written_bytes: u64,
    pub sha256_hex: String,
}

/// Verified candidate batch returned when `v -> v + 1` commits.
#[derive(Clone, Debug, PartialEq)]
pub struct CommittedCandidateBatch {
    pub committed_version: u64,
    pub updates: BTreeMap<ParamId, StagedParamUpdate>,
}

fn validate_staged_param_update(upd: &StagedParamUpdate) -> CoreResult<u64> {
    let len = upd.next_weights.len();
    if len == 0 {
        return Err(CoreError::InvalidLayout(
            "StagedParamUpdate cannot have empty next_weights",
        ));
    }
    if upd.next_moments.m.len() != len || upd.next_moments.v.len() != len {
        return Err(CoreError::InvalidLayout(
            "StagedParamUpdate weight and moment lengths mismatch",
        ));
    }
    if upd.next_weights.iter().any(|w| !w.is_finite())
        || upd.next_moments.m.iter().any(|m| !m.is_finite())
        || upd
            .next_moments
            .v
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(CoreError::NumericalFault(
            "StagedParamUpdate contains NaN, Inf, or negative second moment v",
        ));
    }
    let len_u64 = u64::try_from(len)
        .map_err(|_| CoreError::ResourceExhausted("StagedParamUpdate numel u64 overflow"))?;
    checked_mul_u64(len_u64, 12, "12 * U candidate chunk byte overflow")
}

fn encode_candidate_chunk(
    base_version: u64,
    target_version: u64,
    upd: &StagedParamUpdate,
) -> CoreResult<Vec<u8>> {
    let logical_bytes = validate_staged_param_update(upd)?;
    let header_len: usize = 8 + 4 + 8 + 8 + 8;
    let payload_usize = usize::try_from(logical_bytes)
        .map_err(|_| CoreError::ResourceExhausted("candidate chunk usize overflow"))?;
    let total = header_len
        .checked_add(payload_usize)
        .ok_or(CoreError::ResourceExhausted(
            "candidate chunk buffer overflow",
        ))?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(CANDIDATE_CHUNK_MAGIC);
    out.extend_from_slice(&upd.param_id.0.to_le_bytes());
    out.extend_from_slice(&base_version.to_le_bytes());
    out.extend_from_slice(&target_version.to_le_bytes());
    out.extend_from_slice(&(upd.next_weights.len() as u64).to_le_bytes());
    for &w in &upd.next_weights {
        out.extend_from_slice(&w.to_bits().to_le_bytes());
    }
    for &m in &upd.next_moments.m {
        out.extend_from_slice(&m.to_bits().to_le_bytes());
    }
    for &v in &upd.next_moments.v {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    Ok(out)
}

fn decode_candidate_chunk(
    raw: &[u8],
    expected_pid: ParamId,
    expected_base: u64,
    expected_target: u64,
    expected_numel: usize,
) -> CoreResult<StagedParamUpdate> {
    let header_len: usize = 8 + 4 + 8 + 8 + 8;
    if raw.len() < header_len || &raw[..8] != CANDIDATE_CHUNK_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid candidate chunk magic",
        ));
    }
    let pid = ParamId(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]));
    let base_v = u64::from_le_bytes([
        raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
    ]);
    let target_v = u64::from_le_bytes([
        raw[20], raw[21], raw[22], raw[23], raw[24], raw[25], raw[26], raw[27],
    ]);
    let numel_u64 = u64::from_le_bytes([
        raw[28], raw[29], raw[30], raw[31], raw[32], raw[33], raw[34], raw[35],
    ]);
    if pid != expected_pid
        || base_v != expected_base
        || target_v != expected_target
        || numel_u64 != expected_numel as u64
    {
        return Err(CoreError::ArtifactCorrupted(
            "candidate chunk header lineage mismatch",
        ));
    }
    let vec_bytes = expected_numel
        .checked_mul(4)
        .ok_or(CoreError::ArtifactCorrupted("candidate vec_bytes overflow"))?;
    let expected_total = header_len
        .checked_add(
            vec_bytes
                .checked_mul(3)
                .ok_or(CoreError::ArtifactCorrupted("candidate 3*vec overflow"))?,
        )
        .ok_or(CoreError::ArtifactCorrupted("candidate total len overflow"))?;
    if raw.len() != expected_total {
        return Err(CoreError::ArtifactCorrupted(
            "candidate chunk byte length mismatch",
        ));
    }
    let parse_f32s = |slice: &[u8]| -> Vec<f32> {
        slice
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let w_start = header_len;
    let m_start = w_start + vec_bytes;
    let v_start = m_start + vec_bytes;
    let upd = StagedParamUpdate {
        param_id: pid,
        next_weights: parse_f32s(&raw[w_start..m_start]),
        next_moments: AdamWMoments {
            m: parse_f32s(&raw[m_start..v_start]),
            v: parse_f32s(&raw[v_start..expected_total]),
        },
    };
    let _ = validate_staged_param_update(&upd)?;
    Ok(upd)
}

/// Transactional RAM / SSD candidate staging store (`D11`, `§8.2`, `V05`).
#[derive(Debug)]
pub struct CandidateStagingStore {
    active_version: u64,
    policy: CandidateBackendPolicy,
    ram_chunks: BTreeMap<ParamId, StagedParamUpdate>,
    ssd_files: BTreeMap<ParamId, PathBuf>,
    meta: BTreeMap<ParamId, CandidateChunkMeta>,
    staged_logical_bytes: u64,
    staged_physical_bytes: u64,
}

impl CandidateStagingStore {
    pub fn new(initial_version: u64, policy: CandidateBackendPolicy) -> CoreResult<Self> {
        policy.validate()?;
        if let CandidateBackendPolicy::SsdBounded { ref dir, .. } = policy {
            fs::create_dir_all(dir).map_err(|e| {
                CoreError::IoError(format!("failed creating SSD candidate dir: {e}"))
            })?;
        }
        Ok(Self {
            active_version: initial_version,
            policy,
            ram_chunks: BTreeMap::new(),
            ssd_files: BTreeMap::new(),
            meta: BTreeMap::new(),
            staged_logical_bytes: 0,
            staged_physical_bytes: 0,
        })
    }

    #[must_use]
    pub const fn active_version(&self) -> u64 {
        self.active_version
    }

    #[must_use]
    pub const fn staged_logical_bytes(&self) -> u64 {
        self.staged_logical_bytes
    }

    #[must_use]
    pub const fn staged_physical_bytes(&self) -> u64 {
        self.staged_physical_bytes
    }

    #[must_use]
    pub fn staged_param_count(&self) -> usize {
        self.meta.len()
    }

    fn enforce_cas_version(&self, expected_v: u64) -> CoreResult<u64> {
        if self.active_version != expected_v {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CandidateStagingStore",
                format!(
                    "CAS version mismatch: store active_version={}, expected={expected_v}",
                    self.active_version
                ),
            ));
        }
        expected_v
            .checked_add(1)
            .ok_or(CoreError::NumericalFault("param_version u64 overflow"))
    }

    /// Stages one parameter's `(next_w, next_m, next_v)` candidate for `expected_v -> expected_v + 1`.
    /// Rejects duplicate `ParamId` writes, budget overruns, write-amplification violations,
    /// `NaN`/`Inf`, and negative `v` (`V05`).
    pub fn stage_candidate(
        &mut self,
        expected_v: u64,
        update: StagedParamUpdate,
    ) -> CoreResult<CandidateChunkMeta> {
        let target_v = self.enforce_cas_version(expected_v)?;
        if self.meta.contains_key(&update.param_id) {
            return Err(CoreError::InvalidLayout(
                "duplicate candidate write for the same ParamId within one version transaction",
            ));
        }
        let logical_12u_bytes = validate_staged_param_update(&update)?;
        let raw_encoded = encode_candidate_chunk(expected_v, target_v, &update)?;
        let sha256_hex = sha256_hex(&raw_encoded);
        let new_logical = checked_add_u64(
            self.staged_logical_bytes,
            logical_12u_bytes,
            "staged_logical_bytes overflowed u64",
        )?;

        let physical_written_bytes = match &self.policy {
            CandidateBackendPolicy::RamBounded { max_bytes } => {
                if new_logical > *max_bytes {
                    return Err(CoreError::ResourceExhausted(
                        "RAM 12*U candidate staging budget exceeded",
                    ));
                }
                self.ram_chunks.insert(update.param_id, update.clone());
                logical_12u_bytes
            }
            CandidateBackendPolicy::SsdBounded {
                dir,
                max_bytes,
                available_free_bytes,
                max_write_amplification,
                block_align_bytes,
            } => {
                let raw_u64 = u64::try_from(raw_encoded.len())
                    .map_err(|_| CoreError::ResourceExhausted("SSD chunk u64 overflow"))?;
                let blocks = raw_u64.div_ceil(*block_align_bytes);
                let aligned_phys = checked_mul_u64(
                    blocks,
                    *block_align_bytes,
                    "SSD aligned physical bytes overflowed u64",
                )?;
                let new_physical = checked_add_u64(
                    self.staged_physical_bytes,
                    aligned_phys,
                    "SSD cumulative physical bytes overflowed u64",
                )?;
                if new_physical > *max_bytes || new_physical > *available_free_bytes {
                    return Err(CoreError::ResourceExhausted(
                        "SSD candidate staging exceeded max_bytes or available_free_bytes",
                    ));
                }
                let waf = (new_physical as f64) / (new_logical as f64);
                if !waf.is_finite() || waf > *max_write_amplification {
                    return Err(CoreError::ResourceExhausted(
                        "SSD candidate staging exceeded max_write_amplification ceiling",
                    ));
                }
                let chunk_path = dir.join(format!("cand_v{target_v}_p{}.chunk", update.param_id.0));
                let mut f = File::create(&chunk_path).map_err(|e| {
                    CoreError::IoError(format!("failed creating SSD candidate chunk: {e}"))
                })?;
                f.write_all(&raw_encoded).map_err(|e| {
                    CoreError::IoError(format!("failed writing SSD candidate chunk: {e}"))
                })?;
                f.sync_all().map_err(|e| {
                    CoreError::IoError(format!("failed syncing SSD candidate chunk: {e}"))
                })?;
                self.ssd_files.insert(update.param_id, chunk_path);
                aligned_phys
            }
        };

        self.staged_logical_bytes = new_logical;
        self.staged_physical_bytes = checked_add_u64(
            self.staged_physical_bytes,
            physical_written_bytes,
            "staged_physical_bytes overflowed u64",
        )?;

        let chunk_meta = CandidateChunkMeta {
            param_id: update.param_id,
            base_version: expected_v,
            target_version: target_v,
            numel: update.next_weights.len(),
            logical_12u_bytes,
            physical_written_bytes,
            sha256_hex,
        };
        self.meta.insert(update.param_id, chunk_meta.clone());
        Ok(chunk_meta)
    }

    /// Discards all uncommitted candidate chunks for `expected_v`, unlinking SSD temp files and
    /// leaving `active_version == expected_v` 100% untouched (`V05`).
    pub fn discard_candidates(&mut self, expected_v: u64) -> CoreResult<()> {
        let _ = self.enforce_cas_version(expected_v)?;
        self.cleanup_uncommitted_files();
        self.ram_chunks.clear();
        self.meta.clear();
        self.staged_logical_bytes = 0;
        self.staged_physical_bytes = 0;
        Ok(())
    }

    fn cleanup_uncommitted_files(&mut self) {
        for (_, path) in std::mem::take(&mut self.ssd_files) {
            let _ = fs::remove_file(path);
        }
    }

    /// Atomic compare-and-swap commit (`v -> v + 1`) verifying every staged chunk's SHA-256,
    /// finiteness, non-negative `v`, and optional `required_params` completeness BEFORE advancing
    /// `active_version` (and optionally updating `host_store`).
    pub fn commit_candidate_batch(
        &mut self,
        expected_v: u64,
        required_params: Option<&[ParamId]>,
        host_store: Option<&mut VersionedHostStore>,
    ) -> CoreResult<CommittedCandidateBatch> {
        let next_v = self.enforce_cas_version(expected_v)?;

        if let Some(req) = required_params {
            let req_set: BTreeSet<ParamId> = req.iter().copied().collect();
            let staged_set: BTreeSet<ParamId> = self.meta.keys().copied().collect();
            if req_set != staged_set {
                return Err(CoreError::ArtifactVerify(
                    "staged candidate set does not match required active parameter set",
                ));
            }
        }

        // Phase 1: Re-read and verify EVERY chunk (including SSD SHA-256) before mutating anything!
        let mut verified_updates = BTreeMap::new();
        for (&pid, m) in &self.meta {
            if m.base_version != expected_v || m.target_version != next_v {
                return Err(CoreError::ArtifactVerify(
                    "staged candidate chunk version lineage mismatch",
                ));
            }
            let upd =
                match &self.policy {
                    CandidateBackendPolicy::RamBounded { .. } => {
                        let u = self.ram_chunks.get(&pid).cloned().ok_or(
                            CoreError::ArtifactCorrupted("missing RAM candidate chunk at commit"),
                        )?;
                        let reencoded = encode_candidate_chunk(expected_v, next_v, &u)?;
                        if sha256_hex(&reencoded) != m.sha256_hex {
                            return Err(CoreError::ArtifactVerify(
                                "RAM candidate chunk SHA-256 integrity check failed",
                            ));
                        }
                        u
                    }
                    CandidateBackendPolicy::SsdBounded { .. } => {
                        let path = self
                            .ssd_files
                            .get(&pid)
                            .ok_or(CoreError::ArtifactCorrupted(
                                "missing SSD candidate file path at commit",
                            ))?;
                        let raw = fs::read(path).map_err(|e| {
                            CoreError::IoError(format!("failed reading SSD candidate chunk: {e}"))
                        })?;
                        if sha256_hex(&raw) != m.sha256_hex {
                            return Err(CoreError::ArtifactVerify(
                                "SSD candidate chunk SHA-256 corrupted on disk before commit",
                            ));
                        }
                        decode_candidate_chunk(&raw, pid, expected_v, next_v, m.numel)?
                    }
                };
            verified_updates.insert(pid, upd);
        }

        // Phase 2: If a VersionedHostStore is bound, publish master weights atomically first!
        if let Some(hs) = host_store {
            let weight_map: BTreeMap<ParamId, Vec<f32>> = verified_updates
                .iter()
                .map(|(&pid, u)| (pid, u.next_weights.clone()))
                .collect();
            hs.apply_committed_candidates(expected_v, next_v, &weight_map)?;
        }

        // Phase 3: Advance CAS version and clean temporary staging buffers/files.
        self.active_version = next_v;
        self.cleanup_uncommitted_files();
        self.ram_chunks.clear();
        self.meta.clear();
        self.staged_logical_bytes = 0;
        self.staged_physical_bytes = 0;

        Ok(CommittedCandidateBatch {
            committed_version: next_v,
            updates: verified_updates,
        })
    }

    /// Atomic CAS version commit convenience entry point (`v -> v + 1`, `D11`).
    pub fn commit_candidate_version(&mut self, expected_v: u64) -> CoreResult<u64> {
        Ok(self
            .commit_candidate_batch(expected_v, None, None)?
            .committed_version)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn mk_upd(id: u32, w: Vec<f32>, m: Vec<f32>, v: Vec<f32>) -> StagedParamUpdate {
        StagedParamUpdate {
            param_id: ParamId(id),
            next_weights: w,
            next_moments: AdamWMoments { m, v },
        }
    }

    #[test]
    fn v05_ram_and_ssd_candidate_atomicity_waf_sha256_and_cas_commit() {
        // 1. RamBounded 12*U budget + last-shard NaN/negative-v rollback leaves version untouched!
        let mut ram_store =
            CandidateStagingStore::new(10, CandidateBackendPolicy::RamBounded { max_bytes: 96 })
                .unwrap();
        ram_store
            .stage_candidate(
                10,
                mk_upd(1, vec![1.0, 2.0], vec![0.1, 0.2], vec![0.01, 0.04]),
            )
            .unwrap();
        // Negative second moment on shard 2 MUST fail!
        assert!(
            ram_store
                .stage_candidate(
                    10,
                    mk_upd(2, vec![1.0, 2.0], vec![0.1, 0.2], vec![0.01, -1e-6]),
                )
                .is_err()
        );
        // NaN on shard 2 MUST fail!
        assert!(
            ram_store
                .stage_candidate(
                    10,
                    mk_upd(2, vec![1.0, f32::NAN], vec![0.1, 0.2], vec![0.01, 0.04]),
                )
                .is_err()
        );
        // Discard leaves version 10 completely untouched!
        ram_store.discard_candidates(10).unwrap();
        assert_eq!(ram_store.active_version(), 10);
        assert_eq!(ram_store.staged_param_count(), 0);

        // 2. SsdBounded free-space, write-amplification, SHA-256 disk corruption rejection, and CAS commit!
        let dir =
            std::env::temp_dir().join(format!("tv_store_ssd_cand_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // Tight WAF (1.1) with huge 4096 block alignment on tiny 24-byte logical tensor -> WAF rejected!
        let mut tight_waf = CandidateStagingStore::new(
            1,
            CandidateBackendPolicy::SsdBounded {
                dir: dir.join("waf"),
                max_bytes: 65_536,
                available_free_bytes: 65_536,
                max_write_amplification: 1.1,
                block_align_bytes: 4_096,
            },
        )
        .unwrap();
        assert!(
            tight_waf
                .stage_candidate(
                    1,
                    mk_upd(1, vec![1.0, 2.0], vec![0.1, 0.2], vec![0.01, 0.04])
                )
                .is_err()
        );

        let mut ssd_store = CandidateStagingStore::new(
            3,
            CandidateBackendPolicy::SsdBounded {
                dir: dir.join("ok"),
                max_bytes: 65_536,
                available_free_bytes: 65_536,
                max_write_amplification: 64.0,
                block_align_bytes: 64,
            },
        )
        .unwrap();
        ssd_store
            .stage_candidate(
                3,
                mk_upd(1, vec![0.5, -0.5], vec![0.05, -0.05], vec![0.0025, 0.0025]),
            )
            .unwrap();
        // Wrong CAS version rejected without advancing!
        assert!(ssd_store.commit_candidate_version(2).is_err());
        assert_eq!(ssd_store.active_version(), 3);

        // Corrupt 1 byte in SSD chunk file -> commit MUST fail closed and keep version 3!
        let chunk_file = dir.join("ok").join("cand_v4_p1.chunk");
        let orig_bytes = fs::read(&chunk_file).unwrap();
        let mut corrupted = orig_bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0xFF;
        fs::write(&chunk_file, &corrupted).unwrap();
        assert!(ssd_store.commit_candidate_version(3).is_err());
        assert_eq!(ssd_store.active_version(), 3);

        // Restore valid chunk -> CAS commit advances 3 -> 4 and cleans temp chunk!
        fs::write(&chunk_file, &orig_bytes).unwrap();
        let new_v = ssd_store.commit_candidate_version(3).unwrap();
        assert_eq!(new_v, 4);
        assert_eq!(ssd_store.active_version(), 4);
        assert!(!chunk_file.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
