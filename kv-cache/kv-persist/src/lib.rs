//! `tensvode-kv-persist` — Managed-memory SSD persistence:
//! - Waits on `producer_ticket` on D2H transfer queue prior to persisting.
//! - Atomically bundles `(KV Pages, Optional RecurrentCheckpoint)` at full-page boundary.
//! - Authenticates branch identity (`parent_prefix_sha256` + `block_tokens_sha256`), returning
//!   `CacheMiss` on valid ciphertexts from another branch at the same logical offset!
//! - Writer generation + 128-bit `boot_salt` HKDF subkey with hard `2^24` records / `1 TiB` rotation!
//! - Write-ahead data + dual-generation persistent index crash recovery!

pub mod async_slab;
pub mod chacha20poly1305;
pub mod pd_handoff;
pub mod pd_tcp_wire;
pub mod pd_transfer;

pub use crate::async_slab::{
    AsyncSlabIoLink, EncryptedSlabStore, SLAB_PAGE_SIZE, SlabReadBatchHandle, SlabReadRequest,
    SlabSlotMeta, SlabWriteBatchHandle, SlabWriteRequest, compute_branch_commitment,
};
pub use crate::pd_handoff::{
    HandoffInstallOutcome, PdHandoffCoordinator, PdHandoffEnvelope, PdLayoutSignature,
    SourceLeaseState,
};
pub use crate::pd_tcp_wire::{
    PdTcpWireClient, PdTcpWireServer, PdWireStateBundle, PdWireTransferReceipt,
};
pub use crate::pd_transfer::{
    ChunkPlacement, ChunkPlacementDirectory, EncryptedKvTransferChannel, EncryptedKvTransferClient,
    EncryptedKvTransferServer, EncryptedKvWirePacket, PlacementTier, PushEncryptedPageRequest,
};

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use tensvode_backend_event::{CompletionSet, EventTracker, SubmissionTicket, TimelineId};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::EntropySource;
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_kv_core::RecurrentCheckpoint;
use tensvode_loader_manifest::sha2::{hkdf_sha256_32, sha256};
use zeroize::Zeroize;

use crate::chacha20poly1305::{aead_open, aead_seal};

pub const MAX_RECORDS_PER_SUBKEY: u64 = 1 << 24; // 16,777,216 records hard rotation limit
pub const MAX_BYTES_PER_SUBKEY: u64 = 1 << 40; // 1 TiB ciphertext hard rotation limit
const RECORD_FORMAT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchIdentity {
    pub domain: IsolationDomainId,
    pub artifact_digest_128: [u8; 16],
    pub logical_start_token: usize,
    pub logical_end_token: usize,
    pub parent_prefix_sha256: [u8; 32],
    pub current_tokens_sha256: [u8; 32],
}

impl BranchIdentity {
    #[must_use]
    pub fn compute(
        domain: IsolationDomainId,
        artifact_digest_128: [u8; 16],
        logical_start_token: usize,
        parent_tokens: &[TokenId],
        block_tokens: &[TokenId],
    ) -> Self {
        let parent_bytes: Vec<u8> = parent_tokens
            .iter()
            .flat_map(|t| t.0.to_le_bytes())
            .collect();
        let cur_bytes: Vec<u8> = block_tokens
            .iter()
            .flat_map(|t| t.0.to_le_bytes())
            .collect();
        Self {
            domain,
            artifact_digest_128,
            logical_start_token,
            logical_end_token: logical_start_token + block_tokens.len(),
            parent_prefix_sha256: sha256(&parent_bytes),
            current_tokens_sha256: sha256(&cur_bytes),
        }
    }

    fn to_aad(
        &self,
        key_version: u32,
        writer_gen: u64,
        boot_salt: &[u8; 16],
        has_recurrent: bool,
    ) -> Vec<u8> {
        let mut aad = Vec::with_capacity(128);
        aad.extend_from_slice(&RECORD_FORMAT_VERSION.to_le_bytes());
        aad.extend_from_slice(&self.domain.raw().to_le_bytes());
        aad.extend_from_slice(&key_version.to_le_bytes());
        aad.extend_from_slice(&writer_gen.to_le_bytes());
        aad.extend_from_slice(boot_salt);
        aad.extend_from_slice(&self.artifact_digest_128);
        aad.extend_from_slice(&(self.logical_start_token as u64).to_le_bytes());
        aad.extend_from_slice(&(self.logical_end_token as u64).to_le_bytes());
        aad.extend_from_slice(&self.parent_prefix_sha256);
        aad.extend_from_slice(&self.current_tokens_sha256);
        aad.push(u8::from(has_recurrent));
        aad
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AtomicPersistBundle {
    pub kv_f32: Vec<f32>,
    pub recurrent: Option<RecurrentCheckpoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PersistLookupResult<T> {
    Hit(T),
    CacheMiss(&'static str),
}

pub struct EncryptedKvStore {
    dir: PathBuf,
    has_recurrent_layers: bool,
    domain_root_keys: HashMap<(IsolationDomainId, u32), [u8; 32]>,
    revoked_versions: Vec<(IsolationDomainId, u32)>,
    writer_generation: u64,
    boot_salt: [u8; 16],
    record_seq: u64,
    subkey_bytes_written: u64,
    subkey_records_written: u64,
    index_generation: u64,
    committed_index: HashMap<String, String>,
}

impl EncryptedKvStore {
    pub fn open(
        dir: &Path,
        has_recurrent_layers: bool,
        writer_generation: u64,
        entropy: &dyn EntropySource,
    ) -> CoreResult<Self> {
        fs::create_dir_all(dir).map_err(|e| CoreError::IoError(e.to_string()))?;
        let mut boot_salt = [0_u8; 16];
        entropy.fill_random_bytes(&mut boot_salt)?;
        let mut store = Self {
            dir: dir.to_path_buf(),
            has_recurrent_layers,
            domain_root_keys: HashMap::new(),
            revoked_versions: Vec::new(),
            writer_generation,
            boot_salt,
            record_seq: 0,
            subkey_bytes_written: 0,
            subkey_records_written: 0,
            index_generation: 0,
            committed_index: HashMap::new(),
        };
        store.recover_latest_committed_index();
        Ok(store)
    }

    pub fn register_domain_key(
        &mut self,
        domain: IsolationDomainId,
        key_version: u32,
        root_key: [u8; 32],
    ) {
        self.domain_root_keys
            .insert((domain, key_version), root_key);
    }

    pub fn revoke_key_version(&mut self, domain: IsolationDomainId, key_version: u32) {
        if let Some(mut secret) = self.domain_root_keys.remove(&(domain, key_version)) {
            secret.zeroize();
        }
        self.revoked_versions.push((domain, key_version));
    }

    /// Rotates `boot_salt` and resets subkey counters before hitting `2^24` records or `1 TiB`.
    pub fn rotate_subkey_epoch(&mut self, entropy: &dyn EntropySource) -> CoreResult<()> {
        let mut next_salt = [0_u8; 16];
        entropy.fill_random_bytes(&mut next_salt)?;
        self.boot_salt = next_salt;
        self.record_seq = 0;
        self.subkey_bytes_written = 0;
        self.subkey_records_written = 0;
        Ok(())
    }

    fn derive_subkey(
        &self,
        domain: IsolationDomainId,
        key_version: u32,
        salt: &[u8; 16],
    ) -> Option<[u8; 32]> {
        if self.revoked_versions.contains(&(domain, key_version)) {
            return None;
        }
        let root = self.domain_root_keys.get(&(domain, key_version))?;
        let mut info = Vec::with_capacity(40);
        info.extend_from_slice(b"tv-kv-persist-v1");
        info.extend_from_slice(&domain.raw().to_le_bytes());
        info.extend_from_slice(&key_version.to_le_bytes());
        info.extend_from_slice(&self.writer_generation.to_le_bytes());
        Some(hkdf_sha256_32(root, salt, &info))
    }

    /// Persists an atomic `(KV, RecurrentCheckpoint)` bundle:
    /// 1. Enforces D2H `producer_ticket` wait on `d2h_queue`.
    /// 2. Checks `2^24` / `1 TiB` subkey rotation ceiling.
    /// 3. Writes encrypted data record FIRST, then publishes a new dual-generation committed index.
    #[allow(clippy::too_many_arguments)]
    pub fn persist_bundle(
        &mut self,
        slot_locator: &str,
        key_version: u32,
        branch: &BranchIdentity,
        bundle: &AtomicPersistBundle,
        producer_ticket: Option<SubmissionTicket>,
        d2h_queue: TimelineId,
        tracker: &dyn EventTracker,
        entropy: &dyn EntropySource,
    ) -> CoreResult<()> {
        if self.has_recurrent_layers {
            match &bundle.recurrent {
                Some(snap) if snap.exact_prefix_len == branch.logical_end_token => {}
                _ => {
                    return Err(CoreError::InvalidLayout(
                        "hybrid model kv-persist refuses bundle without paired RecurrentCheckpoint",
                    ));
                }
            }
        }
        if let Some(pt) = producer_ticket {
            let mut req = CompletionSet::new();
            req.insert_ticket(pt);
            if !tracker.queue_dominates(d2h_queue, &req) {
                tracker.enqueue_device_wait(d2h_queue, &req)?;
            }
        }

        if self.subkey_records_written >= MAX_RECORDS_PER_SUBKEY
            || self.subkey_bytes_written >= MAX_BYTES_PER_SUBKEY
        {
            self.rotate_subkey_epoch(entropy)?;
        }

        let subkey = self
            .derive_subkey(branch.domain, key_version, &self.boot_salt)
            .ok_or(CoreError::ArtifactVerify(
                "domain key missing or revoked for persistence",
            ))?;

        self.record_seq = self
            .record_seq
            .checked_add(1)
            .ok_or(CoreError::ResourceExhausted("nonce counter exhausted"))?;
        let mut nonce = [0_u8; 12];
        nonce[..4].copy_from_slice(&1_u32.to_le_bytes());
        nonce[4..12].copy_from_slice(&self.record_seq.to_le_bytes());

        let plaintext = serialize_bundle(bundle);
        let aad = branch.to_aad(
            key_version,
            self.writer_generation,
            &self.boot_salt,
            bundle.recurrent.is_some(),
        );
        let (ct, tag) = aead_seal(&subkey, &nonce, &aad, &plaintext);

        // Record wire format: [key_ver:4][boot_salt:16][nonce:12][has_rec:1][tag:16][ct...]
        let mut wire = Vec::with_capacity(49 + ct.len());
        wire.extend_from_slice(&key_version.to_le_bytes());
        wire.extend_from_slice(&self.boot_salt);
        wire.extend_from_slice(&nonce);
        wire.push(u8::from(bundle.recurrent.is_some()));
        wire.extend_from_slice(&tag);
        wire.extend_from_slice(&ct);

        // Step 1: Durably write data file FIRST (fsync file + atomic rename + fsync parent dir)
        let data_fname = format!("rec_{}_{}.bin", self.index_generation + 1, self.record_seq);
        let data_tmp = self.dir.join(format!(
            "rec_{}_{}.tmp",
            self.index_generation + 1,
            self.record_seq
        ));
        let data_path = self.dir.join(&data_fname);
        durable_write_atomic(&data_tmp, &data_path, &wire)?;
        let meta = fs::metadata(&data_path).map_err(|e| CoreError::IoError(e.to_string()))?;
        if meta.len() != (wire.len() as u64) {
            return Err(CoreError::IoError(
                "short write on kv-persist data record".to_string(),
            ));
        }

        self.subkey_records_written += 1;
        self.subkey_bytes_written += ct.len() as u64;

        // Step 2: Publish new generation index while retaining previous generation index!
        let mut next_index = self.committed_index.clone();
        next_index.insert(slot_locator.to_string(), data_fname);
        let next_gen = self.index_generation + 1;
        self.write_committed_index_gen(next_gen, &next_index)?;
        if self.index_generation > 1 {
            let old_idx = self
                .dir
                .join(format!("index_gen_{}.idx", self.index_generation - 1));
            let _ = fs::remove_file(old_idx);
        }
        self.index_generation = next_gen;
        self.committed_index = next_index;
        Ok(())
    }

    /// Reads into managed heap buffer (NEVER `mmap` `&[u8]`!) and verifies AEAD tag + full `BranchIdentity`!
    pub fn load_bundle(
        &self,
        slot_locator: &str,
        expected_branch: &BranchIdentity,
    ) -> PersistLookupResult<AtomicPersistBundle> {
        let Some(fname) = self.committed_index.get(slot_locator) else {
            return PersistLookupResult::CacheMiss("locator absent from committed index");
        };
        let Ok(wire) = fs::read(self.dir.join(fname)) else {
            return PersistLookupResult::CacheMiss("record file unreadable");
        };
        if wire.len() < 49 {
            return PersistLookupResult::CacheMiss("truncated record header");
        }
        let key_ver = u32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]);
        let mut salt = [0_u8; 16];
        salt.copy_from_slice(&wire[4..20]);
        let mut nonce = [0_u8; 12];
        nonce.copy_from_slice(&wire[20..32]);
        let has_rec = wire[32] != 0;
        let mut tag = [0_u8; 16];
        tag.copy_from_slice(&wire[33..49]);
        let ct = &wire[49..];

        if self.has_recurrent_layers && !has_rec {
            return PersistLookupResult::CacheMiss(
                "hybrid model requires paired recurrent snapshot",
            );
        }
        let Some(subkey) = self.derive_subkey(expected_branch.domain, key_ver, &salt) else {
            return PersistLookupResult::CacheMiss("key missing or revoked");
        };
        let aad = expected_branch.to_aad(key_ver, self.writer_generation, &salt, has_rec);
        let Some(pt) = aead_open(&subkey, &nonce, &aad, ct, &tag) else {
            // Covers corrupted ciphertext, wrong tenant domain, AND wrong conversation branch at same offset!
            return PersistLookupResult::CacheMiss(
                "AEAD authentication or branch identity mismatch",
            );
        };
        let Some(bundle) = deserialize_bundle(&pt, has_rec) else {
            return PersistLookupResult::CacheMiss("malformed decrypted bundle payload");
        };
        if self.has_recurrent_layers
            && bundle
                .recurrent
                .as_ref()
                .is_none_or(|r| r.exact_prefix_len != expected_branch.logical_end_token)
        {
            return PersistLookupResult::CacheMiss("recurrent checkpoint length mismatch");
        }
        PersistLookupResult::Hit(bundle)
    }

    fn write_committed_index_gen(
        &self,
        generation: u64,
        map: &HashMap<String, String>,
    ) -> CoreResult<()> {
        let mut body = String::new();
        for (k, v) in map {
            body.push_str(k);
            body.push('\t');
            body.push_str(v);
            body.push('\n');
        }
        let digest = sha256(body.as_bytes());
        let mut full = Vec::with_capacity(32 + body.len());
        full.extend_from_slice(&digest);
        full.extend_from_slice(body.as_bytes());
        let tmp = self.dir.join(format!("index_gen_{generation}.tmp"));
        let dst = self.dir.join(format!("index_gen_{generation}.idx"));
        durable_write_atomic(&tmp, &dst, &full)?;
        Ok(())
    }

    fn recover_latest_committed_index(&mut self) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        let mut candidates: Vec<(u64, PathBuf)> = Vec::new();
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if let Some(num_s) = name
                .strip_prefix("index_gen_")
                .and_then(|s| s.strip_suffix(".idx"))
            {
                if let Ok(g) = num_s.parse::<u64>() {
                    candidates.push((g, ent.path()));
                }
            }
        }
        candidates.sort_unstable_by_key(|c| std::cmp::Reverse(c.0));
        for (g, path) in candidates {
            let Ok(raw) = fs::read(&path) else {
                continue;
            };
            if raw.len() < 32 {
                continue;
            }
            let actual = sha256(&raw[32..]);
            if actual != raw[..32] {
                continue; // Corrupted newer index -> automatically falls back to retained previous generation!
            }
            let Ok(text) = std::str::from_utf8(&raw[32..]) else {
                continue;
            };
            let mut map = HashMap::new();
            let mut all_exist = true;
            for line in text.lines() {
                if let Some((k, v)) = line.split_once('\t') {
                    if !self.dir.join(v).is_file() {
                        all_exist = false;
                        break;
                    }
                    map.insert(k.to_string(), v.to_string());
                }
            }
            if all_exist {
                self.index_generation = g;
                self.committed_index = map;
                return;
            }
        }
    }
}

pub(crate) fn durable_write_atomic(
    tmp_path: &Path,
    dst_path: &Path,
    data: &[u8],
) -> CoreResult<()> {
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

fn serialize_bundle(b: &AtomicPersistBundle) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + b.kv_f32.len() * 4);
    out.extend_from_slice(&(b.kv_f32.len() as u64).to_le_bytes());
    for &v in &b.kv_f32 {
        out.extend_from_slice(&v.to_le_bytes());
    }
    if let Some(rec) = &b.recurrent {
        out.extend_from_slice(&(rec.exact_prefix_len as u64).to_le_bytes());
        out.extend_from_slice(&(rec.hidden_state.len() as u64).to_le_bytes());
        for &v in &rec.hidden_state {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn deserialize_bundle(raw: &[u8], has_rec: bool) -> Option<AtomicPersistBundle> {
    if raw.len() < 8 {
        return None;
    }
    let kv_len = usize::try_from(u64::from_le_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]))
    .ok()?;
    let kv_bytes = kv_len.checked_mul(4)?;
    if raw.len() < 8 + kv_bytes {
        return None;
    }
    let mut kv_f32 = Vec::with_capacity(kv_len);
    for c in raw[8..8 + kv_bytes].chunks_exact(4) {
        kv_f32.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    let mut pos = 8 + kv_bytes;
    let recurrent = if has_rec {
        if raw.len() < pos + 16 {
            return None;
        }
        let plen = usize::try_from(u64::from_le_bytes([
            raw[pos],
            raw[pos + 1],
            raw[pos + 2],
            raw[pos + 3],
            raw[pos + 4],
            raw[pos + 5],
            raw[pos + 6],
            raw[pos + 7],
        ]))
        .ok()?;
        pos += 8;
        let hlen = usize::try_from(u64::from_le_bytes([
            raw[pos],
            raw[pos + 1],
            raw[pos + 2],
            raw[pos + 3],
            raw[pos + 4],
            raw[pos + 5],
            raw[pos + 6],
            raw[pos + 7],
        ]))
        .ok()?;
        pos += 8;
        let hbytes = hlen.checked_mul(4)?;
        if raw.len() != pos + hbytes {
            return None;
        }
        let mut hs = Vec::with_capacity(hlen);
        for c in raw[pos..pos + hbytes].chunks_exact(4) {
            hs.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Some(RecurrentCheckpoint {
            exact_prefix_len: plen,
            hidden_state: hs,
        })
    } else {
        if raw.len() != pos {
            return None;
        }
        None
    };
    Some(AtomicPersistBundle { kv_f32, recurrent })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer};
    use tensvode_core_types::DeviceId;

    struct CounterEntropy(AtomicU64);
    impl EntropySource for CounterEntropy {
        fn fill_random_bytes(&self, dest: &mut [u8]) -> CoreResult<()> {
            let v = self.0.fetch_add(1, Ordering::Relaxed);
            for (i, b) in dest.iter_mut().enumerate() {
                *b = ((v >> ((i % 8) * 8)) as u8).wrapping_add(i as u8);
            }
            Ok(())
        }
    }

    #[test]
    fn wrong_branch_same_offset_revocation_and_corrupted_index_fallback_work() {
        let tmp = std::env::temp_dir().join(format!("tv_kv_persist_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let entropy = CounterEntropy(AtomicU64::new(0x1234_5678));
        let tracker = ControllableEventTracker::new();
        let dev = DeviceId(0);
        let q_compute = TimelineId {
            device: dev,
            generation: 1,
            queue: 0,
        };
        let q_d2h = TimelineId {
            device: dev,
            generation: 1,
            queue: 1,
        };
        let mut issuer = TicketIssuer::new(q_compute);
        let prod_ticket = issuer.issue_next();

        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(7).unwrap());
        let mut store = EncryptedKvStore::open(&tmp, true, 1, &entropy).unwrap();
        store.register_domain_key(dom, 1, [0x42; 32]);

        let parent_a = [TokenId(1), TokenId(2)];
        let parent_b = [TokenId(1), TokenId(9)]; // Different parent branch at SAME offset 2..4!
        let block = [TokenId(3), TokenId(4)];
        let branch_a = BranchIdentity::compute(dom, [0xaa; 16], 2, &parent_a, &block);
        let branch_b = BranchIdentity::compute(dom, [0xaa; 16], 2, &parent_b, &block);

        let bundle = AtomicPersistBundle {
            kv_f32: vec![1.5, -2.5],
            recurrent: Some(RecurrentCheckpoint {
                exact_prefix_len: 4,
                hidden_state: vec![99.0],
            }),
        };

        store
            .persist_bundle(
                "page_off_2",
                1,
                &branch_a,
                &bundle,
                Some(prod_ticket),
                q_d2h,
                &tracker,
                &entropy,
            )
            .unwrap();
        // Verify D2H transfer stream recorded wait on compute producer_ticket!
        let mut req = CompletionSet::new();
        req.insert_ticket(prod_ticket);
        assert!(tracker.queue_dominates(q_d2h, &req));

        // 1. Exact branch A hits!
        assert_eq!(
            store.load_bundle("page_off_2", &branch_a),
            PersistLookupResult::Hit(bundle.clone())
        );

        // 2. Same tenant, same offset, valid ciphertext on disk, DIFFERENT parent branch B -> MUST return CacheMiss!
        assert!(matches!(
            store.load_bundle("page_off_2", &branch_b),
            PersistLookupResult::CacheMiss(_)
        ));

        // 3. Simulate torn/corrupted next-gen index file + orphan data file: reopening falls back to gen 1 cleanly!
        fs::write(tmp.join("rec_99_1.bin"), b"orphan_half_written").unwrap();
        fs::write(tmp.join("index_gen_2.idx"), b"corrupted_index_bytes").unwrap();
        let mut reopened = EncryptedKvStore::open(&tmp, true, 1, &entropy).unwrap();
        reopened.register_domain_key(dom, 1, [0x42; 32]);
        assert_eq!(
            reopened.load_bundle("page_off_2", &branch_a),
            PersistLookupResult::Hit(bundle)
        );

        // 4. Key revocation immediately blocks reads -> CacheMiss!
        reopened.revoke_key_version(dom, 1);
        assert!(matches!(
            reopened.load_bundle("page_off_2", &branch_a),
            PersistLookupResult::CacheMiss(_)
        ));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn durable_write_atomic_leaves_no_temp_files_and_persists_across_generations() {
        let tmp = std::env::temp_dir().join(format!(
            "tv_kv_persist_durability_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        let entropy = CounterEntropy(AtomicU64::new(0x9876_5432));
        let tracker = ControllableEventTracker::new();
        let dev = DeviceId(0);
        let q_d2h = TimelineId {
            device: dev,
            generation: 1,
            queue: 1,
        };
        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(11).unwrap());
        let mut store = EncryptedKvStore::open(&tmp, false, 3, &entropy).unwrap();
        store.register_domain_key(dom, 1, [0x77; 32]);

        let parent = [TokenId(10), TokenId(20)];
        let block = [TokenId(30), TokenId(40)];
        let branch = BranchIdentity::compute(dom, [0xbb; 16], 2, &parent, &block);

        for generation in 1_u32..=3 {
            let bundle = AtomicPersistBundle {
                kv_f32: vec![generation as f32, -(generation as f32)],
                recurrent: None,
            };
            store
                .persist_bundle(
                    "slot_0", 1, &branch, &bundle, None, q_d2h, &tracker, &entropy,
                )
                .unwrap();
        }

        // Verify no leftover .tmp files remain after durable atomic writes
        let leftover_tmp: Vec<_> = fs::read_dir(&tmp)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover_tmp.is_empty());

        // Reopen from disk and verify latest generation is durably recovered
        let mut reopened = EncryptedKvStore::open(&tmp, false, 3, &entropy).unwrap();
        reopened.register_domain_key(dom, 1, [0x77; 32]);
        assert_eq!(
            reopened.load_bundle("slot_0", &branch),
            PersistLookupResult::Hit(AtomicPersistBundle {
                kv_f32: vec![3.0, -3.0],
                recurrent: None,
            })
        );

        // Verify durable_write_atomic fails cleanly on nonexistent directory
        let missing_dir = tmp.join("nonexistent_subdir");
        let err = durable_write_atomic(
            &missing_dir.join("a.tmp"),
            &missing_dir.join("a.bin"),
            b"payload",
        );
        assert!(err.is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
