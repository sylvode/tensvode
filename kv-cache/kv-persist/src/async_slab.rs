//! 4 KiB page-aligned encrypted data slab (`EncryptedSlabStore`) and split two-phase
//! async I/O engine (`AsyncSlabIoLink`) with high-priority read / low-priority write queues.
//!
//! Security and durability invariants:
//! - Exact 4,096-byte aligned ciphertext pages at byte offset `slot_id * 4096` in `kv_data.slab`.
//! - Zero `mmap`: every read copies directly into a managed `[u8; 4096]` buffer via positioned I/O.
//! - RFC 8439 ChaCha20-Poly1305 AEAD bound to full `BranchIdentity` AAD and `slot_id`.
//! - HKDF-SHA256 subkey derivation with 128-bit `boot_salt` and hard rotation at `2^24` records
//!   or `1 TiB` ciphertext.
//! - Key revocation immediately zeroizes key material and causes deterministic `CacheMiss`.
//! - `producer_ticket` device wait on `d2h_queue` enforced prior to durable write submission.
//! - Write-ahead slab persistence with `sync_all()` followed by dual-generation atomic index publish.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};

use chacha20poly1305::{AeadInPlace, ChaCha20Poly1305, Key, KeyInit, Nonce, Tag};
use tensvode_backend_event::{CompletionSet, EventTracker, SubmissionTicket, TimelineId};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::EntropySource;
use tensvode_core_types::IsolationDomainId;
use tensvode_loader_manifest::sha2::{hkdf_sha256_32, sha256};
use zeroize::Zeroize;

use crate::{
    BranchIdentity, MAX_BYTES_PER_SUBKEY, MAX_RECORDS_PER_SUBKEY, PersistLookupResult,
    durable_write_atomic,
};

/// Exact byte size of every aligned encrypted page in `kv_data.slab`.
pub const SLAB_PAGE_SIZE: usize = 4096;

const SLAB_DATA_FILENAME: &str = "kv_data.slab";
const SLAB_INDEX_MAGIC: &[u8; 8] = b"TVSLAB01";
const SLAB_FORMAT_VERSION: u32 = 1;
const DEFAULT_IO_WORKERS: usize = 2;
const DEFAULT_WRR_READ_WEIGHT: usize = 8;

/// Durable per-slot cryptographic metadata stored in the dual-generation slab index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlabSlotMeta {
    pub slot_id: u64,
    pub key_version: u32,
    pub writer_gen: u64,
    pub boot_salt: [u8; 16],
    pub nonce: [u8; 12],
    pub tag: [u8; 16],
    pub domain_raw: u64,
    pub branch_commitment_sha256: [u8; 32],
}

/// Request to asynchronously read and AEAD-verify a single 4 KiB slab page.
#[derive(Clone, Debug)]
pub struct SlabReadRequest {
    pub slot_locator: String,
    pub expected_branch: BranchIdentity,
}

/// Request to asynchronously encrypt and durably persist a single 4 KiB slab page.
#[derive(Clone, Debug)]
pub struct SlabWriteRequest {
    pub slot_locator: String,
    pub key_version: u32,
    pub branch: BranchIdentity,
    pub page: [u8; SLAB_PAGE_SIZE],
    pub producer_ticket: Option<SubmissionTicket>,
}

/// Opaque handle returned by [`AsyncSlabIoLink::submit_read_batch`].
pub struct SlabReadBatchHandle {
    rx: Receiver<CoreResult<Vec<PersistLookupResult<[u8; SLAB_PAGE_SIZE]>>>>,
}

/// Opaque handle returned by [`AsyncSlabIoLink::submit_write_batch`].
pub struct SlabWriteBatchHandle {
    rx: Receiver<CoreResult<()>>,
}

/// Portable positioned file I/O wrapper using `FileExt` on Unix and mutex-serialized `Seek`
/// fallback on non-Unix platforms (100% Safe Rust, zero `mmap`).
struct PositionedFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
}

impl PositionedFile {
    fn open_rw(path: &Path) -> CoreResult<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        #[cfg(unix)]
        {
            Ok(Self { file })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                file: Mutex::new(file),
            })
        }
    }

    #[cfg(unix)]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> CoreResult<()> {
        use std::os::unix::fs::FileExt;
        self.file
            .read_exact_at(buf, offset)
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(not(unix))]
    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> CoreResult<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut guard = self
            .file
            .lock()
            .map_err(|_| CoreError::IoError("slab file mutex poisoned".to_string()))?;
        guard
            .seek(SeekFrom::Start(offset))
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        guard
            .read_exact(buf)
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(unix)]
    fn write_all_at(&self, buf: &[u8], offset: u64) -> CoreResult<()> {
        use std::os::unix::fs::FileExt;
        self.file
            .write_all_at(buf, offset)
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(not(unix))]
    fn write_all_at(&self, buf: &[u8], offset: u64) -> CoreResult<()> {
        use std::io::{Seek, SeekFrom, Write};
        let mut guard = self
            .file
            .lock()
            .map_err(|_| CoreError::IoError("slab file mutex poisoned".to_string()))?;
        guard
            .seek(SeekFrom::Start(offset))
            .map_err(|e| CoreError::IoError(e.to_string()))?;
        guard
            .write_all(buf)
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(unix)]
    fn sync_all(&self) -> CoreResult<()> {
        self.file
            .sync_all()
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(not(unix))]
    fn sync_all(&self) -> CoreResult<()> {
        let guard = self
            .file
            .lock()
            .map_err(|_| CoreError::IoError("slab file mutex poisoned".to_string()))?;
        guard
            .sync_all()
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(unix)]
    fn len(&self) -> CoreResult<u64> {
        self.file
            .metadata()
            .map(|m| m.len())
            .map_err(|e| CoreError::IoError(e.to_string()))
    }

    #[cfg(not(unix))]
    fn len(&self) -> CoreResult<u64> {
        let guard = self
            .file
            .lock()
            .map_err(|_| CoreError::IoError("slab file mutex poisoned".to_string()))?;
        guard
            .metadata()
            .map(|m| m.len())
            .map_err(|e| CoreError::IoError(e.to_string()))
    }
}

/// 4 KiB page-aligned encrypted data slab with dual-generation crash-recoverable index.
pub struct EncryptedSlabStore {
    dir: PathBuf,
    slab_file: PositionedFile,
    domain_root_keys: HashMap<(IsolationDomainId, u32), [u8; 32]>,
    revoked_versions: Vec<(IsolationDomainId, u32)>,
    writer_generation: u64,
    boot_salt: [u8; 16],
    record_seq: u64,
    subkey_bytes_written: u64,
    subkey_records_written: u64,
    index_generation: u64,
    next_slot_id: u64,
    committed_index: HashMap<String, SlabSlotMeta>,
}

impl Drop for EncryptedSlabStore {
    fn drop(&mut self) {
        for key in self.domain_root_keys.values_mut() {
            key.zeroize();
        }
        self.boot_salt.zeroize();
    }
}

impl EncryptedSlabStore {
    /// Opens or creates a 4 KiB aligned encrypted slab store in `dir` and recovers the latest
    /// valid committed index generation.
    pub fn open(
        dir: &Path,
        writer_generation: u64,
        entropy: &dyn EntropySource,
    ) -> CoreResult<Self> {
        fs::create_dir_all(dir).map_err(|e| CoreError::IoError(e.to_string()))?;
        let slab_path = dir.join(SLAB_DATA_FILENAME);
        let slab_file = PositionedFile::open_rw(&slab_path)?;

        let mut boot_salt = [0_u8; 16];
        entropy.fill_random_bytes(&mut boot_salt)?;

        let mut store = Self {
            dir: dir.to_path_buf(),
            slab_file,
            domain_root_keys: HashMap::new(),
            revoked_versions: Vec::new(),
            writer_generation,
            boot_salt,
            record_seq: 0,
            subkey_bytes_written: 0,
            subkey_records_written: 0,
            index_generation: 0,
            next_slot_id: 0,
            committed_index: HashMap::new(),
        };
        store.recover_latest_committed_index();
        Ok(store)
    }

    /// Registers a 256-bit tenant domain root key for the given key version.
    pub fn register_domain_key(
        &mut self,
        domain: IsolationDomainId,
        key_version: u32,
        root_key: [u8; 32],
    ) {
        self.domain_root_keys
            .insert((domain, key_version), root_key);
    }

    /// Revokes a domain key version and immediately zeroizes the stored key material.
    pub fn revoke_key_version(&mut self, domain: IsolationDomainId, key_version: u32) {
        if let Some(mut secret) = self.domain_root_keys.remove(&(domain, key_version)) {
            secret.zeroize();
        }
        if !self.revoked_versions.contains(&(domain, key_version)) {
            self.revoked_versions.push((domain, key_version));
        }
    }

    /// Rotates `boot_salt` and resets per-subkey usage counters before hitting the `2^24` record
    /// or `1 TiB` ciphertext ceiling.
    pub fn rotate_subkey_epoch(&mut self, entropy: &dyn EntropySource) -> CoreResult<()> {
        let mut next_salt = [0_u8; 16];
        entropy.fill_random_bytes(&mut next_salt)?;
        self.boot_salt = next_salt;
        self.record_seq = 0;
        self.subkey_bytes_written = 0;
        self.subkey_records_written = 0;
        Ok(())
    }

    /// Returns the number of committed logical slots in the active index.
    #[must_use]
    pub fn committed_slot_count(&self) -> usize {
        self.committed_index.len()
    }

    /// Returns the next monotonic 4 KiB slot id to be allocated.
    #[must_use]
    pub fn next_slot_id(&self) -> u64 {
        self.next_slot_id
    }

    /// Returns the current byte length of `kv_data.slab`.
    pub fn slab_file_len(&self) -> CoreResult<u64> {
        self.slab_file.len()
    }

    /// Returns the committed metadata for a logical slot locator, if present.
    #[must_use]
    pub fn slot_meta(&self, slot_locator: &str) -> Option<&SlabSlotMeta> {
        self.committed_index.get(slot_locator)
    }

    /// Path to the aligned slab data file (`kv_data.slab`).
    #[must_use]
    pub fn slab_file_path(&self) -> PathBuf {
        self.dir.join(SLAB_DATA_FILENAME)
    }

    /// Persists a single 4 KiB page with `producer_ticket` device wait, subkey rotation checks,
    /// aligned slab write, `sync_all()`, and dual-generation index publish.
    #[allow(clippy::too_many_arguments)]
    pub fn persist_page(
        &mut self,
        slot_locator: &str,
        key_version: u32,
        branch: &BranchIdentity,
        page: &[u8; SLAB_PAGE_SIZE],
        producer_ticket: Option<SubmissionTicket>,
        d2h_queue: TimelineId,
        tracker: &dyn EventTracker,
        entropy: &dyn EntropySource,
    ) -> CoreResult<SlabSlotMeta> {
        enforce_producer_wait(producer_ticket, d2h_queue, tracker)?;
        let req = SlabWriteRequest {
            slot_locator: slot_locator.to_string(),
            key_version,
            branch: branch.clone(),
            page: *page,
            producer_ticket: None,
        };
        let metas = self.persist_pages_committed(&[req], entropy)?;
        metas
            .into_iter()
            .next()
            .ok_or_else(|| CoreError::IoError("empty slab persist result".to_string()))
    }

    /// Persists a batch of 4 KiB pages into `kv_data.slab` with a single `sync_all()` barrier
    /// followed by one dual-generation index publish.
    ///
    /// Callers must enforce `producer_ticket` device waits prior to calling this method.
    fn persist_pages_committed(
        &mut self,
        writes: &[SlabWriteRequest],
        entropy: &dyn EntropySource,
    ) -> CoreResult<Vec<SlabSlotMeta>> {
        if writes.is_empty() {
            return Ok(Vec::new());
        }

        let mut next_index = self.committed_index.clone();
        let mut staged_next_slot = self.next_slot_id;
        let mut produced_metas = Vec::with_capacity(writes.len());

        for w in writes {
            if self.subkey_records_written >= MAX_RECORDS_PER_SUBKEY
                || self.subkey_bytes_written >= MAX_BYTES_PER_SUBKEY
            {
                self.rotate_subkey_epoch(entropy)?;
            }

            let mut subkey = self
                .derive_subkey(
                    w.branch.domain,
                    w.key_version,
                    self.writer_generation,
                    &self.boot_salt,
                )
                .ok_or(CoreError::ArtifactVerify(
                    "domain key missing or revoked for slab persistence",
                ))?;

            self.record_seq = self
                .record_seq
                .checked_add(1)
                .ok_or(CoreError::ResourceExhausted("nonce counter exhausted"))?;

            let mut nonce = [0_u8; 12];
            nonce[..4].copy_from_slice(&SLAB_FORMAT_VERSION.to_le_bytes());
            nonce[4..12].copy_from_slice(&self.record_seq.to_le_bytes());

            let slot_id = staged_next_slot;
            staged_next_slot = staged_next_slot
                .checked_add(1)
                .ok_or(CoreError::ResourceExhausted("slab slot id exhausted"))?;
            let offset = slot_id
                .checked_mul(SLAB_PAGE_SIZE as u64)
                .ok_or(CoreError::ResourceExhausted("slab byte offset overflow"))?;

            let aad = build_slab_aad(
                slot_id,
                w.key_version,
                self.writer_generation,
                &self.boot_salt,
                &w.branch,
            );

            let mut ciphertext = w.page;
            let tag_result = encrypt_page_in_place(&subkey, &nonce, &aad, &mut ciphertext);
            subkey.zeroize();
            let tag = tag_result?;

            // Write exact 4,096-byte aligned ciphertext page to kv_data.slab.
            self.slab_file.write_all_at(&ciphertext, offset)?;

            self.subkey_records_written = self.subkey_records_written.saturating_add(1);
            self.subkey_bytes_written = self
                .subkey_bytes_written
                .saturating_add(SLAB_PAGE_SIZE as u64);

            let meta = SlabSlotMeta {
                slot_id,
                key_version: w.key_version,
                writer_gen: self.writer_generation,
                boot_salt: self.boot_salt,
                nonce,
                tag,
                domain_raw: w.branch.domain.raw(),
                branch_commitment_sha256: compute_branch_commitment(&w.branch),
            };
            next_index.insert(w.slot_locator.clone(), meta.clone());
            produced_metas.push(meta);
        }

        // Durability barrier 1: flush all newly written 4 KiB ciphertext pages before index publish.
        self.slab_file.sync_all()?;

        // Durability barrier 2: publish new dual-generation index atomically while retaining previous gen.
        let next_gen = self.index_generation.saturating_add(1);
        self.write_committed_index_gen(next_gen, staged_next_slot, &next_index)?;
        if self.index_generation > 1 {
            let old_idx = self
                .dir
                .join(format!("slab_index_gen_{}.idx", self.index_generation - 1));
            let _ = fs::remove_file(old_idx);
        }

        self.index_generation = next_gen;
        self.next_slot_id = staged_next_slot;
        self.committed_index = next_index;
        Ok(produced_metas)
    }

    /// Executes a single 4 KiB aligned `read_exact_at` into a managed `[u8; 4096]` buffer and
    /// verifies the RFC 8439 ChaCha20-Poly1305 AEAD tag with full `BranchIdentity` AAD.
    #[must_use]
    pub fn load_page(
        &self,
        slot_locator: &str,
        expected_branch: &BranchIdentity,
    ) -> PersistLookupResult<[u8; SLAB_PAGE_SIZE]> {
        let Some(meta) = self.committed_index.get(slot_locator) else {
            return PersistLookupResult::CacheMiss("locator absent from committed slab index");
        };
        if meta.domain_raw != expected_branch.domain.raw() {
            return PersistLookupResult::CacheMiss("isolation domain mismatch");
        }
        if meta.branch_commitment_sha256 != compute_branch_commitment(expected_branch) {
            return PersistLookupResult::CacheMiss("branch identity commitment mismatch");
        }
        let Some(mut subkey) = self.derive_subkey(
            expected_branch.domain,
            meta.key_version,
            meta.writer_gen,
            &meta.boot_salt,
        ) else {
            return PersistLookupResult::CacheMiss("key missing or revoked");
        };
        let Some(offset) = meta.slot_id.checked_mul(SLAB_PAGE_SIZE as u64) else {
            subkey.zeroize();
            return PersistLookupResult::CacheMiss("slot offset overflow");
        };

        let mut page = [0_u8; SLAB_PAGE_SIZE];
        if self.slab_file.read_exact_at(&mut page, offset).is_err() {
            subkey.zeroize();
            page.zeroize();
            return PersistLookupResult::CacheMiss("slab page read failed");
        }

        let aad = build_slab_aad(
            meta.slot_id,
            meta.key_version,
            meta.writer_gen,
            &meta.boot_salt,
            expected_branch,
        );
        let ok = decrypt_page_in_place(&subkey, &meta.nonce, &aad, &mut page, &meta.tag);
        subkey.zeroize();
        if ok {
            PersistLookupResult::Hit(page)
        } else {
            page.zeroize();
            PersistLookupResult::CacheMiss("AEAD authentication or branch identity mismatch")
        }
    }

    fn derive_subkey(
        &self,
        domain: IsolationDomainId,
        key_version: u32,
        writer_gen: u64,
        salt: &[u8; 16],
    ) -> Option<[u8; 32]> {
        if self.revoked_versions.contains(&(domain, key_version)) {
            return None;
        }
        let root = self.domain_root_keys.get(&(domain, key_version))?;
        let mut info = Vec::with_capacity(44);
        info.extend_from_slice(b"tv-kv-slab-persist-v1");
        info.extend_from_slice(&domain.raw().to_le_bytes());
        info.extend_from_slice(&key_version.to_le_bytes());
        info.extend_from_slice(&writer_gen.to_le_bytes());
        Some(hkdf_sha256_32(root, salt, &info))
    }

    fn write_committed_index_gen(
        &self,
        generation: u64,
        next_slot_id: u64,
        map: &HashMap<String, SlabSlotMeta>,
    ) -> CoreResult<()> {
        let mut payload = Vec::with_capacity(24 + map.len() * 128);
        payload.extend_from_slice(SLAB_INDEX_MAGIC);
        payload.extend_from_slice(&next_slot_id.to_le_bytes());
        payload.extend_from_slice(&(map.len() as u64).to_le_bytes());

        for (locator, meta) in map {
            let loc_bytes = locator.as_bytes();
            let loc_len = u32::try_from(loc_bytes.len())
                .map_err(|_| CoreError::InvalidLayout("slot locator exceeds u32 length"))?;
            payload.extend_from_slice(&loc_len.to_le_bytes());
            payload.extend_from_slice(loc_bytes);
            payload.extend_from_slice(&meta.slot_id.to_le_bytes());
            payload.extend_from_slice(&meta.key_version.to_le_bytes());
            payload.extend_from_slice(&meta.writer_gen.to_le_bytes());
            payload.extend_from_slice(&meta.boot_salt);
            payload.extend_from_slice(&meta.nonce);
            payload.extend_from_slice(&meta.tag);
            payload.extend_from_slice(&meta.domain_raw.to_le_bytes());
            payload.extend_from_slice(&meta.branch_commitment_sha256);
        }

        let digest = sha256(&payload);
        let mut full = Vec::with_capacity(32 + payload.len());
        full.extend_from_slice(&digest);
        full.extend_from_slice(&payload);

        let tmp = self.dir.join(format!("slab_index_gen_{generation}.tmp"));
        let dst = self.dir.join(format!("slab_index_gen_{generation}.idx"));
        durable_write_atomic(&tmp, &dst, &full)
    }

    fn recover_latest_committed_index(&mut self) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        let Ok(slab_len) = self.slab_file.len() else {
            return;
        };

        let mut candidates: Vec<(u64, PathBuf)> = Vec::new();
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if let Some(num_s) = name
                .strip_prefix("slab_index_gen_")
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
            if let Some((next_slot_id, map)) = parse_and_verify_index(&raw, slab_len) {
                self.index_generation = g;
                self.next_slot_id = next_slot_id;
                self.committed_index = map;
                return;
            }
        }
    }
}

struct ReadJob {
    reqs: Vec<SlabReadRequest>,
    responder: Sender<CoreResult<Vec<PersistLookupResult<[u8; SLAB_PAGE_SIZE]>>>>,
}

struct WriteJob {
    writes: Vec<SlabWriteRequest>,
    responder: Sender<CoreResult<()>>,
}

struct IoQueueState {
    high_prio_reads: VecDeque<ReadJob>,
    low_prio_writes: VecDeque<WriteJob>,
    consecutive_reads: usize,
    wrr_read_weight: usize,
    shutdown: bool,
}

enum DispatchedJob {
    Read(ReadJob),
    Write(WriteJob),
}

/// Split two-phase asynchronous slab I/O link with dedicated background worker thread(s)
/// separating **High-Priority Reads** from **Low-Priority Writes** via weighted round-robin QoS.
pub struct AsyncSlabIoLink {
    store: Arc<RwLock<EncryptedSlabStore>>,
    queue: Arc<(Mutex<IoQueueState>, Condvar)>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl AsyncSlabIoLink {
    /// Spawns background I/O workers with default concurrency (`2` workers, `8:1` read/write WRR).
    pub fn new(store: EncryptedSlabStore, entropy: Arc<dyn EntropySource>) -> CoreResult<Self> {
        Self::with_workers(store, entropy, DEFAULT_IO_WORKERS)
    }

    /// Spawns `num_workers` (clamped to at least 1) background I/O threads serving the
    /// high-priority read queue and low-priority write queue.
    pub fn with_workers(
        store: EncryptedSlabStore,
        entropy: Arc<dyn EntropySource>,
        num_workers: usize,
    ) -> CoreResult<Self> {
        let worker_count = num_workers.max(1);
        let store = Arc::new(RwLock::new(store));
        let queue = Arc::new((
            Mutex::new(IoQueueState {
                high_prio_reads: VecDeque::new(),
                low_prio_writes: VecDeque::new(),
                consecutive_reads: 0,
                wrr_read_weight: DEFAULT_WRR_READ_WEIGHT,
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let mut handles = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let store_ref = Arc::clone(&store);
            let queue_ref = Arc::clone(&queue);
            let entropy_ref = Arc::clone(&entropy);
            let handle = thread::Builder::new()
                .name(format!("tv-slab-io-{idx}"))
                .spawn(move || worker_loop(&store_ref, &queue_ref, &entropy_ref))
                .map_err(|e| CoreError::IoError(e.to_string()))?;
            handles.push(handle);
        }

        Ok(Self {
            store,
            queue,
            workers: Mutex::new(handles),
        })
    }

    /// Registers a domain root key on the underlying [`EncryptedSlabStore`].
    pub fn register_domain_key(
        &self,
        domain: IsolationDomainId,
        key_version: u32,
        root_key: [u8; 32],
    ) -> CoreResult<()> {
        let mut guard = self
            .store
            .write()
            .map_err(|_| CoreError::IoError("slab store lock poisoned".to_string()))?;
        guard.register_domain_key(domain, key_version, root_key);
        Ok(())
    }

    /// Revokes a domain key version on the underlying [`EncryptedSlabStore`], immediately
    /// zeroizing the stored key material.
    pub fn revoke_key_version(
        &self,
        domain: IsolationDomainId,
        key_version: u32,
    ) -> CoreResult<()> {
        let mut guard = self
            .store
            .write()
            .map_err(|_| CoreError::IoError("slab store lock poisoned".to_string()))?;
        guard.revoke_key_version(domain, key_version);
        Ok(())
    }

    /// Returns the number of committed logical slots in the underlying store.
    pub fn committed_slot_count(&self) -> CoreResult<usize> {
        let guard = self
            .store
            .read()
            .map_err(|_| CoreError::IoError("slab store lock poisoned".to_string()))?;
        Ok(guard.committed_slot_count())
    }

    /// Returns the current byte length of `kv_data.slab`.
    pub fn slab_file_len(&self) -> CoreResult<u64> {
        let guard = self
            .store
            .read()
            .map_err(|_| CoreError::IoError("slab store lock poisoned".to_string()))?;
        guard.slab_file_len()
    }

    /// Non-blocking submission of a high-priority read batch.
    ///
    /// Returns immediately with a [`SlabReadBatchHandle`] so compute can overlap SSD reads
    /// and ChaCha20-Poly1305 AEAD verification.
    #[must_use]
    pub fn submit_read_batch(&self, reqs: Vec<SlabReadRequest>) -> SlabReadBatchHandle {
        let (tx, rx) = mpsc::channel();
        let (lock, cv) = &*self.queue;
        match lock.lock() {
            Ok(mut state) => {
                if state.shutdown {
                    let _ = tx.send(Err(CoreError::IoError(
                        "async slab I/O link is shut down".to_string(),
                    )));
                } else {
                    state.high_prio_reads.push_back(ReadJob {
                        reqs,
                        responder: tx,
                    });
                    cv.notify_one();
                }
            }
            Err(_) => {
                let _ = tx.send(Err(CoreError::IoError(
                    "async slab I/O queue lock poisoned".to_string(),
                )));
            }
        }
        SlabReadBatchHandle { rx }
    }

    /// Blocks until the submitted read batch completes and returns per-request
    /// `PersistLookupResult<[u8; 4096]>`.
    pub fn finish_read_batch(
        &self,
        handle: SlabReadBatchHandle,
    ) -> CoreResult<Vec<PersistLookupResult<[u8; SLAB_PAGE_SIZE]>>> {
        handle.rx.recv().map_err(|_| {
            CoreError::IoError(
                "async slab I/O worker terminated before completing read batch".to_string(),
            )
        })?
    }

    /// Enforces `producer_ticket` device waits on `d2h_queue` synchronously, then enqueues
    /// the write batch onto the low-priority durable write queue.
    pub fn submit_write_batch(
        &self,
        writes: Vec<SlabWriteRequest>,
        d2h_queue: TimelineId,
        tracker: &dyn EventTracker,
    ) -> CoreResult<SlabWriteBatchHandle> {
        let mut req = CompletionSet::new();
        let mut has_ticket = false;
        for w in &writes {
            if let Some(pt) = w.producer_ticket {
                req.insert_ticket(pt);
                has_ticket = true;
            }
        }
        if has_ticket && !tracker.queue_dominates(d2h_queue, &req) {
            tracker.enqueue_device_wait(d2h_queue, &req)?;
        }

        let (tx, rx) = mpsc::channel();
        if writes.is_empty() {
            let _ = tx.send(Ok(()));
            return Ok(SlabWriteBatchHandle { rx });
        }

        let (lock, cv) = &*self.queue;
        let mut state = lock
            .lock()
            .map_err(|_| CoreError::IoError("async slab I/O queue lock poisoned".to_string()))?;
        if state.shutdown {
            return Err(CoreError::IoError(
                "async slab I/O link is shut down".to_string(),
            ));
        }
        state.low_prio_writes.push_back(WriteJob {
            writes,
            responder: tx,
        });
        cv.notify_one();
        Ok(SlabWriteBatchHandle { rx })
    }

    /// Blocks until the submitted write batch has been durably persisted and indexed.
    pub fn finish_write_batch(&self, handle: SlabWriteBatchHandle) -> CoreResult<()> {
        handle.rx.recv().map_err(|_| {
            CoreError::IoError(
                "async slab I/O worker terminated before completing write batch".to_string(),
            )
        })?
    }

    /// Signals all background worker threads to drain pending work and exit, then joins them.
    pub fn shutdown(&self) {
        let (lock, cv) = &*self.queue;
        {
            let mut state = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.shutdown = true;
            cv.notify_all();
        }
        let handles: Vec<JoinHandle<()>> = {
            let mut guard = self
                .workers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::take(&mut *guard)
        };
        for h in handles {
            let _ = h.join();
        }
    }
}

impl Drop for AsyncSlabIoLink {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(
    store: &Arc<RwLock<EncryptedSlabStore>>,
    queue: &Arc<(Mutex<IoQueueState>, Condvar)>,
    entropy: &Arc<dyn EntropySource>,
) {
    let (lock, cv) = &**queue;
    loop {
        let next_job = {
            let mut state = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while state.high_prio_reads.is_empty()
                && state.low_prio_writes.is_empty()
                && !state.shutdown
            {
                state = cv
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }

            let serve_read = !state.high_prio_reads.is_empty()
                && (state.low_prio_writes.is_empty()
                    || state.consecutive_reads < state.wrr_read_weight);

            if serve_read {
                state.consecutive_reads = state.consecutive_reads.saturating_add(1);
                state.high_prio_reads.pop_front().map(DispatchedJob::Read)
            } else if let Some(w) = state.low_prio_writes.pop_front() {
                state.consecutive_reads = 0;
                Some(DispatchedJob::Write(w))
            } else if let Some(r) = state.high_prio_reads.pop_front() {
                state.consecutive_reads = state.consecutive_reads.saturating_add(1);
                Some(DispatchedJob::Read(r))
            } else {
                None
            }
        };

        let Some(job) = next_job else {
            return;
        };

        match job {
            DispatchedJob::Read(read_job) => {
                let res = match store.read() {
                    Ok(guard) => {
                        let mut out = Vec::with_capacity(read_job.reqs.len());
                        for req in &read_job.reqs {
                            out.push(guard.load_page(&req.slot_locator, &req.expected_branch));
                        }
                        Ok(out)
                    }
                    Err(_) => Err(CoreError::IoError("slab store lock poisoned".to_string())),
                };
                let _ = read_job.responder.send(res);
            }
            DispatchedJob::Write(write_job) => {
                let res = match store.write() {
                    Ok(mut guard) => guard
                        .persist_pages_committed(&write_job.writes, entropy.as_ref())
                        .map(|_| ()),
                    Err(_) => Err(CoreError::IoError("slab store lock poisoned".to_string())),
                };
                let _ = write_job.responder.send(res);
            }
        }
    }
}

fn enforce_producer_wait(
    producer_ticket: Option<SubmissionTicket>,
    d2h_queue: TimelineId,
    tracker: &dyn EventTracker,
) -> CoreResult<()> {
    if let Some(pt) = producer_ticket {
        let mut req = CompletionSet::new();
        req.insert_ticket(pt);
        if !tracker.queue_dominates(d2h_queue, &req) {
            tracker.enqueue_device_wait(d2h_queue, &req)?;
        }
    }
    Ok(())
}

/// Computes a deterministic 256-bit cryptographic commitment over a [`BranchIdentity`].
#[must_use]
pub fn compute_branch_commitment(branch: &BranchIdentity) -> [u8; 32] {
    let mut buf = Vec::with_capacity(104);
    buf.extend_from_slice(&branch.domain.raw().to_le_bytes());
    buf.extend_from_slice(&branch.artifact_digest_128);
    buf.extend_from_slice(&(branch.logical_start_token as u64).to_le_bytes());
    buf.extend_from_slice(&(branch.logical_end_token as u64).to_le_bytes());
    buf.extend_from_slice(&branch.parent_prefix_sha256);
    buf.extend_from_slice(&branch.current_tokens_sha256);
    sha256(&buf)
}

fn build_slab_aad(
    slot_id: u64,
    key_version: u32,
    writer_gen: u64,
    boot_salt: &[u8; 16],
    branch: &BranchIdentity,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(144);
    aad.extend_from_slice(&SLAB_FORMAT_VERSION.to_le_bytes());
    aad.extend_from_slice(&slot_id.to_le_bytes());
    aad.extend_from_slice(&branch.domain.raw().to_le_bytes());
    aad.extend_from_slice(&key_version.to_le_bytes());
    aad.extend_from_slice(&writer_gen.to_le_bytes());
    aad.extend_from_slice(boot_salt);
    aad.extend_from_slice(&branch.artifact_digest_128);
    aad.extend_from_slice(&(branch.logical_start_token as u64).to_le_bytes());
    aad.extend_from_slice(&(branch.logical_end_token as u64).to_le_bytes());
    aad.extend_from_slice(&branch.parent_prefix_sha256);
    aad.extend_from_slice(&branch.current_tokens_sha256);
    aad
}

fn encrypt_page_in_place(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    page: &mut [u8; SLAB_PAGE_SIZE],
) -> CoreResult<[u8; 16]> {
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    let tag = cipher
        .encrypt_in_place_detached(Nonce::from_slice(nonce), aad, page.as_mut_slice())
        .map_err(|_| CoreError::ArtifactVerify("ChaCha20-Poly1305 encryption failed"))?;
    let mut tag_out = [0_u8; 16];
    tag_out.copy_from_slice(tag.as_slice());
    Ok(tag_out)
}

fn decrypt_page_in_place(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    page: &mut [u8; SLAB_PAGE_SIZE],
    tag: &[u8; 16],
) -> bool {
    let cipher = ChaCha20Poly1305::new(Key::from_slice(key));
    cipher
        .decrypt_in_place_detached(
            Nonce::from_slice(nonce),
            aad,
            page.as_mut_slice(),
            Tag::from_slice(tag),
        )
        .is_ok()
}

fn parse_and_verify_index(
    raw: &[u8],
    slab_len: u64,
) -> Option<(u64, HashMap<String, SlabSlotMeta>)> {
    if raw.len() < 32 + 24 {
        return None;
    }
    let expected_digest = &raw[..32];
    let payload = &raw[32..];
    if sha256(payload).as_slice() != expected_digest {
        return None;
    }
    if &payload[..8] != SLAB_INDEX_MAGIC {
        return None;
    }

    let mut pos = 8_usize;
    let next_slot_id = read_u64_le(payload, &mut pos)?;
    let entry_count = usize::try_from(read_u64_le(payload, &mut pos)?).ok()?;

    let mut map = HashMap::with_capacity(entry_count);
    let mut max_slot_end = 0_u64;

    for _ in 0..entry_count {
        let loc_len = usize::try_from(read_u32_le(payload, &mut pos)?).ok()?;
        if pos.checked_add(loc_len)? > payload.len() {
            return None;
        }
        let locator = std::str::from_utf8(&payload[pos..pos + loc_len])
            .ok()?
            .to_string();
        pos += loc_len;

        let slot_id = read_u64_le(payload, &mut pos)?;
        let key_version = read_u32_le(payload, &mut pos)?;
        let writer_gen = read_u64_le(payload, &mut pos)?;
        let boot_salt = read_array::<16>(payload, &mut pos)?;
        let nonce = read_array::<12>(payload, &mut pos)?;
        let tag = read_array::<16>(payload, &mut pos)?;
        let domain_raw = read_u64_le(payload, &mut pos)?;
        let branch_commitment_sha256 = read_array::<32>(payload, &mut pos)?;

        let slot_end_id = slot_id.checked_add(1)?;
        let required_bytes = slot_end_id.checked_mul(SLAB_PAGE_SIZE as u64)?;
        if slab_len < required_bytes {
            return None;
        }
        if slot_end_id > max_slot_end {
            max_slot_end = slot_end_id;
        }

        map.insert(
            locator,
            SlabSlotMeta {
                slot_id,
                key_version,
                writer_gen,
                boot_salt,
                nonce,
                tag,
                domain_raw,
                branch_commitment_sha256,
            },
        );
    }

    if pos != payload.len() {
        return None;
    }
    Some((next_slot_id.max(max_slot_end), map))
}

fn read_u32_le(src: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let slice = src.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(src: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let slice = src.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_array<const N: usize>(src: &[u8], pos: &mut usize) -> Option<[u8; N]> {
    let end = pos.checked_add(N)?;
    let slice = src.get(*pos..end)?;
    *pos = end;
    let mut out = [0_u8; N];
    out.copy_from_slice(slice);
    Some(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensvode_backend_event::{ControllableEventTracker, TicketIssuer};
    use tensvode_core_types::{DeviceId, TokenId};

    struct TestEntropy(AtomicU64);

    impl TestEntropy {
        fn new(seed: u64) -> Self {
            Self(AtomicU64::new(seed))
        }
    }

    impl EntropySource for TestEntropy {
        fn fill_random_bytes(&self, dest: &mut [u8]) -> CoreResult<()> {
            let v = self.0.fetch_add(1, Ordering::Relaxed);
            for (i, b) in dest.iter_mut().enumerate() {
                *b = ((v >> ((i % 8) * 8)) as u8).wrapping_add((i as u8).wrapping_mul(17));
            }
            Ok(())
        }
    }

    fn make_page(seed: u8) -> [u8; SLAB_PAGE_SIZE] {
        let mut page = [0_u8; SLAB_PAGE_SIZE];
        for (i, b) in page.iter_mut().enumerate() {
            *b = seed.wrapping_add((i as u8).wrapping_mul(31));
        }
        page
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tv_kv_slab_{}_{}_{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn exact_4kib_aligned_offsets_in_slab_file() {
        let dir = temp_dir("aligned");
        let entropy = TestEntropy::new(0x1111_2222);
        let tracker = ControllableEventTracker::new();
        let q_d2h = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 1,
        };
        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(3).unwrap());
        let mut store = EncryptedSlabStore::open(&dir, 1, &entropy).unwrap();
        store.register_domain_key(dom, 1, [0x5a; 32]);

        let num_slots = 5_u64;
        for i in 0..num_slots {
            let parent = [TokenId(1), TokenId(2)];
            let block = [TokenId(10 + i as u32), TokenId(20 + i as u32)];
            let branch =
                BranchIdentity::compute(dom, [0x11; 16], (i as usize) * 2, &parent, &block);
            let page = make_page(i as u8 + 1);
            let meta = store
                .persist_page(
                    &format!("slot_{i}"),
                    1,
                    &branch,
                    &page,
                    None,
                    q_d2h,
                    &tracker,
                    &entropy,
                )
                .unwrap();
            assert_eq!(meta.slot_id, i);
        }

        let file_len = fs::metadata(store.slab_file_path()).unwrap().len();
        assert_eq!(file_len, num_slots * (SLAB_PAGE_SIZE as u64));
        assert_eq!(store.slab_file_len().unwrap(), num_slots * 4096);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_async_read_batch_overlaps_work_and_recovers_exact_pages() {
        let dir = temp_dir("async_split");
        let entropy = Arc::new(TestEntropy::new(0x3333_4444));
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

        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(9).unwrap());
        let mut store = EncryptedSlabStore::open(&dir, 2, entropy.as_ref()).unwrap();
        store.register_domain_key(dom, 1, [0xa5; 32]);

        let link = AsyncSlabIoLink::with_workers(store, entropy, 2).unwrap();

        let mut branches = Vec::new();
        let mut expected_pages = Vec::new();
        let mut write_reqs = Vec::new();
        for i in 0..4_u32 {
            let parent = [TokenId(100), TokenId(200)];
            let block = [TokenId(300 + i), TokenId(400 + i)];
            let branch =
                BranchIdentity::compute(dom, [0x22; 16], (i as usize) * 2, &parent, &block);
            let page = make_page((i as u8) * 13 + 7);
            write_reqs.push(SlabWriteRequest {
                slot_locator: format!("blk_{i}"),
                key_version: 1,
                branch: branch.clone(),
                page,
                producer_ticket: if i == 0 { Some(prod_ticket) } else { None },
            });
            branches.push(branch);
            expected_pages.push(page);
        }

        let write_handle = link
            .submit_write_batch(write_reqs, q_d2h, &tracker)
            .unwrap();
        // Verify producer_ticket wait was recorded synchronously BEFORE async write completed.
        let mut req_set = CompletionSet::new();
        req_set.insert_ticket(prod_ticket);
        assert!(tracker.queue_dominates(q_d2h, &req_set));

        link.finish_write_batch(write_handle).unwrap();
        assert_eq!(link.slab_file_len().unwrap(), 4 * 4096);

        // Phase 1: submit_read_batch returns immediately (non-blocking).
        let read_reqs: Vec<SlabReadRequest> = (0..4)
            .map(|i| SlabReadRequest {
                slot_locator: format!("blk_{i}"),
                expected_branch: branches[i].clone(),
            })
            .collect();
        let read_handle = link.submit_read_batch(read_reqs);

        // Simulated concurrent GPU/CPU compute overlapping SSD read + AEAD decrypt.
        let mut acc = 0_u64;
        for step in 0..1024_u64 {
            acc = acc.wrapping_add(step.wrapping_mul(step));
        }
        assert!(acc > 0);

        // Phase 2: finish_read_batch collects exact verified 4 KiB pages.
        let results = link.finish_read_batch(read_handle).unwrap();
        assert_eq!(results.len(), 4);
        for (idx, res) in results.into_iter().enumerate() {
            assert_eq!(res, PersistLookupResult::Hit(expected_pages[idx]));
        }

        link.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrong_branch_identity_at_same_locator_returns_cache_miss() {
        let dir = temp_dir("wrong_branch");
        let entropy = TestEntropy::new(0x5555_6666);
        let tracker = ControllableEventTracker::new();
        let q_d2h = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 1,
        };
        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(12).unwrap());
        let mut store = EncryptedSlabStore::open(&dir, 1, &entropy).unwrap();
        store.register_domain_key(dom, 1, [0x3c; 32]);

        let parent_a = [TokenId(1), TokenId(2)];
        let parent_b = [TokenId(1), TokenId(99)];
        let block = [TokenId(5), TokenId(6)];
        let branch_a = BranchIdentity::compute(dom, [0xcd; 16], 2, &parent_a, &block);
        let branch_b = BranchIdentity::compute(dom, [0xcd; 16], 2, &parent_b, &block);
        let page = make_page(0x7f);

        store
            .persist_page(
                "shared_off_2",
                1,
                &branch_a,
                &page,
                None,
                q_d2h,
                &tracker,
                &entropy,
            )
            .unwrap();

        assert_eq!(
            store.load_page("shared_off_2", &branch_a),
            PersistLookupResult::Hit(page)
        );
        assert!(matches!(
            store.load_page("shared_off_2", &branch_b),
            PersistLookupResult::CacheMiss(_)
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn key_revocation_wipes_key_and_returns_cache_miss() {
        let dir = temp_dir("revocation");
        let entropy = Arc::new(TestEntropy::new(0x7777_8888));
        let tracker = ControllableEventTracker::new();
        let q_d2h = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 1,
        };
        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(21).unwrap());
        let mut store = EncryptedSlabStore::open(&dir, 1, entropy.as_ref()).unwrap();
        store.register_domain_key(dom, 1, [0x99; 32]);
        let link = AsyncSlabIoLink::new(store, entropy).unwrap();

        let branch = BranchIdentity::compute(dom, [0xef; 16], 0, &[], &[TokenId(7), TokenId(8)]);
        let page = make_page(0x44);
        let wh = link
            .submit_write_batch(
                vec![SlabWriteRequest {
                    slot_locator: "k0".to_string(),
                    key_version: 1,
                    branch: branch.clone(),
                    page,
                    producer_ticket: None,
                }],
                q_d2h,
                &tracker,
            )
            .unwrap();
        link.finish_write_batch(wh).unwrap();

        // Hit before revocation.
        let rh1 = link.submit_read_batch(vec![SlabReadRequest {
            slot_locator: "k0".to_string(),
            expected_branch: branch.clone(),
        }]);
        assert_eq!(
            link.finish_read_batch(rh1).unwrap(),
            vec![PersistLookupResult::Hit(page)]
        );

        // Revoke key -> deterministic CacheMiss.
        link.revoke_key_version(dom, 1).unwrap();
        let rh2 = link.submit_read_batch(vec![SlabReadRequest {
            slot_locator: "k0".to_string(),
            expected_branch: branch,
        }]);
        let res = link.finish_read_batch(rh2).unwrap();
        assert_eq!(res.len(), 1);
        assert!(matches!(res[0], PersistLookupResult::CacheMiss(_)));

        link.shutdown();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reopen_recovers_committed_dual_generation_index_cleanly() {
        let dir = temp_dir("reopen_recovery");
        let entropy = TestEntropy::new(0x9999_aaaa);
        let tracker = ControllableEventTracker::new();
        let q_d2h = TimelineId {
            device: DeviceId(0),
            generation: 1,
            queue: 1,
        };
        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(33).unwrap());
        let branch0 = BranchIdentity::compute(dom, [0xab; 16], 0, &[], &[TokenId(1), TokenId(2)]);
        let branch1 = BranchIdentity::compute(
            dom,
            [0xab; 16],
            2,
            &[TokenId(1), TokenId(2)],
            &[TokenId(3), TokenId(4)],
        );
        let page0 = make_page(0x11);
        let page1 = make_page(0x22);

        {
            let mut store = EncryptedSlabStore::open(&dir, 4, &entropy).unwrap();
            store.register_domain_key(dom, 1, [0x66; 32]);
            store
                .persist_page("s0", 1, &branch0, &page0, None, q_d2h, &tracker, &entropy)
                .unwrap();
            store
                .persist_page("s1", 1, &branch1, &page1, None, q_d2h, &tracker, &entropy)
                .unwrap();
        }

        // Simulate a corrupted newer generation index file: recovery must fall back to gen 2.
        fs::write(dir.join("slab_index_gen_3.idx"), b"corrupted_slab_index").unwrap();

        let mut reopened = EncryptedSlabStore::open(&dir, 5, &entropy).unwrap();
        reopened.register_domain_key(dom, 1, [0x66; 32]);
        assert_eq!(reopened.committed_slot_count(), 2);
        assert_eq!(reopened.slab_file_len().unwrap(), 2 * 4096);
        assert_eq!(
            reopened.load_page("s0", &branch0),
            PersistLookupResult::Hit(page0)
        );
        assert_eq!(
            reopened.load_page("s1", &branch1),
            PersistLookupResult::Hit(page1)
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
