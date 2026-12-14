//! High-throughput MFlashKV contiguous-extent NVMe slab + LMCache `ChunkedTokenDatabase`
//! warm-tier persistence bridge for `Qwen4PrefixLruCache`.
//!
//! Design:
//! - Allocates a single contiguous 4 KiB-aligned (`SLAB_PAGE_SIZE`) page extent per snapshot in
//!   `mflashkv_slab.bin` via positioned I/O (`pread`/`pwrite`, zero `mmap`, 100% safe Rust).
//! - Default plaintext fast path (`TV_QWEN4_SSD_ENCRYPT` unset or false): zero extra heap copy
//!   on write, single contiguous multi-megabyte read/write syscall, strict `IsolationDomainId`,
//!   `model_fingerprint`, exact `BranchIdentity` commitment, and 4-lane 64-bit integrity checksum.
//! - Opt-in encrypted path (`TV_QWEN4_SSD_ENCRYPT=1` or `true`): parallel 64 KiB ChaCha20-Poly1305
//!   AEAD blocks across up to 8 worker threads with HKDF-SHA256 subkeys derived from persistent
//!   `slab_key.bin` (0600 on Unix), inline `[ciphertext | 16-byte tag]` written/read in one
//!   contiguous extent I/O, and explicit zeroization of key material and buffers on use and `Drop`.
//! - Compact JSON manifest (`prefix_index.json`, typically `< 10 KB`) storing one extent record
//!   per snapshot instead of per-page JSON arrays.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, compiler_fence};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_kv_core::CacheIsolationKey;
use tensvode_kv_index::{ChunkedTokenDatabase, LMCACHE_CHUNK_TOKENS};
use tensvode_kv_persist::chacha20poly1305::{aead_open, aead_seal};
use tensvode_kv_persist::{BranchIdentity, SLAB_PAGE_SIZE, compute_branch_commitment};
use tensvode_loader_manifest::sha2::{hkdf_sha256_32, sha256};

const ENV_SSD_CACHE_DIR: &str = "TV_QWEN4_SSD_CACHE_DIR";
const ENV_SSD_CACHE_MAX_PAGES: &str = "TV_QWEN4_SSD_CACHE_MAX_PAGES";
const ENV_SSD_ENCRYPT: &str = "TV_QWEN4_SSD_ENCRYPT";
const ENV_SSD_SYNC: &str = "TV_QWEN4_SSD_SYNC";
const ENV_SSD_KEY_FILE: &str = "TV_QWEN4_SSD_KEY_FILE";

const DEFAULT_MAX_PAGES: usize = 65_536;
const AEAD_BLOCK_SIZE: usize = 64 * 1024;
const AEAD_TAG_LEN: usize = 16;
const ENC_BLOCK_STRIDE: usize = AEAD_BLOCK_SIZE + AEAD_TAG_LEN;
const MAX_AEAD_THREADS: usize = 8;

const KEY_FILENAME: &str = "slab_key.bin";
const SLAB_FILENAME: &str = "mflashkv_slab.bin";
const MANIFEST_FILENAME: &str = "prefix_index.json";
const ENC_MANIFEST_MAGIC: &[u8; 8] = b"TVMIDX3\0";
const MANIFEST_VERSION: u32 = 2;
const BLOCK_FORMAT_VERSION: u32 = 2;

static FALLBACK_ENTROPY_CTR: AtomicU64 = AtomicU64::new(1);

/// Configuration for `Qwen4SsdKvBridge`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SsdKvBridgeConfig {
    /// Maximum capacity of `mflashkv_slab.bin` in 4 KiB pages.
    pub max_pages: usize,
    /// Opt-in ChaCha20-Poly1305 AEAD encryption (`TV_QWEN4_SSD_ENCRYPT=1|true`). Default: `false`.
    pub encrypt: bool,
    /// Flush slab and manifest with `sync_all()` on every persist (`TV_QWEN4_SSD_SYNC=1|true`).
    /// Default: `false` (atomic manifest rename without blocking per-turn fsync barriers).
    pub sync_on_write: bool,
}

impl Default for SsdKvBridgeConfig {
    fn default() -> Self {
        Self {
            max_pages: DEFAULT_MAX_PAGES,
            encrypt: false,
            sync_on_write: false,
        }
    }
}

impl SsdKvBridgeConfig {
    /// Reads bridge configuration from environment variables with fast plaintext defaults.
    #[must_use]
    pub fn from_env() -> Self {
        let max_pages = std::env::var(ENV_SSD_CACHE_MAX_PAGES)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_MAX_PAGES);
        let encrypt = env_flag_enabled(ENV_SSD_ENCRYPT);
        let sync_on_write = env_flag_enabled(ENV_SSD_SYNC);
        Self {
            max_pages,
            encrypt,
            sync_on_write,
        }
    }
}

fn env_flag_enabled(var: &str) -> bool {
    std::env::var(var).ok().is_some_and(|v| {
        let lower = v.trim().to_ascii_lowercase();
        lower == "1" || lower == "true"
    })
}

/// Runtime telemetry for the NVMe SSD KV warm-tier bridge.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SsdKvBridgeStats {
    pub encrypted: bool,
    pub hits: u64,
    pub misses: u64,
    pub persisted_snapshots: u64,
    pub bytes_written: u64,
    pub bytes_read: u64,
    pub bytes_written_encrypted: u64,
    pub bytes_read_decrypted: u64,
    pub last_restore_ms: f64,
    pub last_persist_ms: f64,
    pub last_persist_mb_s: f64,
    pub last_restore_mb_s: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SnapshotManifestEntry {
    domain_raw: u64,
    model_fp_sha256: [u8; 32],
    branch_commitment: [u8; 32],
    start_page: u64,
    num_pages: u64,
    byte_len: u64,
    encrypted: bool,
    salt: [u8; 16],
    base_nonce: [u8; 12],
    checksum_u64: u64,
    write_seq: u64,
    prefix_tokens: Vec<TokenId>,
}

fn io_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::IoError(e.to_string())
}

/// Portable positioned file I/O wrapper (ZERO `mmap`, 100% safe Rust).
struct SlabFile {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: std::sync::Mutex<File>,
}

impl SlabFile {
    fn open_rw(path: &Path) -> CoreResult<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(io_err)?;
        #[cfg(unix)]
        {
            Ok(Self { file })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                file: std::sync::Mutex::new(file),
            })
        }
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> CoreResult<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(buf, offset).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut g = self.file.lock().map_err(|_| io_err("slab lock poisoned"))?;
            g.seek(SeekFrom::Start(offset)).map_err(io_err)?;
            g.read_exact(buf).map_err(io_err)
        }
    }

    fn write_all_at(&self, buf: &[u8], offset: u64) -> CoreResult<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.write_all_at(buf, offset).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut g = self.file.lock().map_err(|_| io_err("slab lock poisoned"))?;
            g.seek(SeekFrom::Start(offset)).map_err(io_err)?;
            g.write_all(buf).map_err(io_err)
        }
    }

    fn sync_all(&self) -> CoreResult<()> {
        #[cfg(unix)]
        {
            self.file.sync_all().map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            self.file
                .lock()
                .map_err(|_| io_err("slab lock poisoned"))?
                .sync_all()
                .map_err(io_err)
        }
    }

    fn len(&self) -> CoreResult<u64> {
        #[cfg(unix)]
        {
            self.file.metadata().map(|m| m.len()).map_err(io_err)
        }
        #[cfg(not(unix))]
        {
            self.file
                .lock()
                .map_err(|_| io_err("slab lock poisoned"))?
                .metadata()
                .map(|m| m.len())
                .map_err(io_err)
        }
    }
}

/// Contiguous-extent 4 KiB NVMe SSD slab + LMCache `ChunkedTokenDatabase` warm-tier bridge for
/// persisting and restoring `Qwen4PrefixSnapshot` byte blobs across LRU evictions and restarts.
pub struct Qwen4SsdKvBridge {
    dir: PathBuf,
    model_fp_sha256: [u8; 32],
    config: SsdKvBridgeConfig,
    master_key: Option<[u8; 32]>,
    slab_file: SlabFile,
    chunk_db: ChunkedTokenDatabase,
    entries: Vec<SnapshotManifestEntry>,
    next_page_id: u64,
    nonce_counter: u64,
    write_seq: u64,
    stats: SsdKvBridgeStats,
}

impl Drop for Qwen4SsdKvBridge {
    fn drop(&mut self) {
        if let Some(ref mut key) = self.master_key {
            zeroize_bytes(key);
        }
        zeroize_bytes(&mut self.model_fp_sha256);
    }
}

impl Qwen4SsdKvBridge {
    /// Opens a bridge when `TV_QWEN4_SSD_CACHE_DIR` is set and non-empty, scoping files by
    /// `model_fingerprint` so distinct models and quantizations never collide.
    #[must_use]
    pub fn open_from_env(model_fingerprint: &str) -> Option<Self> {
        let trimmed = std::env::var(ENV_SSD_CACHE_DIR).ok()?;
        let trimmed = trimmed.trim();
        if trimmed.is_empty() {
            return None;
        }
        let cfg = SsdKvBridgeConfig::from_env();
        let fp = sha256(model_fingerprint.as_bytes());
        Self::open_with_config(
            PathBuf::from(trimmed).join(format!("m_{}", encode_hex(&fp[..8]))),
            model_fingerprint,
            cfg,
        )
        .ok()
    }

    /// Opens or creates the persistent NVMe SSD warm-tier bridge in `dir` with default fast
    /// plaintext mode (`encrypt = false`, `sync_on_write = false`).
    pub fn open(
        dir: impl AsRef<Path>,
        model_fingerprint: &str,
        max_pages: usize,
    ) -> CoreResult<Self> {
        Self::open_with_config(
            dir,
            model_fingerprint,
            SsdKvBridgeConfig {
                max_pages,
                encrypt: false,
                sync_on_write: false,
            },
        )
    }

    /// Opens or creates the persistent NVMe SSD warm-tier bridge in `dir` with explicit config,
    /// without truncating existing slab pages, reloading `prefix_index.json` into
    /// `ChunkedTokenDatabase`.
    pub fn open_with_config(
        dir: impl AsRef<Path>,
        model_fingerprint: &str,
        cfg: SsdKvBridgeConfig,
    ) -> CoreResult<Self> {
        if cfg.max_pages == 0 {
            return Err(CoreError::Config("max_pages must be greater than zero"));
        }
        if model_fingerprint.is_empty() {
            return Err(CoreError::Config("model_fingerprint must not be empty"));
        }
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir).map_err(io_err)?;
        // TV-09: Support external key storage outside the cache directory via `TV_QWEN4_SSD_KEY_FILE`.
        let key_path = std::env::var(ENV_SSD_KEY_FILE)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map_or_else(|| dir.join(KEY_FILENAME), PathBuf::from);
        if let Some(kp) = key_path.parent() {
            if !kp.as_os_str().is_empty() {
                fs::create_dir_all(kp).map_err(io_err)?;
            }
        }
        let master_key = if cfg.encrypt {
            Some(load_or_create_master_key(&key_path)?)
        } else if key_path.is_file() {
            load_or_create_master_key(&key_path).ok()
        } else {
            None
        };
        let slab_file = SlabFile::open_rw(&dir.join(SLAB_FILENAME))?;
        let slab_len = slab_file.len()?;
        let stats = SsdKvBridgeStats {
            encrypted: cfg.encrypt,
            ..SsdKvBridgeStats::default()
        };
        let mut bridge = Self {
            dir,
            model_fp_sha256: sha256(model_fingerprint.as_bytes()),
            config: cfg,
            master_key,
            slab_file,
            chunk_db: ChunkedTokenDatabase::new(),
            entries: Vec::new(),
            next_page_id: 0,
            nonce_counter: 0,
            write_seq: 0,
            stats,
        };
        bridge.reload_manifest(slab_len);
        Ok(bridge)
    }

    #[must_use]
    pub const fn stats(&self) -> SsdKvBridgeStats {
        self.stats
    }

    #[must_use]
    pub const fn config(&self) -> SsdKvBridgeConfig {
        self.config
    }

    #[must_use]
    pub fn slab_file_path(&self) -> PathBuf {
        self.dir.join(SLAB_FILENAME)
    }

    #[must_use]
    pub fn key_file_path(&self) -> PathBuf {
        self.dir.join(KEY_FILENAME)
    }

    #[must_use]
    pub fn manifest_path(&self) -> PathBuf {
        self.dir.join(MANIFEST_FILENAME)
    }

    #[must_use]
    pub fn cached_snapshot_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.model_fp_sha256 == self.model_fp_sha256)
            .count()
    }

    /// Persists `snapshot_bytes` into a single contiguous 4 KiB-aligned page extent in
    /// `mflashkv_slab.bin` and atomically updates `ChunkedTokenDatabase` + `prefix_index.json`.
    ///
    /// - When `config.encrypt == false`: writes directly from `snapshot_bytes` with zero extra
    ///   multi-megabyte heap copy, protecting integrity with a fast 64-bit checksum plus
    ///   `(domain_id, model_fingerprint, branch_commitment)`.
    /// - When `config.encrypt == true`: seals 64 KiB blocks in parallel across up to 8 threads
    ///   using ChaCha20-Poly1305 AEAD and writes the entire extent in one contiguous syscall.
    pub fn persist_snapshot(
        &mut self,
        domain_id: IsolationDomainId,
        prefix_tokens: &[TokenId],
        snapshot_bytes: &[u8],
    ) -> CoreResult<usize> {
        if prefix_tokens.is_empty() || snapshot_bytes.is_empty() {
            return Err(CoreError::InvalidLayout(
                "prefix_tokens and snapshot_bytes must not be empty",
            ));
        }
        let started = Instant::now();
        let byte_len = snapshot_bytes.len();
        let byte_len_u64 = byte_len as u64;
        let checksum_u64 = fast_checksum_u64(snapshot_bytes);
        let branch = BranchIdentity::compute(
            domain_id,
            first_16(&self.model_fp_sha256),
            0,
            &[],
            prefix_tokens,
        );
        let branch_commitment = compute_branch_commitment(&branch);

        let num_pages = if self.config.encrypt {
            let num_blocks = byte_len.div_ceil(AEAD_BLOCK_SIZE);
            let enc_len = encrypted_payload_len(byte_len, num_blocks)?;
            enc_len.div_ceil(SLAB_PAGE_SIZE)
        } else {
            byte_len.div_ceil(SLAB_PAGE_SIZE)
        };
        if num_pages > self.config.max_pages {
            return Err(CoreError::ResourceExhausted(
                "snapshot exceeds SSD slab max_pages capacity",
            ));
        }

        let (start_page, evicted_any) = self.allocate_contiguous_extent(num_pages as u64)?;
        let start_offset = start_page
            .checked_mul(SLAB_PAGE_SIZE as u64)
            .ok_or(CoreError::ResourceExhausted("slab offset overflow"))?;

        let (salt, base_nonce) = if self.config.encrypt {
            let master_key = self
                .master_key
                .ok_or(CoreError::Config("encryption enabled without master key"))?;
            let num_blocks = byte_len.div_ceil(AEAD_BLOCK_SIZE);
            let total_blocks_u32 = u32::try_from(num_blocks)
                .map_err(|_| CoreError::ResourceExhausted("block count exceeds u32"))?;
            let enc_len = encrypted_payload_len(byte_len, num_blocks)?;
            let mut salt = [0_u8; 16];
            fill_random_bytes(&mut salt)?;
            let base_ctr = self
                .nonce_counter
                .checked_add(1)
                .ok_or(CoreError::ResourceExhausted("AEAD nonce counter exhausted"))?;
            let next_ctr = base_ctr
                .checked_add(num_blocks as u64)
                .ok_or(CoreError::ResourceExhausted("AEAD nonce counter exhausted"))?;
            let mut base_nonce = [0_u8; 12];
            base_nonce[..4].copy_from_slice(&BLOCK_FORMAT_VERSION.to_le_bytes());
            base_nonce[4..12].copy_from_slice(&base_ctr.to_le_bytes());

            let mut subkey = derive_subkey(&master_key, &salt, domain_id, &self.model_fp_sha256);
            let mut slab_buf = vec![0_u8; num_pages * SLAB_PAGE_SIZE];
            let seal_ok = seal_blocks_parallel(
                &subkey,
                &base_nonce,
                domain_id,
                &self.model_fp_sha256,
                &branch_commitment,
                start_page,
                total_blocks_u32,
                byte_len_u64,
                snapshot_bytes,
                &mut slab_buf[..enc_len],
            );
            zeroize_bytes(&mut subkey);
            if !seal_ok {
                zeroize_bytes(&mut slab_buf);
                return Err(CoreError::ArtifactVerify(
                    "unexpected ChaCha20-Poly1305 block size",
                ));
            }
            let write_res = self.slab_file.write_all_at(&slab_buf, start_offset);
            zeroize_bytes(&mut slab_buf);
            write_res?;
            if self.config.sync_on_write {
                self.slab_file.sync_all()?;
            }
            self.nonce_counter = next_ctr;
            (salt, base_nonce)
        } else {
            // Plaintext zero-copy-prefix fast path: write aligned prefix directly from
            // `snapshot_bytes` and only pad the final `< 4 KiB` tail on the stack.
            let full_aligned_len = (byte_len / SLAB_PAGE_SIZE) * SLAB_PAGE_SIZE;
            if full_aligned_len > 0 {
                self.slab_file
                    .write_all_at(&snapshot_bytes[..full_aligned_len], start_offset)?;
            }
            let rem = byte_len - full_aligned_len;
            if rem > 0 {
                let mut tail_page = [0_u8; SLAB_PAGE_SIZE];
                tail_page[..rem].copy_from_slice(&snapshot_bytes[full_aligned_len..]);
                self.slab_file
                    .write_all_at(&tail_page, start_offset + full_aligned_len as u64)?;
            }
            if self.config.sync_on_write {
                self.slab_file.sync_all()?;
            }
            ([0_u8; 16], [0_u8; 12])
        };

        self.entries.retain(|e| {
            !(e.domain_raw == domain_id.raw()
                && e.model_fp_sha256 == self.model_fp_sha256
                && e.prefix_tokens.as_slice() == prefix_tokens)
        });

        self.write_seq = self.write_seq.saturating_add(1);
        let new_entry = SnapshotManifestEntry {
            domain_raw: domain_id.raw(),
            model_fp_sha256: self.model_fp_sha256,
            branch_commitment,
            start_page,
            num_pages: num_pages as u64,
            byte_len: byte_len_u64,
            encrypted: self.config.encrypt,
            salt,
            base_nonce,
            checksum_u64,
            write_seq: self.write_seq,
            prefix_tokens: prefix_tokens.to_vec(),
        };
        self.entries.push(new_entry);
        if evicted_any {
            self.rebuild_chunk_db();
        } else if let Some(last) = self.entries.last().cloned() {
            self.index_entry_in_chunk_db(&last);
        }
        self.write_manifest_atomic()?;

        let elapsed_secs = started.elapsed().as_secs_f64();
        let written_bytes = (num_pages as u64).saturating_mul(SLAB_PAGE_SIZE as u64);
        self.stats.persisted_snapshots = self.stats.persisted_snapshots.saturating_add(1);
        self.stats.bytes_written = self.stats.bytes_written.saturating_add(written_bytes);
        if self.config.encrypt {
            self.stats.bytes_written_encrypted = self
                .stats
                .bytes_written_encrypted
                .saturating_add(written_bytes);
        }
        self.stats.last_persist_ms = elapsed_secs * 1000.0;
        self.stats.last_persist_mb_s = compute_mb_s(byte_len, elapsed_secs);
        Ok(num_pages)
    }

    /// Looks up the longest exact contiguous cached prefix strictly shorter than `prompt_tokens`
    /// for `domain_id` and `model_fingerprint`, reads the entire contiguous extent in one syscall,
    /// verifies exact branch commitment and integrity (64-bit checksum or ChaCha20-Poly1305 AEAD),
    /// and returns the restored payload.
    pub fn lookup_and_load_longest_prefix(
        &mut self,
        domain_id: IsolationDomainId,
        prompt_tokens: &[TokenId],
    ) -> CoreResult<Option<(usize, Vec<u8>)>> {
        let started = Instant::now();
        if prompt_tokens.len() <= 1 {
            return Ok(self.record_miss());
        }

        // Hybrid-safe exact contiguous prefix lookup ONLY (never non-prefix RAG).
        let iso_key = build_isolation_key(domain_id, &self.model_fp_sha256);
        let matched_chunks = self
            .chunk_db
            .lookup_prefix_chunks(&iso_key, prompt_tokens)
            .len();

        let mut best: Option<(usize, usize)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let plen = e.prefix_tokens.len();
            if e.domain_raw == domain_id.raw()
                && e.model_fp_sha256 == self.model_fp_sha256
                && plen > 0
                && plen < prompt_tokens.len()
                && best.is_none_or(|(_, bl)| plen > bl)
                && plen / LMCACHE_CHUNK_TOKENS <= matched_chunks
                && prompt_tokens.starts_with(&e.prefix_tokens)
            {
                best = Some((idx, plen));
            }
        }
        let Some((idx, best_len)) = best else {
            return Ok(self.record_miss());
        };

        let entry = self.entries[idx].clone();
        let expected_branch = BranchIdentity::compute(
            domain_id,
            first_16(&self.model_fp_sha256),
            0,
            &[],
            &entry.prefix_tokens,
        );
        let expected_commitment = compute_branch_commitment(&expected_branch);
        let Ok(byte_len) = usize::try_from(entry.byte_len) else {
            return Ok(self.record_miss());
        };
        if byte_len == 0 || expected_commitment != entry.branch_commitment {
            return Ok(self.record_miss());
        }
        let Some(start_offset) = entry.start_page.checked_mul(SLAB_PAGE_SIZE as u64) else {
            return Ok(self.record_miss());
        };

        let plaintext = if entry.encrypted {
            let Some(master_key) = self.master_key else {
                return Ok(self.record_miss());
            };
            let num_blocks = byte_len.div_ceil(AEAD_BLOCK_SIZE);
            let Ok(total_blocks_u32) = u32::try_from(num_blocks) else {
                return Ok(self.record_miss());
            };
            let Ok(enc_len) = encrypted_payload_len(byte_len, num_blocks) else {
                return Ok(self.record_miss());
            };
            let expected_pages = enc_len.div_ceil(SLAB_PAGE_SIZE) as u64;
            if entry.num_pages != expected_pages {
                return Ok(self.record_miss());
            }

            let mut enc_buf = vec![0_u8; enc_len];
            if self
                .slab_file
                .read_exact_at(&mut enc_buf, start_offset)
                .is_err()
            {
                zeroize_bytes(&mut enc_buf);
                return Ok(self.record_miss());
            }
            let mut subkey =
                derive_subkey(&master_key, &entry.salt, domain_id, &self.model_fp_sha256);
            let mut plaintext = vec![0_u8; byte_len];
            let auth_ok = open_blocks_parallel(
                &subkey,
                &entry.base_nonce,
                domain_id,
                &self.model_fp_sha256,
                &expected_commitment,
                entry.start_page,
                total_blocks_u32,
                entry.byte_len,
                &enc_buf,
                &mut plaintext,
            );
            zeroize_bytes(&mut subkey);
            zeroize_bytes(&mut enc_buf);
            if !auth_ok || fast_checksum_u64(&plaintext) != entry.checksum_u64 {
                zeroize_bytes(&mut plaintext);
                return Ok(self.record_miss());
            }
            plaintext
        } else {
            let expected_pages = byte_len.div_ceil(SLAB_PAGE_SIZE) as u64;
            if entry.num_pages != expected_pages {
                return Ok(self.record_miss());
            }
            let mut plaintext = vec![0_u8; byte_len];
            if self
                .slab_file
                .read_exact_at(&mut plaintext, start_offset)
                .is_err()
            {
                zeroize_bytes(&mut plaintext);
                return Ok(self.record_miss());
            }
            if fast_checksum_u64(&plaintext) != entry.checksum_u64 {
                zeroize_bytes(&mut plaintext);
                return Ok(self.record_miss());
            }
            plaintext
        };

        let elapsed_secs = started.elapsed().as_secs_f64();
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.bytes_read = self.stats.bytes_read.saturating_add(plaintext.len() as u64);
        if entry.encrypted {
            self.stats.bytes_read_decrypted = self
                .stats
                .bytes_read_decrypted
                .saturating_add(plaintext.len() as u64);
        }
        self.stats.last_restore_ms = elapsed_secs * 1000.0;
        self.stats.last_restore_mb_s = compute_mb_s(plaintext.len(), elapsed_secs);
        Ok(Some((best_len, plaintext)))
    }

    fn record_miss(&mut self) -> Option<(usize, Vec<u8>)> {
        self.stats.misses = self.stats.misses.saturating_add(1);
        None
    }

    /// Finds a contiguous free extent of `needed_pages` in `[0, max_pages)`, wrapping around
    /// or evicting oldest entries by `write_seq` when necessary.
    fn allocate_contiguous_extent(&mut self, needed_pages: u64) -> CoreResult<(u64, bool)> {
        let max_pages = self.config.max_pages as u64;
        if needed_pages == 0 || needed_pages > max_pages {
            return Err(CoreError::ResourceExhausted(
                "requested contiguous extent exceeds SSD slab max_pages capacity",
            ));
        }

        let mut evicted_any = false;
        loop {
            if let Some(start) = self.find_contiguous_gap(needed_pages, max_pages) {
                let end = start.saturating_add(needed_pages);
                self.next_page_id = if end >= max_pages { 0 } else { end };
                return Ok((start, evicted_any));
            }
            let Some((oldest_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.write_seq)
            else {
                return Err(CoreError::ResourceExhausted(
                    "SSD slab contiguous allocator exhausted",
                ));
            };
            self.entries.swap_remove(oldest_idx);
            evicted_any = true;
        }
    }

    fn find_contiguous_gap(&self, needed_pages: u64, max_pages: u64) -> Option<u64> {
        // Fast path: append at `next_page_id` if it fits and does not overlap any live extent.
        if let Some(cand_end) = self.next_page_id.checked_add(needed_pages) {
            if cand_end <= max_pages
                && !self.entries.iter().any(|e| {
                    let e_end = e.start_page.saturating_add(e.num_pages);
                    self.next_page_id < e_end && e.start_page < cand_end
                })
            {
                return Some(self.next_page_id);
            }
        }

        // Wrap-around / gap search across sorted occupied extents.
        let mut occupied: Vec<(u64, u64)> = self
            .entries
            .iter()
            .map(|e| (e.start_page, e.start_page.saturating_add(e.num_pages)))
            .collect();
        occupied.sort_unstable_by_key(|&(s, _)| s);

        let mut cursor = 0_u64;
        for (occ_start, occ_end) in occupied {
            if occ_start >= cursor && occ_start - cursor >= needed_pages {
                return Some(cursor);
            }
            cursor = cursor.max(occ_end);
        }
        if max_pages >= cursor && max_pages - cursor >= needed_pages {
            return Some(cursor);
        }
        None
    }

    fn rebuild_chunk_db(&mut self) {
        self.chunk_db = ChunkedTokenDatabase::new();
        for entry in self.entries.clone() {
            self.index_entry_in_chunk_db(&entry);
        }
    }

    fn index_entry_in_chunk_db(&mut self, entry: &SnapshotManifestEntry) {
        let num_chunks = entry.prefix_tokens.len() / LMCACHE_CHUNK_TOKENS;
        if entry.model_fp_sha256 != self.model_fp_sha256 || num_chunks == 0 {
            return;
        }
        let domain = IsolationDomainId::try_private(entry.domain_raw)
            .unwrap_or_else(IsolationDomainId::authorized_public);
        let iso_key = build_isolation_key(domain, &self.model_fp_sha256);
        let _ = self.chunk_db.insert_prefix_chunks(
            &iso_key,
            &entry.prefix_tokens,
            &vec![entry.write_seq; num_chunks],
        );
    }

    /// TV-09: Purges legacy plaintext prefix index & slab files when migrating a cache directory
    /// to encrypted mode so no unencrypted prefix token IDs remain on disk.
    pub fn purge_legacy_plaintext_cache(dir: impl AsRef<Path>) -> CoreResult<()> {
        let d = dir.as_ref();
        for name in [MANIFEST_FILENAME, "prefix_index.json.tmp", SLAB_FILENAME] {
            let p = d.join(name);
            if p.is_file() {
                fs::remove_file(&p).map_err(io_err)?;
            }
        }
        Ok(())
    }

    fn reload_manifest(&mut self, slab_len: u64) {
        let Ok(raw_bytes) = fs::read(self.manifest_path()) else {
            return;
        };
        let raw = if self.config.encrypt {
            // TV-09: In encrypted mode, ONLY authenticated `TVMIDX3\0` encrypted manifests are
            // accepted! Plaintext legacy indexes, wrong keys, or corrupted tags are strictly rejected.
            let Some(ref mk) = self.master_key else {
                return;
            };
            if raw_bytes.len() <= 8 + 16 + 12 + AEAD_TAG_LEN
                || &raw_bytes[..8] != ENC_MANIFEST_MAGIC
            {
                return;
            }
            let mut salt = [0_u8; 16];
            salt.copy_from_slice(&raw_bytes[8..24]);
            let mut nonce = [0_u8; 12];
            nonce.copy_from_slice(&raw_bytes[24..36]);
            let mut subkey = hkdf_sha256_32(mk, &salt, b"tv-qwen4-ssd-manifest-v3");
            let ct = &raw_bytes[36..raw_bytes.len() - AEAD_TAG_LEN];
            let mut tag = [0_u8; AEAD_TAG_LEN];
            tag.copy_from_slice(&raw_bytes[raw_bytes.len() - AEAD_TAG_LEN..]);
            let opened = aead_open(&subkey, &nonce, &self.model_fp_sha256, ct, &tag);
            zeroize_bytes(&mut subkey);
            let Some(pt) = opened else {
                return;
            };
            let Ok(s) = String::from_utf8(pt) else {
                return;
            };
            s
        } else {
            if raw_bytes.starts_with(ENC_MANIFEST_MAGIC) {
                return;
            }
            let Ok(s) = String::from_utf8(raw_bytes) else {
                return;
            };
            s
        };
        let Some(parsed) = parse_manifest_json(&raw) else {
            return;
        };
        if parsed.version != MANIFEST_VERSION {
            return;
        }
        let max_pages = self.config.max_pages as u64;
        let mut max_end = 0_u64;
        for entry in parsed.entries {
            let Some(end_page) = entry.start_page.checked_add(entry.num_pages) else {
                continue;
            };
            let Some(req_bytes) = end_page.checked_mul(SLAB_PAGE_SIZE as u64) else {
                continue;
            };
            if entry.num_pages == 0
                || entry.byte_len == 0
                || end_page > max_pages
                || req_bytes > slab_len
            {
                continue;
            }
            max_end = max_end.max(end_page);
            self.entries.push(entry);
        }
        let next = parsed.next_page_id.max(max_end);
        self.next_page_id = if next >= max_pages { 0 } else { next };
        self.nonce_counter = parsed.nonce_counter;
        self.write_seq = parsed.write_seq;
        self.rebuild_chunk_db();
    }

    fn write_manifest_atomic(&self) -> CoreResult<()> {
        let json = serialize_manifest_json(
            self.next_page_id,
            self.nonce_counter,
            self.write_seq,
            &self.entries,
        );
        let tmp_name = format!(
            ".prefix_index.{}.{}.tmp",
            std::process::id(),
            FALLBACK_ENTROPY_CTR.fetch_add(1, Ordering::Relaxed)
        );
        let tmp_path = self.dir.join(tmp_name);
        if self.config.encrypt {
            // TV-09: Encrypt & authenticate the entire prefix index in RAM before any byte touches
            // disk — zero plaintext prefix token IDs ever appear in the index or temp file!
            let mk = self.master_key.as_ref().ok_or(CoreError::Config(
                "encrypted SSD KV mode missing master key",
            ))?;
            let mut salt = [0_u8; 16];
            fill_random_bytes(&mut salt)?;
            let mut nonce = [0_u8; 12];
            fill_random_bytes(&mut nonce)?;
            let mut subkey = hkdf_sha256_32(mk, &salt, b"tv-qwen4-ssd-manifest-v3");
            let (ct, tag) = aead_seal(&subkey, &nonce, &self.model_fp_sha256, json.as_bytes());
            zeroize_bytes(&mut subkey);
            let mut envelope = Vec::with_capacity(8 + 16 + 12 + ct.len() + AEAD_TAG_LEN);
            envelope.extend_from_slice(ENC_MANIFEST_MAGIC);
            envelope.extend_from_slice(&salt);
            envelope.extend_from_slice(&nonce);
            envelope.extend_from_slice(&ct);
            envelope.extend_from_slice(&tag);
            write_atomic(
                &tmp_path,
                &self.manifest_path(),
                &envelope,
                self.config.sync_on_write,
            )
        } else {
            write_atomic(
                &tmp_path,
                &self.manifest_path(),
                json.as_bytes(),
                self.config.sync_on_write,
            )
        }
    }
}

fn compute_mb_s(bytes: usize, elapsed_secs: f64) -> f64 {
    let secs = elapsed_secs.max(1e-9);
    if !secs.is_finite() {
        return 0.0;
    }
    (bytes as f64 / (1024.0 * 1024.0)) / secs
}

fn encrypted_payload_len(byte_len: usize, num_blocks: usize) -> CoreResult<usize> {
    let tags_bytes = num_blocks
        .checked_mul(AEAD_TAG_LEN)
        .ok_or(CoreError::ResourceExhausted(
            "encrypted payload size overflow",
        ))?;
    byte_len
        .checked_add(tags_bytes)
        .ok_or(CoreError::ResourceExhausted(
            "encrypted payload size overflow",
        ))
}

fn worker_thread_count(num_blocks: usize) -> usize {
    if num_blocks <= 1 {
        return 1;
    }
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(MAX_AEAD_THREADS)
        .min(num_blocks)
}

fn block_nonce(base_nonce: &[u8; 12], block_idx: u64) -> [u8; 12] {
    let mut nonce = *base_nonce;
    let base_ctr = u64::from_le_bytes([
        base_nonce[4],
        base_nonce[5],
        base_nonce[6],
        base_nonce[7],
        base_nonce[8],
        base_nonce[9],
        base_nonce[10],
        base_nonce[11],
    ]);
    nonce[4..12].copy_from_slice(&base_ctr.wrapping_add(block_idx).to_le_bytes());
    nonce
}

#[allow(clippy::too_many_arguments)]
fn seal_blocks_parallel(
    subkey: &[u8; 32],
    base_nonce: &[u8; 12],
    domain_id: IsolationDomainId,
    model_fp: &[u8; 32],
    branch_commitment: &[u8; 32],
    start_page: u64,
    total_blocks_u32: u32,
    byte_len_u64: u64,
    plaintext: &[u8],
    enc_out: &mut [u8],
) -> bool {
    let num_blocks = plaintext.len().div_ceil(AEAD_BLOCK_SIZE);
    let num_threads = worker_thread_count(num_blocks);
    let blocks_per_thread = num_blocks.div_ceil(num_threads);
    let pt_chunk_bytes = blocks_per_thread * AEAD_BLOCK_SIZE;
    let enc_chunk_bytes = blocks_per_thread * ENC_BLOCK_STRIDE;

    let ok = AtomicBool::new(true);
    let seal_chunk = |first_block: usize, pt_sub: &[u8], enc_sub: &mut [u8]| {
        for (local_i, (pt_block, enc_block)) in pt_sub
            .chunks(AEAD_BLOCK_SIZE)
            .zip(enc_sub.chunks_mut(ENC_BLOCK_STRIDE))
            .enumerate()
        {
            let block_idx = first_block + local_i;
            let nonce = block_nonce(base_nonce, block_idx as u64);
            let aad = build_block_aad(
                domain_id,
                model_fp,
                branch_commitment,
                start_page,
                block_idx as u32,
                total_blocks_u32,
                byte_len_u64,
            );
            let (ct, tag) = aead_seal(subkey, &nonce, &aad, pt_block);
            if ct.len() != pt_block.len() || enc_block.len() != pt_block.len() + AEAD_TAG_LEN {
                ok.store(false, Ordering::Relaxed);
                return;
            }
            enc_block[..ct.len()].copy_from_slice(&ct);
            enc_block[ct.len()..].copy_from_slice(&tag);
        }
    };

    if num_threads <= 1 {
        seal_chunk(0, plaintext, enc_out);
    } else {
        std::thread::scope(|scope| {
            for (t_idx, (pt_sub, enc_sub)) in plaintext
                .chunks(pt_chunk_bytes)
                .zip(enc_out.chunks_mut(enc_chunk_bytes))
                .enumerate()
            {
                let first_block = t_idx * blocks_per_thread;
                let ok_ref = &ok;
                scope.spawn(move || {
                    for (local_i, (pt_block, enc_block)) in pt_sub
                        .chunks(AEAD_BLOCK_SIZE)
                        .zip(enc_sub.chunks_mut(ENC_BLOCK_STRIDE))
                        .enumerate()
                    {
                        if !ok_ref.load(Ordering::Relaxed) {
                            return;
                        }
                        let block_idx = first_block + local_i;
                        let nonce = block_nonce(base_nonce, block_idx as u64);
                        let aad = build_block_aad(
                            domain_id,
                            model_fp,
                            branch_commitment,
                            start_page,
                            block_idx as u32,
                            total_blocks_u32,
                            byte_len_u64,
                        );
                        let (ct, tag) = aead_seal(subkey, &nonce, &aad, pt_block);
                        if ct.len() != pt_block.len()
                            || enc_block.len() != pt_block.len() + AEAD_TAG_LEN
                        {
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        }
                        enc_block[..ct.len()].copy_from_slice(&ct);
                        enc_block[ct.len()..].copy_from_slice(&tag);
                    }
                });
            }
        });
    }
    ok.load(Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
fn open_blocks_parallel(
    subkey: &[u8; 32],
    base_nonce: &[u8; 12],
    domain_id: IsolationDomainId,
    model_fp: &[u8; 32],
    branch_commitment: &[u8; 32],
    start_page: u64,
    total_blocks_u32: u32,
    byte_len_u64: u64,
    enc_in: &[u8],
    pt_out: &mut [u8],
) -> bool {
    let num_blocks = pt_out.len().div_ceil(AEAD_BLOCK_SIZE);
    let num_threads = worker_thread_count(num_blocks);
    let blocks_per_thread = num_blocks.div_ceil(num_threads);
    let pt_chunk_bytes = blocks_per_thread * AEAD_BLOCK_SIZE;
    let enc_chunk_bytes = blocks_per_thread * ENC_BLOCK_STRIDE;

    let auth_ok = AtomicBool::new(true);
    let open_chunk = |first_block: usize, enc_sub: &[u8], pt_sub: &mut [u8]| {
        for (local_i, (enc_block, pt_block)) in enc_sub
            .chunks(ENC_BLOCK_STRIDE)
            .zip(pt_sub.chunks_mut(AEAD_BLOCK_SIZE))
            .enumerate()
        {
            if !auth_ok.load(Ordering::Relaxed) {
                return;
            }
            if enc_block.len() != pt_block.len() + AEAD_TAG_LEN {
                auth_ok.store(false, Ordering::Relaxed);
                return;
            }
            let (ct, tag_slice) = enc_block.split_at(pt_block.len());
            let mut tag = [0_u8; AEAD_TAG_LEN];
            tag.copy_from_slice(tag_slice);
            let block_idx = first_block + local_i;
            let nonce = block_nonce(base_nonce, block_idx as u64);
            let aad = build_block_aad(
                domain_id,
                model_fp,
                branch_commitment,
                start_page,
                block_idx as u32,
                total_blocks_u32,
                byte_len_u64,
            );
            let Some(mut opened) = aead_open(subkey, &nonce, &aad, ct, &tag) else {
                auth_ok.store(false, Ordering::Relaxed);
                return;
            };
            if opened.len() != pt_block.len() {
                zeroize_bytes(&mut opened);
                auth_ok.store(false, Ordering::Relaxed);
                return;
            }
            pt_block.copy_from_slice(&opened);
            zeroize_bytes(&mut opened);
        }
    };

    if num_threads <= 1 {
        open_chunk(0, enc_in, pt_out);
    } else {
        std::thread::scope(|scope| {
            for (t_idx, (enc_sub, pt_sub)) in enc_in
                .chunks(enc_chunk_bytes)
                .zip(pt_out.chunks_mut(pt_chunk_bytes))
                .enumerate()
            {
                let first_block = t_idx * blocks_per_thread;
                let ok_ref = &auth_ok;
                scope.spawn(move || {
                    for (local_i, (enc_block, pt_block)) in enc_sub
                        .chunks(ENC_BLOCK_STRIDE)
                        .zip(pt_sub.chunks_mut(AEAD_BLOCK_SIZE))
                        .enumerate()
                    {
                        if !ok_ref.load(Ordering::Relaxed) {
                            return;
                        }
                        if enc_block.len() != pt_block.len() + AEAD_TAG_LEN {
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        }
                        let (ct, tag_slice) = enc_block.split_at(pt_block.len());
                        let mut tag = [0_u8; AEAD_TAG_LEN];
                        tag.copy_from_slice(tag_slice);
                        let block_idx = first_block + local_i;
                        let nonce = block_nonce(base_nonce, block_idx as u64);
                        let aad = build_block_aad(
                            domain_id,
                            model_fp,
                            branch_commitment,
                            start_page,
                            block_idx as u32,
                            total_blocks_u32,
                            byte_len_u64,
                        );
                        let Some(mut opened) = aead_open(subkey, &nonce, &aad, ct, &tag) else {
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        };
                        if opened.len() != pt_block.len() {
                            zeroize_bytes(&mut opened);
                            ok_ref.store(false, Ordering::Relaxed);
                            return;
                        }
                        pt_block.copy_from_slice(&opened);
                        zeroize_bytes(&mut opened);
                    }
                });
            }
        });
    }
    auth_ok.load(Ordering::Relaxed)
}

/// Fast 4-lane 64-bit word-parallel integrity checksum (~30-50 GB/s on Apple Silicon).
fn fast_checksum_u64(data: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    let mut acc1 = P1.wrapping_add(P2);
    let mut acc2 = P2;
    let mut acc3 = 0_u64;
    let mut acc4 = 0_u64.wrapping_sub(P1);

    let mut chunks = data.chunks_exact(32);
    for chunk in &mut chunks {
        let w0 = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let w1 = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        let w2 = u64::from_le_bytes([
            chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
        ]);
        let w3 = u64::from_le_bytes([
            chunk[24], chunk[25], chunk[26], chunk[27], chunk[28], chunk[29], chunk[30], chunk[31],
        ]);
        acc1 = acc1
            .wrapping_add(w0.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc2 = acc2
            .wrapping_add(w1.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc3 = acc3
            .wrapping_add(w2.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc4 = acc4
            .wrapping_add(w3.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
    }

    let mut h = acc1
        .rotate_left(1)
        .wrapping_add(acc2.rotate_left(7))
        .wrapping_add(acc3.rotate_left(12))
        .wrapping_add(acc4.rotate_left(18));
    h ^= data.len() as u64;

    let mut rem = chunks.remainder();
    while rem.len() >= 8 {
        let w = u64::from_le_bytes([
            rem[0], rem[1], rem[2], rem[3], rem[4], rem[5], rem[6], rem[7],
        ]);
        h ^= w.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
        h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        rem = &rem[8..];
    }
    for &b in rem {
        h ^= u64::from(b).wrapping_mul(P5);
        h = h.rotate_left(11).wrapping_mul(P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^= h >> 32;
    h
}

fn first_16(src: &[u8; 32]) -> [u8; 16] {
    let mut out = [0_u8; 16];
    out.copy_from_slice(&src[..16]);
    out
}

fn build_isolation_key(domain: IsolationDomainId, fp: &[u8; 32]) -> CacheIsolationKey {
    CacheIsolationKey {
        isolation_domain: domain,
        weights_digest_128: first_16(fp),
        kv_layout_fingerprint: u64::from_le_bytes(fp[16..24].try_into().unwrap_or([0; 8])),
        tokenizer_digest_64: u64::from_le_bytes(fp[24..32].try_into().unwrap_or([0; 8])),
        rope_config_digest_64: 0x5157_454E_3453_5344,
        adapter_stack_digest_128: [0_u8; 16],
    }
}

fn derive_subkey(
    master: &[u8; 32],
    salt: &[u8; 16],
    domain: IsolationDomainId,
    fp: &[u8; 32],
) -> [u8; 32] {
    let mut info = Vec::with_capacity(58);
    info.extend_from_slice(b"tv-qwen4-ssd-kv-v2");
    info.extend_from_slice(&domain.raw().to_le_bytes());
    info.extend_from_slice(fp);
    hkdf_sha256_32(master, salt, &info)
}

fn build_block_aad(
    domain: IsolationDomainId,
    fp: &[u8; 32],
    branch: &[u8; 32],
    start_page: u64,
    block_index: u32,
    total_blocks: u32,
    byte_len: u64,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(116);
    aad.extend_from_slice(b"tv-qwen4-slab-aad-v2");
    aad.extend_from_slice(&domain.raw().to_le_bytes());
    aad.extend_from_slice(fp);
    aad.extend_from_slice(branch);
    aad.extend_from_slice(&start_page.to_le_bytes());
    aad.extend_from_slice(&block_index.to_le_bytes());
    aad.extend_from_slice(&total_blocks.to_le_bytes());
    aad.extend_from_slice(&byte_len.to_le_bytes());
    aad
}

fn zeroize_bytes(buf: &mut [u8]) {
    buf.fill(0);
    compiler_fence(Ordering::SeqCst);
}

fn fill_random_bytes(dest: &mut [u8]) -> CoreResult<()> {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = File::open("/dev/urandom") {
            if f.read_exact(dest).is_ok() {
                return Ok(());
            }
        }
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    let pid = std::process::id();
    let mut off = 0_usize;
    while off < dest.len() {
        let ctr = FALLBACK_ENTROPY_CTR.fetch_add(1, Ordering::Relaxed);
        let mut seed = Vec::with_capacity(28);
        seed.extend_from_slice(&now.to_le_bytes());
        seed.extend_from_slice(&pid.to_le_bytes());
        seed.extend_from_slice(&ctr.to_le_bytes());
        let block = sha256(&seed);
        let take = (dest.len() - off).min(block.len());
        dest[off..off + take].copy_from_slice(&block[..take]);
        off += take;
    }
    Ok(())
}

fn load_or_create_master_key(key_path: &Path) -> CoreResult<[u8; 32]> {
    if key_path.is_file() {
        let mut raw = fs::read(key_path).map_err(io_err)?;
        if raw.len() != 32 {
            zeroize_bytes(&mut raw);
            return Err(CoreError::ArtifactCorrupted(
                "slab_key.bin must be 32 bytes",
            ));
        }
        let mut key = [0_u8; 32];
        key.copy_from_slice(&raw);
        zeroize_bytes(&mut raw);
        return Ok(key);
    }
    let mut key = [0_u8; 32];
    fill_random_bytes(&mut key)?;
    let tmp = key_path.with_extension("bin.tmp");
    #[cfg(unix)]
    {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(io_err)?;
        f.write_all(&key).map_err(io_err)?;
        f.sync_all().map_err(io_err)?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600)).map_err(io_err)?;
    }
    #[cfg(not(unix))]
    {
        let mut f = File::create(&tmp).map_err(io_err)?;
        f.write_all(&key).map_err(io_err)?;
        f.sync_all().map_err(io_err)?;
    }
    fs::rename(&tmp, key_path).map_err(io_err)?;
    sync_parent_dir(key_path)?;
    Ok(key)
}

fn write_atomic(tmp_path: &Path, dst_path: &Path, data: &[u8], sync: bool) -> CoreResult<()> {
    {
        let mut f = File::create(tmp_path).map_err(io_err)?;
        f.write_all(data).map_err(io_err)?;
        if sync {
            f.sync_all().map_err(io_err)?;
        }
    }
    fs::rename(tmp_path, dst_path).map_err(io_err)?;
    if sync {
        sync_parent_dir(dst_path)?;
    }
    Ok(())
}

fn sync_parent_dir(path: &Path) -> CoreResult<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let dir_path = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        File::open(dir_path)
            .and_then(|d| d.sync_all())
            .map_err(io_err)?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

// ============================================================================
// Compact Zero-Dependency JSON Manifest Serializer and Strict Parser
// ============================================================================

struct ParsedManifest {
    version: u32,
    next_page_id: u64,
    nonce_counter: u64,
    write_seq: u64,
    entries: Vec<SnapshotManifestEntry>,
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn decode_hex_array<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let raw = hex.as_bytes();
    if raw.len() != N * 2 {
        return None;
    }
    let nib = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    };
    let mut out = [0_u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (nib(raw[i * 2])? << 4) | nib(raw[i * 2 + 1])?;
    }
    Some(out)
}

fn serialize_manifest_json(
    next_page_id: u64,
    nonce_counter: u64,
    write_seq: u64,
    entries: &[SnapshotManifestEntry],
) -> String {
    let mut out = String::with_capacity(256 + entries.len() * 320);
    let _ = write!(
        out,
        "{{\"version\":{MANIFEST_VERSION},\"next_page_id\":{next_page_id},\"nonce_counter\":{nonce_counter},\"write_seq\":{write_seq},\"entries\":["
    );
    for (ei, e) in entries.iter().enumerate() {
        if ei > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"domain_raw\":{},\"model_fp_hex\":\"{}\",\"branch_hex\":\"{}\",\"start_page\":{},\"num_pages\":{},\"byte_len\":{},\"encrypted\":{},\"salt_hex\":\"{}\",\"base_nonce_hex\":\"{}\",\"checksum_u64\":{},\"write_seq\":{},\"tokens\":[",
            e.domain_raw,
            encode_hex(&e.model_fp_sha256),
            encode_hex(&e.branch_commitment),
            e.start_page,
            e.num_pages,
            e.byte_len,
            if e.encrypted { "true" } else { "false" },
            encode_hex(&e.salt),
            encode_hex(&e.base_nonce),
            e.checksum_u64,
            e.write_seq,
        );
        for (ti, tok) in e.prefix_tokens.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", tok.0);
        }
        out.push_str("]}");
    }
    out.push_str("]}\n");
    out
}

struct JsonCursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    const fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Option<()> {
        self.skip_ws();
        (self.src.get(self.pos) == Some(&b)).then(|| self.pos += 1)
    }

    fn parse_str(&mut self) -> Option<&'a str> {
        self.expect(b'"')?;
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos] != b'"' {
            if self.src[self.pos] == b'\\' {
                return None;
            }
            self.pos += 1;
        }
        let end = self.pos;
        self.expect(b'"')?;
        std::str::from_utf8(&self.src[start..end]).ok()
    }

    fn parse_u64(&mut self) -> Option<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        (start < self.pos).then(|| {
            std::str::from_utf8(&self.src[start..self.pos])
                .ok()?
                .parse()
                .ok()
        })?
    }

    fn parse_bool(&mut self) -> Option<bool> {
        self.skip_ws();
        if self.src[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Some(true)
        } else if self.src[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Some(false)
        } else {
            None
        }
    }

    fn field_u64(&mut self, name: &str) -> Option<u64> {
        (self.parse_str()? == name).then_some(())?;
        self.expect(b':')?;
        self.parse_u64()
    }

    fn field_bool(&mut self, name: &str) -> Option<bool> {
        (self.parse_str()? == name).then_some(())?;
        self.expect(b':')?;
        self.parse_bool()
    }

    fn field_str(&mut self, name: &str) -> Option<&'a str> {
        (self.parse_str()? == name).then_some(())?;
        self.expect(b':')?;
        self.parse_str()
    }

    fn parse_array<T>(&mut self, mut item: impl FnMut(&mut Self) -> Option<T>) -> Option<Vec<T>> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() != Some(b']') {
            loop {
                out.push(item(self)?);
                if self.peek() == Some(b',') {
                    self.expect(b',')?;
                } else {
                    break;
                }
            }
        }
        self.expect(b']')?;
        Some(out)
    }
}

fn parse_manifest_json(raw: &str) -> Option<ParsedManifest> {
    let mut c = JsonCursor::new(raw);
    c.expect(b'{')?;
    let version = u32::try_from(c.field_u64("version")?).ok()?;
    c.expect(b',')?;
    let next_page_id = c.field_u64("next_page_id")?;
    c.expect(b',')?;
    let nonce_counter = c.field_u64("nonce_counter")?;
    c.expect(b',')?;
    let write_seq = c.field_u64("write_seq")?;
    c.expect(b',')?;
    (c.parse_str()? == "entries").then_some(())?;
    c.expect(b':')?;
    let entries = c.parse_array(parse_entry_json)?;
    c.expect(b'}')?;
    Some(ParsedManifest {
        version,
        next_page_id,
        nonce_counter,
        write_seq,
        entries,
    })
}

fn parse_entry_json(c: &mut JsonCursor<'_>) -> Option<SnapshotManifestEntry> {
    c.expect(b'{')?;
    let domain_raw = c.field_u64("domain_raw")?;
    c.expect(b',')?;
    let model_fp_sha256 = decode_hex_array::<32>(c.field_str("model_fp_hex")?)?;
    c.expect(b',')?;
    let branch_commitment = decode_hex_array::<32>(c.field_str("branch_hex")?)?;
    c.expect(b',')?;
    let start_page = c.field_u64("start_page")?;
    c.expect(b',')?;
    let num_pages = c.field_u64("num_pages")?;
    c.expect(b',')?;
    let byte_len = c.field_u64("byte_len")?;
    c.expect(b',')?;
    let encrypted = c.field_bool("encrypted")?;
    c.expect(b',')?;
    let salt = decode_hex_array::<16>(c.field_str("salt_hex")?)?;
    c.expect(b',')?;
    let base_nonce = decode_hex_array::<12>(c.field_str("base_nonce_hex")?)?;
    c.expect(b',')?;
    let checksum_u64 = c.field_u64("checksum_u64")?;
    c.expect(b',')?;
    let write_seq = c.field_u64("write_seq")?;
    c.expect(b',')?;
    (c.parse_str()? == "tokens").then_some(())?;
    c.expect(b':')?;
    let prefix_tokens = c.parse_array(|cur| u32::try_from(cur.parse_u64()?).ok().map(TokenId))?;
    c.expect(b'}')?;
    Some(SnapshotManifestEntry {
        domain_raw,
        model_fp_sha256,
        branch_commitment,
        start_page,
        num_pages,
        byte_len,
        encrypted,
        salt,
        base_nonce,
        checksum_u64,
        write_seq,
        prefix_tokens,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    fn temp_cache_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tv_qwen4_ssd_bridge_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn make_tokens(start: u32, len: usize) -> Vec<TokenId> {
        (0..len)
            .map(|i| TokenId(start.wrapping_add(i as u32)))
            .collect()
    }

    fn make_payload(seed: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i as u8).wrapping_mul(37)) ^ ((i >> 8) as u8))
            .collect()
    }

    #[test]
    fn default_plaintext_persist_drop_reopen_and_tamper_rejected_by_checksum() {
        let dir = temp_cache_dir("plain_roundtrip_tamper");
        let domain = IsolationDomainId::private_tenant(NonZeroU64::new(42).unwrap());
        let prefix = make_tokens(1000, 256);
        let mut prompt = prefix.clone();
        prompt.extend(make_tokens(5000, 17));
        let payload = make_payload(0x5a, 10_000);

        let slab_path = {
            let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
            assert!(!bridge.stats().encrypted);
            assert_eq!(
                bridge.persist_snapshot(domain, &prefix, &payload).unwrap(),
                3
            );
            assert_eq!(bridge.stats().persisted_snapshots, 1);
            assert_eq!(bridge.stats().bytes_written, 3 * 4096);
            assert_eq!(bridge.stats().bytes_written_encrypted, 0);
            assert!(bridge.stats().last_persist_mb_s > 0.0);

            let slab_len = fs::metadata(bridge.slab_file_path()).unwrap().len();
            assert_eq!(slab_len % (SLAB_PAGE_SIZE as u64), 0);
            assert_eq!(slab_len, 3 * 4096);
            // Compact extent manifest must stay tiny (< 4 KiB).
            assert!(fs::metadata(bridge.manifest_path()).unwrap().len() < 4096);
            bridge.slab_file_path()
        }; // Drop bridge to simulate full process restart.

        let mut reopened = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        assert_eq!(reopened.cached_snapshot_count(), 1);
        assert_eq!(
            reopened
                .lookup_and_load_longest_prefix(domain, &prompt)
                .unwrap(),
            Some((256, payload))
        );
        assert_eq!(reopened.stats().hits, 1);
        assert_eq!(reopened.stats().bytes_read, 10_000);
        assert!(reopened.stats().last_restore_mb_s > 0.0);
        drop(reopened);

        // Flip a single bit on disk and confirm the 64-bit checksum rejects it.
        let mut raw = fs::read(&slab_path).unwrap();
        raw[SLAB_PAGE_SIZE + 123] ^= 0x01;
        fs::write(&slab_path, &raw).unwrap();

        let mut tampered = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        assert!(
            tampered
                .lookup_and_load_longest_prefix(domain, &prompt)
                .unwrap()
                .is_none()
        );
        assert_eq!((tampered.stats().hits, tampered.stats().misses), (0, 1));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn opt_in_encrypted_persist_drop_reopen_and_tamper_rejected_by_aead() {
        let dir = temp_cache_dir("aead_roundtrip_tamper");
        let domain = IsolationDomainId::private_tenant(NonZeroU64::new(7).unwrap());
        let prefix = make_tokens(300, 256);
        let mut prompt = prefix.clone();
        prompt.push(TokenId(777));
        // > 2 x 64 KiB blocks to exercise multi-threaded parallel AEAD seal/open.
        let payload = make_payload(0x9e, 150_000);
        let cfg = SsdKvBridgeConfig {
            max_pages: 128,
            encrypt: true,
            sync_on_write: true,
        };

        let slab_path = {
            let mut bridge =
                Qwen4SsdKvBridge::open_with_config(&dir, "qwen4-27b-q4_k_m", cfg).unwrap();
            assert!(bridge.stats().encrypted);
            let pages = bridge.persist_snapshot(domain, &prefix, &payload).unwrap();
            assert!(pages >= 37);
            assert!(bridge.stats().bytes_written_encrypted >= (pages as u64) * 4096);
            assert!(bridge.stats().last_persist_mb_s > 0.0);
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                assert_eq!(
                    fs::metadata(bridge.key_file_path())
                        .unwrap()
                        .permissions()
                        .mode()
                        & 0o777,
                    0o600
                );
            }
            // Compact extent manifest stays tiny even for multi-block encrypted payloads.
            assert!(fs::metadata(bridge.manifest_path()).unwrap().len() < 4096);
            bridge.slab_file_path()
        };

        let mut reopened =
            Qwen4SsdKvBridge::open_with_config(&dir, "qwen4-27b-q4_k_m", cfg).unwrap();
        assert_eq!(
            reopened
                .lookup_and_load_longest_prefix(domain, &prompt)
                .unwrap(),
            Some((256, payload))
        );
        assert_eq!(reopened.stats().hits, 1);
        assert_eq!(reopened.stats().bytes_read_decrypted, 150_000);
        assert!(reopened.stats().last_restore_mb_s > 0.0);
        drop(reopened);

        // Flip a single bit in ciphertext block 1 and verify ChaCha20-Poly1305 rejects it.
        let mut raw = fs::read(&slab_path).unwrap();
        raw[AEAD_BLOCK_SIZE + 512] ^= 0x01;
        fs::write(&slab_path, &raw).unwrap();

        let mut tampered =
            Qwen4SsdKvBridge::open_with_config(&dir, "qwen4-27b-q4_k_m", cfg).unwrap();
        assert!(
            tampered
                .lookup_and_load_longest_prefix(domain, &prompt)
                .unwrap()
                .is_none()
        );
        assert_eq!((tampered.stats().hits, tampered.stats().misses), (0, 1));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn strict_isolation_domain_blocks_cross_tenant_reads() {
        let dir = temp_cache_dir("tenant_isolation");
        let tenant_a = IsolationDomainId::private_tenant(NonZeroU64::new(101).unwrap());
        let tenant_b = IsolationDomainId::private_tenant(NonZeroU64::new(202).unwrap());
        let prefix = make_tokens(2000, 256);
        let mut prompt = prefix.clone();
        prompt.push(TokenId(9999));
        let payload = make_payload(0x33, 5_120);

        let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        bridge
            .persist_snapshot(tenant_a, &prefix, &payload)
            .unwrap();
        assert!(
            bridge
                .lookup_and_load_longest_prefix(tenant_b, &prompt)
                .unwrap()
                .is_none()
        );
        assert_eq!(bridge.stats().misses, 1);
        assert_eq!(
            bridge
                .lookup_and_load_longest_prefix(tenant_a, &prompt)
                .unwrap(),
            Some((256, payload))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn different_model_fingerprint_never_collides() {
        let dir = temp_cache_dir("model_fp");
        let domain = IsolationDomainId::private_tenant(NonZeroU64::new(55).unwrap());
        let prefix = make_tokens(400, 256);
        let mut prompt = prefix.clone();
        prompt.push(TokenId(888));
        let payload = make_payload(0x71, 4_500);

        {
            Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64)
                .unwrap()
                .persist_snapshot(domain, &prefix, &payload)
                .unwrap();
        }
        {
            let mut bridge_b = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q8_0", 64).unwrap();
            assert_eq!(bridge_b.cached_snapshot_count(), 0);
            assert!(
                bridge_b
                    .lookup_and_load_longest_prefix(domain, &prompt)
                    .unwrap()
                    .is_none()
            );
        }
        let mut bridge_a2 = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        assert_eq!(
            bridge_a2
                .lookup_and_load_longest_prefix(domain, &prompt)
                .unwrap(),
            Some((256, payload))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_turn_longest_prefix_selects_512_over_256() {
        let dir = temp_cache_dir("longest_prefix");
        let domain = IsolationDomainId::private_tenant(NonZeroU64::new(88).unwrap());
        let full_prompt = make_tokens(10_000, 600);
        let payload_256 = make_payload(0x11, 4_200);
        let payload_512 = make_payload(0x22, 8_500);

        {
            let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
            bridge
                .persist_snapshot(domain, &full_prompt[..256], &payload_256)
                .unwrap();
            bridge
                .persist_snapshot(domain, &full_prompt[..512], &payload_512)
                .unwrap();
        }
        let mut reopened = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 64).unwrap();
        assert_eq!(
            reopened
                .lookup_and_load_longest_prefix(domain, &full_prompt)
                .unwrap(),
            Some((512, payload_512))
        );
        assert_eq!(
            reopened
                .lookup_and_load_longest_prefix(domain, &full_prompt[..300])
                .unwrap(),
            Some((256, payload_256))
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn contiguous_extent_wrap_and_eviction_preserves_newest_snapshots() {
        let dir = temp_cache_dir("extent_wrap_evict");
        let domain = IsolationDomainId::private_tenant(NonZeroU64::new(99).unwrap());
        let p1 = make_tokens(100, 256);
        let p2 = make_tokens(2000, 256);
        let p3 = make_tokens(4000, 256);
        let mut q1 = p1.clone();
        q1.push(TokenId(1));
        let mut q2 = p2.clone();
        q2.push(TokenId(2));
        let mut q3 = p3.clone();
        q3.push(TokenId(3));

        // 8 pages max = 32 KiB. Each 12 KiB payload takes 3 pages.
        // p1 -> [0..3), p2 -> [3..6), p3 needs 3 pages -> evicts oldest (p1) and wraps to [0..3).
        let d1 = make_payload(0x10, 12_000);
        let d2 = make_payload(0x20, 12_000);
        let d3 = make_payload(0x30, 12_000);

        {
            let mut bridge = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 8).unwrap();
            assert_eq!(bridge.persist_snapshot(domain, &p1, &d1).unwrap(), 3);
            assert_eq!(bridge.persist_snapshot(domain, &p2, &d2).unwrap(), 3);
            assert_eq!(bridge.persist_snapshot(domain, &p3, &d3).unwrap(), 3);
            assert_eq!(bridge.cached_snapshot_count(), 2);
        }

        let mut reopened = Qwen4SsdKvBridge::open(&dir, "qwen4-27b-q4_k_m", 8).unwrap();
        assert!(
            reopened
                .lookup_and_load_longest_prefix(domain, &q1)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            reopened
                .lookup_and_load_longest_prefix(domain, &q2)
                .unwrap(),
            Some((256, d2))
        );
        assert_eq!(
            reopened
                .lookup_and_load_longest_prefix(domain, &q3)
                .unwrap(),
            Some((256, d3))
        );
        assert!(reopened.stats().last_restore_mb_s > 0.0);
        let _ = fs::remove_dir_all(&dir);
    }
}
