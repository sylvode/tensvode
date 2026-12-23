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

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{OnceLock, RwLock};
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_kv_index::{ChunkedTokenDatabase, LMCACHE_CHUNK_TOKENS};
use tensvode_kv_persist::chacha20poly1305::{aead_open, aead_seal};
use tensvode_kv_persist::{BranchIdentity, SLAB_PAGE_SIZE, compute_branch_commitment};
use tensvode_loader_manifest::sha2::{hkdf_sha256_32, sha256};

#[path = "ssd_kv_page_codec.rs"]
mod ssd_kv_page_codec;
use ssd_kv_page_codec::{
    AEAD_BLOCK_SIZE, AEAD_TAG_LEN, ActivePrefixLeaseTable, FALLBACK_ENTROPY_CTR, MANIFEST_VERSION,
    SlabFile, SnapshotManifestEntry, build_isolation_key, compute_mb_s, derive_subkey, encode_hex,
    encrypted_payload_len, fast_checksum_u64, fill_random_bytes, first_16, io_err,
    load_or_create_master_key, open_blocks_parallel, parse_manifest_json, seal_blocks_parallel,
    serialize_manifest_json, write_atomic, zeroize_bytes,
};

const ENV_SSD_CACHE_DIR: &str = "TV_QWEN4_SSD_CACHE_DIR";
const ENV_SSD_CACHE_MAX_PAGES: &str = "TV_QWEN4_SSD_CACHE_MAX_PAGES";
/// Optional L2 SSD slab size ceiling in MiB (or suffixed byte/KiB/MiB/GiB value).
pub const ENV_SSD_CACHE_MAX_MIB: &str = "TV_QWEN4_SSD_CACHE_MAX_MIB";
const ENV_SSD_ENCRYPT: &str = "TV_QWEN4_SSD_ENCRYPT";
const ENV_SSD_SYNC: &str = "TV_QWEN4_SSD_SYNC";
const ENV_SSD_KEY_FILE: &str = "TV_QWEN4_SSD_KEY_FILE";
const ENV_SSD_MAX_WRITE_BYTES: &str = "TV_QWEN4_SSD_MAX_WRITE_BYTES";

/// Number of 4 KiB (`SLAB_PAGE_SIZE`) pages in 1 MiB (`256`).
pub const SLAB_PAGES_PER_MIB: usize = (1024 * 1024) / SLAB_PAGE_SIZE;
const DEFAULT_MAX_PAGES: usize = 65_536;
/// Default per-session SSD write safety ceiling (`8 GiB`) preventing Flash wear-out in
/// long-running autonomous coding agent loops (`P1b`). Set `TV_QWEN4_SSD_MAX_WRITE_BYTES=0`
/// to disable the ceiling explicitly.
pub const DEFAULT_MAX_WRITE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

const KEY_FILENAME: &str = "slab_key.bin";
const SLAB_FILENAME: &str = "mflashkv_slab.bin";
const MANIFEST_FILENAME: &str = "prefix_index.json";
const ENC_MANIFEST_MAGIC: &[u8; 8] = b"TVMIDX3\0";
const BLOCK_FORMAT_VERSION: u32 = 2;

/// Explicit safe runtime override for `Qwen4SsdKvBridge` directory and capacity budget,
/// avoiding process-wide `unsafe { std::env::set_var(...) }` mutations at `tv serve` startup.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SsdKvRuntimeOverride {
    pub cache_dir: Option<PathBuf>,
    pub max_mib: Option<usize>,
}

static SSD_KV_RUNTIME_OVERRIDE: OnceLock<RwLock<Option<SsdKvRuntimeOverride>>> = OnceLock::new();

fn ssd_kv_override_lock() -> &'static RwLock<Option<SsdKvRuntimeOverride>> {
    SSD_KV_RUNTIME_OVERRIDE.get_or_init(|| RwLock::new(None))
}

/// Installs an explicit process-level `SsdKvRuntimeOverride` using 100% safe synchronized state.
pub fn set_ssd_kv_runtime_override(override_cfg: Option<SsdKvRuntimeOverride>) {
    if let Ok(mut guard) = ssd_kv_override_lock().write() {
        *guard = override_cfg;
    }
}

/// Reads the current explicit `SsdKvRuntimeOverride`, if installed.
#[must_use]
pub fn current_ssd_kv_runtime_override() -> Option<SsdKvRuntimeOverride> {
    ssd_kv_override_lock()
        .read()
        .ok()
        .and_then(|guard| guard.clone())
}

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
    /// Hard cumulative SSD write-byte quota per session (`TV_QWEN4_SSD_MAX_WRITE_BYTES`,
    /// default `8 GiB`; `0` disables the quota). When exceeded, further L2 SSD writes are
    /// skipped cleanly while L1 RAM prefix cache and L2 SSD reads stay 100% operational.
    pub max_write_bytes: u64,
}

impl Default for SsdKvBridgeConfig {
    fn default() -> Self {
        Self {
            max_pages: DEFAULT_MAX_PAGES,
            encrypt: false,
            sync_on_write: false,
            max_write_bytes: DEFAULT_MAX_WRITE_BYTES,
        }
    }
}

/// Parses human-friendly byte sizes (`"4GB"`, `"512MB"`, `"2GiB"`, or raw integer bytes).
#[must_use]
pub fn parse_ssd_write_quota_bytes(raw: &str) -> Option<u64> {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return None;
    }
    let (num_str, mult) = if let Some(v) = s.strip_suffix("GIB").or_else(|| s.strip_suffix("GB")) {
        (v.trim(), 1024_u64 * 1024 * 1024)
    } else if let Some(v) = s.strip_suffix("MIB").or_else(|| s.strip_suffix("MB")) {
        (v.trim(), 1024_u64 * 1024)
    } else if let Some(v) = s.strip_suffix("KIB").or_else(|| s.strip_suffix("KB")) {
        (v.trim(), 1024_u64)
    } else {
        (s.as_str(), 1_u64)
    };
    num_str.parse::<u64>().ok().map(|n| n.saturating_mul(mult))
}

/// Converts an integer MiB slab budget (`> 0`) into 4 KiB slab pages without overflow.
#[must_use]
pub fn mib_to_slab_pages(max_mib: u64) -> Option<usize> {
    if max_mib == 0 {
        return None;
    }
    let pages_u64 = max_mib.checked_mul(SLAB_PAGES_PER_MIB as u64)?;
    usize::try_from(pages_u64).ok().filter(|&p| p > 0)
}

/// Parses `TV_QWEN4_SSD_CACHE_MAX_MIB` into a bounded 4 KiB page count (plain integer MiB
/// or suffixed `B`/`KB`/`KiB`/`MB`/`MiB`/`GB`/`GiB`). Returns `None` on empty, zero, `< 4 KiB`,
/// invalid, or overflowing values so callers fall back cleanly to defaults.
#[must_use]
pub fn parse_ssd_cache_max_mib_to_pages(raw: &str) -> Option<usize> {
    let s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return None;
    }
    let (num, mult) = if let Some(v) = s.strip_suffix("GIB").or_else(|| s.strip_suffix("GB")) {
        (v, 1024_u64 * 1024 * 1024)
    } else if let Some(v) = s.strip_suffix("MIB").or_else(|| s.strip_suffix("MB")) {
        (v, 1024_u64 * 1024)
    } else if let Some(v) = s.strip_suffix("KIB").or_else(|| s.strip_suffix("KB")) {
        (v, 1024_u64)
    } else if let Some(v) = s.strip_suffix('B') {
        (v, 1_u64)
    } else {
        return mib_to_slab_pages(s.parse::<u64>().ok()?);
    };
    let bytes = num.trim().parse::<u64>().ok()?.checked_mul(mult)?;
    usize::try_from(bytes / (SLAB_PAGE_SIZE as u64))
        .ok()
        .filter(|&p| p > 0)
}

fn resolve_max_pages(env_pages: Option<usize>, env_mib: Option<&str>) -> usize {
    let pages_cap = env_pages.filter(|&n| n > 0);
    let mib_cap = env_mib.and_then(parse_ssd_cache_max_mib_to_pages);
    match (pages_cap, mib_cap) {
        (Some(p), Some(m)) => p.min(m),
        (Some(p), None) => p,
        (None, Some(m)) => m,
        (None, None) => DEFAULT_MAX_PAGES,
    }
}

impl SsdKvBridgeConfig {
    /// Maximum on-disk byte capacity of `mflashkv_slab.bin` (`max_pages * SLAB_PAGE_SIZE`).
    #[must_use]
    pub const fn max_slab_bytes(&self) -> u64 {
        (self.max_pages as u64).saturating_mul(SLAB_PAGE_SIZE as u64)
    }

    /// Returns a copy with `max_pages` set from `max_mib` (ignored if `max_mib == 0` or overflow).
    #[must_use]
    pub fn with_max_mib(mut self, max_mib: u64) -> Self {
        if let Some(pages) = mib_to_slab_pages(max_mib) {
            self.max_pages = pages;
        }
        self
    }

    /// Reads bridge configuration using a custom env lookup function (deterministic for testing).
    #[must_use]
    pub fn from_env_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let env_pages = get(ENV_SSD_CACHE_MAX_PAGES).and_then(|v| v.trim().parse::<usize>().ok());
        let env_mib = get(ENV_SSD_CACHE_MAX_MIB);
        let max_pages = resolve_max_pages(env_pages, env_mib.as_deref());
        let encrypt = parse_env_flag(get(ENV_SSD_ENCRYPT).as_deref());
        let sync_on_write = parse_env_flag(get(ENV_SSD_SYNC).as_deref());
        let max_write_bytes = get(ENV_SSD_MAX_WRITE_BYTES)
            .and_then(|v| parse_ssd_write_quota_bytes(&v))
            .unwrap_or(DEFAULT_MAX_WRITE_BYTES);
        Self {
            max_pages,
            encrypt,
            sync_on_write,
            max_write_bytes,
        }
    }

    /// Reads bridge configuration from environment variables with fast plaintext defaults.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_env_lookup(|var| std::env::var(var).ok())
    }
}

fn parse_env_flag(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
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
    pub max_write_bytes: u64,
    pub write_quota_tripped: bool,
    pub writes_skipped_by_quota: u64,
    pub evictions: u64,
    pub evicted_pages: u64,
    pub eviction_skips_active_lease: u64,
    pub active_leases: usize,
    pub cached_snapshots: usize,
    pub occupied_pages: u64,
    pub max_pages: u64,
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
    active_leases: ActivePrefixLeaseTable,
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
    /// Opens a bridge when an explicit `SsdKvRuntimeOverride` or `TV_QWEN4_SSD_CACHE_DIR`
    /// is configured and non-empty, scoping files by `model_fingerprint` so distinct models
    /// and quantizations never collide.
    #[must_use]
    pub fn open_from_env(model_fingerprint: &str) -> Option<Self> {
        Self::open_from_env_with_default_mib(model_fingerprint, 0)
    }

    /// Variant of [`Self::open_from_env`] supplying a model-specific fallback slab budget in MiB
    /// whenever neither `--kv-cache-max-mib` nor `TV_QWEN4_SSD_CACHE_MAX_MIB`/`MAX_PAGES` is set.
    #[must_use]
    pub fn open_from_env_with_default_mib(
        model_fingerprint: &str,
        default_mib_when_unset: u64,
    ) -> Option<Self> {
        let rt_override = current_ssd_kv_runtime_override();
        let base_dir = rt_override
            .as_ref()
            .and_then(|o| o.cache_dir.clone())
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| {
                let raw = std::env::var(ENV_SSD_CACHE_DIR).ok()?;
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(trimmed))
                }
            })?;
        let mut cfg = SsdKvBridgeConfig::from_env();
        let has_env_cap = std::env::var_os(ENV_SSD_CACHE_MAX_MIB).is_some()
            || std::env::var_os(ENV_SSD_CACHE_MAX_PAGES).is_some();
        if let Some(max_mib) = rt_override.and_then(|o| o.max_mib) {
            cfg = cfg.with_max_mib(max_mib.max(1) as u64);
        } else if !has_env_cap && default_mib_when_unset > 0 {
            cfg = cfg.with_max_mib(default_mib_when_unset);
        }
        let fp = sha256(model_fingerprint.as_bytes());
        Self::open_with_config(
            base_dir.join(format!("m_{}", encode_hex(&fp[..8]))),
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
                max_write_bytes: DEFAULT_MAX_WRITE_BYTES,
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
            max_write_bytes: cfg.max_write_bytes,
            max_pages: cfg.max_pages as u64,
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
            active_leases: ActivePrefixLeaseTable::default(),
            next_page_id: 0,
            nonce_counter: 0,
            write_seq: 0,
            stats,
        };
        bridge.reload_manifest(slab_len);
        bridge.sync_capacity_stats();
        let max_slab_bytes = bridge.config.max_slab_bytes();
        if slab_len > max_slab_bytes {
            bridge.slab_file.set_len(max_slab_bytes)?;
            if bridge.config.sync_on_write {
                bridge.slab_file.sync_all()?;
            }
        }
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

    /// Acquires an active subtree lease protecting `prefix_tokens` (and its ancestors/descendants
    /// in `domain_id`) from SSD slab eviction until [`Self::release_prefix_lease`] is called.
    pub fn acquire_prefix_lease(
        &mut self,
        domain_id: IsolationDomainId,
        prefix_tokens: &[TokenId],
    ) -> u64 {
        let id = self.active_leases.acquire(domain_id, prefix_tokens);
        self.sync_capacity_stats();
        id
    }

    /// Releases a previously acquired active prefix lease.
    pub fn release_prefix_lease(&mut self, lease_id: u64) -> bool {
        let released = self.active_leases.release(lease_id);
        self.sync_capacity_stats();
        released
    }

    fn sync_capacity_stats(&mut self) {
        self.stats.active_leases = self.active_leases.len();
        self.stats.cached_snapshots = self.cached_snapshot_count();
        self.stats.occupied_pages = self.entries.iter().map(|e| e.num_pages).sum();
        self.stats.max_pages = self.config.max_pages as u64;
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
        let projected_disk_bytes = (num_pages as u64).saturating_mul(SLAB_PAGE_SIZE as u64);
        if self.config.max_write_bytes > 0
            && self
                .stats
                .bytes_written
                .saturating_add(projected_disk_bytes)
                > self.config.max_write_bytes
        {
            if !self.stats.write_quota_tripped {
                self.stats.write_quota_tripped = true;
                eprintln!(
                    "[tv-ssd-kv] SSD wear-protection quota reached ({} / {} bytes written); pausing L2 writes while keeping L1 RAM + L2 reads active",
                    self.stats.bytes_written, self.config.max_write_bytes
                );
            }
            self.stats.writes_skipped_by_quota =
                self.stats.writes_skipped_by_quota.saturating_add(1);
            return Ok(0);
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
        self.sync_capacity_stats();
        Ok(num_pages)
    }

    /// Atomically looks up the longest cached prefix, loads its verified payload, and acquires an
    /// active subtree lease protecting it from concurrent eviction until released.
    pub fn lookup_and_load_longest_prefix_with_lease(
        &mut self,
        domain_id: IsolationDomainId,
        prompt_tokens: &[TokenId],
    ) -> CoreResult<Option<(usize, Vec<u8>, u64)>> {
        let Some((matched_len, payload)) =
            self.lookup_and_load_longest_prefix(domain_id, prompt_tokens)?
        else {
            return Ok(None);
        };
        let lease_id = self.acquire_prefix_lease(domain_id, &prompt_tokens[..matched_len]);
        Ok(Some((matched_len, payload, lease_id)))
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
            let mut skipped_leased = 0_u64;
            let mut oldest_unleased: Option<(usize, u64)> = None;
            for (idx, e) in self.entries.iter().enumerate() {
                if self.active_leases.protects_entry(e) {
                    skipped_leased = skipped_leased.saturating_add(1);
                    continue;
                }
                if oldest_unleased.is_none_or(|(_, seq)| e.write_seq < seq) {
                    oldest_unleased = Some((idx, e.write_seq));
                }
            }
            if skipped_leased > 0 {
                self.stats.eviction_skips_active_lease = self
                    .stats
                    .eviction_skips_active_lease
                    .saturating_add(skipped_leased);
            }
            let Some((oldest_idx, _)) = oldest_unleased else {
                self.sync_capacity_stats();
                return Err(CoreError::ResourceExhausted(
                    "SSD slab eviction blocked: all occupied extents belong to active leased subtrees",
                ));
            };
            let evicted = self.entries.swap_remove(oldest_idx);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            self.stats.evicted_pages = self.stats.evicted_pages.saturating_add(evicted.num_pages);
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
            // disk -- zero plaintext prefix token IDs ever appear in the index or temp file!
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "qwen4_ssd_kv_bridge_tests.rs"]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod disk_budget_tests {
    use super::*;
    use std::num::NonZeroU64;

    fn cfg_for(pairs: &[(&str, &str)]) -> SsdKvBridgeConfig {
        SsdKvBridgeConfig::from_env_lookup(|k| {
            pairs
                .iter()
                .find(|(ek, _)| *ek == k)
                .map(|(_, v)| (*v).into())
        })
    }

    #[test]
    fn ssd_cache_max_mib_parsing_and_env_resolution_default_cleanly() {
        let cases = [
            ("1", Some(256)),
            ("64", Some(64 * 256)),
            ("16MiB", Some(16 * 256)),
            ("2GB", Some(2 * 1024 * 256)),
            ("64KB", Some(16)),
            ("32768B", Some(8)),
            ("", None),
            ("0", None),
            ("4095B", None),
            ("-8", None),
            ("bad", None),
        ];
        for (raw, expected) in cases {
            assert_eq!(parse_ssd_cache_max_mib_to_pages(raw), expected);
        }
        assert_eq!(
            (mib_to_slab_pages(0), mib_to_slab_pages(4)),
            (None, Some(1024))
        );

        let unset = cfg_for(&[]);
        assert_eq!(
            (unset.max_pages, unset.max_slab_bytes(), unset.encrypt),
            (
                DEFAULT_MAX_PAGES,
                (DEFAULT_MAX_PAGES * SLAB_PAGE_SIZE) as u64,
                false
            )
        );
        let mib = cfg_for(&[(ENV_SSD_CACHE_MAX_MIB, "1024"), (ENV_SSD_ENCRYPT, "1")]);
        assert_eq!(
            (mib.max_pages, mib.max_slab_bytes(), mib.encrypt),
            (1024 * 256, 1 << 30, true)
        );

        let both = cfg_for(&[
            (ENV_SSD_CACHE_MAX_PAGES, "65536"),
            (ENV_SSD_CACHE_MAX_MIB, "16"),
        ]);
        assert_eq!(both.max_pages, 16 * SLAB_PAGES_PER_MIB);
        assert_eq!(
            SsdKvBridgeConfig::default()
                .with_max_mib(2)
                .max_slab_bytes(),
            2 << 20
        );
    }

    #[test]
    fn encrypted_slab_enforces_max_mib_budget_eviction_and_reopen_shrink() {
        let dir = std::env::temp_dir().join(format!(
            "tv_qwen4_ssd_max_mib_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = fs::remove_dir_all(&dir);
        let cfg_64k = cfg_for(&[(ENV_SSD_CACHE_MAX_MIB, "64KB"), (ENV_SSD_ENCRYPT, "true")]);
        assert_eq!(
            (cfg_64k.max_pages, cfg_64k.max_slab_bytes(), cfg_64k.encrypt),
            (16, 65_536, true)
        );

        let dom = IsolationDomainId::private_tenant(NonZeroU64::new(31).unwrap());
        let mk_p = |b: u32| -> Vec<TokenId> { (b..b + 256).map(TokenId).collect() };
        let mk_q = |p: &[TokenId], t: u32| -> Vec<TokenId> { [p, &[TokenId(t)]].concat() };
        let (p1, p2, p3) = (mk_p(100), mk_p(1100), mk_p(2100));
        let (q1, q2, q3) = (mk_q(&p1, 1), mk_q(&p2, 2), mk_q(&p3, 3));
        let (d1, d2, d3) = (
            vec![0x11; 24 << 10],
            vec![0x22; 24 << 10],
            vec![0x33; 24 << 10],
        );

        let slab_path = {
            let mut b = Qwen4SsdKvBridge::open_with_config(&dir, "fp-mib", cfg_64k).unwrap();
            assert_eq!(b.persist_snapshot(dom, &p1, &d1).unwrap(), 7);
            assert_eq!(b.persist_snapshot(dom, &p2, &d2).unwrap(), 7);
            assert_eq!(b.persist_snapshot(dom, &p3, &d3).unwrap(), 7); // Evicts p1, reuses [0..7).
            assert_eq!(b.cached_snapshot_count(), 2);
            let big = b
                .persist_snapshot(dom, &p1, &vec![0x44; 70 << 10])
                .unwrap_err();
            assert!(matches!(big, CoreError::ResourceExhausted(_)));
            assert!(fs::metadata(b.slab_file_path()).unwrap().len() <= cfg_64k.max_slab_bytes());
            b.slab_file_path()
        };

        let mut r = Qwen4SsdKvBridge::open_with_config(&dir, "fp-mib", cfg_64k).unwrap();
        assert_eq!(r.lookup_and_load_longest_prefix(dom, &q1).unwrap(), None);
        assert_eq!(
            r.lookup_and_load_longest_prefix(dom, &q2).unwrap(),
            Some((256, d2))
        );
        assert_eq!(
            r.lookup_and_load_longest_prefix(dom, &q3).unwrap(),
            Some((256, d3.clone()))
        );
        drop(r);

        let cfg_32k = cfg_for(&[(ENV_SSD_CACHE_MAX_MIB, "32KB"), (ENV_SSD_ENCRYPT, "1")]);
        let mut t = Qwen4SsdKvBridge::open_with_config(&dir, "fp-mib", cfg_32k).unwrap();
        assert!(fs::metadata(&slab_path).unwrap().len() <= cfg_32k.max_slab_bytes());
        assert_eq!(t.lookup_and_load_longest_prefix(dom, &q2).unwrap(), None);
        assert_eq!(
            t.lookup_and_load_longest_prefix(dom, &q3).unwrap(),
            Some((256, d3))
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
