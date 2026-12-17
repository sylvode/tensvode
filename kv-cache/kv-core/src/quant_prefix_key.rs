//! Quantized KV prefix cache key (`QuantPrefixCacheKey`, `TVQ1:kv_prefix_key`) and dual-cap
//! lease-aware LRU pool (`QuantPrefixCachePool`, `Q36`).
//!
//! Guarantees zero cross-tenant, cross-binding, cross-state, or cross-protocol KV prefix reuse,
//! enforces deterministic entry-count and byte-size ceilings, and refuses to evict any entry with
//! active request leases (`QuantErrorCode::SnapshotLeaseConflict`, exit 64).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::PageId;
use tensvode_quant_core::{CanonicalEncoder, Digest};

/// Canonical domain tag for `QuantPrefixCacheKey` SHA-256 digests (`TVQ1:kv_prefix_key`).
pub const KV_PREFIX_KEY_DOMAIN: &str = "kv_prefix_key";

/// Default entry-count ceiling for [`QuantPrefixCachePool`] (`16` resident prefix entries).
pub const DEFAULT_QUANT_PREFIX_MAX_ENTRIES: usize = 16;

/// Canonical 5-tuple KV prefix identity strictly isolating tenants, quantization bindings,
/// state snapshots, KV quantization protocols, and exact token prefixes (`Q36`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuantPrefixCacheKey {
    pub isolation_domain: String,
    pub binding_id: Digest,
    pub state_id: Digest,
    pub kv_protocol: String,
    pub exact_token_prefix: Vec<u32>,
}

impl QuantPrefixCacheKey {
    /// Constructs and validates a [`QuantPrefixCacheKey`].
    pub fn new(
        isolation_domain: impl Into<String>,
        binding_id: Digest,
        state_id: Digest,
        kv_protocol: impl Into<String>,
        exact_token_prefix: Vec<u32>,
    ) -> CoreResult<Self> {
        let key = Self {
            isolation_domain: isolation_domain.into(),
            binding_id,
            state_id,
            kv_protocol: kv_protocol.into(),
            exact_token_prefix,
        };
        key.validate()?;
        Ok(key)
    }

    /// Validates non-empty domain/protocol strings and non-empty token prefix.
    pub fn validate(&self) -> CoreResult<()> {
        if self.isolation_domain.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPrefixCacheKey::validate",
                "isolation_domain must be non-empty",
            ));
        }
        if self.kv_protocol.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "QuantPrefixCacheKey::validate",
                "kv_protocol must be non-empty",
            ));
        }
        if self.exact_token_prefix.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantPrefixCacheKey::validate",
                "exact_token_prefix must contain at least 1 token",
            ));
        }
        Ok(())
    }

    /// Encodes all 5 fields deterministically with explicit length prefixes into a `TVQ1:` stream.
    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.isolation_domain);
        enc.write_digest(&self.binding_id);
        enc.write_digest(&self.state_id);
        enc.write_str(&self.kv_protocol);
        enc.write_u64(self.exact_token_prefix.len() as u64);
        for &tok in &self.exact_token_prefix {
            enc.write_u32(tok);
        }
    }

    /// Computes the canonical `TVQ1:kv_prefix_key` SHA-256 digest across all 5 dimensions.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        self.canonical_encode(&mut enc);
        enc.finish_domain(KV_PREFIX_KEY_DOMAIN)
    }
}

/// Resident quantized KV prefix cache entry stored inside [`QuantPrefixCachePool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantPrefixCacheEntry {
    pub key: QuantPrefixCacheKey,
    pub key_digest: Digest,
    pub page_id: PageId,
    pub byte_size: u64,
    pub active_leases: usize,
    pub last_used_tick: u64,
}

/// Active lease pinning a resident entry inside [`QuantPrefixCachePool`] against LRU eviction
/// or domain/binding invalidation until explicitly released via [`QuantPrefixCachePool::release_lease`].
#[must_use = "QuantPrefixLease pins pool capacity until released; prefer QuantPrefixLeaseGuard for RAII auto-release"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantPrefixLease {
    pub lease_id: u64,
    pub key_digest: Digest,
    pub page_id: PageId,
    pub byte_size: u64,
    pub isolation_domain: String,
    pub binding_id: Digest,
    pub state_id: Digest,
    pub kv_protocol: String,
}

/// RAII scoped lease guard that automatically releases its [`QuantPrefixLease`] on drop
/// (preventing leaked leases on early return, cancellation, or panic, `A3-M6`).
pub struct QuantPrefixLeaseGuard {
    pool: Arc<Mutex<QuantPrefixCachePool>>,
    lease: Option<QuantPrefixLease>,
}

impl QuantPrefixLeaseGuard {
    /// Acquires an eviction-blocking RAII lease on `key` from a shared [`QuantPrefixCachePool`].
    pub fn acquire(
        pool: &Arc<Mutex<QuantPrefixCachePool>>,
        key: &QuantPrefixCacheKey,
    ) -> CoreResult<Option<Self>> {
        let mut guard = pool.lock().unwrap_or_else(|p| p.into_inner());
        let Some(lease) = guard.acquire_lease(key)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            pool: Arc::clone(pool),
            lease: Some(lease),
        }))
    }

    #[must_use]
    pub fn lease(&self) -> Option<&QuantPrefixLease> {
        self.lease.as_ref()
    }

    /// Explicitly releases the lease early, propagating any error.
    pub fn release(mut self) -> CoreResult<()> {
        if let Some(lease) = self.lease.take() {
            let mut guard = self.pool.lock().unwrap_or_else(|p| p.into_inner());
            guard.release_lease(lease)?;
        }
        Ok(())
    }
}

impl Drop for QuantPrefixLeaseGuard {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take() {
            let mut guard = self.pool.lock().unwrap_or_else(|p| p.into_inner());
            let _ = guard.release_lease(lease);
        }
    }
}

/// Dual-cap (`max_entries` AND `max_bytes`) quantized KV prefix cache pool enforcing strict
/// 5-tuple isolation and deterministic LRU eviction of unleased entries only (`Q36`).
#[derive(Clone, Debug)]
pub struct QuantPrefixCachePool {
    pub max_entries: usize,
    pub max_bytes: u64,
    used_bytes: u64,
    lru_clock: u64,
    next_lease_id: u64,
    evicted_count: u64,
    entries: BTreeMap<Digest, QuantPrefixCacheEntry>,
    active_leases: BTreeMap<u64, Digest>,
    last_evicted: Vec<Digest>,
}

impl QuantPrefixCachePool {
    /// Creates a new pool with explicit entry-count and byte-size ceilings.
    pub fn new(max_entries: usize, max_bytes: u64) -> CoreResult<Self> {
        if max_entries == 0 || max_bytes == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "QuantPrefixCachePool::new",
                format!(
                    "pool ceilings must be positive (got max_entries={max_entries}, max_bytes={max_bytes})"
                ),
            ));
        }
        Ok(Self {
            max_entries,
            max_bytes,
            used_bytes: 0,
            lru_clock: 0,
            next_lease_id: 1,
            evicted_count: 0,
            entries: BTreeMap::new(),
            active_leases: BTreeMap::new(),
            last_evicted: Vec::new(),
        })
    }

    /// Creates a new pool with the default entry ceiling (`16`) and explicit `max_bytes`.
    pub fn with_default_entries(max_bytes: u64) -> CoreResult<Self> {
        Self::new(DEFAULT_QUANT_PREFIX_MAX_ENTRIES, max_bytes)
    }

    /// Inserts or updates a prefix entry, enforcing dual caps (`max_entries` and `max_bytes`) via
    /// deterministic LRU eviction of unleased entries only.
    ///
    /// Returns:
    /// - `QuantErrorCode::BudgetInfeasible` (exit 61) if `byte_size > max_bytes` or `max_entries == 0`.
    /// - `QuantErrorCode::SnapshotLeaseConflict` (exit 64) if the target entry is actively leased or
    ///   if capacity cannot be freed without evicting actively leased entries (atomically preserving
    ///   existing pool contents on error).
    pub fn insert(
        &mut self,
        key: QuantPrefixCacheKey,
        page_id: PageId,
        byte_size: u64,
    ) -> CoreResult<Digest> {
        key.validate()?;
        if byte_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "QuantPrefixCachePool::insert",
                "KV prefix entry byte_size must be >= 1",
            ));
        }
        if self.max_entries == 0 || byte_size > self.max_bytes {
            return Err(CoreError::quant(
                QuantErrorCode::BudgetInfeasible,
                "QuantPrefixCachePool::insert",
                format!(
                    "entry size {byte_size} bytes exceeds pool ceiling (max_entries={}, max_bytes={})",
                    self.max_entries, self.max_bytes
                ),
            ));
        }

        let key_digest = key.digest();
        let replacing_existing = if let Some(existing) = self.entries.get(&key_digest) {
            if existing.key != key {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "QuantPrefixCachePool::insert",
                    format!("canonical key digest collision rejected for {key_digest}"),
                ));
            }
            if existing.active_leases > 0 {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantPrefixCachePool::insert",
                    format!(
                        "cannot overwrite actively leased prefix entry {key_digest} (active_leases={})",
                        existing.active_leases
                    ),
                ));
            }
            true
        } else {
            false
        };

        // Atomic feasibility pre-check: verify leased entries + new entry can satisfy BOTH caps
        // before evicting any unleased entry.
        let mut leased_entries = 0_usize;
        let mut leased_bytes = 0_u128;
        for entry in self.entries.values() {
            if entry.active_leases > 0 {
                leased_entries = leased_entries.saturating_add(1);
                leased_bytes = leased_bytes.saturating_add(u128::from(entry.byte_size));
            }
        }
        if leased_entries.saturating_add(1) > self.max_entries
            || leased_bytes.saturating_add(u128::from(byte_size)) > u128::from(self.max_bytes)
        {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantPrefixCachePool::insert",
                format!(
                    "cannot fit entry ({byte_size} bytes) without evicting active leased entries \
                     (leased_entries={leased_entries}/{}, leased_bytes={leased_bytes}/{})",
                    self.max_entries, self.max_bytes
                ),
            ));
        }

        self.last_evicted.clear();
        if replacing_existing && let Some(old) = self.entries.remove(&key_digest) {
            self.used_bytes = self.used_bytes.saturating_sub(old.byte_size);
        }

        // Deterministic LRU eviction of unleased entries until both entry-count and byte caps fit.
        while self.entries.len().saturating_add(1) > self.max_entries
            || u128::from(self.used_bytes).saturating_add(u128::from(byte_size))
                > u128::from(self.max_bytes)
        {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.active_leases == 0)
                .min_by_key(|(d, e)| (e.last_used_tick, **d))
                .map(|(d, _)| *d);

            let Some(victim_digest) = victim else {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantPrefixCachePool::insert",
                    "no unleased KV prefix entries available for LRU eviction",
                ));
            };
            if let Some(removed) = self.entries.remove(&victim_digest) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.byte_size);
                self.evicted_count = self.evicted_count.saturating_add(1);
                self.last_evicted.push(victim_digest);
            }
        }

        let tick = self.next_tick();
        self.used_bytes = self.used_bytes.saturating_add(byte_size);
        self.entries.insert(
            key_digest,
            QuantPrefixCacheEntry {
                key,
                key_digest,
                page_id,
                byte_size,
                active_leases: 0,
                last_used_tick: tick,
            },
        );
        Ok(key_digest)
    }

    /// Looks up an entry ONLY if all 5 key dimensions (`isolation_domain`, `binding_id`,
    /// `state_id`, `kv_protocol`, `exact_token_prefix`) match exactly, refreshing its LRU tick.
    pub fn lookup(&mut self, key: &QuantPrefixCacheKey) -> Option<&QuantPrefixCacheEntry> {
        let digest = key.digest();
        let matched = self
            .entries
            .get(&digest)
            .is_some_and(|entry| &entry.key == key);
        if !matched {
            return None;
        }
        let tick = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&digest) {
            entry.last_used_tick = tick;
            return Some(entry);
        }
        None
    }

    /// Read-only exact lookup without mutating LRU recency order.
    #[must_use]
    pub fn peek(&self, key: &QuantPrefixCacheKey) -> Option<&QuantPrefixCacheEntry> {
        let digest = key.digest();
        self.entries.get(&digest).filter(|entry| &entry.key == key)
    }

    /// Acquires an eviction-blocking lease on the cached entry matching `key` across all 5
    /// isolation dimensions, returning `Ok(None)` on cache miss.
    pub fn acquire_lease(
        &mut self,
        key: &QuantPrefixCacheKey,
    ) -> CoreResult<Option<QuantPrefixLease>> {
        key.validate()?;
        let digest = key.digest();
        let matched = self
            .entries
            .get(&digest)
            .is_some_and(|entry| &entry.key == key);
        if !matched {
            return Ok(None);
        }
        let tick = self.next_tick();
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);

        let Some(entry) = self.entries.get_mut(&digest) else {
            return Ok(None);
        };
        entry.active_leases = entry.active_leases.saturating_add(1);
        entry.last_used_tick = tick;
        let lease = QuantPrefixLease {
            lease_id,
            key_digest: digest,
            page_id: entry.page_id,
            byte_size: entry.byte_size,
            isolation_domain: entry.key.isolation_domain.clone(),
            binding_id: entry.key.binding_id,
            state_id: entry.key.state_id,
            kv_protocol: entry.key.kv_protocol.clone(),
        };
        self.active_leases.insert(lease_id, digest);
        Ok(Some(lease))
    }

    /// Releases a previously acquired [`QuantPrefixLease`], making the entry eligible for LRU
    /// eviction once its lease count drops to zero.
    pub fn release_lease(&mut self, lease: QuantPrefixLease) -> CoreResult<()> {
        let Some(recorded_digest) = self.active_leases.get(&lease.lease_id).copied() else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantPrefixCachePool::release_lease",
                format!("unknown or already-released lease_id {}", lease.lease_id),
            ));
        };
        if recorded_digest != lease.key_digest {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantPrefixCachePool::release_lease",
                format!(
                    "lease {} digest mismatch: expected {}, got {}",
                    lease.lease_id, recorded_digest, lease.key_digest
                ),
            ));
        }
        let Some(entry) = self.entries.get_mut(&recorded_digest) else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantPrefixCachePool::release_lease",
                format!("leased entry {recorded_digest} missing from pool"),
            ));
        };
        if entry.active_leases == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantPrefixCachePool::release_lease",
                format!("entry {recorded_digest} lease counter underflow"),
            ));
        }
        self.active_leases.remove(&lease.lease_id);
        entry.active_leases -= 1;
        Ok(())
    }

    /// Attempts to evict a specific entry; refuses with `SnapshotLeaseConflict` (exit 64) if the
    /// entry currently has active leases.
    pub fn evict_entry(&mut self, key: &QuantPrefixCacheKey) -> CoreResult<bool> {
        let digest = key.digest();
        let Some(entry) = self.entries.get(&digest) else {
            return Ok(false);
        };
        if &entry.key != key {
            return Ok(false);
        }
        if entry.active_leases > 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "QuantPrefixCachePool::evict_entry",
                format!(
                    "refused to evict actively leased KV prefix {digest} (active_leases={})",
                    entry.active_leases
                ),
            ));
        }
        if let Some(removed) = self.entries.remove(&digest) {
            self.used_bytes = self.used_bytes.saturating_sub(removed.byte_size);
            self.evicted_count = self.evicted_count.saturating_add(1);
            return Ok(true);
        }
        Ok(false)
    }

    /// Invalidates all entries belonging to `isolation_domain`, failing atomically with
    /// `SnapshotLeaseConflict` (exit 64) if any matching entry holds an active lease.
    pub fn invalidate_domain(&mut self, isolation_domain: &str) -> CoreResult<usize> {
        let targets: Vec<Digest> = self
            .entries
            .iter()
            .filter(|(_, e)| e.key.isolation_domain == isolation_domain)
            .map(|(d, _)| *d)
            .collect();
        for digest in &targets {
            if self
                .entries
                .get(digest)
                .is_some_and(|e| e.active_leases > 0)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantPrefixCachePool::invalidate_domain",
                    format!(
                        "cannot invalidate domain `{isolation_domain}` while entry {digest} is leased"
                    ),
                ));
            }
        }
        let mut removed = 0_usize;
        for digest in targets {
            if let Some(entry) = self.entries.remove(&digest) {
                self.used_bytes = self.used_bytes.saturating_sub(entry.byte_size);
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Invalidates all entries belonging to `binding_id`, failing atomically with
    /// `SnapshotLeaseConflict` (exit 64) if any matching entry holds an active lease.
    pub fn invalidate_binding(&mut self, binding_id: Digest) -> CoreResult<usize> {
        let targets: Vec<Digest> = self
            .entries
            .iter()
            .filter(|(_, e)| e.key.binding_id == binding_id)
            .map(|(d, _)| *d)
            .collect();
        for digest in &targets {
            if self
                .entries
                .get(digest)
                .is_some_and(|e| e.active_leases > 0)
            {
                return Err(CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "QuantPrefixCachePool::invalidate_binding",
                    format!(
                        "cannot invalidate binding {binding_id} while entry {digest} is leased"
                    ),
                ));
            }
        }
        let mut removed = 0_usize;
        for digest in targets {
            if let Some(entry) = self.entries.remove(&digest) {
                self.used_bytes = self.used_bytes.saturating_sub(entry.byte_size);
                removed += 1;
            }
        }
        Ok(removed)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        self.active_leases.len()
    }

    #[must_use]
    pub fn evicted_count(&self) -> u64 {
        self.evicted_count
    }

    #[must_use]
    pub fn last_evicted_digests(&self) -> &[Digest] {
        &self.last_evicted
    }

    fn next_tick(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.saturating_add(1);
        self.lru_clock
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn test_digest(label: &str) -> Digest {
        Digest::hash_domain("test_kv", label.as_bytes())
    }

    fn make_key(
        domain: &str,
        binding: &str,
        state: &str,
        protocol: &str,
        tokens: &[u32],
    ) -> QuantPrefixCacheKey {
        QuantPrefixCacheKey::new(
            domain,
            test_digest(binding),
            test_digest(state),
            protocol,
            tokens.to_vec(),
        )
        .unwrap()
    }

    #[test]
    fn t_q36_kv_prefix_pos() {
        // 1. Canonical TVQ1:kv_prefix_key digest determinism & field sensitivity.
        let k0 = make_key("tenant-a", "bind-1", "state-1", "fp8_e4m3_v1", &[1, 2, 3]);
        let mut enc = CanonicalEncoder::new();
        k0.canonical_encode(&mut enc);
        assert_eq!(k0.digest(), enc.finish_domain("kv_prefix_key"));
        assert_eq!(k0.digest(), k0.digest());

        // Distinct along any single dimension produces a distinct canonical digest.
        assert_ne!(
            k0.digest(),
            make_key("tenant-b", "bind-1", "state-1", "fp8_e4m3_v1", &[1, 2, 3]).digest()
        );
        assert_ne!(
            k0.digest(),
            make_key("tenant-a", "bind-2", "state-1", "fp8_e4m3_v1", &[1, 2, 3]).digest()
        );
        assert_ne!(
            k0.digest(),
            make_key("tenant-a", "bind-1", "state-2", "fp8_e4m3_v1", &[1, 2, 3]).digest()
        );
        assert_ne!(
            k0.digest(),
            make_key("tenant-a", "bind-1", "state-1", "int8_sym_v1", &[1, 2, 3]).digest()
        );
        assert_ne!(
            k0.digest(),
            make_key("tenant-a", "bind-1", "state-1", "fp8_e4m3_v1", &[1, 2, 4]).digest()
        );

        // 2. Default entry ceiling is 16.
        let default_pool = QuantPrefixCachePool::with_default_entries(64 * 1024).unwrap();
        assert_eq!(default_pool.max_entries, 16);
        assert_eq!(default_pool.used_bytes(), 0);

        // 3. Deterministic LRU eviction under entry cap AND lease pinning protection.
        let mut pool = QuantPrefixCachePool::new(3, 4096).unwrap();
        let ka = make_key("tenant-a", "bind-1", "st-1", "fp8_e4m3_v1", &[10, 11]);
        let kb = make_key("tenant-a", "bind-1", "st-1", "fp8_e4m3_v1", &[20, 21]);
        let kc = make_key("tenant-a", "bind-1", "st-1", "fp8_e4m3_v1", &[30, 31]);
        let kd = make_key("tenant-a", "bind-1", "st-1", "fp8_e4m3_v1", &[40, 41]);

        let da = pool.insert(ka.clone(), PageId(1), 1024).unwrap();
        let db = pool.insert(kb.clone(), PageId(2), 1024).unwrap();
        let dc = pool.insert(kc.clone(), PageId(3), 1024).unwrap();
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.used_bytes(), 3072);

        // Touch `ka` so `kb` becomes the oldest unleased entry; lease `kb` so `kc` must be evicted instead!
        assert_eq!(pool.lookup(&ka).unwrap().page_id, PageId(1));
        let lease_b = pool.acquire_lease(&kb).unwrap().unwrap();
        assert_eq!(lease_b.key_digest, db);
        assert_eq!(pool.active_lease_count(), 1);

        // Insert `kd`: `kb` is leased and `ka` was touched after `kc`? Wait: `ka` was touched after `kc`,
        // so `kc` is older than `ka` AND unleased -> `kc` MUST be evicted while leased `kb` stays pinned!
        let _dd = pool.insert(kd.clone(), PageId(4), 1024).unwrap();
        assert_eq!(pool.last_evicted_digests(), &[dc]);
        assert!(pool.peek(&kc).is_none());
        assert!(pool.peek(&kb).is_some());
        assert!(pool.peek(&ka).is_some());
        assert!(pool.peek(&kd).is_some());
        assert_eq!(pool.len(), 3);
        assert_eq!(pool.used_bytes(), 3072);

        // 4. Release `lease_b` and verify byte-cap eviction removes multiple unleased LRU entries cleanly.
        pool.release_lease(lease_b).unwrap();
        assert_eq!(pool.active_lease_count(), 0);
        let ke = make_key("tenant-a", "bind-1", "st-1", "fp8_e4m3_v1", &[50, 51]);
        let _de = pool.insert(ke.clone(), PageId(5), 3072).unwrap();
        // `used_bytes` must be <= 4096 (at least 2 of the 3 1024-byte entries evicted: `ka` then `kb`).
        assert_eq!(pool.used_bytes(), 4096);
        assert_eq!(pool.len(), 2);
        assert_eq!(pool.last_evicted_digests(), &[da, db]);
        assert!(pool.peek(&kd).is_some());
        assert!(pool.peek(&ke).is_some());

        // 5. Binding invalidation clears unleased entries cleanly.
        assert_eq!(pool.invalidate_binding(test_digest("bind-1")).unwrap(), 2);
        assert!(pool.is_empty());
        assert_eq!(pool.used_bytes(), 0);
    }

    #[test]
    fn t_q36_kv_prefix_neg() {
        let mut pool = QuantPrefixCachePool::new(2, 2048).unwrap();
        let k_base = make_key("tenant-a", "bind-v1", "state-1", "fp8_e4m3_v1", &[7, 8, 9]);
        let _ = pool.insert(k_base.clone(), PageId(10), 1024).unwrap();

        // 1. Strict isolation: cross-tenant, cross-binding, cross-state, cross-protocol NEVER hit!
        let k_other_tenant = make_key("tenant-b", "bind-v1", "state-1", "fp8_e4m3_v1", &[7, 8, 9]);
        let k_other_binding = make_key("tenant-a", "bind-v2", "state-1", "fp8_e4m3_v1", &[7, 8, 9]);
        let k_other_state = make_key("tenant-a", "bind-v1", "state-2", "fp8_e4m3_v1", &[7, 8, 9]);
        let k_other_proto = make_key("tenant-a", "bind-v1", "state-1", "int8_sym_v1", &[7, 8, 9]);
        let k_other_tokens = make_key("tenant-a", "bind-v1", "state-1", "fp8_e4m3_v1", &[7, 8, 10]);

        assert!(pool.lookup(&k_other_tenant).is_none());
        assert!(pool.lookup(&k_other_binding).is_none());
        assert!(pool.lookup(&k_other_state).is_none());
        assert!(pool.lookup(&k_other_proto).is_none());
        assert!(pool.lookup(&k_other_tokens).is_none());
        assert!(pool.acquire_lease(&k_other_binding).unwrap().is_none());

        // 2. Active lease blocks overwrite, explicit eviction, invalidation, and capacity-driven eviction (exit 64)!
        let k_second = make_key("tenant-a", "bind-v1", "state-1", "fp8_e4m3_v1", &[11, 12]);
        let _ = pool.insert(k_second.clone(), PageId(11), 1024).unwrap();

        let lease1 = pool.acquire_lease(&k_base).unwrap().unwrap();
        let lease2 = pool.acquire_lease(&k_second).unwrap().unwrap();

        // Overwrite leased entry -> SnapshotLeaseConflict (exit 64)
        let err_overwrite = pool.insert(k_base.clone(), PageId(99), 1024).unwrap_err();
        assert_eq!(
            err_overwrite.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err_overwrite.cli_exit_code(), 64);

        // Insert 3rd entry when all 2 slots are leased -> SnapshotLeaseConflict (exit 64)
        let k_third = make_key("tenant-a", "bind-v1", "state-1", "fp8_e4m3_v1", &[13, 14]);
        let err_cap = pool.insert(k_third.clone(), PageId(12), 512).unwrap_err();
        assert_eq!(
            err_cap.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err_cap.cli_exit_code(), 64);
        assert_eq!(pool.len(), 2);

        // Explicit eviction and domain/binding invalidation refused while leased -> exit 64
        assert_eq!(
            pool.evict_entry(&k_base).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(
            pool.invalidate_domain("tenant-a").unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(
            pool.invalidate_binding(test_digest("bind-v1"))
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );

        // Release `lease2` only: byte-cap insert needing 1536 bytes still cannot fit alongside
        // leased 1024-byte `k_base` (1024 + 1536 > 2048) -> exit 64, AND unleased `k_second` MUST
        // NOT be evicted on atomic failure!
        pool.release_lease(lease2.clone()).unwrap();
        let err_bytes = pool.insert(k_third, PageId(12), 1536).unwrap_err();
        assert_eq!(
            err_bytes.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert!(pool.peek(&k_second).is_some());
        assert_eq!(pool.used_bytes(), 2048);

        // Double release rejected with SnapshotLeaseConflict (exit 64).
        assert_eq!(
            pool.release_lease(lease2).unwrap_err().quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        pool.release_lease(lease1).unwrap();

        // 3. Entry larger than pool max_bytes -> BudgetInfeasible (exit 61).
        let k_huge = make_key("tenant-a", "bind-v1", "state-1", "fp8_e4m3_v1", &[99]);
        let err_huge = pool.insert(k_huge, PageId(20), 4096).unwrap_err();
        assert_eq!(
            err_huge.quant_code(),
            Some(QuantErrorCode::BudgetInfeasible)
        );
        assert_eq!(err_huge.cli_exit_code(), 61);

        // 4. Invalid key dimensions fail closed.
        assert_eq!(
            QuantPrefixCacheKey::new(" ", test_digest("b"), test_digest("s"), "fp8", vec![1])
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        assert_eq!(
            QuantPrefixCacheKey::new("dom", test_digest("b"), test_digest("s"), "", vec![1])
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
        assert_eq!(
            QuantPrefixCacheKey::new("dom", test_digest("b"), test_digest("s"), "fp8", vec![])
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::BlockGeometry)
        );
    }
}
