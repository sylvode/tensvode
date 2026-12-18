//! `tensvode-kv-core` — Composite `CacheIsolationKey`, `QuantPrefixCacheKey` / `QuantPrefixCachePool`,
//! `producer_ticket` page fence metadata, `PrivateTainted` stop-string tainting, and paired
//! `RecurrentCheckpoint` descriptors.

pub mod quant_prefix_key;
pub mod three_zone_kv;
pub use quant_prefix_key::{
    DEFAULT_QUANT_PREFIX_MAX_ENTRIES, KV_PREFIX_KEY_DOMAIN, QuantPrefixCacheEntry,
    QuantPrefixCacheKey, QuantPrefixCachePool, QuantPrefixLease,
};
pub use three_zone_kv::{
    KvZoneKind, THREE_ZONE_KV_BASELINE_1M, ThreeZoneKvCacheManager, ThreeZoneKvConfig,
    ZoneCRewriteReceipt,
};

use std::collections::BTreeMap;

use tensvode_backend_event::SubmissionTicket;
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, PageId, TokenId};
use tensvode_model_ir::{ComposeCacheNamespace, digest_hex_to_128, digest_hex_to_u64, sha256_hex};

/// Exact 4 KiB flash page size aligned with SSD I/O sectors and shared-KV cache slots.
pub const KV_FLASH_PAGE_BYTES: usize = 4096;

/// Number of tokens packed per sparse KV block.
pub const KV_SPARSE_BLOCK_TOKENS: usize = 16;

/// Stable key identifying a 16-token sparse KV block within a domain and history generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SparseBlockKey {
    pub domain: IsolationDomainId,
    pub history_id: u64,
    pub history_generation: u64,
    pub layer_idx: u16,
    pub block_idx: u32,
}

/// Pinning and I/O lifecycle state of a resident KV cache slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotPinState {
    EvictableLru,
    PinnedSinkOrLocal,
    InFlightRead,
    InFlightWriteback,
    WarmupLent,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CacheIsolationKey {
    pub isolation_domain: IsolationDomainId,
    pub weights_digest_128: [u8; 16],
    pub kv_layout_fingerprint: u64,
    pub tokenizer_digest_64: u64,
    pub rope_config_digest_64: u64,
    pub adapter_stack_digest_128: [u8; 16],
}

impl CacheIsolationKey {
    #[must_use]
    pub fn with_domain(&self, domain: IsolationDomainId) -> Self {
        let mut c = self.clone();
        c.isolation_domain = domain;
        c
    }

    /// Folds a [`ComposeCacheNamespace`] (`semantic_digest`, `plan_digest`, `overlay_sha256`,
    /// `loop_passes`, `tenant_domain_hash`) into this isolation key so composed plans, depths,
    /// overlays, and tenants can never collide in prefix/SSD caches (`C25`).
    #[must_use]
    pub fn with_compose_namespace(&self, ns: &ComposeCacheNamespace) -> Self {
        let mut buf = Vec::with_capacity(96);
        buf.extend_from_slice(&self.adapter_stack_digest_128);
        buf.extend_from_slice(&ns.semantic_digest_128);
        buf.extend_from_slice(&ns.plan_digest_128);
        buf.extend_from_slice(&ns.overlay_digest_128);
        buf.extend_from_slice(&ns.loop_passes.to_le_bytes());
        buf.extend_from_slice(&ns.tenant_domain_hash.to_le_bytes());
        let hex = sha256_hex(&buf);
        let bytes = hex.as_bytes();
        let mut folded = [0_u8; 16];
        for (i, slot) in folded.iter_mut().enumerate() {
            let hi = bytes.get(2 * i).copied().unwrap_or(b'0');
            let lo = bytes.get(2 * i + 1).copied().unwrap_or(b'0');
            *slot = hi.wrapping_mul(31).wrapping_add(lo);
        }
        let mut c = self.clone();
        c.adapter_stack_digest_128 = folded;
        c.kv_layout_fingerprint ^=
            u64::from(ns.loop_passes).rotate_left(17) ^ ns.tenant_domain_hash;
        c
    }

    /// Folds a full [`ComposeIsolationKey`] (`tenant`, `isolation_domain`, `snapshot_digest`,
    /// `plan_digest`, `depth_cfg`, `state_protocol`) into this cache key (`A3.06`).
    #[must_use]
    pub fn with_compose_isolation(&self, key: &ComposeIsolationKey) -> Self {
        let mut c = self.with_domain(key.isolation_domain);
        c = c.with_compose_namespace(&key.to_compose_namespace());
        c.kv_layout_fingerprint ^= hash_str_to_u64(&key.fingerprint_sha256());
        c
    }
}

/// Complete multi-tenant / depth / state-protocol KV prefix isolation key (`A3.06`).
///
/// Guarantees zero cross-tenant, cross-domain, cross-snapshot, cross-plan, cross-depth, or
/// cross-protocol KV block reuse in prefix and radix caches.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ComposeIsolationKey {
    pub tenant: String,
    pub isolation_domain: IsolationDomainId,
    pub snapshot_digest: String,
    pub plan_digest: String,
    pub depth_cfg: u16,
    pub state_protocol: String,
}

impl ComposeIsolationKey {
    /// Validates and constructs a [`ComposeIsolationKey`], rejecting empty identity fields or
    /// zero loop depth.
    pub fn new(
        tenant: impl Into<String>,
        isolation_domain: IsolationDomainId,
        snapshot_digest: impl Into<String>,
        plan_digest: impl Into<String>,
        depth_cfg: u16,
        state_protocol: impl Into<String>,
    ) -> CoreResult<Self> {
        let tenant = tenant.into();
        let snapshot_digest = snapshot_digest.into();
        let plan_digest = plan_digest.into();
        let state_protocol = state_protocol.into();
        if tenant.trim().is_empty()
            || snapshot_digest.trim().is_empty()
            || plan_digest.trim().is_empty()
            || state_protocol.trim().is_empty()
        {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::StateIncompatible,
                &plan_digest,
                None,
                Some("compose_isolation_key".to_string()),
                "non-empty tenant, snapshot_digest, plan_digest, and state_protocol",
                format!(
                    "tenant={tenant:?} snap={snapshot_digest:?} plan={plan_digest:?} proto={state_protocol:?}"
                ),
                "populate all ComposeIsolationKey fields before accessing KV prefix caches",
            )));
        }
        if depth_cfg == 0 {
            return Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::DepthUnsupported,
                &plan_digest,
                None,
                Some("depth_cfg".to_string()),
                ">= 1",
                "0",
                "depth_cfg must be positive",
            )));
        }
        Ok(Self {
            tenant,
            isolation_domain,
            snapshot_digest,
            plan_digest,
            depth_cfg,
            state_protocol,
        })
    }

    /// Computes length-prefixed canonical SHA-256 fingerprint across all 6 isolation dimensions.
    #[must_use]
    pub fn fingerprint_sha256(&self) -> String {
        let mut buf = Vec::with_capacity(192);
        let push_str = |dst: &mut Vec<u8>, s: &str| {
            dst.extend_from_slice(&(s.len() as u64).to_le_bytes());
            dst.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "tv-kv-isolation/v1");
        push_str(&mut buf, &self.tenant);
        buf.extend_from_slice(&self.isolation_domain.raw().to_le_bytes());
        push_str(&mut buf, &self.snapshot_digest);
        push_str(&mut buf, &self.plan_digest);
        buf.extend_from_slice(&self.depth_cfg.to_le_bytes());
        push_str(&mut buf, &self.state_protocol);
        sha256_hex(&buf)
    }

    /// Converts this key into a compact [`ComposeCacheNamespace`].
    #[must_use]
    pub fn to_compose_namespace(&self) -> ComposeCacheNamespace {
        let fp = self.fingerprint_sha256();
        let tenant_dom = format!(
            "{}|{}|{}",
            self.tenant,
            self.isolation_domain.raw(),
            self.state_protocol
        );
        ComposeCacheNamespace {
            semantic_digest_128: hash_str_to_128(&self.snapshot_digest),
            plan_digest_128: hash_str_to_128(&self.plan_digest),
            overlay_digest_128: hash_str_to_128(&fp),
            loop_passes: self.depth_cfg,
            tenant_domain_hash: hash_str_to_u64(&tenant_dom),
        }
    }
}

fn hash_str_to_128(s: &str) -> [u8; 16] {
    let hex = sha256_hex(s.as_bytes());
    digest_hex_to_128(&hex).unwrap_or([0_u8; 16])
}

fn hash_str_to_u64(s: &str) -> u64 {
    let hex = sha256_hex(s.as_bytes());
    digest_hex_to_u64(&hex).unwrap_or(0)
}

/// Stored KV prefix block bound strictly to a [`ComposeIsolationKey`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolatedKvBlockEntry {
    pub key: ComposeIsolationKey,
    pub page_id: PageId,
    pub prefix_len: usize,
    pub kv_digest: String,
}

/// Strict prefix KV lookup table guaranteeing zero cross-domain or cross-depth block reuse (`A3.06`).
#[derive(Clone, Debug, Default)]
pub struct IsolatedKvPrefixStore {
    entries: BTreeMap<(String, Vec<u32>), IsolatedKvBlockEntry>,
}

impl IsolatedKvPrefixStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes a prefix KV block strictly under `key`.
    pub fn insert_prefix_block(
        &mut self,
        key: &ComposeIsolationKey,
        prefix_tokens: &[TokenId],
        page_id: PageId,
        kv_digest: impl Into<String>,
    ) -> CoreResult<()> {
        if prefix_tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "prefix KV block requires at least 1 token",
            ));
        }
        let fp = key.fingerprint_sha256();
        let raw_tokens: Vec<u32> = prefix_tokens.iter().map(|t| t.0).collect();
        self.entries.insert(
            (fp, raw_tokens),
            IsolatedKvBlockEntry {
                key: key.clone(),
                page_id,
                prefix_len: prefix_tokens.len(),
                kv_digest: kv_digest.into(),
            },
        );
        Ok(())
    }

    /// Looks up a cached KV block ONLY if ALL 6 dimensions of `key` and exact `prefix_tokens` match.
    #[must_use]
    pub fn lookup_prefix(
        &self,
        key: &ComposeIsolationKey,
        prefix_tokens: &[TokenId],
    ) -> Option<&IsolatedKvBlockEntry> {
        let fp = key.fingerprint_sha256();
        let raw_tokens: Vec<u32> = prefix_tokens.iter().map(|t| t.0).collect();
        self.entries
            .get(&(fp, raw_tokens))
            .filter(|entry| &entry.key == key)
    }

    /// Invalidates all KV blocks matching `(tenant, isolation_domain)` and optional `depth_cfg`.
    pub fn invalidate_bucket(
        &mut self,
        tenant: &str,
        isolation_domain: IsolationDomainId,
        depth_cfg: Option<u16>,
    ) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, entry| {
            let same_scope = entry.key.tenant == tenant
                && entry.key.isolation_domain == isolation_domain
                && depth_cfg.is_none_or(|d| entry.key.depth_cfg == d);
            !same_scope
        });
        before - self.entries.len()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Explicit composite cache key pairing base KV identity with `tv-compose/v1` namespace.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComposeCacheKey {
    pub base: CacheIsolationKey,
    pub compose: ComposeCacheNamespace,
}

/// Marks whether a materialized page is eligible for shared publication (`kv-radix` / `kv-persist`)
/// or tainted by stop-string byte cropping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageShareEligibility {
    CleanShareable,
    PrivateTainted,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentCheckpoint {
    pub exact_prefix_len: usize,
    pub hidden_state: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct PublishedNodeRecord {
    pub page_id: PageId,
    pub domain: IsolationDomainId,
    pub tokens: Vec<TokenId>,
    pub exact_prefix_len: usize,
    pub is_partial_public_tail: bool,
    pub tail_zeroized_proven: bool,
    pub eligibility: PageShareEligibility,
    pub producer_ticket: Option<SubmissionTicket>,
    pub recurrent_snapshot: Option<RecurrentCheckpoint>,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn sparse_block_key_and_slot_pin_state_contracts() {
        assert_eq!(KV_FLASH_PAGE_BYTES, 4096);
        assert_eq!(KV_SPARSE_BLOCK_TOKENS, 16);

        let domain = IsolationDomainId::try_private(42).unwrap();
        let key_a = SparseBlockKey {
            domain,
            history_id: 7,
            history_generation: 3,
            layer_idx: 12,
            block_idx: 99,
        };
        let key_copy = key_a;
        assert_eq!(key_a, key_copy);

        let mut set = HashSet::new();
        set.insert(key_a);
        assert!(set.contains(&key_copy));

        let states = [
            SlotPinState::EvictableLru,
            SlotPinState::PinnedSinkOrLocal,
            SlotPinState::InFlightRead,
            SlotPinState::InFlightWriteback,
            SlotPinState::WarmupLent,
        ];
        assert_eq!(states.len(), 5);
        assert_ne!(states[0], states[1]);
    }

    #[test]
    fn t_a3_06_kv_isolation_forbids_cross_domain_and_cross_depth_reuse() {
        let dom_a = IsolationDomainId::try_private(10).unwrap();
        let dom_b = IsolationDomainId::try_private(20).unwrap();

        let key_d1 = ComposeIsolationKey::new(
            "tenant-a",
            dom_a,
            "snap-v1",
            "plan-v1",
            1,
            "full_kv+short_conv",
        )
        .unwrap();
        let key_d2 = ComposeIsolationKey::new(
            "tenant-a",
            dom_a,
            "snap-v1",
            "plan-v1",
            2,
            "full_kv+short_conv",
        )
        .unwrap();
        let key_other_domain = ComposeIsolationKey::new(
            "tenant-a",
            dom_b,
            "snap-v1",
            "plan-v1",
            1,
            "full_kv+short_conv",
        )
        .unwrap();
        let key_other_tenant = ComposeIsolationKey::new(
            "tenant-b",
            dom_a,
            "snap-v1",
            "plan-v1",
            1,
            "full_kv+short_conv",
        )
        .unwrap();
        let key_other_proto =
            ComposeIsolationKey::new("tenant-a", dom_a, "snap-v1", "plan-v1", 1, "swa_ring+gdn")
                .unwrap();

        // Zero depth and empty identity fields fail closed.
        assert_eq!(
            ComposeIsolationKey::new("tenant-a", dom_a, "snap", "plan", 0, "kv")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::DepthUnsupported)
        );
        assert_eq!(
            ComposeIsolationKey::new("", dom_a, "snap", "plan", 1, "kv")
                .unwrap_err()
                .compose_code(),
            Some(ComposeErrorCode::StateIncompatible)
        );

        let prefix = [TokenId(1), TokenId(42), TokenId(99)];
        let mut store = IsolatedKvPrefixStore::new();
        store
            .insert_prefix_block(&key_d1, &prefix, PageId(7), "kv-sha-d1")
            .unwrap();

        // Exact key hits cleanly.
        let hit = store.lookup_prefix(&key_d1, &prefix).unwrap();
        assert_eq!(hit.page_id, PageId(7));
        assert_eq!(hit.kv_digest, "kv-sha-d1");

        // Zero cross-depth, cross-domain, cross-tenant, or cross-protocol KV reuse!
        assert!(store.lookup_prefix(&key_d2, &prefix).is_none());
        assert!(store.lookup_prefix(&key_other_domain, &prefix).is_none());
        assert!(store.lookup_prefix(&key_other_tenant, &prefix).is_none());
        assert!(store.lookup_prefix(&key_other_proto, &prefix).is_none());

        // Folding into CacheIsolationKey yields strictly distinct keys.
        let base_cache = CacheIsolationKey {
            isolation_domain: dom_a,
            weights_digest_128: [1; 16],
            kv_layout_fingerprint: 7,
            tokenizer_digest_64: 11,
            rope_config_digest_64: 13,
            adapter_stack_digest_128: [2; 16],
        };
        assert_ne!(
            base_cache.with_compose_isolation(&key_d1),
            base_cache.with_compose_isolation(&key_d2)
        );
        assert_ne!(
            base_cache.with_compose_isolation(&key_d1),
            base_cache.with_compose_isolation(&key_other_domain)
        );

        // Invalidate depth 1 leaves depth 2 untouched.
        store
            .insert_prefix_block(&key_d2, &prefix, PageId(8), "kv-sha-d2")
            .unwrap();
        assert_eq!(store.invalidate_bucket("tenant-a", dom_a, Some(1)), 1);
        assert!(store.lookup_prefix(&key_d1, &prefix).is_none());
        assert_eq!(
            store.lookup_prefix(&key_d2, &prefix).unwrap().page_id,
            PageId(8)
        );
    }
}
