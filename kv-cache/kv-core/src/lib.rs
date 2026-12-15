//! `tensvode-kv-core` — Composite `CacheIsolationKey`, `producer_ticket` page fence metadata,
//! `PrivateTainted` stop-string tainting, and paired `RecurrentCheckpoint` descriptors.

use tensvode_backend_event::SubmissionTicket;
use tensvode_core_types::{IsolationDomainId, PageId, TokenId};
use tensvode_model_ir::{ComposeCacheNamespace, sha256_hex};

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
}
