//! `tensvode-kv-index` — Exact isolation-bound block lookup table and chunked token database
//! (always verifies full token sequence).

pub mod chunk_db;

pub use chunk_db::{
    ChunkChainKey, ChunkRecord, ChunkedTokenDatabase, ContentChunkFingerprint,
    LMCACHE_CHUNK_TOKENS, PrefixChunkHit, RagChunkHit, chunk_prefix_keys,
    compute_content_chunk_fingerprint,
};

use std::collections::HashMap;
use tensvode_core_types::{PageId, TokenId};
use tensvode_kv_core::CacheIsolationKey;
use tensvode_kv_simd::hash_key_and_tokens;

#[derive(Debug, Default)]
pub struct ExactPrefixIndex {
    buckets: HashMap<u64, Vec<(CacheIsolationKey, Vec<TokenId>, PageId)>>,
}

impl ExactPrefixIndex {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: CacheIsolationKey, prefix_tokens: Vec<TokenId>, page_id: PageId) {
        let h = hash_key_and_tokens(&key, &prefix_tokens);
        let bucket = self.buckets.entry(h).or_default();
        for entry in bucket.iter_mut() {
            if entry.0 == key && entry.1 == prefix_tokens {
                entry.2 = page_id;
                return;
            }
        }
        bucket.push((key, prefix_tokens, page_id));
    }

    #[must_use]
    pub fn lookup_exact(
        &self,
        key: &CacheIsolationKey,
        prefix_tokens: &[TokenId],
    ) -> Option<PageId> {
        let h = hash_key_and_tokens(key, prefix_tokens);
        let bucket = self.buckets.get(&h)?;
        bucket
            .iter()
            .find(|(k, toks, _)| k == key && toks.as_slice() == prefix_tokens)
            .map(|(_, _, pid)| *pid)
    }

    pub fn remove_page(&mut self, page_id: PageId) {
        for bucket in self.buckets.values_mut() {
            bucket.retain(|(_, _, pid)| *pid != page_id);
        }
    }
}
