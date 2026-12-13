//! Chunked token database providing chained 256-token SHA-256 prefix hashing and
//! domain-isolated non-prefix RAG content chunk fingerprinting.

use std::collections::HashMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_kv_core::CacheIsolationKey;

/// Standard shared chunk granularity: 256 tokens (= 16 x 16-token 4 KiB sparse pages).
pub const LMCACHE_CHUNK_TOKENS: usize = 256;

const PREFIX_CHAIN_DOMAIN_TAG: &[u8] = b"tv-chunk-prefix-v1";
const CONTENT_CHUNK_DOMAIN_TAG: &[u8] = b"tv-chunk-content-v1";

/// Chained SHA-256 prefix key for a single complete chunk bound to an isolation domain
/// and model semantic identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChunkChainKey {
    pub domain: IsolationDomainId,
    pub semantic_prefix_sha256: [u8; 32],
    pub chunk_index: u32,
}

/// Position-independent content fingerprint bound strictly to an isolation domain
/// and model semantic identity for non-prefix RAG chunk matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ContentChunkFingerprint {
    pub domain: IsolationDomainId,
    pub content_sha256: [u8; 32],
    pub token_len: usize,
}

/// Stored chunk payload recording the exact token sequence (for collision-free verification)
/// and the backing slab slot identifiers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkRecord {
    pub tokens: Vec<TokenId>,
    pub slab_slot_ids: Vec<u64>,
}

/// Verified contiguous prefix chunk hit returned by [`ChunkedTokenDatabase::lookup_prefix_chunks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefixChunkHit {
    pub key: ChunkChainKey,
    pub chunk_index: u32,
    pub token_offset: usize,
    pub token_len: usize,
    pub slab_slot_ids: Vec<u64>,
}

/// Verified non-prefix RAG chunk hit returned by
/// [`ChunkedTokenDatabase::lookup_non_prefix_rag_chunks`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RagChunkHit {
    pub fingerprint: ContentChunkFingerprint,
    pub document_index: usize,
    pub token_len: usize,
    pub slab_slot_ids: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StoredChunkEntry {
    isolation_key: CacheIsolationKey,
    record: ChunkRecord,
}

/// Computes chained SHA-256 prefix keys for all complete `chunk_size` chunks strictly
/// within `0..prompt_tokens.len().saturating_sub(1)`.
///
/// Enforces the Frontier Invariant: `prompt_tokens[L - 1]` is never consumed into a cached chunk.
#[must_use]
pub fn chunk_prefix_keys(
    key: &CacheIsolationKey,
    prompt_tokens: &[TokenId],
    chunk_size: usize,
) -> Vec<ChunkChainKey> {
    if chunk_size == 0 || prompt_tokens.len() <= 1 {
        return Vec::new();
    }
    let usable_len = prompt_tokens.len().saturating_sub(1);
    let num_chunks = usable_len / chunk_size;
    compute_chained_keys_for_count(key, prompt_tokens, chunk_size, num_chunks)
}

/// Computes a position-independent [`ContentChunkFingerprint`] strictly bound to
/// `key.isolation_domain` and the full semantic model digest in `key`.
#[must_use]
pub fn compute_content_chunk_fingerprint(
    key: &CacheIsolationKey,
    chunk_tokens: &[TokenId],
) -> ContentChunkFingerprint {
    let mut hasher = Sha256::new();
    hasher.update(CONTENT_CHUNK_DOMAIN_TAG);
    hasher.update(&key.isolation_domain.raw().to_le_bytes());
    update_semantic_isolation_bytes(&mut hasher, key);
    hasher.update(&(chunk_tokens.len() as u64).to_le_bytes());
    for token in chunk_tokens {
        hasher.update(&token.0.to_le_bytes());
    }
    ContentChunkFingerprint {
        domain: key.isolation_domain,
        content_sha256: hasher.finalize(),
        token_len: chunk_tokens.len(),
    }
}

/// Database indexing both exact prefix-chained token chunks and domain-isolated
/// non-prefix RAG content chunks with full token-by-token collision verification.
#[derive(Clone, Debug)]
pub struct ChunkedTokenDatabase {
    chunk_size: usize,
    prefix_chunks: HashMap<ChunkChainKey, Vec<StoredChunkEntry>>,
    content_chunks: HashMap<ContentChunkFingerprint, Vec<StoredChunkEntry>>,
}

impl Default for ChunkedTokenDatabase {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkedTokenDatabase {
    /// Creates a new database using [`LMCACHE_CHUNK_TOKENS`] (256 tokens per chunk).
    #[must_use]
    pub fn new() -> Self {
        Self {
            chunk_size: LMCACHE_CHUNK_TOKENS,
            prefix_chunks: HashMap::new(),
            content_chunks: HashMap::new(),
        }
    }

    /// Creates a new database with a custom non-zero chunk size.
    pub fn with_chunk_size(chunk_size: usize) -> CoreResult<Self> {
        if chunk_size == 0 {
            return Err(CoreError::Config("chunk_size must be greater than zero"));
        }
        Ok(Self {
            chunk_size,
            prefix_chunks: HashMap::new(),
            content_chunks: HashMap::new(),
        })
    }

    /// Returns the configured chunk size in tokens.
    #[must_use]
    pub const fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Returns the number of stored prefix chunk records across all domains.
    #[must_use]
    pub fn prefix_chunk_count(&self) -> usize {
        self.prefix_chunks.values().map(Vec::len).sum()
    }

    /// Returns the number of stored content chunk records across all domains.
    #[must_use]
    pub fn content_chunk_count(&self) -> usize {
        self.content_chunks.values().map(Vec::len).sum()
    }

    /// Inserts all complete `self.chunk_size` prefix chunks from `tokens` into both the
    /// prefix-chain table and the domain-isolated content-fingerprint table.
    ///
    /// `slab_slots` must be either empty or evenly divisible by the number of complete chunks
    /// (for example, 1 slot per chunk or 16 sparse 4 KiB slots per 256-token chunk).
    /// Returns the number of complete chunks indexed.
    pub fn insert_prefix_chunks(
        &mut self,
        isolation_key: &CacheIsolationKey,
        tokens: &[TokenId],
        slab_slots: &[u64],
    ) -> CoreResult<usize> {
        let num_chunks = tokens.len() / self.chunk_size;
        if num_chunks == 0 {
            return Ok(0);
        }
        if !slab_slots.is_empty() && slab_slots.len() % num_chunks != 0 {
            return Err(CoreError::InvalidLayout(
                "slab_slots length must be a multiple of complete chunk count",
            ));
        }
        let slots_per_chunk = slab_slots.len() / num_chunks;
        let keys =
            compute_chained_keys_for_count(isolation_key, tokens, self.chunk_size, num_chunks);

        for (idx, chain_key) in keys.into_iter().enumerate() {
            let tok_start = idx * self.chunk_size;
            let tok_end = tok_start + self.chunk_size;
            let chunk_tokens = &tokens[tok_start..tok_end];

            let slot_start = idx * slots_per_chunk;
            let slot_end = slot_start + slots_per_chunk;
            let chunk_slots = slab_slots[slot_start..slot_end].to_vec();

            let record = ChunkRecord {
                tokens: chunk_tokens.to_vec(),
                slab_slot_ids: chunk_slots,
            };

            upsert_entry(
                self.prefix_chunks.entry(chain_key).or_default(),
                isolation_key,
                record.clone(),
            );

            let fingerprint = compute_content_chunk_fingerprint(isolation_key, chunk_tokens);
            upsert_entry(
                self.content_chunks.entry(fingerprint).or_default(),
                isolation_key,
                record,
            );
        }

        Ok(num_chunks)
    }

    /// Inserts a standalone domain-isolated content chunk for non-prefix RAG matching.
    pub fn insert_content_chunk(
        &mut self,
        isolation_key: &CacheIsolationKey,
        chunk_tokens: &[TokenId],
        slab_slots: &[u64],
    ) -> CoreResult<ContentChunkFingerprint> {
        if chunk_tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "content chunk tokens must not be empty",
            ));
        }
        let fingerprint = compute_content_chunk_fingerprint(isolation_key, chunk_tokens);
        let record = ChunkRecord {
            tokens: chunk_tokens.to_vec(),
            slab_slot_ids: slab_slots.to_vec(),
        };
        upsert_entry(
            self.content_chunks.entry(fingerprint).or_default(),
            isolation_key,
            record,
        );
        Ok(fingerprint)
    }

    /// Looks up the longest contiguous sequence of cached prefix chunks for `prompt_tokens`.
    ///
    /// Strictly enforces the Frontier Invariant (`matched_tokens <= prompt_tokens.len() - 1`)
    /// and verifies exact isolation key and token-by-token equality on every hit.
    #[must_use]
    pub fn lookup_prefix_chunks(
        &self,
        isolation_key: &CacheIsolationKey,
        prompt_tokens: &[TokenId],
    ) -> Vec<PrefixChunkHit> {
        let keys = chunk_prefix_keys(isolation_key, prompt_tokens, self.chunk_size);
        let mut hits = Vec::with_capacity(keys.len());

        for (idx, chain_key) in keys.into_iter().enumerate() {
            let offset = idx * self.chunk_size;
            let expected_tokens = &prompt_tokens[offset..offset + self.chunk_size];

            let matched = self
                .prefix_chunks
                .get(&chain_key)
                .and_then(|bucket| find_exact_entry(bucket, isolation_key, expected_tokens));

            match matched {
                Some(entry) => hits.push(PrefixChunkHit {
                    key: chain_key,
                    chunk_index: chain_key.chunk_index,
                    token_offset: offset,
                    token_len: self.chunk_size,
                    slab_slot_ids: entry.record.slab_slot_ids.clone(),
                }),
                None => break,
            }
        }

        hits
    }

    /// Looks up domain-isolated non-prefix RAG content chunks for reordered documents.
    ///
    /// Rejects requests on hybrid recurrent models (`has_recurrent_layers == true`) because
    /// recurrent hidden states cannot be spliced across reordered non-prefix segments.
    pub fn lookup_non_prefix_rag_chunks(
        &self,
        isolation_key: &CacheIsolationKey,
        document_chunks: &[&[TokenId]],
        has_recurrent_layers: bool,
    ) -> CoreResult<Vec<Option<RagChunkHit>>> {
        if has_recurrent_layers {
            return Err(CoreError::Unsupported(
                "non-prefix RAG chunk reuse is forbidden on hybrid recurrent models",
            ));
        }

        let mut results = Vec::with_capacity(document_chunks.len());
        for (doc_idx, &doc_tokens) in document_chunks.iter().enumerate() {
            if doc_tokens.is_empty() {
                results.push(None);
                continue;
            }
            let fingerprint = compute_content_chunk_fingerprint(isolation_key, doc_tokens);
            let matched = self
                .content_chunks
                .get(&fingerprint)
                .and_then(|bucket| find_exact_entry(bucket, isolation_key, doc_tokens));

            let hit = matched.map(|entry| RagChunkHit {
                fingerprint,
                document_index: doc_idx,
                token_len: doc_tokens.len(),
                slab_slot_ids: entry.record.slab_slot_ids.clone(),
            });
            results.push(hit);
        }

        Ok(results)
    }
}

fn upsert_entry(
    bucket: &mut Vec<StoredChunkEntry>,
    isolation_key: &CacheIsolationKey,
    record: ChunkRecord,
) {
    for entry in bucket.iter_mut() {
        if entry.isolation_key == *isolation_key && entry.record.tokens == record.tokens {
            entry.record.slab_slot_ids = record.slab_slot_ids;
            return;
        }
    }
    bucket.push(StoredChunkEntry {
        isolation_key: isolation_key.clone(),
        record,
    });
}

fn find_exact_entry<'a>(
    bucket: &'a [StoredChunkEntry],
    isolation_key: &CacheIsolationKey,
    expected_tokens: &[TokenId],
) -> Option<&'a StoredChunkEntry> {
    bucket.iter().find(|entry| {
        entry.isolation_key == *isolation_key && entry.record.tokens.as_slice() == expected_tokens
    })
}

fn compute_chained_keys_for_count(
    key: &CacheIsolationKey,
    tokens: &[TokenId],
    chunk_size: usize,
    num_chunks: usize,
) -> Vec<ChunkChainKey> {
    if num_chunks == 0 || chunk_size == 0 {
        return Vec::new();
    }
    let mut keys = Vec::with_capacity(num_chunks);
    let mut chain_hash = initial_prefix_chain_hash(key);

    for idx in 0..num_chunks {
        let Ok(chunk_index) = u32::try_from(idx) else {
            break;
        };
        let start = idx * chunk_size;
        let end = start + chunk_size;
        chain_hash = next_prefix_chain_hash(&chain_hash, &tokens[start..end]);
        keys.push(ChunkChainKey {
            domain: key.isolation_domain,
            semantic_prefix_sha256: chain_hash,
            chunk_index,
        });
    }
    keys
}

fn update_semantic_isolation_bytes(hasher: &mut Sha256, key: &CacheIsolationKey) {
    hasher.update(&key.weights_digest_128);
    hasher.update(&key.kv_layout_fingerprint.to_le_bytes());
    hasher.update(&key.tokenizer_digest_64.to_le_bytes());
    hasher.update(&key.rope_config_digest_64.to_le_bytes());
    hasher.update(&key.adapter_stack_digest_128);
}

fn initial_prefix_chain_hash(key: &CacheIsolationKey) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(PREFIX_CHAIN_DOMAIN_TAG);
    hasher.update(&key.isolation_domain.raw().to_le_bytes());
    update_semantic_isolation_bytes(&mut hasher, key);
    hasher.finalize()
}

fn next_prefix_chain_hash(prev: &[u8; 32], chunk_tokens: &[TokenId]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(prev);
    for token in chunk_tokens {
        hasher.update(&token.0.to_le_bytes());
    }
    hasher.finalize()
}

// ---------------------------------------------------------------------------
// Compact pure-Rust RFC 6234 / FIPS 180-4 SHA-256 implementation (zero unsafe)
// ---------------------------------------------------------------------------

const SHA256_INIT: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: SHA256_INIT,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bits: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self
            .total_bits
            .wrapping_add((data.len() as u64).wrapping_mul(8));

        if self.buffer_len > 0 {
            let space = 64 - self.buffer_len;
            let take = data.len().min(space);
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];

            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }

        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;

        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..64].fill(0);
            let block = self.buffer;
            self.compress(&block);
            self.buffer_len = 0;
        }

        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            let bytes = word.to_be_bytes();
            let base = i * 4;
            out[base] = bytes[0];
            out[base + 1] = bytes[1];
            out[base + 2] = bytes[2];
            out[base + 3] = bytes[3];
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let base = i * 4;
            *slot = u32::from_be_bytes([
                block[base],
                block[base + 1],
                block[base + 2],
                block[base + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = self.state[0];
        let mut b = self.state[1];
        let mut c = self.state[2];
        let mut d = self.state[3];
        let mut e = self.state[4];
        let mut f = self.state[5];
        let mut g = self.state[6];
        let mut h = self.state[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn make_key(tenant_id: u64) -> CacheIsolationKey {
        let domain = if tenant_id == 0 {
            IsolationDomainId::authorized_public()
        } else {
            IsolationDomainId::try_private(tenant_id).unwrap()
        };
        CacheIsolationKey {
            isolation_domain: domain,
            weights_digest_128: [0x11; 16],
            kv_layout_fingerprint: 0xDEAD_BEEF_CAFE_BABE,
            tokenizer_digest_64: 0x1234_5678_9ABC_DEF0,
            rope_config_digest_64: 0x0FED_CBA9_8765_4321,
            adapter_stack_digest_128: [0x22; 16],
        }
    }

    fn make_tokens(start: u32, count: usize) -> Vec<TokenId> {
        (0..count)
            .map(|i| TokenId(start.wrapping_add(i as u32)))
            .collect()
    }

    fn hex_digest(bytes: [u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        let empty = Sha256::new().finalize();
        assert_eq!(
            hex_digest(empty),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            hex_digest(h_abc.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h_two_block = Sha256::new();
        h_two_block.update(b"abcdbcdecdefdefgefghfghighijhijk");
        h_two_block.update(b"ijkljklmklmnlmnomnopnopq");
        assert_eq!(
            hex_digest(h_two_block.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn chained_prefix_lookup_obeys_frontier_invariant_on_exact_multiples() {
        let mut db = ChunkedTokenDatabase::new();
        let key = make_key(101);

        // Insert 512 tokens (2 complete 256-token chunks) with 2 slab slots (1 per chunk).
        let stored_tokens = make_tokens(1000, 2 * LMCACHE_CHUNK_TOKENS);
        let inserted = db
            .insert_prefix_chunks(&key, &stored_tokens, &[10, 20])
            .unwrap();
        assert_eq!(inserted, 2);

        // Prompt of exact length 512: Frontier Invariant forbids consuming prompt[511],
        // so at most 1 chunk (256 tokens) may be hit.
        let hits_512 = db.lookup_prefix_chunks(&key, &stored_tokens);
        assert_eq!(hits_512.len(), 1);
        assert_eq!(hits_512[0].chunk_index, 0);
        assert_eq!(hits_512[0].token_offset, 0);
        assert_eq!(hits_512[0].token_len, LMCACHE_CHUNK_TOKENS);
        assert_eq!(hits_512[0].slab_slot_ids, vec![10]);

        // Prompt of exact length 256: Frontier Invariant forbids consuming prompt[255],
        // so 0 chunks may be hit.
        let hits_256 = db.lookup_prefix_chunks(&key, &stored_tokens[..LMCACHE_CHUNK_TOKENS]);
        assert!(hits_256.is_empty());

        // Prompt of length 513 (512 cached tokens + 1 frontier token):
        // Both chunks (0..256 and 256..512) hit, leaving token 512 as frontier.
        let mut prompt_513 = stored_tokens;
        prompt_513.push(TokenId(999_999));
        let hits_513 = db.lookup_prefix_chunks(&key, &prompt_513);
        assert_eq!(hits_513.len(), 2);
        assert_eq!(hits_513[0].chunk_index, 0);
        assert_eq!(hits_513[0].token_offset, 0);
        assert_eq!(hits_513[0].slab_slot_ids, vec![10]);
        assert_eq!(hits_513[1].chunk_index, 1);
        assert_eq!(hits_513[1].token_offset, LMCACHE_CHUNK_TOKENS);
        assert_eq!(hits_513[1].slab_slot_ids, vec![20]);
    }

    #[test]
    fn cross_tenant_isolation_blocks_prefix_and_rag_hits() {
        let mut db = ChunkedTokenDatabase::new();
        let tenant_a = make_key(1);
        let tenant_b = make_key(2);

        let doc_a = make_tokens(100, LMCACHE_CHUNK_TOKENS);
        let doc_b = make_tokens(500, LMCACHE_CHUNK_TOKENS);

        let mut combined = Vec::with_capacity(2 * LMCACHE_CHUNK_TOKENS);
        combined.extend_from_slice(&doc_a);
        combined.extend_from_slice(&doc_b);

        db.insert_prefix_chunks(&tenant_a, &combined, &[101, 102])
            .unwrap();

        let mut prompt = combined.clone();
        prompt.push(TokenId(42));

        // Tenant A hits both prefix chunks and both RAG chunks.
        assert_eq!(db.lookup_prefix_chunks(&tenant_a, &prompt).len(), 2);
        let rag_a = db
            .lookup_non_prefix_rag_chunks(&tenant_a, &[&doc_a, &doc_b], false)
            .unwrap();
        assert!(rag_a[0].is_some());
        assert!(rag_a[1].is_some());

        // Tenant B gets zero prefix hits and zero RAG hits on identical tokens.
        assert!(db.lookup_prefix_chunks(&tenant_b, &prompt).is_empty());
        let rag_b = db
            .lookup_non_prefix_rag_chunks(&tenant_b, &[&doc_a, &doc_b], false)
            .unwrap();
        assert!(rag_b[0].is_none());
        assert!(rag_b[1].is_none());
    }

    #[test]
    fn non_prefix_rag_hits_reordered_documents_on_pure_transformer_and_rejects_hybrid() {
        let mut db = ChunkedTokenDatabase::new();
        let key = make_key(77);

        let doc_1 = make_tokens(1_000, LMCACHE_CHUNK_TOKENS);
        let doc_2 = make_tokens(2_000, LMCACHE_CHUNK_TOKENS);
        let doc_unseen = make_tokens(3_000, LMCACHE_CHUNK_TOKENS);

        let mut original_order = Vec::with_capacity(2 * LMCACHE_CHUNK_TOKENS);
        original_order.extend_from_slice(&doc_1);
        original_order.extend_from_slice(&doc_2);

        // Insert 16 slab slots per 256-token chunk (32 slots total).
        let slots: Vec<u64> = (1000..1032).collect();
        db.insert_prefix_chunks(&key, &original_order, &slots)
            .unwrap();

        // Reordered prompt [doc_2, doc_1, frontier] misses prefix lookup because chunk 0 differs.
        let mut reordered_prompt = Vec::with_capacity(2 * LMCACHE_CHUNK_TOKENS + 1);
        reordered_prompt.extend_from_slice(&doc_2);
        reordered_prompt.extend_from_slice(&doc_1);
        reordered_prompt.push(TokenId(7));
        assert!(db.lookup_prefix_chunks(&key, &reordered_prompt).is_empty());

        // Pure Transformer (has_recurrent_layers = false) hits reordered RAG chunks.
        let rag_hits = db
            .lookup_non_prefix_rag_chunks(&key, &[&doc_2, &doc_unseen, &doc_1], false)
            .unwrap();
        assert_eq!(rag_hits.len(), 3);

        let hit_doc2 = rag_hits[0].as_ref().unwrap();
        assert_eq!(hit_doc2.document_index, 0);
        assert_eq!(hit_doc2.token_len, LMCACHE_CHUNK_TOKENS);
        assert_eq!(hit_doc2.slab_slot_ids, (1016..1032).collect::<Vec<u64>>());

        assert!(rag_hits[1].is_none());

        let hit_doc1 = rag_hits[2].as_ref().unwrap();
        assert_eq!(hit_doc1.document_index, 2);
        assert_eq!(hit_doc1.token_len, LMCACHE_CHUNK_TOKENS);
        assert_eq!(hit_doc1.slab_slot_ids, (1000..1016).collect::<Vec<u64>>());

        // Hybrid recurrent model (has_recurrent_layers = true) must hard-reject non-prefix RAG reuse.
        let err = db
            .lookup_non_prefix_rag_chunks(&key, &[&doc_2, &doc_1], true)
            .unwrap_err();
        assert_eq!(
            err,
            CoreError::Unsupported(
                "non-prefix RAG chunk reuse is forbidden on hybrid recurrent models"
            )
        );
    }

    #[test]
    fn semantic_key_mismatch_prevents_false_hits() {
        let mut db = ChunkedTokenDatabase::new();
        let key_v1 = make_key(9);
        let mut key_v2 = key_v1.clone();
        key_v2.rope_config_digest_64 ^= 1;

        let chunk = make_tokens(50, LMCACHE_CHUNK_TOKENS);
        db.insert_prefix_chunks(&key_v1, &chunk, &[55]).unwrap();

        let mut prompt = chunk.clone();
        prompt.push(TokenId(999));

        assert_eq!(db.lookup_prefix_chunks(&key_v1, &prompt).len(), 1);
        assert!(db.lookup_prefix_chunks(&key_v2, &prompt).is_empty());

        let rag_v2 = db
            .lookup_non_prefix_rag_chunks(&key_v2, &[&chunk], false)
            .unwrap();
        assert!(rag_v2[0].is_none());
    }
}
