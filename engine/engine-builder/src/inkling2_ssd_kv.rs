//! Lease-aware NVMe SSD KV paging, eviction, and bit-exact snapshot persistence for
//! [`crate::inkling2_fused_tvqpack::Inkling2FusedRuntime`] (`TVQPACK`).
//!
//! Honors `--kv-cache-dir` / `--kv-cache-max-mib` via [`crate::qwen4_ssd_kv_bridge::SsdKvRuntimeOverride`]
//! (and `TV_QWEN4_SSD_CACHE_DIR` / `TV_QWEN4_SSD_CACHE_MAX_MIB`), persists exact per-effective-layer
//! GQA/SWA KV caches + causal short-convolution histories (`k/v/attn_post/ffn_post`), protects
//! actively leased subtrees from eviction via RAII guards, and verifies integrity on every restore.

use std::path::Path;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_engine_core::realtime::CancellationToken;

use crate::inkling2_fused_decode::{
    CausalShortConvBuf, Inkling2CausalDecodeSession, Inkling2CausalKvConvSlot,
    Inkling2CausalStepOutput, next_causal_session_uid,
};
use crate::inkling2_fused_tvqpack::FusedCacheEpochKey;
use crate::inkling2_native_bridge::Inkling2WorkingWeights;
use crate::qwen4_ssd_kv_bridge::{Qwen4SsdKvBridge, SsdKvBridgeConfig, SsdKvBridgeStats};

const SNAPSHOT_MAGIC: &[u8; 8] = b"TVI2KV01";
const SNAPSHOT_VERSION: u32 = 1;

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32_slice(buf: &mut Vec<u8>, vals: &[f32]) {
    write_u32(buf, vals.len() as u32);
    for &v in vals {
        buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }
}

fn write_conv(buf: &mut Vec<u8>, conv: &CausalShortConvBuf) {
    write_u32(buf, conv.channels as u32);
    write_u32(buf, conv.hist_len as u32);
    write_f32_slice(buf, &conv.buf);
}

struct SnapshotCursor<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> SnapshotCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, off: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> CoreResult<&'a [u8]> {
        let end = self
            .off
            .checked_add(n)
            .ok_or(CoreError::ArtifactVerify("Inkling2 SSD KV cursor overflow"))?;
        if end > self.data.len() {
            return Err(CoreError::ArtifactVerify(
                "truncated Inkling2 SSD KV snapshot",
            ));
        }
        let slice = &self.data[self.off..end];
        self.off = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> CoreResult<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> CoreResult<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> CoreResult<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32_vec(&mut self, expected_len: Option<usize>) -> CoreResult<Vec<f32>> {
        let len = self.read_u32()? as usize;
        if let Some(exp) = expected_len
            && len != exp
        {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 SSD KV snapshot vector length mismatch",
            ));
        }
        let byte_len = len
            .checked_mul(4)
            .ok_or(CoreError::ArtifactVerify("Inkling2 SSD KV size overflow"))?;
        let raw = self.read_bytes(byte_len)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_bits(u32::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
        }
        Ok(out)
    }

    fn read_f32_into(&mut self, dst: &mut Vec<f32>, expected_len: usize) -> CoreResult<()> {
        let len = self.read_u32()? as usize;
        if len != expected_len {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 SSD KV snapshot vector length mismatch",
            ));
        }
        let byte_len = len
            .checked_mul(4)
            .ok_or(CoreError::ArtifactVerify("Inkling2 SSD KV size overflow"))?;
        let raw = self.read_bytes(byte_len)?;
        for chunk in raw.chunks_exact(4) {
            dst.push(f32::from_bits(u32::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
        }
        Ok(())
    }

    fn read_conv(
        &mut self,
        expected_channels: usize,
        expected_hist_len: usize,
    ) -> CoreResult<CausalShortConvBuf> {
        let channels = self.read_u32()? as usize;
        let hist_len = self.read_u32()? as usize;
        if channels != expected_channels || hist_len != expected_hist_len {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 SSD KV short-conv dimensions mismatch",
            ));
        }
        let buf = self.read_f32_vec(Some(channels.saturating_mul(hist_len)))?;
        Ok(CausalShortConvBuf {
            channels,
            hist_len,
            buf,
        })
    }
}

/// Encodes an [`Inkling2CausalDecodeSession`] into a deterministic bit-exact binary snapshot.
pub fn encode_causal_session_snapshot(
    session: &Inkling2CausalDecodeSession,
) -> CoreResult<Vec<u8>> {
    let mut out = Vec::with_capacity(4096);
    out.extend_from_slice(SNAPSHOT_MAGIC);
    write_u32(&mut out, SNAPSHOT_VERSION);
    write_u64(&mut out, session.pos as u64);
    write_u32(&mut out, session.slots.len() as u32);

    for slot in &session.slots {
        let n_tok = slot.pos_cache.len();
        let expected_elems = n_tok * slot.kv_dim;
        if slot.k_flat.len() != expected_elems || slot.v_flat.len() != expected_elems {
            return Err(CoreError::InvalidLayout(
                "Inkling2 causal KV slot flat buffers have mismatched lengths",
            ));
        }
        out.push(u8::from(slot.is_swa));
        write_u64(&mut out, slot.window_size as u64);
        write_u32(&mut out, n_tok as u32);
        for i in 0..n_tok {
            let off = i * slot.kv_dim;
            write_u64(&mut out, slot.pos_cache[i] as u64);
            write_f32_slice(&mut out, &slot.k_flat[off..off + slot.kv_dim]);
            write_f32_slice(&mut out, &slot.v_flat[off..off + slot.kv_dim]);
        }
        write_conv(&mut out, &slot.k_conv);
        write_conv(&mut out, &slot.v_conv);
        write_conv(&mut out, &slot.attn_post_conv);
        write_conv(&mut out, &slot.ffn_post_conv);
    }
    Ok(out)
}

/// Decodes and validates an [`Inkling2CausalDecodeSession`] snapshot against `weights` and
/// `context_limit` (failing closed on any shape, version, or trailing-byte mismatch).
pub fn decode_causal_session_snapshot(
    raw: &[u8],
    weights: &Inkling2WorkingWeights,
    context_limit: usize,
) -> CoreResult<Inkling2CausalDecodeSession> {
    let mut c = SnapshotCursor::new(raw);
    if c.read_bytes(8)? != SNAPSHOT_MAGIC {
        return Err(CoreError::ArtifactVerify("invalid Inkling2 SSD KV magic"));
    }
    if c.read_u32()? != SNAPSHOT_VERSION {
        return Err(CoreError::ArtifactVerify(
            "unsupported Inkling2 SSD KV snapshot version",
        ));
    }
    let pos = usize::try_from(c.read_u64()?)
        .map_err(|_| CoreError::ArtifactVerify("Inkling2 SSD KV pos overflow"))?;
    let n_slots = c.read_u32()? as usize;

    let template = Inkling2CausalDecodeSession::new_with_limit(weights, context_limit);
    if n_slots != template.slots.len() || pos > context_limit {
        return Err(CoreError::ArtifactVerify(
            "Inkling2 SSD KV snapshot topology or pos mismatch",
        ));
    }
    let kv_dim = weights.spec.kv_dim();
    let hidden = weights.spec.hidden_size;
    let hist_len = weights.spec.sconv_kernel_size.max(1).saturating_sub(1);

    let mut slots = Vec::with_capacity(n_slots);
    for expected in &template.slots {
        let is_swa = c.read_u8()? != 0;
        let _saved_win = c.read_u64()?;
        if is_swa != expected.is_swa {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 SSD KV slot SWA flag mismatch",
            ));
        }
        let cached_len = c.read_u32()? as usize;
        if cached_len > pos || (is_swa && cached_len > expected.window_size) {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 SSD KV slot cached_len exceeds window or pos",
            ));
        }
        let mut k_flat = Vec::with_capacity(cached_len * kv_dim);
        let mut v_flat = Vec::with_capacity(cached_len * kv_dim);
        let mut pos_cache = Vec::with_capacity(cached_len);
        for _ in 0..cached_len {
            let p = usize::try_from(c.read_u64()?)
                .map_err(|_| CoreError::ArtifactVerify("Inkling2 SSD KV pos_cache overflow"))?;
            pos_cache.push(p);
            c.read_f32_into(&mut k_flat, kv_dim)?;
            c.read_f32_into(&mut v_flat, kv_dim)?;
        }
        let k_conv = c.read_conv(kv_dim, hist_len)?;
        let v_conv = c.read_conv(kv_dim, hist_len)?;
        let attn_post_conv = c.read_conv(hidden, hist_len)?;
        let ffn_post_conv = c.read_conv(hidden, hist_len)?;
        slots.push(Inkling2CausalKvConvSlot {
            is_swa,
            window_size: expected.window_size,
            kv_dim,
            k_flat,
            v_flat,
            pos_cache,
            k_conv,
            v_conv,
            attn_post_conv,
            ffn_post_conv,
        });
    }
    if c.off != raw.len() {
        return Err(CoreError::ArtifactVerify(
            "unexpected trailing bytes in Inkling2 SSD KV snapshot",
        ));
    }
    Ok(Inkling2CausalDecodeSession {
        uid: next_causal_session_uid(),
        slots,
        pos,
        context_limit: context_limit.max(1),
    })
}

/// RAII lease guard keeping an active SSD KV prefix subtree pinned until the owning request ends.
pub struct Inkling2SsdKvLeaseGuard {
    bridge: Arc<Mutex<Qwen4SsdKvBridge>>,
    lease_id: u64,
}

impl Drop for Inkling2SsdKvLeaseGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.bridge.lock() {
            let _ = guard.release_prefix_lease(self.lease_id);
        }
    }
}

/// Thread-safe SSD KV warm-tier cache for [`crate::inkling2_fused_tvqpack::Inkling2FusedRuntime`].
pub struct Inkling2SsdKvCache {
    bridge: Arc<Mutex<Qwen4SsdKvBridge>>,
}

impl Inkling2SsdKvCache {
    /// Opens an SSD KV cache when `--kv-cache-dir` (`SsdKvRuntimeOverride`) or
    /// `TV_QWEN4_SSD_CACHE_DIR` is configured (defaulting to a 4096 MiB sparse slab budget
    /// when no explicit `--kv-cache-max-mib` cap is specified so full 9K-32K 48-slot causal
    /// prefix snapshots fit out of the box).
    #[must_use]
    pub fn open_from_env(model_fingerprint: &str) -> Option<Self> {
        Qwen4SsdKvBridge::open_from_env_with_default_mib(model_fingerprint, 4096).map(|bridge| {
            Self {
                bridge: Arc::new(Mutex::new(bridge)),
            }
        })
    }

    /// Opens an SSD KV cache explicitly at `dir` with `cfg` (used by unit/integration tests).
    pub fn open_with_config(
        dir: impl AsRef<Path>,
        model_fingerprint: &str,
        cfg: SsdKvBridgeConfig,
    ) -> CoreResult<Self> {
        let bridge = Qwen4SsdKvBridge::open_with_config(dir, model_fingerprint, cfg)?;
        Ok(Self {
            bridge: Arc::new(Mutex::new(bridge)),
        })
    }

    /// Restores the longest strictly shorter prefix snapshot for `(domain_id, prompt_tokens)`
    /// and acquires an active RAII subtree lease protecting it across prefill/decode/save.
    pub fn restore_and_lease(
        &self,
        domain_id: IsolationDomainId,
        prompt_tokens: &[u32],
        weights: &Inkling2WorkingWeights,
        context_limit: usize,
    ) -> CoreResult<Option<(usize, Inkling2CausalDecodeSession, Inkling2SsdKvLeaseGuard)>> {
        if prompt_tokens.len() <= 1 {
            return Ok(None);
        }
        let tok_ids: Vec<TokenId> = prompt_tokens.iter().copied().map(TokenId).collect();
        let hit = {
            let mut guard = self
                .bridge
                .lock()
                .map_err(|_| CoreError::IoError("Inkling2 SSD KV mutex poisoned".to_string()))?;
            guard.lookup_and_load_longest_prefix_with_lease(domain_id, &tok_ids)?
        };
        let Some((matched_len, payload, lease_id)) = hit else {
            return Ok(None);
        };
        let lease = Inkling2SsdKvLeaseGuard {
            bridge: Arc::clone(&self.bridge),
            lease_id,
        };
        let session = match decode_causal_session_snapshot(&payload, weights, context_limit) {
            Ok(s) if s.pos == matched_len => s,
            _ => {
                // Fail closed on corrupt/mismatched snapshot; lease releases immediately on drop.
                drop(lease);
                return Ok(None);
            }
        };
        Ok(Some((matched_len, session, lease)))
    }

    /// Acquires an explicit active prefix lease for `(domain_id, prefix_tokens)` (useful when a
    /// long-running request wants to pin its newly written prefix across decode).
    pub fn acquire_lease(
        &self,
        domain_id: IsolationDomainId,
        prefix_tokens: &[u32],
    ) -> CoreResult<Inkling2SsdKvLeaseGuard> {
        let tok_ids: Vec<TokenId> = prefix_tokens.iter().copied().map(TokenId).collect();
        let lease_id = {
            let mut guard = self
                .bridge
                .lock()
                .map_err(|_| CoreError::IoError("Inkling2 SSD KV mutex poisoned".to_string()))?;
            guard.acquire_prefix_lease(domain_id, &tok_ids)
        };
        Ok(Inkling2SsdKvLeaseGuard {
            bridge: Arc::clone(&self.bridge),
            lease_id,
        })
    }

    /// Persists an exact `Inkling2CausalDecodeSession` snapshot for `(domain_id, prefix_tokens)`.
    pub fn persist_session(
        &self,
        domain_id: IsolationDomainId,
        prefix_tokens: &[u32],
        session: &Inkling2CausalDecodeSession,
    ) -> CoreResult<usize> {
        if prefix_tokens.is_empty() {
            return Ok(0);
        }
        let bytes = encode_causal_session_snapshot(session)?;
        let tok_ids: Vec<TokenId> = prefix_tokens.iter().copied().map(TokenId).collect();
        let mut guard = self
            .bridge
            .lock()
            .map_err(|_| CoreError::IoError("Inkling2 SSD KV mutex poisoned".to_string()))?;
        guard.persist_snapshot(domain_id, &tok_ids, &bytes)
    }

    /// Returns a live snapshot of SSD KV hit/miss/eviction/lease/page telemetry.
    #[must_use]
    pub fn stats(&self) -> SsdKvBridgeStats {
        self.bridge
            .lock()
            .map_or_else(|_| SsdKvBridgeStats::default(), |g| g.stats())
    }
}

/// Live telemetry for the bounded L1 in-memory + L2 SSD causal prefix cache on
/// [`crate::inkling2_fused_tvqpack::Inkling2FusedRuntime`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2PrefixCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub ssd_promotions: u64,
    pub cached_entries: usize,
    pub cached_bytes: usize,
    pub max_bytes: usize,
    pub last_restored_tokens: usize,
}

struct L1CausalPrefixEntry {
    epoch: FusedCacheEpochKey,
    domain_raw: u64,
    context_digest: String,
    prefix_tokens: Vec<u32>,
    session: Inkling2CausalDecodeSession,
    approx_bytes: usize,
    is_static_prefix: bool,
    last_tick: u64,
}

/// Domain- and epoch-isolated bounded LRU in-memory prefix cache storing flat
/// [`Inkling2CausalDecodeSession`] checkpoints (`TV_INKLING2_PREFIX_CACHE_MAX_MIB`, default 2048 MiB).
pub(crate) struct Inkling2L1PrefixCache {
    entries: Vec<L1CausalPrefixEntry>,
    max_entries: usize,
    max_bytes: usize,
    cached_bytes: usize,
    tick: u64,
    stats: Inkling2PrefixCacheStats,
}

impl Inkling2L1PrefixCache {
    pub(crate) fn from_env() -> Self {
        let max_mib = std::env::var("TV_INKLING2_PREFIX_CACHE_MAX_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2048);
        let max_slots = std::env::var("TV_INKLING2_PREFIX_CACHE_MAX_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(8)
            .min(64);
        let max_bytes = max_mib.saturating_mul(1024 * 1024);
        Self {
            entries: Vec::new(),
            max_entries: if max_bytes == 0 { 0 } else { max_slots },
            max_bytes,
            cached_bytes: 0,
            tick: 0,
            stats: Inkling2PrefixCacheStats {
                max_bytes,
                ..Inkling2PrefixCacheStats::default()
            },
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.cached_bytes = 0;
        self.stats.cached_entries = 0;
        self.stats.cached_bytes = 0;
    }

    pub(crate) fn stats(&self) -> Inkling2PrefixCacheStats {
        let mut s = self.stats;
        s.cached_entries = self.entries.len();
        s.cached_bytes = self.cached_bytes;
        s.max_bytes = self.max_bytes;
        s
    }

    pub(crate) fn record_miss(&mut self) {
        self.stats.misses = self.stats.misses.saturating_add(1);
        self.stats.last_restored_tokens = 0;
    }

    pub(crate) fn record_ssd_promotion(&mut self, matched_len: usize) {
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.ssd_promotions = self.stats.ssd_promotions.saturating_add(1);
        self.stats.last_restored_tokens = matched_len;
    }

    pub(crate) fn lookup_longest(
        &mut self,
        epoch: &FusedCacheEpochKey,
        domain: IsolationDomainId,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> Option<(usize, Inkling2CausalDecodeSession)> {
        if self.max_entries == 0 || self.max_bytes == 0 || prompt_ids.len() < 2 {
            return None;
        }
        let dom = domain.raw();
        let mut best_idx = None;
        let mut best_len = 0_usize;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.prefix_tokens.len();
            if len > best_len
                && len < prompt_ids.len()
                && entry.domain_raw == dom
                && entry.context_digest == context_digest
                && &entry.epoch == epoch
                && prompt_ids.starts_with(&entry.prefix_tokens)
            {
                best_len = len;
                best_idx = Some(idx);
            }
        }
        let idx = best_idx?;
        self.tick = self.tick.wrapping_add(1);
        self.entries[idx].last_tick = self.tick;
        self.stats.hits = self.stats.hits.saturating_add(1);
        self.stats.last_restored_tokens = best_len;
        Some((best_len, self.entries[idx].session.clone()))
    }

    pub(crate) fn insert(
        &mut self,
        epoch: FusedCacheEpochKey,
        domain: IsolationDomainId,
        context_digest: &str,
        prefix_tokens: &[u32],
        session: &Inkling2CausalDecodeSession,
        is_static_prefix: bool,
    ) {
        if self.max_entries == 0 || self.max_bytes == 0 || prefix_tokens.is_empty() {
            return;
        }
        let approx_bytes = session.estimated_heap_bytes().max(64);
        if approx_bytes > self.max_bytes {
            return;
        }
        let dom = domain.raw();
        if let Some(existing_idx) = self.entries.iter().position(|e| {
            e.domain_raw == dom
                && e.context_digest == context_digest
                && e.epoch == epoch
                && e.prefix_tokens == prefix_tokens
        }) {
            self.tick = self.tick.wrapping_add(1);
            self.entries[existing_idx].last_tick = self.tick;
            if is_static_prefix {
                self.entries[existing_idx].is_static_prefix = true;
            }
            return;
        }

        while (!self.entries.is_empty())
            && (self.entries.len() >= self.max_entries
                || self.cached_bytes.saturating_add(approx_bytes) > self.max_bytes)
        {
            // Evict least-recently-used non-static entries before pinned static system+tool prefixes.
            let victim_idx = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| (u8::from(e.is_static_prefix), e.last_tick))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let removed = self.entries.swap_remove(victim_idx);
            self.cached_bytes = self.cached_bytes.saturating_sub(removed.approx_bytes);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }

        self.tick = self.tick.wrapping_add(1);
        self.cached_bytes = self.cached_bytes.saturating_add(approx_bytes);
        self.entries.push(L1CausalPrefixEntry {
            epoch,
            domain_raw: dom,
            context_digest: context_digest.to_string(),
            prefix_tokens: prefix_tokens.to_vec(),
            session: session.clone(),
            approx_bytes,
            is_static_prefix,
            last_tick: self.tick,
        });
        self.stats.inserts = self.stats.inserts.saturating_add(1);
        self.stats.cached_entries = self.entries.len();
        self.stats.cached_bytes = self.cached_bytes;
    }
}

/// Resolves the exact static-prefix token boundary (`1..prompt_ids.len()`) from an explicit
/// `shared_prefix_hint` or leading `<|message_system|>...<|end_message|>` system/tool blocks.
pub(crate) fn resolve_inkling2_static_prefix_len(
    effective_prompt: &str,
    prompt_ids: &[u32],
    shared_prefix_hint: Option<&str>,
    mut tokenize_fn: impl FnMut(&str) -> CoreResult<Vec<u32>>,
) -> CoreResult<Option<usize>> {
    if prompt_ids.len() < 2 {
        return Ok(None);
    }
    let candidate_str = if let Some(h) = shared_prefix_hint.filter(|s| !s.is_empty()) {
        Some(h)
    } else {
        detect_leading_inkling2_system_span(effective_prompt)
    };
    let Some(prefix_text) = candidate_str else {
        return Ok(None);
    };
    let hint_ids = tokenize_fn(prefix_text)?;
    let matched = prompt_ids
        .iter()
        .zip(hint_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let clamped = matched.min(prompt_ids.len() - 1);
    Ok((clamped > 0).then_some(clamped))
}

fn detect_leading_inkling2_system_span(prompt: &str) -> Option<&str> {
    const SYS_OPEN: &str = "<|message_system|>";
    const MSG_END: &str = "<|end_message|>";
    const DEFAULT_EFFORT_HEAD: &str = "<|message_system|><|content_text|>Thinking effort level:";

    let mut cursor = 0_usize;
    let mut sys_blocks = 0_usize;
    while prompt[cursor..].starts_with(SYS_OPEN) {
        let rel_end = prompt[cursor..].find(MSG_END)?;
        cursor += rel_end + MSG_END.len();
        sys_blocks += 1;
    }
    if sys_blocks == 0 || cursor >= prompt.len() {
        return None;
    }
    let span = &prompt[..cursor];
    // Skip caching the trivial auto-wrapped 1-line `Thinking effort level:` header when the user
    // provided neither a system/developer message nor tool declarations.
    if sys_blocks == 1 && span.starts_with(DEFAULT_EFFORT_HEAD) && !span.contains("\n\n# Tools\n") {
        return None;
    }
    Some(span)
}

/// Executes batched causal prefill over `prompt_ids`, consulting the bounded L1 RAM prefix cache
/// first and L2 `Inkling2SsdKvCache` second, checkpointing static system+tool prefixes (`sp_len`)
/// and long multi-turn prefixes across both tiers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_with_l1_and_ssd_kv(
    l1_cache: &Mutex<Inkling2L1PrefixCache>,
    epoch: &FusedCacheEpochKey,
    ssd_kv: Option<&Inkling2SsdKvCache>,
    domain: IsolationDomainId,
    context_digest: &str,
    prompt_ids: &[u32],
    static_prefix_len: Option<usize>,
    weights: &Inkling2WorkingWeights,
    ctx_limit: usize,
    cancel: Option<&CancellationToken>,
    mut batch_step_fn: impl FnMut(
        &mut Inkling2CausalDecodeSession,
        &[u32],
        bool,
    ) -> CoreResult<Inkling2CausalStepOutput>,
) -> CoreResult<(
    Inkling2CausalDecodeSession,
    Vec<f32>,
    usize,
    Option<Inkling2SsdKvLeaseGuard>,
)> {
    let mut lease = None;
    let mut restored_prefix = 0_usize;
    let ssd_domain = epoch.ssd_isolation_domain(domain, context_digest);
    let mut session_opt = if prompt_ids.len() >= 2 {
        l1_cache
            .lock()
            .ok()
            .and_then(|mut c| c.lookup_longest(epoch, domain, context_digest, prompt_ids))
            .map(|(len, sess)| {
                restored_prefix = len;
                sess
            })
    } else {
        None
    };

    if session_opt.is_none()
        && let Some(cache) = ssd_kv
        && prompt_ids.len() >= 2
        && let Some((matched, restored, guard)) =
            cache.restore_and_lease(ssd_domain, prompt_ids, weights, ctx_limit)?
    {
        restored_prefix = matched;
        lease = Some(guard);
        let is_static = static_prefix_len == Some(matched);
        if let Ok(mut l1) = l1_cache.lock() {
            l1.record_ssd_promotion(matched);
            if is_static {
                l1.insert(
                    epoch.clone(),
                    domain,
                    context_digest,
                    &prompt_ids[..matched],
                    &restored,
                    true,
                );
            }
        }
        session_opt = Some(restored);
    }

    let mut session = match session_opt {
        Some(s) => s,
        None => {
            if let Ok(mut l1) = l1_cache.lock() {
                l1.record_miss();
            }
            Inkling2CausalDecodeSession::new_with_limit(weights, ctx_limit)
        }
    };

    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return Err(CoreError::Cancelled(
            "fused Inkling2 TVQPACK prefill cancelled",
        ));
    }

    let total_len = prompt_ids.len();
    let last_prompt_idx = total_len.saturating_sub(1);
    let mut cur_pos = restored_prefix;

    // 1. If a static prefix (`system + tools`) ends strictly after `cur_pos`, prefill up to
    //    `sp_len` in one batched call and checkpoint it into L1 RAM + L2 SSD.
    if let Some(sp_len) = static_prefix_len.filter(|&n| n > cur_pos && n < total_len) {
        let _ = batch_step_fn(&mut session, &prompt_ids[cur_pos..sp_len], false)?;
        cur_pos = sp_len;
        let sp_slice = &prompt_ids[..sp_len];
        if let Ok(mut l1) = l1_cache.lock() {
            l1.insert(
                epoch.clone(),
                domain,
                context_digest,
                sp_slice,
                &session,
                true,
            );
        }
        if let Some(cache) = ssd_kv
            && cache
                .persist_session(ssd_domain, sp_slice, &session)
                .is_ok()
            && lease.is_none()
        {
            lease = cache.acquire_lease(ssd_domain, sp_slice).ok();
        }
    }

    // 2. Checkpoint `prompt_ids[..last_prompt_idx]` when no static prefix is active (preserving
    //    exact prefix-extension hits on raw prompts) OR when multi-turn dialogue grew >= 512 tokens
    //    past the static prefix.
    let should_checkpoint_tail = last_prompt_idx > cur_pos
        && match static_prefix_len {
            None => ssd_kv.is_some() || last_prompt_idx >= 8,
            Some(sp_len) => last_prompt_idx.saturating_sub(sp_len) >= 512,
        };

    if should_checkpoint_tail {
        let _ = batch_step_fn(&mut session, &prompt_ids[cur_pos..last_prompt_idx], false)?;
        cur_pos = last_prompt_idx;
        let tail_slice = &prompt_ids[..last_prompt_idx];
        if (ssd_kv.is_none() || static_prefix_len.is_some())
            && let Ok(mut l1) = l1_cache.lock()
        {
            l1.insert(
                epoch.clone(),
                domain,
                context_digest,
                tail_slice,
                &session,
                false,
            );
        }
        if let Some(cache) = ssd_kv
            && cache
                .persist_session(ssd_domain, tail_slice, &session)
                .is_ok()
            && lease.is_none()
        {
            lease = cache.acquire_lease(ssd_domain, tail_slice).ok();
        }
    }

    // 3. Prefill all remaining tokens `cur_pos..total_len` in one batched call computing final logits.
    let rem = &prompt_ids[cur_pos..total_len];
    let out = batch_step_fn(&mut session, rem, true)?;
    Ok((session, out.logits, restored_prefix, lease))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::inkling2_fused_tvqpack::Inkling2WritebackEvalMode;
    use std::fs;
    use std::io::{Seek, SeekFrom, Write};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let d = std::env::temp_dir().join(format!(
            "tv_ink2_ssdkv_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn ssd_kv_cold_warm_bit_exact_parity_eviction_and_active_lease_protection() {
        let dir = tmp_dir("parity_lease");
        let weights =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
        let ctx = 256_usize;
        let dom_a = IsolationDomainId::authorized_public();
        let dom_b = IsolationDomainId::try_private(77).unwrap();

        // Build a 24-token prompt prefix and compute cold reference logits on token 24.
        let prompt_a: Vec<u32> = (0..25_u32).map(|i| (i * 5 + 1) % 64).collect();
        let mut cold = Inkling2CausalDecodeSession::new_with_limit(&weights, ctx);
        for &tok in &prompt_a[..24] {
            let _ = cold
                .step_token(
                    &weights,
                    tok,
                    Inkling2WritebackEvalMode::AblateAlphaZero,
                    None,
                    None,
                    false,
                )
                .unwrap();
        }
        let snap_bytes = encode_causal_session_snapshot(&cold).unwrap();
        let pages_per_snap = snap_bytes.len().div_ceil(4096);
        assert!(pages_per_snap >= 2);
        let cold_out = cold
            .step_token(
                &weights,
                prompt_a[24],
                Inkling2WritebackEvalMode::AblateAlphaZero,
                None,
                None,
                true,
            )
            .unwrap();

        // Tight slab budget that fits ONLY 2 snapshots -> 3rd must trigger eviction.
        let cfg = SsdKvBridgeConfig {
            max_pages: pages_per_snap * 2,
            encrypt: false,
            sync_on_write: false,
            max_write_bytes: 0,
        };
        let cache = Inkling2SsdKvCache::open_with_config(&dir, "ink2-test-fp", cfg).unwrap();

        // Persist prefix A (24 tokens) and pin it via restore_and_lease.
        let mut sess_a = Inkling2CausalDecodeSession::new_with_limit(&weights, ctx);
        for &tok in &prompt_a[..24] {
            let _ = sess_a
                .step_token(
                    &weights,
                    tok,
                    Inkling2WritebackEvalMode::AblateAlphaZero,
                    None,
                    None,
                    false,
                )
                .unwrap();
        }
        cache
            .persist_session(dom_a, &prompt_a[..24], &sess_a)
            .unwrap();

        // Cross-domain negative control: Domain B MUST NOT hit Domain A's cached prefix!
        assert!(
            cache
                .restore_and_lease(dom_b, &prompt_a, &weights, ctx)
                .unwrap()
                .is_none()
        );

        // Warm restore in Domain A -> bit-exact parity vs cold reference AND active lease held!
        let (matched, mut warm_sess, lease_a) = cache
            .restore_and_lease(dom_a, &prompt_a, &weights, ctx)
            .unwrap()
            .expect("warm hit in domain A");
        assert_eq!(matched, 24);
        assert_eq!(cache.stats().active_leases, 1);
        let warm_out = warm_sess
            .step_token(
                &weights,
                prompt_a[24],
                Inkling2WritebackEvalMode::AblateAlphaZero,
                None,
                None,
                true,
            )
            .unwrap();
        let max_diff = cold_out
            .logits
            .iter()
            .zip(warm_out.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            max_diff, 0.0,
            "cold vs warm SSD KV restore must be bit-exact"
        );

        // Fill slot 2 with unleased prefix B, then persist prefix C -> MUST skip leased A and evict B!
        let prompt_b: Vec<u32> = (0..24_u32).map(|i| (i * 7 + 3) % 64).collect();
        let prompt_c: Vec<u32> = (0..24_u32).map(|i| (i * 11 + 5) % 64).collect();
        cache.persist_session(dom_a, &prompt_b, &sess_a).unwrap();
        cache.persist_session(dom_a, &prompt_c, &sess_a).unwrap();
        let st = cache.stats();
        assert!(st.evictions >= 1, "tight slab must evict unleased entry");
        assert!(
            st.eviction_skips_active_lease >= 1,
            "eviction must skip actively leased prefix A"
        );
        // Prefix A must still hit; prefix B was evicted.
        assert!(
            cache
                .restore_and_lease(dom_a, &prompt_a, &weights, ctx)
                .unwrap()
                .is_some()
        );

        // Acquire lease on C too -> now BOTH occupied slots (A and C) are leased -> D must fail closed!
        let lease_c = cache.acquire_lease(dom_a, &prompt_c).unwrap();
        let prompt_d: Vec<u32> = (0..24_u32).map(|i| (i * 13 + 9) % 64).collect();
        let blocked = cache.persist_session(dom_a, &prompt_d, &sess_a);
        assert!(
            matches!(blocked, Err(CoreError::ResourceExhausted(_))),
            "persist must fail closed when all slab extents are actively leased"
        );

        // Release both leases -> active_leases returns to 0 and D persists cleanly by evicting oldest.
        drop(lease_a);
        drop(lease_c);
        assert_eq!(cache.stats().active_leases, 0);
        cache.persist_session(dom_a, &prompt_d, &sess_a).unwrap();
        drop(cache);

        // Fresh reopen from disk (cross-restart warm reload) + tampered-byte rejection negative control.
        let reopened = Inkling2SsdKvCache::open_with_config(&dir, "ink2-test-fp", cfg).unwrap();
        let mut prompt_d_ext = prompt_d.clone();
        prompt_d_ext.push(1);
        assert!(
            reopened
                .restore_and_lease(dom_a, &prompt_d_ext, &weights, ctx)
                .unwrap()
                .is_some(),
            "persisted prefix D must survive process restart"
        );
        drop(reopened);

        // Flip 1 byte in slab -> integrity check MUST reject corrupted snapshot (return miss).
        let slab_path = dir.join("mflashkv_slab.bin");
        let mut f = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&slab_path)
            .unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        let mut first = [0_u8; 16];
        std::io::Read::read_exact(&mut f, &mut first).unwrap();
        first[0] ^= 0xFF;
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&first).unwrap();
        f.sync_all().unwrap();
        drop(f);

        let after_tamper = Inkling2SsdKvCache::open_with_config(&dir, "ink2-test-fp", cfg).unwrap();
        // Either entry at offset 0 is corrupted -> at least one of the 2 remaining entries misses.
        let mut prompt_c_ext = prompt_c;
        prompt_c_ext.push(2);
        let hit_c = after_tamper
            .restore_and_lease(dom_a, &prompt_c_ext, &weights, ctx)
            .unwrap()
            .is_some();
        let hit_d = after_tamper
            .restore_and_lease(dom_a, &prompt_d_ext, &weights, ctx)
            .unwrap()
            .is_some();
        assert!(
            !(hit_c && hit_d),
            "tampered slab byte must fail checksum verification"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
