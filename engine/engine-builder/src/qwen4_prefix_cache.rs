//! Shared per-request isolated, byte-budgeted LRU prefix cache for Metal & CUDA Qwen4
//! resident sessions (`TV-26`).
//!
//! Every cached prefix entry is keyed by `(domain_id, context_digest, tokens)` so changing
//! tenant domain, model weights, active snapshot, execution plan, or adapter NEVER hits a
//! stale prefix entry. Eviction enforces BOTH entry-count (`MAX_PREFIX_SNAPSHOTS`) and
//! real snapshot byte-budget (`TV_QWEN4_PREFIX_CACHE_MAX_BYTES`, default 512 MiB), calling
//! explicit zeroization on every replacement, eviction, oversize refusal, and drop.

use crate::qwen4_agent_cache::{
    MAX_PREFIX_SNAPSHOTS, MIN_PREFIX_MATCH_LEN, Qwen4GenerateOptions, active_isolation_domain_id,
};

/// Default byte budget for in-RAM/GPU Qwen4 prefix snapshot LRU caches (`512 MiB`).
pub(crate) const DEFAULT_MAX_PREFIX_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// Explicit sentinel `cache_context_digest` disabling cross-request prefix cache reuse.
pub(crate) const UNBOUND_CACHE_CONTEXT_SENTINEL: &str = "__tv_unbound_no_cache__";

/// Resolves configured prefix cache byte budget from `TV_QWEN4_PREFIX_CACHE_MAX_BYTES`
/// (defaults to `DEFAULT_MAX_PREFIX_CACHE_BYTES`).
#[must_use]
pub(crate) fn prefix_cache_max_bytes() -> usize {
    std::env::var("TV_QWEN4_PREFIX_CACHE_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&b| b > 0)
        .unwrap_or(DEFAULT_MAX_PREFIX_CACHE_BYTES)
}

/// Returns `true` when `TV_SERVE_STRICT_ISOLATION=1` is active.
#[must_use]
pub(crate) fn strict_serve_isolation_enabled() -> bool {
    matches!(
        std::env::var("TV_SERVE_STRICT_ISOLATION")
            .unwrap_or_default()
            .trim(),
        "1" | "true" | "TRUE" | "yes" | "YES"
    )
}

/// Formats the default model-bound context digest from an engine's 64-bit weight fingerprint.
#[must_use]
pub(crate) fn default_model_context_digest(model_fingerprint: u64) -> String {
    format!("qwen4-model-fp:{model_fingerprint:016x}")
}

/// Resolved per-request prefix cache isolation scope `(domain_id, context_digest)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrefixCacheScope {
    pub domain_id: u64,
    pub context_digest: String,
}

/// Computes the effective prefix cache scope `(domain_id, context_digest)` for a generation
/// request, returning `None` whenever caching must be disabled (env off, explicit unbound
/// sentinel, or strict multi-tenant serving without explicit tenant+context binding).
#[must_use]
pub(crate) fn resolve_prefix_cache_scope(
    opts: &Qwen4GenerateOptions,
    default_model_digest: &str,
    cache_enabled: bool,
    strict_isolation: bool,
) -> Option<PrefixCacheScope> {
    if !cache_enabled {
        return None;
    }
    if let Some(ref ctx) = opts.cache_context_digest {
        let trimmed = ctx.trim();
        if trimmed.is_empty() || trimmed == UNBOUND_CACHE_CONTEXT_SENTINEL {
            return None;
        }
    }
    if strict_isolation
        && (opts.isolation_domain_id.is_none() || opts.cache_context_digest.is_none())
    {
        return None;
    }
    let domain_id = match (opts.isolation_domain_id, &opts.cache_context_digest) {
        (Some(id), _) => id,
        // Backwards-compatible single-tenant local CLI fallback ONLY when neither explicit
        // `isolation_domain_id` nor `cache_context_digest` was supplied by the caller.
        (None, None) => active_isolation_domain_id(),
        (None, Some(_)) => 0,
    };
    let context_digest = match &opts.cache_context_digest {
        Some(ctx) => ctx.trim().to_string(),
        None => default_model_digest.to_string(),
    };
    Some(PrefixCacheScope {
        domain_id,
        context_digest,
    })
}

/// Trait implemented by Metal & CUDA GPU prefix snapshots for real byte accounting and
/// explicit buffer zeroization on eviction or drop.
pub(crate) trait PrefixSnapshotHandle {
    fn approx_bytes(&self) -> usize;
    fn zeroize_snapshot(&mut self);
}

struct BoundedPrefixEntry<S: PrefixSnapshotHandle> {
    domain_id: u64,
    context_digest: String,
    tokens: Vec<u32>,
    prev_tokens_tail: Vec<u32>,
    snapshot: S,
    snapshot_bytes: usize,
    last_use_tick: u64,
}

/// Bounded LRU cache of prefix snapshots scoped by `(domain_id, context_digest)` with both
/// entry-count and real byte-budget caps plus guaranteed zeroization on eviction/drop (`TV-26`).
pub(crate) struct BoundedPrefixLruCache<S: PrefixSnapshotHandle> {
    entries: Vec<BoundedPrefixEntry<S>>,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
}

impl<S: PrefixSnapshotHandle> BoundedPrefixLruCache<S> {
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn new() -> Self {
        Self::with_limits(MAX_PREFIX_SNAPSHOTS, prefix_cache_max_bytes())
    }

    #[must_use]
    pub(crate) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: Vec::with_capacity(cap),
            max_entries: cap,
            max_bytes: max_bytes.max(1),
            total_bytes: 0,
            tick: 0,
        }
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Returns the length of the longest matching prefix in L1 for `(domain_id, context_digest)`.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn longest_match_len(
        &self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                e.domain_id == domain_id
                    && e.context_digest == context_digest
                    && e.tokens.len() >= MIN_PREFIX_MATCH_LEN
                    && e.tokens.len() < prompt_ids.len()
                    && prompt_ids.starts_with(&e.tokens)
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Finds the longest exact contiguous cached prefix belonging strictly to
    /// `(domain_id, context_digest)` with `MIN_PREFIX_MATCH_LEN <= matched < prompt_ids.len()`.
    pub(crate) fn find_best_prefix(
        &mut self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> Option<(&S, &[u32], usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            let len = entry.tokens.len();
            if entry.domain_id == domain_id
                && entry.context_digest == context_digest
                && len >= MIN_PREFIX_MATCH_LEN
                && len < prompt_ids.len()
                && best.is_none_or(|(_, bl)| len > bl)
                && prompt_ids.starts_with(&entry.tokens)
            {
                best = Some((idx, len));
            }
        }
        let (idx, _) = best?;
        self.tick = self.tick.saturating_add(1);
        let entry = &mut self.entries[idx];
        entry.last_use_tick = self.tick;
        Some((
            &entry.snapshot,
            entry.prev_tokens_tail.as_slice(),
            entry.tokens.len(),
        ))
    }

    /// Inserts a snapshot into the bounded LRU cache, evicting and zeroizing the oldest entries
    /// until both `max_entries` and `max_bytes` constraints are satisfied.
    pub(crate) fn insert(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: Vec<u32>,
        prev_tokens_tail: Vec<u32>,
        mut snapshot: S,
    ) {
        let snap_bytes = snapshot.approx_bytes();
        // If a single snapshot exceeds the configured byte budget, zeroize immediately and skip.
        if snap_bytes > self.max_bytes {
            snapshot.zeroize_snapshot();
            return;
        }

        self.tick = self.tick.saturating_add(1);
        let now = self.tick;

        // Remove existing exact entry first so byte accounting and eviction are uniform.
        if let Some(pos) = self.entries.iter().position(|e| {
            e.domain_id == domain_id && e.context_digest == context_digest && e.tokens == tokens
        }) {
            let mut old = self.entries.swap_remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.snapshot_bytes);
            old.snapshot.zeroize_snapshot();
        }

        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(snap_bytes) > self.max_bytes
        {
            let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_use_tick)
            else {
                break;
            };
            let mut evicted = self.entries.swap_remove(evict_idx);
            self.total_bytes = self.total_bytes.saturating_sub(evicted.snapshot_bytes);
            evicted.snapshot.zeroize_snapshot();
        }

        self.total_bytes = self.total_bytes.saturating_add(snap_bytes);
        self.entries.push(BoundedPrefixEntry {
            domain_id,
            context_digest,
            tokens,
            prev_tokens_tail,
            snapshot,
            snapshot_bytes: snap_bytes,
            last_use_tick: now,
        });
    }
}

impl<S: PrefixSnapshotHandle> Drop for BoundedPrefixLruCache<S> {
    fn drop(&mut self) {
        for entry in &mut self.entries {
            entry.snapshot.zeroize_snapshot();
        }
        self.total_bytes = 0;
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    struct TrackedSnap {
        payload: Vec<u8>,
        reported_bytes: usize,
        zeroized_flag: Arc<AtomicBool>,
    }

    impl TrackedSnap {
        fn new(val: u8, reported_bytes: usize) -> (Self, Arc<AtomicBool>) {
            let flag = Arc::new(AtomicBool::new(false));
            (
                Self {
                    payload: vec![val; 16],
                    reported_bytes,
                    zeroized_flag: Arc::clone(&flag),
                },
                flag,
            )
        }
    }

    impl PrefixSnapshotHandle for TrackedSnap {
        fn approx_bytes(&self) -> usize {
            self.reported_bytes
        }

        fn zeroize_snapshot(&mut self) {
            self.payload.fill(0);
            self.zeroized_flag.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn tv26_prefix_cache_isolates_domain_and_context_digest_and_evicts_by_byte_budget() {
        let mut cache: BoundedPrefixLruCache<TrackedSnap> =
            BoundedPrefixLruCache::with_limits(4, 1000);
        let p1: Vec<u32> = (1..=20).collect();
        let p2: Vec<u32> = (101..=120).collect();
        let p3: Vec<u32> = (201..=220).collect();

        let (s1, z1) = TrackedSnap::new(11, 400);
        let (s2, z2) = TrackedSnap::new(22, 400);
        cache.insert(7, "ctx-plan-A".into(), p1.clone(), vec![19, 20], s1);
        cache.insert(7, "ctx-plan-B".into(), p2.clone(), vec![119, 120], s2);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 800);

        let mut q1 = p1.clone();
        q1.push(999);

        // Same (domain, context_digest) hits.
        let (hit, tail, matched) = cache.find_best_prefix(7, "ctx-plan-A", &q1).unwrap();
        assert_eq!(matched, 20);
        assert_eq!(tail, &[19, 20]);
        assert_eq!(hit.payload[0], 11);

        // Switching domain_id misses cleanly.
        assert!(cache.find_best_prefix(8, "ctx-plan-A", &q1).is_none());

        // Switching context_digest misses cleanly (e.g., hot-swapped adapter/plan/snapshot).
        assert!(cache.find_best_prefix(7, "ctx-plan-B", &q1).is_none());
        assert!(cache.find_best_prefix(7, "ctx-plan-C", &q1).is_none());

        // Because p1 was just touched by find_best_prefix, p2 is now the oldest entry.
        // Inserting a 450-byte entry exceeds the 1000-byte budget (800 + 450 > 1000),
        // so p2 MUST be evicted and zeroized while p1 survives!
        let (s3, z3) = TrackedSnap::new(33, 450);
        cache.insert(9, "ctx-plan-C".into(), p3.clone(), vec![219, 220], s3);
        assert!(
            z2.load(Ordering::SeqCst),
            "evicted LRU entry must be zeroized"
        );
        assert!(!z1.load(Ordering::SeqCst), "MRU entry must remain live");
        assert!(!z3.load(Ordering::SeqCst));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 850);
        assert!(cache.find_best_prefix(7, "ctx-plan-A", &q1).is_some());

        // Oversize single snapshot (> max_bytes) is immediately zeroized and not cached.
        let (s_big, z_big) = TrackedSnap::new(99, 2048);
        cache.insert(9, "ctx-big".into(), p2, vec![1], s_big);
        assert!(
            z_big.load(Ordering::SeqCst),
            "oversize snapshot exceeding byte budget must be zeroized immediately"
        );
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes(), 850);

        drop(cache);
        assert!(
            z1.load(Ordering::SeqCst),
            "drop must zeroize remaining entries"
        );
        assert!(
            z3.load(Ordering::SeqCst),
            "drop must zeroize remaining entries"
        );
    }

    #[test]
    fn tv26_resolve_prefix_cache_scope_enforces_strict_isolation_and_unbound_sentinel() {
        let default_opts = Qwen4GenerateOptions::new(16, 0.0);
        // Non-strict local CLI falls back to default model digest.
        let local = resolve_prefix_cache_scope(&default_opts, "model-fp-1", true, false).unwrap();
        assert_eq!(local.context_digest, "model-fp-1");

        // Strict serve mode rejects unbound requests lacking explicit domain+context.
        assert!(resolve_prefix_cache_scope(&default_opts, "model-fp-1", true, true).is_none());

        // Explicit isolation_domain_id + cache_context_digest succeeds even in strict mode.
        let scoped_opts = Qwen4GenerateOptions::new(16, 0.0).with_cache_isolation(42, "digest-v2");
        let strict_ok = resolve_prefix_cache_scope(&scoped_opts, "model-fp-1", true, true).unwrap();
        assert_eq!(strict_ok.domain_id, 42);
        assert_eq!(strict_ok.context_digest, "digest-v2");

        // Explicit unbound sentinel disables caching even when strict_isolation is false.
        let sentinel_opts = Qwen4GenerateOptions::new(16, 0.0)
            .with_cache_isolation(42, UNBOUND_CACHE_CONTEXT_SENTINEL);
        assert!(resolve_prefix_cache_scope(&sentinel_opts, "model-fp-1", true, false).is_none());

        // Cache disabled env turns off caching unconditionally.
        assert!(resolve_prefix_cache_scope(&scoped_opts, "model-fp-1", false, false).is_none());
    }
}
