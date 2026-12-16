//! Shared per-request isolated, byte-budgeted LRU prefix cache for Metal & CUDA Qwen4
//! resident sessions (`TV-26`).
//!
//! Every cached prefix entry is keyed by `(domain_id, context_digest, tokens)` so changing
//! tenant domain, model weights, active snapshot, execution plan, or adapter NEVER hits a
//! stale prefix entry. Eviction enforces BOTH entry-count (`TV_PREFIX_CACHE_SLOTS`, default
//! `MAX_PREFIX_SNAPSHOTS = 8`) and real snapshot byte-budget (`TV_QWEN4_PREFIX_CACHE_MAX_BYTES`,
//! default 512 MiB) using two-tier LRU (ephemeral leaf snapshots are ALWAYS evicted before
//! pinned system/turn boundaries), calling explicit zeroization on every replacement, eviction,
//! oversize refusal, and drop.

use crate::qwen4_agent_cache::{
    MAX_PREFIX_SNAPSHOTS, MIN_PREFIX_MATCH_LEN, Qwen4GenerateOptions, active_isolation_domain_id,
    find_reusable_prefix_boundary, find_second_to_last_im_end_boundary,
};
use tensvode_core_traits::Tokenizer;

/// Default byte budget for in-RAM/GPU Qwen4 prefix snapshot LRU caches (`512 MiB`).
pub(crate) const DEFAULT_MAX_PREFIX_CACHE_BYTES: usize = 512 * 1024 * 1024;
/// Default byte budget for recurrent Qwen3.5 DeltaNet+FA prefix snapshots (`1 GiB`), sized to
/// retain all `>= 16` L1 slots (~50 MiB/snapshot) across 4+ concurrent translation directions.
#[allow(dead_code)]
pub(crate) const QWEN35_DEFAULT_MAX_PREFIX_CACHE_BYTES: usize = 1024 * 1024 * 1024;
/// Minimum allowed L1 prefix cache slot capacity via `TV_PREFIX_CACHE_SLOTS`.
pub(crate) const MIN_PREFIX_CACHE_SLOTS: usize = 2;
/// Maximum allowed L1 prefix cache slot capacity via `TV_PREFIX_CACHE_SLOTS`.
pub(crate) const MAX_PREFIX_CACHE_SLOTS: usize = 64;

/// Explicit sentinel `cache_context_digest` disabling cross-request prefix cache reuse.
pub(crate) const UNBOUND_CACHE_CONTEXT_SENTINEL: &str = "__tv_unbound_no_cache__";

fn parse_prefix_cache_slots(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .map(|n| n.clamp(MIN_PREFIX_CACHE_SLOTS, MAX_PREFIX_CACHE_SLOTS))
}

/// Resolves configured prefix cache slot capacity from `TV_PREFIX_CACHE_SLOTS`
/// (clamped to `2..=64`, defaulting to `MAX_PREFIX_SNAPSHOTS = 8`).
#[must_use]
pub(crate) fn prefix_cache_max_slots() -> usize {
    std::env::var("TV_PREFIX_CACHE_SLOTS")
        .ok()
        .as_deref()
        .and_then(parse_prefix_cache_slots)
        .unwrap_or(MAX_PREFIX_SNAPSHOTS)
}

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

/// Resolves configured prefix cache byte budget for Qwen3.5 recurrent snapshots
/// (defaults to `QWEN35_DEFAULT_MAX_PREFIX_CACHE_BYTES = 1 GiB`).
#[allow(dead_code)]
#[must_use]
pub(crate) fn qwen35_prefix_cache_max_bytes() -> usize {
    std::env::var("TV_QWEN4_PREFIX_CACHE_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&b| b > 0)
        .unwrap_or(QWEN35_DEFAULT_MAX_PREFIX_CACHE_BYTES)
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

fn resolve_single_turn_end_token_id(tokenizer: &dyn Tokenizer, tag: &str) -> Option<u32> {
    let encoded = tokenizer.encode_bytes(tag.as_bytes(), Some(tag)).ok()?;
    let tok = match encoded.tokens.as_slice() {
        [single] => *single,
        [first, second] if tokenizer.bos_token() == Some(*first) => *second,
        _ => return None,
    };
    match tokenizer.token_bytes(tok) {
        Ok(bytes) if bytes.is_empty() || bytes == tag.as_bytes() => Some(tok.0),
        _ => None,
    }
}

/// Resolves an exact reusable prefix token boundary from `opts.shared_prefix_hint` by
/// tokenizing the hint and verifying `prompt_ids.starts_with(&hint_ids)` with
/// `hint_ids.len() >= MIN_PREFIX_MATCH_LEN` and `< prompt_ids.len()`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn resolve_shared_prefix_hint_boundary(
    prompt_ids: &[u32],
    tokenizer: &dyn Tokenizer,
    shared_prefix_hint: Option<&str>,
) -> Option<usize> {
    let hint = shared_prefix_hint?;
    if hint.is_empty() {
        return None;
    }
    let encoded = tokenizer.encode_bytes(hint.as_bytes(), Some(hint)).ok()?;
    let hint_ids: Vec<u32> = encoded.tokens.iter().map(|t| t.0).collect();
    let prefix_len_total = prompt_ids.len().saturating_sub(1);
    if hint_ids.len() >= MIN_PREFIX_MATCH_LEN
        && hint_ids.len() <= prefix_len_total
        && prompt_ids.starts_with(&hint_ids)
    {
        return Some(hint_ids.len());
    }
    if let Some(bos) = tokenizer.bos_token() {
        if prompt_ids.first().copied() == Some(bos.0)
            && hint_ids.first().copied() != Some(bos.0)
            && hint_ids.len() >= MIN_PREFIX_MATCH_LEN
            && hint_ids.len() < prefix_len_total
            && prompt_ids[1..].starts_with(&hint_ids)
        {
            return Some(hint_ids.len() + 1);
        }
    }
    None
}

/// Collects sorted, deduplicated pinned reusable prefix boundaries from EOS / `<|im_end|>` /
/// Gemma 4 `<turn|>` turn-end delimiters, `opts.shared_prefix_hint`, and `extra_boundary`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn collect_pinned_prefix_boundaries(
    prompt_ids: &[u32],
    tokenizer: &dyn Tokenizer,
    opts: &Qwen4GenerateOptions,
    extra_boundary: Option<usize>,
) -> Vec<usize> {
    let prefix_len_total = prompt_ids.len().saturating_sub(1);
    let mut turn_end_ids = Vec::with_capacity(3);
    turn_end_ids.push(tokenizer.eos_token().0);
    for tag in [
        "<|im_end|>",
        "<turn|>",
        "<end_of_turn>",
        "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{FF5C}>",
        "<\u{FF5C}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{FF5C}>",
    ] {
        if let Some(id) = resolve_single_turn_end_token_id(tokenizer, tag) {
            if !turn_end_ids.contains(&id) {
                turn_end_ids.push(id);
            }
        }
    }
    let mut candidates = Vec::with_capacity(turn_end_ids.len() * 2 + 2);
    for &end_id in &turn_end_ids {
        if let Some(b) = find_reusable_prefix_boundary(prompt_ids, end_id) {
            candidates.push(b);
        }
        if let Some(b) = find_second_to_last_im_end_boundary(prompt_ids, end_id) {
            candidates.push(b);
        }
    }
    if let Some(b) = resolve_shared_prefix_hint_boundary(
        prompt_ids,
        tokenizer,
        opts.shared_prefix_hint.as_deref(),
    ) {
        candidates.push(b);
    }
    if let Some(b) = extra_boundary.filter(|&b| b >= MIN_PREFIX_MATCH_LEN && b <= prefix_len_total)
    {
        candidates.push(b);
    }
    candidates.sort_unstable();
    candidates.dedup();
    candidates
}

/// Resolves the exact token boundary immediately BEFORE the closing turn-end delimiter of
/// `shared_prefix_hint` (e.g., stripping trailing `<|im_end|>\n` or `<|im_end|>`).
///
/// For recurrent architectures (Qwen3.5 DeltaNet) where snapshots cannot be rolled backward by 2
/// tokens, capturing this pre-delimiter system-body root during no-context warmup ensures the very
/// first rolling-context request (which appends `[Context]` inside the system turn before
/// `<|im_end|>`) immediately achieves a full prefix hit with zero cold `cached=0` misses.
#[allow(dead_code)]
#[must_use]
pub(crate) fn resolve_pre_turn_end_system_body_boundary(
    prompt_ids: &[u32],
    tokenizer: &dyn Tokenizer,
    shared_hint: Option<usize>,
) -> Option<usize> {
    let hint = shared_hint?;
    if hint <= MIN_PREFIX_MATCH_LEN || hint > prompt_ids.len() {
        return None;
    }
    let im_end = resolve_single_turn_end_token_id(tokenizer, "<|im_end|>")?;
    // Pattern 1: `...<|im_end|>\n` (hint points after `\n`, token `hint - 2` is `<|im_end|>`).
    if hint >= 2 && prompt_ids[hint - 2] == im_end {
        let body = hint - 2;
        if body >= MIN_PREFIX_MATCH_LEN {
            return Some(body);
        }
    }
    // Pattern 2: `...<|im_end|>` (hint points right after `<|im_end|>`).
    if prompt_ids[hint - 1] == im_end {
        let body = hint - 1;
        if body >= MIN_PREFIX_MATCH_LEN {
            return Some(body);
        }
    }
    None
}

/// Returns `true` when `lcp` represents a substantial reusable shared prefix rather than a
/// trivial cross-direction boilerplate intro (e.g., 26-45 shared tokens out of a 154-372 token
/// prompt). Requires at least 50% overlap (`lcp * 2 >= reference_len`) or `>= 128` tokens so
/// multi-direction prompts (ZH->EN, EN->ZH, ZH->RU, RU->ZH) never promote a shallow common header
/// that would demote all 4 directional base roots.
#[allow(dead_code)]
#[must_use]
pub(crate) fn is_substantial_lcp(lcp: usize, reference_len: usize) -> bool {
    lcp >= MIN_PREFIX_MATCH_LEN
        && (lcp >= 128 || (reference_len > 0 && lcp.saturating_mul(2) >= reference_len))
}

/// Deduplicates tight clusters of pinned boundary candidates (within `<= 4` tokens, such as
/// `<turn|>` at `N` and `<turn|>\n` at `N + 1`, or a discovered LCP at `372` right next to
/// `<turn|>` at `373` and `<turn|>\n` at `374`) so each logical boundary consumes at most one
/// pinned L1 cache slot. Within each cluster, prefers `substantial_lcp`, then
/// `shared_hint_boundary`, then the longest boundary.
#[allow(dead_code)]
#[must_use]
pub(crate) fn prune_pinned_boundaries(
    raw: &[usize],
    shared_hint_boundary: Option<usize>,
    substantial_lcp: Option<usize>,
) -> Vec<usize> {
    const CLUSTER_GAP: usize = 4;
    if raw.is_empty() {
        return Vec::new();
    }
    let mut sorted = raw.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut out = Vec::with_capacity(sorted.len());
    let mut i = 0_usize;
    while i < sorted.len() {
        let mut end = i + 1;
        while end < sorted.len() && sorted[end].saturating_sub(sorted[end - 1]) <= CLUSTER_GAP {
            end += 1;
        }
        let cluster = &sorted[i..end];
        let chosen = if let Some(lcp) = substantial_lcp.filter(|b| cluster.contains(b)) {
            lcp
        } else if let Some(hint) = shared_hint_boundary.filter(|b| cluster.contains(b)) {
            hint
        } else {
            cluster[cluster.len() - 1]
        };
        out.push(chosen);
        i = end;
    }
    out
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
    is_pinned_boundary: bool,
    hit_count: u64,
}

/// Maximum number of lightweight domain-scoped recent prompt token histories kept for
/// automatic token-level LCP boundary discovery (32 supports 4+ concurrent directions x 8 rounds).
const MAX_RECENT_PROMPT_HISTORIES: usize = 32;
/// Maximum prefix tokens retained per lightweight prompt history entry.
const MAX_RECENT_PROMPT_TOKENS: usize = 65_536;

/// Computes the exact token-level Longest Common Prefix (LCP) length between `a` and `b`.
#[must_use]
pub(crate) fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

struct RecentPromptHistory {
    domain_id: u64,
    context_digest: String,
    tokens: Vec<u32>,
    last_use_tick: u64,
}

/// Bounded LRU cache of prefix snapshots scoped by `(domain_id, context_digest)` with both
/// entry-count and real byte-budget caps, two-tier pinned boundary protection, token-level
/// LCP matching/discovery, and guaranteed zeroization on eviction/drop (`TV-26`).
pub(crate) struct BoundedPrefixLruCache<S: PrefixSnapshotHandle> {
    entries: Vec<BoundedPrefixEntry<S>>,
    recent_prompts: Vec<RecentPromptHistory>,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
}

impl<S: PrefixSnapshotHandle> BoundedPrefixLruCache<S> {
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn new() -> Self {
        Self::with_limits(prefix_cache_max_slots(), prefix_cache_max_bytes())
    }

    #[must_use]
    pub(crate) fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            entries: Vec::with_capacity(cap),
            recent_prompts: Vec::with_capacity(MAX_RECENT_PROMPT_HISTORIES),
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
        entry.hit_count = entry.hit_count.saturating_add(1);
        Some((
            &entry.snapshot,
            entry.prev_tokens_tail.as_slice(),
            entry.tokens.len(),
        ))
    }

    /// Finds the longest token-level LCP match belonging strictly to `(domain_id, context_digest)`
    /// with `MIN_PREFIX_MATCH_LEN <= lcp < prompt_ids.len()`.
    ///
    /// Exact snapshot hits (`lcp == entry.tokens.len()`) are always eligible; partial prefix
    /// slices (`lcp < entry.tokens.len()`) are eligible whenever `can_partial_slice(&entry.snapshot, lcp)`
    /// returns `true`. Returns `(snapshot, prev_tokens_tail, lcp_len, is_exact)`.
    #[allow(dead_code)]
    pub(crate) fn find_best_prefix_lcp<F>(
        &mut self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
        can_partial_slice: F,
    ) -> Option<(&S, &[u32], usize, bool)>
    where
        F: Fn(&S, usize) -> bool,
    {
        let max_usable = prompt_ids.len().saturating_sub(1);
        if max_usable < MIN_PREFIX_MATCH_LEN {
            return None;
        }
        // Rank key: (lcp_len, is_exact, shorter_entry_preference, recency_tick)
        let mut best: Option<(usize, usize, bool, usize, u64)> = None;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.domain_id != domain_id || entry.context_digest != context_digest {
                continue;
            }
            let lcp = common_prefix_len(&entry.tokens, prompt_ids).min(max_usable);
            if lcp < MIN_PREFIX_MATCH_LEN {
                continue;
            }
            let is_exact = lcp == entry.tokens.len();
            if !is_exact && !can_partial_slice(&entry.snapshot, lcp) {
                continue;
            }
            let key = (
                lcp,
                is_exact,
                usize::MAX - entry.tokens.len(),
                entry.last_use_tick,
            );
            let better = match best {
                None => true,
                Some((_, b_lcp, b_exact, b_short, b_tick)) => {
                    key > (b_lcp, b_exact, b_short, b_tick)
                }
            };
            if better {
                best = Some((idx, lcp, is_exact, key.2, key.3));
            }
        }
        let (idx, lcp, is_exact, _, _) = best?;
        self.tick = self.tick.saturating_add(1);
        let entry = &mut self.entries[idx];
        entry.last_use_tick = self.tick;
        if is_exact {
            entry.hit_count = entry.hit_count.saturating_add(1);
        }
        Some((
            &entry.snapshot,
            entry.prev_tokens_tail.as_slice(),
            lcp,
            is_exact,
        ))
    }

    /// Discovers the longest reusable token-level LCP boundary (`MIN_PREFIX_MATCH_LEN <= lcp < prompt_ids.len()`)
    /// together with the length of the reference entry/history that produced it, scoped strictly
    /// to `(domain_id, context_digest)`.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn discover_lcp_boundary_with_ref_len(
        &self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> Option<(usize, usize)> {
        let max_usable = prompt_ids.len().saturating_sub(1);
        if max_usable < MIN_PREFIX_MATCH_LEN {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        let mut consider = |tokens: &[u32]| {
            let lcp = common_prefix_len(tokens, prompt_ids).min(max_usable);
            if lcp < MIN_PREFIX_MATCH_LEN {
                return;
            }
            let ref_len = tokens.len();
            let better = match best {
                None => true,
                Some((b_lcp, b_ref)) => lcp > b_lcp || (lcp == b_lcp && ref_len < b_ref),
            };
            if better {
                best = Some((lcp, ref_len));
            }
        };
        for entry in &self.entries {
            if entry.domain_id == domain_id && entry.context_digest == context_digest {
                consider(&entry.tokens);
            }
        }
        for hist in &self.recent_prompts {
            if hist.domain_id == domain_id && hist.context_digest == context_digest {
                consider(&hist.tokens);
            }
        }
        best
    }

    /// Discovers the longest reusable token-level LCP boundary (`MIN_PREFIX_MATCH_LEN <= lcp < prompt_ids.len()`)
    /// across cached snapshots and recent prompt histories scoped strictly to `(domain_id, context_digest)`.
    ///
    /// Enables automatic pinning of shared instruction prefixes when rolling conversation context
    /// is appended inside the system message (including prompts exceeding SWA window or recurrent
    /// GDN architectures where backward KV truncation is not possible).
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn discover_lcp_boundary(
        &self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> Option<usize> {
        self.discover_lcp_boundary_with_ref_len(domain_id, context_digest, prompt_ids)
            .map(|(lcp, _)| lcp)
    }

    /// Records a lightweight domain-scoped prompt token sequence for future LCP boundary discovery.
    #[allow(dead_code)]
    pub(crate) fn record_prompt_history(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: &[u32],
    ) {
        let keep_len = tokens.len().min(MAX_RECENT_PROMPT_TOKENS);
        if keep_len < MIN_PREFIX_MATCH_LEN {
            return;
        }
        let slice = &tokens[..keep_len];
        self.tick = self.tick.saturating_add(1);
        let now = self.tick;
        if let Some(existing) = self.recent_prompts.iter_mut().find(|h| {
            h.domain_id == domain_id && h.context_digest == context_digest && h.tokens == slice
        }) {
            existing.last_use_tick = now;
            return;
        }
        if self.recent_prompts.len() >= MAX_RECENT_PROMPT_HISTORIES {
            if let Some((oldest_idx, _)) = self
                .recent_prompts
                .iter()
                .enumerate()
                .min_by_key(|(_, h)| h.last_use_tick)
            {
                let mut removed = self.recent_prompts.swap_remove(oldest_idx);
                removed.tokens.fill(0);
            }
        }
        self.recent_prompts.push(RecentPromptHistory {
            domain_id,
            context_digest,
            tokens: slice.to_vec(),
            last_use_tick: now,
        });
    }

    /// Counts how many other pinned entries in `(domain_id, context_digest)` are proper prefixes
    /// (length `>= MIN_PREFIX_MATCH_LEN`) of `tokens`.
    fn pinned_prefix_depth(
        &self,
        domain_id: u64,
        context_digest: &str,
        tokens: &[u32],
        skip_idx: Option<usize>,
    ) -> usize {
        self.entries
            .iter()
            .enumerate()
            .filter(|&(idx, p)| {
                skip_idx != Some(idx)
                    && p.is_pinned_boundary
                    && p.domain_id == domain_id
                    && p.context_digest == context_digest
                    && p.tokens.len() >= MIN_PREFIX_MATCH_LEN
                    && tokens.len() > p.tokens.len()
                    && tokens.starts_with(&p.tokens)
            })
            .count()
    }

    /// Maps `(is_pinned_boundary, pinned_prefix_depth, hit_count)` to an eviction protection tier
    /// (`0` evicted first, `6` protected strongest):
    /// - `0`: ephemeral full-prompt leaf (`!is_pinned_boundary`)
    /// - `1`: unhit deep rolling-context extension (`depth >= 2, hit == 0`)
    /// - `2`: unhit first-level extension (`depth == 1, hit == 0`)
    /// - `3`: hit deep rolling-context extension (`depth >= 2, hit >= 1`)
    /// - `4`: proven first-level shared prefix (`depth == 1, hit >= 1`, e.g., `[context]` header)
    /// - `5`: distinct new direction/session root (`depth == 0, hit == 0`)
    /// - `6`: proven distinct direction/session root (`depth == 0, hit >= 1`)
    const fn eviction_tier(is_pinned: bool, depth: usize, hit_count: u64) -> u8 {
        if !is_pinned {
            return 0;
        }
        match (depth, hit_count > 0) {
            (0, true) => 6,
            (0, false) => 5,
            (1, true) => 4,
            (_, true) => 3,
            (1, false) => 2,
            (_, false) => 1,
        }
    }

    fn current_tiers(&self) -> Vec<u8> {
        self.entries
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                let depth = if e.is_pinned_boundary {
                    self.pinned_prefix_depth(e.domain_id, &e.context_digest, &e.tokens, Some(idx))
                } else {
                    0
                };
                Self::eviction_tier(e.is_pinned_boundary, depth, e.hit_count)
            })
            .collect()
    }

    /// Prefix-depth-aware root-protected LRU eviction.
    ///
    /// Returns `true` when space and byte budget were secured for the incoming entry, or `false`
    /// (without evicting any protected entries) when admitting `incoming_tier` would violate root
    /// or proven-prefix protection.
    fn evict_if_needed(&mut self, incoming_bytes: usize, incoming_tier: u8) -> bool {
        if self.entries.len() < self.max_entries
            && self.total_bytes.saturating_add(incoming_bytes) <= self.max_bytes
        {
            return true;
        }

        // Pre-check atomically whether enough lower-or-equal evictable entries exist before
        // evicting anything, preventing partial evictions when an incoming snapshot cannot fit.
        let initial_tiers = self.current_tiers();
        let initial_t0 = initial_tiers.iter().filter(|&&t| t == 0).count();
        let initial_t12 = initial_tiers.iter().filter(|&&t| t == 1 || t == 2).count();
        let max_evictable = match incoming_tier {
            0 => {
                if initial_t0 == 0 && initial_t12 >= 1 {
                    2
                } else {
                    0
                }
            }
            1 | 2 => 2,
            3 => 3,
            4 => 4,
            _ => 6,
        };
        let mut protected_count = 0_usize;
        let mut protected_bytes = 0_usize;
        for (idx, &t) in initial_tiers.iter().enumerate() {
            if t > max_evictable {
                protected_count += 1;
                protected_bytes = protected_bytes.saturating_add(self.entries[idx].snapshot_bytes);
            }
        }
        if protected_count >= self.max_entries
            || protected_bytes.saturating_add(incoming_bytes) > self.max_bytes
        {
            return false;
        }

        while self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes
        {
            let tiers = self.current_tiers();
            let t0_count = tiers.iter().filter(|&&t| t == 0).count();
            let t12_count = tiers.iter().filter(|&&t| t == 1 || t == 2).count();
            let allow_tier = |t: u8| -> bool {
                match incoming_tier {
                    0 => t == 0 || (t0_count == 0 && t12_count >= 1 && (t == 1 || t == 2)),
                    1 | 2 => t <= 2 && !(t == 0 && t0_count <= 1 && t12_count >= 1),
                    3 => t <= 3,
                    4 => t <= 4,
                    _ => true,
                }
            };
            let evict_idx = self
                .entries
                .iter()
                .enumerate()
                .filter(|&(idx, _)| allow_tier(tiers[idx]))
                .min_by_key(|&(idx, e)| (tiers[idx], e.last_use_tick))
                .map(|(idx, _)| idx);
            let Some(idx) = evict_idx else {
                return false;
            };
            let mut evicted = self.entries.swap_remove(idx);
            self.total_bytes = self.total_bytes.saturating_sub(evicted.snapshot_bytes);
            evicted.snapshot.zeroize_snapshot();
        }
        true
    }

    /// Inserts an ephemeral (non-pinned) snapshot into the bounded LRU cache, evicting and
    /// zeroizing entries until both `max_entries` and `max_bytes` constraints are satisfied.
    #[allow(dead_code)]
    pub(crate) fn insert(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: Vec<u32>,
        prev_tokens_tail: Vec<u32>,
        snapshot: S,
    ) {
        self.insert_internal(
            domain_id,
            context_digest,
            tokens,
            prev_tokens_tail,
            snapshot,
            false,
            0,
        );
    }

    /// Inserts a promoted shared LCP prefix boundary (already proven across `>= 2` requests)
    /// into the bounded LRU cache with initial `hit_count = 1` so directional base roots and
    /// shared `[context]` headers immediately enter root/proven protection tiers.
    #[allow(dead_code)]
    pub(crate) fn insert_promoted_lcp(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: Vec<u32>,
        prev_tokens_tail: Vec<u32>,
        snapshot: S,
    ) {
        self.insert_internal(
            domain_id,
            context_digest,
            tokens,
            prev_tokens_tail,
            snapshot,
            true,
            1,
        );
    }

    /// Inserts a snapshot into the bounded LRU cache with explicit pinned-boundary priority.
    ///
    /// Pinned boundary entries (`is_pinned_boundary = true`, e.g., system prompt or turn
    /// boundaries) are protected by prefix-depth-aware LRU eviction so alternating voice/chat
    /// directions and rolling-context bursts never evict distinct direction base roots.
    pub(crate) fn insert_with_priority(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: Vec<u32>,
        prev_tokens_tail: Vec<u32>,
        snapshot: S,
        is_pinned_boundary: bool,
    ) {
        self.insert_internal(
            domain_id,
            context_digest,
            tokens,
            prev_tokens_tail,
            snapshot,
            is_pinned_boundary,
            0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_internal(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: Vec<u32>,
        prev_tokens_tail: Vec<u32>,
        mut snapshot: S,
        is_pinned_boundary: bool,
        initial_hits: u64,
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
        // Preserve pinned status and hit count if the exact prefix was already cached.
        let (effective_pinned, effective_hits) = if let Some(pos) =
            self.entries.iter().position(|e| {
                e.domain_id == domain_id && e.context_digest == context_digest && e.tokens == tokens
            }) {
            let mut old = self.entries.swap_remove(pos);
            let was_pinned = old.is_pinned_boundary;
            let prev_hits = old.hit_count;
            self.total_bytes = self.total_bytes.saturating_sub(old.snapshot_bytes);
            old.snapshot.zeroize_snapshot();
            (
                is_pinned_boundary || was_pinned,
                prev_hits.max(initial_hits),
            )
        } else {
            (is_pinned_boundary, initial_hits)
        };

        // When promoting a substantial shared LCP root (e.g., 372 tokens), supersede any
        // near-duplicate pinned entry within `<= 4` tokens (e.g., 374-token `<turn|>\n` from a
        // no-context turn) so redundant 1-4 token suffixes never consume extra Tier-4 slots.
        if initial_hits > 0 && effective_pinned {
            let mut idx = 0_usize;
            while idx < self.entries.len() {
                let near_dup = {
                    let e = &self.entries[idx];
                    e.is_pinned_boundary
                        && e.domain_id == domain_id
                        && e.context_digest == context_digest
                        && e.tokens.len() > tokens.len()
                        && e.tokens.len() <= tokens.len().saturating_add(4)
                        && e.tokens.starts_with(&tokens)
                };
                if near_dup {
                    let mut removed = self.entries.swap_remove(idx);
                    self.total_bytes = self.total_bytes.saturating_sub(removed.snapshot_bytes);
                    removed.snapshot.zeroize_snapshot();
                } else {
                    idx += 1;
                }
            }
        }

        let incoming_depth = if effective_pinned {
            self.pinned_prefix_depth(domain_id, &context_digest, &tokens, None)
        } else {
            0
        };
        let incoming_tier = Self::eviction_tier(effective_pinned, incoming_depth, effective_hits);

        if !self.evict_if_needed(snap_bytes, incoming_tier) {
            snapshot.zeroize_snapshot();
            return;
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
            is_pinned_boundary: effective_pinned,
            hit_count: effective_hits,
        });
    }
}

impl<S: PrefixSnapshotHandle> Drop for BoundedPrefixLruCache<S> {
    fn drop(&mut self) {
        for entry in &mut self.entries {
            entry.snapshot.zeroize_snapshot();
        }
        for hist in &mut self.recent_prompts {
            hist.tokens.fill(0);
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

    #[test]
    fn voice_dual_prefix_bidirectional_alternating_never_evicts_either_system_prompt() {
        assert_eq!(MAX_PREFIX_SNAPSHOTS, 16);
        assert_eq!(parse_prefix_cache_slots("0"), Some(2));
        assert_eq!(parse_prefix_cache_slots("1"), Some(2));
        assert_eq!(parse_prefix_cache_slots("12"), Some(12));
        assert_eq!(parse_prefix_cache_slots("999"), Some(64));
        assert_eq!(parse_prefix_cache_slots("invalid"), None);

        let mut cache: BoundedPrefixLruCache<TrackedSnap> =
            BoundedPrefixLruCache::with_limits(MAX_PREFIX_SNAPSHOTS, 1024 * 1024);

        // Outgoing zh->en fixed system prompt (200 tokens) and Incoming en->zh (220 tokens).
        let sys_zh_en: Vec<u32> = (1_000..1_200).collect();
        let sys_en_zh: Vec<u32> = (2_000..2_220).collect();
        assert_eq!(sys_zh_en.len(), 200);
        assert_eq!(sys_en_zh.len(), 220);

        let mut sys_zh_en_zeroized: Option<Arc<AtomicBool>> = None;
        let mut sys_en_zh_zeroized: Option<Arc<AtomicBool>> = None;
        let mut warm_hits = 0_usize;

        // Alternate across 30 unique user utterances (turns 0..30).
        // Turn 0 is cold zh->en, Turn 1 is cold en->zh, Turns 2..30 (28 turns) MUST all hit L1!
        for turn in 0..30_usize {
            let is_outgoing = turn % 2 == 0;
            let (sys_prompt, expected_len, tag) = if is_outgoing {
                (&sys_zh_en, 200_usize, 11_u8)
            } else {
                (&sys_en_zh, 220_usize, 22_u8)
            };

            let mut full_prompt = sys_prompt.clone();
            let utt_base = 50_000_u32 + (turn as u32) * 100;
            full_prompt.extend(utt_base..(utt_base + 24));
            let leaf_prefix = full_prompt[..full_prompt.len() - 1].to_vec();

            let hit = cache.find_best_prefix(7, "voice-ctx-v1", &full_prompt);
            if turn < 2 {
                assert!(hit.is_none(), "initial cold turn {turn} should miss");
                let (sys_snap, sys_z) = TrackedSnap::new(tag, 4_096);
                if is_outgoing {
                    sys_zh_en_zeroized = Some(sys_z);
                } else {
                    sys_en_zh_zeroized = Some(sys_z);
                }
                cache.insert_with_priority(
                    7,
                    "voice-ctx-v1".into(),
                    sys_prompt.clone(),
                    sys_prompt[sys_prompt.len() - 4..].to_vec(),
                    sys_snap,
                    true,
                );
            } else {
                let (snap, _tail, matched) = hit.unwrap();
                assert_eq!(
                    matched, expected_len,
                    "warm alternating turn {turn} must hit exact system prompt boundary"
                );
                assert_eq!(snap.payload[0], tag);
                warm_hits += 1;
            }

            // Every utterance also inserts an ephemeral full-prompt leaf snapshot.
            let (leaf_snap, _leaf_z) = TrackedSnap::new(99, 4_608);
            cache.insert_with_priority(
                7,
                "voice-ctx-v1".into(),
                leaf_prefix.clone(),
                leaf_prefix[leaf_prefix.len() - 4..].to_vec(),
                leaf_snap,
                false,
            );
            assert!(cache.len() <= MAX_PREFIX_SNAPSHOTS);
        }

        assert_eq!(warm_hits, 28, "all 28 alternating warm turns must hit L1");
        assert!(
            !sys_zh_en_zeroized.unwrap().load(Ordering::SeqCst),
            "zh->en pinned system prompt must NEVER be evicted"
        );
        assert!(
            !sys_en_zh_zeroized.unwrap().load(Ordering::SeqCst),
            "en->zh pinned system prompt must NEVER be evicted"
        );
    }

    #[test]
    fn voice_dual_prefix_byte_budget_evicts_ephemeral_leaves_before_pinned_system_boundaries() {
        // Tight byte budget: fits 2 pinned system prompts (400 + 400 = 800) + 1 leaf (350) = 1150 <= 1200,
        // but CANNOT fit 2 leaves at the same time (800 + 350 + 350 = 1500 > 1200).
        let mut cache: BoundedPrefixLruCache<TrackedSnap> =
            BoundedPrefixLruCache::with_limits(8, 1_200);

        let sys_a: Vec<u32> = (100..300).collect();
        let sys_b: Vec<u32> = (500..720).collect();
        let (sa, za) = TrackedSnap::new(1, 400);
        let (sb, zb) = TrackedSnap::new(2, 400);
        cache.insert_with_priority(1, "voice".into(), sys_a.clone(), vec![299], sa, true);
        cache.insert_with_priority(1, "voice".into(), sys_b.clone(), vec![719], sb, true);
        assert_eq!(cache.total_bytes(), 800);

        // Insert 10 consecutive ephemeral leaves (350 bytes each). Each new leaf MUST evict
        // the previous ephemeral leaf while BOTH pinned system prompts remain resident.
        let mut leaf_flags = Vec::new();
        for i in 0..10_u32 {
            let mut leaf = if i % 2 == 0 {
                sys_a.clone()
            } else {
                sys_b.clone()
            };
            leaf.extend((9_000 + i * 32)..(9_020 + i * 32));
            let (sl, zl) = TrackedSnap::new(50 + i as u8, 350);
            leaf_flags.push(zl);
            cache.insert_with_priority(1, "voice".into(), leaf, vec![1], sl, false);

            assert!(!za.load(Ordering::SeqCst), "pinned sys_a evicted at i={i}");
            assert!(!zb.load(Ordering::SeqCst), "pinned sys_b evicted at i={i}");
            assert_eq!(cache.len(), 3);
            assert_eq!(cache.total_bytes(), 1_150);
        }

        // First 9 leaves were evicted and zeroized; only the 10th leaf remains alongside A and B.
        for (idx, flag) in leaf_flags[..9].iter().enumerate() {
            assert!(
                flag.load(Ordering::SeqCst),
                "older ephemeral leaf {idx} must be evicted and zeroized"
            );
        }
        assert!(!leaf_flags[9].load(Ordering::SeqCst));

        // Verify both pinned system prompts still hit cleanly.
        let mut qa = sys_a.clone();
        qa.push(99_999);
        let mut qb = sys_b.clone();
        qb.push(99_999);
        assert_eq!(cache.find_best_prefix(1, "voice", &qa).unwrap().2, 200);
        assert_eq!(cache.find_best_prefix(1, "voice", &qb).unwrap().2, 220);
    }

    #[test]
    fn voice_cancel_flag_helper_works() {
        let default_opts = Qwen4GenerateOptions::new(32, 0.0);
        assert!(!default_opts.is_cancelled());
        assert!(default_opts.shared_prefix_hint.is_none());
        assert!(default_opts.cancel.is_none());

        let flag = Arc::new(AtomicBool::new(false));
        let opts = Qwen4GenerateOptions::new(32, 0.0)
            .with_shared_prefix_hint("<|im_start|>system\nTranslate zh->en.<|im_end|>\n")
            .with_cancel_flag(Arc::clone(&flag));
        assert_eq!(
            opts.shared_prefix_hint.as_deref(),
            Some("<|im_start|>system\nTranslate zh->en.<|im_end|>\n")
        );
        assert!(!opts.is_cancelled());

        // Transitioning the shared AtomicBool must be reflected immediately across clones.
        let cloned = opts.clone();
        flag.store(true, Ordering::Release);
        assert!(opts.is_cancelled());
        assert!(cloned.is_cancelled());

        flag.store(false, Ordering::Release);
        assert!(!opts.is_cancelled());
    }

    struct StubTurnTokenizer {
        eos_id: u32,
        im_end_id: u32,
        turn_end_id: u32,
    }

    impl Tokenizer for StubTurnTokenizer {
        fn vocab_size(&self) -> usize {
            512
        }

        fn eos_token(&self) -> tensvode_core_types::TokenId {
            tensvode_core_types::TokenId(self.eos_id)
        }

        fn bos_token(&self) -> Option<tensvode_core_types::TokenId> {
            None
        }

        fn encode_bytes(
            &self,
            raw: &[u8],
            _as_utf8_text: Option<&str>,
        ) -> tensvode_core_error::CoreResult<tensvode_core_traits::EncodedInput> {
            let mut tokens = Vec::new();
            let mut pos = 0_usize;
            while pos < raw.len() {
                if raw[pos..].starts_with(b"<|im_end|>") {
                    tokens.push(tensvode_core_types::TokenId(self.im_end_id));
                    pos += b"<|im_end|>".len();
                } else if raw[pos..].starts_with(b"<turn|>") {
                    tokens.push(tensvode_core_types::TokenId(self.turn_end_id));
                    pos += b"<turn|>".len();
                } else {
                    tokens.push(tensvode_core_types::TokenId(u32::from(raw[pos])));
                    pos += 1;
                }
            }
            Ok(tensvode_core_traits::EncodedInput {
                tokens,
                byte_spans: Vec::new(),
            })
        }

        fn token_bytes(
            &self,
            token: tensvode_core_types::TokenId,
        ) -> tensvode_core_error::CoreResult<&[u8]> {
            if token.0 == self.eos_id || token.0 == self.im_end_id || token.0 == self.turn_end_id {
                return Ok(&[]);
            }
            Ok(b"x")
        }

        fn decode_batch_lossy(
            &self,
            _tokens: &[tensvode_core_types::TokenId],
        ) -> tensvode_core_error::CoreResult<String> {
            Ok(String::new())
        }

        fn semantic_digest_64(&self) -> u64 {
            0x42
        }
    }

    #[test]
    fn voice_pinned_boundary_collector_detects_im_end_gemma4_turn_end_and_hint() {
        let tok = StubTurnTokenizer {
            eos_id: 256,
            im_end_id: 257,
            turn_end_id: 258,
        };

        // Gemma 4 `<turn|>` boundary + explicit `shared_prefix_hint` with trailing newline.
        let gemma_sys = "<|turn>system\nTranslate zh to en accurately.<turn|>\n";
        let gemma_prompt = format!("{gemma_sys}<|turn>user\nNi hao<turn|>\n<|turn>model\n");
        let gemma_ids: Vec<u32> = tok
            .encode_bytes(gemma_prompt.as_bytes(), Some(&gemma_prompt))
            .unwrap()
            .tokens
            .iter()
            .map(|t| t.0)
            .collect();
        let gemma_hint_len = tok
            .encode_bytes(gemma_sys.as_bytes(), Some(gemma_sys))
            .unwrap()
            .tokens
            .len();
        let gemma_opts = Qwen4GenerateOptions::new(32, 0.0).with_shared_prefix_hint(gemma_sys);
        let gemma_bounds = collect_pinned_prefix_boundaries(&gemma_ids, &tok, &gemma_opts, None);
        assert!(
            gemma_bounds.contains(&(gemma_hint_len - 1)),
            "must detect Gemma 4 <turn|> boundary, got {gemma_bounds:?}"
        );
        assert!(
            gemma_bounds.contains(&gemma_hint_len),
            "must detect exact shared_prefix_hint boundary, got {gemma_bounds:?}"
        );

        // Qwen4 `<|im_end|>` boundary when distinct from EOS token.
        let qwen_sys = "<|im_start|>system\nTranslate en to zh cleanly.<|im_end|>\n";
        let qwen_prompt = format!("{qwen_sys}<|im_start|>user\nHello<|im_end|>\n");
        let qwen_ids: Vec<u32> = tok
            .encode_bytes(qwen_prompt.as_bytes(), Some(&qwen_prompt))
            .unwrap()
            .tokens
            .iter()
            .map(|t| t.0)
            .collect();
        let qwen_hint_len = tok
            .encode_bytes(qwen_sys.as_bytes(), Some(qwen_sys))
            .unwrap()
            .tokens
            .len();
        let qwen_opts = Qwen4GenerateOptions::new(32, 0.0).with_shared_prefix_hint(qwen_sys);
        let qwen_bounds =
            collect_pinned_prefix_boundaries(&qwen_ids, &tok, &qwen_opts, Some(qwen_hint_len + 3));
        assert!(qwen_bounds.contains(&(qwen_hint_len - 1)));
        assert!(qwen_bounds.contains(&qwen_hint_len));
        assert!(qwen_bounds.contains(&(qwen_hint_len + 3)));
    }

    #[test]
    fn token_level_lcp_reuses_and_pins_rolling_context_dual_directions_with_domain_isolation() {
        let mut cache: BoundedPrefixLruCache<TrackedSnap> =
            BoundedPrefixLruCache::with_limits(8, 64 * 1024 * 1024);

        let fixed_zh: Vec<u32> = (1000..1255).collect();
        let fixed_en: Vec<u32> = (2000..2255).collect();

        let make_turn = |fixed: &[u32], turn_id: u32| -> Vec<u32> {
            let mut v = fixed.to_vec();
            // 50 rolling context tokens at the tail of system prompt + 20 user tokens.
            for i in 0..50_u32 {
                v.push(10_000 + turn_id * 100 + i);
            }
            for i in 0..20_u32 {
                v.push(50_000 + turn_id * 100 + i);
            }
            v
        };

        // Turn 1 (zh->en) & Turn 2 (en->zh): cold misses; store full 305-tok system boundaries.
        let p_zh_1 = make_turn(&fixed_zh, 1);
        let p_en_1 = make_turn(&fixed_en, 1);
        assert!(
            cache
                .find_best_prefix_lcp(1, "ctx-a", &p_zh_1, |_, _| true)
                .is_none()
        );
        let (s_zh_1, _) = TrackedSnap::new(1, 4096);
        cache.insert_with_priority(
            1,
            "ctx-a".to_string(),
            p_zh_1[..305].to_vec(),
            Vec::new(),
            s_zh_1,
            true,
        );
        cache.record_prompt_history(1, "ctx-a".to_string(), &p_zh_1[..p_zh_1.len() - 1]);

        let (s_en_1, _) = TrackedSnap::new(2, 4096);
        cache.insert_with_priority(
            1,
            "ctx-a".to_string(),
            p_en_1[..305].to_vec(),
            Vec::new(),
            s_en_1,
            true,
        );
        cache.record_prompt_history(1, "ctx-a".to_string(), &p_en_1[..p_en_1.len() - 1]);

        // Cross-tenant domain 2 and stale context "ctx-b" MUST NOT see or discover domain 1 LCP.
        let p_zh_2 = make_turn(&fixed_zh, 2);
        assert!(
            cache
                .find_best_prefix_lcp(2, "ctx-a", &p_zh_2, |_, _| true)
                .is_none()
        );
        assert!(cache.discover_lcp_boundary(2, "ctx-a", &p_zh_2).is_none());
        assert!(
            cache
                .find_best_prefix_lcp(1, "ctx-b", &p_zh_2, |_, _| true)
                .is_none()
        );
        assert!(cache.discover_lcp_boundary(1, "ctx-b", &p_zh_2).is_none());

        // Wrapped SWA / recurrent GDN (`can_partial_slice == false`) refuses partial slice
        // while `discover_lcp_boundary` still discovers the exact 255-token shared boundary.
        assert!(
            cache
                .find_best_prefix_lcp(1, "ctx-a", &p_zh_2, |_, _| false)
                .is_none()
        );
        assert_eq!(cache.discover_lcp_boundary(1, "ctx-a", &p_zh_2), Some(255));

        // Unwrapped pure-attention partial-slice (`can_partial_slice == true`): Turn 2 IMMEDIATELY
        // hits `lcp == 255` with `is_exact == false`, then promotes a pinned 255-tok snapshot.
        let (_, _, lcp, is_exact) = cache
            .find_best_prefix_lcp(1, "ctx-a", &p_zh_2, |_, _| true)
            .unwrap();
        assert_eq!(lcp, 255);
        assert!(!is_exact);
        let (pin_zh, pin_zh_zero) = TrackedSnap::new(11, 2048);
        cache.insert_with_priority(
            1,
            "ctx-a".to_string(),
            p_zh_2[..255].to_vec(),
            Vec::new(),
            pin_zh,
            true,
        );

        let p_en_2 = make_turn(&fixed_en, 2);
        let (_, _, lcp_en, is_exact_en) = cache
            .find_best_prefix_lcp(1, "ctx-a", &p_en_2, |_, _| true)
            .unwrap();
        assert_eq!(lcp_en, 255);
        assert!(!is_exact_en);
        let (pin_en, pin_en_zero) = TrackedSnap::new(12, 2048);
        cache.insert_with_priority(
            1,
            "ctx-a".to_string(),
            p_en_2[..255].to_vec(),
            Vec::new(),
            pin_en,
            true,
        );

        // Alternate 20 rolling-context turns in BOTH directions: every single turn hits exact
        // 255-token pinned snapshots (never mutually evicted even under 8-slot capacity pressure).
        for turn in 3..=22_u32 {
            for fixed in [&fixed_zh, &fixed_en] {
                let p = make_turn(fixed, turn);
                let (_, _, hit_len, exact) = cache
                    .find_best_prefix_lcp(1, "ctx-a", &p, |_, _| true)
                    .unwrap();
                assert_eq!(hit_len, 255, "turn {turn} lost pinned LCP");
                assert!(exact, "turn {turn} should prefer exact pinned 255 snapshot");
                let (sys_snap, _) = TrackedSnap::new((turn & 0xFF) as u8, 4096);
                cache.insert_with_priority(
                    1,
                    "ctx-a".to_string(),
                    p[..305].to_vec(),
                    Vec::new(),
                    sys_snap,
                    true,
                );
            }
        }
        assert!(!pin_zh_zero.load(Ordering::SeqCst));
        assert!(!pin_en_zero.load(Ordering::SeqCst));
    }

    #[test]
    fn voice_bidirectional_rolling_context_switches_never_degrade_to_26_token_intro() {
        // Verify helper guards against trivial cross-direction intro pinning and tight cluster bloat.
        assert!(!is_substantial_lcp(26, 372));
        assert!(!is_substantial_lcp(26, 441));
        assert!(!is_substantial_lcp(70, 400));
        assert!(is_substantial_lcp(372, 374));
        assert!(is_substantial_lcp(441, 466));
        assert!(is_substantial_lcp(20, 28));
        assert!(is_substantial_lcp(128, 10_000));
        assert_eq!(
            prune_pinned_boundaries(&[372, 373, 374, 466, 467], Some(467), Some(372)),
            vec![372, 467]
        );
        assert_eq!(
            prune_pinned_boundaries(&[373, 374], Some(374), None),
            vec![374]
        );

        let mut cache: BoundedPrefixLruCache<TrackedSnap> =
            BoundedPrefixLruCache::with_limits(MAX_PREFIX_SNAPSHOTS, 512 * 1024 * 1024);

        // Exact Voice Gemma 4 translate_gemma4.txt topology:
        // - [0..26]: shared intro identical for BOTH directions
        // - [26..372]: directional rules + examples (372 tokens total)
        // - [372..442] (Out) / [372..441] (In): fixed [context] header
        // - rolling {pairs} + <turn|> + \n + user <source>...</source> (~485-500 tokens total)
        let shared_intro: Vec<u32> = (1..=26).collect();
        let mut base_out = shared_intro.clone();
        base_out.extend(1_000..1_346);
        assert_eq!(base_out.len(), 372);
        let mut base_in = shared_intro;
        base_in.extend(2_000..2_346);
        assert_eq!(base_in.len(), 372);

        let mut ctx_hdr_out = base_out.clone();
        ctx_hdr_out.extend(3_000..3_070);
        assert_eq!(ctx_hdr_out.len(), 442);
        let mut ctx_hdr_in = base_in.clone();
        ctx_hdr_in.extend(4_000..4_069);
        assert_eq!(ctx_hdr_in.len(), 441);

        let build_prompt = |is_out: bool, with_ctx: bool, turn_id: u32| -> (Vec<u32>, usize) {
            let mut p = if with_ctx {
                if is_out {
                    ctx_hdr_out.clone()
                } else {
                    ctx_hdr_in.clone()
                }
            } else if is_out {
                base_out.clone()
            } else {
                base_in.clone()
            };
            if with_ctx {
                let base_tok = 20_000 + turn_id * 100;
                p.extend(base_tok..(base_tok + 24));
            }
            p.push(106); // <turn|>
            p.push(107); // \n (shared_prefix_hint boundary)
            let hint_boundary = p.len();
            let user_tok = 80_000 + turn_id * 100;
            p.extend(user_tok..(user_tok + 20));
            (p, hint_boundary)
        };

        // Simulates exact Gemma4MetalDriver::generate prefix cache lifecycle.
        let mut run_req = |prompt: &[u32], hint_boundary: usize| -> usize {
            let prefix_len_total = prompt.len() - 1;
            let substantial_lcp = cache
                .discover_lcp_boundary_with_ref_len(7, "gemma4-voice", prompt)
                .and_then(|(lcp, ref_len)| is_substantial_lcp(lcp, ref_len).then_some(lcp));
            let mut raw = vec![hint_boundary - 1, hint_boundary];
            if let Some(lcp) = substantial_lcp {
                raw.push(lcp);
            }
            let pinned = prune_pinned_boundaries(&raw, Some(hint_boundary), substantial_lcp);

            let (restored, promoted) = if let Some((snap, _, matched, is_exact)) =
                cache.find_best_prefix_lcp(7, "gemma4-voice", prompt, |_, _| true)
            {
                let snap_len = snap.reported_bytes; // store token len in reported_bytes
                (matched, !is_exact && is_substantial_lcp(matched, snap_len))
            } else {
                (0, false)
            };
            if promoted {
                let (s, _) = TrackedSnap::new(1, restored);
                cache.insert_promoted_lcp(
                    7,
                    "gemma4-voice".into(),
                    prompt[..restored].to_vec(),
                    Vec::new(),
                    s,
                );
            }
            cache.record_prompt_history(7, "gemma4-voice".into(), &prompt[..prefix_len_total]);
            let mut last_cap = restored;
            for b in pinned {
                if b > restored && b <= prefix_len_total {
                    let (s, _) = TrackedSnap::new(2, b);
                    if substantial_lcp == Some(b) {
                        cache.insert_promoted_lcp(
                            7,
                            "gemma4-voice".into(),
                            prompt[..b].to_vec(),
                            Vec::new(),
                            s,
                        );
                    } else {
                        cache.insert_with_priority(
                            7,
                            "gemma4-voice".into(),
                            prompt[..b].to_vec(),
                            Vec::new(),
                            s,
                            true,
                        );
                    }
                    last_cap = b;
                }
            }
            if prefix_len_total > last_cap {
                let (s, _) = TrackedSnap::new(3, prefix_len_total);
                cache.insert_with_priority(
                    7,
                    "gemma4-voice".into(),
                    prompt[..prefix_len_total].to_vec(),
                    Vec::new(),
                    s,
                    false,
                );
            }
            assert!(cache.len() <= MAX_PREFIX_SNAPSHOTS);
            restored
        };

        // 1. Out cold (no ctx) -> Out with ctx -> Out with ctx (establishes 372_Out & 442_Out)
        let (p1, h1) = build_prompt(true, false, 1);
        assert_eq!(run_req(&p1, h1), 0);
        let (p2, h2) = build_prompt(true, true, 2);
        assert_eq!(run_req(&p2, h2), 372);
        let (p3, h3) = build_prompt(true, true, 3);
        assert_eq!(run_req(&p3, h3), 442);

        // 2. First-ever In turn (no ctx): only 26-token shared intro exists; MUST NOT pin 26!
        let (p4, h4) = build_prompt(false, false, 4);
        assert_eq!(run_req(&p4, h4), 26);

        // 3. Long 20-turn Out monologue with changing rolling contexts: EVERY turn hits 442!
        for t in 5..25_u32 {
            let (p, h) = build_prompt(true, true, t);
            assert_eq!(
                run_req(&p, h),
                442,
                "Out burst turn {t} must keep hitting 442"
            );
        }

        // 4. Switch to In WITH rolling context after 20 Out turns: MUST hit >= 372 (NEVER 26!)
        let (p25, h25) = build_prompt(false, true, 25);
        assert_eq!(run_req(&p25, h25), 372);
        // Second In turn with different rolling context: promotes & hits 441!
        let (p26, h26) = build_prompt(false, true, 26);
        assert_eq!(run_req(&p26, h26), 441);

        // 5. Long 20-turn In monologue with changing rolling contexts: EVERY turn hits 441!
        for t in 27..47_u32 {
            let (p, h) = build_prompt(false, true, t);
            assert_eq!(
                run_req(&p, h),
                441,
                "In burst turn {t} must keep hitting 441"
            );
        }

        // 6. Switch back to Out WITH context: MUST hit 442 directly (NEVER 26!)
        let (p47, h47) = build_prompt(true, true, 47);
        assert_eq!(run_req(&p47, h47), 442);
        // Switch back to Out WITHOUT context & In WITHOUT context: BOTH hit >= 372 (exact 372 or full 374)!
        let (p48, h48) = build_prompt(true, false, 48);
        assert!(run_req(&p48, h48) >= 372);
        let (p49, h49) = build_prompt(false, false, 49);
        assert!(run_req(&p49, h49) >= 372);

        // 7. Interleave 4-turn Voice Assistant chat (different 60-tok system prompt):
        //    ephemeral leaf reuse MUST work AND both translation directions MUST survive!
        let mut assist: Vec<u32> = (9_000..9_060).collect();
        let assist_hint = assist.len();
        assist.extend(9_100..9_197); // 157 tokens
        assert_eq!(run_req(&assist, assist_hint), 0);
        assist.extend(9_200..9_236); // 193 tokens
        assert_eq!(run_req(&assist, assist_hint), 156);
        assist.extend(9_300..9_338); // 231 tokens
        assert_eq!(run_req(&assist, assist_hint), 192);
        assist.extend(9_400..9_435); // 266 tokens
        assert_eq!(run_req(&assist, assist_hint), 230);

        // 8. Return to BOTH translation directions after interleaved chat: STILL hit 442 & 441!
        let (p50, h50) = build_prompt(true, true, 50);
        assert_eq!(run_req(&p50, h50), 442);
        let (p51, h51) = build_prompt(false, true, 51);
        assert_eq!(run_req(&p51, h51), 441);

        // 9. Extreme 2-slot capacity test (`TV_PREFIX_CACHE_SLOTS=2`): ephemeral leaves and
        //    rolling extensions must NEVER evict the two distinct direction base roots!
        let mut tiny: BoundedPrefixLruCache<TrackedSnap> =
            BoundedPrefixLruCache::with_limits(2, 64 * 1024 * 1024);
        let (s_out, z_out) = TrackedSnap::new(1, 372);
        let (s_in, z_in) = TrackedSnap::new(2, 372);
        tiny.insert_promoted_lcp(7, "tiny".into(), base_out.clone(), Vec::new(), s_out);
        tiny.insert_promoted_lcp(7, "tiny".into(), base_in.clone(), Vec::new(), s_in);
        for t in 1..=10_u32 {
            let (p, h) = build_prompt(t % 2 == 0, true, t);
            let (s_ext, z_ext) = TrackedSnap::new(3, h);
            tiny.insert_with_priority(7, "tiny".into(), p[..h].to_vec(), Vec::new(), s_ext, true);
            assert!(
                z_ext.load(Ordering::SeqCst),
                "unhit rolling ext must not evict root in 2-slot cache"
            );
            let (s_leaf, z_leaf) = TrackedSnap::new(4, p.len() - 1);
            tiny.insert_with_priority(
                7,
                "tiny".into(),
                p[..p.len() - 1].to_vec(),
                Vec::new(),
                s_leaf,
                false,
            );
            assert!(
                z_leaf.load(Ordering::SeqCst),
                "ephemeral leaf must not evict root in 2-slot cache"
            );
            let (_, _, hit_len, exact) = tiny
                .find_best_prefix_lcp(7, "tiny", &p, |_, _| true)
                .unwrap();
            assert_eq!(hit_len, 372);
            assert!(exact);
        }
        assert!(!z_out.load(Ordering::SeqCst));
        assert!(!z_in.load(Ordering::SeqCst));
    }

    #[test]
    fn qwen35_four_direction_rolling_context_never_evicts_roots_or_drops_to_zero() {
        // Simulates Qwen3.5-4B (~50 MiB DeltaNet+FA snapshot) across 4 simultaneous directions
        // (ZH->EN, EN->ZH, ZH->RU, RU->ZH) sharing a 32-token boilerplate intro, with rolling
        // context appended inside the system prompt every round for 8 rounds (32 requests).
        const SNAP_BYTES_50M: usize = 50 * 1024 * 1024;
        let mut cache: BoundedPrefixLruCache<TrackedSnap> = BoundedPrefixLruCache::with_limits(
            MAX_PREFIX_SNAPSHOTS,
            QWEN35_DEFAULT_MAX_PREFIX_CACHE_BYTES,
        );
        let dom = 9_u64;
        let dig = "qwen35-4dir".to_string();
        let intro: Vec<u32> = (10..42).collect(); // 32 shared boilerplate tokens
        let bases: Vec<Vec<u32>> = (0..4_u32)
            .map(|dir| {
                let mut v = intro.clone();
                v.extend((0..82_u32).map(|k| 10_000 + dir * 1_000 + k)); // 114-tok base root
                v
            })
            .collect();

        // Warmup: each of the 4 directions captures its pre-`<|im_end|>` system-body root (114 tok).
        let mut root_zeroized = Vec::new();
        for (dir, base) in bases.iter().enumerate() {
            let (snap, z) = TrackedSnap::new(dir as u8 + 1, SNAP_BYTES_50M);
            root_zeroized.push(z);
            cache.insert_with_priority(dom, dig.clone(), base.clone(), Vec::new(), snap, true);
            cache.record_prompt_history(dom, dig.clone(), base);
        }

        // 8 rounds x 4 directions = 32 rolling-context requests; EVERY SINGLE ONE must hit >= 114!
        let mut sid = 100_u64;
        for round in 0..8_u32 {
            for (dir, base) in bases.iter().enumerate() {
                let mut prompt = base.clone();
                // 40-token rolling context changing every round + 20-token utterance.
                prompt.extend((0..40_u32).map(|k| 50_000 + round * 1_000 + dir as u32 * 100 + k));
                let sys_end = prompt.len();
                prompt.extend((0..20_u32).map(|k| 90_000 + round * 1_000 + dir as u32 * 100 + k));

                let matched = cache
                    .find_best_prefix(dom, &dig, &prompt)
                    .map_or(0, |(_, _, len)| len);
                assert!(
                    matched >= 114,
                    "round={round} dir={dir} dropped to cached={matched} (< 114)"
                );

                // Verify cross-direction 32-tok intro is NOT promoted as substantial LCP.
                let sub = cache
                    .discover_lcp_boundary_with_ref_len(dom, &dig, &prompt)
                    .and_then(|(lcp, ref_len)| is_substantial_lcp(lcp, ref_len).then_some(lcp));
                if let Some(lcp) = sub {
                    assert!(
                        lcp >= 114,
                        "shallow cross-direction intro lcp={lcp} must not be promoted"
                    );
                }
                cache.record_prompt_history(dom, dig.clone(), &prompt[..prompt.len() - 1]);

                // Insert both rolling sys_end (pinned) and full leaf (Tier 0).
                sid += 1;
                let (s_sys, _) = TrackedSnap::new((sid & 0xFF) as u8, SNAP_BYTES_50M);
                cache.insert_with_priority(
                    dom,
                    dig.clone(),
                    prompt[..sys_end].to_vec(),
                    Vec::new(),
                    s_sys,
                    true,
                );
                sid += 1;
                let (s_leaf, _) = TrackedSnap::new((sid & 0xFF) as u8, SNAP_BYTES_50M);
                cache.insert_with_priority(
                    dom,
                    dig.clone(),
                    prompt[..prompt.len() - 1].to_vec(),
                    Vec::new(),
                    s_leaf,
                    false,
                );
                assert!(cache.len() <= MAX_PREFIX_SNAPSHOTS);
                assert!(cache.total_bytes() <= QWEN35_DEFAULT_MAX_PREFIX_CACHE_BYTES);
            }
        }
        for (dir, z) in root_zeroized.iter().enumerate() {
            assert!(
                !z.load(Ordering::SeqCst),
                "direction {dir} root was evicted during 4-stream rolling context!"
            );
        }
    }
}
