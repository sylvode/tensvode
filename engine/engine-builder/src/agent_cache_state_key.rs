//! Multi-turn coding agent generation options, cache isolation/boundary key helpers,
//! decoding penalty/sampling primitives, and tiered GPU+SSD prefix LRU cache state.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use crate::qwen4_ssd_kv_bridge::Qwen4SsdKvBridge;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_core_types::IsolationDomainId;
use tensvode_core_types::TokenId;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_metal_core::{MetalResidentQwen4Session, Qwen4PrefixSnapshot};

/// Default maximum number of GPU hybrid prefix snapshots retained in the LRU cache
/// (overridable via `TV_PREFIX_CACHE_SLOTS`, clamped to `2..=64`).
#[allow(dead_code)]
pub(crate) const MAX_PREFIX_SNAPSHOTS: usize = 16;
/// Minimum contiguous prefix token length eligible for snapshot capture or restore.
#[allow(dead_code)]
pub(crate) const MIN_PREFIX_MATCH_LEN: usize = 16;
/// Maximum prefill tokens processed between cooperative cancellation checks (`~50 ms` cancel).
#[allow(dead_code)]
pub(crate) const PREFILL_CANCEL_CHUNK: usize = 16;
/// Sliding window length (in generated tokens) used for CTRL repetition penalty.
pub(crate) const REP_PENALTY_WINDOW: usize = 64;

/// Returns `true` unless `TV_QWEN4_PREFIX_CACHE=0` is explicitly set.
#[allow(dead_code)]
#[must_use]
pub(crate) fn prefix_cache_enabled() -> bool {
    std::env::var("TV_QWEN4_PREFIX_CACHE").as_deref() != Ok("0")
}

/// Returns `true` when `TV_QWEN4_JSON_GRAMMAR=1` is explicitly set.
#[allow(dead_code)]
#[must_use]
pub(crate) fn json_grammar_enabled() -> bool {
    std::env::var("TV_QWEN4_JSON_GRAMMAR").as_deref() == Ok("1")
}

/// Generation options for `Qwen4ExpGgufEngine::generate_with_options`.
#[derive(Clone, Debug)]
pub struct Qwen4GenerateOptions {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub stop_sequences: Vec<String>,
    pub repetition_penalty: f32,
    pub json_grammar: bool,
    pub json_schema: Option<String>,
    pub think_budget_tokens: Option<usize>,
    /// Explicit per-request tenant isolation domain ID for GPU prefix cache scoping (`TV-26`).
    pub isolation_domain_id: Option<u64>,
    /// Immutable cache context binding `(model_digest, active_snapshot_digest, active_plan_digest)`.
    /// When set, prefix cache entries must match both `isolation_domain_id` and this context digest.
    pub cache_context_digest: Option<String>,
    /// Exact reusable system prompt prefix string supplied by `tv serve` (e.g.,
    /// `<|im_start|>system\n...<|im_end|>\n` or `<|turn>system\n...<turn|>\n`) to pin in L1.
    pub shared_prefix_hint: Option<String>,
    /// Cooperative cancellation flag polled before prefill chunks and decode steps.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Requests exact per-token vocabulary `log_softmax` distributions during decode (`TVQPACK`).
    pub logprobs: bool,
    /// Number of top vocabulary entries (`1..=20`) captured per token when `logprobs == true`.
    pub top_logprobs: usize,
    /// Online ablation flag forcing `writeback_gate` (`alpha = 0.0`) on fused `TVQPACK` models.
    pub disable_writeback: bool,
    /// Optional explicit online `writeback_gate` (`gate_alpha`) override on fused `TVQPACK` models.
    pub writeback_alpha_override: Option<f32>,
}

impl Default for Qwen4GenerateOptions {
    fn default() -> Self {
        Self::new(256, 0.0)
    }
}

impl Qwen4GenerateOptions {
    /// Creates generation options with no stop sequences, penalty `1.0`, and unconstrained mode.
    #[must_use]
    pub fn new(max_tokens: usize, temperature: f32) -> Self {
        Self {
            max_tokens,
            temperature,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            stop_sequences: Vec::new(),
            repetition_penalty: 1.0,
            json_grammar: false,
            json_schema: None,
            think_budget_tokens: None,
            isolation_domain_id: None,
            cache_context_digest: None,
            shared_prefix_hint: None,
            cancel: None,
            logprobs: false,
            top_logprobs: 0,
            disable_writeback: false,
            writeback_alpha_override: None,
        }
    }

    /// Binds an explicit per-request isolation domain and immutable cache context digest (`TV-26`).
    #[must_use]
    pub fn with_cache_isolation(
        mut self,
        domain_id: u64,
        context_digest: impl Into<String>,
    ) -> Self {
        self.isolation_domain_id = Some(domain_id);
        self.cache_context_digest = Some(context_digest.into());
        self
    }

    /// Supplies an exact reusable system prompt prefix string to pin in the L1 prefix cache.
    #[must_use]
    pub fn with_shared_prefix_hint(mut self, hint: impl Into<String>) -> Self {
        self.shared_prefix_hint = Some(hint.into());
        self
    }

    /// Attaches a cooperative cancellation flag checked before prefill chunks and decode steps.
    #[must_use]
    pub fn with_cancel_flag(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Returns `true` when the attached cancellation flag has been signalled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Returns the effective repetition penalty, reading `TV_QWEN4_REP_PENALTY` when `1.0`.
    #[must_use]
    pub fn effective_repetition_penalty(&self) -> f32 {
        if (self.repetition_penalty - 1.0).abs() <= f32::EPSILON {
            std::env::var("TV_QWEN4_REP_PENALTY")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|&v| v.is_finite() && v > 0.0)
                .unwrap_or(1.0)
        } else {
            self.repetition_penalty
        }
    }

    /// Returns `true` when JSON grammar decoding is requested via options, schema, or env var.
    #[must_use]
    pub fn effective_json_grammar(&self) -> bool {
        self.json_grammar || self.json_schema.is_some() || json_grammar_enabled()
    }

    /// Returns the effective thinking token budget, falling back to `TV_QWEN4_THINK_BUDGET`.
    #[must_use]
    pub fn effective_think_budget(&self) -> Option<usize> {
        self.think_budget_tokens
            .or_else(|| {
                std::env::var("TV_QWEN4_THINK_BUDGET")
                    .ok()
                    .and_then(|v| parse_think_budget(&v))
            })
            .filter(|&n| n > 0)
    }
}

pub(super) fn parse_think_budget(raw: &str) -> Option<usize> {
    raw.trim().parse::<usize>().ok().filter(|&n| n > 0)
}

/// Returns `true` when `prompt` opens an assistant turn or `<think>` block without closing it.
#[allow(dead_code)]
#[must_use]
pub fn prompt_expects_thinking(prompt: &str) -> bool {
    if prompt.trim_end().ends_with("</think>") {
        return false;
    }
    prompt.contains("<|im_start|>assistant") || prompt.contains("<think>")
}

/// Applies standard CTRL repetition penalty over the last `REP_PENALTY_WINDOW` unique tokens.
pub(crate) fn apply_repetition_penalty(
    logits: &mut [f32],
    recent_tokens: &[TokenId],
    penalty: f32,
) {
    if !penalty.is_finite() || penalty <= 1.0 || recent_tokens.is_empty() {
        return;
    }
    let start = recent_tokens.len().saturating_sub(REP_PENALTY_WINDOW);
    let mut seen = [0_u32; REP_PENALTY_WINDOW];
    let mut seen_len = 0_usize;
    for &tok in &recent_tokens[start..] {
        if seen[..seen_len].contains(&tok.0) {
            continue;
        }
        seen[seen_len] = tok.0;
        seen_len += 1;
        if let Some(logit) = logits.get_mut(tok.0 as usize) {
            if *logit > 0.0 {
                *logit /= penalty;
            } else {
                *logit *= penalty;
            }
        }
    }
}

/// Applies OpenAI presence and frequency penalties in place:
/// `logit -= count * frequency + (count > 0 ? presence : 0)`.
#[allow(dead_code)]
pub(crate) fn apply_presence_frequency_penalties(
    logits: &mut [f32],
    generated: &[TokenId],
    presence: f32,
    frequency: f32,
) {
    let pres = if presence.is_finite() { presence } else { 0.0 };
    let freq = if frequency.is_finite() {
        frequency
    } else {
        0.0
    };
    if generated.is_empty() || (pres == 0.0 && freq == 0.0) {
        return;
    }
    let mut counts: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::with_capacity(generated.len().min(512));
    for &tok in generated {
        *counts.entry(tok.0).or_insert(0) += 1;
    }
    for (tok_id, count) in counts {
        if let Some(logit) = logits.get_mut(tok_id as usize) {
            if logit.is_finite() {
                *logit -= (count as f32) * freq + pres;
            }
        }
    }
}

/// Samples a token using fast top-128 candidate filtering followed by exact `min_p` and
/// nucleus `top_p` truncation before temperature-scaled softmax categorical sampling.
#[allow(dead_code)]
pub(crate) fn sample_token_with_top_p_min_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    min_p: f32,
    rng_state: &mut u64,
) -> TokenId {
    const SAMPLE_TOP_K: usize = 128;
    if logits.is_empty() {
        return TokenId(0);
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        let (mut best_id, mut best_val) = (0_u32, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        return TokenId(best_id);
    }

    let mut top: Vec<(f32, u32)> = Vec::with_capacity(SAMPLE_TOP_K);
    let (mut min_top, mut min_idx) = (f32::NEG_INFINITY, 0_usize);
    let find_min = |buf: &[(f32, u32)]| -> (f32, usize) {
        buf.iter()
            .enumerate()
            .fold((f32::INFINITY, 0_usize), |(mv, mi), (i, &(v, _))| {
                if v < mv { (v, i) } else { (mv, mi) }
            })
    };
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < SAMPLE_TOP_K {
            top.push((v, idx as u32));
            if top.len() == SAMPLE_TOP_K {
                (min_top, min_idx) = find_min(&top);
            }
        } else if v > min_top {
            top[min_idx] = (v, idx as u32);
            (min_top, min_idx) = find_min(&top);
        }
    }
    if top.is_empty() {
        return TokenId(0);
    }
    top.sort_by(|a, b| b.0.total_cmp(&a.0));

    let inv_temp = 1.0_f32 / temperature.max(1e-5_f32);
    let max_val = top[0].0;
    let mut probs: Vec<f64> = Vec::with_capacity(top.len());
    let mut sum = 0.0_f64;
    for &(v, _) in &top {
        let p = f64::from(((v - max_val) * inv_temp).exp());
        sum += p;
        probs.push(p);
    }
    if sum <= 0.0 || !sum.is_finite() {
        return TokenId(top[0].1);
    }
    for p in &mut probs {
        *p /= sum;
    }

    let mut keep_len = probs.len();
    if min_p.is_finite() && min_p > 0.0 {
        let thresh = probs[0] * f64::from(min_p.clamp(0.0, 1.0));
        keep_len = probs.iter().take_while(|&&p| p >= thresh).count().max(1);
    }
    if top_p.is_finite() && top_p < 1.0 {
        let limit = f64::from(top_p.max(0.0));
        let mut cdf = 0.0_f64;
        let mut nucleus_len = 0_usize;
        for &p in &probs[..keep_len] {
            cdf += p;
            nucleus_len += 1;
            if cdf >= limit {
                break;
            }
        }
        keep_len = nucleus_len.max(1);
    }

    let kept_sum: f64 = probs[..keep_len].iter().sum();
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut x = *rng_state;
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let u = ((x >> 11) as f64) * (1.0_f64 / ((1_u64 << 53) as f64));
    let target = u * kept_sum;
    let mut cdf = 0.0_f64;
    for i in 0..keep_len {
        cdf += probs[i];
        if cdf >= target {
            return TokenId(top[i].1);
        }
    }
    TokenId(top[keep_len - 1].1)
}

/// Finds the earliest non-empty stop sequence in `text` and returns the prefix before it.
#[must_use]
pub(crate) fn trim_at_stop_sequence<'a>(
    text: &'a str,
    stop_sequences: &[String],
) -> Option<&'a str> {
    let mut earliest: Option<usize> = None;
    for stop in stop_sequences {
        if stop.is_empty() {
            continue;
        }
        if let Some(idx) = text.find(stop.as_str()) {
            earliest = Some(earliest.map_or(idx, |prev| prev.min(idx)));
        }
    }
    earliest.map(|idx| &text[..idx])
}

/// Reads the active tenant isolation domain from `TV_ISOLATION_DOMAIN_ID` (default `0`).
#[allow(dead_code)]
#[must_use]
pub(crate) fn active_isolation_domain_id() -> u64 {
    std::env::var("TV_ISOLATION_DOMAIN_ID")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(0)
}

/// Finds the first `<|im_end|>` boundary whose index `b` satisfies
/// `16 <= b && b + 1 < prompt_ids.len()`, returning prefix length `b + 1`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn find_reusable_prefix_boundary(
    prompt_ids: &[u32],
    im_end_token_id: u32,
) -> Option<usize> {
    prompt_ids
        .iter()
        .enumerate()
        .find(|&(idx, &tok)| {
            tok == im_end_token_id && idx >= MIN_PREFIX_MATCH_LEN && idx + 1 < prompt_ids.len()
        })
        .map(|(idx, _)| idx + 1)
}

/// Finds the second-to-last `<|im_end|>` boundary whose index `b` satisfies
/// `16 <= b && b + 1 < prompt_ids.len()`, returning prefix length `b + 1`.
#[allow(dead_code)]
#[must_use]
pub(crate) fn find_second_to_last_im_end_boundary(
    prompt_ids: &[u32],
    im_end_token_id: u32,
) -> Option<usize> {
    let (mut last, mut prev) = (None, None);
    for (idx, &tok) in prompt_ids.iter().enumerate() {
        if tok == im_end_token_id {
            prev = last;
            last = Some(idx);
        }
    }
    prev.filter(|&b| b >= MIN_PREFIX_MATCH_LEN && b + 1 < prompt_ids.len())
        .map(|b| b + 1)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl crate::qwen4_prefix_cache::PrefixSnapshotHandle for Qwen4PrefixSnapshot {
    fn approx_bytes(&self) -> usize {
        self.approx_bytes()
    }

    fn zeroize_snapshot(&mut self) {
        self.zeroize_now();
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn isolation_domain_from_raw(domain_id: u64) -> IsolationDomainId {
    match std::num::NonZeroU64::new(domain_id) {
        Some(nz) => IsolationDomainId::private_tenant(nz),
        None => IsolationDomainId::authorized_public(),
    }
}

/// Bounded LRU cache of GPU hybrid prefix snapshots with strict `(domain_id, context_digest)`
/// isolation, real byte-budget eviction (`TV-26`), explicit buffer zeroization on eviction/drop,
/// and optional L2 MFlashKV 4 KiB encrypted NVMe SSD persistence (`TV_QWEN4_SSD_CACHE_DIR`).
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct Qwen4PrefixLruCache {
    l1: crate::qwen4_prefix_cache::BoundedPrefixLruCache<Qwen4PrefixSnapshot>,
    ssd_bridge: Option<Qwen4SsdKvBridge>,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl Qwen4PrefixLruCache {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_limits(
            crate::qwen4_prefix_cache::prefix_cache_max_slots(),
            crate::qwen4_prefix_cache::prefix_cache_max_bytes(),
        )
    }

    #[must_use]
    pub(crate) fn with_limits(max_slots: usize, max_bytes: usize) -> Self {
        let env_snap = tensvode_model_ir::EnvSnapshot::capture_from_process();
        let fp = format!("qwen4exp-resident-v2-{}", &env_snap.digest[..16]);
        Self {
            l1: crate::qwen4_prefix_cache::BoundedPrefixLruCache::with_limits(max_slots, max_bytes),
            ssd_bridge: Qwen4SsdKvBridge::open_from_env(&fp),
        }
    }

    /// Discovers the longest reusable token-level LCP boundary and reference length across L1
    /// snapshots and domain-scoped recent prompt histories.
    #[must_use]
    pub(crate) fn discover_lcp_boundary_with_ref_len(
        &self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> Option<(usize, usize)> {
        self.l1
            .discover_lcp_boundary_with_ref_len(domain_id, context_digest, prompt_ids)
    }

    /// Records a lightweight domain-scoped prompt token sequence for future LCP boundary discovery.
    pub(crate) fn record_prompt_history(
        &mut self,
        domain_id: u64,
        context_digest: String,
        tokens: &[u32],
    ) {
        self.l1
            .record_prompt_history(domain_id, context_digest, tokens);
    }

    /// Finds the longest exact contiguous prefix snapshot belonging strictly to
    /// `(domain_id, context_digest)` with `MIN_PREFIX_MATCH_LEN <= matched < prompt_ids.len()`.
    pub(crate) fn find_best_prefix(
        &mut self,
        domain_id: u64,
        context_digest: &str,
        prompt_ids: &[u32],
    ) -> Option<(&Qwen4PrefixSnapshot, &[u32], usize)> {
        self.l1
            .find_best_prefix(domain_id, context_digest, prompt_ids)
    }

    /// Checks L1 GPU/RAM LRU first; on miss (or when L2 encrypted NVMe SSD holds a longer
    /// exact contiguous prefix across process restarts for the default unswapped model context),
    /// decrypts from MFlashKV 4 KiB NVMe slab and promotes into L1.
    pub(crate) fn find_best_prefix_tiered(
        &mut self,
        session: &MetalResidentQwen4Session,
        domain_id: u64,
        context_digest: &str,
        allow_l2_ssd: bool,
        prompt_ids: &[u32],
    ) -> Option<(&Qwen4PrefixSnapshot, &[u32], usize)> {
        let l1_best_len = self
            .l1
            .longest_match_len(domain_id, context_digest, prompt_ids);

        if allow_l2_ssd {
            if let Some(bridge) = self.ssd_bridge.as_mut() {
                let tok_ids: Vec<TokenId> = prompt_ids.iter().map(|&t| TokenId(t)).collect();
                if let Ok(Some((ssd_len, mut raw))) = bridge
                    .lookup_and_load_longest_prefix(isolation_domain_from_raw(domain_id), &tok_ids)
                {
                    if ssd_len > l1_best_len && ssd_len < prompt_ids.len() {
                        let imported = session.import_prefix_snapshot_bytes(domain_id, &raw);
                        raw.fill(0);
                        if let Ok(snap) = imported {
                            let tail_start = ssd_len.saturating_sub(8);
                            let tail = prompt_ids[tail_start..ssd_len].to_vec();
                            let st = bridge.stats();
                            let mode = if st.encrypted { "aead" } else { "plain" };
                            eprintln!(
                                "[tv-ssd-kv] L2 MFlashKV NVMe hit ({mode}): restored {ssd_len}/{} tokens in {:.2} ms ({:.1} MB/s, domain={domain_id})",
                                prompt_ids.len(),
                                st.last_restore_ms,
                                st.last_restore_mb_s,
                            );
                            self.l1.insert(
                                domain_id,
                                context_digest.to_string(),
                                prompt_ids[..ssd_len].to_vec(),
                                tail,
                                snap,
                            );
                        }
                    } else {
                        raw.fill(0);
                    }
                }
            }
        }

        self.find_best_prefix(domain_id, context_digest, prompt_ids)
    }

    /// Inserts a snapshot into the bounded LRU cache with explicit pinned-boundary priority
    /// (and optional promoted-LCP initial hit weight) plus optional MFlashKV L2 SSD persistence.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_with_priority(
        &mut self,
        domain_id: u64,
        context_digest: String,
        allow_l2_ssd: bool,
        tokens: Vec<u32>,
        prev_tokens_tail: Vec<u32>,
        snapshot: Qwen4PrefixSnapshot,
        is_pinned_boundary: bool,
        promoted_lcp: bool,
    ) {
        if allow_l2_ssd {
            if let Some(bridge) = self.ssd_bridge.as_mut() {
                if let Ok(mut raw) = snapshot.export_bytes() {
                    let tok_ids: Vec<TokenId> = tokens.iter().map(|&t| TokenId(t)).collect();
                    if let Ok(pages) = bridge.persist_snapshot(
                        isolation_domain_from_raw(domain_id),
                        &tok_ids,
                        &raw,
                    ) {
                        let st = bridge.stats();
                        let mode = if st.encrypted { "aead" } else { "plain" };
                        eprintln!(
                            "[tv-ssd-kv] L2 MFlashKV persisted {} tokens ({pages} x 4 KiB pages, {mode}) in {:.2} ms ({:.1} MB/s)",
                            tokens.len(),
                            st.last_persist_ms,
                            st.last_persist_mb_s,
                        );
                    }
                    raw.fill(0);
                }
            }
        }
        if promoted_lcp {
            self.l1.insert_promoted_lcp(
                domain_id,
                context_digest,
                tokens,
                prev_tokens_tail,
                snapshot,
            );
        } else {
            self.l1.insert_with_priority(
                domain_id,
                context_digest,
                tokens,
                prev_tokens_tail,
                snapshot,
                is_pinned_boundary,
            );
        }
    }
}
