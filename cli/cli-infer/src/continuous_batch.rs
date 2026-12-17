//! Continuous batching scheduler, chunked prefill planner, isolation-domain-scoped
//! prefix-group reuse, and 1M context KV-budget admission control for `tv serve`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::{self, Write as _};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use tensvode_core_types::IsolationDomainId;

/// Default 1M context baseline (`1,048,576` tokens) enforced across serving and admission control.
pub const CONTEXT_BASELINE_TOKENS_1M: usize = 1_048_576;
const MAX_CACHED_PREFIX_GROUPS: usize = 4_096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContinuousBatchConfig {
    pub max_batch_slots: usize,
    pub prefill_chunk_tokens: usize,
    pub context_baseline_tokens: usize,
    pub kv_budget_tokens: usize,
    pub max_queue_depth: usize,
    pub enable_preemption: bool,
    /// Must be `true` ONLY when the bound backend can cooperatively pause mid-generation
    /// and release its KV cache via [`AdmittedSlotGuard::confirm_cooperative_pause`].
    /// Defaults to `false` (honest default for synchronous HTTP backends).
    pub supports_cooperative_preemption: bool,
}

impl Default for ContinuousBatchConfig {
    fn default() -> Self {
        Self {
            max_batch_slots: 16,
            prefill_chunk_tokens: 512,
            context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
            kv_budget_tokens: CONTEXT_BASELINE_TOKENS_1M,
            max_queue_depth: 128,
            enable_preemption: true,
            supports_cooperative_preemption: false,
        }
    }
}

impl ContinuousBatchConfig {
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    #[must_use]
    pub fn from_lookup<F: Fn(&str) -> Option<String>>(lookup: F) -> Self {
        let pos = |k: &str| {
            lookup(k)
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
        };
        let mut c = Self::default();
        if let Some(v) = pos("TV_SERVE_MAX_BATCH_SLOTS").or_else(|| pos("TV_SERVE_MAX_BATCH")) {
            c.max_batch_slots = v;
        }
        if let Some(v) = pos("TV_SERVE_PREFILL_CHUNK") {
            c.prefill_chunk_tokens = v;
        }
        if let Some(v) = pos("TV_SERVE_KV_BUDGET_TOKENS") {
            c.kv_budget_tokens = v;
        }
        if let Some(v) = pos("TV_SERVE_MAX_QUEUE_DEPTH") {
            c.max_queue_depth = v;
        }
        if let Some(raw) = lookup("TV_SERVE_ENABLE_PREEMPTION") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => c.enable_preemption = false,
                "1" | "true" | "yes" | "on" => c.enable_preemption = true,
                _ => {}
            }
        }
        if let Some(raw) = lookup("TV_SERVE_COOPERATIVE_PREEMPTION") {
            match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "no" | "off" => c.supports_cooperative_preemption = false,
                "1" | "true" | "yes" | "on" => c.supports_cooperative_preemption = true,
                _ => {}
            }
        }
        c.normalized()
    }

    #[must_use]
    pub const fn cooperative_preemption_enabled(&self) -> bool {
        self.enable_preemption && self.supports_cooperative_preemption
    }

    #[must_use]
    pub fn normalized(mut self) -> Self {
        self.max_batch_slots = self.max_batch_slots.max(1);
        self.prefill_chunk_tokens = self.prefill_chunk_tokens.max(1);
        if self.context_baseline_tokens == 0 {
            self.context_baseline_tokens = CONTEXT_BASELINE_TOKENS_1M;
        }
        self.kv_budget_tokens = self.kv_budget_tokens.max(1);
        self.max_queue_depth = self.max_queue_depth.max(1);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPhase {
    Prefill,
    Decode,
    Preempted,
}

impl SlotPhase {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Preempted => "preempted",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BatchRequestSpec {
    pub request_id: u64,
    pub isolation_domain: IsolationDomainId,
    pub shared_prefix: String,
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
    pub priority: i32,
    pub wait_timeout: Option<Duration>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchAdmissionError {
    ExceedsKvBudget {
        requested_tokens: usize,
        prompt_tokens: usize,
        max_new_tokens: usize,
        kv_budget_tokens: usize,
        context_baseline_tokens: usize,
    },
    QueueFull {
        queued_requests: usize,
        max_queue_depth: usize,
    },
    QueueTimeout {
        waited_ms: u64,
        queued_requests: usize,
    },
    LockPoisoned,
}

impl BatchAdmissionError {
    #[must_use]
    pub const fn http_status(&self) -> u16 {
        match self {
            Self::LockPoisoned => 500,
            _ => 429,
        }
    }

    #[must_use]
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::ExceedsKvBudget { .. } => "kv_budget_exceeded",
            Self::QueueFull { .. } => "queue_full",
            Self::QueueTimeout { .. } => "queue_timeout",
            Self::LockPoisoned => "scheduler_error",
        }
    }
}

impl fmt::Display for BatchAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExceedsKvBudget {
                requested_tokens,
                prompt_tokens,
                max_new_tokens,
                kv_budget_tokens,
                context_baseline_tokens,
            } => write!(
                f,
                "request exceeds KV token budget: requested={requested_tokens} (prompt={prompt_tokens} + max_new_tokens={max_new_tokens}) > kv_budget_tokens={kv_budget_tokens} (context_baseline_tokens={context_baseline_tokens})"
            ),
            Self::QueueFull {
                queued_requests,
                max_queue_depth,
            } => write!(
                f,
                "batch admission queue full: queued_requests={queued_requests} >= max_queue_depth={max_queue_depth}"
            ),
            Self::QueueTimeout {
                waited_ms,
                queued_requests,
            } => write!(
                f,
                "batch admission timed out after {waited_ms}ms (queued_requests={queued_requests})"
            ),
            Self::LockPoisoned => write!(f, "continuous batch scheduler mutex poisoned"),
        }
    }
}

impl std::error::Error for BatchAdmissionError {}

/// Conservative upper bound on prompt tokens (1 UTF-8 byte = 1 token, minimum 1).
/// Never divides byte length by 4, guaranteeing byte-level tokenizers (e.g. Tier0),
/// CJK UTF-8 sequences, digit streams, and JSON tool arguments are never undercounted.
#[must_use]
pub fn conservative_prompt_token_upper_bound(prompt: &str) -> usize {
    prompt.len().max(1)
}

/// Counts prompt tokens using an exact tokenizer callback when available, falling back to
/// [`conservative_prompt_token_upper_bound`] (1 UTF-8 byte = 1 token) when unavailable.
#[must_use]
pub fn count_prompt_tokens_with<F>(prompt: &str, exact_tokenizer: Option<F>) -> usize
where
    F: FnOnce(&str) -> Option<usize>,
{
    exact_tokenizer
        .and_then(|f| f(prompt))
        .unwrap_or_else(|| conservative_prompt_token_upper_bound(prompt))
        .max(1)
}

/// Conservative prompt token bound (1 byte = 1 token, minimum 1). Never divides bytes by 4.
#[must_use]
pub fn estimate_prompt_tokens(prompt: &str) -> usize {
    conservative_prompt_token_upper_bound(prompt)
}

/// Deterministic 64-bit FNV-1a prefix hash scoped strictly to `isolation_domain`.
#[must_use]
pub fn compute_scoped_prefix_hash(domain: IsolationDomainId, raw_prefix: &str) -> Option<u64> {
    let norm = raw_prefix.replace("\r\n", "\n");
    let trimmed = norm.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(b"tv-prefix-group/v1|");
    mix(&domain.raw().to_le_bytes());
    mix(b"|");
    mix(trimmed.as_bytes());
    Some(if h == 0 { 1 } else { h })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledPrefillChunk {
    pub slot_id: u64,
    pub request_id: u64,
    pub start_offset: usize,
    pub chunk_tokens: usize,
    pub total_prompt_tokens: usize,
    pub prefill_complete: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledDecodeToken {
    pub slot_id: u64,
    pub request_id: u64,
    pub decode_position: usize,
    pub max_new_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IterationStepPlan {
    pub iteration_seq: u64,
    pub prefill_chunks: Vec<ScheduledPrefillChunk>,
    pub decode_slots: Vec<ScheduledDecodeToken>,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_chunk_budget: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveSlotSummary {
    pub slot_id: u64,
    pub request_id: u64,
    pub isolation_domain: u64,
    pub phase: SlotPhase,
    pub priority: i32,
    pub prompt_tokens: usize,
    pub prefill_tokens_done: usize,
    pub max_new_tokens: usize,
    pub decode_tokens_done: usize,
    pub reserved_kv_tokens: usize,
    pub prefix_cache_hit: bool,
    pub shared_prefix_group_size: usize,
    pub preempt_count: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BatchStatusSnapshot {
    pub max_batch_slots: usize,
    pub prefill_chunk_tokens: usize,
    pub context_baseline_tokens: usize,
    pub kv_budget_tokens: usize,
    pub active_slots: usize,
    pub queued_requests: usize,
    pub active_kv_tokens: usize,
    pub completed_requests: u64,
    pub aborted_requests: u64,
    pub rejected_requests: u64,
    pub preempted_requests: u64,
    pub prefix_cache_hits: u64,
    pub total_prefill_chunks: u64,
    pub total_decode_steps: u64,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub mean_queue_wait_ms: f64,
    pub active_slot_summaries: Vec<ActiveSlotSummary>,
}

impl BatchStatusSnapshot {
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        let _ = write!(
            out,
            "{{\"max_batch_slots\":{},\"prefill_chunk_tokens\":{},\"context_baseline_tokens\":{},\"kv_budget_tokens\":{},\"active_slots\":{},\"queued_requests\":{},\"active_kv_tokens\":{},\"completed_requests\":{},\"aborted_requests\":{},\"rejected_requests\":{},\"preempted_requests\":{},\"prefix_cache_hits\":{},\"total_prefill_chunks\":{},\"total_decode_steps\":{},\"total_prefill_tokens\":{},\"total_decode_tokens\":{},\"mean_queue_wait_ms\":{:.3},\"active_slot_summaries\":[",
            self.max_batch_slots,
            self.prefill_chunk_tokens,
            self.context_baseline_tokens,
            self.kv_budget_tokens,
            self.active_slots,
            self.queued_requests,
            self.active_kv_tokens,
            self.completed_requests,
            self.aborted_requests,
            self.rejected_requests,
            self.preempted_requests,
            self.prefix_cache_hits,
            self.total_prefill_chunks,
            self.total_decode_steps,
            self.total_prefill_tokens,
            self.total_decode_tokens,
            self.mean_queue_wait_ms,
        );
        for (i, s) in self.active_slot_summaries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"slot_id\":{},\"request_id\":{},\"isolation_domain\":{},\"phase\":\"{}\",\"priority\":{},\"prompt_tokens\":{},\"prefill_tokens_done\":{},\"max_new_tokens\":{},\"decode_tokens_done\":{},\"reserved_kv_tokens\":{},\"prefix_cache_hit\":{},\"shared_prefix_group_size\":{},\"preempt_count\":{}}}",
                s.slot_id,
                s.request_id,
                s.isolation_domain,
                s.phase.as_str(),
                s.priority,
                s.prompt_tokens,
                s.prefill_tokens_done,
                s.max_new_tokens,
                s.decode_tokens_done,
                s.reserved_kv_tokens,
                s.prefix_cache_hit,
                s.shared_prefix_group_size,
                s.preempt_count,
            );
        }
        out.push_str("]}");
        out
    }

    #[must_use]
    pub fn to_prometheus_text(&self) -> String {
        let mut out = String::with_capacity(1024);
        let rows: [(&str, &str, &str, u64); 16] = [
            (
                "tensvode_batch_max_slots",
                "gauge",
                "Configured max concurrent batch slots.",
                self.max_batch_slots as u64,
            ),
            (
                "tensvode_batch_prefill_chunk_tokens",
                "gauge",
                "Configured prefill chunk token bound.",
                self.prefill_chunk_tokens as u64,
            ),
            (
                "tensvode_batch_context_baseline_tokens",
                "gauge",
                "Configured context length baseline in tokens.",
                self.context_baseline_tokens as u64,
            ),
            (
                "tensvode_batch_kv_budget_tokens",
                "gauge",
                "Configured KV token admission budget.",
                self.kv_budget_tokens as u64,
            ),
            (
                "tensvode_batch_active_slots",
                "gauge",
                "Currently admitted active batch slots.",
                self.active_slots as u64,
            ),
            (
                "tensvode_batch_queued_requests",
                "gauge",
                "Currently queued or preempted waiting requests.",
                self.queued_requests as u64,
            ),
            (
                "tensvode_batch_kv_tokens_used",
                "gauge",
                "Active reserved KV cache tokens.",
                self.active_kv_tokens as u64,
            ),
            (
                "tensvode_batch_completed_requests_total",
                "counter",
                "Completed admitted requests.",
                self.completed_requests,
            ),
            (
                "tensvode_batch_aborted_requests_total",
                "counter",
                "Aborted or disconnected requests.",
                self.aborted_requests,
            ),
            (
                "tensvode_batch_rejected_requests_total",
                "counter",
                "Fail-closed rejected requests.",
                self.rejected_requests,
            ),
            (
                "tensvode_batch_preemptions_total",
                "counter",
                "Preempted lower-priority slots.",
                self.preempted_requests,
            ),
            (
                "tensvode_batch_prefix_hits_total",
                "counter",
                "Isolation-scoped prefix-group cache hits.",
                self.prefix_cache_hits,
            ),
            (
                "tensvode_batch_prefill_chunks_total",
                "counter",
                "Total chunked prefill slices scheduled.",
                self.total_prefill_chunks,
            ),
            (
                "tensvode_batch_decode_steps_total",
                "counter",
                "Total decode steps scheduled.",
                self.total_decode_steps,
            ),
            (
                "tensvode_batch_prefill_tokens_total",
                "counter",
                "Total prefill tokens processed.",
                self.total_prefill_tokens,
            ),
            (
                "tensvode_batch_decode_tokens_total",
                "counter",
                "Total decode tokens processed.",
                self.total_decode_tokens,
            ),
        ];
        for (name, kind, help, val) in rows {
            let _ = writeln!(
                out,
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {val}"
            );
        }
        let _ = writeln!(
            out,
            "# HELP tensvode_batch_mean_queue_wait_ms Mean admission queue wait latency in ms.\n# TYPE tensvode_batch_mean_queue_wait_ms gauge\ntensvode_batch_mean_queue_wait_ms {:.3}",
            self.mean_queue_wait_ms
        );
        out
    }
}

#[derive(Clone, Debug)]
struct ActiveSlot {
    summary: ActiveSlotSummary,
    domain: IsolationDomainId,
    prefix_hash: Option<u64>,
    preemption_requested: bool,
    accounted_prefill_tokens: usize,
    accounted_prefill_chunks: u64,
    accounted_decode_tokens: usize,
    accounted_decode_steps: u64,
}

#[derive(Clone, Debug, Default)]
struct PrefixGroupState {
    active_members: usize,
}

#[derive(Default)]
struct SchedulerInner {
    active_slots: BTreeMap<u64, ActiveSlot>,
    preempted_slots: BTreeMap<u64, ActiveSlot>,
    preempted_requeue: VecDeque<u64>,
    wait_queue: Vec<(Reverse<i32>, u64)>,
    active_kv_tokens: usize,
    prefix_groups: HashMap<(u64, u64), PrefixGroupState>,
    prefix_order: VecDeque<(u64, u64)>,
}

impl SchedulerInner {
    fn queued_count(&self) -> usize {
        self.wait_queue
            .len()
            .saturating_add(self.preempted_slots.len())
    }

    fn can_fit(&self, needed: usize, cfg: &ContinuousBatchConfig) -> bool {
        self.active_slots.len() < cfg.max_batch_slots
            && self.active_kv_tokens.saturating_add(needed) <= cfg.kv_budget_tokens
    }

    fn insert_waiter(&mut self, ticket: u64, priority: i32) {
        self.wait_queue.push((Reverse(priority), ticket));
        self.wait_queue.sort();
    }

    fn remove_waiter(&mut self, ticket: u64) {
        self.wait_queue.retain(|&(_, t)| t != ticket);
    }

    /// Registers an active member in the isolation-scoped prefix group for live telemetry.
    /// Does NOT speculatively record a prefix cache hit; hits are counted ONLY when the
    /// backend confirms `restored_prefix > 0`.
    fn register_prefix_group(
        &mut self,
        domain: IsolationDomainId,
        prefix_hash: Option<u64>,
    ) -> usize {
        let Some(hash) = prefix_hash else {
            return 1;
        };
        let key = (domain.raw(), hash);
        let is_new = !self.prefix_groups.contains_key(&key);
        if is_new && self.prefix_groups.len() >= MAX_CACHED_PREFIX_GROUPS {
            for _ in 0..self.prefix_order.len() {
                if let Some(k) = self.prefix_order.pop_front() {
                    if self
                        .prefix_groups
                        .get(&k)
                        .is_some_and(|g| g.active_members == 0)
                    {
                        self.prefix_groups.remove(&k);
                        break;
                    }
                    self.prefix_order.push_back(k);
                }
            }
        }
        let e = self.prefix_groups.entry(key).or_default();
        if is_new {
            self.prefix_order.push_back(key);
        }
        e.active_members = e.active_members.saturating_add(1);
        e.active_members
    }

    fn adjust_prefix_active(
        &mut self,
        domain: IsolationDomainId,
        prefix_hash: Option<u64>,
        add: bool,
    ) {
        if let Some(hash) = prefix_hash {
            if add {
                let e = self.prefix_groups.entry((domain.raw(), hash)).or_default();
                e.active_members = e.active_members.saturating_add(1);
            } else if let Some(e) = self.prefix_groups.get_mut(&(domain.raw(), hash)) {
                e.active_members = e.active_members.saturating_sub(1);
            }
        }
    }

    fn active_prefix_group_size(
        &self,
        domain: IsolationDomainId,
        prefix_hash: Option<u64>,
    ) -> usize {
        prefix_hash
            .and_then(|h| self.prefix_groups.get(&(domain.raw(), h)))
            .map_or(1, |g| g.active_members.max(1))
    }

    /// Signals eligible lowest-priority (newest on tie) active slots strictly below
    /// `incoming_priority` to pause cooperatively. NEVER removes a slot from `active_slots`
    /// or frees its KV budget until the victim confirms pause via
    /// [`AdmittedSlotGuard::confirm_cooperative_pause`].
    fn request_cooperative_preemption_for(
        &mut self,
        incoming_priority: i32,
        needed_tokens: usize,
        cfg: &ContinuousBatchConfig,
    ) -> usize {
        let mut cands: Vec<(i32, Reverse<u64>, usize)> = self
            .active_slots
            .values()
            .filter(|s| s.summary.priority < incoming_priority)
            .map(|s| {
                (
                    s.summary.priority,
                    Reverse(s.summary.slot_id),
                    s.summary.reserved_kv_tokens,
                )
            })
            .collect();
        if cands.is_empty() {
            return 0;
        }
        cands.sort_by_key(|&(p, rev_id, _)| (p, rev_id));

        let (mut sim_slots, mut sim_kv, mut victims) =
            (self.active_slots.len(), self.active_kv_tokens, Vec::new());
        for (_, Reverse(sid), rkv) in cands {
            victims.push(sid);
            sim_slots = sim_slots.saturating_sub(1);
            sim_kv = sim_kv.saturating_sub(rkv);
            if sim_slots < cfg.max_batch_slots
                && sim_kv.saturating_add(needed_tokens) <= cfg.kv_budget_tokens
            {
                break;
            }
        }
        if !(sim_slots < cfg.max_batch_slots
            && sim_kv.saturating_add(needed_tokens) <= cfg.kv_budget_tokens)
        {
            return 0;
        }
        let mut signalled = 0_usize;
        for vid in victims {
            if let Some(slot) = self.active_slots.get_mut(&vid) {
                if !slot.preemption_requested {
                    slot.preemption_requested = true;
                    signalled += 1;
                }
            }
        }
        signalled
    }

    fn clear_stale_preemption_requests(&mut self) {
        let top_wait_prio = self.wait_queue.first().map(|&(Reverse(p), _)| p);
        for slot in self.active_slots.values_mut() {
            if top_wait_prio.is_none_or(|p| p <= slot.summary.priority) {
                slot.preemption_requested = false;
            }
        }
    }
}

#[derive(Default)]
struct SchedulerCounters {
    completed: AtomicU64,
    aborted: AtomicU64,
    rejected: AtomicU64,
    preempted: AtomicU64,
    prefix_hits: AtomicU64,
    prefill_chunks: AtomicU64,
    decode_steps: AtomicU64,
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    admitted: AtomicU64,
    queue_wait_us: AtomicU64,
}

/// Thread-safe continuous batching scheduler with chunked prefill planning,
/// isolation-scoped prefix groups, priority preemption, and RAII slot guards.
pub struct ContinuousBatchScheduler {
    config: ContinuousBatchConfig,
    inner: Mutex<SchedulerInner>,
    cv: Condvar,
    next_slot_id: AtomicU64,
    next_ticket_id: AtomicU64,
    next_iter_seq: AtomicU64,
    c: SchedulerCounters,
}

impl ContinuousBatchScheduler {
    #[must_use]
    pub fn new(config: ContinuousBatchConfig) -> Self {
        Self {
            config: config.normalized(),
            inner: Mutex::new(SchedulerInner::default()),
            cv: Condvar::new(),
            next_slot_id: AtomicU64::new(1),
            next_ticket_id: AtomicU64::new(1),
            next_iter_seq: AtomicU64::new(1),
            c: SchedulerCounters::default(),
        }
    }

    #[must_use]
    pub fn from_env() -> Self {
        Self::new(ContinuousBatchConfig::from_env())
    }
    #[must_use]
    pub fn config(&self) -> &ContinuousBatchConfig {
        &self.config
    }

    /// Submits a request for KV-budgeted, priority-aware slot admission.
    pub fn submit_request(
        self: &Arc<Self>,
        req: BatchRequestSpec,
    ) -> Result<AdmittedSlotGuard, BatchAdmissionError> {
        let needed = req.prompt_tokens.saturating_add(req.max_new_tokens);
        if needed > self.config.kv_budget_tokens {
            self.c.rejected.fetch_add(1, Ordering::Relaxed);
            return Err(BatchAdmissionError::ExceedsKvBudget {
                requested_tokens: needed,
                prompt_tokens: req.prompt_tokens,
                max_new_tokens: req.max_new_tokens,
                kv_budget_tokens: self.config.kv_budget_tokens,
                context_baseline_tokens: self.config.context_baseline_tokens,
            });
        }
        let prefix_hash = compute_scoped_prefix_hash(req.isolation_domain, &req.shared_prefix);
        let enqueued_at = Instant::now();
        let deadline = req.wait_timeout.map(|d| enqueued_at + d);
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| BatchAdmissionError::LockPoisoned)?;

        if inner.wait_queue.is_empty() && inner.can_fit(needed, &self.config) {
            return Ok(self.admit_locked(&mut inner, &req, needed, prefix_hash, enqueued_at));
        }
        let queued_now = inner.queued_count();
        if queued_now >= self.config.max_queue_depth {
            self.c.rejected.fetch_add(1, Ordering::Relaxed);
            return Err(BatchAdmissionError::QueueFull {
                queued_requests: queued_now,
                max_queue_depth: self.config.max_queue_depth,
            });
        }
        let ticket = self.next_ticket_id.fetch_add(1, Ordering::Relaxed);
        inner.insert_waiter(ticket, req.priority);
        if self.config.cooperative_preemption_enabled()
            && inner
                .wait_queue
                .first()
                .is_some_and(|&(_, tid)| tid == ticket)
        {
            inner.request_cooperative_preemption_for(req.priority, needed, &self.config);
        }
        loop {
            if inner
                .wait_queue
                .first()
                .is_some_and(|&(_, tid)| tid == ticket)
            {
                if inner.can_fit(needed, &self.config) {
                    inner.remove_waiter(ticket);
                    let guard =
                        self.admit_locked(&mut inner, &req, needed, prefix_hash, enqueued_at);
                    inner.clear_stale_preemption_requests();
                    self.cv.notify_all();
                    return Ok(guard);
                }
                if self.config.cooperative_preemption_enabled() {
                    inner.request_cooperative_preemption_for(req.priority, needed, &self.config);
                }
            }
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    inner.remove_waiter(ticket);
                    inner.clear_stale_preemption_requests();
                    let rem_q = inner.queued_count();
                    self.c.rejected.fetch_add(1, Ordering::Relaxed);
                    self.cv.notify_all();
                    return Err(BatchAdmissionError::QueueTimeout {
                        waited_ms: enqueued_at.elapsed().as_millis() as u64,
                        queued_requests: rem_q,
                    });
                }
                inner = self
                    .cv
                    .wait_timeout(inner, dl - now)
                    .map_err(|_| BatchAdmissionError::LockPoisoned)?
                    .0;
            } else {
                inner = self
                    .cv
                    .wait(inner)
                    .map_err(|_| BatchAdmissionError::LockPoisoned)?;
            }
        }
    }

    fn admit_locked(
        self: &Arc<Self>,
        inner: &mut SchedulerInner,
        req: &BatchRequestSpec,
        needed: usize,
        prefix_hash: Option<u64>,
        enqueued_at: Instant,
    ) -> AdmittedSlotGuard {
        let slot_id = self.next_slot_id.fetch_add(1, Ordering::Relaxed);
        let group_size = inner.register_prefix_group(req.isolation_domain, prefix_hash);
        let phase = if req.prompt_tokens > 0 {
            SlotPhase::Prefill
        } else {
            SlotPhase::Decode
        };
        inner.active_kv_tokens = inner.active_kv_tokens.saturating_add(needed);
        inner.active_slots.insert(
            slot_id,
            ActiveSlot {
                summary: ActiveSlotSummary {
                    slot_id,
                    request_id: req.request_id,
                    isolation_domain: req.isolation_domain.raw(),
                    phase,
                    priority: req.priority,
                    prompt_tokens: req.prompt_tokens,
                    prefill_tokens_done: 0,
                    max_new_tokens: req.max_new_tokens,
                    decode_tokens_done: 0,
                    reserved_kv_tokens: needed,
                    prefix_cache_hit: false,
                    shared_prefix_group_size: group_size,
                    preempt_count: 0,
                },
                domain: req.isolation_domain,
                prefix_hash,
                preemption_requested: false,
                accounted_prefill_tokens: 0,
                accounted_prefill_chunks: 0,
                accounted_decode_tokens: 0,
                accounted_decode_steps: 0,
            },
        );
        let wait_us = enqueued_at.elapsed().as_micros() as u64;
        self.c.admitted.fetch_add(1, Ordering::Relaxed);
        self.c.queue_wait_us.fetch_add(wait_us, Ordering::Relaxed);
        AdmittedSlotGuard {
            scheduler: Arc::clone(self),
            slot_id,
            request_id: req.request_id,
            prefix_hash,
            prefix_cache_hit: false,
            shared_prefix_group_size: group_size,
            queue_wait_ms: (wait_us as f64) / 1000.0,
            reserved_kv_tokens: needed,
            completed: false,
            settled: false,
            prefix_hit_recorded: false,
        }
    }

    /// Plans one iteration: active decode runs first so long prompts never starve decode ITL,
    /// followed by bounded prefill chunks (`<= prefill_chunk_tokens`).
    #[must_use]
    pub fn plan_iteration_step(&self) -> IterationStepPlan {
        let mut plan = IterationStepPlan {
            iteration_seq: self.next_iter_seq.fetch_add(1, Ordering::Relaxed),
            prefill_chunks: Vec::new(),
            decode_slots: Vec::new(),
            prefill_tokens: 0,
            decode_tokens: 0,
            prefill_chunk_budget: self.config.prefill_chunk_tokens,
        };
        let Ok(mut inner) = self.inner.lock() else {
            return plan;
        };

        let mut decode_ids: Vec<_> = inner
            .active_slots
            .values()
            .filter(|s| {
                s.summary.phase == SlotPhase::Decode
                    && s.summary.decode_tokens_done < s.summary.max_new_tokens
            })
            .map(|s| (Reverse(s.summary.priority), s.summary.slot_id))
            .collect();
        decode_ids.sort();
        for (_, sid) in decode_ids {
            if let Some(s) = inner.active_slots.get_mut(&sid) {
                s.summary.decode_tokens_done = s.summary.decode_tokens_done.saturating_add(1);
                s.accounted_decode_tokens = s.accounted_decode_tokens.saturating_add(1);
                s.accounted_decode_steps = s.accounted_decode_steps.saturating_add(1);
                plan.decode_slots.push(ScheduledDecodeToken {
                    slot_id: sid,
                    request_id: s.summary.request_id,
                    decode_position: s.summary.decode_tokens_done,
                    max_new_tokens: s.summary.max_new_tokens,
                });
                plan.decode_tokens = plan.decode_tokens.saturating_add(1);
            }
        }
        if !plan.decode_slots.is_empty() {
            self.c.decode_steps.fetch_add(1, Ordering::Relaxed);
            self.c
                .decode_tokens
                .fetch_add(plan.decode_tokens as u64, Ordering::Relaxed);
        }

        let mut prefill_ids: Vec<_> = inner
            .active_slots
            .values()
            .filter(|s| {
                s.summary.phase == SlotPhase::Prefill
                    && s.summary.prefill_tokens_done < s.summary.prompt_tokens
            })
            .map(|s| (Reverse(s.summary.priority), s.summary.slot_id))
            .collect();
        prefill_ids.sort();
        let mut budget = self.config.prefill_chunk_tokens;
        for (_, sid) in prefill_ids {
            if budget == 0 {
                break;
            }
            if let Some(s) = inner.active_slots.get_mut(&sid) {
                let chunk = s
                    .summary
                    .prompt_tokens
                    .saturating_sub(s.summary.prefill_tokens_done)
                    .min(budget);
                if chunk > 0 {
                    let start_offset = s.summary.prefill_tokens_done;
                    s.summary.prefill_tokens_done =
                        s.summary.prefill_tokens_done.saturating_add(chunk);
                    s.accounted_prefill_tokens = s.accounted_prefill_tokens.saturating_add(chunk);
                    s.accounted_prefill_chunks = s.accounted_prefill_chunks.saturating_add(1);
                    budget = budget.saturating_sub(chunk);
                    let prefill_complete = s.summary.prefill_tokens_done >= s.summary.prompt_tokens;
                    if prefill_complete {
                        s.summary.phase = SlotPhase::Decode;
                    }
                    plan.prefill_chunks.push(ScheduledPrefillChunk {
                        slot_id: sid,
                        request_id: s.summary.request_id,
                        start_offset,
                        chunk_tokens: chunk,
                        total_prompt_tokens: s.summary.prompt_tokens,
                        prefill_complete,
                    });
                    plan.prefill_tokens = plan.prefill_tokens.saturating_add(chunk);
                    self.c.prefill_chunks.fetch_add(1, Ordering::Relaxed);
                    self.c
                        .prefill_tokens
                        .fetch_add(chunk as u64, Ordering::Relaxed);
                }
            }
        }
        plan
    }

    #[must_use]
    pub fn snapshot(&self) -> BatchStatusSnapshot {
        let (active_slots, queued_requests, active_kv_tokens, active_slot_summaries) =
            match self.inner.lock() {
                Ok(inner) => {
                    let summaries = inner
                        .active_slots
                        .values()
                        .map(|s| {
                            let mut sum = s.summary.clone();
                            sum.shared_prefix_group_size =
                                inner.active_prefix_group_size(s.domain, s.prefix_hash);
                            sum
                        })
                        .collect();
                    (
                        inner.active_slots.len(),
                        inner.queued_count(),
                        inner.active_kv_tokens,
                        summaries,
                    )
                }
                Err(_) => (0, 0, 0, Vec::new()),
            };
        let admitted = self.c.admitted.load(Ordering::Relaxed);
        let wait_us = self.c.queue_wait_us.load(Ordering::Relaxed);
        BatchStatusSnapshot {
            max_batch_slots: self.config.max_batch_slots,
            prefill_chunk_tokens: self.config.prefill_chunk_tokens,
            context_baseline_tokens: self.config.context_baseline_tokens,
            kv_budget_tokens: self.config.kv_budget_tokens,
            active_slots,
            queued_requests,
            active_kv_tokens,
            completed_requests: self.c.completed.load(Ordering::Relaxed),
            aborted_requests: self.c.aborted.load(Ordering::Relaxed),
            rejected_requests: self.c.rejected.load(Ordering::Relaxed),
            preempted_requests: self.c.preempted.load(Ordering::Relaxed),
            prefix_cache_hits: self.c.prefix_hits.load(Ordering::Relaxed),
            total_prefill_chunks: self.c.prefill_chunks.load(Ordering::Relaxed),
            total_decode_steps: self.c.decode_steps.load(Ordering::Relaxed),
            total_prefill_tokens: self.c.prefill_tokens.load(Ordering::Relaxed),
            total_decode_tokens: self.c.decode_tokens.load(Ordering::Relaxed),
            mean_queue_wait_ms: if admitted == 0 {
                0.0
            } else {
                (wait_us as f64) / (admitted as f64) / 1000.0
            },
            active_slot_summaries,
        }
    }
}

/// RAII slot lease automatically releasing slot and KV budget on drop (including panics).
pub struct AdmittedSlotGuard {
    scheduler: Arc<ContinuousBatchScheduler>,
    slot_id: u64,
    request_id: u64,
    prefix_hash: Option<u64>,
    prefix_cache_hit: bool,
    shared_prefix_group_size: usize,
    queue_wait_ms: f64,
    reserved_kv_tokens: usize,
    completed: bool,
    settled: bool,
    prefix_hit_recorded: bool,
}

impl AdmittedSlotGuard {
    #[must_use]
    pub const fn slot_id(&self) -> u64 {
        self.slot_id
    }
    #[must_use]
    pub const fn request_id(&self) -> u64 {
        self.request_id
    }
    #[must_use]
    pub const fn prefix_hash(&self) -> Option<u64> {
        self.prefix_hash
    }
    #[must_use]
    pub const fn prefix_cache_hit(&self) -> bool {
        self.prefix_cache_hit
    }
    #[must_use]
    pub const fn shared_prefix_group_size(&self) -> usize {
        self.shared_prefix_group_size
    }
    #[must_use]
    pub const fn queue_wait_ms(&self) -> f64 {
        self.queue_wait_ms
    }
    #[must_use]
    pub const fn reserved_kv_tokens(&self) -> usize {
        self.reserved_kv_tokens
    }
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }

    /// Returns `true` when a strictly higher-priority waiting request has requested that this
    /// slot cooperatively pause and release its KV budget.
    #[must_use]
    pub fn is_preemption_requested(&self) -> bool {
        self.scheduler
            .inner
            .lock()
            .map(|g| {
                g.active_slots
                    .get(&self.slot_id)
                    .is_some_and(|s| s.preemption_requested)
            })
            .unwrap_or(false)
    }

    /// Confirms that the backend has ACTUALLY paused execution and released KV cache for this
    /// slot, moving it from `active_slots` to `preempted_slots` and waking waiting requests.
    /// Only succeeds when cooperative preemption is enabled and this slot is active.
    pub fn confirm_cooperative_pause(&self) -> Result<bool, BatchAdmissionError> {
        if !self.scheduler.config.cooperative_preemption_enabled() {
            return Ok(false);
        }
        let mut inner = self
            .scheduler
            .inner
            .lock()
            .map_err(|_| BatchAdmissionError::LockPoisoned)?;
        if !inner.active_slots.contains_key(&self.slot_id) {
            return Ok(false);
        }
        if let Some(mut slot) = inner.active_slots.remove(&self.slot_id) {
            inner.active_kv_tokens = inner
                .active_kv_tokens
                .saturating_sub(slot.summary.reserved_kv_tokens);
            inner.adjust_prefix_active(slot.domain, slot.prefix_hash, false);
            slot.preemption_requested = false;
            slot.summary.phase = SlotPhase::Preempted;
            slot.summary.preempt_count = slot.summary.preempt_count.saturating_add(1);
            inner.preempted_slots.insert(self.slot_id, slot);
            inner.preempted_requeue.push_back(self.slot_id);
            self.scheduler.c.preempted.fetch_add(1, Ordering::Relaxed);
            self.scheduler.cv.notify_all();
            return Ok(true);
        }
        Ok(false)
    }

    #[must_use]
    pub fn is_preempted(&self) -> bool {
        self.scheduler
            .inner
            .lock()
            .map(|g| g.preempted_slots.contains_key(&self.slot_id))
            .unwrap_or(false)
    }

    pub fn wait_reacquire(&self) -> Result<bool, BatchAdmissionError> {
        let mut inner = self
            .scheduler
            .inner
            .lock()
            .map_err(|_| BatchAdmissionError::LockPoisoned)?;
        if !inner.preempted_slots.contains_key(&self.slot_id) {
            return Ok(false);
        }
        loop {
            let Some(sref) = inner.preempted_slots.get(&self.slot_id) else {
                return Ok(false);
            };
            let (needed, prio) = (sref.summary.reserved_kv_tokens, sref.summary.priority);
            if !inner
                .wait_queue
                .first()
                .is_some_and(|&(Reverse(p), _)| p > prio)
                && inner.can_fit(needed, &self.scheduler.config)
            {
                if let Some(mut slot) = inner.preempted_slots.remove(&self.slot_id) {
                    inner.preempted_requeue.retain(|&id| id != self.slot_id);
                    slot.summary.phase =
                        if slot.summary.prefill_tokens_done < slot.summary.prompt_tokens {
                            SlotPhase::Prefill
                        } else {
                            SlotPhase::Decode
                        };
                    inner.active_kv_tokens = inner
                        .active_kv_tokens
                        .saturating_add(slot.summary.reserved_kv_tokens);
                    inner.adjust_prefix_active(slot.domain, slot.prefix_hash, true);
                    inner.active_slots.insert(self.slot_id, slot);
                    return Ok(true);
                }
            }
            inner = self
                .scheduler
                .cv
                .wait(inner)
                .map_err(|_| BatchAdmissionError::LockPoisoned)?;
        }
    }

    /// Reconciles reserved KV tokens downward when the backend reports an actual token count
    /// smaller than the initial conservative reservation, waking blocked waiters atomically.
    pub fn reconcile_kv_reservation(
        &mut self,
        actual_prompt_tokens: usize,
        actual_max_new_tokens: Option<usize>,
    ) {
        let Ok(mut guard) = self.scheduler.inner.lock() else {
            return;
        };
        let inner = &mut *guard;
        if let Some(s) = inner.active_slots.get_mut(&self.slot_id) {
            let new_max_new = actual_max_new_tokens.unwrap_or(s.summary.max_new_tokens);
            let new_reserved = actual_prompt_tokens.saturating_add(new_max_new);
            if new_reserved < s.summary.reserved_kv_tokens {
                let freed = s.summary.reserved_kv_tokens - new_reserved;
                s.summary.reserved_kv_tokens = new_reserved;
                s.summary.prompt_tokens = actual_prompt_tokens;
                s.summary.max_new_tokens = new_max_new;
                inner.active_kv_tokens = inner.active_kv_tokens.saturating_sub(freed);
                self.reserved_kv_tokens = new_reserved;
                self.scheduler.cv.notify_all();
            }
        }
    }

    /// Updates live prefill progress on the active slot summary without prematurely adding
    /// speculative tokens to aggregate completion counters (settled uniquely once on completion).
    pub fn record_prefill_complete(&mut self, prompt_tokens: usize) {
        let Ok(mut guard) = self.scheduler.inner.lock() else {
            return;
        };
        let inner = &mut *guard;
        if let Some(s) = inner.active_slots.get_mut(&self.slot_id) {
            s.summary.prefill_tokens_done = prompt_tokens;
            if prompt_tokens < s.summary.prompt_tokens {
                let new_reserved = prompt_tokens.saturating_add(s.summary.max_new_tokens);
                if new_reserved < s.summary.reserved_kv_tokens {
                    let freed = s.summary.reserved_kv_tokens - new_reserved;
                    s.summary.reserved_kv_tokens = new_reserved;
                    inner.active_kv_tokens = inner.active_kv_tokens.saturating_sub(freed);
                    self.reserved_kv_tokens = new_reserved;
                    self.scheduler.cv.notify_all();
                }
                s.summary.prompt_tokens = prompt_tokens;
            }
            if s.summary.phase == SlotPhase::Prefill {
                s.summary.phase = SlotPhase::Decode;
            }
        }
    }

    /// Updates live decode progress on the active slot summary for `/v1/tensvode/batch/status`.
    /// Aggregate decode counters are settled uniquely once by [`Self::settle_completion`].
    pub fn record_decode_step(&self, tokens: usize) {
        if tokens == 0 {
            return;
        }
        let Ok(mut inner) = self.scheduler.inner.lock() else {
            return;
        };
        if let Some(s) = inner.active_slots.get_mut(&self.slot_id) {
            s.summary.phase = SlotPhase::Decode;
            s.summary.decode_tokens_done = s.summary.decode_tokens_done.saturating_add(tokens);
        }
    }

    /// Settles exact per-request prefill tokens, decode tokens, chunks, decode steps, and
    /// backend-confirmed `restored_prefix_tokens > 0` UNIQUELY ONCE for this request.
    pub fn settle_completion(
        &mut self,
        actual_prompt_tokens: usize,
        actual_completion_tokens: usize,
        restored_prefix_tokens: usize,
    ) {
        if self.settled {
            return;
        }
        self.settled = true;
        self.completed = true;
        let chunk_sz = self.scheduler.config.prefill_chunk_tokens;
        let target_prefill_chunks = if actual_prompt_tokens == 0 {
            0_u64
        } else {
            actual_prompt_tokens.div_ceil(chunk_sz) as u64
        };
        let target_decode_steps = actual_completion_tokens as u64;

        let Ok(mut guard) = self.scheduler.inner.lock() else {
            return;
        };
        let inner = &mut *guard;
        let slot_opt = inner
            .active_slots
            .get_mut(&self.slot_id)
            .or_else(|| inner.preempted_slots.get_mut(&self.slot_id));
        let (prev_pt, prev_pc, prev_dt, prev_ds) = match slot_opt.as_deref() {
            Some(s) => (
                s.accounted_prefill_tokens as u64,
                s.accounted_prefill_chunks,
                s.accounted_decode_tokens as u64,
                s.accounted_decode_steps,
            ),
            None => (0, 0, 0, 0),
        };
        apply_counter_delta(
            &self.scheduler.c.prefill_tokens,
            prev_pt,
            actual_prompt_tokens as u64,
        );
        apply_counter_delta(
            &self.scheduler.c.prefill_chunks,
            prev_pc,
            target_prefill_chunks,
        );
        apply_counter_delta(
            &self.scheduler.c.decode_tokens,
            prev_dt,
            actual_completion_tokens as u64,
        );
        apply_counter_delta(&self.scheduler.c.decode_steps, prev_ds, target_decode_steps);

        let is_hit = restored_prefix_tokens > 0;
        if is_hit && !self.prefix_hit_recorded {
            self.prefix_hit_recorded = true;
            self.prefix_cache_hit = true;
            self.scheduler.c.prefix_hits.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(s) = slot_opt {
            s.summary.prompt_tokens = actual_prompt_tokens;
            s.summary.prefill_tokens_done = actual_prompt_tokens;
            s.summary.decode_tokens_done = actual_completion_tokens;
            s.summary.phase = SlotPhase::Decode;
            if is_hit {
                s.summary.prefix_cache_hit = true;
            }
            s.accounted_prefill_tokens = actual_prompt_tokens;
            s.accounted_prefill_chunks = target_prefill_chunks;
            s.accounted_decode_tokens = actual_completion_tokens;
            s.accounted_decode_steps = target_decode_steps;
        }
    }

    pub fn reconcile_completion(
        &mut self,
        actual_prompt_tokens: usize,
        actual_completion_tokens: usize,
    ) {
        self.settle_completion(actual_prompt_tokens, actual_completion_tokens, 0);
    }
}

fn apply_counter_delta(counter: &AtomicU64, prev: u64, target: u64) {
    if target >= prev {
        let delta = target - prev;
        if delta > 0 {
            counter.fetch_add(delta, Ordering::Relaxed);
        }
    } else {
        counter.fetch_sub(prev - target, Ordering::Relaxed);
    }
}

impl Drop for AdmittedSlotGuard {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.scheduler.inner.lock() {
            if let Some(slot) = inner.active_slots.remove(&self.slot_id) {
                inner.active_kv_tokens = inner
                    .active_kv_tokens
                    .saturating_sub(slot.summary.reserved_kv_tokens);
                inner.adjust_prefix_active(slot.domain, slot.prefix_hash, false);
            } else if inner.preempted_slots.remove(&self.slot_id).is_some() {
                inner.preempted_requeue.retain(|&id| id != self.slot_id);
            }
            inner.clear_stale_preemption_requests();
            if self.completed {
                self.scheduler.c.completed.fetch_add(1, Ordering::Relaxed);
            } else {
                self.scheduler.c.aborted.fetch_add(1, Ordering::Relaxed);
            }
            self.scheduler.cv.notify_all();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn spec(
        id: u64,
        dom: IsolationDomainId,
        pfx: &str,
        prompt: usize,
        max_new: usize,
        prio: i32,
    ) -> BatchRequestSpec {
        BatchRequestSpec {
            request_id: id,
            isolation_domain: dom,
            shared_prefix: pfx.to_string(),
            prompt_tokens: prompt,
            max_new_tokens: max_new,
            priority: prio,
            wait_timeout: None,
        }
    }

    #[test]
    fn baseline_1m_config_and_over_budget_rejection() {
        let def = ContinuousBatchConfig::default();
        assert_eq!(
            (
                def.max_batch_slots,
                def.prefill_chunk_tokens,
                def.context_baseline_tokens,
                def.kv_budget_tokens,
                def.supports_cooperative_preemption,
            ),
            (16, 512, 1_048_576, 1_048_576, false)
        );
        let ov = ContinuousBatchConfig::from_lookup(|k| match k {
            "TV_SERVE_MAX_BATCH_SLOTS" => Some("8".into()),
            "TV_SERVE_PREFILL_CHUNK" => Some("256".into()),
            "TV_SERVE_KV_BUDGET_TOKENS" => Some("2097152".into()),
            "TV_SERVE_ENABLE_PREEMPTION" => Some("false".into()),
            "TV_SERVE_COOPERATIVE_PREEMPTION" => Some("true".into()),
            _ => None,
        });
        assert_eq!(
            (
                ov.max_batch_slots,
                ov.prefill_chunk_tokens,
                ov.kv_budget_tokens,
                ov.enable_preemption,
                ov.supports_cooperative_preemption,
            ),
            (8, 256, 2_097_152, false, true)
        );
        assert!(!ov.cooperative_preemption_enabled());
        let sched = Arc::new(ContinuousBatchScheduler::new(def));
        let err = sched
            .submit_request(spec(
                1,
                IsolationDomainId::authorized_public(),
                "sys",
                1_048_000,
                1_024,
                0,
            ))
            .err()
            .unwrap();
        assert_eq!(
            (err.http_status(), err.error_code()),
            (429, "kv_budget_exceeded")
        );
        assert!(err.to_string().contains("1048576") && err.to_string().contains("1049024"));
        assert_eq!(sched.snapshot().rejected_requests, 1);
    }

    #[test]
    fn chunked_prefill_8192_at_512_interleaves_with_decode_without_starvation() {
        let sched = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            max_batch_slots: 4,
            prefill_chunk_tokens: 512,
            ..Default::default()
        }));
        let dom = IsolationDomainId::authorized_public();
        let mut dec = sched
            .submit_request(spec(1, dom, "sys", 128, 32, 0))
            .unwrap();
        let s0 = sched.plan_iteration_step();
        assert!(s0.prefill_chunks[0].chunk_tokens == 128 && s0.prefill_chunks[0].prefill_complete);

        let mut long_req = sched
            .submit_request(spec(2, dom, "sys", 8_192, 16, 0))
            .unwrap();
        for iter in 0..16 {
            let p = sched.plan_iteration_step();
            assert_eq!(p.decode_slots.len(), 1, "decode starved on iter {iter}");
            assert_eq!(
                (
                    p.decode_slots[0].slot_id,
                    p.prefill_chunks[0].slot_id,
                    p.prefill_chunks[0].chunk_tokens
                ),
                (dec.slot_id(), long_req.slot_id(), 512)
            );
            assert_eq!(p.prefill_chunks[0].prefill_complete, iter == 15);
        }
        let both = sched.plan_iteration_step();
        assert!(both.prefill_chunks.is_empty() && both.decode_slots.len() == 2);
        let snap = sched.snapshot();
        assert_eq!(
            (
                snap.total_prefill_chunks,
                snap.total_prefill_tokens,
                snap.total_decode_steps
            ),
            (17, 8_320, 17)
        );
        dec.mark_completed();
        long_req.mark_completed();
    }

    #[test]
    fn tv24_non_pausable_backend_bounds_concurrency_queue_usage_and_prefix_hits() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        let sched = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            max_batch_slots: 1,
            prefill_chunk_tokens: 512,
            context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
            kv_budget_tokens: 1_024,
            max_queue_depth: 1,
            enable_preemption: true,
            supports_cooperative_preemption: false,
        }));
        let dom = IsolationDomainId::authorized_public();
        let in_backend = Arc::new(AtomicUsize::new(0));
        let peak_backend = Arc::new(AtomicUsize::new(0));
        let release_first = Arc::new(AtomicBool::new(false));
        let entered_first = Arc::new(AtomicBool::new(false));

        // Request 1 (priority 0) holds the single slot in a blocking non-pausable backend.
        let (sc1, ib1, pb1, rf1, ef1) = (
            Arc::clone(&sched),
            Arc::clone(&in_backend),
            Arc::clone(&peak_backend),
            Arc::clone(&release_first),
            Arc::clone(&entered_first),
        );
        let h1 = std::thread::spawn(move || {
            let mut g = sc1
                .submit_request(spec(1, dom, "shared", 64, 4, 0))
                .unwrap();
            let cur = ib1.fetch_add(1, Ordering::AcqRel) + 1;
            pb1.fetch_max(cur, Ordering::AcqRel);
            ef1.store(true, Ordering::Release);
            while !rf1.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            ib1.fetch_sub(1, Ordering::AcqRel);
            g.settle_completion(64, 4, 0);
            // Duplicate settlement must be a no-op (uniquely once per request).
            g.settle_completion(64, 4, 0);
        });
        while !entered_first.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }

        // Request 2 (higher priority 5) MUST queue — NEVER preempt a non-pausable active runner!
        let (sc2, ib2, pb2) = (
            Arc::clone(&sched),
            Arc::clone(&in_backend),
            Arc::clone(&peak_backend),
        );
        let h2 = std::thread::spawn(move || {
            let mut g = sc2
                .submit_request(spec(2, dom, "shared", 64, 4, 5))
                .unwrap();
            let cur = ib2.fetch_add(1, Ordering::AcqRel) + 1;
            pb2.fetch_max(cur, Ordering::AcqRel);
            std::thread::sleep(Duration::from_millis(5));
            ib2.fetch_sub(1, Ordering::AcqRel);
            g.settle_completion(64, 4, 0);
        });

        let wait_q = Instant::now();
        while sched.snapshot().queued_requests < 1 && wait_q.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(sched.snapshot().active_slots, 1);
        assert_eq!(sched.snapshot().queued_requests, 1);
        assert_eq!(in_backend.load(Ordering::Acquire), 1);

        // Request 3 (even higher priority 10) MUST be rejected with QueueFull (HTTP 429)!
        let err3 = sched
            .submit_request(spec(3, dom, "shared", 64, 4, 10))
            .err()
            .unwrap();
        assert!(matches!(
            err3,
            BatchAdmissionError::QueueFull {
                queued_requests: 1,
                max_queue_depth: 1
            }
        ));
        assert_eq!(err3.http_status(), 429);
        assert_eq!(peak_backend.load(Ordering::Acquire), 1);

        release_first.store(true, Ordering::Release);
        h1.join().unwrap();
        h2.join().unwrap();

        // Request 4 runs sequentially with restored_prefix = 0 -> 3 completed total, 0 prefix hits!
        {
            let mut g4 = sched
                .submit_request(spec(4, dom, "shared", 64, 4, 0))
                .unwrap();
            g4.settle_completion(64, 4, 0);
        }
        let s3 = sched.snapshot();
        assert_eq!(peak_backend.load(Ordering::Acquire), 1);
        assert_eq!(
            (s3.active_slots, s3.active_kv_tokens, s3.queued_requests),
            (0, 0, 0)
        );
        assert_eq!(
            (
                s3.completed_requests,
                s3.rejected_requests,
                s3.preempted_requests
            ),
            (3, 1, 0)
        );
        assert_eq!(
            (
                s3.total_prefill_tokens,
                s3.total_decode_tokens,
                s3.prefix_cache_hits
            ),
            (192, 12, 0)
        );

        // Only requests where backend explicitly confirms restored_prefix > 0 increment prefix_cache_hits.
        {
            let mut g5 = sched
                .submit_request(spec(5, dom, "shared", 64, 4, 0))
                .unwrap();
            g5.settle_completion(64, 4, 48);
            assert!(g5.prefix_cache_hit());
        }
        {
            let mut g6 = sched
                .submit_request(spec(6, dom, "shared", 64, 4, 0))
                .unwrap();
            g6.settle_completion(64, 4, 0);
            assert!(!g6.prefix_cache_hit());
        }
        let end = sched.snapshot();
        assert_eq!(end.prefix_cache_hits, 1);
        assert_eq!(
            (end.total_prefill_tokens, end.total_decode_tokens),
            (320, 20)
        );
        assert_eq!((end.active_slots, end.active_kv_tokens), (0, 0));
    }

    #[test]
    fn tv24_cooperative_preemption_and_timeout_never_overlap_or_leak() {
        use std::sync::atomic::AtomicUsize;
        let sched = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            max_batch_slots: 1,
            prefill_chunk_tokens: 512,
            context_baseline_tokens: CONTEXT_BASELINE_TOKENS_1M,
            kv_budget_tokens: 1_024,
            max_queue_depth: 1,
            enable_preemption: true,
            supports_cooperative_preemption: true,
        }));
        let dom = IsolationDomainId::authorized_public();
        let in_backend = Arc::new(AtomicUsize::new(0));
        let peak_backend = Arc::new(AtomicUsize::new(0));

        let mut low = sched
            .submit_request(spec(10, dom, "bg", 400, 100, 0))
            .unwrap();
        in_backend.fetch_add(1, Ordering::AcqRel);
        peak_backend.fetch_max(1, Ordering::AcqRel);

        let (sc_hi, ib_hi, pb_hi) = (
            Arc::clone(&sched),
            Arc::clone(&in_backend),
            Arc::clone(&peak_backend),
        );
        let hi_thread = std::thread::spawn(move || {
            let mut hi = sc_hi
                .submit_request(spec(11, dom, "fg", 300, 100, 10))
                .unwrap();
            let c = ib_hi.fetch_add(1, Ordering::AcqRel) + 1;
            pb_hi.fetch_max(c, Ordering::AcqRel);
            std::thread::sleep(Duration::from_millis(10));
            ib_hi.fetch_sub(1, Ordering::AcqRel);
            hi.settle_completion(300, 5, 0);
        });

        let t0 = Instant::now();
        while !low.is_preemption_requested() && t0.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(low.is_preemption_requested());
        // High-priority request MUST still be waiting until low actually exits backend & pauses!
        assert_eq!(in_backend.load(Ordering::Acquire), 1);

        in_backend.fetch_sub(1, Ordering::AcqRel);
        assert!(low.confirm_cooperative_pause().unwrap());
        assert!(low.is_preempted());

        hi_thread.join().unwrap();
        assert!(low.wait_reacquire().unwrap());
        assert!(!low.is_preempted());
        low.settle_completion(400, 6, 0);
        drop(low);

        // Queue timeout must leave zero leaked slots or KV tokens.
        let holder = sched
            .submit_request(spec(20, dom, "h", 200, 50, 0))
            .unwrap();
        let mut to_req = spec(21, dom, "t", 100, 50, 0);
        to_req.wait_timeout = Some(Duration::from_millis(20));
        let timed = sched.submit_request(to_req).err().unwrap();
        assert!(matches!(timed, BatchAdmissionError::QueueTimeout { .. }));
        assert_eq!(timed.http_status(), 429);
        drop(holder);

        let end = sched.snapshot();
        assert_eq!(peak_backend.load(Ordering::Acquire), 1);
        assert_eq!(
            (end.active_slots, end.active_kv_tokens, end.queued_requests),
            (0, 0, 0)
        );
        assert_eq!(
            (
                end.completed_requests,
                end.aborted_requests,
                end.rejected_requests,
                end.preempted_requests
            ),
            (2, 1, 1, 1)
        );
    }

    #[test]
    fn tv25_conservative_token_counting_and_exact_kv_budget_boundaries() {
        let ascii_94 = "a".repeat(94);
        assert_eq!(estimate_prompt_tokens(&ascii_94), 94);
        let cjk = "\u{4f60}\u{597d}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{4e16}\u{754c}"; // 8 chars * 3 UTF-8 bytes = 24 bytes
        assert_eq!(estimate_prompt_tokens(cjk), 24);
        let digits = "012345678901234567890123456789"; // 30 bytes
        assert_eq!(estimate_prompt_tokens(digits), 30);
        let tool_args = r#"{"path":"src/lib.rs","offset":12345,"flags":["a","b"]}"#;
        assert_eq!(estimate_prompt_tokens(tool_args), tool_args.len());
        assert_eq!(estimate_prompt_tokens(""), 1);

        // Exact tokenizer callback overrides fallback when present.
        assert_eq!(
            count_prompt_tokens_with(&ascii_94, Some(|_: &str| Some(31))),
            31
        );
        assert_eq!(
            count_prompt_tokens_with(&ascii_94, None::<fn(&str) -> Option<usize>>),
            94
        );

        // Counterexample: kv_budget=48 rejects 94+2=96; kv_budget=95 rejects; kv_budget=96 admits!
        let dom = IsolationDomainId::authorized_public();
        let sched_48 = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            kv_budget_tokens: 48,
            ..Default::default()
        }));
        assert!(matches!(
            sched_48.submit_request(spec(1, dom, "", estimate_prompt_tokens(&ascii_94), 2, 0)),
            Err(BatchAdmissionError::ExceedsKvBudget {
                requested_tokens: 96,
                kv_budget_tokens: 48,
                ..
            })
        ));
        let sched_95 = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            kv_budget_tokens: 95,
            ..Default::default()
        }));
        assert!(matches!(
            sched_95.submit_request(spec(2, dom, "", estimate_prompt_tokens(&ascii_94), 2, 0)),
            Err(BatchAdmissionError::ExceedsKvBudget {
                requested_tokens: 96,
                kv_budget_tokens: 95,
                ..
            })
        ));
        let sched_96 = Arc::new(ContinuousBatchScheduler::new(ContinuousBatchConfig {
            kv_budget_tokens: 96,
            ..Default::default()
        }));
        let mut g = sched_96
            .submit_request(spec(3, dom, "", estimate_prompt_tokens(&ascii_94), 2, 0))
            .unwrap();
        assert_eq!(sched_96.snapshot().active_kv_tokens, 96);
        g.reconcile_kv_reservation(32, None);
        assert_eq!(
            (sched_96.snapshot().active_kv_tokens, g.reserved_kv_tokens()),
            (34, 34)
        );
        g.settle_completion(32, 2, 0);
        drop(g);
        assert_eq!(
            (
                sched_96.snapshot().active_kv_tokens,
                sched_96.snapshot().active_slots
            ),
            (0, 0)
        );
    }
}
