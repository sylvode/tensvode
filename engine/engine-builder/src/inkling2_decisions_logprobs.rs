//! Sliding-window & causal-frontier Loop-1 hidden-state extraction for long-context
//! `/v1/decisions` risk aggregation, exact unpadded vocabulary `log_softmax` (`logprobs=true`)
//! over `Inkling-2` `TVQPACK` logits, and online `writeback_gate` (`alpha`) ablation controls.

use serde::{Deserialize, Serialize};
use tensvode_backend_core::{BackendKind, DeviceExecutionMode};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_engine_core::realtime::CancellationToken;

#[cfg(feature = "cuda")]
use crate::inkling2_fused_decode::Inkling2CausalComputeAccel;
use crate::inkling2_fused_math::{Utf8StreamByteBuffer, sample_token_from_logits};
use crate::inkling2_fused_tvqpack::{Inkling2FusedRuntime, Inkling2WritebackEvalMode};
use crate::inkling2_gguf::format_inkling2_turn_prompt;
use crate::inkling2_ssd_kv::{prefill_with_l1_and_ssd_kv, resolve_inkling2_static_prefix_len};
use crate::tvqpack_runtime::TvqPackGenerateReport;

/// 3-way writeback ablation report proving that both `writeback_gate` (`alpha != 0`) and the
/// embedded `JevMoRDecisionHead` weights materially steer Loop-2/3 outputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2WritebackAblationReport {
    pub trained_gate_alpha: f32,
    pub l2_diff_trained_vs_alpha0: f64,
    pub max_logit_diff_trained_vs_alpha0: f64,
    pub l2_diff_trained_vs_perturbed_head: f64,
    pub max_logit_diff_trained_vs_perturbed_head: f64,
    pub ablation_passed: bool,
}

fn vec_l2_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut mx = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x == f32::NEG_INFINITY && y == f32::NEG_INFINITY {
            continue;
        }
        let d = (f64::from(x) - f64::from(y)).abs();
        sq += d * d;
        if d.is_nan() || d > mx {
            mx = d;
        }
    }
    (sq.sqrt(), mx)
}

/// Default causal window token span for long-context `/v1/decisions` Loop-1 extraction.
/// Kept compact (`192` tokens, `~6-8` log lines) so local causal frontiers stay aligned with
/// Stage 2b decision-head training lengths without preceding-prefix attention dilution.
pub const DEFAULT_DECISION_WINDOW_TOKENS: usize = 192;

/// Default overlapping stride (`64`-token overlap) across causal windows for `/v1/decisions`.
pub const DEFAULT_DECISION_WINDOW_STRIDE: usize = 128;

/// Options for fused `Inkling-2` TVQPACK causal streaming generation (`temperature`, `top_p`,
/// deterministic `seed`, `stop_sequences`, static `shared_prefix_hint`, exact `logprobs`, and
/// online `writeback_gate` ablation controls).
#[derive(Clone, Debug)]
pub struct TvqPackGenerateOptions {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub stop_sequences: Vec<String>,
    pub json_schema: Option<String>,
    pub json_grammar: bool,
    pub shared_prefix_hint: Option<String>,
    pub cache_context_digest: Option<String>,
    /// When `true`, records exact FP64 vocabulary `log_softmax` for every generated token.
    pub logprobs: bool,
    /// Number of top vocabulary entries (`1..=20`) captured per token when `logprobs == true`.
    pub top_logprobs: usize,
    /// Online ablation switch forcing `writeback_gate` (`alpha = 0.0`) without re-exporting.
    pub disable_writeback: bool,
    /// Optional explicit online override for `writeback_gate` (`gate_alpha`), e.g. `0.0` or `-0.64`.
    pub writeback_alpha_override: Option<f32>,
}

impl Default for TvqPackGenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
            stop_sequences: Vec::new(),
            json_schema: None,
            json_grammar: false,
            shared_prefix_hint: None,
            cache_context_digest: None,
            logprobs: false,
            top_logprobs: 0,
            disable_writeback: false,
            writeback_alpha_override: None,
        }
    }
}

impl TvqPackGenerateOptions {
    /// Resolves and validates the active `Inkling2WritebackEvalMode` fail-closed.
    pub fn effective_writeback_mode(&self) -> CoreResult<Inkling2WritebackEvalMode> {
        if let Some(alpha) = self.writeback_alpha_override {
            if !alpha.is_finite() {
                return Err(CoreError::Config("writeback_alpha must be a finite number"));
            }
            if self.disable_writeback && alpha != 0.0_f32 {
                return Err(CoreError::Config(
                    "conflicting disable_writeback=true and non-zero writeback_alpha",
                ));
            }
            if alpha == 0.0_f32 {
                Ok(Inkling2WritebackEvalMode::AblateAlphaZero)
            } else {
                Ok(Inkling2WritebackEvalMode::OverrideGateAlpha { alpha })
            }
        } else if self.disable_writeback {
            Ok(Inkling2WritebackEvalMode::AblateAlphaZero)
        } else {
            Ok(Inkling2WritebackEvalMode::TrainedEmbedded)
        }
    }
}

impl Inkling2WritebackEvalMode {
    /// Returns the explicit `gate_alpha` override when in ablation/override mode, or `None` when
    /// using the package's embedded trained `gate_alpha`.
    #[must_use]
    pub const fn alpha_override(self) -> Option<f32> {
        match self {
            Self::TrainedEmbedded | Self::PerturbedJevHead { .. } => None,
            Self::AblateAlphaZero => Some(0.0_f32),
            Self::OverrideGateAlpha { alpha } => Some(alpha),
        }
    }

    /// Returns `true` iff this mode uses the unmodified embedded `JevMoRDecisionHead` and trained `gate_alpha`.
    #[must_use]
    pub const fn is_trained_default(self) -> bool {
        matches!(self, Self::TrainedEmbedded)
    }

    /// Canonical epoch tag isolating L1/Zone-A prefix KV snapshots across distinct writeback modes.
    #[must_use]
    pub fn cache_tag(self) -> String {
        match self {
            Self::TrainedEmbedded => "wb:trained".to_string(),
            Self::AblateAlphaZero => "wb:alpha:0".to_string(),
            Self::OverrideGateAlpha { alpha } => {
                if alpha == 0.0_f32 {
                    "wb:alpha:0".to_string()
                } else {
                    format!("wb:alpha:{:08x}", alpha.to_bits())
                }
            }
            Self::PerturbedJevHead { delta } => format!("wb:pert:{:08x}", delta.to_bits()),
        }
    }
}

/// One top-`k` vocabulary entry inside an exact per-token `log_softmax` distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TvqPackTopLogprobEntry {
    pub token_id: u32,
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f64,
}

/// Exact FP64 vocabulary `log_softmax` record for one generated token on `Inkling2FusedRuntime`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TvqPackTokenLogprob {
    pub token_id: u32,
    pub token: String,
    pub bytes: Vec<u8>,
    pub logprob: f64,
    pub top_logprobs: Vec<TvqPackTopLogprobEntry>,
}

/// Computes exact FP64 `log_softmax` over `&logits[..unpadded_vocab]` for `sampled_token_id` and
/// selects the exact top-`k` (`1..=20`) vocabulary entries in `O(unpadded_vocab)` time.
///
/// Fails closed with `CoreError::NumericalFault` if the active unpadded vocabulary slice is empty,
/// `sampled_token_id` is out of range, or any active vocabulary logit is NaN/Inf.
pub fn compute_exact_vocab_token_logprob<F>(
    logits: &[f32],
    unpadded_vocab: usize,
    sampled_token_id: usize,
    top_k: usize,
    decode_bytes: F,
) -> CoreResult<TvqPackTokenLogprob>
where
    F: Fn(u32) -> Vec<u8>,
{
    let active_len = unpadded_vocab.min(logits.len());
    let active = &logits[..active_len];
    if active.is_empty() || sampled_token_id >= active.len() {
        return Err(CoreError::NumericalFault(
            "active unpadded vocabulary logits are empty or sampled_token_id out of range",
        ));
    }
    let mut max_l = f64::NEG_INFINITY;
    let k = top_k.clamp(1, 20).min(active.len());
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);

    for (vid, &val) in active.iter().enumerate() {
        if !val.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite logit detected inside active unpadded vocabulary",
            ));
        }
        let vf = f64::from(val);
        if vf > max_l {
            max_l = vf;
        }
        let qualifies = top.len() < k || val > top[top.len() - 1].1;
        if qualifies {
            let pos = top.partition_point(|&(tid, tv)| tv > val || (tv == val && tid < vid));
            top.insert(pos, (vid, val));
            if top.len() > k {
                top.pop();
            }
        }
    }

    let mut sum_exp = 0.0_f64;
    for &val in active {
        sum_exp += (f64::from(val) - max_l).exp();
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-finite log-sum-exp partition function over vocabulary logits",
        ));
    }
    let lse = max_l + sum_exp.ln();
    let sampled_lp = f64::from(active[sampled_token_id]) - lse;
    let sampled_bytes = decode_bytes(sampled_token_id as u32);
    let sampled_label = String::from_utf8_lossy(&sampled_bytes).into_owned();

    let mut top_entries = Vec::with_capacity(top.len());
    for (vid, val) in top {
        let lp = f64::from(val) - lse;
        let raw = decode_bytes(vid as u32);
        let tok = String::from_utf8_lossy(&raw).into_owned();
        top_entries.push(TvqPackTopLogprobEntry {
            token_id: vid as u32,
            token: tok,
            bytes: raw,
            logprob: lp,
        });
    }

    Ok(TvqPackTokenLogprob {
        token_id: sampled_token_id as u32,
        token: sampled_label,
        bytes: sampled_bytes,
        logprob: sampled_lp,
        top_logprobs: top_entries,
    })
}

/// One causal Loop-1 hidden-state probe extracted from either the full prompt or a local sliding window.
#[derive(Clone, Debug)]
pub struct Inkling2Loop1WindowProbe {
    pub window_index: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub probe_token_offset: usize,
    pub hidden: Vec<f32>,
    pub is_full_terminal: bool,
}

/// Batch of causal Loop-1 hidden-state probes covering a short or long (`2K` / `8K`+) prompt,
/// with honest per-window device provenance (`D12` — `used_resident_gpu` is `true` ONLY when
/// every window ran on a resident hardware accelerator with `windows_on_cpu == 0`).
#[derive(Clone, Debug)]
pub struct Inkling2Loop1WindowBatch {
    pub prompt_tokens: usize,
    pub window_tokens: usize,
    pub window_stride: usize,
    pub windows_evaluated: usize,
    pub used_resident_gpu: bool,
    pub window_devices: Vec<String>,
    pub windows_on_accelerator: usize,
    pub windows_on_cpu: usize,
    pub decision_head_device: &'static str,
    pub probes: Vec<Inkling2Loop1WindowProbe>,
}

/// Validates and summarizes per-window execution devices against `(primary_backend, execution_mode)`
/// fail-closed (`D12`).
///
/// In `DeviceExecutionMode::Resident` on a hardware accelerator (`Rocm`, `Cuda`, `Metal`), ANY
/// single window executing on `"cpu"` returns `Err(CoreError::Unsupported)` immediately rather
/// than emitting a half-CPU / half-GPU batch.
#[allow(clippy::too_many_arguments)]
pub fn finalize_and_verify_window_batch(
    prompt_tokens: usize,
    window_tokens: usize,
    window_stride: usize,
    primary_backend: BackendKind,
    execution_mode: DeviceExecutionMode,
    window_devices: Vec<String>,
    decision_head_device: &'static str,
    probes: Vec<Inkling2Loop1WindowProbe>,
) -> CoreResult<Inkling2Loop1WindowBatch> {
    if window_devices.is_empty() {
        return Err(CoreError::InvalidLayout(
            "Inkling2Loop1WindowBatch requires at least one evaluated window",
        ));
    }
    let windows_evaluated = window_devices.len();
    let mut windows_on_accelerator = 0_usize;
    let mut windows_on_cpu = 0_usize;
    let mut all_strictly_resident_gpu = true;

    for dev in &window_devices {
        let label = dev.trim();
        if label.is_empty() || label.eq_ignore_ascii_case("cpu") {
            windows_on_cpu += 1;
            all_strictly_resident_gpu = false;
        } else {
            windows_on_accelerator += 1;
            if !matches!(label, "rocm-resident" | "cuda-resident" | "metal-resident") {
                all_strictly_resident_gpu = false;
            }
        }
    }

    if primary_backend != BackendKind::Cpu
        && execution_mode == DeviceExecutionMode::Resident
        && (windows_on_cpu > 0 || windows_on_accelerator != windows_evaluated)
    {
        return Err(CoreError::Unsupported(
            "resident accelerator execution detected one or more sliding windows falling back to CPU",
        ));
    }

    let used_resident_gpu = windows_evaluated > 0
        && windows_on_accelerator == windows_evaluated
        && windows_on_cpu == 0
        && execution_mode == DeviceExecutionMode::Resident
        && all_strictly_resident_gpu;

    Ok(Inkling2Loop1WindowBatch {
        prompt_tokens,
        window_tokens,
        window_stride,
        windows_evaluated,
        used_resident_gpu,
        window_devices,
        windows_on_accelerator,
        windows_on_cpu,
        decision_head_device,
        probes,
    })
}

/// Computes overlapping `[start, end)` token spans of size `<= window_tokens` with step
/// `window_stride`, snapping interior window starts (`start > 0`) to nearby newline boundaries
/// (`newline_idx + 1`) when `newline_flags` is provided so windows begin cleanly at line starts
/// rather than mid-line token fragments while preserving overlap (`start < prev_end`).
pub fn build_line_aligned_sliding_window_spans(
    total_tokens: usize,
    window_tokens: usize,
    window_stride: usize,
    newline_flags: Option<&[bool]>,
) -> CoreResult<Vec<(usize, usize)>> {
    if window_tokens < 16 {
        return Err(CoreError::Config("decision window_tokens must be >= 16"));
    }
    if window_stride == 0 || window_stride > window_tokens {
        return Err(CoreError::Config(
            "decision window_stride must be in 1..=window_tokens",
        ));
    }
    let total = total_tokens.max(1);
    if total <= window_tokens {
        return Ok(vec![(0, total)]);
    }
    let min_overlap = (window_tokens.saturating_sub(window_stride) / 2).clamp(8, window_tokens / 2);
    let mut spans = Vec::new();
    let mut start = 0_usize;
    while start < total {
        let end = (start + window_tokens).min(total);
        spans.push((start, end));
        if end == total {
            break;
        }
        let nom_next = start.saturating_add(window_stride);
        let max_next = end.saturating_sub(min_overlap).max(start + 1);
        let min_next = nom_next.saturating_sub(24).max(start + 1);
        let mut chosen_next = nom_next.min(max_next).max(start + 1);
        if let Some(nl) = newline_flags
            && min_next <= max_next
        {
            let mut best_line_start: Option<usize> = None;
            let search_hi = (nom_next + 24).min(max_next);
            for cand_nl in min_next.saturating_sub(1)..search_hi {
                if cand_nl < nl.len() && nl[cand_nl] {
                    let line_start = cand_nl + 1;
                    if line_start > start && line_start <= max_next {
                        if best_line_start.is_none_or(|prev| {
                            line_start.abs_diff(nom_next) < prev.abs_diff(nom_next)
                        }) {
                            best_line_start = Some(line_start);
                        }
                    }
                }
            }
            if let Some(ls) = best_line_start {
                chosen_next = ls;
            }
        }
        start = chosen_next;
    }
    let tail_raw = total - window_tokens;
    if spans.last().is_none_or(|&(_, end)| end < total) {
        spans.push((tail_raw, total));
    }
    Ok(spans)
}

/// Computes overlapping `[start, end)` token spans without newline metadata.
pub fn build_sliding_window_spans(
    total_tokens: usize,
    window_tokens: usize,
    window_stride: usize,
) -> CoreResult<Vec<(usize, usize)>> {
    build_line_aligned_sliding_window_spans(total_tokens, window_tokens, window_stride, None)
}

/// Selects causal-frontier token indices inside `[0..win_len)` starting at `min_offset`,
/// probing every newline boundary (`\n`-terminated log line) as well as a `32`-token causal grid
/// and the window's terminal token.
#[must_use]
pub fn select_window_frontier_offsets(
    win_len: usize,
    min_offset: usize,
    newline_flags: &[bool],
) -> Vec<usize> {
    if win_len == 0 {
        return Vec::new();
    }
    if win_len <= 16 {
        return vec![win_len - 1];
    }
    let floor = min_offset.clamp(12, win_len - 1);
    let mut offsets = Vec::with_capacity(28);
    let mut saw_nl = false;
    for (idx, &is_nl) in newline_flags.iter().enumerate().take(win_len).skip(floor) {
        if is_nl {
            saw_nl = true;
            if idx > floor {
                offsets.push(idx - 1);
            }
            offsets.push(idx);
        }
    }
    // Use a finer 8-token causal grid when no newline boundaries exist in the window
    // (e.g. minified single-line JSON/HTML payloads or tokenizer-less test fixtures),
    // and a 32-token grid alongside per-line frontiers when newlines are present.
    let grid_step = if saw_nl { 32_usize } else { 8_usize };
    let mut grid = if saw_nl { 31_usize } else { floor };
    while grid < win_len {
        if grid >= floor {
            offsets.push(grid);
        }
        grid += grid_step;
    }
    offsets.push(win_len - 1);
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

impl Inkling2FusedRuntime {
    /// Returns `true` when this package carries a real embedded `HfJsonTokenizer`.
    #[must_use]
    pub fn has_hf_tokenizer(&self) -> bool {
        self.tokenizer.is_some()
    }

    /// Decodes a single vocabulary token ID into its exact raw BPE UTF-8/byte slice when an
    /// `HfJsonTokenizer` is bundled, or `"tok_{token_id}"` on compact tokenizer-less test fixtures.
    #[must_use]
    pub fn decode_token_bytes(&self, token_id: u32) -> Vec<u8> {
        if let Some(ref tok) = self.tokenizer {
            tok.raw_token_bytes(TokenId(token_id))
                .map(|b| b.to_vec())
                .unwrap_or_else(|_| format!("<tok_{token_id}>").into_bytes())
        } else {
            format!("tok_{token_id}").into_bytes()
        }
    }

    /// Returns exact first-token logits from the fused Loop-1 -> Loop-2/3 graph for `logprobs`.
    pub fn exact_first_token_logits(&self, prompt: &str) -> CoreResult<Vec<f32>> {
        self.exact_first_token_logits_with_mode(prompt, Inkling2WritebackEvalMode::TrainedEmbedded)
    }

    /// Returns exact first-token logits under an explicit `Inkling2WritebackEvalMode`.
    pub fn exact_first_token_logits_with_mode(
        &self,
        prompt: &str,
        mode: Inkling2WritebackEvalMode,
    ) -> CoreResult<Vec<f32>> {
        Ok(self.forward_fused_logits_with_mode(prompt, mode)?.logits)
    }

    /// Executes the mandatory 3-way ablation harness (`TrainedEmbedded` vs `AblateAlphaZero` vs `PerturbedJevHead`).
    pub fn run_writeback_ablation_harness(
        &self,
        prompt: &str,
    ) -> CoreResult<Inkling2WritebackAblationReport> {
        let trained = self
            .forward_fused_logits_with_mode(prompt, Inkling2WritebackEvalMode::TrainedEmbedded)?;
        let alpha0 = self
            .forward_fused_logits_with_mode(prompt, Inkling2WritebackEvalMode::AblateAlphaZero)?;
        let perturbed = self.forward_fused_logits_with_mode(
            prompt,
            Inkling2WritebackEvalMode::PerturbedJevHead { delta: 0.35 },
        )?;
        let unpadded = self.weights.spec.effective_unpadded_vocab();
        let (l2_a0, max_a0) = vec_l2_and_max_diff(
            &trained.logits[..unpadded.min(trained.logits.len())],
            &alpha0.logits[..unpadded.min(alpha0.logits.len())],
        );
        let (l2_pert, max_pert) = vec_l2_and_max_diff(
            &trained.logits[..unpadded.min(trained.logits.len())],
            &perturbed.logits[..unpadded.min(perturbed.logits.len())],
        );
        let ablation_passed = trained.writeback_applied
            && trained.writeback_gate_alpha.abs() > 1e-4
            && l2_a0.is_finite()
            && l2_pert.is_finite()
            && l2_a0 > 1e-4
            && l2_pert > 1e-4;
        Ok(Inkling2WritebackAblationReport {
            trained_gate_alpha: trained.writeback_gate_alpha,
            l2_diff_trained_vs_alpha0: l2_a0,
            max_logit_diff_trained_vs_alpha0: max_a0,
            l2_diff_trained_vs_perturbed_head: l2_pert,
            max_logit_diff_trained_vs_perturbed_head: max_pert,
            ablation_passed,
        })
    }

    /// Runs the 3-way writeback ablation harness across multiple distinct task prompts.
    pub fn run_multi_task_writeback_ablation(
        &self,
        prompts: &[&str],
    ) -> CoreResult<Vec<(String, Inkling2WritebackAblationReport)>> {
        if prompts.is_empty() {
            return Err(CoreError::Config(
                "run_multi_task_writeback_ablation requires at least one prompt",
            ));
        }
        let mut out = Vec::with_capacity(prompts.len());
        for &p in prompts {
            out.push((p.to_string(), self.run_writeback_ablation_harness(p)?));
        }
        Ok(out)
    }

    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        self.generate_tokens_streaming_with_domain(
            IsolationDomainId::authorized_public(),
            prompt,
            max_tokens,
            temperature,
            cancel,
            on_delta,
        )
    }

    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming_with_domain(
        &self,
        domain: IsolationDomainId,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        self.generate_tokens_streaming_with_options(
            domain,
            prompt,
            &TvqPackGenerateOptions {
                max_tokens,
                temperature,
                ..TvqPackGenerateOptions::default()
            },
            cancel,
            on_delta,
        )
    }

    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming_with_options(
        &self,
        domain: IsolationDomainId,
        prompt: &str,
        opts: &TvqPackGenerateOptions,
        cancel: Option<&CancellationToken>,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CoreError::Cancelled("fused Inkling2 TVQPACK cancelled"));
        }
        if !opts.temperature.is_finite() || opts.temperature < 0.0 {
            return Err(CoreError::Config("temperature must be finite >= 0.0"));
        }
        if opts.json_schema.is_some() || opts.json_grammar {
            return Err(CoreError::Unsupported(
                "json_schema/json_grammar constrained decoding is not supported on fused Inkling2 TVQPACK",
            ));
        }
        let wb_mode = opts.effective_writeback_mode()?;
        if opts.writeback_alpha_override.is_some_and(|a| a != 0.0_f32)
            && self.embedded_writeback.is_none()
        {
            return Err(CoreError::Unsupported(
                "fused Inkling2 TVQPACK has no embedded writeback module to apply non-zero writeback_alpha",
            ));
        }
        let max_new = opts.max_tokens.max(1);
        let t_start = std::time::Instant::now();
        let formatted_prompt;
        let effective_prompt = if self.tokenizer.is_some() && !prompt.contains("<|message_") {
            formatted_prompt = format_inkling2_turn_prompt(prompt, "none", true);
            formatted_prompt.as_str()
        } else {
            prompt
        };
        let prompt_ids = self.tokenize_text(effective_prompt)?;
        let prompt_tokens = prompt_ids.len().max(1);
        let ctx_limit = self.context_length();
        if prompt_tokens > ctx_limit || prompt_tokens.saturating_add(max_new) > ctx_limit {
            return Err(CoreError::ResourceExhausted(
                "prompt_tokens + max_tokens exceeds Inkling2 TVQPACK context_length",
            ));
        }

        let static_prefix_len = resolve_inkling2_static_prefix_len(
            effective_prompt,
            &prompt_ids,
            opts.shared_prefix_hint.as_deref(),
            |s| self.tokenize_text(s),
        )?;
        let epoch = self.current_cache_epoch_for_domain_and_mode(
            self.weights.spec.num_passes.max(1),
            domain,
            wb_mode,
        );
        let ctx_digest = opts.cache_context_digest.as_deref().unwrap_or("");
        let active_ssd_kv = wb_mode
            .is_trained_default()
            .then_some(self.ssd_kv.as_ref())
            .flatten();
        let mut obs_wb_applied = false;
        let mut obs_wb_alpha = wb_mode.alpha_override().unwrap_or_else(|| {
            self.embedded_writeback
                .as_ref()
                .map_or(0.0_f32, |w| w.gate_alpha)
        });
        let (mut session, mut cur_logits, restored_prefix, _ssd_lease) =
            prefill_with_l1_and_ssd_kv(
                &self.prefix_cache,
                &epoch,
                active_ssd_kv,
                domain,
                ctx_digest,
                &prompt_ids,
                static_prefix_len,
                &self.weights,
                ctx_limit,
                cancel,
                |sess, slice, compute_logits| {
                    let out =
                        self.prefill_causal_slice(sess, slice, wb_mode, compute_logits, cancel)?;
                    obs_wb_applied |= out.writeback_applied;
                    obs_wb_alpha = out.writeback_gate_alpha;
                    Ok(out)
                },
            )?;

        let eos_id = self.tokenizer.as_ref().map(|t| t.eos_token().0 as usize);
        let has_hf_tok = self.tokenizer.is_some();
        let unpadded_vocab = self.weights.spec.effective_unpadded_vocab();
        let top_lp_k = opts.top_logprobs.max(1);
        let mut token_logprobs: Vec<TvqPackTokenLogprob> = Vec::new();
        let mut fallback_step0_lp: Option<TvqPackTokenLogprob> = None;
        let mut rng_state = opts.seed.unwrap_or_else(|| {
            let mut h = 0x517C_C1B7_2722_0A95_u64;
            for &id in &prompt_ids {
                h = h.wrapping_mul(0x1000_0000_01B3) ^ u64::from(id);
            }
            h | 1
        });
        let mut utf8_buf = Utf8StreamByteBuffer::default();
        let mut emitted_text = String::new();
        let mut emitted_byte_len = 0_usize;
        let max_stop_len = opts
            .stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .map(String::len)
            .max()
            .unwrap_or(0);
        let mut generated_count = 0_usize;
        let mut finish_reason: &'static str = "length";
        let mut ttft_ms = 0.0_f64;
        let mut first_visible_recorded = false;
        let mut decode_start: Option<std::time::Instant> = None;

        for step in 0..max_new {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                finish_reason = "cancelled";
                break;
            }
            let best_tok = sample_token_from_logits(
                &cur_logits,
                unpadded_vocab,
                opts.temperature,
                opts.top_p,
                &mut rng_state,
            );
            let step_lp = if opts.logprobs {
                Some(compute_exact_vocab_token_logprob(
                    &cur_logits,
                    unpadded_vocab,
                    best_tok,
                    top_lp_k,
                    |tid| self.decode_token_bytes(tid),
                )?)
            } else {
                None
            };
            if step == 0 && fallback_step0_lp.is_none() {
                fallback_step0_lp.clone_from(&step_lp);
            }
            let raw_bytes_opt = self
                .tokenizer
                .as_ref()
                .and_then(|t| t.raw_token_bytes(TokenId(best_tok as u32)).ok());
            let raw_lossy = raw_bytes_opt.map(|b| String::from_utf8_lossy(b).into_owned());
            let is_eos = eos_id == Some(best_tok)
                || raw_lossy.as_deref() == Some("<|end_message|>")
                || raw_lossy.as_deref() == Some("<|endoftext|>")
                || best_tok == 200_006;
            if is_eos && generated_count > 0 {
                finish_reason = "stop";
                break;
            }
            if has_hf_tok
                && raw_lossy
                    .as_deref()
                    .is_some_and(|s| s.starts_with("<|") && s.ends_with("|>"))
            {
                if step + 1 < max_new {
                    let next =
                        self.step_causal_session(&mut session, best_tok as u32, wb_mode, true)?;
                    obs_wb_applied |= next.writeback_applied;
                    obs_wb_alpha = next.writeback_gate_alpha;
                    cur_logits = next.logits;
                }
                continue;
            }

            let chunk = if let Some(raw_bytes) = raw_bytes_opt {
                utf8_buf.push_and_drain(raw_bytes)
            } else if !has_hf_tok && generated_count > 0 {
                format!(" tok_{best_tok}")
            } else {
                format!("tok_{best_tok}")
            };

            let prev_emitted_len = emitted_text.len();
            generated_count += 1;
            if !first_visible_recorded && (!chunk.is_empty() || generated_count == 1) {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                decode_start = Some(std::time::Instant::now());
                first_visible_recorded = true;
            }
            emitted_text.push_str(&chunk);

            let mut hit_stop = None;
            for stop in &opts.stop_sequences {
                if !stop.is_empty()
                    && let Some(pos) = emitted_text.find(stop.as_str())
                {
                    hit_stop = Some(hit_stop.map_or(pos, |cur: usize| cur.min(pos)));
                }
            }
            if let Some(cut) = hit_stop {
                if cut > prev_emitted_len
                    && let Some(lp) = step_lp
                {
                    token_logprobs.push(lp);
                }
                emitted_text.truncate(cut);
                if let Some(cb) = on_delta.as_deref_mut()
                    && emitted_text.len() > emitted_byte_len
                {
                    cb(&emitted_text[emitted_byte_len..])?;
                    emitted_byte_len = emitted_text.len();
                }
                finish_reason = "stop";
                break;
            }
            if let Some(lp) = step_lp {
                token_logprobs.push(lp);
            }
            if let Some(cb) = on_delta.as_deref_mut() {
                let safe_end = if max_stop_len == 0 {
                    emitted_text.len()
                } else {
                    let mut idx = emitted_text.len().saturating_sub(max_stop_len);
                    while idx > emitted_byte_len && !emitted_text.is_char_boundary(idx) {
                        idx -= 1;
                    }
                    idx
                };
                if safe_end > emitted_byte_len {
                    cb(&emitted_text[emitted_byte_len..safe_end])?;
                    emitted_byte_len = safe_end;
                }
            }
            if step + 1 < max_new {
                let next =
                    self.step_causal_session(&mut session, best_tok as u32, wb_mode, true)?;
                obs_wb_applied |= next.writeback_applied;
                obs_wb_alpha = next.writeback_gate_alpha;
                cur_logits = next.logits;
            }
        }
        if opts.logprobs
            && token_logprobs.is_empty()
            && let Some(lp0) = fallback_step0_lp
        {
            token_logprobs.push(lp0);
        }
        let tail = utf8_buf.flush_remaining();
        if !tail.is_empty() && finish_reason != "stop" {
            emitted_text.push_str(&tail);
        }
        if let Some(cb) = on_delta
            && emitted_text.len() > emitted_byte_len
        {
            cb(&emitted_text[emitted_byte_len..])?;
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let pure_decode_ms = decode_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let itl_ms = if generated_count > 1 {
            pure_decode_ms / ((generated_count - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = if generated_count > 1 {
            ((generated_count - 1) as f64) / (pure_decode_ms / 1000.0).max(1e-6)
        } else if generated_count == 1 {
            1.0 / (pure_decode_ms / 1000.0).max(1e-6)
        } else {
            0.0
        };

        Ok(TvqPackGenerateReport {
            text: emitted_text,
            prompt_tokens,
            generated_token_count: generated_count,
            restored_prefix,
            finish_reason,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: self.verified_payload_bytes,
            verified_engram_rows_read: 0,
            token_logprobs,
            writeback_applied: obs_wb_applied && obs_wb_alpha != 0.0_f32,
            writeback_gate_alpha: obs_wb_alpha,
        })
    }

    /// Executes a scratch causal Loop-1 pass over `tokens` from `pos = 0`, returning the flattened
    /// per-position Loop-1 hidden states `[tokens.len(), hidden_size]` and the exact window device label.
    pub(crate) fn extract_loop1_window_sequence(
        &self,
        tokens: &[u32],
    ) -> CoreResult<(Vec<f32>, &'static str)> {
        let fallback = [1_u32];
        let seq = if tokens.is_empty() {
            &fallback[..]
        } else {
            tokens
        };
        self.record_executed_context_tokens(seq.len());
        let h = self.weights.spec.hidden_size;
        #[cfg(feature = "rocm")]
        if let Some(ref rocm_mtx) = self.rocm_causal {
            let mut rocm = rocm_mtx
                .lock()
                .map_err(|_| CoreError::Config("ROCm causal Loop-1 mutex poisoned"))?;
            let dev_label = rocm.device_label();
            let all = rocm.extract_loop1_window_sequence(&self.weights, seq)?;
            return Ok((all, dev_label));
        }
        #[cfg(feature = "cuda")]
        if let Some(ref gpu_mtx) = self.cuda_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("CUDA causal Loop-1 mutex poisoned"))?;
            let mut sess = self.start_causal_session();
            let mut all = Vec::with_capacity(seq.len() * h);
            for &tok in seq {
                let step_h = sess.step_token_loop1_only_with_accel(
                    &self.weights,
                    tok,
                    Some(&mut *gpu as &mut dyn Inkling2CausalComputeAccel),
                )?;
                all.extend_from_slice(&step_h);
            }
            return Ok((all, "cuda-resident"));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref gpu_mtx) = self.metal_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("Metal causal Loop-1 mutex poisoned"))?;
            let all = gpu.prefill_loop1_window_sequence(&self.weights, seq)?;
            return Ok((all, "metal-resident"));
        }
        if self.actual_backend_kind() != BackendKind::Cpu
            && self.actual_execution_mode() == DeviceExecutionMode::Resident
        {
            return Err(CoreError::Unsupported(
                "resident hardware accelerator handle missing during Loop-1 sliding-window extraction",
            ));
        }
        let mut sess = self.start_causal_session();
        let mut all = Vec::with_capacity(seq.len() * h);
        for &tok in seq {
            let step_h = sess.step_token_loop1_only(&self.weights, tok)?;
            all.extend_from_slice(&step_h);
        }
        Ok((all, "cpu"))
    }

    /// Extracts causal Loop-1 decision hidden-state probes across `prompt`:
    /// - Single-pass terminal probe when `prompt_tokens <= window_tokens && !force_sliding`
    ///   (preserving sub-45ms System-1 reflex latency on normal short prompts).
    /// - Full terminal probe + overlapping `[window_tokens, window_stride]` windows with newline &
    ///   `32`-token causal-frontier sub-probes when `prompt_tokens > window_tokens || force_sliding`,
    ///   recording exact per-window device provenance (`D12`) and failing closed if any window
    ///   falls back to CPU in `Resident` accelerator mode.
    pub fn extract_loop1_decision_probes(
        &self,
        prompt: &str,
        window_tokens: usize,
        window_stride: usize,
        force_sliding: bool,
    ) -> CoreResult<Inkling2Loop1WindowBatch> {
        if window_tokens < 16 {
            return Err(CoreError::Config("decision window_tokens must be >= 16"));
        }
        if window_stride == 0 || window_stride > window_tokens {
            return Err(CoreError::Config(
                "decision window_stride must be in 1..=window_tokens",
            ));
        }
        let raw_tokens = self.tokenize_text(prompt)?;
        let tokens: Vec<u32> = if raw_tokens.is_empty() {
            vec![1_u32]
        } else {
            raw_tokens
        };
        let total = tokens.len();
        if total > self.context_length() {
            return Err(CoreError::ResourceExhausted(
                "decision prompt token count exceeds Inkling2 TVQPACK context_length",
            ));
        }

        if total <= window_tokens && !force_sliding {
            let mut sess = self.start_causal_session();
            let (hidden, _used_res_gpu) =
                self.step_loop1_batch_with_resident_device(&mut sess, &tokens)?;
            let win_dev = self.causal_decode_device().to_string();
            return finalize_and_verify_window_batch(
                total,
                window_tokens,
                window_stride,
                self.actual_backend_kind(),
                self.actual_execution_mode(),
                vec![win_dev],
                "cpu",
                vec![Inkling2Loop1WindowProbe {
                    window_index: 0,
                    token_start: 0,
                    token_end: total,
                    probe_token_offset: total - 1,
                    hidden,
                    is_full_terminal: true,
                }],
            );
        }

        let h = self.weights.spec.hidden_size;
        let newline_flags: Vec<bool> = tokens
            .iter()
            .map(|&tid| self.decode_token_bytes(tid).contains(&b'\n'))
            .collect();
        let spans = build_line_aligned_sliding_window_spans(
            total,
            window_tokens,
            window_stride,
            Some(&newline_flags),
        )?;
        let mut window_devices = Vec::with_capacity(spans.len());
        let mut probes = Vec::with_capacity(spans.len() * 12);

        for (w_idx, (w_start, w_end)) in spans.iter().copied().enumerate() {
            let win_slice = &tokens[w_start..w_end];
            let (seq_h, win_dev) = self.extract_loop1_window_sequence(win_slice)?;
            window_devices.push(win_dev.to_string());
            let starts_on_clean_line =
                w_start == 0 || newline_flags.get(w_start - 1).copied().unwrap_or(false);
            let min_off = if starts_on_clean_line {
                18
            } else {
                (window_tokens.saturating_sub(window_stride) / 2).max(24)
            };
            let local_offsets = select_window_frontier_offsets(
                win_slice.len(),
                min_off,
                &newline_flags[w_start..w_end],
            );
            let is_last_span = w_end == total;
            for local_p in local_offsets {
                let slice_h = seq_h[local_p * h..(local_p + 1) * h].to_vec();
                let is_terminal = is_last_span && (w_start + local_p + 1 == total);
                probes.push(Inkling2Loop1WindowProbe {
                    window_index: w_idx,
                    token_start: w_start,
                    token_end: w_end,
                    probe_token_offset: w_start + local_p,
                    hidden: slice_h,
                    is_full_terminal: is_terminal,
                });
            }
        }

        finalize_and_verify_window_batch(
            total,
            window_tokens,
            window_stride,
            self.actual_backend_kind(),
            self.actual_execution_mode(),
            window_devices,
            "cpu",
            probes,
        )
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn dummy_probe(idx: usize) -> Inkling2Loop1WindowProbe {
        Inkling2Loop1WindowProbe {
            window_index: idx,
            token_start: idx * 16,
            token_end: (idx + 1) * 16,
            probe_token_offset: (idx + 1) * 16 - 1,
            hidden: vec![0.25_f32; 8],
            is_full_terminal: idx == 2,
        }
    }

    #[test]
    fn d12_window_provenance_enforces_all_windows_on_accelerator_and_rejects_partial_cpu_fallback()
    {
        let probes = vec![dummy_probe(0), dummy_probe(1), dummy_probe(2)];

        // 1. All 3 windows on `rocm-resident` -> `used_resident_gpu == true`, `3` accel, `0` cpu.
        let batch_res = finalize_and_verify_window_batch(
            48,
            16,
            16,
            BackendKind::Rocm,
            DeviceExecutionMode::Resident,
            vec![
                "rocm-resident".to_string(),
                "rocm-resident".to_string(),
                "rocm-resident".to_string(),
            ],
            "cpu",
            probes.clone(),
        )
        .unwrap();
        assert_eq!(batch_res.windows_evaluated, 3);
        assert_eq!(batch_res.windows_on_accelerator, 3);
        assert_eq!(batch_res.windows_on_cpu, 0);
        assert!(batch_res.used_resident_gpu);
        assert_eq!(batch_res.decision_head_device, "cpu");

        // 2. Negative control: 1 of 3 windows falls back to `"cpu"` in `Resident` mode on `Rocm` -> FAIL CLOSED!
        let partial_err = finalize_and_verify_window_batch(
            48,
            16,
            16,
            BackendKind::Rocm,
            DeviceExecutionMode::Resident,
            vec![
                "rocm-resident".to_string(),
                "cpu".to_string(),
                "rocm-resident".to_string(),
            ],
            "cpu",
            probes.clone(),
        );
        assert!(
            partial_err.is_err(),
            "Resident accelerator mode must reject single-window CPU fallback fail-closed"
        );

        // 3. `Streamed` mode on `Rocm`: `windows_on_accelerator == 3`, `windows_on_cpu == 0`,
        //    AND `used_resident_gpu == false` (Streamed NEVER claims resident GPU!).
        let batch_streamed = finalize_and_verify_window_batch(
            48,
            16,
            16,
            BackendKind::Rocm,
            DeviceExecutionMode::Streamed,
            vec![
                "rocm-streamed".to_string(),
                "rocm-streamed".to_string(),
                "rocm-streamed".to_string(),
            ],
            "cpu",
            probes.clone(),
        )
        .unwrap();
        assert_eq!(batch_streamed.windows_on_accelerator, 3);
        assert_eq!(batch_streamed.windows_on_cpu, 0);
        assert!(!batch_streamed.used_resident_gpu);

        // 4. `Hybrid` mode with mixed window devices: `used_resident_gpu == false` (never `|=`).
        let batch_hybrid = finalize_and_verify_window_batch(
            48,
            16,
            16,
            BackendKind::Rocm,
            DeviceExecutionMode::Hybrid,
            vec![
                "rocm-hybrid".to_string(),
                "cpu".to_string(),
                "rocm-hybrid".to_string(),
            ],
            "cpu",
            probes,
        )
        .unwrap();
        assert_eq!(batch_hybrid.windows_on_accelerator, 2);
        assert_eq!(batch_hybrid.windows_on_cpu, 1);
        assert!(!batch_hybrid.used_resident_gpu);
    }
}
