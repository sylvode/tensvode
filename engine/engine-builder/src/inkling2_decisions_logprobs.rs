//! Sliding-window & causal-frontier Loop-1 hidden-state extraction for long-context
//! `/v1/decisions` risk aggregation, exact unpadded vocabulary `log_softmax` (`logprobs=true`)
//! over `Inkling-2` `TVQPACK` logits, and online `writeback_gate` (`alpha`) ablation controls.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;

#[cfg(feature = "cuda")]
use crate::inkling2_fused_decode::Inkling2CausalComputeAccel;
use crate::inkling2_fused_tvqpack::{Inkling2FusedRuntime, Inkling2WritebackEvalMode};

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

/// Batch of causal Loop-1 hidden-state probes covering a short or long (`2K` / `8K`+) prompt.
#[derive(Clone, Debug)]
pub struct Inkling2Loop1WindowBatch {
    pub prompt_tokens: usize,
    pub window_tokens: usize,
    pub window_stride: usize,
    pub windows_evaluated: usize,
    pub used_resident_gpu: bool,
    pub probes: Vec<Inkling2Loop1WindowProbe>,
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

    /// Executes a scratch causal Loop-1 pass over `tokens` from `pos = 0`, returning the flattened
    /// per-position Loop-1 hidden states `[tokens.len(), hidden_size]` and `used_resident_gpu`.
    pub(crate) fn extract_loop1_window_sequence(
        &self,
        tokens: &[u32],
    ) -> CoreResult<(Vec<f32>, bool)> {
        let fallback = [1_u32];
        let seq = if tokens.is_empty() {
            &fallback[..]
        } else {
            tokens
        };
        let h = self.weights.spec.hidden_size;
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
            return Ok((all, true));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref gpu_mtx) = self.metal_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("Metal causal Loop-1 mutex poisoned"))?;
            let all = gpu.prefill_loop1_window_sequence(&self.weights, seq)?;
            return Ok((all, true));
        }
        let mut sess = self.start_causal_session();
        let mut all = Vec::with_capacity(seq.len() * h);
        for &tok in seq {
            let step_h = sess.step_token_loop1_only(&self.weights, tok)?;
            all.extend_from_slice(&step_h);
        }
        Ok((all, false))
    }

    /// Extracts causal Loop-1 decision hidden-state probes across `prompt`:
    /// - Single-pass terminal probe when `prompt_tokens <= window_tokens && !force_sliding`
    ///   (preserving sub-45ms System-1 reflex latency on normal short prompts).
    /// - Full terminal probe + overlapping `[window_tokens, window_stride]` windows with newline &
    ///   `32`-token causal-frontier sub-probes when `prompt_tokens > window_tokens || force_sliding`,
    ///   defeating both preceding-log attention-sink dilution and trailing-token SWA dilution.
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
            let (hidden, used_gpu) =
                self.step_loop1_batch_with_resident_device(&mut sess, &tokens)?;
            return Ok(Inkling2Loop1WindowBatch {
                prompt_tokens: total,
                window_tokens,
                window_stride,
                windows_evaluated: 1,
                used_resident_gpu: used_gpu,
                probes: vec![Inkling2Loop1WindowProbe {
                    window_index: 0,
                    token_start: 0,
                    token_end: total,
                    probe_token_offset: total - 1,
                    hidden,
                    is_full_terminal: true,
                }],
            });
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
        let mut used_gpu = false;
        let mut probes = Vec::with_capacity(spans.len() * 12);

        for (w_idx, (w_start, w_end)) in spans.iter().copied().enumerate() {
            let win_slice = &tokens[w_start..w_end];
            let (seq_h, win_gpu) = self.extract_loop1_window_sequence(win_slice)?;
            used_gpu |= win_gpu;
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

        Ok(Inkling2Loop1WindowBatch {
            prompt_tokens: total,
            window_tokens,
            window_stride,
            windows_evaluated: spans.len(),
            used_resident_gpu: used_gpu,
            probes,
        })
    }
}
