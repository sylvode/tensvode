//! Post-Training v2.1 PT-02 (dual-template versioned renderer + bounded causal windowing/packing)
//! and PT-03 (DistributionSpec, ScoreCacheKey, and exact PolicyScorer with FP32/FP64 parity).

use std::fmt::Write as _;

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_loader_manifest::sha2::{Sha256Stream, hex_lower, sha256};
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_state::MaterializedModelState;

use crate::rsi_data::{PrxTrajectorySample, TrajectoryRole};

/// Explicit versioned template identity (`Spec §6.1 D-04`, `R08`, `R21`).
/// Different templates NEVER alias each other; each produces a distinct `template_id` and SHA-256.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TemplateId {
    TvChatMlV1,
    InklingOfficialV1 { effort_milli: u16 },
    TvToolTemplateV1,
}

impl TemplateId {
    #[must_use]
    pub fn canonical_id(&self) -> String {
        match *self {
            Self::TvChatMlV1 => "tv-chatml-v1".to_string(),
            Self::InklingOfficialV1 { effort_milli } => {
                format!("inkling2-official-v1:effort={effort_milli}")
            }
            Self::TvToolTemplateV1 => "tv-tool-text-v1".to_string(),
        }
    }

    #[must_use]
    pub fn template_sha256(&self) -> String {
        hex_lower(&sha256(self.canonical_id().as_bytes()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedSpan {
    pub role: TrajectoryRole,
    pub byte_start: usize,
    pub byte_end: usize,
    pub supervise: bool,
    pub is_stop_token: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedTrajectory {
    pub template_id: String,
    pub template_sha256: String,
    pub text: String,
    pub spans: Vec<RenderedSpan>,
}

/// Renders a validated PRX trajectory using an explicit versioned `TemplateId`, producing exact
/// byte spans so assistant actions AND genuine assistant stop markers are supervised while system,
/// user, tool results, and formatting newlines are strictly masked (`R08`, `R16`).
pub fn render_trajectory_with_template(
    sample: &PrxTrajectorySample,
    template: TemplateId,
) -> CoreResult<RenderedTrajectory> {
    if sample.messages.is_empty() {
        return Err(CoreError::Config("cannot render empty trajectory"));
    }
    let mut text = String::new();
    let mut spans = Vec::new();

    for msg in &sample.messages {
        let (hdr, stop_tok, sep_after_stop) = match template {
            TemplateId::TvChatMlV1 => {
                let role_str = match msg.role {
                    TrajectoryRole::System => "system",
                    TrajectoryRole::User => "user",
                    TrajectoryRole::Assistant => "assistant",
                    TrajectoryRole::Tool => "tool",
                };
                (format!("<|im_start|>{role_str}\n"), "<|im_end|>", "\n")
            }
            TemplateId::InklingOfficialV1 { effort_milli } => {
                let hdr = match msg.role {
                    TrajectoryRole::System => {
                        format!(
                            "<|start|>system<|effort|>{:.1}<|message|>",
                            f64::from(effort_milli) / 1000.0
                        )
                    }
                    TrajectoryRole::User => "<|start|>user<|message|>".to_string(),
                    TrajectoryRole::Assistant => "<|start|>assistant<|message|>".to_string(),
                    TrajectoryRole::Tool => {
                        let cid = msg.tool_call_id.as_deref().unwrap_or("");
                        format!("<|start|>tool:{cid}<|message|>")
                    }
                };
                (hdr, "<|return|>", "")
            }
            TemplateId::TvToolTemplateV1 => {
                let role_str = match msg.role {
                    TrajectoryRole::System => "system",
                    TrajectoryRole::User => "user",
                    TrajectoryRole::Assistant => "assistant",
                    TrajectoryRole::Tool => "tool",
                };
                (format!("### {role_str}\n"), "<|end_turn|>", "\n")
            }
        };

        let h_start = text.len();
        text.push_str(&hdr);
        spans.push(RenderedSpan {
            role: msg.role,
            byte_start: h_start,
            byte_end: text.len(),
            supervise: false,
            is_stop_token: false,
        });

        let mut payload = msg.content.clone();
        if msg.role == TrajectoryRole::Assistant && !msg.tool_calls.is_empty() {
            for tc in &msg.tool_calls {
                if !payload.is_empty() {
                    payload.push('\n');
                }
                match template {
                    TemplateId::InklingOfficialV1 { .. } => {
                        let _ = write!(
                            payload,
                            "<|call|>{{\"name\":\"{}\",\"arguments\":{}}}<|end_call|>",
                            tc.name, tc.arguments
                        );
                    }
                    TemplateId::TvChatMlV1 | TemplateId::TvToolTemplateV1 => {
                        let _ = write!(
                            payload,
                            "<tool_call>{{\"name\":\"{}\",\"arguments\":{}}}</tool_call>",
                            tc.name, tc.arguments
                        );
                    }
                }
            }
        }

        let is_assistant = msg.role == TrajectoryRole::Assistant;
        let p_start = text.len();
        text.push_str(&payload);
        if text.len() > p_start {
            spans.push(RenderedSpan {
                role: msg.role,
                byte_start: p_start,
                byte_end: text.len(),
                supervise: is_assistant,
                is_stop_token: false,
            });
        }

        // Spec §3.2 #3: Supervise genuine assistant termination marker; mask formatting newline.
        let s_start = text.len();
        text.push_str(stop_tok);
        spans.push(RenderedSpan {
            role: msg.role,
            byte_start: s_start,
            byte_end: text.len(),
            supervise: is_assistant,
            is_stop_token: true,
        });

        if !sep_after_stop.is_empty() {
            let n_start = text.len();
            text.push_str(sep_after_stop);
            spans.push(RenderedSpan {
                role: msg.role,
                byte_start: n_start,
                byte_end: text.len(),
                supervise: false,
                is_stop_token: false,
            });
        }
    }

    Ok(RenderedTrajectory {
        template_id: template.canonical_id(),
        template_sha256: template.template_sha256(),
        text,
        spans,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowStrategy {
    Quarantine,
    CausalWindowOverlap { overlap_tokens: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowedTokenBlock {
    pub input_ids: Vec<u32>,
    pub target_ids: Vec<Option<usize>>,
    pub position_ids: Vec<usize>,
    pub doc_reset_indices: Vec<usize>,
    pub supervised_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowingReport {
    pub blocks: Vec<WindowedTokenBlock>,
    pub quarantined: bool,
    pub original_supervised_tokens: usize,
    pub emitted_supervised_tokens: usize,
}

/// Converts a single sequence `(full_tokens, per_token_supervise)` into bounded blocks `<= max_seq_len`.
/// Guarantees (`R16`):
/// - In `CausalWindowOverlap`, overlap tokens provide context ONLY (`target = None`), so every
///   original supervised token is scored AT MOST ONCE (`emitted_supervised == original_supervised`).
/// - In `Quarantine`, sequences longer than `max_seq_len` are explicitly quarantined without lossy silent truncation.
pub fn build_bounded_causal_windows(
    full_tokens: &[u32],
    per_token_supervise: &[bool],
    max_seq_len: usize,
    strategy: OverflowStrategy,
) -> CoreResult<WindowingReport> {
    if max_seq_len < 2 {
        return Err(CoreError::Config("max_seq_len must be >= 2"));
    }
    if full_tokens.len() != per_token_supervise.len() {
        return Err(CoreError::InvalidLayout(
            "full_tokens and per_token_supervise length mismatch",
        ));
    }
    if full_tokens.len() < 2 {
        return Ok(WindowingReport {
            blocks: Vec::new(),
            quarantined: false,
            original_supervised_tokens: 0,
            emitted_supervised_tokens: 0,
        });
    }
    // Single causal shift: position `i` predicts `full_tokens[i + 1]` iff `per_token_supervise[i + 1]`.
    let orig_sup = per_token_supervise[1..].iter().filter(|&&s| s).count();

    if full_tokens.len() <= max_seq_len {
        let input_ids = full_tokens[..full_tokens.len() - 1].to_vec();
        let mut target_ids = Vec::with_capacity(input_ids.len());
        let mut sup = 0_usize;
        for pos in 0..input_ids.len() {
            if per_token_supervise[pos + 1] {
                target_ids.push(Some(full_tokens[pos + 1] as usize));
                sup += 1;
            } else {
                target_ids.push(None);
            }
        }
        let position_ids = (0..input_ids.len()).collect();
        return Ok(WindowingReport {
            blocks: vec![WindowedTokenBlock {
                input_ids,
                target_ids,
                position_ids,
                doc_reset_indices: vec![0],
                supervised_tokens: sup,
            }],
            quarantined: false,
            original_supervised_tokens: orig_sup,
            emitted_supervised_tokens: sup,
        });
    }

    match strategy {
        OverflowStrategy::Quarantine => Ok(WindowingReport {
            blocks: Vec::new(),
            quarantined: true,
            original_supervised_tokens: orig_sup,
            emitted_supervised_tokens: 0,
        }),
        OverflowStrategy::CausalWindowOverlap { overlap_tokens } => {
            if overlap_tokens >= max_seq_len - 1 {
                return Err(CoreError::Config(
                    "overlap_tokens must be strictly less than max_seq_len - 1",
                ));
            }
            let stride = max_seq_len - 1 - overlap_tokens;
            let mut blocks = Vec::new();
            let mut emitted_sup = 0_usize;
            let mut start = 0_usize;
            let mut first_unscored_target = 1_usize;

            while start + 1 < full_tokens.len() {
                let end = (start + max_seq_len).min(full_tokens.len());
                let slice = &full_tokens[start..end];
                let input_ids = slice[..slice.len() - 1].to_vec();
                let mut target_ids = Vec::with_capacity(input_ids.len());
                let mut sup = 0_usize;
                for local_pos in 0..input_ids.len() {
                    let global_target = start + local_pos + 1;
                    if global_target >= first_unscored_target && per_token_supervise[global_target]
                    {
                        target_ids.push(Some(full_tokens[global_target] as usize));
                        sup += 1;
                    } else {
                        target_ids.push(None);
                    }
                }
                first_unscored_target = first_unscored_target.max(end);
                emitted_sup += sup;
                blocks.push(WindowedTokenBlock {
                    position_ids: (start..start + input_ids.len()).collect(),
                    input_ids,
                    target_ids,
                    doc_reset_indices: vec![0],
                    supervised_tokens: sup,
                });
                if end == full_tokens.len() {
                    break;
                }
                start += stride;
            }
            Ok(WindowingReport {
                blocks,
                quarantined: false,
                original_supervised_tokens: orig_sup,
                emitted_supervised_tokens: emitted_sup,
            })
        }
    }
}

/// Packs multiple short documents into one bounded block `<= max_seq_len`, resetting `position_ids`
/// to 0 at every document boundary and masking cross-document transition targets (`R16`).
pub fn pack_documents_with_boundary_reset(
    docs: &[(&[u32], &[bool])],
    max_seq_len: usize,
) -> CoreResult<Vec<WindowedTokenBlock>> {
    if max_seq_len < 2 {
        return Err(CoreError::Config("max_seq_len must be >= 2"));
    }
    let mut blocks = Vec::new();
    let mut cur_in: Vec<u32> = Vec::new();
    let mut cur_tgt: Vec<Option<usize>> = Vec::new();
    let mut cur_pos: Vec<usize> = Vec::new();
    let mut cur_resets: Vec<usize> = Vec::new();
    let mut cur_sup = 0_usize;

    let flush = |blocks: &mut Vec<WindowedTokenBlock>,
                 cur_in: &mut Vec<u32>,
                 cur_tgt: &mut Vec<Option<usize>>,
                 cur_pos: &mut Vec<usize>,
                 cur_resets: &mut Vec<usize>,
                 cur_sup: &mut usize| {
        if !cur_in.is_empty() {
            blocks.push(WindowedTokenBlock {
                input_ids: std::mem::take(cur_in),
                target_ids: std::mem::take(cur_tgt),
                position_ids: std::mem::take(cur_pos),
                doc_reset_indices: std::mem::take(cur_resets),
                supervised_tokens: *cur_sup,
            });
            *cur_sup = 0;
        }
    };

    for &(toks, mask) in docs {
        if toks.len() != mask.len() || toks.len() < 2 {
            continue;
        }
        let doc_steps = toks.len() - 1;
        if doc_steps > max_seq_len {
            return Err(CoreError::Config(
                "pack_documents_with_boundary_reset received document longer than max_seq_len",
            ));
        }
        if !cur_in.is_empty() && cur_in.len() + doc_steps > max_seq_len {
            flush(
                &mut blocks,
                &mut cur_in,
                &mut cur_tgt,
                &mut cur_pos,
                &mut cur_resets,
                &mut cur_sup,
            );
        }
        cur_resets.push(cur_in.len());
        for p in 0..doc_steps {
            cur_in.push(toks[p]);
            cur_pos.push(p); // Explicitly reset to 0 at every document boundary!
            if mask[p + 1] {
                cur_tgt.push(Some(toks[p + 1] as usize));
                cur_sup += 1;
            } else {
                cur_tgt.push(None);
            }
        }
    }
    flush(
        &mut blocks,
        &mut cur_in,
        &mut cur_tgt,
        &mut cur_pos,
        &mut cur_resets,
        &mut cur_sup,
    );
    Ok(blocks)
}

/// Complete distribution specification bound to every scoring call & cache key (`Spec §2.3`, `PT-03`).
#[derive(Clone, Debug, PartialEq)]
pub struct DistributionSpec {
    pub temperature: f64,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: f64,
    pub history_window: usize,
    pub allowed_vocab_digest: String,
    pub grammar_digest: Option<String>,
    pub softcap: Option<f64>,
    pub spec_version: String,
}

impl Default for DistributionSpec {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            min_p: None,
            repetition_penalty: 1.0,
            history_window: 0,
            allowed_vocab_digest: "full-vocab".to_string(),
            grammar_digest: None,
            softcap: None,
            spec_version: "tv-dist-v1".to_string(),
        }
    }
}

impl DistributionSpec {
    /// Spec §2.3 v1 training constraint: temperature=1, no truncation, neutral repetition penalty,
    /// full allowed vocab, no grammar override.
    pub fn validate_for_v1_training(&self) -> CoreResult<()> {
        if (self.temperature - 1.0).abs() > 1e-12 {
            return Err(CoreError::Unsupported(
                "v1 training PolicyScorer requires temperature == 1.0",
            ));
        }
        if self.top_k.is_some() || self.top_p.is_some() || self.min_p.is_some() {
            return Err(CoreError::Unsupported(
                "v1 training PolicyScorer disallows top_k/top_p/min_p truncation",
            ));
        }
        if (self.repetition_penalty - 1.0).abs() > 1e-12 {
            return Err(CoreError::Unsupported(
                "v1 training PolicyScorer requires neutral repetition_penalty == 1.0",
            ));
        }
        if self.grammar_digest.is_some() {
            return Err(CoreError::Unsupported(
                "v1 training PolicyScorer disallows grammar-constrained distribution mismatch",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn digest_hex(&self) -> String {
        let repr = format!(
            "v={}|t={:.12}|tk={:?}|tp={:?}|mp={:?}|rp={:.12}|hw={}|av={}|gr={:?}|sc={:?}",
            self.spec_version,
            self.temperature,
            self.top_k,
            self.top_p,
            self.min_p,
            self.repetition_penalty,
            self.history_window,
            self.allowed_vocab_digest,
            self.grammar_digest,
            self.softcap,
        );
        hex_lower(&sha256(repr.as_bytes()))
    }
}

/// Complete scoring cache key (`Spec §2.3`, `PT-03`): changing ANY input, mask, snapshot, or
/// allowed-vocab/distribution field immediately invalidates the cache key.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ScoreCacheKey {
    pub snapshot_id: String,
    pub digest: String,
}

impl ScoreCacheKey {
    #[must_use]
    pub fn compute(
        snapshot_id: &str,
        input_ids: &[u32],
        target_ids: &[Option<usize>],
        dist: &DistributionSpec,
        precision: &str,
        algo_version: &str,
    ) -> Self {
        let mut h = Sha256Stream::new();
        h.update(snapshot_id.as_bytes());
        h.update(b"|");
        h.update(&(input_ids.len() as u64).to_le_bytes());
        for &id in input_ids {
            h.update(&id.to_le_bytes());
        }
        h.update(b"|");
        for tgt in target_ids {
            match tgt {
                Some(v) => {
                    h.update(&[1]);
                    h.update(&(*v as u64).to_le_bytes());
                }
                None => h.update(&[0]),
            }
        }
        h.update(b"|");
        h.update(dist.digest_hex().as_bytes());
        h.update(b"|");
        h.update(precision.as_bytes());
        h.update(b"|");
        h.update(algo_version.as_bytes());
        Self {
            snapshot_id: snapshot_id.to_string(),
            digest: h.finalize_hex(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct SequenceScoreReport {
    pub cache_key: ScoreCacheKey,
    pub per_token_logp_f32: Vec<f32>,
    pub per_token_logp_f64: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub sum_logp_f64: f64,
    pub mean_nll_f64: f64,
    pub max_fp32_vs_fp64_abs_err: f64,
}

/// Exact frozen `PolicyScorer` implementation (`PT-03`): computes exact per-token log-probabilities
/// in both FP32 and FP64 reference precision, respecting `softcap`, masking, and `DistributionSpec`.
pub fn score_frozen_sequence(
    model: &HybridSecurityModel,
    snapshot_id: &str,
    input_ids: &[u32],
    target_ids: &[Option<usize>],
    dist: &DistributionSpec,
) -> CoreResult<SequenceScoreReport> {
    dist.validate_for_v1_training()?;
    if input_ids.is_empty() || input_ids.len() != target_ids.len() {
        return Err(CoreError::InvalidLayout(
            "score_frozen_sequence requires non-empty input_ids and target_ids of equal length",
        ));
    }
    let backend: Box<dyn ComputeBackend> = {
        #[cfg(feature = "cpu")]
        {
            Box::new(tensvode_cpu_core::CpuBackend::new(4))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Box::new(tensvode_engine_sdk::PortableScalarBackend::new())
        }
    };
    let mut ctx = ExecutionContext::eager();
    let empty_state = MaterializedModelState::empty(
        model.gqa_blocks.len(),
        model.recurrent_blocks.len(),
        model.config.hidden_dim,
    );
    let toks: Vec<TokenId> = input_ids.iter().map(|&id| TokenId(id)).collect();
    let fwd = model.forward_causal_staged(&toks, &empty_state, None, backend.as_ref(), &mut ctx)?;
    let vocab = fwd.vocab_size;

    let mut per_token_logp_f32 = Vec::with_capacity(input_ids.len());
    let mut per_token_logp_f64 = Vec::with_capacity(input_ids.len());
    let mut valid_mask = Vec::with_capacity(input_ids.len());
    let mut sum_logp = 0.0_f64;
    let mut valid_cnt = 0_usize;
    let mut max_err = 0.0_f64;

    for (pos, tgt_opt) in target_ids.iter().enumerate() {
        let Some(tgt) = *tgt_opt else {
            per_token_logp_f32.push(0.0);
            per_token_logp_f64.push(0.0);
            valid_mask.push(false);
            continue;
        };
        if tgt >= vocab {
            return Err(CoreError::InvalidLayout("target token id >= vocab_size"));
        }
        let row = &fwd.lm_logits[pos * vocab..(pos + 1) * vocab];

        // FP64 independent reference.
        let apply_cap_f64 = |v: f64| match dist.softcap {
            Some(c) => c * (v / c).tanh(),
            None => v,
        };
        let max_64 = row
            .iter()
            .map(|&v| apply_cap_f64(f64::from(v)))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_64: f64 = row
            .iter()
            .map(|&v| (apply_cap_f64(f64::from(v)) - max_64).exp())
            .sum();
        let lp_64 = apply_cap_f64(f64::from(row[tgt])) - (max_64 + sum_64.ln());

        // FP32 path.
        let apply_cap_f32 = |v: f32| match dist.softcap {
            Some(c) => (c as f32) * (v / (c as f32)).tanh(),
            None => v,
        };
        let max_32 = row
            .iter()
            .map(|&v| apply_cap_f32(v))
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_32: f32 = row.iter().map(|&v| (apply_cap_f32(v) - max_32).exp()).sum();
        let lp_32 = apply_cap_f32(row[tgt]) - (max_32 + sum_32.ln());

        max_err = max_err.max((f64::from(lp_32) - lp_64).abs());
        per_token_logp_f32.push(lp_32);
        per_token_logp_f64.push(lp_64);
        valid_mask.push(true);
        sum_logp += lp_64;
        valid_cnt += 1;
    }

    let mean_nll = if valid_cnt > 0 {
        -sum_logp / (valid_cnt as f64)
    } else {
        0.0
    };
    let cache_key = ScoreCacheKey::compute(
        snapshot_id,
        input_ids,
        target_ids,
        dist,
        "fp32_vs_fp64",
        "tv-scorer-v1",
    );
    Ok(SequenceScoreReport {
        cache_key,
        per_token_logp_f32,
        per_token_logp_f64,
        valid_mask,
        sum_logp_f64: sum_logp,
        mean_nll_f64: mean_nll,
        max_fp32_vs_fp64_abs_err: max_err,
    })
}
