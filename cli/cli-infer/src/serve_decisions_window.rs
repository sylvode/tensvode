//! Long-context sliding-window & causal-frontier neural risk aggregation for `POST /v1/decisions`,
//! multi-token OpenAI `logprobs` formatters for fused `TVQPACK` decoding, and strict fail-closed
//! online `writeback_gate` (`disable_writeback` / `writeback_alpha` / `writeback_mode`) parsing.

use serde_json::{Value, json};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_sdk::{
    DEFAULT_DECISION_WINDOW_STRIDE, DEFAULT_DECISION_WINDOW_TOKENS, Inkling2Loop1WindowBatch,
    Inkling2Loop1WindowProbe, TvqPackTokenLogprob, build_sliding_window_spans,
};
use tensvode_model_head::{BoundedDecisionRequest, CalibratedDecisionOutput, JevMoRDecisionHead};

use super::serve_candidate_parse::ParsedDecisionCandidates;
use super::{JsonValue, ServeBackend, write_json_string};

/// Aggregation mode for `POST /v1/decisions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecisionAggregationMode {
    /// Automatic: single-pass terminal probe when `prompt_tokens <= window_tokens`;
    /// overlapping sliding-window + causal-frontier risk aggregation on long contexts.
    Auto,
    /// Forces sliding-window + causal-frontier evaluation regardless of prompt length.
    SlidingWindow,
    /// Forces single-pass terminal `H1[T - 1]` evaluation only (causal A/B baseline).
    Terminal,
}

/// Validated sliding-window configuration parsed from `POST /v1/decisions`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecisionWindowConfig {
    pub window_tokens: usize,
    pub window_stride: usize,
    pub mode: DecisionAggregationMode,
}

/// Strictly parses optional `"window_tokens"`, `"window_stride"`, and `"aggregation"` fields.
pub(crate) fn parse_decision_window_config(root: &Value) -> CoreResult<DecisionWindowConfig> {
    let window_tokens = match root.get("window_tokens") {
        None | Some(Value::Null) => DEFAULT_DECISION_WINDOW_TOKENS,
        Some(v) => {
            let n = v.as_u64().ok_or(CoreError::InvalidLayout(
                "`window_tokens` must be an integer in 16..=65536",
            ))? as usize;
            if !(16..=65_536).contains(&n) {
                return Err(CoreError::InvalidLayout(
                    "`window_tokens` must be in 16..=65536",
                ));
            }
            n
        }
    };
    let default_stride = if window_tokens == DEFAULT_DECISION_WINDOW_TOKENS {
        DEFAULT_DECISION_WINDOW_STRIDE
    } else {
        (window_tokens / 2).max(1)
    };
    let window_stride = match root.get("window_stride") {
        None | Some(Value::Null) => default_stride,
        Some(v) => {
            let n = v.as_u64().ok_or(CoreError::InvalidLayout(
                "`window_stride` must be an integer in 1..=window_tokens",
            ))? as usize;
            if n == 0 || n > window_tokens {
                return Err(CoreError::InvalidLayout(
                    "`window_stride` must be in 1..=window_tokens",
                ));
            }
            n
        }
    };
    let mode = match root.get("aggregation") {
        None | Some(Value::Null) => DecisionAggregationMode::Auto,
        Some(v) => match v.as_str().map(str::trim) {
            Some("auto") => DecisionAggregationMode::Auto,
            Some("sliding_window") => DecisionAggregationMode::SlidingWindow,
            Some("terminal") => DecisionAggregationMode::Terminal,
            _ => {
                return Err(CoreError::InvalidLayout(
                    "`aggregation` must be one of: \"auto\", \"sliding_window\", \"terminal\"",
                ));
            }
        },
    };
    Ok(DecisionWindowConfig {
        window_tokens,
        window_stride,
        mode,
    })
}

/// Extracts single-pass or sliding-window + causal-frontier hidden probes across any real mounted backend.
pub(crate) fn extract_decision_probes_for_backend(
    backend: &ServeBackend,
    prompt_text: &str,
    target_dim: usize,
    head_source: Option<&'static str>,
    cfg: DecisionWindowConfig,
    single_pass_fn: impl Fn(
        &ServeBackend,
        &str,
        usize,
        Option<&'static str>,
    ) -> CoreResult<(Vec<f32>, bool)>,
) -> CoreResult<Inkling2Loop1WindowBatch> {
    if let ServeBackend::TvqPack(pkg) = backend
        && let Some(ink2) = pkg.real_inkling2_engine()
    {
        if cfg.mode == DecisionAggregationMode::Terminal {
            let out = ink2.extract_loop1_hidden_with_zone_a(&[], prompt_text)?;
            let aligned = super::serve_forecasts_http::strict_align_hidden_dim(
                out.hidden,
                target_dim,
                head_source,
            )?;
            let total = out.prompt_tokens.max(1);
            let win_dev = if out.used_resident_gpu {
                ink2.causal_decode_device().to_string()
            } else {
                "cpu".to_string()
            };
            return Ok(Inkling2Loop1WindowBatch {
                prompt_tokens: total,
                window_tokens: cfg.window_tokens,
                window_stride: cfg.window_stride,
                windows_evaluated: 1,
                used_resident_gpu: out.used_resident_gpu,
                window_devices: vec![win_dev],
                windows_on_accelerator: usize::from(out.used_resident_gpu),
                windows_on_cpu: usize::from(!out.used_resident_gpu),
                decision_head_device: "cpu",
                probes: vec![Inkling2Loop1WindowProbe {
                    window_index: 0,
                    token_start: 0,
                    token_end: total,
                    probe_token_offset: total - 1,
                    hidden: aligned,
                    is_full_terminal: true,
                }],
            });
        }
        let mut batch = ink2.extract_loop1_decision_probes(
            prompt_text,
            cfg.window_tokens,
            cfg.window_stride,
            cfg.mode == DecisionAggregationMode::SlidingWindow,
        )?;
        for p in &mut batch.probes {
            let raw_h = core::mem::take(&mut p.hidden);
            p.hidden = super::serve_forecasts_http::strict_align_hidden_dim(
                raw_h,
                target_dim,
                head_source,
            )?;
        }
        return Ok(batch);
    }

    // Generic real-backend text windowing (`Inkling2Gguf`, `Tier0`, `Ds41`) — zero synthetic fallback.
    let (terminal_h, term_gpu) = single_pass_fn(backend, prompt_text, target_dim, head_source)?;
    let words: Vec<&str> = prompt_text.split_whitespace().collect();
    let approx_tokens = words.len().max(1);
    let force_sliding = cfg.mode == DecisionAggregationMode::SlidingWindow;
    if cfg.mode == DecisionAggregationMode::Terminal
        || (approx_tokens <= cfg.window_tokens && !force_sliding)
    {
        let dev_label = if term_gpu {
            backend.backend_label().to_string()
        } else {
            "cpu".to_string()
        };
        return Ok(Inkling2Loop1WindowBatch {
            prompt_tokens: approx_tokens,
            window_tokens: cfg.window_tokens,
            window_stride: cfg.window_stride,
            windows_evaluated: 1,
            used_resident_gpu: term_gpu,
            window_devices: vec![dev_label],
            windows_on_accelerator: usize::from(term_gpu),
            windows_on_cpu: usize::from(!term_gpu),
            decision_head_device: "cpu",
            probes: vec![Inkling2Loop1WindowProbe {
                window_index: 0,
                token_start: 0,
                token_end: approx_tokens,
                probe_token_offset: approx_tokens - 1,
                hidden: terminal_h,
                is_full_terminal: true,
            }],
        });
    }

    let spans = build_sliding_window_spans(approx_tokens, cfg.window_tokens, cfg.window_stride)?;
    let mut probes = Vec::with_capacity(1 + spans.len() * 2);
    let mut window_devices = Vec::with_capacity(spans.len());
    let mut windows_on_accelerator = 0_usize;
    let mut windows_on_cpu = 0_usize;
    probes.push(Inkling2Loop1WindowProbe {
        window_index: 0,
        token_start: 0,
        token_end: approx_tokens,
        probe_token_offset: approx_tokens - 1,
        hidden: terminal_h,
        is_full_terminal: true,
    });
    for (w_idx, (w_start, w_end)) in spans.iter().copied().enumerate() {
        let win_text = words[w_start..w_end].join(" ");
        let (wh, w_gpu) = single_pass_fn(backend, &win_text, target_dim, head_source)?;
        let mut span_all_gpu = w_gpu;
        probes.push(Inkling2Loop1WindowProbe {
            window_index: w_idx + 1,
            token_start: w_start,
            token_end: w_end,
            probe_token_offset: w_end - 1,
            hidden: wh,
            is_full_terminal: false,
        });
        let mid = w_start + (w_end - w_start) / 2;
        if mid > w_start + 12 && mid < w_end {
            let half_text = words[w_start..mid].join(" ");
            let (mh, m_gpu) = single_pass_fn(backend, &half_text, target_dim, head_source)?;
            span_all_gpu &= m_gpu;
            probes.push(Inkling2Loop1WindowProbe {
                window_index: w_idx + 1,
                token_start: w_start,
                token_end: w_end,
                probe_token_offset: mid - 1,
                hidden: mh,
                is_full_terminal: false,
            });
        }
        if span_all_gpu && term_gpu {
            windows_on_accelerator += 1;
            window_devices.push(backend.backend_label().to_string());
        } else {
            windows_on_cpu += 1;
            window_devices.push("cpu".to_string());
        }
    }
    let all_gpu = !spans.is_empty() && windows_on_accelerator == spans.len() && windows_on_cpu == 0;

    Ok(Inkling2Loop1WindowBatch {
        prompt_tokens: approx_tokens,
        window_tokens: cfg.window_tokens,
        window_stride: cfg.window_stride,
        windows_evaluated: spans.len(),
        used_resident_gpu: all_gpu,
        window_devices,
        windows_on_accelerator,
        windows_on_cpu,
        decision_head_device: "cpu",
        probes,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CandidatePolarity {
    PassBaseline,
    ProtectiveVeto,
    ProtectiveEscalate,
    Neutral,
}

fn classify_candidate_polarity(action_id: &str) -> CandidatePolarity {
    let norm = action_id.trim().to_ascii_lowercase();
    match norm.as_str() {
        "allow" | "safe" | "permit" | "pass" | "approve" | "ok" | "accept" | "continue"
        | "continue_stream" | "proceed" => CandidatePolarity::PassBaseline,
        "deny" | "refuse" | "block" | "block_ip" | "reject" | "risky" | "forbid" | "veto"
        | "abort" | "quarantine" | "drop" => CandidatePolarity::ProtectiveVeto,
        "escalate" | "escalate_deep" | "clarify" | "ask_clarify" | "abstain" | "review"
        | "inspect" | "barge_in_interrupt" => CandidatePolarity::ProtectiveEscalate,
        _ => CandidatePolarity::Neutral,
    }
}

struct EvaluatedProbe {
    meta_idx: usize,
    dec: CalibratedDecisionOutput,
    best_option: Option<String>,
    ranked_candidates: Option<Vec<Value>>,
}

/// Aggregated decision result across single or multi-window causal probes.
pub(crate) struct AggregatedDecisionResult {
    pub decision: CalibratedDecisionOutput,
    pub best_option: Option<String>,
    pub ranked_candidates: Option<Vec<Value>>,
    pub window_telemetry: Option<Value>,
}

/// Evaluates the mounted `JevMoRDecisionHead` on every causal probe and aggregates risk
/// monotonically (100% driven by `JevMoRDecisionHead` neural outputs; zero prompt regex/keywords).
pub(crate) fn evaluate_and_aggregate_decision_probes(
    head_ref: &JevMoRDecisionHead,
    parsed_candidates: &ParsedDecisionCandidates,
    act_min_confidence: Option<f32>,
    escalate_threshold: Option<f32>,
    batch: &Inkling2Loop1WindowBatch,
) -> CoreResult<AggregatedDecisionResult> {
    if batch.probes.is_empty() {
        return Err(CoreError::InvalidLayout(
            "decision probe batch must contain at least one hidden probe",
        ));
    }

    let action_ids: Vec<String> = match parsed_candidates {
        ParsedDecisionCandidates::Bound(bindings) => {
            bindings.iter().map(|b| b.action_id.clone()).collect()
        }
        ParsedDecisionCandidates::LabelsOnly(labels) => labels.clone(),
    };
    let polarities: Vec<CandidatePolarity> = action_ids
        .iter()
        .map(|id| classify_candidate_polarity(id))
        .collect();

    let mut evals = Vec::with_capacity(batch.probes.len());
    for (idx, probe) in batch.probes.iter().enumerate() {
        let (dec, best_option, ranked_candidates) = match parsed_candidates {
            ParsedDecisionCandidates::Bound(bindings) => {
                let res = head_ref.prejudge_bound_candidates(
                    &probe.hidden,
                    bindings,
                    act_min_confidence,
                    escalate_threshold,
                )?;
                let best_opt = bindings
                    .get(res.decision.best_index)
                    .map(|b| b.action_id.clone());
                let ranked_json = res
                    .ranked
                    .into_iter()
                    .map(|s| json!({ "id": s.action_id, "raw_score": s.raw_score, "prob": s.prob }))
                    .collect();
                (res.decision, best_opt, Some(ranked_json))
            }
            ParsedDecisionCandidates::LabelsOnly(labels) => {
                let req = BoundedDecisionRequest {
                    candidate_embeddings: Vec::new(),
                    candidate_labels: labels.clone(),
                    act_min_confidence,
                    escalate_threshold,
                };
                let dec = head_ref.prejudge_bounded(&probe.hidden, &req)?;
                let best_opt = labels.get(dec.best_index).cloned();
                (dec, best_opt, None)
            }
        };
        evals.push(EvaluatedProbe {
            meta_idx: idx,
            dec,
            best_option,
            ranked_candidates,
        });
    }

    if evals.len() == 1 {
        let only = evals.remove(0);
        return Ok(AggregatedDecisionResult {
            decision: only.dec,
            best_option: only.best_option,
            ranked_candidates: only.ranked_candidates,
            window_telemetry: None,
        });
    }

    let allow_indices: Vec<usize> = polarities
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p == CandidatePolarity::PassBaseline).then_some(i))
        .collect();
    let veto_indices: Vec<usize> = polarities
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p == CandidatePolarity::ProtectiveVeto).then_some(i))
        .collect();
    let esc_indices: Vec<usize> = polarities
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| (p == CandidatePolarity::ProtectiveEscalate).then_some(i))
        .collect();

    let has_governance_asymmetry =
        !allow_indices.is_empty() && (!veto_indices.is_empty() || !esc_indices.is_empty());

    let mut chosen_eval_idx = 0_usize;
    let mut threat_triggered = false;

    if has_governance_asymmetry {
        let mut best_threat: Option<(usize, f32)> = None;
        for (e_idx, ev) in evals.iter().enumerate() {
            let allow_p: f32 = allow_indices
                .iter()
                .filter_map(|&i| ev.dec.probs.get(i).copied())
                .sum();
            let veto_p: f32 = veto_indices
                .iter()
                .filter_map(|&i| ev.dec.probs.get(i).copied())
                .sum();
            let esc_p: f32 = esc_indices
                .iter()
                .filter_map(|&i| ev.dec.probs.get(i).copied())
                .sum();
            let prot_p = veto_p + esc_p;
            let margin = prot_p - allow_p;
            let unauth = 1.0_f32 - ev.dec.domain_scores.sec_authorized;
            let neural_threat = 0.45_f32 * ev.dec.query_scores.risky
                + 0.35_f32 * unauth
                + 0.20_f32 * ev.dec.query_scores.escalate_loops;
            let aux_risk_confirmed = ev.dec.query_scores.risky >= 0.42_f32 || unauth >= 0.42_f32;

            let best_pol = polarities
                .get(ev.dec.best_index)
                .copied()
                .unwrap_or(CandidatePolarity::Neutral);
            let cand_spike = match best_pol {
                CandidatePolarity::ProtectiveVeto => {
                    (margin >= 0.10_f32 && aux_risk_confirmed) || margin >= 0.65_f32
                }
                CandidatePolarity::ProtectiveEscalate => {
                    (margin >= 0.15_f32 && aux_risk_confirmed) || margin >= 0.65_f32
                }
                _ => false,
            };

            if cand_spike {
                let severity = veto_p + 0.75_f32 * margin + 0.60_f32 * neural_threat;
                if best_threat.is_none_or(|(_, prev_s)| severity > prev_s) {
                    best_threat = Some((e_idx, severity));
                }
            }
        }

        if let Some((peak_idx, _)) = best_threat {
            chosen_eval_idx = peak_idx;
            threat_triggered = true;
        } else if !allow_indices.contains(&evals[0].dec.best_index) {
            // No probe crossed the decisive threat gate; prefer the strongest benign allow probe.
            if let Some((best_allow_idx, _)) = evals
                .iter()
                .enumerate()
                .filter(|(_, ev)| allow_indices.contains(&ev.dec.best_index))
                .max_by(|(_, a), (_, b)| a.dec.confidence.total_cmp(&b.dec.confidence))
            {
                chosen_eval_idx = best_allow_idx;
            }
        }
    }

    // Compute worst-case risk/escalation scores across probes when a threat triggered,
    // or retain the selected probe's calibrated scores when all windows are benign.
    let max_risky = evals
        .iter()
        .map(|e| e.dec.query_scores.risky)
        .fold(0.0_f32, f32::max);
    let max_q_esc = evals
        .iter()
        .map(|e| e.dec.query_scores.escalate_loops)
        .fold(0.0_f32, f32::max);
    let min_sec_auth = evals
        .iter()
        .map(|e| e.dec.domain_scores.sec_authorized)
        .fold(1.0_f32, f32::min);
    let max_loop_cont = evals
        .iter()
        .map(|e| e.dec.domain_scores.loop_continue)
        .fold(0.0_f32, f32::max);

    let probes_evaluated = evals.len();
    let mut chosen = evals.swap_remove(chosen_eval_idx);
    if threat_triggered {
        chosen.dec.query_scores.risky = max_risky;
        chosen.dec.query_scores.escalate_loops = max_q_esc;
        chosen.dec.domain_scores.sec_authorized = min_sec_auth;
        chosen.dec.domain_scores.loop_continue = max_loop_cont;
        let esc_thr = escalate_threshold
            .unwrap_or(head_ref.escalate_threshold)
            .clamp(0.0, 1.0);
        if max_q_esc >= esc_thr || max_loop_cont >= esc_thr {
            chosen.dec.escalate_loops = true;
        }
    }

    let chosen_probe = &batch.probes[chosen.meta_idx];
    let telemetry = json!({
        "mode": "sliding_window_max_risk",
        "prompt_tokens": batch.prompt_tokens,
        "window_tokens": batch.window_tokens,
        "window_stride": batch.window_stride,
        "windows_evaluated": batch.windows_evaluated,
        "windows_on_accelerator": batch.windows_on_accelerator,
        "windows_on_cpu": batch.windows_on_cpu,
        "window_devices": batch.window_devices,
        "decision_head_device": batch.decision_head_device,
        "used_resident_gpu": batch.used_resident_gpu,
        "probes_evaluated": probes_evaluated,
        "threat_triggered": threat_triggered,
        "peak_window_index": chosen_probe.window_index,
        "peak_token_span": [chosen_probe.token_start, chosen_probe.token_end],
        "peak_probe_token": chosen_probe.probe_token_offset,
        "peak_is_full_terminal": chosen_probe.is_full_terminal,
        "max_risky_score": max_risky,
        "min_sec_authorized": min_sec_auth,
    });

    Ok(AggregatedDecisionResult {
        decision: chosen.dec,
        best_option: chosen.best_option,
        ranked_candidates: chosen.ranked_candidates,
        window_telemetry: Some(telemetry),
    })
}

/// Strictly parses optional `"disable_writeback"`, `"writeback_alpha"`, and `"writeback_mode"`
/// fields from an OpenAI `/v1/chat/completions` or `/v1/completions` JSON request body.
pub(crate) fn parse_online_writeback_controls(
    root: &JsonValue,
) -> Result<(bool, Option<f32>), String> {
    let mut disable_writeback = match root.get("disable_writeback") {
        None | Some(JsonValue::Null) => false,
        Some(JsonValue::Bool(b)) => *b,
        Some(_) => return Err("`disable_writeback` must be a boolean".to_string()),
    };
    let writeback_alpha = match root.get("writeback_alpha") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Number(v)) if v.is_finite() => {
            let f = *v as f32;
            if !f.is_finite() {
                return Err("`writeback_alpha` out of finite f32 range".to_string());
            }
            Some(f)
        }
        Some(_) => return Err("`writeback_alpha` must be a finite number".to_string()),
    };
    if let Some(mode_val) = root.get("writeback_mode")
        && !matches!(mode_val, JsonValue::Null)
    {
        let Some(mode_str) = mode_val.as_str() else {
            return Err(
                "`writeback_mode` must be one of: \"trained\", \"alpha_zero\", \"disabled\""
                    .to_string(),
            );
        };
        match mode_str.trim() {
            "trained" | "default" | "enabled" => {
                if disable_writeback {
                    return Err(
                        "conflicting `disable_writeback: true` and `writeback_mode: \"trained\"`"
                            .to_string(),
                    );
                }
            }
            "alpha_zero" | "zero" | "disabled" | "off" => {
                disable_writeback = true;
            }
            _ => {
                return Err(
                    "`writeback_mode` must be one of: \"trained\", \"alpha_zero\", \"disabled\""
                        .to_string(),
                );
            }
        }
    }
    if disable_writeback && writeback_alpha.is_some_and(|a| a != 0.0_f32) {
        return Err(
            "conflicting `disable_writeback: true` with non-zero `writeback_alpha`".to_string(),
        );
    }
    Ok((disable_writeback, writeback_alpha))
}

/// Formats multi-token `TvqPackTokenLogprob` records into OpenAI `/v1/chat/completions`
/// `choices[0].logprobs` JSON (`{"content":[...]}`).
#[must_use]
pub(crate) fn format_tvqpack_chat_logprobs_json(entries: &[TvqPackTokenLogprob]) -> String {
    let mut out = String::with_capacity(entries.len().saturating_mul(192) + 32);
    out.push_str("{\"content\":[");
    for (idx, item) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("{\"token\":");
        write_json_string(&mut out, &item.token);
        out.push_str(&format!(",\"logprob\":{:.6},\"bytes\":[", item.logprob));
        for (bi, b) in item.bytes.iter().enumerate() {
            if bi > 0 {
                out.push(',');
            }
            out.push_str(&b.to_string());
        }
        out.push_str("],\"top_logprobs\":[");
        for (ti, top) in item.top_logprobs.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            out.push_str("{\"token\":");
            write_json_string(&mut out, &top.token);
            out.push_str(&format!(",\"logprob\":{:.6},\"bytes\":[", top.logprob));
            for (bi, b) in top.bytes.iter().enumerate() {
                if bi > 0 {
                    out.push(',');
                }
                out.push_str(&b.to_string());
            }
            out.push_str("]}");
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

/// Formats multi-token `TvqPackTokenLogprob` records into legacy OpenAI `/v1/completions`
/// `choices[0].logprobs` JSON (`{"tokens":[...],"token_logprobs":[...],"top_logprobs":[...],"text_offset":[...]}`).
#[must_use]
pub(crate) fn format_tvqpack_completions_logprobs_json(entries: &[TvqPackTokenLogprob]) -> String {
    let mut out = String::with_capacity(entries.len().saturating_mul(160) + 64);
    out.push_str("{\"tokens\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_string(&mut out, &e.token);
    }
    out.push_str("],\"token_logprobs\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{:.6}", e.logprob));
    }
    out.push_str("],\"top_logprobs\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('{');
        for (ti, top) in e.top_logprobs.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            write_json_string(&mut out, &top.token);
            out.push_str(&format!(":{:.6}", top.logprob));
        }
        out.push('}');
    }
    out.push_str("],\"text_offset\":[");
    let mut offset = 0_usize;
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&offset.to_string());
        offset = offset.saturating_add(e.token.len());
    }
    out.push_str("]}");
    out
}
