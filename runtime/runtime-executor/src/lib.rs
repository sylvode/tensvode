//! `tensvode-runtime-executor` — Full execution engine for all 5 security task contracts:
//! `generate` (AR + speculative MTP verify/commit + stop-string holdback + prefix cache safety),
//! `classify/score` (zero-KV bidirectional + sliding-window aggregation),
//! `sequence_tag/redact` (zero-KV bidirectional + `SensitiveUnion` / `MaxInteriorMargin` + UTF-8 safe `ByteSpan`),
//! `embed` (L2-normalized `embedding_space_id`), and `rerank` (joint query-candidate scoring).

use tensvode_backend_core::{
    BackendResidentLayerWeights, BackendResidentSpec, ComputeBackend, ExecutionContext,
    ResidentDecodeSession,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{ByteSpan, TokenId};
use tensvode_decode_commit::commit_staged_model_step;
use tensvode_decode_core::{FinishReason, SamplingRng, SequenceFrontierState};
use tensvode_decode_logits::compute_filtered_distribution_f64;
use tensvode_decode_mtp::propose_mtp_chain;
use tensvode_decode_prefill::prefill_to_frontier;
use tensvode_decode_sampling::sample_next_token;
use tensvode_decode_speculative::AdaptiveVerifyWidthController;
use tensvode_decode_stream::{StopStringStreamController, Utf8StreamDetokenizer};
use tensvode_decode_verify::verify_speculative_chain;
use tensvode_kv_core::PageShareEligibility;
use tensvode_model_core::HybridSecurityModel;
use tensvode_model_head::PoolingStrategy;
use tensvode_model_state::MaterializedModelState;
use tensvode_runtime_request::{
    ClassifyRequest, ClassifyResponse, EmbedRequest, EmbedResponse, GenerateRequest,
    GenerateResponse, LengthOverflowPolicy, RedactRequest, RedactResponse, RerankItem,
    RerankRequest, RerankResponse, TagOverlapResolution, TaggedSpan, TruncationReport,
    WindowScoreAggregation,
};

/// Default logical maximum sequence length for GPU-resident KV caches (1M baseline; physical KV
/// starts at 4,096 tokens and grows dynamically on demand up to `1,048,576`).
pub const RESIDENT_MAX_SEQ_LEN: usize = 1_048_576;

pub struct RuntimeExecutor;

impl RuntimeExecutor {
    /// Attempts to construct a persistent backend-resident decode session for pure GQA Transformers.
    pub fn try_create_resident_session(
        model: &HybridSecurityModel,
        backend: &dyn ComputeBackend,
    ) -> CoreResult<Option<Box<dyn ResidentDecodeSession>>> {
        if !model.recurrent_blocks.is_empty()
            || model.gqa_blocks.is_empty()
            || model.config.head_dim == 0
            || model.config.head_dim > 256
            || model.config.head_dim % 2 != 0
        {
            return Ok(None);
        }
        let seq_cap = std::env::var("TV_MAX_SEQ_LEN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(RESIDENT_MAX_SEQ_LEN);
        let max_seq_len = seq_cap.max(model.config.max_context_window as usize);
        let spec = BackendResidentSpec {
            vocab_size: model.config.vocab_size,
            hidden_dim: model.config.hidden_dim,
            num_layers: model.gqa_blocks.len(),
            num_q_heads: model.config.num_q_heads,
            num_kv_heads: model.config.num_kv_heads,
            head_dim: model.config.head_dim,
            ffn_dim: model.config.ffn_dim,
            max_seq_len,
            rms_eps: model.config.rms_eps,
            rope_theta: model.config.rope_theta,
        };
        let mut layers = Vec::with_capacity(model.gqa_blocks.len());
        for (attn_norm, gqa, ffn_norm, ffn) in &model.gqa_blocks {
            layers.push(BackendResidentLayerWeights {
                attn_norm: &attn_norm.weight,
                q_w: &gqa.q_proj.weight,
                k_w: &gqa.k_proj.weight,
                v_w: &gqa.v_proj.weight,
                o_w: &gqa.o_proj.weight,
                q_bias: gqa.q_bias.as_deref(),
                k_bias: gqa.k_bias.as_deref(),
                v_bias: gqa.v_bias.as_deref(),
                ffn_norm: &ffn_norm.weight,
                gate_w: &ffn.gate_proj.weight,
                up_w: &ffn.up_proj.weight,
                down_w: &ffn.down_proj.weight,
            });
        }
        backend.create_resident_decode_session(
            &spec,
            &model.embedding.table,
            &layers,
            &model.final_norm.weight,
            &model.heads.lm_head.weight,
        )
    }

    /// Executes autoregressive generation directly on a pre-uploaded device-resident decode session.
    pub fn execute_generate_resident<F>(
        session: &mut dyn ResidentDecodeSession,
        model: &HybridSecurityModel,
        tokenizer: &dyn Tokenizer,
        req: &GenerateRequest,
        mut check_cancelled: impl FnMut() -> CoreResult<()>,
        mut on_delta: F,
    ) -> CoreResult<GenerateResponse>
    where
        F: FnMut(&str) -> CoreResult<()>,
    {
        let schema_fsm = match req.sampling.json_schema.as_deref() {
            Some(raw_schema) => {
                let fsm = tensvode_decode_grammar::JsonSchemaFsm::from_schema_json(raw_schema)
                    .map_err(|_| {
                        CoreError::Config(
                            "invalid or unsupported json_schema for constrained decode",
                        )
                    })?;
                Some(fsm)
            }
            None => None,
        };
        let is_pure_greedy = schema_fsm.is_none()
            && req.sampling.temperature <= 0.0
            && (req.sampling.repetition_penalty - 1.0).abs() <= f64::EPSILON;
        if req.draft_k != 0 && !is_pure_greedy {
            return Err(CoreError::Unsupported(
                "resident speculative decode requires greedy temperature == 0.0 without repetition penalty",
            ));
        }
        let encoded = tokenizer.encode_bytes(&req.prompt, None)?;
        if encoded.tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "tokenizer returned empty prompt tokens",
            ));
        }
        let seq_cap = std::env::var("TV_MAX_SEQ_LEN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(RESIDENT_MAX_SEQ_LEN);
        let yarn_enabled = std::env::var("TV_ROPE_YARN")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes"))
            || std::env::var("TV_ROPE_SCALE_FACTOR")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .is_some_and(|f| f > 1.0);
        let max_ctx = if yarn_enabled {
            (model.config.max_context_window as usize).max(seq_cap)
        } else {
            model.config.max_context_window as usize
        };
        let max_prompt = max_ctx.saturating_sub(req.max_new_tokens).max(1);

        let (prompt_slice, truncation) = if encoded.tokens.len() <= max_prompt {
            (
                encoded.tokens.as_slice(),
                TruncationReport {
                    truncated: false,
                    original_tokens: encoded.tokens.len(),
                    effective_token_span: (0, encoded.tokens.len()),
                    windows_evaluated: 1,
                },
            )
        } else {
            match req.overflow_policy {
                LengthOverflowPolicy::RejectOverflow
                | LengthOverflowPolicy::SlidingWindowAggregate { .. } => {
                    return Err(CoreError::InputLengthExceeded {
                        actual_tokens: encoded.tokens.len(),
                        max_window: max_prompt,
                    });
                }
                LengthOverflowPolicy::ExplicitTruncate {
                    max_tokens,
                    keep_head,
                } => {
                    let keep = max_tokens.min(max_prompt).max(1).min(encoded.tokens.len());
                    let span = if keep_head {
                        (0, keep)
                    } else {
                        (encoded.tokens.len() - keep, encoded.tokens.len())
                    };
                    (
                        &encoded.tokens[span.0..span.1],
                        TruncationReport {
                            truncated: true,
                            original_tokens: encoded.tokens.len(),
                            effective_token_span: span,
                            windows_evaluated: 1,
                        },
                    )
                }
            }
        };

        let resident_cap = max_ctx.min(seq_cap);
        if prompt_slice.len().saturating_add(req.max_new_tokens) > resident_cap {
            return Err(CoreError::Unsupported(
                "sequence length exceeds resident decode session KV capacity",
            ));
        }
        let schema_vocab_pieces: Option<Vec<String>> = schema_fsm.as_ref().map(|_| {
            let v_len = model.config.vocab_size;
            let mut pieces = Vec::with_capacity(v_len);
            for tid in 0..v_len {
                let piece = tokenizer
                    .token_bytes(TokenId(tid as u32))
                    .ok()
                    .and_then(|bytes| std::str::from_utf8(bytes).ok())
                    .unwrap_or("")
                    .to_string();
                pieces.push(piece);
            }
            pieces
        });

        check_cancelled()?;
        session.reset_kv();

        if prompt_slice.len() > 1 {
            let prefill_ids: Vec<u32> = prompt_slice[..prompt_slice.len() - 1]
                .iter()
                .map(|tok| tok.0)
                .collect();
            check_cancelled()?;
            session.prefill_tokens(&prefill_ids, 0)?;
            check_cancelled()?;
        }

        let mut history = prompt_slice.to_vec();
        let mut generated_count = 0_usize;
        let mut rng = SamplingRng::new(req.sampling.seed);
        let mut stream_ctrl =
            StopStringStreamController::new(Utf8StreamDetokenizer::new(), req.stop_strings.clone());
        let mut accumulated_text = String::new();
        let eos_tok = tokenizer.eos_token();
        let mut finish_reason = FinishReason::MaxNewTokens;
        let mut spec_controller = if req.draft_k > 0 && is_pure_greedy {
            let max_width = req.draft_k.clamp(1, 8);
            let min_width = 2_usize.min(max_width);
            Some(AdaptiveVerifyWidthController::new(
                min_width, max_width, 0.20, 0.25,
            ))
        } else {
            None
        };

        let mut cur_tok = prompt_slice[prompt_slice.len() - 1];
        let mut pos = prompt_slice.len() - 1;

        while generated_count < req.max_new_tokens {
            if check_cancelled().is_err() {
                finish_reason = FinishReason::Cancelled;
                break;
            }
            let remaining_budget = req.max_new_tokens - generated_count;
            let planned_m = spec_controller.as_ref().map_or(0, |ctrl| {
                ctrl.recommended_width(true, remaining_budget.saturating_sub(1))
            });

            if planned_m > 0 {
                let draft_tokens = propose_history_continuation(&history, planned_m);
                let mut verify_tokens = Vec::with_capacity(1 + planned_m);
                verify_tokens.push(cur_tok.0);
                for &draft_tok in &draft_tokens {
                    verify_tokens.push(draft_tok.0);
                }

                let batch_logits = session.step_batch_logits(&verify_tokens, pos)?;
                let slot_count = verify_tokens.len();
                if batch_logits.is_empty() || batch_logits.len() % slot_count != 0 {
                    return Err(CoreError::InvalidLayout(
                        "step_batch_logits returned misaligned logits buffer",
                    ));
                }
                let vocab_size = batch_logits.len() / slot_count;

                let mut accepted = 0_usize;
                let mut emitted = Vec::with_capacity(planned_m + 1);
                for (slot, &draft_tok) in draft_tokens.iter().enumerate() {
                    let start = slot * vocab_size;
                    let target_tok =
                        TokenId(argmax_logits_f32(&batch_logits[start..start + vocab_size]));
                    emitted.push(target_tok);
                    if target_tok == draft_tok {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                if accepted == planned_m {
                    let start = planned_m * vocab_size;
                    let bonus_tok =
                        TokenId(argmax_logits_f32(&batch_logits[start..start + vocab_size]));
                    emitted.push(bonus_tok);
                }
                if let Some(ref mut ctrl) = spec_controller {
                    ctrl.observe_round(planned_m, accepted);
                }

                let mut should_stop = false;
                for next_tok in emitted {
                    pos += 1;
                    if next_tok == eos_tok {
                        finish_reason = FinishReason::Eos;
                        should_stop = true;
                        break;
                    }
                    history.push(next_tok);
                    generated_count += 1;
                    cur_tok = next_tok;

                    let raw_b = tokenizer.token_bytes(next_tok)?;
                    let chunk = stream_ctrl.push_token_bytes(raw_b);
                    if !chunk.delta_text.is_empty() {
                        accumulated_text.push_str(&chunk.delta_text);
                        on_delta(&chunk.delta_text)?;
                    }
                    if chunk.stop_matched {
                        finish_reason = FinishReason::StopString;
                        should_stop = true;
                        break;
                    }
                    if generated_count >= req.max_new_tokens {
                        break;
                    }
                }
                if should_stop {
                    break;
                }
            } else {
                if let Some(ref fsm) = schema_fsm {
                    if fsm.is_complete_valid(&accumulated_text) {
                        finish_reason = FinishReason::Eos;
                        break;
                    }
                }
                let next_tok = if is_pure_greedy {
                    TokenId(session.step_token_argmax(cur_tok.0, pos)?)
                } else {
                    let mut logits = session.step_token_logits(cur_tok.0, pos)?;
                    if let (Some(fsm), Some(pieces)) = (&schema_fsm, &schema_vocab_pieces) {
                        fsm.mask_logits_for_vocab(&accumulated_text, pieces, &mut logits);
                        let eos_idx = eos_tok.0 as usize;
                        if eos_idx < logits.len() {
                            logits[eos_idx] = f32::NEG_INFINITY;
                        }
                        if !logits.iter().any(|v| v.is_finite()) {
                            return Err(CoreError::Unsupported(
                                "json_schema constrained decode deadlocked: no valid next token",
                            ));
                        }
                    }
                    let (tok, _) =
                        sample_next_token(&logits, &history, None, &req.sampling, &mut rng)?;
                    tok
                };
                pos += 1;

                if next_tok == eos_tok {
                    finish_reason = FinishReason::Eos;
                    break;
                }
                history.push(next_tok);
                generated_count += 1;
                cur_tok = next_tok;

                let raw_b = tokenizer.token_bytes(next_tok)?;
                let chunk = stream_ctrl.push_token_bytes(raw_b);
                if !chunk.delta_text.is_empty() {
                    accumulated_text.push_str(&chunk.delta_text);
                    on_delta(&chunk.delta_text)?;
                }
                if let Some(ref fsm) = schema_fsm {
                    if fsm.is_complete_valid(&accumulated_text) {
                        finish_reason = FinishReason::Eos;
                        break;
                    }
                }
                if chunk.stop_matched {
                    finish_reason = FinishReason::StopString;
                    break;
                }
            }
        }

        let eof_chunk = stream_ctrl.finish_eof();
        if !eof_chunk.delta_text.is_empty() {
            accumulated_text.push_str(&eof_chunk.delta_text);
            on_delta(&eof_chunk.delta_text)?;
        }
        if eof_chunk.stop_matched {
            finish_reason = FinishReason::StopString;
        }

        Ok(GenerateResponse {
            request_id: req.request_id,
            text: accumulated_text,
            generated_token_count: generated_count,
            finish_reason,
            restored_prefix_tokens: 0,
            truncation,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_generate<F>(
        model: &HybridSecurityModel,
        tokenizer: &dyn Tokenizer,
        backend: &dyn ComputeBackend,
        req: &GenerateRequest,
        restored_len: usize,
        restored_state: Option<MaterializedModelState>,
        mut check_cancelled: impl FnMut() -> CoreResult<()>,
        mut on_delta: F,
    ) -> CoreResult<(
        GenerateResponse,
        MaterializedModelState,
        PageShareEligibility,
    )>
    where
        F: FnMut(&str) -> CoreResult<()>,
    {
        let encoded = tokenizer.encode_bytes(&req.prompt, None)?;
        if encoded.tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "tokenizer returned empty prompt tokens",
            ));
        }
        let max_ctx = model.config.max_context_window as usize;
        let max_prompt = max_ctx.saturating_sub(req.max_new_tokens).max(1);

        let (prompt_slice, truncation) = if encoded.tokens.len() <= max_prompt {
            (
                encoded.tokens.as_slice(),
                TruncationReport {
                    truncated: false,
                    original_tokens: encoded.tokens.len(),
                    effective_token_span: (0, encoded.tokens.len()),
                    windows_evaluated: 1,
                },
            )
        } else {
            match req.overflow_policy {
                LengthOverflowPolicy::RejectOverflow
                | LengthOverflowPolicy::SlidingWindowAggregate { .. } => {
                    return Err(CoreError::InputLengthExceeded {
                        actual_tokens: encoded.tokens.len(),
                        max_window: max_prompt,
                    });
                }
                LengthOverflowPolicy::ExplicitTruncate {
                    max_tokens,
                    keep_head,
                } => {
                    let keep = max_tokens.min(max_prompt).max(1).min(encoded.tokens.len());
                    let span = if keep_head {
                        (0, keep)
                    } else {
                        (encoded.tokens.len() - keep, encoded.tokens.len())
                    };
                    (
                        &encoded.tokens[span.0..span.1],
                        TruncationReport {
                            truncated: true,
                            original_tokens: encoded.tokens.len(),
                            effective_token_span: span,
                            windows_evaluated: 1,
                        },
                    )
                }
            }
        };

        check_cancelled()?;
        let effective_restored = if truncation.truncated {
            0
        } else {
            restored_len.min(prompt_slice.len().saturating_sub(1))
        };
        let expected_kv_floats = effective_restored
            .saturating_mul(model.config.num_kv_heads)
            .saturating_mul(model.config.head_dim);
        let state_valid = |s: &MaterializedModelState| -> bool {
            !truncation.truncated
                && s.materialized_len == effective_restored
                && s.gqa_k.len() == model.gqa_blocks.len()
                && s.gqa_v.len() == model.gqa_blocks.len()
                && s.recurrent_h.len() == model.recurrent_blocks.len()
                && s.gqa_k
                    .iter()
                    .all(|k| k.len() == expected_kv_floats && k.iter().all(|x| x.is_finite()))
                && s.gqa_v
                    .iter()
                    .all(|v| v.len() == expected_kv_floats && v.iter().all(|x| x.is_finite()))
                && s.recurrent_h
                    .iter()
                    .all(|h| h.len() == model.config.hidden_dim && h.iter().all(|x| x.is_finite()))
        };
        let init_state = match restored_state {
            Some(s) if state_valid(&s) => s,
            _ => MaterializedModelState::empty(
                model.gqa_blocks.len(),
                model.recurrent_blocks.len(),
                model.config.hidden_dim,
            ),
        };
        // Only report tokens actually installed and skipped in prefill (`TV-02`).
        let actual_restored = init_state.materialized_len;

        let (mut frontier, mut mat_state) =
            prefill_to_frontier(model, prompt_slice, init_state, 32, backend)?;
        let mut history = prompt_slice.to_vec();
        let mut generated_count = 0_usize;
        let mut rng = SamplingRng::new(req.sampling.seed);
        let mut stream_ctrl =
            StopStringStreamController::new(Utf8StreamDetokenizer::new(), req.stop_strings.clone());
        let mut accumulated_text = String::new();
        let eos_tok = Some(tokenizer.eos_token());
        let mut finish_reason = FinishReason::MaxNewTokens;

        while !frontier.is_finished() {
            if check_cancelled().is_err() {
                finish_reason = FinishReason::Cancelled;
                break;
            }
            let rem_budget = req.max_new_tokens.saturating_sub(generated_count);
            let SequenceFrontierState::Running { frontier_token, .. } = frontier else {
                break;
            };

            let draft_k = req.draft_k.min(4);
            let mut ctx = ExecutionContext::eager();

            let (draft_tokens, accepted_a, z_tok, staged) = if draft_k == 0 || rem_budget <= 1 {
                let staged = model.forward_causal_staged(
                    &[frontier_token],
                    &mat_state,
                    None,
                    backend,
                    &mut ctx,
                )?;
                let (z, _) =
                    sample_next_token(&staged.lm_logits, &history, None, &req.sampling, &mut rng)?;
                (Vec::new(), 0_usize, z, staged)
            } else {
                let proposal =
                    propose_mtp_chain(model, frontier_token, &mat_state, draft_k, backend)?;
                let v = model.config.vocab_size;
                let has_valid_proposal_q = proposal.draft_conditional_probs.len() == draft_k
                    && proposal
                        .draft_conditional_probs
                        .iter()
                        .all(|q| q.len() == v);
                if !has_valid_proposal_q {
                    // D07A fail-closed compatibility fallback: when true conditional `q` is absent,
                    // fall back to standard single-step decoding on the identical prefix BEFORE any emit.
                    let staged = model.forward_causal_staged(
                        &[frontier_token],
                        &mat_state,
                        None,
                        backend,
                        &mut ctx,
                    )?;
                    let (z, _) = sample_next_token(
                        &staged.lm_logits,
                        &history,
                        None,
                        &req.sampling,
                        &mut rng,
                    )?;
                    (Vec::new(), 0_usize, z, staged)
                } else {
                    let mut step_input = Vec::with_capacity(1 + draft_k);
                    step_input.push(frontier_token);
                    step_input.extend_from_slice(&proposal.draft_tokens);
                    let staged = model.forward_causal_staged(
                        &step_input,
                        &mat_state,
                        None,
                        backend,
                        &mut ctx,
                    )?;

                    let v = staged.vocab_size;
                    let mut target_dists = Vec::with_capacity(draft_k + 1);
                    let mut temp_hist = history.clone();
                    for i in 0..draft_k {
                        let p_dist = compute_filtered_distribution_f64(
                            &staged.lm_logits[i * v..(i + 1) * v],
                            &temp_hist,
                            None,
                            &req.sampling,
                        )?;
                        target_dists.push(p_dist);
                        temp_hist.push(proposal.draft_tokens[i]);
                    }
                    target_dists.push(compute_filtered_distribution_f64(
                        &staged.lm_logits[draft_k * v..(draft_k + 1) * v],
                        &temp_hist,
                        None,
                        &req.sampling,
                    )?);

                    // D07A/B: consume the proposer's TRUE per-slot conditional `q` (never rebuild fake `q` from raw logits).
                    let ver = verify_speculative_chain(
                        &proposal.draft_tokens,
                        &proposal.draft_conditional_probs,
                        &target_dists,
                        &mut rng,
                    )?;
                    (
                        proposal.draft_tokens,
                        ver.accepted_count,
                        ver.final_token,
                        staged,
                    )
                }
            };

            let (report, next_mat) = commit_staged_model_step(
                frontier,
                &mat_state,
                &staged,
                &draft_tokens,
                accepted_a,
                z_tok,
                eos_tok,
                rem_budget,
                16,
                model.config.num_kv_heads,
                model.config.head_dim,
            )?;
            frontier = report.next_state;
            mat_state = next_mat;

            let mut stop_hit = false;
            for &tok in &report.emitted_tokens {
                if eos_tok == Some(tok) {
                    finish_reason = FinishReason::Eos;
                    break;
                }
                history.push(tok);
                generated_count += 1;
                let raw_b = tokenizer.token_bytes(tok)?;
                let chunk = stream_ctrl.push_token_bytes(raw_b);
                if !chunk.delta_text.is_empty() {
                    accumulated_text.push_str(&chunk.delta_text);
                    on_delta(&chunk.delta_text)?;
                }
                if chunk.stop_matched {
                    finish_reason = FinishReason::StopString;
                    stop_hit = true;
                    break;
                }
            }
            if stop_hit {
                break;
            }
            if let SequenceFrontierState::Finished {
                finish_reason: fr, ..
            } = frontier
            {
                finish_reason = fr;
                break;
            }
        }

        let eof_chunk = stream_ctrl.finish_eof();
        if !eof_chunk.delta_text.is_empty() {
            accumulated_text.push_str(&eof_chunk.delta_text);
            on_delta(&eof_chunk.delta_text)?;
        }
        if eof_chunk.stop_matched {
            finish_reason = FinishReason::StopString;
        }
        let eligibility = stream_ctrl.tail_page_eligibility();

        Ok((
            GenerateResponse {
                request_id: req.request_id,
                text: accumulated_text,
                generated_token_count: generated_count,
                finish_reason,
                restored_prefix_tokens: actual_restored,
                truncation,
            },
            mat_state,
            eligibility,
        ))
    }

    /// Zero-KV bidirectional security classification & anomaly scoring with full `LengthOverflowPolicy`.
    pub fn execute_classify(
        model: &HybridSecurityModel,
        tokenizer: &dyn Tokenizer,
        backend: &dyn ComputeBackend,
        req: &ClassifyRequest,
    ) -> CoreResult<ClassifyResponse> {
        let enc = tokenizer.encode_bytes(&req.payload, None)?;
        let (windows, truncation) = tensvode_runtime_executor_plan_windows(
            &enc.tokens,
            model.config.max_context_window as usize,
            req.overflow_policy,
        )?;
        let agg_mode = match req.overflow_policy {
            LengthOverflowPolicy::SlidingWindowAggregate { score_agg, .. } => score_agg,
            _ => WindowScoreAggregation::MaxAnomalyScore,
        };

        let mut ctx = ExecutionContext::eager();
        let mut best_probs = Vec::new();
        let mut best_anomaly = f32::NEG_INFINITY;
        let mut anomaly_scores = Vec::with_capacity(windows.len());

        for &(ws, we) in &windows {
            let slice = &enc.tokens[ws..we];
            let hidden = model.forward_bidirectional_encoder(slice, backend, &mut ctx)?;
            let (_raw_logits, probs, anom) = model.heads.classify_and_score(
                &hidden,
                slice.len(),
                model.config.hidden_dim,
                backend,
                &mut ctx,
            )?;
            anomaly_scores.push(anom);
            if anom > best_anomaly || best_probs.is_empty() {
                best_anomaly = anom;
                best_probs = probs;
            }
        }

        let final_anomaly = match agg_mode {
            WindowScoreAggregation::MaxAnomalyScore => best_anomaly,
            WindowScoreAggregation::LogSumExp => {
                let m = best_anomaly;
                let s: f32 = anomaly_scores.iter().map(|&a| (a - m).exp()).sum();
                (m + s.ln() - (anomaly_scores.len() as f32).ln()).clamp(0.0, 1.0)
            }
        };
        let mut pred_label = 0_usize;
        let mut max_p = f32::NEG_INFINITY;
        for (i, &p) in best_probs.iter().enumerate() {
            if p > max_p {
                max_p = p;
                pred_label = i;
            }
        }
        Ok(ClassifyResponse {
            request_id: req.request_id,
            predicted_label: pred_label,
            calibrated_probabilities: best_probs,
            anomaly_score: final_anomaly,
            is_anomalous: final_anomaly >= model.heads.anomaly_threshold,
            truncation,
        })
    }

    /// Zero-KV bidirectional PII / secret sequence tagging & UTF-8 boundary-aligned redaction!
    pub fn execute_redact(
        model: &HybridSecurityModel,
        tokenizer: &dyn Tokenizer,
        backend: &dyn ComputeBackend,
        req: &RedactRequest,
    ) -> CoreResult<RedactResponse> {
        let enc = tokenizer.encode_bytes(&req.payload, None)?;
        let n_tok = enc.tokens.len();
        let (windows, truncation) = tensvode_runtime_executor_plan_windows(
            &enc.tokens,
            model.config.max_context_window as usize,
            req.overflow_policy,
        )?;
        let overlap_mode = match req.overflow_policy {
            LengthOverflowPolicy::SlidingWindowAggregate { tag_overlap, .. } => tag_overlap,
            _ => TagOverlapResolution::SensitiveUnion,
        };

        let mut token_tags = vec![0_usize; n_tok];
        let mut token_margin = vec![-1_isize; n_tok];
        let mut ctx = ExecutionContext::eager();
        let num_tags = model.heads.sequence_tag_head.out_features;

        for &(ws, we) in &windows {
            let wlen = we - ws;
            let slice = &enc.tokens[ws..we];
            let hidden = model.forward_bidirectional_encoder(slice, backend, &mut ctx)?;
            let logits = model
                .heads
                .sequence_tag_logits(&hidden, wlen, backend, &mut ctx)?;
            for local_i in 0..wlen {
                let global_i = ws + local_i;
                let row = &logits[local_i * num_tags..(local_i + 1) * num_tags];
                let mut best_t = 0_usize;
                let mut best_v = f32::NEG_INFINITY;
                for (t_id, &v) in row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_t = t_id;
                    }
                }
                match overlap_mode {
                    TagOverlapResolution::SensitiveUnion => {
                        if best_t != 0 {
                            token_tags[global_i] = best_t;
                        }
                    }
                    TagOverlapResolution::MaxInteriorMargin => {
                        let dist_left = local_i as isize;
                        let dist_right = (wlen.saturating_sub(1 + local_i)) as isize;
                        let margin = dist_left.min(dist_right);
                        if margin > token_margin[global_i] {
                            token_margin[global_i] = margin;
                            token_tags[global_i] = best_t;
                        }
                    }
                }
            }
        }

        let utf8_str = if req.as_utf8_text {
            Some(std::str::from_utf8(&req.payload).map_err(|_| {
                CoreError::InvalidLayout("RedactRequest payload is not valid UTF-8")
            })?)
        } else {
            None
        };

        let mut tagged_spans: Vec<TaggedSpan> = Vec::new();
        for (i, &tag_id) in token_tags.iter().enumerate() {
            if tag_id == 0 {
                continue;
            }
            let raw_span = enc.byte_spans[i];
            let aligned = match utf8_str {
                Some(s) => ByteSpan::align_outward_to_str(raw_span.start, raw_span.end, s)
                    .ok_or(CoreError::InvalidLayout("invalid UTF-8 span alignment"))?,
                None => {
                    ByteSpan::checked_for_bytes(raw_span.start, raw_span.end, &req.payload, None)
                        .ok_or(CoreError::InvalidLayout("invalid raw byte span"))?
                }
            };
            // Merge contiguous or overlapping spans of the same tag_id
            if let Some(last) = tagged_spans.last_mut() {
                if last.tag_id == tag_id && aligned.start <= last.byte_span.end {
                    last.byte_span.end = last.byte_span.end.max(aligned.end);
                    continue;
                }
            }
            tagged_spans.push(TaggedSpan {
                tag_id,
                byte_span: aligned,
            });
        }

        let redacted_text = if let Some(s) = utf8_str {
            // Merge overlapping spans across any sensitive tag IDs before string splicing
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for sp in &tagged_spans {
                if let Some(last) = merged.last_mut() {
                    if sp.byte_span.start <= last.1 {
                        last.1 = last.1.max(sp.byte_span.end);
                        continue;
                    }
                }
                merged.push((sp.byte_span.start, sp.byte_span.end));
            }
            let mut out = String::with_capacity(s.len());
            let mut cursor = 0_usize;
            for (st, en) in merged {
                out.push_str(&s[cursor..st]);
                out.push_str(&req.mask_replacement);
                cursor = en;
            }
            out.push_str(&s[cursor..]);
            Some(out)
        } else {
            None
        };

        Ok(RedactResponse {
            request_id: req.request_id,
            tagged_spans,
            redacted_text,
            truncation,
        })
    }

    /// L2-normalized embedding tagged with `embedding_space_id` (`RejectOverflow` default).
    pub fn execute_embed(
        model: &HybridSecurityModel,
        tokenizer: &dyn Tokenizer,
        backend: &dyn ComputeBackend,
        req: &EmbedRequest,
    ) -> CoreResult<EmbedResponse> {
        let enc = tokenizer.encode_bytes(&req.payload, None)?;
        let (windows, truncation) = tensvode_runtime_executor_plan_windows(
            &enc.tokens,
            model.config.max_context_window as usize,
            req.overflow_policy,
        )?;
        let (ws, we) = windows[0];
        let vec = model.embed(&enc.tokens[ws..we], PoolingStrategy::Mean, backend)?;
        Ok(EmbedResponse {
            request_id: req.request_id,
            embedding_space_id: model.config.embedding_space_id.clone(),
            vector: vec,
            truncation,
        })
    }

    /// Cross-encoder query-candidate reranking sorted descending by relevance score.
    pub fn execute_rerank(
        model: &HybridSecurityModel,
        tokenizer: &dyn Tokenizer,
        backend: &dyn ComputeBackend,
        req: &RerankRequest,
    ) -> CoreResult<RerankResponse> {
        let mut items = Vec::with_capacity(req.candidates.len());
        let mut ctx = ExecutionContext::eager();
        for (idx, cand) in req.candidates.iter().enumerate() {
            let mut joint = Vec::with_capacity(req.query.len() + 1 + cand.len());
            joint.extend_from_slice(&req.query);
            joint.push(b'\n');
            joint.extend_from_slice(cand);
            let enc = tokenizer.encode_bytes(&joint, None)?;
            let (windows, _) = tensvode_runtime_executor_plan_windows(
                &enc.tokens,
                model.config.max_context_window as usize,
                req.overflow_policy,
            )?;
            let (ws, we) = windows[0];
            let slice = &enc.tokens[ws..we];
            let hidden = model.forward_bidirectional_encoder(slice, backend, &mut ctx)?;
            let score = model.heads.rerank_score(
                &hidden,
                slice.len(),
                model.config.hidden_dim,
                backend,
                &mut ctx,
            )?;
            items.push(RerankItem {
                candidate_index: idx,
                relevance_score: score,
            });
        }
        items.sort_by(|a, b| {
            b.relevance_score
                .total_cmp(&a.relevance_score)
                .then_with(|| a.candidate_index.cmp(&b.candidate_index))
        });
        Ok(RerankResponse {
            request_id: req.request_id,
            ranked: items,
        })
    }
}

fn argmax_logits_f32(logits: &[f32]) -> u32 {
    let mut best_id = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_id = idx;
        }
    }
    best_id as u32
}

/// Lightweight deterministic continuation proposal over recent token history.
///
/// Searches backwards for the longest recent suffix match (`n = 4..=1`) in `history` and
/// proposes up to `count` continuation tokens, padding any remainder with the frontier token.
fn propose_history_continuation(history: &[TokenId], count: usize) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(count);
    let len = history.len();
    if count == 0 || len == 0 {
        return out;
    }

    let max_ngram = 4_usize.min(len.saturating_sub(1));
    'outer: for n in (1..=max_ngram).rev() {
        let suffix = &history[len - n..len];
        let mut start = len - n;
        while start > 0 {
            start -= 1;
            if &history[start..start + n] == suffix {
                let mut cursor = start + n;
                while out.len() < count && cursor < len {
                    out.push(history[cursor]);
                    cursor += 1;
                }
                break 'outer;
            }
        }
    }

    let frontier = history[len - 1];
    while out.len() < count {
        out.push(frontier);
    }
    out
}

fn tensvode_runtime_executor_plan_windows(
    tokens: &[TokenId],
    max_window: usize,
    policy: LengthOverflowPolicy,
) -> CoreResult<(Vec<(usize, usize)>, TruncationReport)> {
    let n = tokens.len();
    if n == 0 {
        return Err(CoreError::InvalidLayout("cannot execute on zero tokens"));
    }
    if n <= max_window {
        return Ok((
            vec![(0, n)],
            TruncationReport {
                truncated: false,
                original_tokens: n,
                effective_token_span: (0, n),
                windows_evaluated: 1,
            },
        ));
    }
    match policy {
        LengthOverflowPolicy::RejectOverflow => Err(CoreError::InputLengthExceeded {
            actual_tokens: n,
            max_window,
        }),
        LengthOverflowPolicy::ExplicitTruncate {
            max_tokens,
            keep_head,
        } => {
            let keep = max_tokens.min(max_window).max(1).min(n);
            let span = if keep_head { (0, keep) } else { (n - keep, n) };
            Ok((
                vec![span],
                TruncationReport {
                    truncated: true,
                    original_tokens: n,
                    effective_token_span: span,
                    windows_evaluated: 1,
                },
            ))
        }
        LengthOverflowPolicy::SlidingWindowAggregate {
            window_tokens,
            stride_tokens,
            ..
        } => {
            let win = window_tokens.min(max_window).max(1);
            let stride = stride_tokens.max(1).min(win);
            let mut out = Vec::new();
            let mut s = 0_usize;
            while s < n {
                let e = (s + win).min(n);
                out.push((s, e));
                if e == n {
                    break;
                }
                s += stride;
            }
            let cnt = out.len();
            Ok((
                out,
                TruncationReport {
                    truncated: false,
                    original_tokens: n,
                    effective_token_span: (0, n),
                    windows_evaluated: cnt,
                },
            ))
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_traits::EncodedInput;
    use tensvode_core_types::{IsolationDomainId, RequestId};
    use tensvode_decode_core::SamplingParams;

    struct AsciiByteTokenizer {
        table: Vec<[u8; 1]>,
        eos: TokenId,
    }

    impl AsciiByteTokenizer {
        fn new() -> Self {
            let table = (0_u8..=255_u8).map(|b| [b]).collect();
            Self {
                table,
                eos: TokenId(0),
            }
        }
    }

    impl Tokenizer for AsciiByteTokenizer {
        fn vocab_size(&self) -> usize {
            256
        }

        fn eos_token(&self) -> TokenId {
            self.eos
        }

        fn bos_token(&self) -> Option<TokenId> {
            None
        }

        fn encode_bytes(&self, raw: &[u8], as_utf8_text: Option<&str>) -> CoreResult<EncodedInput> {
            let mut tokens = Vec::with_capacity(raw.len());
            let mut byte_spans = Vec::with_capacity(raw.len());
            for (idx, &b) in raw.iter().enumerate() {
                tokens.push(TokenId(u32::from(b)));
                let span = ByteSpan::checked_for_bytes(idx, idx + 1, raw, as_utf8_text)
                    .ok_or(CoreError::InvalidLayout("invalid byte span"))?;
                byte_spans.push(span);
            }
            Ok(EncodedInput { tokens, byte_spans })
        }

        fn token_bytes(&self, token: TokenId) -> CoreResult<&[u8]> {
            self.table
                .get(token.0 as usize)
                .map(|arr| arr.as_slice())
                .ok_or(CoreError::InvalidLayout("token id out of range"))
        }

        fn decode_batch_lossy(&self, tokens: &[TokenId]) -> CoreResult<String> {
            let mut bytes = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                bytes.extend_from_slice(self.token_bytes(tok)?);
            }
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }

        fn semantic_digest_64(&self) -> u64 {
            0x5445_5354_5f54_4f4b
        }
    }

    /// Deterministic causal mock session that stores per-position KV token slots and computes
    /// logits strictly from the causal prefix `0..=pos`. Overwrites slot `pos` on each write so
    /// speculative rollbacks are faithfully tested for stale KV leakage.
    struct MockCausalResidentSession {
        vocab_size: usize,
        kv_tokens: Vec<u32>,
        batch_calls: usize,
        max_batch_width: usize,
    }

    impl MockCausalResidentSession {
        fn new(vocab_size: usize) -> Self {
            Self {
                vocab_size,
                kv_tokens: Vec::new(),
                batch_calls: 0,
                max_batch_width: 0,
            }
        }

        fn compute_logits_for_pos(&mut self, token_id: u32, pos: usize) -> Vec<f32> {
            if pos >= self.kv_tokens.len() {
                self.kv_tokens.resize(pos + 1, 0);
            }
            self.kv_tokens[pos] = token_id;

            // Deterministic mix over causal prefix `kv_tokens[0..=pos]`.
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for &tok in &self.kv_tokens[..=pos] {
                hash ^= u64::from(tok);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }

            // Alternate between a repeating 4-token ASCII cycle (high speculative acceptance)
            // and hash-driven ASCII transitions (rejections + stale KV overwrite checks).
            let winner: u32 = if pos < 24 {
                let cycle = b"abcd";
                u32::from(cycle[(pos + 1) % cycle.len()])
            } else {
                u32::from(b'a' + ((hash % 16) as u8))
            };

            let mut logits = vec![-1.0_f32; self.vocab_size];
            logits[winner as usize] = 6.0;
            logits
        }
    }

    impl ResidentDecodeSession for MockCausalResidentSession {
        fn reset_kv(&mut self) {
            self.kv_tokens.clear();
        }

        fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
            Ok(self.compute_logits_for_pos(token_id, pos))
        }

        fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
            let logits = self.compute_logits_for_pos(token_id, pos);
            Ok(argmax_logits_f32(&logits))
        }

        fn step_batch_logits(
            &mut self,
            token_ids: &[u32],
            start_pos: usize,
        ) -> CoreResult<Vec<f32>> {
            self.batch_calls += 1;
            self.max_batch_width = self.max_batch_width.max(token_ids.len());
            let mut out = Vec::with_capacity(token_ids.len() * self.vocab_size);
            for (i, &tok) in token_ids.iter().enumerate() {
                let logits = self.compute_logits_for_pos(tok, start_pos + i);
                out.extend_from_slice(&logits);
            }
            Ok(out)
        }
    }

    #[test]
    fn resident_speculative_draft_k4_matches_k0_exactly_and_uses_batch_logits() {
        let model = HybridSecurityModel::deterministic_tier0_fixture();
        let tokenizer = AsciiByteTokenizer::new();
        let prompt = b"abcdabcd".to_vec();

        let base_req = GenerateRequest {
            request_id: RequestId(101),
            domain: IsolationDomainId::authorized_public(),
            prompt: prompt.clone(),
            max_new_tokens: 36,
            sampling: SamplingParams::default(),
            stop_strings: Vec::new(),
            draft_k: 0,
            overflow_policy: LengthOverflowPolicy::RejectOverflow,
            priority: 0,
        };
        let mut spec_req = base_req.clone();
        spec_req.draft_k = 4;

        let mut base_session = MockCausalResidentSession::new(tokenizer.vocab_size());
        let mut base_deltas = String::new();
        let base_resp = RuntimeExecutor::execute_generate_resident(
            &mut base_session,
            &model,
            &tokenizer,
            &base_req,
            || Ok(()),
            |delta| {
                base_deltas.push_str(delta);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(base_session.batch_calls, 0);

        let mut spec_session = MockCausalResidentSession::new(tokenizer.vocab_size());
        let mut spec_deltas = String::new();
        let spec_resp = RuntimeExecutor::execute_generate_resident(
            &mut spec_session,
            &model,
            &tokenizer,
            &spec_req,
            || Ok(()),
            |delta| {
                spec_deltas.push_str(delta);
                Ok(())
            },
        )
        .unwrap();

        assert!(
            spec_session.batch_calls > 0,
            "expected speculative resident decode to invoke step_batch_logits"
        );
        assert!(
            spec_session.max_batch_width >= 3,
            "expected multi-token batched verification width >= 3"
        );
        assert_eq!(spec_resp, base_resp);
        assert_eq!(spec_deltas, base_deltas);
        assert_eq!(spec_resp.generated_token_count, 36);

        // Stochastic speculative mode must be rejected on resident decode sessions.
        let mut stochastic_req = spec_req;
        stochastic_req.sampling.temperature = 0.7;
        let err = RuntimeExecutor::execute_generate_resident(
            &mut spec_session,
            &model,
            &tokenizer,
            &stochastic_req,
            || Ok(()),
            |_| Ok(()),
        );
        assert!(matches!(err, Err(CoreError::Unsupported(_))));
    }

    #[test]
    fn x02_unified_decode_trace_commit_rollback_and_first_divergence() {
        let ref_trace = vec![
            DecodeUnifiedTraceRecord {
                request_id: 7,
                branch: DecodeBranchKind::Normal,
                event: DecodeTraceEventKind::Commit,
                layer: 0,
                pos: 0,
                slot: 0,
                committed_len: 1,
                kv_generation: 1,
                weight_generation: 1,
                token_id: 42,
                top1_logit: 8.5,
            },
            DecodeUnifiedTraceRecord {
                request_id: 7,
                branch: DecodeBranchKind::Normal,
                event: DecodeTraceEventKind::Eos,
                layer: 17,
                pos: 1,
                slot: 0,
                committed_len: 2,
                kv_generation: 1,
                weight_generation: 1,
                token_id: 2,
                top1_logit: 9.0,
            },
        ];
        let mut cand_trace = ref_trace.clone();
        cand_trace[1].branch = DecodeBranchKind::Inkling2;
        cand_trace[1].slot = 2;
        cand_trace[1].token_id = 99;
        assert_eq!(
            first_trace_divergence(&ref_trace, &cand_trace, 1e-4),
            Some((17, 1, 2))
        );
        assert_eq!(first_trace_divergence(&ref_trace, &ref_trace, 1e-4), None);
    }
}

/// Supported decode execution branches unified under X02 trace capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeBranchKind {
    Normal,
    MtpSpeculative,
    Ds41,
    Inkling2,
}

/// Lifecycle transition recorded inside the unified X02 decode trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeTraceEventKind {
    Commit,
    RejectRollback,
    Eos,
    Cancel,
    WeightHotswap,
    Retry,
}

/// Single row of `decode-trace.jsonl` pinpointing state & commit boundaries to `(layer, pos, slot)` (X02).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeUnifiedTraceRecord {
    pub request_id: u64,
    pub branch: DecodeBranchKind,
    pub event: DecodeTraceEventKind,
    pub layer: usize,
    pub pos: usize,
    pub slot: usize,
    pub committed_len: usize,
    pub kv_generation: u64,
    pub weight_generation: u64,
    pub token_id: u32,
    pub top1_logit: f32,
}

/// Returns the first `(layer, pos, slot)` where `cand_trace` diverges from `ref_trace` in token,
/// committed boundary, KV/weight generation, or logit budget (X02).
#[must_use]
pub fn first_trace_divergence(
    ref_trace: &[DecodeUnifiedTraceRecord],
    cand_trace: &[DecodeUnifiedTraceRecord],
    logit_tol: f32,
) -> Option<(usize, usize, usize)> {
    let common = ref_trace.len().min(cand_trace.len());
    for i in 0..common {
        let a = &ref_trace[i];
        let b = &cand_trace[i];
        if a.token_id != b.token_id
            || a.committed_len != b.committed_len
            || a.kv_generation != b.kv_generation
            || a.weight_generation != b.weight_generation
            || !a.top1_logit.is_finite()
            || !b.top1_logit.is_finite()
            || (a.top1_logit - b.top1_logit).abs() > logit_tol
        {
            return Some((b.layer, b.pos, b.slot));
        }
    }
    if ref_trace.len() != cand_trace.len() {
        let extra = cand_trace.get(common).or_else(|| ref_trace.get(common))?;
        return Some((extra.layer, extra.pos, extra.slot));
    }
    None
}
