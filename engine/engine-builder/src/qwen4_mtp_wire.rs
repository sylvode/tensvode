//! GPU-resident Qwen4 `blk.{num_layers}` (`nextn`) MTP head loader and multi-step
//! (`K in 1..=3`, `M in 2..=4`) speculative greedy decoding loop for `ResidentQwen4MetalDriver`.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::TokenId;
    use tensvode_loader_gguf::{GGML_TYPE_F32, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, ShardedGgufReader};
    use tensvode_metal_core::{
        Qwen4AttnUpload, Qwen4FullAttnUpload, Qwen4HcUpload, Qwen4LayerUpload, Qwen4MoEUpload,
        Qwen4MtpUpload, Qwen4QuantKind, Qwen4QuantMatrixSpec, Qwen4ResidentConfig,
    };

    use crate::qwen4_gguf::{QuantizedGgmlMatrix, QuantizedGgmlMoeSlab};
    use crate::qwen4_math::HcModuleWeights;
    use crate::qwen4_resident_wire::{
        ResidentQwen4State, ResidentRunContext, convert_hc, matrix_to_f32_vec,
        matrix_to_quant_spec, prepare_step_inputs_into, slab_to_expert_spec,
    };
    use crate::qwen4_suffix_draft::{
        SuffixNgramDrafter, suffix_draft_env_enabled, suffix_draft_max_k,
    };

    /// Returns `true` unless `TV_QWEN4_MTP=0` explicitly disables native MTP speculative decoding.
    pub(crate) fn mtp_env_enabled() -> bool {
        std::env::var("TV_QWEN4_MTP").as_deref() != Ok("0")
    }

    /// Returns `true` unless `TV_QWEN4_FUSED_MTP=0` explicitly disables single-CB fused
    /// verify+draft execution.
    fn fused_mtp_env_enabled() -> bool {
        #[cfg(test)]
        if let Some(enabled) = TEST_FUSED_MTP_OVERRIDE.with(std::cell::Cell::get) {
            return enabled;
        }
        std::env::var("TV_QWEN4_FUSED_MTP").as_deref() != Ok("0")
    }

    #[cfg(test)]
    thread_local! {
        static TEST_MTP_K_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
        static TEST_FUSED_MTP_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        static TEST_LAST_ATTACHED_FUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static TEST_FUSED_VERIFY_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        static TEST_SUFFIX_VERIFY_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[cfg(test)]
    pub(super) fn set_test_mtp_k(k: Option<usize>) {
        TEST_MTP_K_OVERRIDE.with(|cell| cell.set(k));
    }

    #[cfg(test)]
    pub(super) fn set_test_fused_mtp(enabled: Option<bool>) {
        TEST_FUSED_MTP_OVERRIDE.with(|cell| cell.set(enabled));
    }

    #[cfg(test)]
    pub(super) fn last_attached_fused() -> bool {
        TEST_LAST_ATTACHED_FUSED.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    pub(super) fn reset_fused_verify_steps() {
        TEST_FUSED_VERIFY_STEPS.with(|cell| cell.set(0));
    }

    #[cfg(test)]
    pub(super) fn fused_verify_steps() -> usize {
        TEST_FUSED_VERIFY_STEPS.with(std::cell::Cell::get)
    }

    #[cfg(test)]
    pub(super) fn reset_suffix_verify_steps() {
        TEST_SUFFIX_VERIFY_STEPS.with(|cell| cell.set(0));
    }

    #[cfg(test)]
    pub(super) fn suffix_verify_steps() -> usize {
        TEST_SUFFIX_VERIFY_STEPS.with(std::cell::Cell::get)
    }

    /// Reads `TV_QWEN4_MTP_K` (`1`, `2`, or `3`; clamped to `1..=3`, default `1`).
    pub(super) fn mtp_draft_k() -> usize {
        #[cfg(test)]
        if let Some(k) = TEST_MTP_K_OVERRIDE.with(std::cell::Cell::get) {
            return k.clamp(1, 3);
        }
        std::env::var("TV_QWEN4_MTP_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map_or(1, |k| k.clamp(1, 3))
    }

    fn verify_m_with_fallback(
        st: &mut ResidentQwen4State,
        emb_refs: &[&[f32]],
        ple_refs: &[Option<&[f32]>],
        cur_pos: usize,
        draft_tokens: &[u32],
        prepared_k: usize,
        default_verify_m: usize,
    ) -> CoreResult<(Vec<u32>, usize, usize)> {
        match st.session.step_verify_m_tokens_argmax(
            &emb_refs[..=prepared_k],
            &ple_refs[..=prepared_k],
            cur_pos,
            &draft_tokens[..prepared_k],
        ) {
            Ok((v, acc)) => Ok((v, acc, prepared_k)),
            Err(_) if prepared_k > default_verify_m - 1 => {
                let cap_k = default_verify_m - 1;
                let (v, acc) = st
                    .session
                    .step_verify_m_tokens_argmax(
                        &emb_refs[..=cap_k],
                        &ple_refs[..=cap_k],
                        cur_pos,
                        &draft_tokens[..cap_k],
                    )
                    .map_err(|e| {
                        CoreError::IoError(format!(
                            "MetalResidentQwen4Session suffix verify_m: {e}"
                        ))
                    })?;
                Ok((v, acc, cap_k))
            }
            Err(e) => Err(CoreError::IoError(format!(
                "MetalResidentQwen4Session suffix verify_m: {e}"
            ))),
        }
    }

    fn prepare_verify_slot(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        token: TokenId,
        emb_dst: &mut Vec<f32>,
        ple_dst: &mut Vec<f32>,
        prev_snap: &mut Vec<u32>,
    ) -> CoreResult<bool> {
        let has_ple = prepare_step_inputs_into(st, ctx, token)?;
        emb_dst.resize(st.emb_scratch.len(), 0.0);
        emb_dst.copy_from_slice(&st.emb_scratch);
        if has_ple {
            ple_dst.resize(st.ple_scratch.len(), 0.0);
            ple_dst.copy_from_slice(&st.ple_scratch);
        }
        prev_snap.clone_from(&st.prev_tokens);
        Ok(has_ple)
    }

    fn read_optional_f32(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
        if reader.tensor_info(name).is_none() {
            return Ok(None);
        }
        reader.read_tensor_f32(name).map(Some)
    }

    /// Loads `blk.{config.num_layers}` (`nextn`) weights directly from `reader` into a
    /// `Qwen4MtpUpload` ready for `MetalResidentQwen4Session::attach_mtp`.
    ///
    /// Returns `Ok(None)` when the GGUF does not contain a complete `nextn` MTP block.
    pub(crate) fn build_mtp_upload_from_reader(
        reader: &ShardedGgufReader,
        config: &Qwen4ResidentConfig,
    ) -> CoreResult<Option<Qwen4MtpUpload>> {
        let prefix = format!("blk.{}", config.num_layers);

        let required_nextn = [
            format!("{prefix}.nextn.eh_proj.weight"),
            format!("{prefix}.nextn.enorm.weight"),
            format!("{prefix}.nextn.hnorm.weight"),
            format!("{prefix}.nextn.hc_head_norm.weight"),
            format!("{prefix}.nextn.hc_head_down.weight"),
            format!("{prefix}.nextn.hc_head_up.weight"),
        ];
        if required_nextn
            .iter()
            .any(|name| reader.tensor_info(name).is_none())
        {
            return Ok(None);
        }

        let Some(eh_proj_mat) = QuantizedGgmlMatrix::try_from_reader(reader, &required_nextn[0])?
        else {
            return Ok(None);
        };
        let enorm = reader.read_tensor_f32(&required_nextn[1])?;
        let hnorm = reader.read_tensor_f32(&required_nextn[2])?;
        let hc_head_norm = reader.read_tensor_f32(&required_nextn[3])?;
        let Some(hc_head_down_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &required_nextn[4])?
        else {
            return Ok(None);
        };
        let Some(hc_head_up_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &required_nextn[5])?
        else {
            return Ok(None);
        };

        let Some(hc_attn_src) = HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_attn")?
        else {
            return Ok(None);
        };
        let Some(hc_ffn_src) = HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_ffn")?
        else {
            return Ok(None);
        };

        let Some(wq_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_q.weight"))?
        else {
            return Ok(None);
        };
        let Some(wk_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_k.weight"))?
        else {
            return Ok(None);
        };
        let Some(wv_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_v.weight"))?
        else {
            return Ok(None);
        };
        let Some(wo_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_output.weight"))?
        else {
            return Ok(None);
        };
        let Some(q_norm) = read_optional_f32(reader, &format!("{prefix}.attn_q_norm.weight"))?
        else {
            return Ok(None);
        };
        let Some(k_norm) = read_optional_f32(reader, &format!("{prefix}.attn_k_norm.weight"))?
        else {
            return Ok(None);
        };

        let Some(router_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ffn_gate_inp.weight"))?
        else {
            return Ok(None);
        };
        let Some(shexp_gate_inp) =
            read_optional_f32(reader, &format!("{prefix}.ffn_gate_inp_shexp.weight"))?
        else {
            return Ok(None);
        };
        let Some(gate_exps_slab) = QuantizedGgmlMoeSlab::try_from_reader(
            reader,
            &format!("{prefix}.ffn_gate_exps.weight"),
        )?
        else {
            return Ok(None);
        };
        let Some(up_exps_slab) =
            QuantizedGgmlMoeSlab::try_from_reader(reader, &format!("{prefix}.ffn_up_exps.weight"))?
        else {
            return Ok(None);
        };
        let Some(down_exps_slab) = QuantizedGgmlMoeSlab::try_from_reader(
            reader,
            &format!("{prefix}.ffn_down_exps.weight"),
        )?
        else {
            return Ok(None);
        };
        let Some(shexp_gate_mat) = QuantizedGgmlMatrix::try_from_reader(
            reader,
            &format!("{prefix}.ffn_gate_shexp.weight"),
        )?
        else {
            return Ok(None);
        };
        let Some(shexp_up_mat) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ffn_up_shexp.weight"))?
        else {
            return Ok(None);
        };
        let Some(shexp_down_mat) = QuantizedGgmlMatrix::try_from_reader(
            reader,
            &format!("{prefix}.ffn_down_shexp.weight"),
        )?
        else {
            return Ok(None);
        };

        let eh_proj = matrix_to_quant_spec(eh_proj_mat)?;
        let (hc_attn, _) = convert_hc(hc_attn_src, config.hc_count)?;
        let (hc_ffn, _) = convert_hc(hc_ffn_src, config.hc_count)?;
        let hc_head = Qwen4HcUpload {
            norm: hc_head_norm,
            down_inject: matrix_to_quant_spec(hc_head_down_mat)?,
            up: matrix_to_quant_spec(hc_head_up_mat)?,
        };

        let full_attn = Qwen4FullAttnUpload {
            wq: matrix_to_quant_spec(wq_mat)?,
            wk: matrix_to_quant_spec(wk_mat)?,
            wv: matrix_to_quant_spec(wv_mat)?,
            wo: matrix_to_quant_spec(wo_mat)?,
            q_norm,
            k_norm,
        };

        let moe = Qwen4MoEUpload {
            router_w: matrix_to_f32_vec(router_mat)?,
            shexp_gate_inp,
            gate_exps: slab_to_expert_spec(gate_exps_slab)?,
            up_exps: slab_to_expert_spec(up_exps_slab)?,
            down_exps: slab_to_expert_spec(down_exps_slab)?,
            shexp_gate: matrix_to_quant_spec(shexp_gate_mat)?,
            shexp_up: matrix_to_quant_spec(shexp_up_mat)?,
            shexp_down: matrix_to_quant_spec(shexp_down_mat)?,
        };

        Ok(Some(Qwen4MtpUpload {
            enorm,
            hnorm,
            eh_proj,
            layer: Qwen4LayerUpload {
                hc_attn,
                ple: None,
                attn: Qwen4AttnUpload::FullAttn(full_attn),
                hc_ffn,
                moe,
            },
            hc_head,
        }))
    }

    /// Probes `blk.{config.num_layers}` in `reader` and attaches it to `st.session`.
    ///
    /// Gracefully sets `st.has_mtp = false` (leaving pure autoregressive decoding active)
    /// when `TV_QWEN4_MTP=0`, when the MTP block is absent, or if validation/upload fails.
    pub(crate) fn try_attach_mtp_from_reader(
        st: &mut ResidentQwen4State,
        reader: &ShardedGgufReader,
    ) {
        if st.mtp_attempted || !mtp_env_enabled() {
            return;
        }
        st.mtp_attempted = true;
        let upload = match build_mtp_upload_from_reader(reader, &st.config) {
            Ok(Some(u)) => u,
            Ok(None) | Err(_) => {
                st.has_mtp = false;
                return;
            }
        };
        st.has_mtp = st.session.attach_mtp(upload).is_ok();
        if st.has_mtp && fused_mtp_env_enabled() {
            let maybe_kind =
                reader
                    .tensor_info("token_embd.weight")
                    .and_then(|info| match info.ggml_type {
                        GGML_TYPE_Q5_K => Some(Qwen4QuantKind::Q5K),
                        GGML_TYPE_Q8_0 => Some(Qwen4QuantKind::Q8_0),
                        GGML_TYPE_F32 => Some(Qwen4QuantKind::F32),
                        _ => None,
                    });
            if let Some(kind) = maybe_kind {
                if let Ok(raw_bytes) = reader.read_tensor_raw_bytes("token_embd.weight") {
                    let embd_spec = Qwen4QuantMatrixSpec {
                        rows: st.config.vocab_size,
                        cols: st.config.hidden_size,
                        kind,
                        raw_bytes,
                    };
                    let _ = st.session.attach_token_embd(embd_spec);
                }
            }
        }
        #[cfg(test)]
        TEST_LAST_ATTACHED_FUSED.with(|cell| cell.set(st.session.has_fused_verify_draft()));
    }

    /// Runs zero-relaxation hybrid speculative greedy decoding combining the zero-GPU-cost
    /// suffix n-gram drafter (`M` up to `8`, automatically falling back to `M = 4`) with
    /// single-step `K=1` (`M=2`, single-command-buffer fused verify+draft when `token_embd` is
    /// GPU-resident) and multi-step chained `K in 2..=3` (`M in 3..=4`, single-command-buffer
    /// fused verify+draft-K when `token_embd` is GPU-resident) `blk.40` MTP drafting,
    /// preserving 100% bit-exact parity with pure greedy AR.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_speculative_greedy_decode(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[u32],
        first_tok: TokenId,
        start_pos: usize,
        max_tokens: usize,
        eos: TokenId,
        generated_tokens: &mut Vec<TokenId>,
    ) -> CoreResult<&'static str> {
        let mut emitted = 0_usize;
        let mut no_cb: crate::qwen4_resident_wire::DeltaCallback<'_> = None;
        run_speculative_greedy_decode_with_callback(
            st,
            ctx,
            prompt_ids,
            first_tok,
            start_pos,
            max_tokens,
            eos,
            generated_tokens,
            &mut emitted,
            &mut no_cb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_speculative_greedy_decode_with_callback(
        st: &mut ResidentQwen4State,
        ctx: &ResidentRunContext<'_>,
        prompt_ids: &[u32],
        first_tok: TokenId,
        start_pos: usize,
        max_tokens: usize,
        eos: TokenId,
        generated_tokens: &mut Vec<TokenId>,
        emitted_bytes: &mut usize,
        on_delta: &mut crate::qwen4_resident_wire::DeltaCallback<'_>,
    ) -> CoreResult<&'static str> {
        const MAX_VERIFY_SLOTS: usize = 8;
        const DEFAULT_VERIFY_M: usize = 4;

        let k = mtp_draft_k();
        let has_fused = st.session.has_fused_verify_draft();
        let use_fused_k1 = k == 1 && has_fused;
        let use_fused_km = k >= 2 && has_fused;
        let suffix_enabled = suffix_draft_env_enabled();
        let suffix_max_k_cfg = suffix_draft_max_k();
        let global_pos_mode = std::env::var("TV_QWEN4_MTP_POS_MODE").as_deref() == Ok("global");
        let max_seq_len = st.config.max_seq_len;
        let hidden_size = st.config.hidden_size;

        let mut cur_pos = start_pos;
        let mut y_cur = first_tok;
        let mut mtp_kv_pos = 0_usize;
        let mut pending_draft: Option<u32> = None;
        let mut pending_drafts: Vec<u32> = Vec::new();
        let mut total_accepted_drafts = 0_usize;
        let mut total_drafts = 0_usize;
        let mut total_steps = 0_usize;
        let mut suffix_hits = 0_usize;
        let mut suffix_drafts_total = 0_usize;
        let mut suffix_accepted = 0_usize;
        let mut suffix_zero_streak = 0_usize;
        let mut suffix_backoff_steps = 0_usize;
        let mut finish_reason = "Length";

        let mut suffix = SuffixNgramDrafter::new(prompt_ids);
        suffix.push_token(y_cur.0);

        let mut embs: [Vec<f32>; MAX_VERIFY_SLOTS] =
            std::array::from_fn(|_| vec![0.0_f32; hidden_size]);
        let mut ples: [Vec<f32>; MAX_VERIFY_SLOTS] = std::array::from_fn(|_| Vec::new());
        let mut has_ples = [false; MAX_VERIFY_SLOTS];
        let mut prev_snapshots: [Vec<u32>; MAX_VERIFY_SLOTS] = std::array::from_fn(|_| Vec::new());
        let mut draft_tokens = [0_u32; MAX_VERIFY_SLOTS - 1];

        while generated_tokens.len() < max_tokens {
            let remaining = max_tokens - generated_tokens.len();
            let suffix_active = if suffix_backoff_steps > 0 {
                suffix_backoff_steps -= 1;
                false
            } else {
                suffix_enabled
            };

            if suffix_active && remaining >= 3 && cur_pos + 3 < max_seq_len {
                let max_suffix_k = suffix_max_k_cfg
                    .min(remaining.saturating_sub(1))
                    .min(max_seq_len.saturating_sub(cur_pos + 1))
                    .min(MAX_VERIFY_SLOTS - 1);
                let max_k_normal = max_suffix_k.min(DEFAULT_VERIFY_M - 1);
                let suffix_drafts = if max_suffix_k >= 2 {
                    suffix
                        .propose_adaptive(max_k_normal, max_suffix_k)
                        .map_or_else(Vec::new, |p| p.tokens)
                } else {
                    Vec::new()
                };
                if suffix_drafts.len() >= 2 {
                    let prepared_k = suffix_drafts.len().min(max_suffix_k);
                    has_ples[0] = prepare_verify_slot(
                        st,
                        ctx,
                        y_cur,
                        &mut embs[0],
                        &mut ples[0],
                        &mut prev_snapshots[0],
                    )?;
                    for d in 0..prepared_k {
                        let d_tok = suffix_drafts[d];
                        draft_tokens[d] = d_tok;
                        has_ples[d + 1] = prepare_verify_slot(
                            st,
                            ctx,
                            TokenId(d_tok),
                            &mut embs[d + 1],
                            &mut ples[d + 1],
                            &mut prev_snapshots[d + 1],
                        )?;
                    }

                    let emb_refs: [&[f32]; MAX_VERIFY_SLOTS] =
                        std::array::from_fn(|i| embs[i].as_slice());
                    let ple_refs: [Option<&[f32]>; MAX_VERIFY_SLOTS] =
                        std::array::from_fn(|i| has_ples[i].then_some(ples[i].as_slice()));

                    let (verified, accepted_drafts, used_k) = verify_m_with_fallback(
                        st,
                        &emb_refs,
                        &ple_refs,
                        cur_pos,
                        &draft_tokens,
                        prepared_k,
                        DEFAULT_VERIFY_M,
                    )?;

                    pending_draft = None;
                    pending_drafts.clear();
                    suffix_hits += 1;
                    suffix_drafts_total += used_k;
                    suffix_accepted += accepted_drafts;
                    if accepted_drafts == 0 {
                        suffix_zero_streak += 1;
                        if suffix_zero_streak >= 2 {
                            suffix_backoff_steps = 2;
                            suffix_zero_streak = 0;
                        }
                    } else {
                        suffix_zero_streak = 0;
                    }
                    total_accepted_drafts += accepted_drafts;
                    total_drafts += used_k;
                    total_steps += 1;
                    #[cfg(test)]
                    TEST_SUFFIX_VERIFY_STEPS.with(|cell| cell.set(cell.get() + 1));

                    if accepted_drafts < prepared_k {
                        st.prev_tokens.clone_from(&prev_snapshots[accepted_drafts]);
                    }

                    let mut hit_eos = false;
                    for &tok_id in &verified {
                        let tok = TokenId(tok_id);
                        if tok == eos {
                            finish_reason = "Eos";
                            hit_eos = true;
                            break;
                        }
                        generated_tokens.push(tok);
                        suffix.push_token(tok_id);
                        if generated_tokens.len() >= max_tokens {
                            break;
                        }
                    }
                    crate::qwen4_resident_wire::emit_decoded_delta(
                        ctx.tokenizer,
                        generated_tokens,
                        emitted_bytes,
                        on_delta,
                    )?;
                    if hit_eos || generated_tokens.len() >= max_tokens {
                        break;
                    }

                    cur_pos += accepted_drafts + 1;
                    let last_id = *verified.last().ok_or(CoreError::InvalidLayout(
                        "step_verify_m_tokens_argmax returned empty verified tokens",
                    ))?;
                    y_cur = TokenId(last_id);
                    continue;
                }
            }

            let mtp_pos_start = if global_pos_mode {
                cur_pos.saturating_sub(1)
            } else {
                mtp_kv_pos
            };

            let draft_k = k
                .min(remaining.saturating_sub(1))
                .min(max_seq_len.saturating_sub(cur_pos + 1))
                .min(max_seq_len.saturating_sub(mtp_pos_start))
                .min(DEFAULT_VERIFY_M - 1);

            if draft_k == 0 {
                pending_drafts.clear();
                let has_ple = prepare_step_inputs_into(st, ctx, y_cur)?;
                let ResidentQwen4State {
                    session,
                    emb_scratch,
                    ple_scratch,
                    ..
                } = st;
                let ple_slice = has_ple.then_some(ple_scratch.as_slice());
                let next_id = session
                    .step_token_argmax(emb_scratch, ple_slice, cur_pos)
                    .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?;
                cur_pos += 1;
                let next_tok = TokenId(next_id);
                if next_tok == eos {
                    finish_reason = "Eos";
                    break;
                }
                generated_tokens.push(next_tok);
                suffix.push_token(next_tok.0);
                crate::qwen4_resident_wire::emit_decoded_delta(
                    ctx.tokenizer,
                    generated_tokens,
                    emitted_bytes,
                    on_delta,
                )?;
                y_cur = next_tok;
                continue;
            }

            if draft_k == 1 {
                pending_drafts.clear();
                has_ples[0] = prepare_verify_slot(
                    st,
                    ctx,
                    y_cur,
                    &mut embs[0],
                    &mut ples[0],
                    &mut prev_snapshots[0],
                )?;

                let (v_y0, v_y1, accepted) = if use_fused_k1 {
                    let draft_tok = match pending_draft.take() {
                        Some(tok) => tok,
                        None => {
                            let tok = st
                                .session
                                .step_mtp_draft_argmax(&embs[0], mtp_pos_start)
                                .map_err(|e| {
                                    CoreError::IoError(format!(
                                        "MetalResidentQwen4Session MTP: {e}"
                                    ))
                                })?;
                            if !global_pos_mode {
                                mtp_kv_pos = mtp_pos_start + 1;
                            }
                            tok
                        }
                    };

                    if suffix_active && remaining >= 4 && cur_pos + 3 < max_seq_len {
                        let max_ext_k = suffix_max_k_cfg
                            .min(remaining.saturating_sub(1))
                            .min(max_seq_len.saturating_sub(cur_pos + 1))
                            .min(MAX_VERIFY_SLOTS - 1);
                        let ext_drafts = if max_ext_k >= 3 {
                            suffix.extend_with_first_draft(draft_tok, max_ext_k - 1)
                        } else {
                            Vec::new()
                        };
                        if ext_drafts.len() >= 3 {
                            let prepared_k = ext_drafts.len().min(max_ext_k);
                            for d in 0..prepared_k {
                                let d_tok = ext_drafts[d];
                                draft_tokens[d] = d_tok;
                                has_ples[d + 1] = prepare_verify_slot(
                                    st,
                                    ctx,
                                    TokenId(d_tok),
                                    &mut embs[d + 1],
                                    &mut ples[d + 1],
                                    &mut prev_snapshots[d + 1],
                                )?;
                            }

                            let emb_refs: [&[f32]; MAX_VERIFY_SLOTS] =
                                std::array::from_fn(|i| embs[i].as_slice());
                            let ple_refs: [Option<&[f32]>; MAX_VERIFY_SLOTS] =
                                std::array::from_fn(|i| has_ples[i].then_some(ples[i].as_slice()));

                            let (verified, accepted_drafts, used_k) = verify_m_with_fallback(
                                st,
                                &emb_refs,
                                &ple_refs,
                                cur_pos,
                                &draft_tokens,
                                prepared_k,
                                DEFAULT_VERIFY_M,
                            )?;

                            suffix_hits += 1;
                            suffix_drafts_total += used_k;
                            suffix_accepted += accepted_drafts;
                            if accepted_drafts == 0 {
                                suffix_zero_streak += 1;
                                if suffix_zero_streak >= 2 {
                                    suffix_backoff_steps = 2;
                                    suffix_zero_streak = 0;
                                }
                            } else {
                                suffix_zero_streak = 0;
                            }
                            total_accepted_drafts += accepted_drafts;
                            total_drafts += used_k;
                            total_steps += 1;
                            #[cfg(test)]
                            TEST_SUFFIX_VERIFY_STEPS.with(|cell| cell.set(cell.get() + 1));

                            if accepted_drafts < prepared_k {
                                st.prev_tokens.clone_from(&prev_snapshots[accepted_drafts]);
                            }

                            let mut hit_eos = false;
                            for &tok_id in &verified {
                                let tok = TokenId(tok_id);
                                if tok == eos {
                                    finish_reason = "Eos";
                                    hit_eos = true;
                                    break;
                                }
                                generated_tokens.push(tok);
                                suffix.push_token(tok_id);
                                if generated_tokens.len() >= max_tokens {
                                    break;
                                }
                            }
                            crate::qwen4_resident_wire::emit_decoded_delta(
                                ctx.tokenizer,
                                generated_tokens,
                                emitted_bytes,
                                on_delta,
                            )?;
                            if hit_eos || generated_tokens.len() >= max_tokens {
                                break;
                            }

                            cur_pos += accepted_drafts + 1;
                            let last_id = *verified.last().ok_or(CoreError::InvalidLayout(
                                "step_verify_m_tokens_argmax returned empty verified tokens",
                            ))?;
                            y_cur = TokenId(last_id);
                            continue;
                        }
                    }

                    has_ples[1] = prepare_verify_slot(
                        st,
                        ctx,
                        TokenId(draft_tok),
                        &mut embs[1],
                        &mut ples[1],
                        &mut prev_snapshots[1],
                    )?;

                    let next_mtp_pos = if global_pos_mode {
                        cur_pos + 1
                    } else {
                        mtp_kv_pos
                    };

                    if next_mtp_pos < max_seq_len {
                        if !global_pos_mode {
                            mtp_kv_pos += 1;
                        }
                        let (y0, y1, acc, next_draft) = st
                            .session
                            .step_verify_2_and_draft_next_argmax(
                                &embs[0],
                                has_ples[0].then_some(ples[0].as_slice()),
                                &embs[1],
                                has_ples[1].then_some(ples[1].as_slice()),
                                cur_pos,
                                draft_tok,
                                next_mtp_pos,
                            )
                            .map_err(|e| {
                                CoreError::IoError(format!(
                                    "MetalResidentQwen4Session fused verify2+draft: {e}"
                                ))
                            })?;
                        pending_draft = Some(next_draft);
                        #[cfg(test)]
                        TEST_FUSED_VERIFY_STEPS.with(|cell| cell.set(cell.get() + 1));
                        (y0, y1, acc)
                    } else {
                        st.session
                            .step_verify_2_tokens_argmax(
                                &embs[0],
                                has_ples[0].then_some(ples[0].as_slice()),
                                &embs[1],
                                has_ples[1].then_some(ples[1].as_slice()),
                                cur_pos,
                                draft_tok,
                            )
                            .map_err(|e| {
                                CoreError::IoError(format!(
                                    "MetalResidentQwen4Session verify2: {e}"
                                ))
                            })?
                    }
                } else {
                    // Fallback K=1 (M=2) path using step_mtp_draft_argmax + step_verify_2_tokens_argmax.
                    let draft_tok = st
                        .session
                        .step_mtp_draft_argmax(&embs[0], mtp_pos_start)
                        .map_err(|e| {
                            CoreError::IoError(format!("MetalResidentQwen4Session MTP: {e}"))
                        })?;
                    if !global_pos_mode {
                        mtp_kv_pos = mtp_pos_start + 1;
                    }

                    has_ples[1] = prepare_verify_slot(
                        st,
                        ctx,
                        TokenId(draft_tok),
                        &mut embs[1],
                        &mut ples[1],
                        &mut prev_snapshots[1],
                    )?;

                    st.session
                        .step_verify_2_tokens_argmax(
                            &embs[0],
                            has_ples[0].then_some(ples[0].as_slice()),
                            &embs[1],
                            has_ples[1].then_some(ples[1].as_slice()),
                            cur_pos,
                            draft_tok,
                        )
                        .map_err(|e| {
                            CoreError::IoError(format!("MetalResidentQwen4Session verify2: {e}"))
                        })?
                };
                total_drafts += 1;
                total_steps += 1;

                if accepted {
                    total_accepted_drafts += 1;
                    let tok0 = TokenId(v_y0);
                    if tok0 == eos {
                        finish_reason = "Eos";
                        break;
                    }
                    generated_tokens.push(tok0);
                    suffix.push_token(tok0.0);
                    if generated_tokens.len() >= max_tokens {
                        crate::qwen4_resident_wire::emit_decoded_delta(
                            ctx.tokenizer,
                            generated_tokens,
                            emitted_bytes,
                            on_delta,
                        )?;
                        break;
                    }
                    let y1 = v_y1.ok_or(CoreError::InvalidLayout(
                        "accepted step_verify_2_tokens_argmax missing y1",
                    ))?;
                    let tok1 = TokenId(y1);
                    if tok1 == eos {
                        crate::qwen4_resident_wire::emit_decoded_delta(
                            ctx.tokenizer,
                            generated_tokens,
                            emitted_bytes,
                            on_delta,
                        )?;
                        finish_reason = "Eos";
                        break;
                    }
                    generated_tokens.push(tok1);
                    suffix.push_token(tok1.0);
                    crate::qwen4_resident_wire::emit_decoded_delta(
                        ctx.tokenizer,
                        generated_tokens,
                        emitted_bytes,
                        on_delta,
                    )?;
                    cur_pos += 2;
                    y_cur = tok1;
                } else {
                    // Roll back PLE n-gram history to keep y_cur and drop rejected draft_tok.
                    st.prev_tokens.clone_from(&prev_snapshots[0]);
                    let tok0 = TokenId(v_y0);
                    if tok0 == eos {
                        finish_reason = "Eos";
                        break;
                    }
                    generated_tokens.push(tok0);
                    suffix.push_token(tok0.0);
                    crate::qwen4_resident_wire::emit_decoded_delta(
                        ctx.tokenizer,
                        generated_tokens,
                        emitted_bytes,
                        on_delta,
                    )?;
                    cur_pos += 1;
                    y_cur = tok0;
                }
                continue;
            }

            // Multi-step chained blk.40 drafting (K in 2..=3) + batched M-token verification.
            // When `token_embd` is GPU-resident (`use_fused_km`), steps 1..N fuse M-token verify
            // and all K chained blk.40 drafts into ONE single MTLCommandBuffer.
            let m = draft_k + 1;
            has_ples[0] = prepare_verify_slot(
                st,
                ctx,
                y_cur,
                &mut embs[0],
                &mut ples[0],
                &mut prev_snapshots[0],
            )?;

            let (verified, accepted_drafts, ran_fused_km) = if use_fused_km {
                if pending_drafts.len() < draft_k {
                    pending_drafts.clear();
                    for d in 0..draft_k {
                        let draft_tok = st
                            .session
                            .step_mtp_draft_chain_argmax(&embs[d], mtp_pos_start + d, d > 0)
                            .map_err(|e| {
                                CoreError::IoError(format!(
                                    "MetalResidentQwen4Session MTP chain: {e}"
                                ))
                            })?;
                        pending_drafts.push(draft_tok);
                        draft_tokens[d] = draft_tok;
                        has_ples[d + 1] = prepare_verify_slot(
                            st,
                            ctx,
                            TokenId(draft_tok),
                            &mut embs[d + 1],
                            &mut ples[d + 1],
                            &mut prev_snapshots[d + 1],
                        )?;
                    }
                    if !global_pos_mode {
                        mtp_kv_pos = mtp_pos_start + draft_k;
                    }
                } else {
                    for d in 0..draft_k {
                        let draft_tok = pending_drafts[d];
                        draft_tokens[d] = draft_tok;
                        has_ples[d + 1] = prepare_verify_slot(
                            st,
                            ctx,
                            TokenId(draft_tok),
                            &mut embs[d + 1],
                            &mut ples[d + 1],
                            &mut prev_snapshots[d + 1],
                        )?;
                    }
                }

                let emb_refs: [&[f32]; MAX_VERIFY_SLOTS] =
                    std::array::from_fn(|i| embs[i].as_slice());
                let ple_refs: [Option<&[f32]>; MAX_VERIFY_SLOTS] =
                    std::array::from_fn(|i| has_ples[i].then_some(ples[i].as_slice()));

                let next_mtp_pos = if global_pos_mode {
                    cur_pos + 1
                } else {
                    mtp_kv_pos
                };

                if next_mtp_pos + draft_k <= max_seq_len {
                    if !global_pos_mode {
                        mtp_kv_pos = next_mtp_pos + draft_k;
                    }
                    let (v, acc, next_drafts) = st
                        .session
                        .step_verify_m_and_draft_k_argmax(
                            &emb_refs[..m],
                            &ple_refs[..m],
                            cur_pos,
                            &draft_tokens[..draft_k],
                            draft_k,
                            next_mtp_pos,
                        )
                        .map_err(|e| {
                            CoreError::IoError(format!(
                                "MetalResidentQwen4Session fused verify_m+draft_k: {e}"
                            ))
                        })?;
                    pending_drafts = next_drafts;
                    #[cfg(test)]
                    TEST_FUSED_VERIFY_STEPS.with(|cell| cell.set(cell.get() + 1));
                    (v, acc, true)
                } else {
                    pending_drafts.clear();
                    let (v, acc) = st
                        .session
                        .step_verify_m_tokens_argmax(
                            &emb_refs[..m],
                            &ple_refs[..m],
                            cur_pos,
                            &draft_tokens[..draft_k],
                        )
                        .map_err(|e| {
                            CoreError::IoError(format!("MetalResidentQwen4Session verify_m: {e}"))
                        })?;
                    (v, acc, false)
                }
            } else {
                for d in 0..draft_k {
                    let draft_tok = st
                        .session
                        .step_mtp_draft_chain_argmax(&embs[d], mtp_pos_start + d, d > 0)
                        .map_err(|e| {
                            CoreError::IoError(format!("MetalResidentQwen4Session MTP chain: {e}"))
                        })?;
                    draft_tokens[d] = draft_tok;
                    has_ples[d + 1] = prepare_verify_slot(
                        st,
                        ctx,
                        TokenId(draft_tok),
                        &mut embs[d + 1],
                        &mut ples[d + 1],
                        &mut prev_snapshots[d + 1],
                    )?;
                }

                let emb_refs: [&[f32]; MAX_VERIFY_SLOTS] =
                    std::array::from_fn(|i| embs[i].as_slice());
                let ple_refs: [Option<&[f32]>; MAX_VERIFY_SLOTS] =
                    std::array::from_fn(|i| has_ples[i].then_some(ples[i].as_slice()));

                let (v, acc) = st
                    .session
                    .step_verify_m_tokens_argmax(
                        &emb_refs[..m],
                        &ple_refs[..m],
                        cur_pos,
                        &draft_tokens[..draft_k],
                    )
                    .map_err(|e| {
                        CoreError::IoError(format!("MetalResidentQwen4Session verify_m: {e}"))
                    })?;
                (v, acc, false)
            };

            total_accepted_drafts += accepted_drafts;
            total_drafts += draft_k;
            total_steps += 1;

            if accepted_drafts < draft_k {
                // Restore exact PLE n-gram sliding window after the last accepted token.
                st.prev_tokens.clone_from(&prev_snapshots[accepted_drafts]);
            }

            let mut hit_eos = false;
            for &tok_id in &verified {
                let tok = TokenId(tok_id);
                if tok == eos {
                    finish_reason = "Eos";
                    hit_eos = true;
                    break;
                }
                generated_tokens.push(tok);
                suffix.push_token(tok_id);
                if generated_tokens.len() >= max_tokens {
                    break;
                }
            }
            crate::qwen4_resident_wire::emit_decoded_delta(
                ctx.tokenizer,
                generated_tokens,
                emitted_bytes,
                on_delta,
            )?;
            if hit_eos || generated_tokens.len() >= max_tokens {
                break;
            }

            cur_pos += accepted_drafts + 1;
            if !global_pos_mode && !ran_fused_km {
                // Advance past accepted draft slots so any rejected draft KV entries are
                // overwritten on the next step with zero stale entries or gaps.
                mtp_kv_pos = mtp_pos_start + (accepted_drafts + 1).min(draft_k);
            }
            let last_id = *verified.last().ok_or(CoreError::InvalidLayout(
                "step_verify_m_tokens_argmax returned empty verified tokens",
            ))?;
            y_cur = TokenId(last_id);
        }

        if total_drafts > 0 && std::env::var_os("TV_QWEN4_PROFILE").is_some() {
            let fused_active = use_fused_k1 || use_fused_km;
            let pct = (total_accepted_drafts as f64) * 100.0 / (total_drafts as f64);
            let avg_tok_per_step =
                ((total_accepted_drafts + total_steps) as f64) / (total_steps.max(1) as f64);
            let suffix_rate = if suffix_drafts_total > 0 {
                (suffix_accepted as f64) * 100.0 / (suffix_drafts_total as f64)
            } else {
                0.0
            };
            eprintln!(
                "[qwen4_mtp] K={k} fused={fused_active} accepted={total_accepted_drafts}/{total_drafts} ({pct:.1}%) avg_tok_per_step={avg_tok_per_step:.2} suffix_hits={suffix_hits} suffix_accepted={suffix_accepted}/{suffix_drafts_total} suffix_rate={suffix_rate:.1}%"
            );
        }

        Ok(finish_reason)
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use imp::{
    mtp_env_enabled, run_speculative_greedy_decode, run_speculative_greedy_decode_with_callback,
    try_attach_mtp_from_reader,
};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::PathBuf;

    use tensvode_loader_gguf::{
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GgufV3Writer, GgufValue,
    };

    use crate::qwen4_gguf::{Qwen4ExpGgufEngine, Qwen4MemoryMode};

    const F16_SCALE_0_03125: u16 = 0x2800;
    const F16_SCALE_0_0625: u16 = 0x2C00;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let name = format!(
            "tensvode_qwen4_mtp_wire_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_q8_0_matrix_bytes(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let blocks = in_dim / 32;
        let mut out = vec![0_u8; out_dim * blocks * 34];
        for r in 0..out_dim {
            for b in 0..blocks {
                let off = (r * blocks + b) * 34;
                out[off..off + 2].copy_from_slice(&F16_SCALE_0_03125.to_le_bytes());
                for j in 0..32 {
                    let q = (((r * 13 + b * 7 + j * 5 + seed) % 15) as i8) - 7;
                    out[off + 2 + j] = q as u8;
                }
            }
        }
        out
    }

    fn make_q5_k_matrix_bytes(in_dim: usize, out_dim: usize, seed: usize) -> Vec<u8> {
        let blocks = in_dim / 256;
        let mut out = vec![0_u8; out_dim * blocks * 176];
        for r in 0..out_dim {
            for b in 0..blocks {
                let off = (r * blocks + b) * 176;
                out[off..off + 2].copy_from_slice(&F16_SCALE_0_03125.to_le_bytes());
                for s in 0..4 {
                    out[off + 4 + s] = 1 + (((r + b + s + seed) % 3) as u8);
                }
                for j in 0..128 {
                    let lo = ((r + j + seed) % 7) as u8;
                    let hi = ((r * 3 + j + seed) % 7) as u8;
                    out[off + 48 + j] = lo | (hi << 4);
                }
            }
        }
        out
    }

    fn make_iq4_xs_slab_bytes(
        in_dim: usize,
        out_dim: usize,
        num_experts: usize,
        seed: usize,
    ) -> Vec<u8> {
        let blocks = in_dim / 256;
        let mut out = vec![0_u8; num_experts * out_dim * blocks * 136];
        for e in 0..num_experts {
            for r in 0..out_dim {
                for b in 0..blocks {
                    let off = ((e * out_dim + r) * blocks + b) * 136;
                    out[off..off + 2].copy_from_slice(&F16_SCALE_0_03125.to_le_bytes());
                    for j in 0..4 {
                        out[off + 4 + j] = 0x11;
                    }
                    for j in 0..128 {
                        let lo = ((e * 5 + r * 3 + j + seed) % 16) as u8;
                        let hi = ((e * 7 + r + j * 3 + seed) % 16) as u8;
                        out[off + 8 + j] = lo | (hi << 4);
                    }
                }
            }
        }
        out
    }

    fn make_iq4_nl_table_bytes(row_elems: usize, num_rows: usize, seed: usize) -> Vec<u8> {
        let blocks = row_elems / 32;
        let mut out = vec![0_u8; num_rows * blocks * 18];
        for r in 0..num_rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * 18;
                out[off..off + 2].copy_from_slice(&F16_SCALE_0_0625.to_le_bytes());
                for j in 0..16 {
                    let lo = ((r * 3 + b + j + seed) % 16) as u8;
                    let hi = ((r * 5 + b + j * 2 + seed) % 16) as u8;
                    out[off + 2 + j] = lo | (hi << 4);
                }
            }
        }
        out
    }

    fn det_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 19 + seed * 11 + 3) % 29) as f32 - 14.0) * scale)
            .collect()
    }

    /// Writes a 2-layer `qwen4exp` GGUF with full 4-stream Hyper-Connections, Layer-0 Gated
    /// DeltaNet, Layer-1 exact PLE + FullAttn Partial-RoPE GQA, Sparse Top-K MoE, and a
    /// complete native `blk.2` (`nextn`) MTP head using Q5_K / Q8_0 / IQ4_XS / F32 tensors.
    fn write_qwen4exp_with_blk2_mtp(tag: &str) -> PathBuf {
        write_qwen4exp_with_blk2_mtp_eos(tag, 15)
    }

    fn write_qwen4exp_with_blk2_mtp_eos(tag: &str, eos_token_id: u32) -> PathBuf {
        let dir = unique_temp_dir(tag);

        let hidden = 256_usize;
        let hc_count = 4_usize;
        let hc_dim = hc_count * hidden;
        let hc_lo = 32_usize;
        let q_heads = 4_usize;
        let kv_heads = 2_usize;
        let head_dim = 64_usize;
        let rotary_dim = 16_usize;
        let ffn_exp = 256_usize;
        let num_experts = 8_usize;
        let top_k = 2_usize;
        let vocab = 16_usize;
        let dn_conv_k = 4_usize;
        let ple_conv_k = 4_usize;
        let ple_ngram = 3_usize;
        let ple_heads_per_ngram = 2_usize;
        let ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram;
        let ple_row_elems = 32_usize;
        let ple_in_dim = ple_n_heads * ple_row_elems;
        let ple_table_rows = 64_usize;

        let mut w = GgufV3Writer::new();
        w.add_metadata(
            "general.architecture",
            GgufValue::Str("qwen4exp".to_string()),
        );
        w.add_metadata("qwen4exp.block_count", GgufValue::U32(3));
        w.add_metadata("qwen4exp.nextn_predict_layers", GgufValue::U32(1));
        w.add_metadata("qwen4exp.embedding_length", GgufValue::U32(hidden as u32));
        w.add_metadata(
            "qwen4exp.hyper_connection.count",
            GgufValue::U32(hc_count as u32),
        );
        w.add_metadata(
            "qwen4exp.attention.head_count",
            GgufValue::U32(q_heads as u32),
        );
        w.add_metadata(
            "qwen4exp.attention.head_count_kv",
            GgufValue::U32(kv_heads as u32),
        );
        w.add_metadata(
            "qwen4exp.attention.key_length",
            GgufValue::U32(head_dim as u32),
        );
        w.add_metadata(
            "qwen4exp.rope.dimension_count",
            GgufValue::U32(rotary_dim as u32),
        );
        w.add_metadata("qwen4exp.rope.freq_base", GgufValue::F32(10_000_000.0));
        w.add_metadata(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-6),
        );
        w.add_metadata(
            "qwen4exp.expert_feed_forward_length",
            GgufValue::U32(ffn_exp as u32),
        );
        w.add_metadata("qwen4exp.expert_count", GgufValue::U32(num_experts as u32));
        w.add_metadata("qwen4exp.expert_used_count", GgufValue::U32(top_k as u32));
        w.add_metadata("qwen4exp.context_length", GgufValue::U32(128));
        w.add_metadata(
            "qwen4exp.ple.layers",
            GgufValue::Array(vec![GgufValue::U32(1)]),
        );
        w.add_metadata("qwen4exp.ple.ngram_size", GgufValue::U32(ple_ngram as u32));
        w.add_metadata(
            "qwen4exp.ple.heads_per_ngram",
            GgufValue::U32(ple_heads_per_ngram as u32),
        );
        w.add_metadata(
            "qwen4exp.ple.conv_kernel",
            GgufValue::U32(ple_conv_k as u32),
        );
        w.add_metadata("qwen4exp.ple.eos_token_id", GgufValue::U32(eos_token_id));
        w.add_metadata(
            "qwen4exp.embedding_length_per_layer_input",
            GgufValue::U32(ple_row_elems as u32),
        );
        w.add_metadata(
            "qwen4exp.ple.layer_multipliers",
            GgufValue::Array(vec![
                GgufValue::U64(3),
                GgufValue::U64(5),
                GgufValue::U64(7),
            ]),
        );
        w.add_metadata(
            "qwen4exp.ple.head_offsets",
            GgufValue::Array(vec![
                GgufValue::U64(0),
                GgufValue::U64(16),
                GgufValue::U64(32),
                GgufValue::U64(48),
            ]),
        );
        w.add_metadata(
            "qwen4exp.ple.head_vocab_sizes",
            GgufValue::Array(vec![GgufValue::U64(16); 4]),
        );

        let tok_strings = [
            "<|bos|>",
            "H",
            "e",
            "l",
            "o",
            "\u{0120}",
            "w",
            "r",
            "d",
            "He",
            "ll",
            "Hello",
            "\u{0120}w",
            "ok",
            "!",
            "<|eos|>",
        ];
        w.add_metadata(
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                tok_strings
                    .iter()
                    .map(|s| GgufValue::Str((*s).to_string()))
                    .collect(),
            ),
        );
        w.add_metadata(
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![
                GgufValue::Str("H e".to_string()),
                GgufValue::Str("l l".to_string()),
                GgufValue::Str("\u{0120} w".to_string()),
            ]),
        );
        w.add_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(0));
        w.add_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(eos_token_id));

        w.add_raw_tensor(
            "token_embd.weight",
            vec![hidden, vocab],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hidden, vocab, 11),
        )
        .unwrap();
        w.add_raw_tensor(
            "per_layer_token_embd.weight",
            vec![ple_row_elems, ple_table_rows],
            GGML_TYPE_IQ4_NL,
            make_iq4_nl_table_bytes(ple_row_elems, ple_table_rows, 42),
        )
        .unwrap();
        w.add_f32_tensor(
            "output_hc_norm.weight",
            vec![hc_dim],
            &vec![1.0_f32; hc_dim],
        )
        .unwrap();
        w.add_raw_tensor(
            "output_hc_down.weight",
            vec![hc_dim, hc_lo],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hc_dim, hc_lo, 51),
        )
        .unwrap();
        w.add_raw_tensor(
            "output_hc_up.weight",
            vec![hc_lo, hc_dim],
            GGML_TYPE_Q8_0,
            make_q8_0_matrix_bytes(hc_lo, hc_dim, 52),
        )
        .unwrap();
        w.add_raw_tensor(
            "output.weight",
            vec![hidden, vocab],
            GGML_TYPE_Q5_K,
            make_q5_k_matrix_bytes(hidden, vocab, 53),
        )
        .unwrap();

        let q_total = q_heads * head_dim;
        let kv_total = kv_heads * head_dim;

        for l in 0..3_usize {
            let p = format!("blk.{l}");
            for (kind, s_off) in [("hc_attn", 10), ("hc_ffn", 20)] {
                w.add_f32_tensor(
                    format!("{p}.{kind}_norm.weight"),
                    vec![hc_dim],
                    &vec![1.0_f32; hc_dim],
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.{kind}_down_inject.weight"),
                    vec![hc_dim, hc_lo + hc_count],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hc_dim, hc_lo + hc_count, l * 100 + s_off),
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.{kind}_up.weight"),
                    vec![hc_lo, hc_dim],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hc_lo, hc_dim, l * 100 + s_off + 1),
                )
                .unwrap();
            }

            if l == 0 {
                let k_total = kv_heads * head_dim;
                let v_total = q_heads * head_dim;
                let conv_ch = 2 * k_total + v_total;
                w.add_raw_tensor(
                    format!("{p}.attn_qkv_gate.weight"),
                    vec![hidden, conv_ch + v_total],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hidden, conv_ch + v_total, 200),
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.ssm_ba.weight"),
                    vec![hidden, 2 * q_heads],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hidden, 2 * q_heads, 201),
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ssm_conv1d.weight"),
                    vec![dn_conv_k, conv_ch],
                    &det_f32(conv_ch * dn_conv_k, 202, 0.05),
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ssm_a"),
                    vec![q_heads],
                    &vec![-0.5_f32; q_heads],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ssm_dt.bias"),
                    vec![q_heads],
                    &vec![0.1_f32; q_heads],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.ssm_norm.weight"),
                    vec![head_dim],
                    &vec![1.0_f32; head_dim],
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.ssm_out.weight"),
                    vec![v_total, hidden],
                    GGML_TYPE_Q5_K,
                    make_q5_k_matrix_bytes(v_total, hidden, 203),
                )
                .unwrap();
            } else {
                if l == 1 {
                    w.add_f32_tensor(
                        format!("{p}.ple_key.weight"),
                        vec![ple_in_dim, hc_dim],
                        &det_f32(hc_dim * ple_in_dim, 300, 0.02),
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ple_value.weight"),
                        vec![ple_in_dim, hidden],
                        &det_f32(hidden * ple_in_dim, 301, 0.02),
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ple_norm_key.weight"),
                        vec![hc_dim],
                        &vec![1.0_f32; hc_dim],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ple_norm_query.weight"),
                        vec![hc_dim],
                        &vec![1.0_f32; hc_dim],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ple_norm_conv.weight"),
                        vec![hc_dim],
                        &vec![1.0_f32; hc_dim],
                    )
                    .unwrap();
                    w.add_f32_tensor(
                        format!("{p}.ple_conv1d.weight"),
                        vec![ple_conv_k, hc_dim],
                        &det_f32(hc_dim * ple_conv_k, 302, 0.05),
                    )
                    .unwrap();
                }
                w.add_raw_tensor(
                    format!("{p}.attn_q.weight"),
                    vec![hidden, 2 * q_total],
                    GGML_TYPE_Q5_K,
                    make_q5_k_matrix_bytes(hidden, 2 * q_total, 400 + l * 10),
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.attn_k.weight"),
                    vec![hidden, kv_total],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hidden, kv_total, 401 + l * 10),
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.attn_v.weight"),
                    vec![hidden, kv_total],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hidden, kv_total, 402 + l * 10),
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_q_norm.weight"),
                    vec![head_dim],
                    &vec![1.0_f32; head_dim],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.attn_k_norm.weight"),
                    vec![head_dim],
                    &vec![1.0_f32; head_dim],
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.attn_output.weight"),
                    vec![q_total, hidden],
                    GGML_TYPE_Q5_K,
                    make_q5_k_matrix_bytes(q_total, hidden, 403 + l * 10),
                )
                .unwrap();
            }

            w.add_raw_tensor(
                format!("{p}.ffn_gate_inp.weight"),
                vec![hidden, num_experts],
                GGML_TYPE_Q8_0,
                make_q8_0_matrix_bytes(hidden, num_experts, 500 + l),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ffn_gate_exps.weight"),
                vec![hidden, ffn_exp, num_experts],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs_slab_bytes(hidden, ffn_exp, num_experts, 600 + l),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ffn_up_exps.weight"),
                vec![hidden, ffn_exp, num_experts],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs_slab_bytes(hidden, ffn_exp, num_experts, 700 + l),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ffn_down_exps.weight"),
                vec![ffn_exp, hidden, num_experts],
                GGML_TYPE_IQ4_XS,
                make_iq4_xs_slab_bytes(ffn_exp, hidden, num_experts, 800 + l),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ffn_gate_shexp.weight"),
                vec![hidden, ffn_exp],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(hidden, ffn_exp, 900 + l),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ffn_up_shexp.weight"),
                vec![hidden, ffn_exp],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(hidden, ffn_exp, 910 + l),
            )
            .unwrap();
            w.add_raw_tensor(
                format!("{p}.ffn_down_shexp.weight"),
                vec![ffn_exp, hidden],
                GGML_TYPE_Q5_K,
                make_q5_k_matrix_bytes(ffn_exp, hidden, 920 + l),
            )
            .unwrap();
            w.add_f32_tensor(
                format!("{p}.ffn_gate_inp_shexp.weight"),
                vec![hidden],
                &vec![0.01_f32; hidden],
            )
            .unwrap();

            if l == 2 {
                w.add_f32_tensor(
                    format!("{p}.nextn.enorm.weight"),
                    vec![hidden],
                    &vec![1.0_f32; hidden],
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.nextn.hnorm.weight"),
                    vec![hc_dim],
                    &vec![1.0_f32; hc_dim],
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.nextn.eh_proj.weight"),
                    vec![2 * hidden, hidden],
                    GGML_TYPE_Q5_K,
                    make_q5_k_matrix_bytes(2 * hidden, hidden, 950),
                )
                .unwrap();
                w.add_f32_tensor(
                    format!("{p}.nextn.hc_head_norm.weight"),
                    vec![hidden, hc_count],
                    &vec![1.0_f32; hc_dim],
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.nextn.hc_head_down.weight"),
                    vec![hc_dim, hc_lo],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hc_dim, hc_lo, 951),
                )
                .unwrap();
                w.add_raw_tensor(
                    format!("{p}.nextn.hc_head_up.weight"),
                    vec![hc_lo, hc_dim],
                    GGML_TYPE_Q8_0,
                    make_q8_0_matrix_bytes(hc_lo, hc_dim, 952),
                )
                .unwrap();
            }
        }

        std::fs::write(dir.join("qwen4-blk2-mtp.gguf"), w.serialize().unwrap()).unwrap();
        dir
    }

    fn with_mtp_k(k: Option<usize>) {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        super::imp::set_test_mtp_k(k);
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        let _ = k;
    }

    fn with_fused_mtp(enabled: Option<bool>) {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        super::imp::set_test_fused_mtp(enabled);
        #[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
        let _ = enabled;
    }

    fn with_suffix_max_k(max_k: Option<usize>) {
        crate::qwen4_suffix_draft::set_test_suffix_max_k(max_k);
    }

    #[test]
    fn resident_gpu_mtp_speculative_greedy_matches_cpu_reference_bit_exact() {
        let dir = write_qwen4exp_with_blk2_mtp("spec_parity");

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            with_mtp_k(None);
            if std::env::var_os("TV_QWEN4_MTP_K").is_none() {
                assert_eq!(super::imp::mtp_draft_k(), 1);
            }
        }

        with_fused_mtp(Some(true));
        let full_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
        let ref_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb)
                .unwrap();

        assert!(full_engine.mtp_predictor().is_some());

        for mtp_k in [1_usize, 2, 3] {
            with_mtp_k(Some(mtp_k));
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            super::imp::reset_fused_verify_steps();

            for max_new_tokens in [1_usize, 2, 3, 5, 8] {
                let gpu_rep = full_engine
                    .generate_greedy("Hello world", max_new_tokens)
                    .unwrap();
                let ref_rep = ref_engine
                    .generate_greedy("Hello world", max_new_tokens)
                    .unwrap();
                assert_eq!(
                    gpu_rep.generated_tokens, ref_rep.generated_tokens,
                    "speculative greedy token mismatch at K={mtp_k}, max_new_tokens={max_new_tokens}"
                );
                assert_eq!(gpu_rep.text, ref_rep.text);
                assert_eq!(gpu_rep.finish_reason, ref_rep.finish_reason);
            }

            for short_prompt in ["H", "H!"] {
                let gpu_rep = full_engine.generate_greedy(short_prompt, 6).unwrap();
                let ref_rep = ref_engine.generate_greedy(short_prompt, 6).unwrap();
                assert_eq!(
                    gpu_rep.generated_tokens, ref_rep.generated_tokens,
                    "short prompt speculative greedy mismatch at K={mtp_k} for {short_prompt:?}"
                );
                assert_eq!(gpu_rep.finish_reason, ref_rep.finish_reason);
            }

            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            {
                assert!(
                    super::imp::last_attached_fused(),
                    "expected attach_token_embd to enable has_fused_verify_draft()"
                );
                assert!(
                    super::imp::fused_verify_steps() > 0,
                    "expected fused single-CB verify+draft path to execute for K={mtp_k}"
                );
            }
        }

        // Also verify fallback non-fused K=1 path when fused MTP is explicitly disabled.
        with_fused_mtp(Some(false));
        with_mtp_k(Some(1));
        let unfused_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        super::imp::reset_fused_verify_steps();
        for max_new_tokens in [2_usize, 5, 8] {
            let gpu_rep = unfused_engine
                .generate_greedy("Hello world", max_new_tokens)
                .unwrap();
            let ref_rep = ref_engine
                .generate_greedy("Hello world", max_new_tokens)
                .unwrap();
            assert_eq!(
                gpu_rep.generated_tokens, ref_rep.generated_tokens,
                "unfused K=1 fallback mismatch at max_new_tokens={max_new_tokens}"
            );
            assert_eq!(gpu_rep.finish_reason, ref_rep.finish_reason);
        }
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            assert!(!super::imp::last_attached_fused());
            assert_eq!(super::imp::fused_verify_steps(), 0);
        }

        with_mtp_k(None);
        with_fused_mtp(None);

        // Verify hybrid Suffix + Fused blk.40 MTP bit-exact parity across longer decode
        // with suffix enabled (default max_k=7 and explicit max_k=3) and suffix disabled.
        for (suffix_on, suffix_k) in [(true, Some(3_usize)), (true, Some(7_usize)), (false, None)] {
            crate::qwen4_suffix_draft::set_test_suffix_draft(Some(suffix_on));
            with_suffix_max_k(suffix_k);
            with_mtp_k(Some(1));
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            super::imp::reset_suffix_verify_steps();

            let gpu_rep = full_engine.generate_greedy("Hello world", 24).unwrap();
            let ref_rep = ref_engine.generate_greedy("Hello world", 24).unwrap();
            assert_eq!(
                gpu_rep.generated_tokens, ref_rep.generated_tokens,
                "hybrid suffix={suffix_on} max_k={suffix_k:?} parity mismatch"
            );
            assert_eq!(gpu_rep.text, ref_rep.text);
            assert_eq!(gpu_rep.finish_reason, ref_rep.finish_reason);
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            if !suffix_on {
                assert_eq!(super::imp::suffix_verify_steps(), 0);
            }
        }

        crate::qwen4_suffix_draft::set_test_suffix_draft(None);
        with_suffix_max_k(None);
        with_mtp_k(None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn suffix_ngram_drafter_hits_on_repeated_prompt_bit_exact() {
        // Use a non-argmax EOS token id so greedy decoding runs the full multi-step loop
        // and exercises full-prompt SuffixNgramDrafter hits + bit-exact parity.
        let dir = write_qwen4exp_with_blk2_mtp_eos("suffix_hits", 14);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        {
            with_suffix_max_k(None);
            if std::env::var_os("TV_QWEN4_SUFFIX_MAX_K").is_none() {
                assert_eq!(crate::qwen4_suffix_draft::suffix_draft_max_k(), 3);
            }
        }

        with_fused_mtp(Some(true));
        with_mtp_k(Some(1));
        crate::qwen4_suffix_draft::set_test_suffix_draft(Some(true));
        with_suffix_max_k(None);

        let full_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::FullResident).unwrap();
        let ref_engine =
            Qwen4ExpGgufEngine::open_with_mode(&dir, Qwen4MemoryMode::StreamingExperts32Gb)
                .unwrap();

        let repeated_prompt = "Hello world Hello world Hello world Hello world Hello world";

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        super::imp::reset_suffix_verify_steps();

        let gpu_rep = full_engine.generate_greedy(repeated_prompt, 24).unwrap();
        let ref_rep = ref_engine.generate_greedy(repeated_prompt, 24).unwrap();

        assert_eq!(
            gpu_rep.generated_tokens, ref_rep.generated_tokens,
            "suffix n-gram repeated prompt must match CPU reference bit-exact"
        );
        assert_eq!(gpu_rep.text, ref_rep.text);
        assert_eq!(gpu_rep.finish_reason, ref_rep.finish_reason);

        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        assert!(
            super::imp::suffix_verify_steps() > 0,
            "expected SuffixNgramDrafter to hit (suffix_hits > 0) on repeated prompt (gen={:?}, finish={})",
            gpu_rep.generated_tokens,
            gpu_rep.finish_reason
        );

        crate::qwen4_suffix_draft::set_test_suffix_draft(None);
        with_suffix_max_k(None);
        with_mtp_k(None);
        with_fused_mtp(None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
