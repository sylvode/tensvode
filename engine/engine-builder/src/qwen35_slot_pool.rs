//! Concurrent multi-slot duplex pool for dense Qwen3.5 Metal resident sessions.
//!
//! Shares all immutable GPU weights and compiled Metal 4 NAX pipelines zero-copy via
//! `Qwen35SlotFactory`, while giving each concurrent slot its own private DeltaNet states,
//! FP16 KV caches, scratch buffers, per-slot token-embedding cache, and dedicated
//! `MTLCommandQueue`. The shared 7-level LRU prefix cache (`Qwen4PrefixLruCache`) is locked
//! ONLY for sub-millisecond GPU blit restore/capture -- NEVER held across prefill or decode!

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) mod imp {
    use std::collections::HashMap;
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_types::{DeviceId, TokenId};
    use tensvode_loader_gguf::{decode_ggml_bytes_to_f32, ggml_tensor_byte_len};
    use tensvode_metal_core::{
        MetalResidentQwen4Session, Qwen35BatchDecodeOutput, Qwen35SlotFactory,
    };

    use crate::gemma4_gguf::StreamingUtf8Emitter;
    use crate::metal_batch_coord::{MetalBatchCoordinator, MetalBatchExecutor};
    use crate::qwen4_agent_cache::{
        MIN_PREFIX_MATCH_LEN, Qwen4GenerateOptions, Qwen4PrefixLruCache,
        StreamingToolJsonValidator, apply_presence_frequency_penalties, apply_repetition_penalty,
        collect_pinned_prefix_boundaries, prefix_cache_enabled, sample_token_with_top_p_min_p,
        select_constrained_token,
    };
    use crate::qwen4_gguf::Qwen4GenerateReport;
    use crate::qwen4_prefix_cache::{
        default_model_context_digest, is_substantial_lcp, prefix_cache_max_slots,
        prune_pinned_boundaries, qwen35_prefix_cache_max_bytes,
        resolve_pre_turn_end_system_body_boundary, resolve_prefix_cache_scope,
        resolve_shared_prefix_hint_boundary, strict_serve_isolation_enabled,
    };
    use crate::qwen4_resident_wire::{DeltaCallback, ResidentRunContext};

    const TOKEN_EMBD_TENSOR_NAME: &str = "token_embd.weight";
    const TOKEN_EMBD_CACHE_CAP: usize = 16_384;
    const Q35_CANCEL_CHUNK: usize = 64;

    #[derive(Clone, Copy)]
    struct EmbLayout {
        ggml_type: u32,
        vocab_size: usize,
        row_elems: usize,
        row_bytes: usize,
    }

    pub(crate) struct Qwen35PrefillReq {
        token_embds: Vec<Vec<f32>>,
        start_pos: usize,
    }

    pub(crate) struct Qwen35DecodeReq {
        token_embd: Vec<f32>,
        pos: usize,
        want_logits: bool,
    }

    impl MetalBatchExecutor for MetalResidentQwen4Session {
        type PrefillReq = Qwen35PrefillReq;
        type DecodeReq = Qwen35DecodeReq;
        type DecodeOut = Qwen35BatchDecodeOutput;

        fn can_coalesce_prefill(req: &Self::PrefillReq) -> bool {
            // Keep short (< 4) segments on the exact FP32 path so coalescing never alters
            // numerical precision vs batch=1.
            req.token_embds.len() >= 4
        }

        fn exec_prefill_batch(
            sessions: &mut [&mut Self],
            reqs: &[Self::PrefillReq],
        ) -> Result<(), String> {
            let per_slot_refs: Vec<Vec<&[f32]>> = reqs
                .iter()
                .map(|r| r.token_embds.iter().map(Vec::as_slice).collect())
                .collect();
            let emb_slices: Vec<&[&[f32]]> = per_slot_refs.iter().map(Vec::as_slice).collect();
            let starts: Vec<usize> = reqs.iter().map(|r| r.start_pos).collect();
            MetalResidentQwen4Session::prefill_batch_qwen35_dense(sessions, &emb_slices, &starts)
        }

        fn exec_decode_batch(
            sessions: &mut [&mut Self],
            reqs: &[Self::DecodeReq],
        ) -> Result<Vec<Self::DecodeOut>, String> {
            let emb_refs: Vec<&[f32]> = reqs.iter().map(|r| r.token_embd.as_slice()).collect();
            let positions: Vec<usize> = reqs.iter().map(|r| r.pos).collect();
            let want_logits: Vec<bool> = reqs.iter().map(|r| r.want_logits).collect();
            MetalResidentQwen4Session::step_batch_decode_qwen35(
                sessions,
                &emb_refs,
                &positions,
                &want_logits,
            )
        }
    }

    struct Qwen35Slot {
        session: Option<MetalResidentQwen4Session>,
        emb_layout: Option<EmbLayout>,
        emb_cache: HashMap<u32, Vec<f32>>,
        raw_row: Vec<u8>,
        emb_scratch: Vec<f32>,
    }

    impl Qwen35Slot {
        fn new(session: MetalResidentQwen4Session, hidden_dim: usize) -> Self {
            Self {
                session: Some(session),
                emb_layout: None,
                emb_cache: HashMap::new(),
                raw_row: Vec::new(),
                emb_scratch: Vec::with_capacity(hidden_dim),
            }
        }

        fn session_mut(&mut self) -> CoreResult<&mut MetalResidentQwen4Session> {
            self.session.as_mut().ok_or(CoreError::HandlePoisoned(
                "Qwen35 slot missing live session",
            ))
        }

        fn take_session(&mut self) -> CoreResult<MetalResidentQwen4Session> {
            self.session.take().ok_or(CoreError::HandlePoisoned(
                "Qwen35 slot missing live session",
            ))
        }

        fn put_session(&mut self, session: MetalResidentQwen4Session) {
            self.session = Some(session);
        }

        fn load_emb_into(
            &mut self,
            ctx: &ResidentRunContext<'_>,
            token: TokenId,
        ) -> CoreResult<()> {
            if let Some(cached) = self.emb_cache.get(&token.0) {
                self.emb_scratch.clear();
                self.emb_scratch.extend_from_slice(cached);
                return Ok(());
            }
            let layout = match self.emb_layout {
                Some(l) => l,
                None => {
                    let loc = ctx
                        .reader
                        .tensor_info(TOKEN_EMBD_TENSOR_NAME)
                        .ok_or(CoreError::ArtifactCorrupted("missing token_embd.weight"))?;
                    if loc.dims.len() < 2 {
                        return Err(CoreError::InvalidLayout(
                            "token_embd.weight must have at least 2 dimensions",
                        ));
                    }
                    let row_elems = ctx.token_embd.row_elems;
                    let vocab_size = *loc
                        .dims
                        .last()
                        .ok_or(CoreError::InvalidLayout("token_embd missing vocab dim"))?;
                    let row_bytes = ggml_tensor_byte_len(loc.ggml_type, row_elems)?;
                    let l = EmbLayout {
                        ggml_type: loc.ggml_type,
                        vocab_size,
                        row_elems,
                        row_bytes,
                    };
                    self.emb_layout = Some(l);
                    l
                }
            };
            let idx = token.0 as usize;
            if idx >= layout.vocab_size {
                return Err(CoreError::InvalidLayout("token_id out of vocab bounds"));
            }
            let byte_off = idx
                .checked_mul(layout.row_bytes)
                .ok_or(CoreError::InvalidLayout("token_embd offset overflow"))?;
            self.raw_row.resize(layout.row_bytes, 0);
            ctx.reader.read_tensor_subrange_into(
                TOKEN_EMBD_TENSOR_NAME,
                byte_off as u64,
                &mut self.raw_row,
            )?;
            let decoded =
                decode_ggml_bytes_to_f32(layout.ggml_type, &self.raw_row, layout.row_elems)?;
            if self.emb_cache.len() >= TOKEN_EMBD_CACHE_CAP {
                self.emb_cache.clear();
            }
            self.emb_cache.insert(token.0, decoded.clone());
            self.emb_scratch = decoded;
            Ok(())
        }
    }

    fn configured_qwen35_slot_limits() -> (usize, bool) {
        if let Ok(v) = std::env::var("TV_QWEN35_SLOTS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                let clamped = n.clamp(1, 8);
                return (clamped, clamped >= 2);
            }
        }
        if let Ok(v) = std::env::var("TV_SERVE_MAX_BATCH") {
            if let Ok(n) = v.trim().parse::<usize>() {
                let clamped = n.clamp(1, 8);
                return (clamped, clamped >= 2);
            }
        }
        (2, false)
    }

    struct SlotPoolInner {
        idle: Vec<Qwen35Slot>,
        created: usize,
        max_slots: usize,
    }

    struct SlotLease<'a> {
        pool: &'a Qwen35SlotPool,
        slot: Option<Qwen35Slot>,
    }

    impl Drop for SlotLease<'_> {
        fn drop(&mut self) {
            if let Some(slot) = self.slot.take() {
                if slot.session.is_some() {
                    if let Ok(mut guard) = self.pool.inner.lock() {
                        guard.idle.push(slot);
                        self.pool.cv.notify_one();
                    }
                }
            }
        }
    }

    /// Concurrent multi-slot pool for dense Qwen3.5 Metal resident sessions (`TV_SERVE_MAX_BATCH`).
    pub(crate) struct Qwen35SlotPool {
        inner: Mutex<SlotPoolInner>,
        cv: Condvar,
        factory: Qwen35SlotFactory,
        coord: MetalBatchCoordinator<MetalResidentQwen4Session>,
        hidden_dim: usize,
        prefix_cache: Mutex<Qwen4PrefixLruCache>,
    }

    impl Qwen35SlotPool {
        pub(crate) fn new(
            primary: MetalResidentQwen4Session,
            hidden_dim: usize,
        ) -> CoreResult<Self> {
            let factory = primary
                .slot_factory_qwen35()
                .map_err(|e| CoreError::IoError(format!("Qwen35SlotFactory: {e}")))?;
            let (max_slots, prewarm_all) = configured_qwen35_slot_limits();
            let mut idle = Vec::with_capacity(max_slots);
            idle.push(Qwen35Slot::new(primary, hidden_dim));
            let mut created = 1_usize;
            if prewarm_all {
                while created < max_slots {
                    match factory.create_slot() {
                        Ok(sess) => {
                            idle.push(Qwen35Slot::new(sess, hidden_dim));
                            created += 1;
                        }
                        Err(_) => break,
                    }
                }
            }
            let coord = MetalBatchCoordinator::from_env(max_slots);
            Ok(Self {
                inner: Mutex::new(SlotPoolInner {
                    idle,
                    created,
                    max_slots,
                }),
                cv: Condvar::new(),
                factory,
                coord,
                hidden_dim,
                prefix_cache: Mutex::new(Qwen4PrefixLruCache::with_limits(
                    prefix_cache_max_slots(),
                    qwen35_prefix_cache_max_bytes(),
                )),
            })
        }

        fn acquire(&self, opts: Option<&Qwen4GenerateOptions>) -> CoreResult<SlotLease<'_>> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| CoreError::HandlePoisoned("Qwen35 Metal slot pool poisoned"))?;
            loop {
                if opts.is_some_and(Qwen4GenerateOptions::is_cancelled) {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                if let Some(slot) = guard.idle.pop() {
                    return Ok(SlotLease {
                        pool: self,
                        slot: Some(slot),
                    });
                }
                if guard.created < guard.max_slots {
                    guard.created += 1;
                    drop(guard);
                    match self.factory.create_slot() {
                        Ok(sess) => {
                            return Ok(SlotLease {
                                pool: self,
                                slot: Some(Qwen35Slot::new(sess, self.hidden_dim)),
                            });
                        }
                        Err(_) => {
                            if let Ok(mut g) = self.inner.lock() {
                                g.created = g.created.saturating_sub(1);
                                self.cv.notify_all();
                            }
                            return Err(CoreError::DeviceFault {
                                device: DeviceId(0),
                                reason: "Qwen35 Metal shared slot allocation failed",
                            });
                        }
                    }
                }
                let (next_guard, _) = self
                    .cv
                    .wait_timeout(guard, Duration::from_millis(10))
                    .map_err(|_| CoreError::HandlePoisoned("Qwen35 Metal slot pool poisoned"))?;
                guard = next_guard;
            }
        }

        pub(crate) fn reset_all_idle(&self) -> CoreResult<()> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| CoreError::HandlePoisoned("Qwen35 Metal slot pool poisoned"))?;
            for slot in &mut guard.idle {
                if let Some(sess) = slot.session.as_mut() {
                    sess.reset_state();
                }
            }
            Ok(())
        }

        pub(crate) fn step_token_logits(
            &self,
            ctx: &ResidentRunContext<'_>,
            token: TokenId,
            pos: usize,
        ) -> CoreResult<Vec<f32>> {
            let mut lease = self.acquire(None)?;
            let slot = lease
                .slot
                .as_mut()
                .ok_or(CoreError::HandlePoisoned("missing Qwen35 slot"))?;
            if pos == 0 {
                slot.session_mut()?.reset_state();
            }
            slot.load_emb_into(ctx, token)?;
            let emb = slot.emb_scratch.clone();
            slot.session_mut()?
                .step_token_logits(&emb, None, pos)
                .map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))
        }

        pub(crate) fn generate_with_options_callback(
            &self,
            ctx: &ResidentRunContext<'_>,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
            mut on_delta: DeltaCallback<'_>,
        ) -> CoreResult<Qwen4GenerateReport> {
            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let Some(&last_prompt) = prompt_ids.last() else {
                return Err(CoreError::Config("prompt_ids must be non-empty"));
            };
            let t_start = Instant::now();
            let mut lease = self.acquire(Some(opts))?;
            let session_guard = self.coord.enter_session();
            let slot = lease
                .slot
                .as_mut()
                .ok_or(CoreError::HandlePoisoned("missing Qwen35 slot"))?;

            let prefix_len_total = prompt_ids.len().saturating_sub(1);
            let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
            let default_digest = default_model_context_digest(ctx.model_fingerprint);
            let scope = resolve_prefix_cache_scope(
                opts,
                &default_digest,
                prefix_cache_enabled(),
                strict_serve_isolation_enabled(),
            );
            let allow_l2_ssd = scope
                .as_ref()
                .is_some_and(|sc| sc.context_digest == default_digest);

            // Brief lock ONLY for lookup + sub-ms GPU blit restore + history discovery.
            let (restored_prefix, substantial_lcp, candidates) = if let Some(ref sc) = scope {
                let mut cache = self
                    .prefix_cache
                    .lock()
                    .map_err(|_| CoreError::HandlePoisoned("Qwen35 prefix cache mutex poisoned"))?;
                let mut restored = 0_usize;
                if prefix_len_total >= MIN_PREFIX_MATCH_LEN {
                    let sess = slot.session_mut()?;
                    if let Some((snap, _prev, matched_len)) = cache.find_best_prefix_tiered(
                        sess,
                        sc.domain_id,
                        &sc.context_digest,
                        allow_l2_ssd,
                        &prompt_u32,
                    ) {
                        if sess.restore_prefix_snapshot(snap, sc.domain_id).is_ok() {
                            restored = matched_len;
                        }
                    }
                }
                let sub_lcp = cache
                    .discover_lcp_boundary_with_ref_len(
                        sc.domain_id,
                        &sc.context_digest,
                        &prompt_u32,
                    )
                    .and_then(|(lcp, ref_len)| is_substantial_lcp(lcp, ref_len).then_some(lcp))
                    .filter(|&b| b <= prefix_len_total);
                let shared_hint = resolve_shared_prefix_hint_boundary(
                    &prompt_u32,
                    ctx.tokenizer,
                    opts.shared_prefix_hint.as_deref(),
                );
                // For recurrent DeltaNet, capture the exact boundary right BEFORE `<|im_end|>\n`
                // so a no-context warmup snapshot immediately matches the very first rolling-context
                // request (which appends `[Context]` inside the system turn before `<|im_end|>`).
                let sys_body = resolve_pre_turn_end_system_body_boundary(
                    &prompt_u32,
                    ctx.tokenizer,
                    shared_hint,
                );
                let mut raw =
                    collect_pinned_prefix_boundaries(&prompt_u32, ctx.tokenizer, opts, None);
                if let Some(body) = sys_body {
                    raw.push(body);
                }
                if let Some(lcp) = sub_lcp {
                    raw.push(lcp);
                }
                let preferred_hint = sys_body.or(shared_hint);
                let pruned = prune_pinned_boundaries(&raw, preferred_hint, sub_lcp);
                cache.record_prompt_history(
                    sc.domain_id,
                    sc.context_digest.clone(),
                    &prompt_u32[..prefix_len_total],
                );
                (restored, sub_lcp, pruned)
            } else {
                (0_usize, None, Vec::new())
            };

            if restored_prefix == 0 {
                slot.session_mut()?.reset_state();
            }

            let mut cur_pos = restored_prefix;
            let mut captured_full_pinned = false;

            let prefill_slice = |sl: &mut Qwen35Slot,
                                 tokens: &[TokenId],
                                 start_pos: usize|
             -> CoreResult<()> {
                let mut off = 0_usize;
                for chunk in tokens.chunks(Q35_CANCEL_CHUNK) {
                    if opts.is_cancelled() {
                        return Err(CoreError::Cancelled("SSE client disconnected"));
                    }
                    let mut emb_storage: Vec<Vec<f32>> = Vec::with_capacity(chunk.len());
                    for &tok in chunk {
                        sl.load_emb_into(ctx, tok)?;
                        emb_storage.push(sl.emb_scratch.clone());
                    }
                    let sess = sl.take_session()?;
                    let (sess, res) = self.coord.submit_prefill(
                        sess,
                        Qwen35PrefillReq {
                            token_embds: emb_storage,
                            start_pos: start_pos + off,
                        },
                    );
                    sl.put_session(sess);
                    res.map_err(|e| CoreError::IoError(format!("MetalResidentQwen4Session: {e}")))?;
                    off += chunk.len();
                }
                Ok(())
            };

            {
                let _prefill_guard = self.coord.enter_prefill();
                if let Some(ref sc) = scope {
                    for candidate in candidates {
                        if candidate > cur_pos && candidate <= prefix_len_total {
                            prefill_slice(slot, &prompt_ids[cur_pos..candidate], cur_pos)?;
                            cur_pos = candidate;
                            if let Ok(snap) = slot
                                .session_mut()?
                                .capture_prefix_snapshot(candidate, sc.domain_id)
                            {
                                if let Ok(mut cache) = self.prefix_cache.lock() {
                                    cache.insert_with_priority(
                                        sc.domain_id,
                                        sc.context_digest.clone(),
                                        allow_l2_ssd,
                                        prompt_u32[..candidate].to_vec(),
                                        Vec::new(),
                                        snap,
                                        true,
                                        substantial_lcp == Some(candidate),
                                    );
                                }
                                if candidate == prefix_len_total {
                                    captured_full_pinned = true;
                                }
                            }
                        }
                    }
                }

                if cur_pos < prefix_len_total {
                    prefill_slice(slot, &prompt_ids[cur_pos..prefix_len_total], cur_pos)?;
                    cur_pos = prefix_len_total;
                }
            }

            if let Some(ref sc) = scope {
                if !captured_full_pinned
                    && prefix_len_total >= 48
                    && prefix_len_total >= restored_prefix.saturating_add(32)
                {
                    if let Ok(snap) = slot
                        .session_mut()?
                        .capture_prefix_snapshot(prefix_len_total, sc.domain_id)
                    {
                        if let Ok(mut cache) = self.prefix_cache.lock() {
                            cache.insert_with_priority(
                                sc.domain_id,
                                sc.context_digest.clone(),
                                allow_l2_ssd,
                                prompt_u32[..prefix_len_total].to_vec(),
                                Vec::new(),
                                snap,
                                false,
                                false,
                            );
                        }
                    }
                }
            }

            if opts.is_cancelled() {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let max_tokens = opts.max_tokens.max(1);
            let temperature = opts.temperature;
            let rep_pen = opts.effective_repetition_penalty();
            let use_json = opts.effective_json_grammar();
            let fast_argmax = !use_json
                && (!temperature.is_finite() || temperature <= 0.0)
                && (!rep_pen.is_finite() || rep_pen <= 1.0)
                && opts.presence_penalty == 0.0
                && opts.frequency_penalty == 0.0;
            let eos = ctx.tokenizer.eos_token();

            let mut validator = use_json
                .then(|| StreamingToolJsonValidator::for_schema(opts.json_schema.as_deref()));
            let mut emitter = StreamingUtf8Emitter::new(&opts.stop_sequences);
            let mut generated: Vec<TokenId> = Vec::with_capacity(max_tokens.min(1024));
            let mut rng = cur_pos as u64;
            let mut cur_tok = last_prompt;
            let mut ttft_ms = 0.0_f64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason: &'static str = "Length";

            {
                let _decode_guard = self.coord.enter_decode();
                for step in 0..max_tokens {
                    let pos = cur_pos + step;
                    if opts.is_cancelled() {
                        return Err(CoreError::Cancelled("SSE client disconnected"));
                    }
                    slot.load_emb_into(ctx, cur_tok)?;
                    let sess = slot.take_session()?;
                    let (sess, res) = self.coord.submit_decode(
                        sess,
                        Qwen35DecodeReq {
                            token_embd: slot.emb_scratch.clone(),
                            pos,
                            want_logits: !fast_argmax,
                        },
                    );
                    slot.put_session(sess);
                    let out = res.map_err(|e| {
                        CoreError::IoError(format!("MetalResidentQwen4Session: {e}"))
                    })?;
                    let next_id = match out {
                        Qwen35BatchDecodeOutput::Argmax(id) => id,
                        Qwen35BatchDecodeOutput::Logits(mut logits) => {
                            if step > 0 {
                                apply_repetition_penalty(&mut logits, &generated, rep_pen);
                                apply_presence_frequency_penalties(
                                    &mut logits,
                                    &generated,
                                    opts.presence_penalty,
                                    opts.frequency_penalty,
                                );
                            }
                            if let Some(val) = validator.as_mut() {
                                select_constrained_token(&logits, ctx.tokenizer, eos, val)
                            } else if temperature <= 0.0 {
                                logits
                                    .iter()
                                    .enumerate()
                                    .fold((0_usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                                        if v > bv { (i, v) } else { (bi, bv) }
                                    })
                                    .0 as u32
                            } else {
                                sample_token_with_top_p_min_p(
                                    &logits,
                                    temperature,
                                    opts.top_p,
                                    opts.min_p,
                                    &mut rng,
                                )
                                .0
                            }
                        }
                    };
                    if step == 0 {
                        ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                        t_first_tok = Some(Instant::now());
                    }
                    let next_tok = TokenId(next_id);
                    if next_tok == eos {
                        finish_reason = "Eos";
                        break;
                    }
                    generated.push(next_tok);
                    let piece = ctx.tokenizer.token_bytes(next_tok)?;
                    if emitter.push_bytes(piece, &mut on_delta)? {
                        finish_reason = "Stop";
                        break;
                    }
                    cur_tok = next_tok;
                }
            }
            drop(session_guard);

            let text = emitter.finish(&mut on_delta)?;
            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let gen_count = generated.len();
            let decode_after_first = gen_count.saturating_sub(1);
            let decode_ms = t_first_tok.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            let itl_ms = if decode_after_first > 0 {
                decode_ms / (decode_after_first as f64)
            } else {
                0.0
            };
            let decode_tok_s = if decode_after_first > 0 && decode_ms > 0.0 {
                (decode_after_first as f64) / (decode_ms / 1000.0)
            } else if gen_count == 1 && total_ms > 0.0 {
                1000.0 / total_ms
            } else {
                0.0
            };

            Ok(Qwen4GenerateReport {
                prompt_tokens: prompt_ids.len(),
                restored_prefix,
                generated_token_count: gen_count,
                generated_tokens: generated,
                text,
                finish_reason,
                load_ms: ctx.load_ms,
                ttft_ms,
                itl_ms,
                decode_tok_s,
                total_ms,
            })
        }
    }
}
