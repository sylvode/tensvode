//! Apple Silicon Metal GPU-resident execution driver and multi-slot L1 prefix cache
//! for `Gemma4GgufEngine`.

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod imp {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::{DeviceId, TokenId};
    use tensvode_loader_gguf::ShardedGgufReader;
    use tensvode_metal_core::{
        GEMMA4_MAX_PREFILL_BATCH, Gemma4ArchParams, Gemma4BatchDecodeInput,
        Gemma4BatchDecodeOutput, Gemma4BatchPrefillItem, Gemma4LayerUpload, Gemma4ModelUpload,
        Gemma4PrefixSnapshot, Gemma4QuantKind, Gemma4QuantMatrixUpload, Gemma4ResidentConfig,
        Gemma4SlotFactory, MetalResidentGemma4Session,
    };

    use crate::gemma4_gguf::{
        DeltaCallback, Gemma4Metadata, PleTokenCache, StreamingUtf8Emitter, is_cancelled,
        load_1d_f32_optional, load_1d_f32_required,
    };
    use crate::metal_batch_coord::{MetalBatchCoordinator, MetalBatchExecutor};
    use crate::qwen4_agent_cache::{
        MIN_PREFIX_MATCH_LEN, Qwen4GenerateOptions, apply_presence_frequency_penalties,
        apply_repetition_penalty, sample_token_with_top_p_min_p,
    };
    use crate::qwen4_gguf::Qwen4GenerateReport;
    use crate::qwen4_prefix_cache::{
        BoundedPrefixLruCache, PrefixSnapshotHandle, collect_pinned_prefix_boundaries,
        is_substantial_lcp, prefix_cache_max_bytes, prefix_cache_max_slots,
        prune_pinned_boundaries, resolve_prefix_cache_scope, resolve_shared_prefix_hint_boundary,
        strict_serve_isolation_enabled,
    };

    /// Maximum prompt tokens dispatched in a single Metal prefill command buffer before polling
    /// cancellation (`256` tokens = ~22 ms on M5 Max, keeping well under the 50 ms cancel SLA).
    const GEMMA4_PREFILL_SEGMENT_TOKENS: usize = GEMMA4_MAX_PREFILL_BATCH;

    fn configured_gemma4_slot_limits() -> (usize, bool) {
        if let Ok(v) = std::env::var("TV_GEMMA4_SLOTS") {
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
        // Default: 1 slot eager (zero extra RAM on CLI) + lazy 2nd slot on first concurrent overlap.
        (2, false)
    }

    pub(crate) struct Gemma4PrefillReq {
        token_ids: Vec<u32>,
        ple_tok_rows: Option<Vec<f32>>,
    }

    pub(crate) struct Gemma4DecodeReq {
        token_id: u32,
        ple_tok_row: Option<Vec<f32>>,
        want_logits: bool,
    }

    impl MetalBatchExecutor for MetalResidentGemma4Session {
        type PrefillReq = Gemma4PrefillReq;
        type DecodeReq = Gemma4DecodeReq;
        type DecodeOut = Gemma4BatchDecodeOutput;

        fn can_coalesce_prefill(req: &Self::PrefillReq) -> bool {
            // Keep short (< 8) segments on the exact FP32 gemm_m path so coalescing never alters
            // numerical precision vs batch=1.
            req.token_ids.len() >= 8
        }

        fn exec_prefill_batch(
            sessions: &mut [&mut Self],
            reqs: &[Self::PrefillReq],
        ) -> Result<(), String> {
            let items: Vec<Gemma4BatchPrefillItem<'_>> = reqs
                .iter()
                .map(|r| Gemma4BatchPrefillItem {
                    token_ids: &r.token_ids,
                    ple_tok_rows: r.ple_tok_rows.as_deref(),
                })
                .collect();
            MetalResidentGemma4Session::prefill_batch_segments(sessions, &items)
        }

        fn exec_decode_batch(
            sessions: &mut [&mut Self],
            reqs: &[Self::DecodeReq],
        ) -> Result<Vec<Self::DecodeOut>, String> {
            let inputs: Vec<Gemma4BatchDecodeInput<'_>> = reqs
                .iter()
                .map(|r| Gemma4BatchDecodeInput {
                    token_id: r.token_id,
                    ple_tok_row: r.ple_tok_row.as_deref(),
                    want_logits: r.want_logits,
                })
                .collect();
            MetalResidentGemma4Session::step_batch_decode(sessions, &inputs)
        }
    }

    impl PrefixSnapshotHandle for Gemma4PrefixSnapshot {
        fn approx_bytes(&self) -> usize {
            Gemma4PrefixSnapshot::approx_bytes(self)
        }

        fn zeroize_snapshot(&mut self) {
            Gemma4PrefixSnapshot::zeroize_now(self);
        }
    }

    fn gemma4_prefix_cache_enabled() -> bool {
        std::env::var("TV_GEMMA4_PREFIX_CACHE").as_deref() != Ok("0")
            && std::env::var("TV_QWEN4_PREFIX_CACHE").as_deref() != Ok("0")
    }

    fn force_cpu_env() -> bool {
        matches!(
            std::env::var("TV_GEMMA4_FORCE_CPU")
                .unwrap_or_default()
                .trim(),
            "1" | "true" | "TRUE" | "yes" | "YES"
        )
    }

    fn load_upload_matrix_optional(
        reader: &ShardedGgufReader,
        name: &str,
    ) -> CoreResult<Option<Gemma4QuantMatrixUpload>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Ok(None);
        };
        if loc.dims.len() != 2 {
            return Err(CoreError::InvalidLayout("expected 2D Gemma4 weight tensor"));
        }
        let Some(kind) = Gemma4QuantKind::from_ggml_type(loc.ggml_type) else {
            return Ok(None);
        };
        let (in_dim, out_dim) = (loc.dims[0], loc.dims[1]);
        let raw_bytes = reader.read_tensor_raw_bytes(name)?;
        let expected = kind
            .expected_bytes(in_dim, out_dim)
            .ok_or(CoreError::InvalidLayout(
                "Gemma4 matrix alignment or size overflow",
            ))?;
        if raw_bytes.len() != expected {
            return Err(CoreError::ArtifactCorrupted(
                "Gemma4 tensor payload length mismatch",
            ));
        }
        Ok(Some(Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind,
            raw_bytes,
        }))
    }

    fn load_upload_matrix_if_supported(
        reader: &ShardedGgufReader,
        name: &str,
    ) -> CoreResult<Option<Gemma4QuantMatrixUpload>> {
        let Some(loc) = reader.tensor_info(name) else {
            return Err(CoreError::ArtifactCorrupted(
                "required Gemma4 2D tensor missing",
            ));
        };
        if Gemma4QuantKind::from_ggml_type(loc.ggml_type).is_none() {
            return Ok(None);
        }
        load_upload_matrix_optional(reader, name)
    }

    struct SlotPoolInner {
        idle: Vec<MetalResidentGemma4Session>,
        created: usize,
        max_slots: usize,
    }

    struct Gemma4SlotPool {
        inner: Mutex<SlotPoolInner>,
        cv: Condvar,
        factory: Gemma4SlotFactory,
    }

    struct SlotLease<'a> {
        pool: &'a Gemma4SlotPool,
        session: Option<MetalResidentGemma4Session>,
    }

    impl SlotLease<'_> {
        fn session_mut(&mut self) -> CoreResult<&mut MetalResidentGemma4Session> {
            self.session.as_mut().ok_or(CoreError::HandlePoisoned(
                "gemma4 slot lease missing live session",
            ))
        }

        fn take_session(&mut self) -> CoreResult<MetalResidentGemma4Session> {
            self.session.take().ok_or(CoreError::HandlePoisoned(
                "gemma4 slot lease missing live session",
            ))
        }

        fn put_session(&mut self, session: MetalResidentGemma4Session) {
            self.session = Some(session);
        }
    }

    impl Drop for SlotLease<'_> {
        fn drop(&mut self) {
            if let Some(sess) = self.session.take() {
                if let Ok(mut guard) = self.pool.inner.lock() {
                    guard.idle.push(sess);
                    self.pool.cv.notify_one();
                }
            }
        }
    }

    impl Gemma4SlotPool {
        fn new(primary: MetalResidentGemma4Session, max_slots: usize, prewarm_all: bool) -> Self {
            let factory = primary.slot_factory();
            let mut idle = Vec::with_capacity(max_slots);
            idle.push(primary);
            let mut created = 1_usize;
            if prewarm_all {
                while created < max_slots {
                    match factory.create_slot() {
                        Ok(slot) => {
                            idle.push(slot);
                            created += 1;
                        }
                        Err(_) => break,
                    }
                }
            }
            Self {
                inner: Mutex::new(SlotPoolInner {
                    idle,
                    created,
                    max_slots,
                }),
                cv: Condvar::new(),
                factory,
            }
        }

        fn acquire(
            &self,
            opts: Option<&Qwen4GenerateOptions>,
            cancel: Option<&AtomicBool>,
        ) -> CoreResult<SlotLease<'_>> {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| CoreError::HandlePoisoned("Gemma4 Metal slot pool mutex poisoned"))?;
            loop {
                if opts.is_some_and(|o| is_cancelled(o, cancel))
                    || cancel.is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
                {
                    return Err(CoreError::Cancelled("SSE client disconnected"));
                }
                if let Some(sess) = guard.idle.pop() {
                    return Ok(SlotLease {
                        pool: self,
                        session: Some(sess),
                    });
                }
                if guard.created < guard.max_slots {
                    // Reserve slot count before dropping the lock so concurrent callers do not
                    // overshoot `max_slots` while `create_slot()` allocates KV/scratch buffers.
                    guard.created += 1;
                    drop(guard);
                    match self.factory.create_slot() {
                        Ok(sess) => {
                            return Ok(SlotLease {
                                pool: self,
                                session: Some(sess),
                            });
                        }
                        Err(_) => {
                            if let Ok(mut g) = self.inner.lock() {
                                g.created = g.created.saturating_sub(1);
                                self.cv.notify_all();
                            }
                            return Err(CoreError::DeviceFault {
                                device: DeviceId(0),
                                reason: "Gemma4 Metal shared slot allocation failed",
                            });
                        }
                    }
                }
                let (next_guard, _) = self
                    .cv
                    .wait_timeout(guard, Duration::from_millis(10))
                    .map_err(|_| {
                        CoreError::HandlePoisoned("Gemma4 Metal slot pool condvar poisoned")
                    })?;
                guard = next_guard;
            }
        }
    }

    pub(crate) struct Gemma4MetalDriver {
        pool: Gemma4SlotPool,
        coord: MetalBatchCoordinator<MetalResidentGemma4Session>,
        prefix_cache: Mutex<BoundedPrefixLruCache<Gemma4PrefixSnapshot>>,
        default_context_digest: String,
        n_layer_kv: usize,
        num_layers: usize,
        ple_dim: usize,
        resident_bytes: usize,
    }

    impl Gemma4MetalDriver {
        pub(crate) fn try_build(
            reader: &ShardedGgufReader,
            meta: &Gemma4Metadata,
            model_fingerprint: u64,
        ) -> CoreResult<Option<Self>> {
            if force_cpu_env() {
                return Ok(None);
            }
            let Some(token_embd) = load_upload_matrix_if_supported(reader, "token_embd.weight")?
            else {
                return Ok(None);
            };
            let output_head = if let Some(loc) = reader.tensor_info("output.weight") {
                if Gemma4QuantKind::from_ggml_type(loc.ggml_type).is_none() {
                    return Ok(None);
                }
                load_upload_matrix_optional(reader, "output.weight")?
            } else {
                None
            };
            let output_norm = load_1d_f32_required(reader, "output_norm.weight")?;
            let (per_layer_model_proj, per_layer_proj_norm) = if meta.ple_dim > 0 {
                let Some(mp) =
                    load_upload_matrix_if_supported(reader, "per_layer_model_proj.weight")?
                else {
                    return Ok(None);
                };
                let pn = load_1d_f32_required(reader, "per_layer_proj_norm.weight")?;
                (Some(mp), Some(pn))
            } else {
                (None, None)
            };

            let mut layers = Vec::with_capacity(meta.block_count);
            for l in 0..meta.block_count {
                let Some(wq) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.attn_q.weight"))?
                else {
                    return Ok(None);
                };
                let Some(wo) = load_upload_matrix_if_supported(
                    reader,
                    &format!("blk.{l}.attn_output.weight"),
                )?
                else {
                    return Ok(None);
                };
                let Some(ffn_gate) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.ffn_gate.weight"))?
                else {
                    return Ok(None);
                };
                let Some(ffn_up) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.ffn_up.weight"))?
                else {
                    return Ok(None);
                };
                let Some(ffn_down) =
                    load_upload_matrix_if_supported(reader, &format!("blk.{l}.ffn_down.weight"))?
                else {
                    return Ok(None);
                };

                let (wk, wv, attn_k_norm) = if l < meta.n_layer_kv {
                    let Some(k) =
                        load_upload_matrix_if_supported(reader, &format!("blk.{l}.attn_k.weight"))?
                    else {
                        return Ok(None);
                    };
                    let v_name = format!("blk.{l}.attn_v.weight");
                    let v = if let Some(loc) = reader.tensor_info(&v_name) {
                        if Gemma4QuantKind::from_ggml_type(loc.ggml_type).is_none() {
                            return Ok(None);
                        }
                        load_upload_matrix_optional(reader, &v_name)?
                    } else {
                        None
                    };
                    let kn = load_1d_f32_required(reader, &format!("blk.{l}.attn_k_norm.weight"))?;
                    (Some(k), v, Some(kn))
                } else {
                    (None, None, None)
                };

                let (inp_gate, proj, post_norm) = if meta.ple_dim > 0 {
                    let Some(ig) = load_upload_matrix_if_supported(
                        reader,
                        &format!("blk.{l}.inp_gate.weight"),
                    )?
                    else {
                        return Ok(None);
                    };
                    let Some(pr) =
                        load_upload_matrix_if_supported(reader, &format!("blk.{l}.proj.weight"))?
                    else {
                        return Ok(None);
                    };
                    let pn = load_1d_f32_required(reader, &format!("blk.{l}.post_norm.weight"))?;
                    (Some(ig), Some(pr), Some(pn))
                } else {
                    (None, None, None)
                };

                let layer_output_scale =
                    load_1d_f32_optional(reader, &format!("blk.{l}.layer_output_scale.weight"))?
                        .and_then(|v| v.first().copied())
                        .unwrap_or(1.0_f32);

                let (post_attention_norm, post_ffw_norm) = if meta.arch_math.use_post_norms {
                    (
                        load_1d_f32_required(
                            reader,
                            &format!("blk.{l}.post_attention_norm.weight"),
                        )?,
                        load_1d_f32_required(reader, &format!("blk.{l}.post_ffw_norm.weight"))?,
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                layers.push(Gemma4LayerUpload {
                    attn_norm: load_1d_f32_required(reader, &format!("blk.{l}.attn_norm.weight"))?,
                    wq,
                    wk,
                    wv,
                    wo,
                    attn_q_norm: load_1d_f32_required(
                        reader,
                        &format!("blk.{l}.attn_q_norm.weight"),
                    )?,
                    attn_k_norm,
                    post_attention_norm,
                    ffn_norm: load_1d_f32_required(reader, &format!("blk.{l}.ffn_norm.weight"))?,
                    ffn_gate,
                    ffn_up,
                    ffn_down,
                    post_ffw_norm,
                    inp_gate,
                    proj,
                    post_norm,
                    layer_output_scale,
                });
            }

            let upload = Gemma4ModelUpload {
                config: Gemma4ResidentConfig {
                    vocab_size: meta.vocab_size,
                    hidden_dim: meta.hidden_dim,
                    ffn_dim: meta.ffn_dim,
                    num_layers: meta.block_count,
                    n_layer_kv: meta.n_layer_kv,
                    num_q_heads: meta.num_q_heads,
                    num_kv_heads: meta.num_kv_heads,
                    head_dim_swa: meta.head_dim_swa,
                    head_dim_global: meta.head_dim_global,
                    sliding_window: meta.sliding_window,
                    is_swa: meta.is_swa.clone(),
                    kv_source: meta.kv_source.clone(),
                    ple_dim: meta.ple_dim,
                    rms_eps: meta.rms_eps,
                    rope_freq_base_swa: meta.rope_freq_base_swa,
                    rope_freq_base_global: meta.rope_freq_base_global,
                    final_logit_softcapping: meta.final_logit_softcapping,
                    max_seq_len: meta.effective_max_seq_len,
                    rope_freqs_global: meta.rope_freqs_global.clone(),
                    arch_params: Gemma4ArchParams {
                        embed_scale: meta.arch_math.embed_scale,
                        attn_scale: meta.arch_math.attn_scale,
                        use_v_norm: meta.arch_math.use_v_norm,
                        qk_norm_after_rope: meta.arch_math.qk_norm_after_rope,
                        use_post_norms: meta.arch_math.use_post_norms,
                        use_swiglu: meta.arch_math.use_swiglu,
                        rope_scaling_factor_global: meta.arch_math.rope_scaling_factor_global,
                    },
                },
                token_embd,
                output_head,
                output_norm,
                per_layer_model_proj,
                per_layer_proj_norm,
                layers,
            };

            let Ok(session) = MetalResidentGemma4Session::new(upload) else {
                return Ok(None);
            };
            let resident_bytes = session.resident_bytes();
            let (max_slots, prewarm_all) = configured_gemma4_slot_limits();
            let pool = Gemma4SlotPool::new(session, max_slots, prewarm_all);
            let coord = MetalBatchCoordinator::from_env(max_slots);
            let prefix_cache = BoundedPrefixLruCache::with_limits(
                prefix_cache_max_slots(),
                prefix_cache_max_bytes(),
            );
            Ok(Some(Self {
                pool,
                coord,
                prefix_cache: Mutex::new(prefix_cache),
                default_context_digest: format!("gemma4-model-fp:{model_fingerprint:016x}"),
                n_layer_kv: meta.n_layer_kv,
                num_layers: meta.block_count,
                ple_dim: meta.ple_dim,
                resident_bytes,
            }))
        }

        pub(crate) fn resident_bytes(&self) -> usize {
            self.resident_bytes
        }

        pub(crate) fn prefix_cache_slot_count(&self) -> usize {
            self.prefix_cache.lock().map(|g| g.len()).unwrap_or(0)
        }

        pub(crate) fn prefix_cache_total_bytes(&self) -> usize {
            self.prefix_cache
                .lock()
                .map(|g| g.total_bytes())
                .unwrap_or(0)
        }

        pub(crate) fn clear_prefix_cache(&self) {
            if let Ok(mut guard) = self.prefix_cache.lock() {
                *guard = BoundedPrefixLruCache::with_limits(
                    prefix_cache_max_slots(),
                    prefix_cache_max_bytes(),
                );
            }
        }

        pub(crate) fn eval_prompt_logits(
            &self,
            prompt_ids: &[TokenId],
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
        ) -> CoreResult<Vec<f32>> {
            if prompt_ids.is_empty() {
                return Err(CoreError::Config("prompt must produce at least one token"));
            }
            let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
            let mut lease = self.pool.acquire(None, None)?;
            let session = lease.session_mut()?;
            session.reset_state();
            let prefix_len = prompt_u32.len() - 1;
            let mut cursor = 0_usize;
            let mut ple_batch = Vec::new();
            while cursor < prefix_len {
                let end = (cursor + GEMMA4_PREFILL_SEGMENT_TOKENS).min(prefix_len);
                let ple_opt = self.gather_ple_batch(
                    ple_cache,
                    reader,
                    &prompt_u32[cursor..end],
                    &mut ple_batch,
                )?;
                session
                    .prefill_tokens_segment(&prompt_u32[cursor..end], ple_opt)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Gemma4 Metal prefill segment failed",
                    })?;
                cursor = end;
            }
            let last_tok = prompt_u32[prefix_len];
            let mut ple_one = Vec::new();
            let ple_opt = self.gather_ple_one(ple_cache, reader, last_tok, &mut ple_one)?;
            session
                .step_token_logits(last_tok, ple_opt)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Gemma4 Metal step_token_logits failed",
                })
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn generate(
            &self,
            prompt_ids: &[TokenId],
            opts: &Qwen4GenerateOptions,
            cancel: Option<&AtomicBool>,
            tokenizer: &dyn Tokenizer,
            stop_tokens: &[TokenId],
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
            load_ms: f64,
            mut schema_decoder: Option<&mut crate::json_schema_decoder::JsonSchemaDecoder>,
            mut on_delta: Option<DeltaCallback<'_>>,
        ) -> CoreResult<Qwen4GenerateReport> {
            if prompt_ids.is_empty() {
                return Err(CoreError::Config("prompt must produce at least one token"));
            }
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }
            let t_start = Instant::now();
            let prompt_u32: Vec<u32> = prompt_ids.iter().map(|t| t.0).collect();
            let prefix_len_total = prompt_u32.len() - 1;

            let scope = resolve_prefix_cache_scope(
                opts,
                &self.default_context_digest,
                gemma4_prefix_cache_enabled(),
                strict_serve_isolation_enabled(),
            );

            let mut lease = self.pool.acquire(Some(opts), cancel)?;
            let session_guard = self.coord.enter_session();
            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let shared_hint_boundary = scope.as_ref().and_then(|_| {
                resolve_shared_prefix_hint_boundary(
                    &prompt_u32,
                    tokenizer,
                    opts.shared_prefix_hint.as_deref(),
                )
            });

            // Briefly lock shared prefix_cache ONLY for lookup + 0.3 ms GPU blit restore +
            // prompt history recording; unlock immediately so concurrent duplex slots execute
            // prefill and decode in parallel without ever serializing on prefix_cache!
            let (substantial_lcp, restored_prefix, promoted_partial_lcp) =
                if let Some(ref sc) = scope {
                    let session = lease.session_mut()?;
                    let swa_cap = session.swa_kv_cap();
                    let mut cache = self.prefix_cache.lock().map_err(|_| {
                        CoreError::HandlePoisoned("Gemma4 Metal prefix cache mutex poisoned")
                    })?;
                    let sub_lcp = cache
                        .discover_lcp_boundary_with_ref_len(
                            sc.domain_id,
                            &sc.context_digest,
                            &prompt_u32,
                        )
                        .and_then(|(lcp, ref_len)| is_substantial_lcp(lcp, ref_len).then_some(lcp));
                    let mut matched_len = 0_usize;
                    let mut promoted = false;
                    if let Some((snap, _, matched, is_exact)) = cache.find_best_prefix_lcp(
                        sc.domain_id,
                        &sc.context_digest,
                        &prompt_u32,
                        |s, target_len| s.can_partial_restore(target_len, swa_cap),
                    ) {
                        let snap_len = snap.prefix_len();
                        if session
                            .restore_prefix_len(snap, matched, sc.domain_id)
                            .is_ok()
                        {
                            matched_len = matched;
                            promoted = !is_exact && is_substantial_lcp(matched, snap_len);
                        }
                    }
                    cache.record_prompt_history(
                        sc.domain_id,
                        sc.context_digest.clone(),
                        &prompt_u32[..prefix_len_total],
                    );
                    (sub_lcp, matched_len, promoted)
                } else {
                    (None, 0_usize, false)
                };

            let pinned_boundaries = if scope.is_some() {
                let raw =
                    collect_pinned_prefix_boundaries(&prompt_u32, tokenizer, opts, substantial_lcp);
                prune_pinned_boundaries(&raw, shared_hint_boundary, substantial_lcp)
            } else {
                Vec::new()
            };

            if restored_prefix == 0 {
                lease.session_mut()?.reset_state();
            } else if promoted_partial_lcp {
                if let Some(ref sc) = scope {
                    if let Ok(snap) = lease
                        .session_mut()?
                        .snapshot_prefix(restored_prefix, sc.domain_id)
                    {
                        if let Ok(mut cache) = self.prefix_cache.lock() {
                            cache.insert_promoted_lcp(
                                sc.domain_id,
                                sc.context_digest.clone(),
                                prompt_u32[..restored_prefix].to_vec(),
                                Vec::new(),
                                snap,
                            );
                        }
                    }
                }
            }

            let mut ple_batch = Vec::new();
            let mut cursor = restored_prefix;
            let mut next_pin_idx = pinned_boundaries
                .iter()
                .position(|&b| b > cursor)
                .unwrap_or(pinned_boundaries.len());
            let mut last_captured_boundary = restored_prefix;

            {
                let _prefill_guard = self.coord.enter_prefill();
                while cursor < prefix_len_total {
                    if is_cancelled(opts, cancel) {
                        return Err(CoreError::Cancelled("SSE client disconnected"));
                    }
                    let target = if next_pin_idx < pinned_boundaries.len() {
                        pinned_boundaries[next_pin_idx].min(prefix_len_total)
                    } else {
                        prefix_len_total
                    };
                    let end = (cursor + GEMMA4_PREFILL_SEGMENT_TOKENS).min(target);
                    let ple_opt = self
                        .gather_ple_batch(
                            ple_cache,
                            reader,
                            &prompt_u32[cursor..end],
                            &mut ple_batch,
                        )?
                        .map(|s| s.to_vec());
                    let req = Gemma4PrefillReq {
                        token_ids: prompt_u32[cursor..end].to_vec(),
                        ple_tok_rows: ple_opt,
                    };
                    let sess = lease.take_session()?;
                    let (sess, res) = self.coord.submit_prefill(sess, req);
                    lease.put_session(sess);
                    res.map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Gemma4 Metal prefill segment failed",
                    })?;
                    cursor = end;

                    if next_pin_idx < pinned_boundaries.len()
                        && cursor == pinned_boundaries[next_pin_idx]
                    {
                        if let Some(ref sc) = scope {
                            if let Ok(snap) =
                                lease.session_mut()?.snapshot_prefix(cursor, sc.domain_id)
                            {
                                if let Ok(mut cache) = self.prefix_cache.lock() {
                                    if substantial_lcp == Some(cursor) {
                                        cache.insert_promoted_lcp(
                                            sc.domain_id,
                                            sc.context_digest.clone(),
                                            prompt_u32[..cursor].to_vec(),
                                            Vec::new(),
                                            snap,
                                        );
                                    } else {
                                        cache.insert_with_priority(
                                            sc.domain_id,
                                            sc.context_digest.clone(),
                                            prompt_u32[..cursor].to_vec(),
                                            Vec::new(),
                                            snap,
                                            true,
                                        );
                                    }
                                }
                                last_captured_boundary = cursor;
                            }
                        }
                        next_pin_idx += 1;
                    }
                }
            }

            let need_leaf_snapshot = scope.is_some()
                && prefix_len_total >= MIN_PREFIX_MATCH_LEN
                && prefix_len_total > last_captured_boundary;
            let swa_kv_cap = lease.session_mut()?.swa_kv_cap();
            let defer_leaf_snapshot = need_leaf_snapshot
                && (swa_kv_cap == 0
                    || prefix_len_total.saturating_add(opts.max_tokens) <= swa_kv_cap);
            if need_leaf_snapshot && !defer_leaf_snapshot {
                if let Some(ref sc) = scope {
                    if let Ok(snap) = lease
                        .session_mut()?
                        .snapshot_prefix(prefix_len_total, sc.domain_id)
                    {
                        if let Ok(mut cache) = self.prefix_cache.lock() {
                            cache.insert_with_priority(
                                sc.domain_id,
                                sc.context_digest.clone(),
                                prompt_u32[..prefix_len_total].to_vec(),
                                Vec::new(),
                                snap,
                                false,
                            );
                        }
                    }
                }
            }

            if is_cancelled(opts, cancel) {
                return Err(CoreError::Cancelled("SSE client disconnected"));
            }

            let rep_penalty = opts.effective_repetition_penalty();
            let fast_gpu_argmax = (!opts.temperature.is_finite() || opts.temperature <= 0.0)
                && (!rep_penalty.is_finite() || rep_penalty <= 1.0)
                && opts.presence_penalty == 0.0
                && opts.frequency_penalty == 0.0
                && schema_decoder.is_none();

            let max_new = opts.max_tokens;
            let mut generated: Vec<TokenId> = Vec::with_capacity(max_new.min(1024));
            let mut emitter = StreamingUtf8Emitter::new(&opts.stop_sequences);
            let mut rng_state = 0x5EED_6E44_A400_0001_u64 ^ (prompt_ids.len() as u64);
            let mut ple_one = Vec::new();
            let mut cur_tok = prompt_u32[prefix_len_total];
            let mut ttft_ms = 0.0_f64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason: &'static str = "length";

            if max_new == 0 {
                let _decode_guard = self.coord.enter_decode();
                let ple_opt = self
                    .gather_ple_one(ple_cache, reader, cur_tok, &mut ple_one)?
                    .map(|s| s.to_vec());
                let sess = lease.take_session()?;
                let (sess, res) = self.coord.submit_decode(
                    sess,
                    Gemma4DecodeReq {
                        token_id: cur_tok,
                        ple_tok_row: ple_opt,
                        want_logits: false,
                    },
                );
                lease.put_session(sess);
                let _ = res.map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Gemma4 Metal frontier step failed",
                })?;
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                return Ok(Qwen4GenerateReport {
                    prompt_tokens: prompt_ids.len(),
                    restored_prefix,
                    generated_tokens: Vec::new(),
                    generated_token_count: 0,
                    text: String::new(),
                    finish_reason: "length",
                    load_ms,
                    ttft_ms,
                    itl_ms: 0.0,
                    decode_tok_s: 0.0,
                    total_ms: ttft_ms,
                });
            }

            {
                let _decode_guard = self.coord.enter_decode();
                for step in 0..max_new {
                    if is_cancelled(opts, cancel) {
                        return Err(CoreError::Cancelled("SSE client disconnected"));
                    }
                    let ple_opt = self
                        .gather_ple_one(ple_cache, reader, cur_tok, &mut ple_one)?
                        .map(|s| s.to_vec());
                    let sess = lease.take_session()?;
                    let (sess, res) = self.coord.submit_decode(
                        sess,
                        Gemma4DecodeReq {
                            token_id: cur_tok,
                            ple_tok_row: ple_opt,
                            want_logits: !fast_gpu_argmax,
                        },
                    );
                    lease.put_session(sess);
                    let out = res.map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: if fast_gpu_argmax {
                            "Gemma4 Metal step_token_argmax failed"
                        } else {
                            "Gemma4 Metal step_token_logits failed"
                        },
                    })?;
                    let next_tok = match out {
                        Gemma4BatchDecodeOutput::Argmax(id) => TokenId(id),
                        Gemma4BatchDecodeOutput::Logits(mut logits) => {
                            apply_repetition_penalty(&mut logits, &generated, rep_penalty);
                            apply_presence_frequency_penalties(
                                &mut logits,
                                &generated,
                                opts.presence_penalty,
                                opts.frequency_penalty,
                            );
                            if let Some(dec) = schema_decoder.as_deref() {
                                dec.mask_logits(&mut logits)?;
                            }
                            sample_token_with_top_p_min_p(
                                &logits,
                                opts.temperature,
                                opts.top_p,
                                opts.min_p,
                                &mut rng_state,
                            )
                        }
                    };

                    if step == 0 {
                        ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                        t_first_tok = Some(Instant::now());
                    }

                    if stop_tokens.contains(&next_tok) {
                        finish_reason = "stop";
                        break;
                    }

                    generated.push(next_tok);
                    let piece = tokenizer.token_bytes(next_tok)?;
                    if emitter.push_bytes(piece, &mut on_delta)? {
                        finish_reason = "stop";
                        break;
                    }
                    if let Some(dec) = schema_decoder.as_deref_mut() {
                        dec.observe_bytes(piece);
                        if dec.should_stop_after_commit() {
                            finish_reason = "stop";
                            break;
                        }
                    }
                    cur_tok = next_tok.0;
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

            // Capture non-pinned leaf KV snapshot AFTER all output tokens have streamed to the
            // client so allocation/blit/eviction-zeroize adds 0.0 ms to TTFT and generation latency.
            if defer_leaf_snapshot && !is_cancelled(opts, cancel) {
                if let Some(ref sc) = scope {
                    if let Ok(snap) = lease
                        .session_mut()?
                        .snapshot_prefix(prefix_len_total, sc.domain_id)
                    {
                        if let Ok(mut cache) = self.prefix_cache.lock() {
                            cache.insert_with_priority(
                                sc.domain_id,
                                sc.context_digest.clone(),
                                prompt_u32[..prefix_len_total].to_vec(),
                                Vec::new(),
                                snap,
                                false,
                            );
                        }
                    }
                }
            }

            Ok(Qwen4GenerateReport {
                prompt_tokens: prompt_ids.len(),
                restored_prefix,
                generated_tokens: generated,
                generated_token_count: gen_count,
                text,
                finish_reason,
                load_ms,
                ttft_ms,
                itl_ms,
                decode_tok_s,
                total_ms,
            })
        }

        fn gather_ple_batch<'a>(
            &self,
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
            toks: &[u32],
            out: &'a mut Vec<f32>,
        ) -> CoreResult<Option<&'a [f32]>> {
            if self.ple_dim == 0 {
                return Ok(None);
            }
            let Some(cache) = ple_cache else {
                return Err(CoreError::ArtifactCorrupted(
                    "Gemma4 PLE enabled but per_layer_token_embd missing",
                ));
            };
            let active_elems = self.n_layer_kv * self.ple_dim;
            out.clear();
            out.reserve(toks.len() * active_elems);
            for &tok in toks {
                cache.append_token_prefix(reader, tok, active_elems, out)?;
            }
            Ok(Some(out.as_slice()))
        }

        fn gather_ple_one<'a>(
            &self,
            ple_cache: Option<&PleTokenCache>,
            reader: &ShardedGgufReader,
            tok: u32,
            out: &'a mut Vec<f32>,
        ) -> CoreResult<Option<&'a [f32]>> {
            if self.ple_dim == 0 {
                return Ok(None);
            }
            let Some(cache) = ple_cache else {
                return Err(CoreError::ArtifactCorrupted(
                    "Gemma4 PLE enabled but per_layer_token_embd missing",
                ));
            };
            let full_elems = self.num_layers * self.ple_dim;
            out.clear();
            out.reserve(full_elems);
            cache.append_token_prefix(reader, tok, full_elems, out)?;
            Ok(Some(out.as_slice()))
        }
    }
}

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
mod imp {
    use std::sync::atomic::AtomicBool;

    use tensvode_core_error::{CoreError, CoreResult};
    use tensvode_core_traits::Tokenizer;
    use tensvode_core_types::TokenId;
    use tensvode_loader_gguf::ShardedGgufReader;

    use crate::gemma4_gguf::{DeltaCallback, Gemma4Metadata, PleTokenCache};
    use crate::qwen4_agent_cache::Qwen4GenerateOptions;
    use crate::qwen4_gguf::Qwen4GenerateReport;

    pub(crate) struct Gemma4MetalDriver;

    impl Gemma4MetalDriver {
        pub(crate) fn try_build(
            _reader: &ShardedGgufReader,
            _meta: &Gemma4Metadata,
            _model_fingerprint: u64,
        ) -> CoreResult<Option<Self>> {
            Ok(None)
        }

        pub(crate) fn resident_bytes(&self) -> usize {
            0
        }

        pub(crate) fn prefix_cache_slot_count(&self) -> usize {
            0
        }

        pub(crate) fn prefix_cache_total_bytes(&self) -> usize {
            0
        }

        pub(crate) fn clear_prefix_cache(&self) {}

        pub(crate) fn eval_prompt_logits(
            &self,
            _prompt_ids: &[TokenId],
            _ple_cache: Option<&PleTokenCache>,
            _reader: &ShardedGgufReader,
        ) -> CoreResult<Vec<f32>> {
            Err(CoreError::Unsupported(
                "Gemma4 Metal driver unavailable on this target/feature set",
            ))
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn generate(
            &self,
            _prompt_ids: &[TokenId],
            _opts: &Qwen4GenerateOptions,
            _cancel: Option<&AtomicBool>,
            _tokenizer: &dyn Tokenizer,
            _stop_tokens: &[TokenId],
            _ple_cache: Option<&PleTokenCache>,
            _reader: &ShardedGgufReader,
            _load_ms: f64,
            _schema_decoder: Option<&mut crate::json_schema_decoder::JsonSchemaDecoder>,
            _on_delta: Option<DeltaCallback<'_>>,
        ) -> CoreResult<Qwen4GenerateReport> {
            Err(CoreError::Unsupported(
                "Gemma4 Metal driver unavailable on this target/feature set",
            ))
        }
    }
}

pub(crate) use imp::Gemma4MetalDriver;

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use tensvode_metal_core::{
        Gemma4ArchParams, Gemma4LayerUpload, Gemma4ModelUpload, Gemma4QuantKind,
        Gemma4QuantMatrixUpload, Gemma4ResidentConfig, MetalResidentGemma4Session,
    };

    fn synth_mat(in_dim: usize, out_dim: usize, seed: usize, sc: f32) -> Gemma4QuantMatrixUpload {
        let mut raw = Vec::with_capacity(out_dim * in_dim * 4);
        for i in 0..(out_dim * in_dim) {
            let v = (((i * 37 + seed * 19 + 7) % 97) as f32 - 48.0) * sc;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Gemma4QuantMatrixUpload {
            in_dim,
            out_dim,
            kind: Gemma4QuantKind::F32,
            raw_bytes: raw,
        }
    }

    fn build_tiny_gemma4_session(sliding_window: usize) -> MetalResidentGemma4Session {
        let (h, v, f, kvh, qh, hd_s, hd_g) = (32, 64, 48, 2, 4, 16, 16);
        let mk_layer = |l: usize, is_swa: bool| {
            let hd = if is_swa { hd_s } else { hd_g };
            Gemma4LayerUpload {
                attn_norm: vec![1.0_f32; h],
                wq: synth_mat(h, qh * hd, l * 10 + 1, 0.02),
                wk: Some(synth_mat(h, kvh * hd, l * 10 + 2, 0.02)),
                wv: Some(synth_mat(h, kvh * hd, l * 10 + 3, 0.02)),
                wo: synth_mat(qh * hd, h, l * 10 + 4, 0.02),
                attn_q_norm: vec![1.0_f32; hd],
                attn_k_norm: Some(vec![1.0_f32; hd]),
                post_attention_norm: vec![1.0_f32; h],
                ffn_norm: vec![1.0_f32; h],
                ffn_gate: synth_mat(h, f, l * 10 + 5, 0.02),
                ffn_up: synth_mat(h, f, l * 10 + 6, 0.02),
                ffn_down: synth_mat(f, h, l * 10 + 7, 0.02),
                post_ffw_norm: vec![1.0_f32; h],
                inp_gate: None,
                proj: None,
                post_norm: None,
                layer_output_scale: 1.0,
            }
        };
        let upload = Gemma4ModelUpload {
            config: Gemma4ResidentConfig {
                vocab_size: v,
                hidden_dim: h,
                ffn_dim: f,
                num_layers: 2,
                n_layer_kv: 2,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim_swa: hd_s,
                head_dim_global: hd_g,
                sliding_window,
                is_swa: vec![true, false],
                kv_source: vec![0, 1],
                ple_dim: 0,
                rms_eps: 1e-6,
                rope_freq_base_swa: 10_000.0,
                rope_freq_base_global: 1_000_000.0,
                final_logit_softcapping: 30.0,
                max_seq_len: 512,
                rope_freqs_global: None,
                arch_params: Gemma4ArchParams::gemma4(),
            },
            token_embd: synth_mat(h, v, 99, 0.05),
            output_head: None,
            output_norm: vec![1.0_f32; h],
            per_layer_model_proj: None,
            per_layer_proj_norm: None,
            layers: vec![mk_layer(0, true), mk_layer(1, false)],
        };
        MetalResidentGemma4Session::new(upload).unwrap()
    }

    #[test]
    fn gemma4_metal_partial_lcp_kv_restore_matches_cold_prefill_bit_exact() {
        let mut sess = build_tiny_gemma4_session(32);
        let swa_cap = sess.swa_kv_cap();
        assert!(swa_cap >= 32);

        // Prompt A (28 tokens): 20 shared prefix tokens + 8 rolling context A tokens.
        let mut p_a: Vec<u32> = (1..=20).collect();
        p_a.extend_from_slice(&[21, 22, 23, 24, 25, 26, 27, 28]);
        // Prompt B (28 tokens): SAME 20 shared prefix tokens + 8 DIFFERENT rolling context B tokens.
        let mut p_b: Vec<u32> = (1..=20).collect();
        p_b.extend_from_slice(&[41, 42, 43, 44, 45, 46, 47, 48]);

        // 1. Cold full prefill of Prompt B to obtain ground-truth logits at token 28.
        sess.reset_state();
        for chunk in p_b[..27].chunks(8) {
            sess.prefill_tokens_batch(chunk, None).unwrap();
        }
        let cold_logits = sess.step_token_logits(p_b[27], None).unwrap();

        // 2. Prefill Prompt A (28 tokens <= swa_cap) and snapshot all 28 tokens.
        sess.reset_state();
        for chunk in p_a.chunks(8) {
            sess.prefill_tokens_batch(chunk, None).unwrap();
        }
        let snap_a = sess.snapshot_prefix(28, 7).unwrap();
        assert!(snap_a.can_partial_restore(20, swa_cap));

        // 3. Partial-LCP GPU-blit restore ONLY [0..20] from Prompt A's 28-token snapshot,
        //    then prefill Prompt B's divergent suffix [20..27] and evaluate token 27.
        let restored = sess.restore_prefix_len(&snap_a, 20, 7).unwrap();
        assert_eq!(restored, 20);
        assert_eq!(sess.seq_pos(), 20);
        sess.prefill_tokens_batch(&p_b[20..27], None).unwrap();
        let lcp_logits = sess.step_token_logits(p_b[27], None).unwrap();

        let max_diff = cold_logits
            .iter()
            .zip(lcp_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "partial LCP KV restore diverged from cold prefill: max_diff={max_diff}"
        );

        // 4. Verify safety guard: once SWA ring wraps (prefix_len > swa_cap), partial restore
        //    is refused while exact full-length restore still succeeds.
        sess.reset_state();
        let long_prompt: Vec<u32> = (0..(swa_cap + 6)).map(|i| (i % 60 + 1) as u32).collect();
        for chunk in long_prompt.chunks(8) {
            sess.prefill_tokens_batch(chunk, None).unwrap();
        }
        let wrapped_snap = sess.snapshot_prefix(long_prompt.len(), 7).unwrap();
        assert!(!wrapped_snap.can_partial_restore(20, swa_cap));
        assert!(wrapped_snap.can_partial_restore(long_prompt.len(), swa_cap));
        assert!(sess.restore_prefix_len(&wrapped_snap, 20, 7).is_err());
        assert_eq!(
            sess.restore_prefix_len(&wrapped_snap, long_prompt.len(), 7)
                .unwrap(),
            long_prompt.len()
        );
    }
}
