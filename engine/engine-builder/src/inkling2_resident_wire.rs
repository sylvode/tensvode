//! Zero-duplicate-RAM upload & execution bridge connecting `ShardedGgufReader` to
//! `MetalResidentInkling2Session` and optional sibling `MetalInkling2DsparkDrafter`
//! on Apple Silicon Metal.

#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    not(feature = "cuda")
))]
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_core_types::DeviceId;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    not(feature = "cuda")
))]
use tensvode_loader_gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_NVFP4, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GgufValue,
    Inkling2LoopMetadata, ShardedGgufReader, decode_ggml_bytes_to_f32, ggml_tensor_byte_len,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_metal_core::{
    DsparkConfig, DsparkLayerUpload, DsparkModelUpload, Ink2MoeQuantKind, Inkling2HeaderUpload,
    Inkling2LayerUpload, Inkling2LoopLayerUpload, Inkling2PrefixCheckpoint, Inkling2ResidentConfig,
    MetalInkling2DsparkDrafter, MetalResidentInkling2Session,
};

/// Result of one lossless speculative verification step (`1..=8` exact tokens).
#[derive(Clone, Debug)]
pub(crate) struct Inkling2SpecStepResult {
    /// Emitted verified tokens (guaranteed 100% greedy-exact, excludes `eos_token_id`).
    pub(crate) emitted: Vec<u32>,
    /// True if `eos_token_id` was encountered (KV + DSpark already advanced past EOS).
    pub(crate) hit_eos: bool,
    /// Next anchor token to evaluate if `!hit_eos` and budget remains.
    pub(crate) next_anchor: u32,
}

/// Adaptive speculative decoding anti-degradation guard.
///
/// Tracks measured single-token AR latency against live speculative ms/token and disables
/// drafting for the remainder of the session when speculation becomes slower than pure AR
/// on the current prompt/device (preventing negative speedups on low-acceptance prompts).
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct AdaptiveSpecGuard {
    force_enabled: bool,
    disabled: bool,
    ar_baseline_ms: Option<f64>,
    warmup_seen: usize,
    window_steps: usize,
    window_ms: f64,
    window_tokens: usize,
}

#[allow(dead_code)]
impl AdaptiveSpecGuard {
    const MIN_EVAL_STEPS: usize = 4;
    const DEGRADATION_RATIO: f64 = 1.03;
    const FALLBACK_MIN_AVG_TOK: f64 = 1.35;

    pub(crate) fn new(force_enabled: bool) -> Self {
        Self {
            force_enabled,
            disabled: false,
            ar_baseline_ms: None,
            warmup_seen: 0,
            window_steps: 0,
            window_ms: 0.0,
            window_tokens: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.disabled = false;
        self.warmup_seen = 0;
        self.window_steps = 0;
        self.window_ms = 0.0;
        self.window_tokens = 0;
    }

    #[must_use]
    pub(crate) fn is_disabled(&self) -> bool {
        !self.force_enabled && self.disabled
    }

    /// Calibrates single-token AR baseline from a single-token verify step (`M=1` verify runs
    /// slightly slower than pure AR due to tap capture, so we apply a 0.92 factor).
    pub(crate) fn record_m1_verify_ms(&mut self, verify_m1_ms: f64) {
        if verify_m1_ms > 0.0 && verify_m1_ms.is_finite() {
            let est_ar = verify_m1_ms * 0.92;
            self.ar_baseline_ms = Some(match self.ar_baseline_ms {
                Some(prev) => prev * 0.7 + est_ar * 0.3,
                None => est_ar,
            });
        }
    }

    /// Records one completed speculative step and returns `true` if adaptive fallback just triggered.
    pub(crate) fn record_spec_step(&mut self, step_ms: f64, emitted_tokens: usize) -> bool {
        if self.force_enabled || self.disabled {
            return false;
        }
        // Ignore the very first speculative step to avoid cold-cache jitter.
        if self.warmup_seen == 0 {
            self.warmup_seen = 1;
            return false;
        }
        self.window_steps += 1;
        if step_ms > 0.0 && step_ms.is_finite() {
            self.window_ms += step_ms;
        }
        self.window_tokens += emitted_tokens.max(1);
        if self.window_steps < Self::MIN_EVAL_STEPS {
            return false;
        }
        let spec_ms_per_tok = self.window_ms / (self.window_tokens.max(1) as f64);
        let should_disable = if let Some(ar_ms) = self.ar_baseline_ms {
            spec_ms_per_tok > ar_ms * Self::DEGRADATION_RATIO
        } else {
            let avg_tok = (self.window_tokens as f64) / (self.window_steps as f64);
            avg_tok < Self::FALLBACK_MIN_AVG_TOK
        };
        if should_disable {
            self.disabled = true;
            return true;
        }
        false
    }

    #[must_use]
    pub(crate) fn last_spec_ms_per_tok(&self) -> f64 {
        if self.window_tokens == 0 {
            0.0
        } else {
            self.window_ms / (self.window_tokens as f64)
        }
    }

    #[must_use]
    pub(crate) fn ar_baseline_ms(&self) -> Option<f64> {
        self.ar_baseline_ms
    }
}

/// Request-scoped exclusive session gate with monotonic epoch tracking (`TV-01`).
///
/// Separate from the internal device state mutex so a request holds exclusive ownership
/// from `reset_state` through `prefill`, `step_first_token`, decode, and EOS/cleanup
/// without re-entrant locking. Each acquisition advances `epoch` so delayed completions
/// from cancelled or retired requests can never mutate a reused session.
#[derive(Debug)]
pub(crate) struct SessionLeaseGate {
    gate: Mutex<()>,
    epoch: AtomicU64,
}

impl SessionLeaseGate {
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn new() -> Self {
        Self {
            gate: Mutex::new(()),
            epoch: AtomicU64::new(0),
        }
    }

    pub(crate) fn acquire(&self) -> CoreResult<SessionLeaseGuard<'_>> {
        let guard = self.gate.lock().map_err(|_| {
            CoreError::HandlePoisoned("Inkling2 request session lease mutex poisoned")
        })?;
        let epoch = self.epoch.fetch_add(1, Ordering::AcqRel) + 1;
        Ok(SessionLeaseGuard {
            _guard: guard,
            epoch,
        })
    }

    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn current_epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn accepts_epoch(&self, candidate_epoch: u64) -> bool {
        candidate_epoch != 0 && candidate_epoch == self.current_epoch()
    }
}

/// Exclusive request-scoped lease guard over a single resident Inkling2 Metal session.
pub(crate) struct SessionLeaseGuard<'a> {
    _guard: MutexGuard<'a, ()>,
    epoch: u64,
}

impl SessionLeaseGuard<'_> {
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn epoch(&self) -> u64 {
        self.epoch
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
struct PrefixCheckpointSlot {
    ckpt: Option<Inkling2PrefixCheckpoint>,
    tokens: Vec<u32>,
    has_dspark: bool,
    pinned_anchor: bool,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
struct ResidentInkling2Inner {
    session: MetalResidentInkling2Session,
    drafter: Option<MetalInkling2DsparkDrafter>,
    draft_k: usize,
    profile: bool,
    spec_steps: usize,
    spec_accepted_total: usize,
    adaptive_guard: AdaptiveSpecGuard,
    cached_tokens: Vec<u32>,
    last_first_token: Option<u32>,
    prefix_slots: Vec<PrefixCheckpointSlot>,
    max_prefix_slots: usize,
    max_seq_len: usize,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct ResidentInkling2Driver {
    session_gate: SessionLeaseGate,
    inner: Mutex<ResidentInkling2Inner>,
    has_dspark: bool,
}

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "cuda"
))]
pub(crate) use crate::inkling2_cuda_wire::CudaResidentInkling2Driver as ResidentInkling2Driver;

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    not(feature = "cuda")
))]
pub(crate) struct ResidentInkling2Driver {
    session_gate: SessionLeaseGate,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
impl ResidentInkling2Driver {
    pub(crate) fn try_open(
        model_path: &Path,
        reader: &ShardedGgufReader,
        meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        if std::env::var("TV_INKLING2_CPU").ok().as_deref() == Some("1") {
            return Ok(None);
        }
        let emb_loc = reader
            .tensor_info("token_embd.weight")
            .ok_or(CoreError::ArtifactCorrupted("missing token_embd.weight"))?;
        let out_loc = reader
            .tensor_info("output.weight")
            .ok_or(CoreError::ArtifactCorrupted("missing output.weight"))?;
        if emb_loc.ggml_type != GGML_TYPE_Q8_0 || out_loc.ggml_type != GGML_TYPE_Q8_0 {
            return Ok(None);
        }

        let max_seq_len = std::env::var("TV_INKLING2_MAX_SEQ_LEN")
            .ok()
            .or_else(|| std::env::var("TV_MAX_SEQ_LEN").ok())
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 256)
            .unwrap_or(1_048_576);

        let token_embd_q8 = reader.read_tensor_raw_bytes("token_embd.weight")?;
        let token_embd_norm = read_f32_vec(reader, "token_embd_norm.weight")?;

        let mut output_weight_q8 = reader.read_tensor_raw_bytes("output.weight")?;
        let out_row_bytes = ggml_tensor_byte_len(GGML_TYPE_Q8_0, meta.embedding_length)?;
        let keep_vocab = meta.vocab_size_unpadded.min(out_loc.dims[1]);
        output_weight_q8.truncate(out_row_bytes * keep_vocab);

        let output_norm = read_f32_vec(reader, "output_norm.weight")?;
        let output_res_query = read_f32_vec(reader, "output_res_query.weight")?;

        // Validate every layer's expert quantization format up front before allocating Metal memory.
        for i in 0..meta.block_count {
            let gu_loc = reader
                .tensor_info(&format!("blk.{i}.ffn_gate_up_exps.weight"))
                .ok_or(CoreError::ArtifactCorrupted("missing ffn_gate_up_exps"))?;
            if !matches!(gu_loc.ggml_type, GGML_TYPE_NVFP4 | GGML_TYPE_Q5_K) {
                return Ok(None);
            }
            let dn_loc = reader
                .tensor_info(&format!("blk.{i}.ffn_down_exps.weight"))
                .ok_or(CoreError::ArtifactCorrupted("missing ffn_down_exps"))?;
            if !matches!(dn_loc.ggml_type, GGML_TYPE_NVFP4 | GGML_TYPE_Q8_0) {
                return Ok(None);
            }
        }

        let mut loop_layers = Vec::with_capacity(meta.loop_end - meta.loop_start);
        for ip in meta.loop_start..meta.loop_end {
            let msg_query = read_f32_vec(reader, &format!("blk.{ip}.loop_msg_query.weight"))?;
            let names = ["q", "k", "v", "ffn"];
            let mut cd = Vec::with_capacity(4);
            let mut cg = Vec::with_capacity(4);
            let mut cf = Vec::with_capacity(4);
            for cn in names {
                cd.push(read_f32_vec(
                    reader,
                    &format!("blk.{ip}.loop_{cn}_ctrl_down.weight"),
                )?);
                cg.push(read_f32_vec(
                    reader,
                    &format!("blk.{ip}.loop_{cn}_ctrl_gain.weight"),
                )?);
                cf.push(read_f32_vec(
                    reader,
                    &format!("blk.{ip}.loop_{cn}_ctrl_forget.weight"),
                )?);
            }
            let ctrl_down: [Vec<f32>; 4] = cd
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 ctrl_down"))?;
            let ctrl_gain: [Vec<f32>; 4] = cg
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 ctrl_gain"))?;
            let ctrl_forget: [Vec<f32>; 4] = cf
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 ctrl_forget"))?;
            loop_layers.push(Inkling2LoopLayerUpload {
                msg_query,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }

        let config = Inkling2ResidentConfig {
            block_count: meta.block_count,
            loop_start: meta.loop_start,
            loop_end: meta.loop_end,
            loop_count: meta.loop_count,
            loop_gate_rank: meta.loop_gate_rank,
            attn_res_block_size: meta.attn_res_block_size,
            n_embd: meta.embedding_length,
            n_ff_exp: meta.expert_feed_forward_length,
            n_expert: meta.expert_count,
            n_expert_used: meta.expert_used_count,
            n_head: meta.head_count.first().copied().unwrap_or(24),
            n_head_kv: meta.head_count_kv.first().copied().unwrap_or(8),
            head_dim: meta.key_length,
            d_rel: meta.relative_length,
            rel_extent: meta.relative_extent,
            sliding_window: meta.sliding_window,
            shortconv_l_cache: meta.shortconv_l_cache,
            vocab_size_unpadded: keep_vocab,
            max_seq_len,
            rms_norm_eps: meta.rms_norm_eps,
            qk_clip: meta.qk_clip,
            rel_clip: meta.relative_clip,
            log_scale_floor: meta.log_scale_floor,
            log_scale_alpha: meta.log_scale_alpha,
            expert_weights_scale: meta.expert_weights_scale,
            situ_beta: meta.situ_beta,
            situ_linear_beta: meta.situ_linear_beta,
            final_logit_softcapping: meta.final_logit_softcapping,
        };

        let header = Inkling2HeaderUpload {
            config,
            token_embd_q8,
            token_embd_norm,
            output_weight_q8,
            output_norm,
            output_res_query,
            loop_layers,
        };
        let mut session = MetalResidentInkling2Session::new_streaming(header, |i| {
            let is_swa = meta.sliding_window_pattern.get(i).copied().unwrap_or(true);
            let gu_name = format!("blk.{i}.ffn_gate_up_exps.weight");
            let gu_loc = reader
                .tensor_info(&gu_name)
                .ok_or_else(|| "missing ffn_gate_up_exps".to_string())?;
            let gu_kind = match gu_loc.ggml_type {
                GGML_TYPE_NVFP4 => Ink2MoeQuantKind::Nvfp4,
                GGML_TYPE_Q5_K => Ink2MoeQuantKind::Q5K,
                _ => return Err("unsupported gate_up quant".to_string()),
            };
            let dn_name = format!("blk.{i}.ffn_down_exps.weight");
            let dn_loc = reader
                .tensor_info(&dn_name)
                .ok_or_else(|| "missing ffn_down_exps".to_string())?;
            let dn_kind = match dn_loc.ggml_type {
                GGML_TYPE_NVFP4 => Ink2MoeQuantKind::Nvfp4,
                GGML_TYPE_Q8_0 => Ink2MoeQuantKind::Q80,
                _ => return Err("unsupported down quant".to_string()),
            };
            let ffn_gate_up_scales =
                try_read_f32_vec(reader, &format!("blk.{i}.ffn_gate_up_exps.scale"))
                    .map_err(|e| format!("{e}"))?
                    .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
            let ffn_down_scales = try_read_f32_vec(reader, &format!("blk.{i}.ffn_down_exps.scale"))
                .map_err(|e| format!("{e}"))?
                .unwrap_or_else(|| vec![1.0_f32; meta.expert_count]);
            Ok(Inkling2LayerUpload {
                is_swa,
                attn_res_query: if i > 0 {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_res_query.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_norm_swa: if is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_q_inp_norm: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_q_inp_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_k_inp_norm: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_k_inp_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_v_inp_norm: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_v_inp_norm.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_k_conv_proj: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_k_conv_proj.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                attn_v_conv_proj: if !is_swa {
                    Some(
                        read_f32_vec(reader, &format!("blk.{i}.attn_v_conv_proj.weight"))
                            .map_err(|e| format!("{e}"))?,
                    )
                } else {
                    None
                },
                wq_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))
                    .map_err(|e| format!("{e}"))?,
                wk_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))
                    .map_err(|e| format!("{e}"))?,
                wv_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))
                    .map_err(|e| format!("{e}"))?,
                wo_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))
                    .map_err(|e| format!("{e}"))?,
                wqkv_gate_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_gate.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_rel_q8: reader
                    .read_tensor_raw_bytes(&format!("blk.{i}.attn_rel.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_sink_proj: read_f32_vec(reader, &format!("blk.{i}.attn_sink_proj.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_q_clip: read_f32_vec(reader, &format!("blk.{i}.attn_q_clip.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_rel_clip: read_f32_vec(reader, &format!("blk.{i}.attn_rel_clip.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_rel_bias: read_f32_vec(reader, &format!("blk.{i}.attn_rel_bias.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_k_conv: read_f32_vec(reader, &format!("blk.{i}.attn_k_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_v_conv: read_f32_vec(reader, &format!("blk.{i}.attn_v_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
                attn_post_conv: read_f32_vec(reader, &format!("blk.{i}.attn_post_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
                ffn_res_query: read_f32_vec(reader, &format!("blk.{i}.ffn_res_query.weight"))
                    .map_err(|e| format!("{e}"))?,
                ffn_norm: read_f32_vec(reader, &format!("blk.{i}.ffn_norm.weight"))
                    .map_err(|e| format!("{e}"))?,
                ffn_gate_inp: read_f32_vec(reader, &format!("blk.{i}.ffn_gate_inp.weight"))
                    .map_err(|e| format!("{e}"))?,
                exp_probs_b: try_read_f32_vec(reader, &format!("blk.{i}.exp_probs_b.bias"))
                    .map_err(|e| format!("{e}"))?,
                ffn_gate_up_kind: gu_kind,
                ffn_gate_up_bytes: reader
                    .read_tensor_raw_bytes(&gu_name)
                    .map_err(|e| format!("{e}"))?,
                ffn_gate_up_scales,
                ffn_down_kind: dn_kind,
                ffn_down_bytes: reader
                    .read_tensor_raw_bytes(&dn_name)
                    .map_err(|e| format!("{e}"))?,
                ffn_down_scales,
                ffn_post_conv: read_f32_vec(reader, &format!("blk.{i}.ffn_post_conv.weight"))
                    .map_err(|e| format!("{e}"))?,
            })
        })
        .map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MetalResidentInkling2Session init failed",
        })?;

        let drafter = try_load_dspark_drafter(model_path, &session, keep_vocab, max_seq_len)?;
        let has_dspark = drafter.is_some();
        let max_k = drafter
            .as_ref()
            .map(MetalInkling2DsparkDrafter::max_draft_tokens)
            .unwrap_or(0);
        // Measured Apple Silicon M5 Max sweet spot for 128-expert Top-8 MoE verification is K=3 (M=4);
        // users can override up to max_k (7) via `TV_INKLING2_DRAFT_K`.
        let default_k = max_k.min(3);
        let draft_k = std::env::var("TV_INKLING2_DRAFT_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&k| k >= 1 && k <= max_k)
            .unwrap_or(default_k);
        let profile = std::env::var("TV_INKLING2_PROFILE")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);
        let force_draft = std::env::var("TV_INKLING2_DRAFT_FORCE")
            .map(|v| v != "0" && !v.is_empty())
            .unwrap_or(false);

        // Pre-warm tiled prefill MSL pipelines at model open to eliminate first-request JIT stall.
        let _ = session.warmup_prefill_state();
        let gpu_prof = crate::hw_autotune::detect_apple_gpu_profile();

        Ok(Some(Self {
            session_gate: SessionLeaseGate::new(),
            inner: Mutex::new(ResidentInkling2Inner {
                session,
                drafter,
                draft_k,
                profile,
                spec_steps: 0,
                spec_accepted_total: 0,
                adaptive_guard: AdaptiveSpecGuard::new(force_draft),
                cached_tokens: Vec::new(),
                last_first_token: None,
                prefix_slots: Vec::with_capacity(gpu_prof.recommended_prefix_slots),
                max_prefix_slots: gpu_prof.recommended_prefix_slots,
                max_seq_len,
            }),
            has_dspark,
        }))
    }

    pub(crate) fn acquire_session_lease(&self) -> CoreResult<SessionLeaseGuard<'_>> {
        self.session_gate.acquire()
    }

    #[must_use]
    pub(crate) fn has_dspark(&self) -> bool {
        self.has_dspark
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.session.reset_state();
        if let Some(ref mut d) = guard.drafter {
            d.reset_state();
        }
        guard.spec_steps = 0;
        guard.spec_accepted_total = 0;
        guard.adaptive_guard.reset();
        guard.cached_tokens.clear();
        guard.last_first_token = None;
        for slot in &mut guard.prefix_slots {
            slot.tokens.clear();
            slot.has_dspark = false;
        }
        Ok(())
    }

    fn save_checkpoint_slot_locked(
        guard: &mut ResidentInkling2Inner,
        prefix_tokens: &[u32],
        pinned_anchor: bool,
    ) {
        let pos = prefix_tokens.len();
        if pos < 32 {
            return;
        }
        let has_dspark = guard.drafter.is_some();
        let dspark_synced = guard
            .drafter
            .as_ref()
            .map(|d| d.ctx_len() == guard.session.seq_pos())
            .unwrap_or(true);
        if guard.session.seq_pos() != pos || guard.cached_tokens.len() != pos || !dspark_synced {
            return;
        }
        if guard.prefix_slots.iter().any(|s| {
            s.tokens.len() == pos
                && s.has_dspark == has_dspark
                && s.ckpt.as_ref().map(|c| c.pos()) == Some(pos)
                && s.tokens.as_slice() == prefix_tokens
        }) {
            return;
        }
        // Choose target slot: reuse matching kind or empty slot, else grow up to `max_prefix_slots`.
        let slot_idx = if let Some(i) = guard.prefix_slots.iter().position(|s| s.tokens.is_empty())
        {
            i
        } else if !pinned_anchor {
            if let Some(i) = guard.prefix_slots.iter().position(|s| !s.pinned_anchor) {
                i
            } else if guard.prefix_slots.len() < guard.max_prefix_slots {
                guard.prefix_slots.push(PrefixCheckpointSlot {
                    ckpt: None,
                    tokens: Vec::new(),
                    has_dspark: false,
                    pinned_anchor: false,
                });
                guard.prefix_slots.len() - 1
            } else {
                guard.prefix_slots.len() - 1
            }
        } else if guard.prefix_slots.len() < guard.max_prefix_slots {
            guard.prefix_slots.push(PrefixCheckpointSlot {
                ckpt: None,
                tokens: Vec::new(),
                has_dspark: false,
                pinned_anchor: true,
            });
            guard.prefix_slots.len() - 1
        } else {
            // Replace the shortest anchor slot so longer system/tools anchors stay pinned.
            guard
                .prefix_slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.pinned_anchor)
                .min_by_key(|(_, s)| s.tokens.len())
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let t_sv = Instant::now();
        let ResidentInkling2Inner {
            session,
            drafter,
            prefix_slots,
            profile,
            ..
        } = guard;
        let slot = &mut prefix_slots[slot_idx];
        if session
            .save_prefix_checkpoint(&mut slot.ckpt, drafter.as_ref())
            .is_ok()
        {
            slot.tokens.clear();
            slot.tokens.extend_from_slice(prefix_tokens);
            slot.has_dspark = has_dspark;
            slot.pinned_anchor = pinned_anchor;
            if *profile {
                eprintln!(
                    "[ink2-lcp] saved {} checkpoint slot={slot_idx} pos={pos} in {:.2}ms",
                    if pinned_anchor { "anchor" } else { "turn" },
                    t_sv.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
    }

    /// Reuses resident GPU KV + DSpark state whenever `prompt_u32` matches or strictly extends
    /// the exact token prefix already materialized on GPU, or rolls back bit-for-bit to the
    /// longest matching GPU checkpoint (pinned `<tools>`/system anchors or latest turn).
    /// Prefills only the delta via tiled Metal kernels and refreshes anchors + latest checkpoint.
    /// Returns `(restored_prefix, cached_first_token)`.
    pub(crate) fn prepare_prefill_with_prefix_cache(
        &self,
        prompt_u32: &[u32],
        anchor_positions: &[usize],
    ) -> CoreResult<(usize, Option<u32>)> {
        let prefill_end = prompt_u32.len().saturating_sub(1);
        let (restored, start_idx, exact_first_tok) = {
            let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 resident Metal mutex poisoned",
            })?;
            let cached_len = guard.cached_tokens.len();
            let exact_retry = cached_len > 0
                && cached_len == prompt_u32.len()
                && cached_len == guard.session.seq_pos()
                && guard.cached_tokens.as_slice() == prompt_u32;
            let has_dspark = guard.drafter.is_some();
            let best_slot = guard
                .prefix_slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    let len = s.tokens.len();
                    len > 0
                        && len <= prefill_end
                        && s.has_dspark == has_dspark
                        && s.ckpt.as_ref().map(|c| c.pos()) == Some(len)
                        && prompt_u32.starts_with(&s.tokens)
                })
                .max_by_key(|(_, s)| s.tokens.len())
                .map(|(i, _)| i);

            if exact_retry {
                if let Some(first_tok) = guard.last_first_token {
                    (cached_len, prefill_end, Some(first_tok))
                } else if let Some(sidx) = best_slot {
                    let ResidentInkling2Inner {
                        session,
                        drafter,
                        prefix_slots,
                        cached_tokens,
                        last_first_token,
                        spec_steps,
                        spec_accepted_total,
                        adaptive_guard,
                        ..
                    } = &mut *guard;
                    let slot = &prefix_slots[sidx];
                    let ckpt_len = slot.tokens.len();
                    if let Some(ckpt) = slot.ckpt.as_ref() {
                        session
                            .restore_prefix_checkpoint(ckpt, drafter.as_mut())
                            .map_err(|_| CoreError::DeviceFault {
                                device: DeviceId(0),
                                reason: "Inkling2 LCP checkpoint restore failed",
                            })?;
                        cached_tokens.clear();
                        cached_tokens.extend_from_slice(&slot.tokens);
                        *last_first_token = None;
                        *spec_steps = 0;
                        *spec_accepted_total = 0;
                        adaptive_guard.reset();
                        (ckpt_len, ckpt_len, None)
                    } else {
                        session.reset_state();
                        if let Some(d) = drafter {
                            d.reset_state();
                        }
                        *spec_steps = 0;
                        *spec_accepted_total = 0;
                        adaptive_guard.reset();
                        cached_tokens.clear();
                        (0, 0, None)
                    }
                } else {
                    guard.session.reset_state();
                    if let Some(ref mut d) = guard.drafter {
                        d.reset_state();
                    }
                    guard.spec_steps = 0;
                    guard.spec_accepted_total = 0;
                    guard.adaptive_guard.reset();
                    guard.cached_tokens.clear();
                    (0, 0, None)
                }
            } else if cached_len > 0
                && cached_len <= prefill_end
                && cached_len == guard.session.seq_pos()
                && prompt_u32.starts_with(&guard.cached_tokens)
            {
                guard.last_first_token = None;
                (cached_len, cached_len, None)
            } else if let Some(sidx) = best_slot {
                let ResidentInkling2Inner {
                    session,
                    drafter,
                    prefix_slots,
                    cached_tokens,
                    last_first_token,
                    spec_steps,
                    spec_accepted_total,
                    adaptive_guard,
                    profile,
                    ..
                } = &mut *guard;
                let slot = &prefix_slots[sidx];
                let ckpt_len = slot.tokens.len();
                if let Some(ckpt) = slot.ckpt.as_ref() {
                    let t_cp = Instant::now();
                    session
                        .restore_prefix_checkpoint(ckpt, drafter.as_mut())
                        .map_err(|_| CoreError::DeviceFault {
                            device: DeviceId(0),
                            reason: "Inkling2 LCP checkpoint restore failed",
                        })?;
                    cached_tokens.clear();
                    cached_tokens.extend_from_slice(&slot.tokens);
                    *last_first_token = None;
                    *spec_steps = 0;
                    *spec_accepted_total = 0;
                    adaptive_guard.reset();
                    if *profile {
                        eprintln!(
                            "[ink2-lcp] restored {} slot={sidx} pos={ckpt_len} in {:.2}ms (delta={})",
                            if slot.pinned_anchor { "anchor" } else { "turn" },
                            t_cp.elapsed().as_secs_f64() * 1000.0,
                            prefill_end.saturating_sub(ckpt_len)
                        );
                    }
                    (ckpt_len, ckpt_len, None)
                } else {
                    session.reset_state();
                    if let Some(d) = drafter {
                        d.reset_state();
                    }
                    *spec_steps = 0;
                    *spec_accepted_total = 0;
                    adaptive_guard.reset();
                    cached_tokens.clear();
                    *last_first_token = None;
                    (0, 0, None)
                }
            } else {
                guard.session.reset_state();
                if let Some(ref mut d) = guard.drafter {
                    d.reset_state();
                }
                guard.spec_steps = 0;
                guard.spec_accepted_total = 0;
                guard.adaptive_guard.reset();
                guard.cached_tokens.clear();
                guard.last_first_token = None;
                (0, 0, None)
            }
        };

        if exact_first_tok.is_none() && start_idx < prefill_end {
            let mut cuts: Vec<(usize, bool)> = anchor_positions
                .iter()
                .copied()
                .filter(|&p| p > start_idx && p < prefill_end && p >= 64)
                .map(|p| (p, true))
                .collect();
            cuts.sort_unstable_by_key(|&(p, _)| p);
            cuts.dedup_by_key(|x| x.0);
            cuts.push((prefill_end, false));

            let mut cur = start_idx;
            for (cut, is_anchor) in cuts {
                if cut > cur {
                    self.prefill_tokens(&prompt_u32[cur..cut])?;
                    cur = cut;
                }
                if cur >= 32 {
                    let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 resident Metal mutex poisoned",
                    })?;
                    Self::save_checkpoint_slot_locked(&mut guard, &prompt_u32[..cur], is_anchor);
                }
            }
        } else if exact_first_tok.is_none() && prefill_end >= 32 {
            let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 resident Metal mutex poisoned",
            })?;
            Self::save_checkpoint_slot_locked(&mut guard, &prompt_u32[..prefill_end], false);
        }
        Ok((restored, exact_first_tok))
    }

    pub(crate) fn seq_pos(&self) -> CoreResult<usize> {
        let guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        Ok(guard.session.seq_pos())
    }

    pub(crate) fn remaining_ctx_tokens(&self) -> CoreResult<usize> {
        let guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        Ok(guard.max_seq_len.saturating_sub(guard.session.seq_pos()))
    }

    pub(crate) fn max_seq_len(&self) -> usize {
        self.inner
            .lock()
            .map(|g| g.max_seq_len)
            .unwrap_or(1_048_576)
    }

    pub(crate) fn prefill_tokens(&self, tokens: &[u32]) -> CoreResult<()> {
        if tokens.is_empty() {
            return Ok(());
        }
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session,
            drafter,
            adaptive_guard,
            cached_tokens,
            ..
        } = &mut *guard;
        if let Some(d) = drafter.as_mut().filter(|_| !adaptive_guard.is_disabled()) {
            let tile = session.prefill_tile_size();
            for chunk in tokens.chunks(tile) {
                let start_pos = session.seq_pos();
                session
                    .prefill_tile(chunk, true)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 Metal tiled prefill failed",
                    })?;
                d.inject_from_prefill_taps(session, start_pos, chunk.len())
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "DSpark tiled prefill tap injection failed",
                    })?;
                if cached_tokens.len() == start_pos {
                    cached_tokens.extend_from_slice(chunk);
                } else {
                    cached_tokens.clear();
                }
            }
            Ok(())
        } else {
            let start_pos = session.seq_pos();
            session
                .prefill_tokens_batch(tokens)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal prefill failed",
                })?;
            if cached_tokens.len() == start_pos {
                cached_tokens.extend_from_slice(tokens);
            } else {
                cached_tokens.clear();
            }
            Ok(())
        }
    }

    pub(crate) fn prefill_embeddings(
        &self,
        embeds: &[f32],
        n_embd: usize,
        apply_embd_norm: bool,
    ) -> CoreResult<()> {
        if embeds.is_empty() || n_embd == 0 {
            return Ok(());
        }
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session,
            drafter,
            adaptive_guard,
            cached_tokens,
            ..
        } = &mut *guard;
        cached_tokens.clear();
        let active_dspark = drafter.is_some() && !adaptive_guard.is_disabled();
        for chunk in embeds.chunks(8 * n_embd) {
            let n_tok = chunk.len() / n_embd;
            let start_pos = session.seq_pos();
            session
                .verify_embeddings_batch(chunk, apply_embd_norm, false, active_dspark)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal vision embedding prefill failed",
                })?;
            if let Some(d) = drafter.as_mut().filter(|_| active_dspark) {
                d.commit_and_inject(session, start_pos, n_tok)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "DSpark fused vision embedding commit+inject failed",
                    })?;
            } else {
                session
                    .commit_verified_batch(n_tok)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 Metal vision embedding commit failed",
                    })?;
            }
        }
        Ok(())
    }

    /// Evaluates the final prompt token, returning the first generated token and injecting
    /// its target features into DSpark when attached.
    pub(crate) fn step_first_token(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session,
            drafter,
            adaptive_guard,
            cached_tokens,
            last_first_token,
            ..
        } = &mut *guard;
        let start_pos = session.seq_pos();
        let out = if let Some(d) = drafter.as_mut().filter(|_| !adaptive_guard.is_disabled()) {
            let t_m1 = Instant::now();
            let toks = session
                .verify_tokens_batch(&[token_id], true, true)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal first-token verify failed",
                })?;
            let gpu_ms = session.last_verify_gpu_ms();
            let calib_ms = if gpu_ms > 0.0 {
                gpu_ms
            } else {
                t_m1.elapsed().as_secs_f64() * 1000.0
            };
            adaptive_guard.record_m1_verify_ms(calib_ms);
            d.commit_and_inject(session, start_pos, 1)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "DSpark first-token fused commit+inject failed",
                })?;
            toks[0]
        } else {
            session
                .step_token_argmax(token_id)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal step_argmax failed",
                })?
        };
        if cached_tokens.len() == start_pos {
            cached_tokens.push(token_id);
            *last_first_token = Some(out);
        } else {
            cached_tokens.clear();
            *last_first_token = None;
        }
        Ok(out)
    }

    pub(crate) fn step_argmax(&self, token_id: u32) -> CoreResult<u32> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.last_first_token = None;
        let start_pos = guard.session.seq_pos();
        let out =
            guard
                .session
                .step_token_argmax(token_id)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal step_argmax failed",
                })?;
        if guard.cached_tokens.len() == start_pos {
            guard.cached_tokens.push(token_id);
        } else {
            guard.cached_tokens.clear();
        }
        Ok(out)
    }

    pub(crate) fn step_logits(&self, token_id: u32) -> CoreResult<Vec<f32>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.last_first_token = None;
        let start_pos = guard.session.seq_pos();
        let out =
            guard
                .session
                .step_token_logits(token_id)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal step_logits failed",
                })?;
        if guard.cached_tokens.len() == start_pos {
            guard.cached_tokens.push(token_id);
        } else {
            guard.cached_tokens.clear();
        }
        Ok(out)
    }

    /// Executes one lossless DSpark Block-8 draft + batched target verification + rollback step.
    pub(crate) fn speculative_step(
        &self,
        anchor_tok: u32,
        remaining_budget: usize,
        eos_token_id: u32,
    ) -> CoreResult<Inkling2SpecStepResult> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session,
            drafter,
            draft_k,
            profile,
            spec_steps,
            spec_accepted_total,
            adaptive_guard,
            cached_tokens,
            last_first_token,
            ..
        } = &mut *guard;
        *last_first_token = None;
        let Some(d) = drafter.as_mut().filter(|_| !adaptive_guard.is_disabled()) else {
            let start_pos = session.seq_pos();
            let next =
                session
                    .step_token_argmax(anchor_tok)
                    .map_err(|_| CoreError::DeviceFault {
                        device: DeviceId(0),
                        reason: "Inkling2 Metal step_argmax failed",
                    })?;
            if cached_tokens.len() == start_pos {
                cached_tokens.push(anchor_tok);
            } else {
                cached_tokens.clear();
            }
            if next == eos_token_id {
                let eos_pos = session.seq_pos();
                if session.prefill_tokens_batch(&[eos_token_id]).is_ok()
                    && cached_tokens.len() == eos_pos
                {
                    cached_tokens.push(eos_token_id);
                } else {
                    cached_tokens.clear();
                }
                return Ok(Inkling2SpecStepResult {
                    emitted: Vec::new(),
                    hit_eos: true,
                    next_anchor: next,
                });
            }
            return Ok(Inkling2SpecStepResult {
                emitted: vec![next],
                hit_eos: false,
                next_anchor: next,
            });
        };

        let anchor_pos = session.seq_pos();
        let n_draft = (*draft_k).min(remaining_budget.saturating_sub(1));
        if n_draft == 0 {
            let targets = session
                .verify_tokens_batch(&[anchor_tok], true, true)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal 1-token verify failed",
                })?;
            d.commit_and_inject(session, anchor_pos, 1)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "DSpark fused 1-token commit+inject failed",
                })?;
            let next = targets[0];
            if next == eos_token_id {
                let eos_pos = session.seq_pos();
                let _ = session.verify_tokens_batch(&[eos_token_id], false, true);
                let _ = d.commit_and_inject(session, eos_pos, 1);
                return Ok(Inkling2SpecStepResult {
                    emitted: Vec::new(),
                    hit_eos: true,
                    next_anchor: next,
                });
            }
            return Ok(Inkling2SpecStepResult {
                emitted: vec![next],
                hit_eos: false,
                next_anchor: next,
            });
        }

        // 1. Draft n_draft tokens on GPU with DSpark Block-8.
        let t_spec = Instant::now();
        let drafts = d
            .draft_block(session, anchor_tok, anchor_pos, n_draft)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "DSpark draft_block failed",
            })?;

        // 2. Verify [anchor_tok, draft_1..draft_{n_draft}] in ONE batched target GPU pass!
        let mut block = Vec::with_capacity(1 + n_draft);
        block.push(anchor_tok);
        block.extend_from_slice(&drafts);
        let targets = session
            .verify_tokens_batch(&block, true, true)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal batched verify failed",
            })?;

        // 3. Exact lossless greedy verification.
        let mut raw_emitted = Vec::with_capacity(1 + n_draft);
        let mut n_matched = 0_usize;
        for i in 0..n_draft {
            let tgt = targets[i];
            raw_emitted.push(tgt);
            if tgt == drafts[i] {
                n_matched += 1;
            } else {
                break;
            }
        }
        if n_matched == n_draft {
            raw_emitted.push(targets[n_draft]);
        }

        // Truncate at EOS or remaining_budget and compute exact commit length.
        let mut emitted = Vec::with_capacity(raw_emitted.len());
        let mut hit_eos = false;
        let mut eos_was_in_block = false;
        for (idx, &tok) in raw_emitted.iter().enumerate() {
            if emitted.len() >= remaining_budget {
                break;
            }
            if tok == eos_token_id {
                hit_eos = true;
                eos_was_in_block = idx < n_matched;
                break;
            }
            emitted.push(tok);
        }

        // Number of input tokens in `block` whose KV/conv/DSpark state must be committed:
        // - Normal: `emitted.len()` tokens were generated from `block[0..emitted.len()]`.
        // - If `hit_eos && eos_was_in_block`: `block[emitted.len() + 1]` IS `eos_token_id`,
        //   so committing `emitted.len() + 2` leaves KV/DSpark right after EOS!
        // - If `hit_eos && !eos_was_in_block`: commit `emitted.len() + 1` then feed EOS.
        let n_commit = if hit_eos {
            if eos_was_in_block {
                emitted.len() + 2
            } else {
                emitted.len() + 1
            }
        } else {
            emitted.len()
        };

        d.commit_and_inject(session, anchor_pos, n_commit)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "DSpark fused commit_and_inject failed",
            })?;
        if cached_tokens.len() == anchor_pos {
            cached_tokens.extend_from_slice(&block[..n_commit]);
        } else {
            cached_tokens.clear();
        }

        if hit_eos && !eos_was_in_block {
            let eos_pos = session.seq_pos();
            if session
                .verify_tokens_batch(&[eos_token_id], false, true)
                .is_ok()
                && d.commit_and_inject(session, eos_pos, 1).is_ok()
                && cached_tokens.len() == eos_pos
            {
                cached_tokens.push(eos_token_id);
            } else {
                cached_tokens.clear();
            }
        }

        let step_ms = t_spec.elapsed().as_secs_f64() * 1000.0;
        *spec_steps += 1;
        *spec_accepted_total += raw_emitted.len();
        let tripped = adaptive_guard.record_spec_step(step_ms, raw_emitted.len());
        if *profile {
            let avg = (*spec_accepted_total as f64) / (*spec_steps as f64);
            eprintln!(
                "[dspark-spec] step={} matched={}/{} emitted={} step_ms={step_ms:.2} avg_tok_per_step={avg:.2}",
                *spec_steps,
                n_matched,
                n_draft,
                raw_emitted.len()
            );
            if tripped {
                eprintln!(
                    "[dspark-spec] adaptive fallback -> pure AR (spec={:.2}ms/tok > ar_est={:.2}ms/tok)",
                    adaptive_guard.last_spec_ms_per_tok(),
                    adaptive_guard.ar_baseline_ms().unwrap_or(0.0)
                );
            }
        }

        let next_anchor = emitted.last().copied().unwrap_or(eos_token_id);
        Ok(Inkling2SpecStepResult {
            emitted,
            hit_eos,
            next_anchor,
        })
    }
}

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    not(feature = "cuda")
))]
impl ResidentInkling2Driver {
    pub(crate) fn try_open(
        _model_path: &Path,
        _reader: &ShardedGgufReader,
        _meta: &Inkling2LoopMetadata,
    ) -> CoreResult<Option<Self>> {
        let _ = (
            GGML_TYPE_BF16,
            GGML_TYPE_F16,
            GGML_TYPE_NVFP4,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q8_0,
            GgufValue::Bool(false),
            decode_ggml_bytes_to_f32,
            ggml_tensor_byte_len,
            Mutex::<()>::new(()),
        );
        Ok(None)
    }

    #[must_use]
    pub(crate) fn has_dspark(&self) -> bool {
        false
    }

    pub(crate) fn acquire_session_lease(&self) -> CoreResult<SessionLeaseGuard<'_>> {
        self.session_gate.acquire()
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        Ok(())
    }

    pub(crate) fn prepare_prefill_with_prefix_cache(
        &self,
        _prompt_u32: &[u32],
        _anchor_positions: &[usize],
    ) -> CoreResult<(usize, Option<u32>)> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn seq_pos(&self) -> CoreResult<usize> {
        Ok(0)
    }

    pub(crate) fn remaining_ctx_tokens(&self) -> CoreResult<usize> {
        Ok(0)
    }

    pub(crate) fn max_seq_len(&self) -> usize {
        1_048_576
    }

    pub(crate) fn prefill_tokens(&self, _tokens: &[u32]) -> CoreResult<()> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn prefill_embeddings(
        &self,
        _embeds: &[f32],
        _n_embd: usize,
        _apply_embd_norm: bool,
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_first_token(&self, _token_id: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_argmax(&self, _token_id: u32) -> CoreResult<u32> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_logits(&self, _token_id: u32) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn speculative_step(
        &self,
        _anchor_tok: u32,
        _remaining_budget: usize,
        _eos_token_id: u32,
    ) -> CoreResult<Inkling2SpecStepResult> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn discover_dspark_path(model_path: &Path) -> Option<std::path::PathBuf> {
    if std::env::var("TV_INKLING2_DRAFT").ok().as_deref() == Some("0") {
        return None;
    }
    if let Ok(explicit) = std::env::var("TV_INKLING2_DRAFT_GGUF") {
        let p = std::path::PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    let entries = std::fs::read_dir(dir).ok()?;
    let mut candidates: Vec<std::path::PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        let lower = n.to_ascii_lowercase();
                        lower.starts_with("dspark") && lower.ends_with(".gguf")
                    })
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort();
    candidates.into_iter().next()
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn try_load_dspark_drafter(
    model_path: &Path,
    target: &MetalResidentInkling2Session,
    target_vocab_size: usize,
    max_seq_len: usize,
) -> CoreResult<Option<MetalInkling2DsparkDrafter>> {
    let Some(draft_path) = discover_dspark_path(model_path) else {
        return Ok(None);
    };
    let reader = match ShardedGgufReader::open(&draft_path) {
        Ok(r) => r,
        Err(_) => return Ok(None),
    };
    let meta = reader.metadata();
    let arch = match meta.get("general.architecture") {
        Some(GgufValue::Str(s)) => s.as_str(),
        _ => return Ok(None),
    };
    if arch != "dflash" {
        return Ok(None);
    }
    let get_usize = |key: &str, default: usize| -> usize {
        match meta.get(key) {
            Some(GgufValue::U32(v)) => *v as usize,
            Some(GgufValue::U64(v)) => *v as usize,
            Some(GgufValue::I32(v)) if *v >= 0 => *v as usize,
            _ => default,
        }
    };
    let get_f32 = |key: &str, default: f32| -> f32 {
        match meta.get(key) {
            Some(GgufValue::F32(v)) => *v,
            Some(GgufValue::F64(v)) => *v as f32,
            _ => default,
        }
    };
    let block_count = get_usize("dflash.block_count", 3);
    let n_embd = get_usize("dflash.embedding_length", 2304);
    let n_ff = get_usize("dflash.feed_forward_length", 9216);
    let n_head = get_usize("dflash.attention.head_count", 24);
    let n_head_kv = get_usize("dflash.attention.head_count_kv", 8);
    let head_dim = get_usize("dflash.attention.key_length", 128);
    let block_size = get_usize("dflash.block_size", 8);
    let sliding_window = get_usize("dflash.attention.sliding_window", 1025);
    let rms_norm_eps = get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    let rope_freq_base = get_f32("dflash.rope.freq_base", 1_000_000.0);
    let is_swa_layer = match meta.get("dflash.attention.sliding_window_pattern") {
        Some(GgufValue::Array(arr)) if arr.len() == block_count => arr
            .iter()
            .map(|v| matches!(v, GgufValue::Bool(true)))
            .collect(),
        _ => vec![false; block_count],
    };
    let n_target = match meta.get("dflash.target_layers") {
        Some(GgufValue::Array(arr)) => arr.len(),
        _ => 4,
    };

    let w1_loc = match reader.tensor_info("markov_w1.weight") {
        Some(loc) => loc,
        None => return Ok(None),
    };
    let markov_rank = w1_loc.dims[0];
    let vocab_size = w1_loc.dims[1].min(target_vocab_size);

    let token_embd_norm = read_f32_vec(&reader, "token_embd_norm.weight")?;
    let mask_embd = read_f32_vec(&reader, "mask_embd.weight")?;
    let output_norm = read_f32_vec(&reader, "output_norm.weight")?;
    let markov_ctx_mix = read_f32_vec(&reader, "markov_ctx_mix.weight")?;
    let markov_ctx_norm = read_f32_vec(&reader, "markov_ctx_norm.weight")?;
    let joint_proj_f16 = read_tensor_as_f16_bytes(&reader, "joint_proj.weight")?;
    let joint_proj_bias = read_f32_vec(&reader, "joint_proj.bias")?;
    let markov_w1_f16 = read_tensor_as_f16_bytes(&reader, "markov_w1.weight")?;
    let markov_w2_q8 = read_tensor_as_q8_0_bytes(&reader, "markov_w2.weight", markov_rank)?;
    let markov_w2_bias = read_f32_vec(&reader, "markov_w2.bias")?;

    let mut layers = Vec::with_capacity(block_count);
    for i in 0..block_count {
        layers.push(DsparkLayerUpload {
            ctx_mix: read_f32_vec(&reader, &format!("blk.{i}.ctx_mix.weight"))?,
            ctx_norm: read_f32_vec(&reader, &format!("blk.{i}.ctx_norm.weight"))?,
            attn_k_ctx_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k_ctx.weight"))?,
            attn_v_ctx_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v_ctx.weight"))?,
            attn_k_ctx_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_k_ctx_norm.weight"))?,
            attn_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_norm.weight"))?,
            wq_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_q.weight"))?,
            wk_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_k.weight"))?,
            wv_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_v.weight"))?,
            attn_q_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_q_norm.weight"))?,
            attn_k_norm: read_f32_vec(&reader, &format!("blk.{i}.attn_k_norm.weight"))?,
            wo_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.attn_output.weight"))?,
            ffn_norm: read_f32_vec(&reader, &format!("blk.{i}.ffn_norm.weight"))?,
            ffn_gate_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_gate.weight"))?,
            ffn_up_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_up.weight"))?,
            ffn_down_q8: reader.read_tensor_raw_bytes(&format!("blk.{i}.ffn_down.weight"))?,
        });
    }

    let upload = DsparkModelUpload {
        config: DsparkConfig {
            block_count,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            vocab_size,
            block_size,
            markov_rank,
            n_target,
            sliding_window,
            is_swa_layer,
            rms_norm_eps,
            rope_freq_base,
            max_seq_len,
        },
        token_embd_norm,
        mask_embd,
        output_norm,
        markov_ctx_mix,
        markov_ctx_norm,
        joint_proj_f16,
        joint_proj_bias,
        markov_w1_f16,
        markov_w2_q8,
        markov_w2_bias,
        layers,
    };

    let drafter =
        MetalInkling2DsparkDrafter::new(target, upload).map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "MetalInkling2DsparkDrafter init failed",
        })?;
    Ok(Some(drafter))
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let m = mant | 0x0080_0000;
        let half = 1_u32 << (shift - 1);
        let rem = m & ((1_u32 << shift) - 1);
        let q = m >> shift;
        let inc = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + inc) as u16);
    }
    let rem = mant & 0x1FFF;
    let q = mant >> 13;
    let inc = u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    let res = (((new_exp as u32) << 10) + q + inc).min(0x7C00);
    sign | (res as u16)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn read_tensor_as_f16_bytes(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<u8>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required dspark tensor",
        ))?;
    let raw = reader.read_tensor_raw_bytes(name)?;
    if loc.ggml_type == GGML_TYPE_F16 {
        return Ok(raw);
    }
    if loc.ggml_type == GGML_TYPE_BF16 {
        let mut out = Vec::with_capacity(raw.len());
        for chunk in raw.chunks_exact(2) {
            let bf = u16::from_le_bytes([chunk[0], chunk[1]]);
            let f = f32::from_bits((bf as u32) << 16);
            out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
        }
        return Ok(out);
    }
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor count overflow"))?;
    }
    let vals = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    Ok(out)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn read_tensor_as_q8_0_bytes(
    reader: &ShardedGgufReader,
    name: &str,
    row_len: usize,
) -> CoreResult<Vec<u8>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required dspark tensor",
        ))?;
    let raw = reader.read_tensor_raw_bytes(name)?;
    if loc.ggml_type == GGML_TYPE_Q8_0 {
        return Ok(raw);
    }
    let blocks_per_row = row_len.div_ceil(32);
    let n_rows = loc.dims.get(1).copied().unwrap_or(1);
    let mut out = Vec::with_capacity(n_rows * blocks_per_row * 34);
    let mut blk_vals = [0.0_f32; 32];
    if loc.ggml_type == GGML_TYPE_BF16 {
        for r in 0..n_rows {
            let row_off = r * row_len * 2;
            for b in 0..blocks_per_row {
                let mut amax = 0.0_f32;
                for (j, slot) in blk_vals.iter_mut().enumerate() {
                    let k = b * 32 + j;
                    let v = if k < row_len {
                        let o = row_off + k * 2;
                        let bf = u16::from_le_bytes([raw[o], raw[o + 1]]);
                        f32::from_bits((bf as u32) << 16)
                    } else {
                        0.0
                    };
                    *slot = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d = amax / 127.0_f32;
                let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for &v in &blk_vals {
                    let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        }
        return Ok(out);
    }
    let count = n_rows * row_len;
    let vals = decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)?;
    for r in 0..n_rows {
        let row = &vals[r * row_len..(r + 1) * row_len];
        for b in 0..blocks_per_row {
            let mut amax = 0.0_f32;
            for (j, slot) in blk_vals.iter_mut().enumerate() {
                let k = b * 32 + j;
                let v = if k < row_len { row[k] } else { 0.0 };
                *slot = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let d = amax / 127.0_f32;
            let inv_d = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
            out.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            for &v in &blk_vals {
                let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    Ok(out)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted("missing required tensor"))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("tensor count overflow"))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
fn try_read_f32_vec(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_f32_vec(reader, name)?))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{AdaptiveSpecGuard, SessionLeaseGate};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    #[test]
    fn adaptive_guard_disables_when_spec_slower_than_ar() {
        let mut g = AdaptiveSpecGuard::new(false);
        // Simulate M2 Max: M=1 verify = 24.5 ms (~22.54 ms AR baseline),
        // M=4 verify = 50 ms with 1.5 avg emitted tokens (~33.3 ms/tok > 22.54 * 1.03).
        g.record_m1_verify_ms(24.5);
        assert!(!g.record_spec_step(55.0, 1)); // warmup step ignored
        assert!(!g.is_disabled());
        assert!(!g.record_spec_step(50.0, 2));
        assert!(!g.record_spec_step(50.0, 1));
        assert!(!g.record_spec_step(50.0, 2));
        assert!(g.record_spec_step(50.0, 1));
        assert!(g.is_disabled());
        g.reset();
        assert!(!g.is_disabled());
    }

    #[test]
    fn adaptive_guard_stays_enabled_when_spec_faster_and_respects_force() {
        let mut fast = AdaptiveSpecGuard::new(false);
        fast.record_m1_verify_ms(24.5);
        fast.record_spec_step(60.0, 1); // warmup ignored
        for _ in 0..8 {
            assert!(!fast.record_spec_step(50.0, 3)); // 16.7 ms/tok < 22.5 ms/tok
        }
        assert!(!fast.is_disabled());

        let mut forced = AdaptiveSpecGuard::new(true);
        forced.record_m1_verify_ms(10.0);
        for _ in 0..8 {
            assert!(!forced.record_spec_step(80.0, 1));
        }
        assert!(!forced.is_disabled());
    }

    #[test]
    fn t01_t02_session_lease_serializes_interleaved_requests_and_rejects_stale_epochs() {
        struct MockDeviceState {
            owner: u32,
            kv: Vec<u32>,
        }
        let gate = Arc::new(SessionLeaseGate::new());
        let dev = Arc::new(Mutex::new(MockDeviceState {
            owner: 0,
            kv: Vec::new(),
        }));
        let start_barrier = Arc::new(Barrier::new(2));

        let run_req = |gate: Arc<SessionLeaseGate>,
                       dev: Arc<Mutex<MockDeviceState>>,
                       barrier: Arc<Barrier>,
                       req_id: u32,
                       prompt: Vec<u32>| {
            thread::spawn(move || {
                barrier.wait();
                let lease = gate.acquire().unwrap();
                let my_epoch = lease.epoch();
                // Separate inner lock calls simulating reset -> prefill -> step1 -> decode
                {
                    let mut st = dev.lock().unwrap();
                    st.owner = req_id;
                    st.kv.clear();
                }
                thread::yield_now();
                {
                    let mut st = dev.lock().unwrap();
                    assert_eq!(st.owner, req_id, "session state clobbered before prefill");
                    st.kv.extend_from_slice(&prompt);
                }
                thread::yield_now();
                let mut emitted = Vec::new();
                for step in 0..4_u32 {
                    let mut st = dev.lock().unwrap();
                    assert_eq!(st.owner, req_id, "session state clobbered during decode");
                    let tok = st.kv.iter().copied().sum::<u32>() + step;
                    st.kv.push(tok);
                    emitted.push(tok);
                }
                assert!(gate.accepts_epoch(my_epoch));
                (my_epoch, emitted)
            })
        };

        let p_a = vec![10, 20, 30];
        let p_b = vec![100, 200, 300];
        let h_a = run_req(
            Arc::clone(&gate),
            Arc::clone(&dev),
            Arc::clone(&start_barrier),
            1,
            p_a,
        );
        let h_b = run_req(
            Arc::clone(&gate),
            Arc::clone(&dev),
            Arc::clone(&start_barrier),
            2,
            p_b,
        );
        let (ep_a, out_a) = h_a.join().unwrap();
        let (ep_b, out_b) = h_b.join().unwrap();

        assert_ne!(ep_a, ep_b);
        // Deterministic serial baselines:
        assert_eq!(out_a, vec![60, 121, 243, 487]);
        assert_eq!(out_b, vec![600, 1201, 2403, 4807]);

        // T02: Stale delayed completion from cancelled epoch A must be rejected after slot reuse B.
        let cleaned_once = AtomicUsize::new(0);
        let stale_epoch = {
            let lease_a = gate.acquire().unwrap();
            let ep = lease_a.epoch();
            // Simulate cancel & single cleanup of A before releasing lease
            cleaned_once.fetch_add(1, Ordering::SeqCst);
            ep
        };
        let lease_b = gate.acquire().unwrap();
        assert!(lease_b.epoch() > stale_epoch);
        assert!(!gate.accepts_epoch(stale_epoch));
        assert!(gate.accepts_epoch(lease_b.epoch()));
        assert_eq!(cleaned_once.load(Ordering::SeqCst), 1);
    }
}
