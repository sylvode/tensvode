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
#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    not(feature = "cuda")
))]
use tensvode_loader_gguf::{GGML_TYPE_BF16, GGML_TYPE_F16, GgufValue, decode_ggml_bytes_to_f32};
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    not(feature = "cuda")
))]
use tensvode_loader_gguf::{
    GGML_TYPE_NVFP4, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, Inkling2LoopMetadata, ShardedGgufReader,
    ggml_tensor_byte_len,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use tensvode_metal_core::{
    Ink2MoeQuantKind, Inkling2HeaderUpload, Inkling2LayerUpload, Inkling2LoopLayerUpload,
    Inkling2PrefixCheckpoint, Inkling2ResidentConfig, MetalInkling2DsparkDrafter,
    MetalResidentInkling2Session,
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

        let no_dspark_env = std::env::var("TV_INKLING2_NO_DSPARK").ok().as_deref() == Some("1");
        let drafter = if !no_dspark_env && meta.loop_count == 3 {
            try_load_dspark_drafter(model_path, &session, keep_vocab, max_seq_len)?
        } else {
            None
        };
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

    #[must_use]
    pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
        tensvode_model_ir::ResidentGpuBackend::Metal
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

    /// Resets ONLY the active live KV/SConv/DSpark buffers while preserving the shared
    /// 16-slot GPU-Blit L1 `prefix_slots` pool across HTTP and `tv-tcp/v1` connections.
    pub(crate) fn reset_live_state_preserve_prefix_cache(&self) -> CoreResult<()> {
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
        allow_cached_first: bool,
    ) -> CoreResult<(usize, Option<u32>)> {
        let prefill_end = prompt_u32.len().saturating_sub(1);
        let (restored, start_idx, exact_first_tok) = {
            let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 resident Metal mutex poisoned",
            })?;
            let cached_len = guard.cached_tokens.len();
            let live_dspark_synced = guard
                .drafter
                .as_ref()
                .is_none_or(|d| d.ctx_len() == cached_len);
            let exact_retry = cached_len > 0
                && cached_len == prompt_u32.len()
                && cached_len == guard.session.seq_pos()
                && live_dspark_synced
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
                if let Some(first_tok) = guard.last_first_token.filter(|_| allow_cached_first) {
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
                && live_dspark_synced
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
                .filter(|&p| p > start_idx && p < prefill_end && p >= 32)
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

    pub(crate) fn apply_expert_keep_mask(
        &self,
        layer_keep_masks: &std::collections::BTreeMap<usize, Vec<usize>>,
    ) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard
            .session
            .apply_expert_keep_mask(layer_keep_masks)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal apply_expert_keep_mask failed",
            })?;
        if let Some(ref mut d) = guard.drafter {
            d.reset_state();
        }
        guard.cached_tokens.clear();
        guard.last_first_token = None;
        guard.prefix_slots.clear();
        guard.spec_steps = 0;
        guard.spec_accepted_total = 0;
        guard.adaptive_guard.reset();
        Ok(())
    }

    pub(crate) fn step_token_router_trace(
        &self,
        token_id: u32,
    ) -> CoreResult<Vec<crate::inkling2_gguf::Inkling2SlotRouterTrace>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.cached_tokens.clear();
        guard.last_first_token = None;
        let raw = guard
            .session
            .step_token_router_trace(token_id)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal step_token_router_trace failed",
            })?;
        Ok(raw
            .into_iter()
            .map(|r| crate::inkling2_gguf::Inkling2SlotRouterTrace {
                slot: r.slot,
                physical_layer: r.physical_layer,
                pass: r.pass,
                expert_ids: r.expert_ids,
                expert_weights: r.expert_weights,
            })
            .collect())
    }

    pub(crate) fn dspark_stats(&self) -> (usize, usize) {
        self.inner
            .lock()
            .map_or((0, 0), |g| (g.spec_steps, g.spec_accepted_total))
    }

    pub(crate) fn capture_checkpoint_handle(
        &self,
    ) -> CoreResult<(usize, Inkling2PrefixCheckpoint)> {
        let guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let mut dst = None;
        guard
            .session
            .save_prefix_checkpoint(&mut dst, guard.drafter.as_ref())
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal save_prefix_checkpoint failed",
            })?;
        let ckpt = dst.ok_or(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 Metal checkpoint missing",
        })?;
        Ok((ckpt.pos(), ckpt))
    }

    pub(crate) fn restore_checkpoint_handle(
        &self,
        ckpt: &Inkling2PrefixCheckpoint,
    ) -> CoreResult<usize> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let ResidentInkling2Inner {
            session,
            drafter,
            cached_tokens,
            last_first_token,
            ..
        } = &mut *guard;
        let pos = session
            .restore_prefix_checkpoint(ckpt, drafter.as_mut())
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal restore_prefix_checkpoint failed",
            })?;
        cached_tokens.clear();
        *last_first_token = None;
        Ok(pos)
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

    pub(crate) fn step_logits_and_hidden(&self, token_id: u32) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.last_first_token = None;
        let start_pos = guard.session.seq_pos();
        let out = guard
            .session
            .step_token_logits_and_hidden(token_id)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal step_logits_and_hidden failed",
            })?;
        if guard.cached_tokens.len() == start_pos {
            guard.cached_tokens.push(token_id);
        } else {
            guard.cached_tokens.clear();
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub(crate) fn step_loop1_hidden_no_lm_head(&self, token_id: u32) -> CoreResult<Vec<f32>> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.last_first_token = None;
        let out = guard
            .session
            .step_token_loop1_hidden_no_lm_head(token_id)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal step_loop1_hidden_no_lm_head failed",
            })?;
        guard.cached_tokens.clear();
        Ok(out)
    }

    pub(crate) fn step_loop1_hidden_for_prompt(&self, token_ids: &[u32]) -> CoreResult<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(CoreError::Config(
                "step_loop1_hidden_for_prompt requires at least one token",
            ));
        }
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard.last_first_token = None;
        let out = guard
            .session
            .prefill_loop1_tokens_batch_and_hidden(token_ids)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal prefill_loop1_tokens_batch_and_hidden failed",
            })?;
        guard.cached_tokens.clear();
        Ok(out)
    }

    /// Pins a Zone-A prefix checkpoint in Metal L1 `prefix_slots` so subsequent `StateTick`
    /// evaluations can roll back to `zone_a_tokens.len()` in O(1) GPU blit time.
    pub(crate) fn pin_zone_a_prefix_tokens(&self, zone_a_tokens: &[u32]) -> CoreResult<usize> {
        if zone_a_tokens.is_empty() {
            return Ok(0);
        }
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let has_dspark = guard.drafter.is_some();
        if guard.prefix_slots.iter().any(|s| {
            s.has_dspark == has_dspark
                && s.tokens.as_slice() == zone_a_tokens
                && s.ckpt.as_ref().map(|c| c.pos()) == Some(zone_a_tokens.len())
        }) {
            return Ok(zone_a_tokens.len());
        }
        let ResidentInkling2Inner {
            session,
            drafter,
            cached_tokens,
            last_first_token,
            prefix_slots,
            max_prefix_slots,
            ..
        } = &mut *guard;
        session.reset_state();
        if let Some(d) = drafter.as_mut() {
            d.reset_state();
        }
        session
            .prefill_tokens_batch(zone_a_tokens)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal Zone-A prefix prefill failed",
            })?;
        let mut ckpt = None;
        session
            .save_prefix_checkpoint(&mut ckpt, drafter.as_ref())
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal Zone-A save_prefix_checkpoint failed",
            })?;
        cached_tokens.clear();
        cached_tokens.extend_from_slice(zone_a_tokens);
        *last_first_token = None;
        let slot = PrefixCheckpointSlot {
            ckpt,
            tokens: zone_a_tokens.to_vec(),
            has_dspark,
            pinned_anchor: true,
        };
        if let Some(existing) = prefix_slots
            .iter_mut()
            .find(|s| s.pinned_anchor && s.has_dspark == has_dspark)
        {
            *existing = slot;
        } else {
            if prefix_slots.len() >= (*max_prefix_slots).max(1) {
                if let Some(pos) = prefix_slots.iter().position(|s| !s.pinned_anchor) {
                    prefix_slots.remove(pos);
                } else {
                    prefix_slots.remove(0);
                }
            }
            prefix_slots.push(slot);
        }
        Ok(zone_a_tokens.len())
    }

    /// Evaluates Loop-1 hidden state using O(1) GPU blit rollback to a pinned Zone-A L1 prefix
    /// checkpoint (when available) + batched Metal Loop-1 prefill strictly over `zone_c_tokens`.
    /// Returns `(hidden_f32[n_embd], cached_prefix_tokens)`.
    pub(crate) fn eval_loop1_hidden_with_zone_a(
        &self,
        zone_a_tokens: &[u32],
        zone_c_tokens: &[u32],
    ) -> CoreResult<(Vec<f32>, usize)> {
        if zone_c_tokens.is_empty() {
            return Err(CoreError::Config(
                "eval_loop1_hidden_with_zone_a requires non-empty zone_c_tokens",
            ));
        }
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        let has_dspark = guard.drafter.is_some();
        let matched_idx = if zone_a_tokens.is_empty() {
            None
        } else {
            guard.prefix_slots.iter().position(|s| {
                s.has_dspark == has_dspark
                    && s.tokens.as_slice() == zone_a_tokens
                    && s.ckpt.as_ref().map(|c| c.pos()) == Some(zone_a_tokens.len())
            })
        };
        let ResidentInkling2Inner {
            session,
            drafter,
            cached_tokens,
            last_first_token,
            prefix_slots,
            ..
        } = &mut *guard;
        *last_first_token = None;
        if let Some(idx) = matched_idx
            && let Some(ckpt) = prefix_slots[idx].ckpt.as_ref()
        {
            session
                .restore_prefix_checkpoint(ckpt, drafter.as_mut())
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal Zone-A O(1) rollback failed",
                })?;
            let hidden = session
                .prefill_loop1_tokens_batch_and_hidden(zone_c_tokens)
                .map_err(|_| CoreError::DeviceFault {
                    device: DeviceId(0),
                    reason: "Inkling2 Metal batched Zone-C Loop-1 prefill failed",
                })?;
            cached_tokens.clear();
            return Ok((hidden, zone_a_tokens.len()));
        }
        session.reset_state();
        if let Some(d) = drafter.as_mut() {
            d.reset_state();
        }
        let mut combined = Vec::with_capacity(zone_a_tokens.len() + zone_c_tokens.len());
        combined.extend_from_slice(zone_a_tokens);
        combined.extend_from_slice(zone_c_tokens);
        let hidden = session
            .prefill_loop1_tokens_batch_and_hidden(&combined)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal batched Loop-1 prefill failed",
            })?;
        cached_tokens.clear();
        Ok((hidden, 0))
    }

    pub(crate) fn set_pass1_to_pass2_writeback(
        &self,
        gate_scalar: f32,
        delta: &[f32],
    ) -> CoreResult<()> {
        let mut guard = self.inner.lock().map_err(|_| CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "Inkling2 resident Metal mutex poisoned",
        })?;
        guard
            .session
            .set_pass1_to_pass2_writeback(gate_scalar, delta)
            .map_err(|_| CoreError::DeviceFault {
                device: DeviceId(0),
                reason: "Inkling2 Metal set_pass1_to_pass2_writeback failed",
            })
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
        let visible_emitted = emitted.len();
        *spec_steps += 1;
        // Count strictly visible emitted tokens (excluding post-EOS/post-budget unemitted items, J22).
        *spec_accepted_total += visible_emitted;
        let tripped = adaptive_guard.record_spec_step(step_ms, visible_emitted);
        if *profile {
            let avg = (*spec_accepted_total as f64) / (*spec_steps as f64);
            eprintln!(
                "[dspark-spec] step={} matched={}/{} raw_verified={} visible_emitted={} step_ms={step_ms:.2} avg_tok_per_step={avg:.2}",
                *spec_steps,
                n_matched,
                n_draft,
                raw_emitted.len(),
                visible_emitted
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

    #[must_use]
    pub(crate) fn resident_backend_kind(&self) -> tensvode_model_ir::ResidentGpuBackend {
        tensvode_model_ir::ResidentGpuBackend::Metal
    }

    pub(crate) fn acquire_session_lease(&self) -> CoreResult<SessionLeaseGuard<'_>> {
        self.session_gate.acquire()
    }

    pub(crate) fn reset_state(&self) -> CoreResult<()> {
        Ok(())
    }

    pub(crate) fn reset_live_state_preserve_prefix_cache(&self) -> CoreResult<()> {
        Ok(())
    }

    pub(crate) fn prepare_prefill_with_prefix_cache(
        &self,
        _prompt_u32: &[u32],
        _anchor_positions: &[usize],
        _allow_cached_first: bool,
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

    pub(crate) fn step_logits_and_hidden(
        &self,
        _token_id: u32,
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    #[allow(dead_code)]
    pub(crate) fn step_loop1_hidden_no_lm_head(&self, _token_id: u32) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_loop1_hidden_for_prompt(&self, _token_ids: &[u32]) -> CoreResult<Vec<f32>> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn pin_zone_a_prefix_tokens(&self, _zone_a_tokens: &[u32]) -> CoreResult<usize> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn eval_loop1_hidden_with_zone_a(
        &self,
        _zone_a_tokens: &[u32],
        _zone_c_tokens: &[u32],
    ) -> CoreResult<(Vec<f32>, usize)> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn set_pass1_to_pass2_writeback(
        &self,
        _gate_scalar: f32,
        _delta: &[f32],
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn apply_expert_keep_mask(
        &self,
        _layer_keep_masks: &std::collections::BTreeMap<usize, Vec<usize>>,
    ) -> CoreResult<()> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn step_token_router_trace(
        &self,
        _token_id: u32,
    ) -> CoreResult<Vec<crate::inkling2_gguf::Inkling2SlotRouterTrace>> {
        Err(CoreError::Unsupported("resident Metal unavailable"))
    }

    pub(crate) fn dspark_stats(&self) -> (usize, usize) {
        (0, 0)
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
#[path = "inkling2_resident_dspark.rs"]
mod dspark_upload;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use dspark_upload::{read_f32_vec, try_load_dspark_drafter, try_read_f32_vec};

#[cfg(test)]
#[path = "inkling2_resident_wire_tests.rs"]
mod tests;
