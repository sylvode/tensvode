//! Runtime per-layer state, GGUF tensor readers, and scalar math helpers for `Qwen4ExpGgufEngine`.

use super::*;

/// Unified composition output for `Qwen4ExpGgufEngine` exposing `[H]` `epilogue.post_mix_norm`
/// and `[hc_streams * H]` `epilogue.hc_streams_raw` (`C21`/`F26`).
#[derive(Clone, Debug)]
pub struct Qwen4ComposeHiddenOutput {
    pub post_mix_norm: Vec<f32>,
    pub hc_streams_raw: Vec<f32>,
    pub logits: Option<Vec<f32>>,
    pub lm_head_gemv_calls: u64,
}

/// Per-layer routing and hidden-norm observation captured during a single stateful token step
/// of [`Qwen4CpuEvalSession`] (`TV-03`, `TV-04`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ObservedLayerRoute {
    pub layer_idx: usize,
    pub expert_ids: Vec<usize>,
    pub router_weights: Vec<f32>,
    pub expert_contributions: Vec<f32>,
    pub router_margin_gap: f32,
    pub layer_hidden_norm: f32,
}

/// Full stateful observation returned by [`Qwen4CpuEvalSession::step_token_observed`] (`TV-03`, `TV-04`).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ObservedStep {
    pub pos: usize,
    pub token: TokenId,
    pub layer_routes: Vec<Qwen4ObservedLayerRoute>,
    /// Actual post-final-norm `[H]` hidden state (computed even when `lm_logits` is disabled).
    pub final_hidden: Vec<f32>,
    /// Optional vocabulary logits `[V]`, computed ONLY when `need_logits == true`.
    pub lm_logits: Option<Vec<f32>>,
}

/// Persistent stateful CPU evaluation session preserving KV cache, Gated DeltaNet recurrent
/// state + causal conv1d history, and PLE rolling history across all tokens in a sequence (`TV-03`, `TV-04`).
pub struct Qwen4CpuEvalSession<'a> {
    engine: &'a Qwen4ExpGgufEngine,
    layer_states: Vec<Qwen4LayerRuntimeState>,
    next_pos: usize,
}

impl<'a> Qwen4CpuEvalSession<'a> {
    pub(crate) fn new(engine: &'a Qwen4ExpGgufEngine) -> CoreResult<Self> {
        if engine.is_resident_gpu_active()
            || engine.layers.is_empty()
            || engine.layers.len() != engine.main_layers
        {
            return Err(CoreError::Unsupported(
                "Qwen4 stateful CPU eval session unavailable when host layers were moved to GPU-resident session (open with open_with_mode_strict_cpu, TV_QWEN4_CPU_REF=1, or StreamingExperts32Gb)",
            ));
        }
        let layer_states = engine.init_layer_states();
        if layer_states.len() != engine.main_layers {
            return Err(CoreError::InvalidLayout(
                "Qwen4 stateful CPU eval session layer state count mismatch",
            ));
        }
        Ok(Self {
            engine,
            layer_states,
            next_pos: 0,
        })
    }

    /// Resets KV caches, DeltaNet recurrent/conv states, and PLE history back to position 0.
    pub fn reset(&mut self) {
        self.layer_states = self.engine.init_layer_states();
        self.next_pos = 0;
    }

    /// Returns the next expected sequence position.
    #[must_use]
    pub const fn next_pos(&self) -> usize {
        self.next_pos
    }

    /// Executes one stateful token step at `pos`, preserving all recurrent/KV/conv/PLE state
    /// across calls and returning exact per-layer routing, `final_hidden` (post final norm),
    /// and optional `lm_logits` (computed ONLY when `need_logits == true`).
    pub fn step_token_observed(
        &mut self,
        token: TokenId,
        pos: usize,
        need_logits: bool,
    ) -> CoreResult<Qwen4ObservedStep> {
        Ok(self
            .step_token_observed_with_traces(token, pos, need_logits)?
            .0)
    }

    pub(crate) fn step_token_observed_with_traces(
        &mut self,
        token: TokenId,
        pos: usize,
        need_logits: bool,
    ) -> CoreResult<(Qwen4ObservedStep, Vec<Qwen4MoeLayerTrace>)> {
        let mut traces = Vec::with_capacity(self.engine.main_layers);
        let out = self.engine.forward_token_compose_hidden_traced(
            token,
            pos,
            &mut self.layer_states,
            need_logits,
            Some(&mut traces),
        )?;
        if traces.len() != self.engine.main_layers || traces.is_empty() {
            return Err(CoreError::InvalidLayout(
                "Qwen4 stateful eval step returned unexpected layer trace count",
            ));
        }
        let layer_routes: Vec<Qwen4ObservedLayerRoute> = traces
            .iter()
            .map(|tr| {
                let expert_ids: Vec<usize> = tr
                    .selected_expert_ids
                    .iter()
                    .map(|&id| id as usize)
                    .collect();
                let expert_contributions: Vec<f32> = tr
                    .selected_expert_weights
                    .iter()
                    .zip(tr.expert_output_l2_norms.iter())
                    .map(|(&w, &l2)| w.abs() * l2)
                    .collect();
                Qwen4ObservedLayerRoute {
                    layer_idx: tr.layer_idx,
                    expert_ids,
                    router_weights: tr.selected_expert_weights.clone(),
                    expert_contributions,
                    router_margin_gap: tr.router_margin_gap,
                    layer_hidden_norm: tr.layer_hidden_norm,
                }
            })
            .collect();
        self.next_pos = pos.saturating_add(1);
        let step = Qwen4ObservedStep {
            pos,
            token,
            layer_routes,
            final_hidden: out.post_mix_norm,
            lm_logits: out.logits,
        };
        Ok((step, traces))
    }
}

#[derive(Clone)]
pub(crate) enum Qwen4LayerRuntimeState {
    DeltaNet {
        state: Vec<f32>,
        conv_state: Option<CausalConv1dState>,
        ple_state: Option<PleState>,
    },
    GqaKv {
        k_cache: Vec<Vec<f32>>,
        v_cache: Vec<Vec<f32>>,
        ple_state: Option<PleState>,
    },
}

pub(crate) fn derive_hc_stream_count(reader: &ShardedGgufReader, hidden_dim: usize) -> usize {
    let metadata = reader.metadata();
    for key in [
        "qwen4exp.hyper_connection.count",
        "qwen4exp.hc.stream_count",
        "qwen4exp.hyper_connection_streams",
        "qwen4exp.num_hc_streams",
    ] {
        if let Some(val) = metadata.get(key) {
            let n = match val {
                GgufValue::U8(v) => usize::from(*v),
                GgufValue::U16(v) => usize::from(*v),
                GgufValue::U32(v) => *v as usize,
                GgufValue::I32(v) if *v > 0 => *v as usize,
                GgufValue::U64(v) => usize::try_from(*v).unwrap_or(0),
                _ => 0,
            };
            if n > 0 && n <= 16 {
                return n;
            }
        }
    }
    if let Some(loc) = reader.tensor_info("output_hc.weight") {
        if let Some(&n) = loc.dims.first() {
            if n > 0 && n <= 16 {
                return n;
            }
        }
    }
    if hidden_dim > 0 {
        let ratio_from_dim = |total: usize| -> Option<usize> {
            if total >= hidden_dim && total % hidden_dim == 0 {
                let s = total / hidden_dim;
                if s > 0 && s <= 16 {
                    return Some(s);
                }
            }
            None
        };
        for name in [
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "blk.0.hc_attn_norm.weight",
        ] {
            if let Some(loc) = reader.tensor_info(name) {
                if let Some(&total) = loc.dims.first() {
                    if let Some(s) = ratio_from_dim(total) {
                        return s;
                    }
                }
            }
        }
        if let Some(loc) = reader.tensor_info("output_hc_up.weight") {
            if let Some(&total) = loc.dims.get(1) {
                if let Some(s) = ratio_from_dim(total) {
                    return s;
                }
            }
        }
        for name in reader.tensor_names() {
            let Some(rest) = name.strip_prefix("blk.") else {
                continue;
            };
            let Some((_, suffix)) = rest.split_once('.') else {
                continue;
            };
            let Some(loc) = reader.tensor_info(name) else {
                continue;
            };
            let candidate_total = match suffix {
                "hc_attn_norm.weight"
                | "hc_ffn_norm.weight"
                | "hc_attn_down_inject.weight"
                | "hc_ffn_down_inject.weight"
                | "hc_attn_down.weight"
                | "hc_ffn_down.weight"
                | "hc_attn_inject.weight"
                | "hc_ffn_inject.weight" => loc.dims.first().copied(),
                "hc_attn_up.weight" | "hc_ffn_up.weight" => loc.dims.get(1).copied(),
                _ => None,
            };
            if let Some(total) = candidate_total {
                if let Some(s) = ratio_from_dim(total) {
                    return s;
                }
            }
        }
    }
    for name in reader.tensor_names() {
        let is_legacy = name.ends_with(".attn_hc_in.weight")
            || name.ends_with(".attn_hc_out.weight")
            || name.ends_with(".ffn_hc_in.weight")
            || name.ends_with(".ffn_hc_out.weight");
        if is_legacy {
            if let Some(loc) = reader.tensor_info(name) {
                if let Some(&n) = loc.dims.first() {
                    if n > 0 && n <= 16 {
                        return n;
                    }
                }
            }
        }
    }
    1
}

pub(crate) fn read_optional_1d_f32(
    reader: &ShardedGgufReader,
    name: &str,
) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(reader.read_tensor_f32(name)?))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_qwen4_layer(
    reader: &ShardedGgufReader,
    layer_idx: usize,
    hidden_dim: usize,
    hc_streams: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    ple_config: Option<&PleConfig>,
    ple_row_elems: usize,
    memory_mode: Qwen4MemoryMode,
    degraded_warnings: &mut Vec<String>,
) -> CoreResult<Qwen4LayerWeights> {
    load_qwen4_layer_checked(
        reader,
        layer_idx,
        hidden_dim,
        hc_streams,
        num_q_heads,
        num_kv_heads,
        head_dim,
        ple_config,
        ple_row_elems,
        memory_mode,
        false,
        degraded_warnings,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_qwen4_layer_checked(
    reader: &ShardedGgufReader,
    layer_idx: usize,
    hidden_dim: usize,
    hc_streams: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    ple_config: Option<&PleConfig>,
    ple_row_elems: usize,
    memory_mode: Qwen4MemoryMode,
    strict: bool,
    degraded_warnings: &mut Vec<String>,
) -> CoreResult<Qwen4LayerWeights> {
    let prefix = format!("blk.{layer_idx}");
    let strict_missing_err = |tensor_name: String, expected: &str| {
        CoreError::compose(tensvode_core_error::ComposeDiagnostic::new(
            tensvode_core_error::ComposeErrorCode::WeightDigest,
            "",
            Some(prefix.clone()),
            Some(tensor_name),
            expected,
            "missing",
            "restore missing Qwen4 HC/GDN/norm tensor before strict load",
        ))
    };

    let attn_norm_opt = read_optional_1d_f32(reader, &format!("{prefix}.attn_norm.weight"))?;
    let ffn_norm_opt = read_optional_1d_f32(reader, &format!("{prefix}.ffn_norm.weight"))?.or(
        read_optional_1d_f32(reader, &format!("{prefix}.post_attention_norm.weight"))?,
    );
    let attn_norm = attn_norm_opt
        .clone()
        .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);
    let ffn_norm = ffn_norm_opt
        .clone()
        .unwrap_or_else(|| vec![1.0_f32; hidden_dim]);

    let attn_hc_in = read_optional_1d_f32(reader, &format!("{prefix}.attn_hc_in.weight"))?;
    let attn_hc_out = read_optional_1d_f32(reader, &format!("{prefix}.attn_hc_out.weight"))?;
    let ffn_hc_in = read_optional_1d_f32(reader, &format!("{prefix}.ffn_hc_in.weight"))?;
    let ffn_hc_out = read_optional_1d_f32(reader, &format!("{prefix}.ffn_hc_out.weight"))?;

    let hc_attn = match HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_attn") {
        Ok(w) => w,
        Err(err) if strict => return Err(err),
        Err(err) => {
            degraded_warnings.push(format!("degraded_hc_layer {prefix} hc_attn: {err}"));
            None
        }
    };
    let hc_ffn = match HcModuleWeights::try_from_reader_layer(reader, &prefix, "hc_ffn") {
        Ok(w) => w,
        Err(err) if strict => return Err(err),
        Err(err) => {
            degraded_warnings.push(format!("degraded_hc_layer {prefix} hc_ffn: {err}"));
            None
        }
    };
    let has_full_hc_model = reader.tensor_info("output_hc_norm.weight").is_some()
        || reader.tensor_info("output_hc_down.weight").is_some()
        || reader.tensor_info("output_hc_up.weight").is_some()
        || hc_attn.is_some()
        || hc_ffn.is_some();
    if has_full_hc_model && hc_attn.is_none() {
        let name = format!("{prefix}.hc_attn_norm.weight");
        if strict {
            return Err(strict_missing_err(name, "complete hc_attn HC module"));
        }
        degraded_warnings.push(format!(
            "degraded_hc_layer {prefix}: missing {name} (falling back to uniform stream mix + unit norm)"
        ));
    }
    if has_full_hc_model && hc_ffn.is_none() {
        let name = format!("{prefix}.hc_ffn_norm.weight");
        if strict {
            return Err(strict_missing_err(name, "complete hc_ffn HC module"));
        }
        degraded_warnings.push(format!(
            "degraded_hc_layer {prefix}: missing {name} (falling back to uniform stream mix + unit norm)"
        ));
    }
    let hc_dim = hc_streams.max(1).saturating_mul(hidden_dim);
    let ple = match ple_config {
        Some(cfg) if cfg.is_ple_layer(layer_idx) => {
            let expected_ple_in = cfg.n_heads.saturating_mul(if ple_row_elems > 0 {
                ple_row_elems
            } else {
                cfg.head_dim
            });
            match PleLayerWeights::from_reader_strict(
                reader,
                layer_idx,
                cfg.conv_kernel,
                cfg.ngram_size,
                expected_ple_in,
                hidden_dim,
                hc_dim,
            ) {
                Ok(w) => Some(w),
                Err(err) if strict => return Err(err),
                Err(err) => {
                    degraded_warnings.push(format!("degraded_ple_layer blk.{layer_idx}: {err}"));
                    None
                }
            }
        }
        _ => None,
    };

    let is_deltanet = reader
        .tensor_info(&format!("{prefix}.ssm_out.weight"))
        .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_qkv_gate.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_qkv.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_in.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_ba.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_beta_alpha.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_alpha.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_beta.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_conv1d.weight"))
            .is_some()
        || reader.tensor_info(&format!("{prefix}.ssm_a")).is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_dt.bias"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.ssm_norm.weight"))
            .is_some();

    let has_gqa = reader
        .tensor_info(&format!("{prefix}.attn_q.weight"))
        .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_k.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_v.weight"))
            .is_some()
        || reader
            .tensor_info(&format!("{prefix}.attn_output.weight"))
            .is_some();

    if !has_full_hc_model && (is_deltanet || has_gqa) {
        if attn_norm_opt.is_none() {
            let name = format!("{prefix}.attn_norm.weight");
            if strict {
                return Err(strict_missing_err(name, "1D [hidden_dim] attn_norm"));
            }
            degraded_warnings.push(format!(
                "degraded_norm {prefix}: missing {name} (defaulting to unit weights)"
            ));
        }
        if ffn_norm_opt.is_none() {
            let name = format!("{prefix}.ffn_norm.weight");
            if strict {
                return Err(strict_missing_err(name, "1D [hidden_dim] ffn_norm"));
            }
            degraded_warnings.push(format!(
                "degraded_norm {prefix}: missing {name} (defaulting to unit weights)"
            ));
        }
    }

    let mixer = if is_deltanet {
        let (qkv_proj, fused_qkv_gate) = if let Some(m) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_qkv_gate.weight"))?
        {
            (m, true)
        } else if let Some(m) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_qkv.weight"))?
        {
            (m, false)
        } else {
            (
                QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ssm_in.weight"))?,
                false,
            )
        };
        let gate_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_gate.weight"))?;
        let beta_alpha_proj =
            match QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ssm_ba.weight"))?
            {
                Some(m) => Some(m),
                None => QuantizedGgmlMatrix::try_from_reader(
                    reader,
                    &format!("{prefix}.ssm_beta_alpha.weight"),
                )?,
            };
        let alpha_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ssm_alpha.weight"))?;
        let beta_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ssm_beta.weight"))?;
        let conv_name = format!("{prefix}.ssm_conv1d.weight");
        let ssm_conv_kernel = reader
            .tensor_info(&conv_name)
            .and_then(|loc| loc.dims.first().copied())
            .unwrap_or(0);
        let ssm_conv1d = read_optional_1d_f32(reader, &conv_name)?;
        let ssm_a = read_optional_1d_f32(reader, &format!("{prefix}.ssm_a"))?;
        let ssm_dt_bias = read_optional_1d_f32(reader, &format!("{prefix}.ssm_dt.bias"))?;
        let ssm_norm = read_optional_1d_f32(reader, &format!("{prefix}.ssm_norm.weight"))?;
        let ssm_out =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ssm_out.weight"))?;

        if !fused_qkv_gate && gate_proj.is_none() {
            let name = format!("{prefix}.attn_gate.weight");
            if strict {
                return Err(strict_missing_err(
                    name,
                    "2D [hidden_dim, v_total] GDN gate",
                ));
            }
            degraded_warnings.push(format!(
                "degraded_gdn_layer {prefix}: missing {name} (z defaults to 0.0 -> gate=0.5)"
            ));
        }
        let has_beta_alpha =
            beta_alpha_proj.is_some() || (alpha_proj.is_some() && beta_proj.is_some());
        if !has_beta_alpha {
            let missing_name = if alpha_proj.is_some() {
                format!("{prefix}.ssm_beta.weight")
            } else if beta_proj.is_some() {
                format!("{prefix}.ssm_alpha.weight")
            } else {
                format!("{prefix}.ssm_ba.weight")
            };
            if strict {
                return Err(strict_missing_err(
                    missing_name,
                    "2D [hidden_dim, 2*num_v_heads] ssm_ba (or split ssm_alpha + ssm_beta)",
                ));
            }
            degraded_warnings.push(format!(
                "degraded_gdn_layer {prefix}: missing {missing_name} (falling back to alpha=0.0, beta=0.1)"
            ));
        }
        if ssm_norm.is_none() {
            let name = format!("{prefix}.ssm_norm.weight");
            if strict {
                return Err(strict_missing_err(name, "1D [v_dim] or [v_total] ssm_norm"));
            }
            degraded_warnings.push(format!(
                "degraded_gdn_layer {prefix}: missing {name} (post-recurrence RMSNorm skipped)"
            ));
        }
        let require_conv_decay = has_full_hc_model
            || fused_qkv_gate
            || beta_alpha_proj.is_some()
            || ssm_conv1d.is_some()
            || ssm_a.is_some()
            || ssm_dt_bias.is_some()
            || reader.metadata().keys().any(|k| {
                k.starts_with("qwen4exp.ssm.")
                    || k.starts_with("qwen35.ssm.")
                    || k.starts_with("qwen35moe.ssm.")
            });
        if ssm_conv1d.is_none() || ssm_a.is_none() || ssm_dt_bias.is_none() {
            let missing_conv_decay = if ssm_conv1d.is_none() {
                conv_name.clone()
            } else if ssm_a.is_none() {
                format!("{prefix}.ssm_a")
            } else {
                format!("{prefix}.ssm_dt.bias")
            };
            if strict && require_conv_decay {
                return Err(strict_missing_err(
                    missing_conv_decay,
                    "required GDN conv1d/decay tensor (ssm_conv1d.weight, ssm_a, ssm_dt.bias)",
                ));
            }
            degraded_warnings.push(format!(
                "degraded_gdn_layer {prefix}: {missing_conv_decay} absent (identity conv pass-through / sigmoid(alpha) decay)"
            ));
        }

        let v_total = ssm_out.in_dim;
        let num_v_heads = beta_alpha_proj
            .as_ref()
            .map(|m| (m.out_dim / 2).max(1))
            .or_else(|| alpha_proj.as_ref().map(|m| m.out_dim.max(1)))
            .or_else(|| ssm_a.as_ref().map(|v| v.len().max(1)))
            .unwrap_or(num_q_heads)
            .max(1);
        let v_dim = (v_total / num_v_heads).max(1);
        let qk_total = if fused_qkv_gate {
            qkv_proj.out_dim.saturating_sub(2 * v_total)
        } else {
            qkv_proj.out_dim.saturating_sub(v_total)
        };
        let num_k_heads = if qk_total >= 2 * v_dim && qk_total % (2 * v_dim) == 0 {
            (qk_total / (2 * v_dim)).min(num_v_heads).max(1)
        } else {
            num_kv_heads.min(num_v_heads).max(1)
        };
        let k_dim = if qk_total >= 2 * num_k_heads {
            (qk_total / (2 * num_k_heads)).max(1)
        } else {
            v_dim
        };

        Qwen4MixerWeights::GatedDeltaNet(DeltaNetLayerWeights {
            qkv_proj,
            fused_qkv_gate,
            gate_proj,
            beta_alpha_proj,
            alpha_proj,
            beta_proj,
            ssm_conv1d,
            ssm_conv_kernel,
            ssm_a,
            ssm_dt_bias,
            ssm_norm,
            ssm_out,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
        })
    } else if has_gqa {
        let q_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_q.weight"))?;
        let k_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_k.weight"))?;
        let v_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_v.weight"))?;
        let o_proj =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.attn_output.weight"))?;
        let gate_proj =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.attn_gate.weight"))?;
        let q_norm = read_optional_1d_f32(reader, &format!("{prefix}.attn_q_norm.weight"))?;
        let k_norm = read_optional_1d_f32(reader, &format!("{prefix}.attn_k_norm.weight"))?;
        let fused_q_gate = q_proj.out_dim == 2 * num_q_heads * head_dim;

        Qwen4MixerWeights::PartialRopeGqa(PartialRopeGqaWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            gate_proj,
            q_norm,
            k_norm,
            fused_q_gate,
        })
    } else if strict {
        Qwen4MixerWeights::MoeOnlyBypass
    } else {
        return Err(CoreError::ArtifactCorrupted(
            "qwen4exp layer missing attention / DeltaNet mixer tensors",
        ));
    };

    let is_dense_ffn = !strict
        && reader
            .tensor_info(&format!("{prefix}.ffn_gate_inp.weight"))
            .is_none()
        && reader
            .tensor_info(&format!("{prefix}.ffn_gate.weight"))
            .is_some();

    let (moe, dense_ffn) = if is_dense_ffn {
        let gate_proj =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ffn_gate.weight"))?;
        let up_proj = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ffn_up.weight"))?;
        let down_proj =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ffn_down.weight"))?;
        if gate_proj.in_dim != hidden_dim
            || up_proj.in_dim != hidden_dim
            || gate_proj.out_dim != up_proj.out_dim
            || down_proj.in_dim != gate_proj.out_dim
            || down_proj.out_dim != hidden_dim
        {
            return Err(CoreError::InvalidLayout(
                "dense SwiGLU FFN tensor dimension mismatch",
            ));
        }
        (
            Qwen4MoeWeights::empty_dense_placeholder(),
            Some(Qwen4DenseFfnWeights {
                gate_proj,
                up_proj,
                down_proj,
            }),
        )
    } else {
        let router =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ffn_gate_inp.weight"))?;
        let gate_exps = load_moe_slab(
            reader,
            &format!("{prefix}.ffn_gate_exps.weight"),
            memory_mode,
            "qwen4exp layer missing ffn_gate_exps.weight",
        )?;
        let up_exps = load_moe_slab(
            reader,
            &format!("{prefix}.ffn_up_exps.weight"),
            memory_mode,
            "qwen4exp layer missing ffn_up_exps.weight",
        )?;
        let down_exps = load_moe_slab(
            reader,
            &format!("{prefix}.ffn_down_exps.weight"),
            memory_mode,
            "qwen4exp layer missing ffn_down_exps.weight",
        )?;

        let shared_gate = QuantizedGgmlMatrix::try_from_reader(
            reader,
            &format!("{prefix}.ffn_gate_shexp.weight"),
        )?;
        let shared_up =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ffn_up_shexp.weight"))?;
        let shared_down = QuantizedGgmlMatrix::try_from_reader(
            reader,
            &format!("{prefix}.ffn_down_shexp.weight"),
        )?;
        let shared_gate_inp =
            read_optional_1d_f32(reader, &format!("{prefix}.ffn_gate_inp_shexp.weight"))?;

        if strict {
            let (Some(sg), Some(su), Some(sd), Some(sgi)) = (
                shared_gate.as_ref(),
                shared_up.as_ref(),
                shared_down.as_ref(),
                shared_gate_inp.as_ref(),
            ) else {
                return Err(CoreError::ArtifactCorrupted(
                    "strict qwen4exp layer missing required shared expert component(s)",
                ));
            };
            if sg.in_dim != hidden_dim
                || su.in_dim != hidden_dim
                || sg.out_dim != su.out_dim
                || sd.in_dim != sg.out_dim
                || sd.out_dim != hidden_dim
                || sgi.len() != hidden_dim
            {
                return Err(CoreError::InvalidLayout(
                    "strict qwen4exp shared expert or ffn_gate_inp_shexp dimension mismatch",
                ));
            }
        }
        (
            Qwen4MoeWeights {
                router,
                gate_exps,
                up_exps,
                down_exps,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_inp,
            },
            None,
        )
    };

    Ok(Qwen4LayerWeights {
        attn_norm,
        ffn_norm,
        attn_hc_in,
        attn_hc_out,
        ffn_hc_in,
        ffn_hc_out,
        hc_attn,
        hc_ffn,
        ple,
        mixer,
        moe,
        dense_ffn,
    })
}

pub(super) fn run_dense_swiglu_ffn(
    dense: &Qwen4DenseFfnWeights,
    x: &[f32],
    layer_idx: usize,
    trace_out: Option<&mut Qwen4MoeLayerTrace>,
) -> CoreResult<Vec<f32>> {
    let g = matvec_quantized(&dense.gate_proj, x)?;
    let u = matvec_quantized(&dense.up_proj, x)?;
    let act: Vec<f32> = g
        .iter()
        .zip(u.iter())
        .map(|(&gv, &uv)| silu_f32(gv) * uv)
        .collect();
    let out = matvec_quantized(&dense.down_proj, &act)?;
    if let Some(tr) = trace_out {
        tr.layer_idx = layer_idx;
        tr.layer_output = out.clone();
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_gated_deltanet_layer(
    dn: &DeltaNetLayerWeights,
    x: &[f32],
    state: &mut [f32],
    conv_state: Option<&mut CausalConv1dState>,
    rms_eps: f32,
    silu_gate: bool,
    grouped_k_heads: bool,
) -> CoreResult<Vec<f32>> {
    let qkv = matvec_quantized(&dn.qkv_proj, x)?;
    let k_total = dn.num_k_heads * dn.k_dim;
    let v_total = dn.num_v_heads * dn.v_dim;
    let conv_channels = 2 * k_total + v_total;
    if qkv.len() < conv_channels {
        return Err(CoreError::InvalidLayout(
            "Gated DeltaNet qkv projection smaller than required Q+K+V dimensions",
        ));
    }

    let z = if dn.fused_qkv_gate && qkv.len() >= conv_channels + v_total {
        qkv[conv_channels..conv_channels + v_total].to_vec()
    } else if let Some(gp) = &dn.gate_proj {
        matvec_quantized(gp, x)?
    } else {
        vec![0.0_f32; v_total]
    };

    let qkv_conv = match (&dn.ssm_conv1d, conv_state) {
        (Some(conv_w), Some(cs)) => cs.step_and_silu(&qkv[..conv_channels], conv_w)?,
        _ => qkv[..conv_channels].to_vec(),
    };

    let mut q = qkv_conv[..k_total].to_vec();
    let mut k = qkv_conv[k_total..2 * k_total].to_vec();
    let v = &qkv_conv[2 * k_total..conv_channels];

    // L2-normalize Q and K per key head for recurrent stability.
    for kh in 0..dn.num_k_heads {
        let base = kh * dn.k_dim;
        l2_normalize_in_place(&mut q[base..base + dn.k_dim], rms_eps);
        l2_normalize_in_place(&mut k[base..base + dn.k_dim], rms_eps);
    }

    let (alpha_raw, beta): (Vec<f32>, Vec<f32>) = if let Some(ba_proj) = &dn.beta_alpha_proj {
        let ba = matvec_quantized(ba_proj, x)?;
        let n_vh = dn.num_v_heads;
        let b_vec: Vec<f32> = (0..n_vh)
            .map(|vh| sigmoid_f32(ba.get(vh).copied().unwrap_or(0.0)))
            .collect();
        let a_vec: Vec<f32> = (0..n_vh)
            .map(|vh| ba.get(n_vh + vh).copied().unwrap_or(0.0))
            .collect();
        (a_vec, b_vec)
    } else {
        let a_vec: Vec<f32> = match &dn.alpha_proj {
            Some(ap) => matvec_quantized(ap, x)?,
            None => vec![0.0_f32; dn.num_v_heads],
        };
        let b_vec: Vec<f32> = match &dn.beta_proj {
            Some(bp) => matvec_quantized(bp, x)?
                .into_iter()
                .map(sigmoid_f32)
                .collect(),
            None => vec![0.1_f32; dn.num_v_heads],
        };
        (a_vec, b_vec)
    };

    let decay: Vec<f32> = if let Some(ssm_a) = &dn.ssm_a {
        (0..dn.num_v_heads)
            .map(|vh| {
                let a_in = alpha_raw.get(vh).copied().unwrap_or(0.0)
                    + dn.ssm_dt_bias
                        .as_ref()
                        .and_then(|d| d.get(vh).copied())
                        .unwrap_or(0.0);
                let softplus = if a_in > 20.0 {
                    a_in
                } else {
                    (1.0_f32 + a_in.exp()).ln()
                };
                let a_neg = ssm_a.get(vh).copied().unwrap_or(-1.0);
                (softplus * a_neg).exp()
            })
            .collect()
    } else {
        alpha_raw.into_iter().map(sigmoid_f32).collect()
    };

    let y = if silu_gate || grouped_k_heads {
        run_qwen35_deltanet_recurrence(
            &q,
            &k,
            v,
            &z,
            &decay,
            &beta,
            dn.ssm_norm.as_deref(),
            state,
            dn.num_k_heads,
            dn.num_v_heads,
            dn.k_dim,
            dn.v_dim,
            rms_eps,
            silu_gate,
            grouped_k_heads,
        )
    } else {
        run_deltanet_recurrence(
            &q,
            &k,
            v,
            &z,
            &decay,
            &beta,
            dn.ssm_norm.as_deref(),
            state,
            dn.num_k_heads,
            dn.num_v_heads,
            dn.k_dim,
            dn.v_dim,
            rms_eps,
        )
    };

    matvec_quantized(&dn.ssm_out, &y)
}

#[allow(clippy::too_many_arguments)]
fn run_qwen35_deltanet_recurrence(
    q_norm: &[f32],
    k_norm: &[f32],
    v: &[f32],
    z: &[f32],
    decay: &[f32],
    beta: &[f32],
    ssm_norm: Option<&[f32]>,
    state: &mut [f32],
    num_k_heads: usize,
    num_v_heads: usize,
    k_dim: usize,
    v_dim: usize,
    rms_eps: f32,
    silu_gate: bool,
    grouped_k_heads: bool,
) -> Vec<f32> {
    let q_scale = 1.0_f32 / (k_dim.max(1) as f32).sqrt();
    let ratio = (num_v_heads / num_k_heads.max(1)).max(1);
    let mut y = vec![0.0_f32; num_v_heads * v_dim];

    for vh in 0..num_v_heads {
        let kh = if grouped_k_heads {
            (vh / ratio).min(num_k_heads.saturating_sub(1))
        } else {
            vh % num_k_heads.max(1)
        };
        let q_h = &q_norm[kh * k_dim..(kh + 1) * k_dim];
        let k_h = &k_norm[kh * k_dim..(kh + 1) * k_dim];
        let v_base = vh * v_dim;
        let s_base = vh * k_dim * v_dim;
        let d_val = decay.get(vh).copied().unwrap_or(0.9);
        let b_val = beta.get(vh).copied().unwrap_or(0.1);

        let s_slice = &mut state[s_base..s_base + k_dim * v_dim];
        for sv in s_slice.iter_mut() {
            *sv *= d_val;
        }
        for j in 0..v_dim {
            let mut pred = 0.0_f32;
            for i in 0..k_dim {
                pred = s_slice[i * v_dim + j].mul_add(k_h[i], pred);
            }
            let delta = b_val * (v[v_base + j] - pred);
            let mut out_acc = 0.0_f32;
            for i in 0..k_dim {
                let idx = i * v_dim + j;
                let s_new = k_h[i].mul_add(delta, s_slice[idx]);
                s_slice[idx] = s_new;
                out_acc = s_new.mul_add(q_h[i] * q_scale, out_acc);
            }
            y[v_base + j] = out_acc;
        }
        if let Some(norm_w) = ssm_norm {
            if norm_w.len() == v_dim {
                let normed = rms_norm_f32(&y[v_base..v_base + v_dim], norm_w, rms_eps);
                y[v_base..v_base + v_dim].copy_from_slice(&normed);
            }
        }
        for j in 0..v_dim {
            let zv = z.get(v_base + j).copied().unwrap_or(0.0);
            let g = if silu_gate {
                silu_f32(zv)
            } else {
                sigmoid_f32(zv)
            };
            y[v_base + j] *= g;
        }
    }
    if let Some(norm_w) = ssm_norm {
        if norm_w.len() == y.len() && norm_w.len() != v_dim {
            y = rms_norm_f32(&y, norm_w, rms_eps);
        }
    }
    y
}

fn apply_partial_rope_neox(
    x: &[f32],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
) -> Vec<f32> {
    let mut out = x.to_vec();
    let half_rot = rotary_dim / 2;
    let inv_rotary = 1.0_f32 / (rotary_dim.max(1) as f32);
    let pos_f = pos as f32;
    for h in 0..num_heads {
        let base = h * head_dim;
        for d in 0..half_rot {
            let inv_freq = rope_theta.powf(-((2 * d) as f32) * inv_rotary);
            let angle = pos_f * inv_freq;
            let (sn, cs) = angle.sin_cos();
            let x0 = x[base + d];
            let x1 = x[base + d + half_rot];
            out[base + d] = x0 * cs - x1 * sn;
            out[base + d + half_rot] = x1 * cs + x0 * sn;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_partial_rope_gqa_layer(
    gqa: &PartialRopeGqaWeights,
    x: &[f32],
    pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    rope_neox: bool,
    rms_eps: f32,
    k_cache: &mut Vec<Vec<f32>>,
    v_cache: &mut Vec<Vec<f32>>,
) -> CoreResult<Vec<f32>> {
    let q_raw = matvec_quantized(&gqa.q_proj, x)?;
    let q_total = num_q_heads * head_dim;
    let (mut q, fused_gate) = if gqa.fused_q_gate && q_raw.len() == 2 * q_total {
        let mut q_part = vec![0.0_f32; q_total];
        let mut g_part = vec![0.0_f32; q_total];
        for h in 0..num_q_heads {
            let src = h * 2 * head_dim;
            let dst = h * head_dim;
            q_part[dst..dst + head_dim].copy_from_slice(&q_raw[src..src + head_dim]);
            g_part[dst..dst + head_dim].copy_from_slice(&q_raw[src + head_dim..src + 2 * head_dim]);
        }
        (q_part, Some(g_part))
    } else {
        (q_raw, None)
    };

    let mut k = matvec_quantized(&gqa.k_proj, x)?;
    let v = matvec_quantized(&gqa.v_proj, x)?;

    if let Some(qn) = &gqa.q_norm {
        apply_per_head_rmsnorm(&mut q, num_q_heads, head_dim, qn, rms_eps);
    }
    if let Some(kn) = &gqa.k_norm {
        apply_per_head_rmsnorm(&mut k, num_kv_heads, head_dim, kn, rms_eps);
    }

    let (q_rot, k_rot) = if rope_neox {
        (
            apply_partial_rope_neox(&q, pos, num_q_heads, head_dim, rotary_dim, rope_theta),
            apply_partial_rope_neox(&k, pos, num_kv_heads, head_dim, rotary_dim, rope_theta),
        )
    } else {
        (
            apply_partial_rope(&q, pos, num_q_heads, head_dim, rotary_dim, rope_theta)?,
            apply_partial_rope(&k, pos, num_kv_heads, head_dim, rotary_dim, rope_theta)?,
        )
    };

    k_cache.push(k_rot);
    v_cache.push(v);

    let seq_len = k_cache.len();
    let group_size = (num_q_heads / num_kv_heads).max(1);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut ctx = vec![0.0_f32; q_total];

    for qh in 0..num_q_heads {
        let kvh = (qh / group_size).min(num_kv_heads.saturating_sub(1));
        let q_head = &q_rot[qh * head_dim..(qh + 1) * head_dim];
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f32::NEG_INFINITY;
        for k_step in k_cache.iter() {
            let k_head = &k_step[kvh * head_dim..(kvh + 1) * head_dim];
            let s = dot_f32(q_head, k_head) * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }
        let mut denom = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        let dst = &mut ctx[qh * head_dim..(qh + 1) * head_dim];
        for (t, &prob_unnorm) in scores.iter().enumerate() {
            let prob = prob_unnorm * inv_denom;
            let v_head = &v_cache[t][kvh * head_dim..(kvh + 1) * head_dim];
            for (o, &vv) in dst.iter_mut().zip(v_head.iter()) {
                *o = prob.mul_add(vv, *o);
            }
        }
    }

    let gate = match fused_gate {
        Some(g) => Some(g),
        None => match &gqa.gate_proj {
            Some(gp) => Some(matvec_quantized(gp, x)?),
            None => None,
        },
    };
    if let Some(g_vec) = gate {
        for (c, &gv) in ctx.iter_mut().zip(g_vec.iter()) {
            *c *= sigmoid_f32(gv);
        }
    }

    matvec_quantized(&gqa.o_proj, &ctx)
}

pub(crate) fn rms_norm_f32(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv_rms * weight.get(i).copied().unwrap_or(1.0))
        .collect()
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
pub(crate) fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f32, |acc, (&x, &y)| x.mul_add(y, acc))
}

pub(crate) fn argmax_logits(logits: &[f32]) -> TokenId {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    TokenId(best_idx as u32)
}
