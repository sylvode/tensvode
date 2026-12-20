//! Strict, fail-closed HuggingFace SafeTensors loader for `thinkingmachines/Inkling-2-Mini`
//! causal parameters: `sconv` (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`), `attn_sink_proj`,
//! `gate_attn`, `wr_du`, `q_l2_clip`, `rel_l2_clip`, `rel_logits_proj` (transposed from
//! `[d_rel, rel_extent]` to `[rel_extent, d_rel]`), `attn_res.{attn_queries,mlp_queries,output_query}`,
//! `middle_cycle_cross_pass_{queries,kv_queries}`, and `controllers.{attn,k,v,mlp}.*`.
//!
//! Zero silent fallback: any missing required tensor or shape mismatch returns
//! `CoreError::ArtifactCorrupted`.

use std::collections::HashSet;

use tensvode_core_error::{CoreError, CoreResult};

use crate::inkling2_fused_decode::{
    Inkling2CausalGlobalParams, Inkling2CausalLayerParams, Inkling2LoopControllerParams,
    Inkling2LoopLayerParams,
};
use crate::inkling2_native_bridge::Inkling2TopologySpec;

/// Exact causal hyperparameters parsed from `config.json` (`text_config` or root).
#[derive(Clone, Debug)]
pub(crate) struct HfInkling2CausalConfig {
    pub d_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
    pub use_gate_bias: bool,
    pub local_layer_ids: Option<HashSet<usize>>,
}

impl HfInkling2CausalConfig {
    /// Parses exact causal hyperparameters from HF `config.json` bytes.
    pub(crate) fn from_hf_config_json(cfg_bytes: &[u8]) -> CoreResult<Self> {
        let root: serde_json::Value = serde_json::from_slice(cfg_bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("invalid Inkling-2 config.json"))?;
        let text = root.get("text_config").unwrap_or(&root);

        let d_rel = text
            .get("d_rel")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(16) as usize;
        let rel_extent = text
            .get("rel_extent")
            .and_then(serde_json::Value::as_u64)
            .or_else(|| {
                text.get("sliding_window_size")
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(1024) as usize;
        let qk_clip = text
            .get("qk_l2_clip_threshold")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(22.627_416_997_969_522) as f32;
        let rel_clip = text
            .get("rel_l2_clip_threshold")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(8.0) as f32;
        let log_scale_floor = text
            .get("log_scaling_n_floor")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(8192) as usize;
        let log_scale_alpha = text
            .get("log_scaling_alpha")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.1) as f32;
        let situ_beta = text
            .get("mlp_gate_softcap")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(4.0) as f32;
        let situ_linear_beta = text
            .get("mlp_up_softcap")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(25.0) as f32;
        let final_logit_softcapping = text
            .get("final_logit_softcapping")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(30.0) as f32;
        let use_gate_bias = text
            .get("use_gate_bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let local_layer_ids = text
            .get("local_layer_ids")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_u64)
                    .map(|v| v as usize)
                    .collect::<HashSet<usize>>()
            });

        if d_rel == 0 || rel_extent == 0 {
            return Err(CoreError::ArtifactCorrupted(
                "Inkling-2 config.json has invalid zero d_rel or rel_extent",
            ));
        }

        Ok(Self {
            d_rel,
            rel_extent,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            situ_beta,
            situ_linear_beta,
            final_logit_softcapping,
            use_gate_bias,
            local_layer_ids,
        })
    }

    #[must_use]
    pub(crate) fn is_layer_swa(&self, spec: &Inkling2TopologySpec, layer_idx: usize) -> bool {
        if let Some(ref locals) = self.local_layer_ids {
            locals.contains(&layer_idx)
        } else {
            let block = spec.attn_res_block_size.max(1);
            (layer_idx + 1) % block != 0
        }
    }
}

/// Transposes HF `rel_logits_proj.proj` from `[d_rel, rel_extent]` row-major into
/// `[rel_extent, d_rel]` row-major (`dist * d_rel + d`) matching `Inkling2GgufEngine`.
pub fn transpose_rel_bias_drel_by_extent(
    raw: &[f32],
    d_rel: usize,
    rel_extent: usize,
) -> CoreResult<Vec<f32>> {
    let expected = d_rel
        .checked_mul(rel_extent)
        .ok_or(CoreError::ArtifactCorrupted("rel_bias size overflow"))?;
    if raw.len() != expected {
        return Err(CoreError::ArtifactCorrupted(
            "Inkling-2 rel_logits_proj.proj element count mismatch",
        ));
    }
    let mut out = vec![0.0_f32; expected];
    for d in 0..d_rel {
        let row = &raw[d * rel_extent..(d + 1) * rel_extent];
        for (dist, &v) in row.iter().enumerate() {
            out[dist * d_rel + d] = v;
        }
    }
    Ok(out)
}

fn require_tensor_len<F>(
    read_tensor: &F,
    candidates: &[String],
    expected_len: usize,
    err_msg: &'static str,
) -> CoreResult<Vec<f32>>
where
    F: Fn(&str) -> CoreResult<Option<Vec<f32>>>,
{
    for name in candidates {
        if let Some(v) = read_tensor(name)? {
            if v.len() != expected_len {
                return Err(CoreError::ArtifactCorrupted(err_msg));
            }
            return Ok(v);
        }
    }
    Err(CoreError::ArtifactCorrupted(err_msg))
}

fn optional_tensor_len<F>(
    read_tensor: &F,
    candidates: &[String],
    expected_len: usize,
    err_msg: &'static str,
) -> CoreResult<Option<Vec<f32>>>
where
    F: Fn(&str) -> CoreResult<Option<Vec<f32>>>,
{
    for name in candidates {
        if let Some(v) = read_tensor(name)? {
            if v.len() != expected_len {
                return Err(CoreError::ArtifactCorrupted(err_msg));
            }
            return Ok(Some(v));
        }
    }
    Ok(None)
}

/// Strictly loads and validates per-layer norms, router bias, and full causal attention/conv/AttnRes
/// parameters from HuggingFace SafeTensors. Fails closed if any required tensor is absent.
#[allow(clippy::type_complexity)]
pub(crate) fn load_hf_layer_norms_and_causal<F>(
    read_tensor: &F,
    spec: &Inkling2TopologySpec,
    hf_cfg: &HfInkling2CausalConfig,
    layer_idx: usize,
) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>, Inkling2CausalLayerParams)>
where
    F: Fn(&str) -> CoreResult<Option<Vec<f32>>>,
{
    let h = spec.hidden_size;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    let n_head = spec.num_attention_heads;
    let n_conv = spec.sconv_kernel_size.max(1);
    let d_rel = hf_cfg.d_rel;
    let is_swa = hf_cfg.is_layer_swa(spec, layer_idx);
    let p = format!("model.llm.layers.{layer_idx}");

    let attn_q_inp_norm = optional_tensor_len(
        read_tensor,
        &[
            format!("{p}.q_input_norm.weight"),
            format!("{p}.attn_q_inp_norm.weight"),
            format!("{p}.attn.q_norm.weight"),
        ],
        h,
        "Inkling-2 q_input_norm shape mismatch",
    )?;
    let attn_k_inp_norm = optional_tensor_len(
        read_tensor,
        &[
            format!("{p}.k_input_norm.weight"),
            format!("{p}.attn_k_inp_norm.weight"),
            format!("{p}.attn.k_norm.weight"),
        ],
        h,
        "Inkling-2 k_input_norm shape mismatch",
    )?;
    let attn_v_inp_norm = optional_tensor_len(
        read_tensor,
        &[
            format!("{p}.v_input_norm.weight"),
            format!("{p}.attn_v_inp_norm.weight"),
            format!("{p}.attn.v_norm.weight"),
        ],
        h,
        "Inkling-2 v_input_norm shape mismatch",
    )?;
    let attn_norm = if is_swa {
        require_tensor_len(
            read_tensor,
            &[format!("{p}.attn_norm.weight")],
            h,
            "missing or invalid Inkling-2 SWA attn_norm.weight",
        )?
    } else {
        match optional_tensor_len(
            read_tensor,
            &[format!("{p}.attn_norm.weight")],
            h,
            "Inkling-2 attn_norm.weight shape mismatch",
        )? {
            Some(v) => v,
            None => {
                if let Some(ref qn) = attn_q_inp_norm
                    && attn_k_inp_norm.is_some()
                    && attn_v_inp_norm.is_some()
                {
                    qn.clone()
                } else {
                    return Err(CoreError::ArtifactCorrupted(
                        "missing required Inkling-2 global q/k/v_input_norm.weight",
                    ));
                }
            }
        }
    };

    let mlp_norm = require_tensor_len(
        read_tensor,
        &[format!("{p}.mlp_norm.weight")],
        h,
        "missing or invalid Inkling-2 mlp_norm.weight",
    )?;

    let router_bias = if hf_cfg.use_gate_bias {
        require_tensor_len(
            read_tensor,
            &[format!("{p}.mlp.gate.bias")],
            spec.n_routed_experts,
            "missing or invalid Inkling-2 mlp.gate.bias",
        )?
    } else {
        optional_tensor_len(
            read_tensor,
            &[format!("{p}.mlp.gate.bias")],
            spec.n_routed_experts,
            "invalid Inkling-2 mlp.gate.bias shape",
        )?
        .unwrap_or_else(|| vec![0.0_f32; spec.n_routed_experts])
    };

    // HF `model.llm.attn_res.attn_queries.{l-1}` is 0-indexed for layers l >= 1
    // (global layers have shape [3, h]; local SWA layers have shape [h]).
    let attn_res_query = if layer_idx == 0 {
        None
    } else {
        let exp_len = if is_swa { h } else { 3 * h };
        let q = require_tensor_len(
            read_tensor,
            &[
                format!("model.llm.attn_res.attn_queries.{}", layer_idx - 1),
                format!("{p}.attn_res_query.weight"),
            ],
            exp_len,
            "missing or invalid Inkling-2 attn_res.attn_queries tensor",
        )?;
        Some(q)
    };

    let ffn_res_query = require_tensor_len(
        read_tensor,
        &[
            format!("model.llm.attn_res.mlp_queries.{layer_idx}"),
            format!("{p}.ffn_res_query.weight"),
        ],
        h,
        "missing or invalid Inkling-2 attn_res.mlp_queries tensor",
    )?;

    let n_head_kv = spec.num_key_value_heads.max(1);
    let (attn_k_conv, attn_v_conv, attn_k_conv_proj, attn_v_conv_proj) = if is_swa {
        let kc = require_tensor_len(
            read_tensor,
            &[
                format!("{p}.attn.k_sconv.weight"),
                format!("{p}.attn.k_conv.weight"),
            ],
            kv_dim * n_conv,
            "missing or invalid Inkling-2 SWA attn.k_sconv.weight",
        )?;
        let vc = require_tensor_len(
            read_tensor,
            &[
                format!("{p}.attn.v_sconv.weight"),
                format!("{p}.attn.v_conv.weight"),
            ],
            kv_dim * n_conv,
            "missing or invalid Inkling-2 SWA attn.v_sconv.weight",
        )?;
        (kc, vc, None, None)
    } else {
        // Global layers store static_w as [n_conv, kv_dim] in lag-0..lag-(n_conv-1) order
        // plus dynamic tap projections weight_proj [n_head_kv * n_conv, h].
        let kc = if let Some(raw_k) = optional_tensor_len(
            read_tensor,
            &[format!("{p}.attn.k_sconv.static_w")],
            n_conv * kv_dim,
            "Inkling-2 global attn.k_sconv.static_w shape mismatch",
        )? {
            transpose_and_reverse_static_sconv(&raw_k, n_conv, kv_dim)?
        } else {
            require_tensor_len(
                read_tensor,
                &[
                    format!("{p}.attn.k_sconv.weight"),
                    format!("{p}.attn.k_conv.weight"),
                ],
                kv_dim * n_conv,
                "missing or invalid Inkling-2 global attn.k_sconv.static_w",
            )?
        };
        let vc = if let Some(raw_v) = optional_tensor_len(
            read_tensor,
            &[format!("{p}.attn.v_sconv.static_w")],
            n_conv * kv_dim,
            "Inkling-2 global attn.v_sconv.static_w shape mismatch",
        )? {
            transpose_and_reverse_static_sconv(&raw_v, n_conv, kv_dim)?
        } else {
            require_tensor_len(
                read_tensor,
                &[
                    format!("{p}.attn.v_sconv.weight"),
                    format!("{p}.attn.v_conv.weight"),
                ],
                kv_dim * n_conv,
                "missing or invalid Inkling-2 global attn.v_sconv.static_w",
            )?
        };
        let kp = require_tensor_len(
            read_tensor,
            &[
                format!("{p}.attn.k_sconv.weight_proj"),
                format!("{p}.attn_k_conv_proj.weight"),
            ],
            n_head_kv * n_conv * h,
            "missing or invalid Inkling-2 global attn.k_sconv.weight_proj",
        )?;
        let vp = require_tensor_len(
            read_tensor,
            &[
                format!("{p}.attn.v_sconv.weight_proj"),
                format!("{p}.attn_v_conv_proj.weight"),
            ],
            n_head_kv * n_conv * h,
            "missing or invalid Inkling-2 global attn.v_sconv.weight_proj",
        )?;
        (kc, vc, Some(kp), Some(vp))
    };
    let attn_post_conv = require_tensor_len(
        read_tensor,
        &[
            format!("{p}.attn_sconv.weight"),
            format!("{p}.attn.post_conv.weight"),
        ],
        h * n_conv,
        "missing or invalid Inkling-2 attn_sconv.weight",
    )?;
    let ffn_post_conv = require_tensor_len(
        read_tensor,
        &[
            format!("{p}.mlp_sconv.weight"),
            format!("{p}.mlp.post_conv.weight"),
        ],
        h * n_conv,
        "missing or invalid Inkling-2 mlp_sconv.weight",
    )?;
    let attn_sink_proj = require_tensor_len(
        read_tensor,
        &[
            format!("{p}.attn.attn_sink_proj.weight"),
            format!("{p}.attn.sink_proj.weight"),
        ],
        n_head * h,
        "missing or invalid Inkling-2 attn.attn_sink_proj.weight",
    )?;
    let attn_gate_proj = Some(require_tensor_len(
        read_tensor,
        &[
            format!("{p}.attn.gate_attn.weight"),
            format!("{p}.attn.wgate.weight"),
        ],
        q_dim * h,
        "missing or invalid Inkling-2 attn.gate_attn.weight",
    )?);
    let attn_rel_proj = Some(require_tensor_len(
        read_tensor,
        &[
            format!("{p}.attn.wr_du.weight"),
            format!("{p}.attn.rel_proj.weight"),
        ],
        n_head * d_rel * h,
        "missing or invalid Inkling-2 attn.wr_du.weight",
    )?);
    let attn_q_clip = require_tensor_len(
        read_tensor,
        &[
            format!("{p}.attn.q_l2_clip.scale"),
            format!("{p}.attn.q_clip.weight"),
        ],
        q_dim,
        "missing or invalid Inkling-2 attn.q_l2_clip.scale",
    )?;
    let attn_rel_clip = require_tensor_len(
        read_tensor,
        &[
            format!("{p}.attn.rel_l2_clip.scale"),
            format!("{p}.attn.rel_clip.weight"),
        ],
        n_head * d_rel,
        "missing or invalid Inkling-2 attn.rel_l2_clip.scale",
    )?;

    let raw_rel_proj = read_tensor(&format!("{p}.attn.rel_logits_proj.proj"))?.ok_or(
        CoreError::ArtifactCorrupted("missing Inkling-2 attn.rel_logits_proj.proj"),
    )?;
    if raw_rel_proj.is_empty() || !raw_rel_proj.len().is_multiple_of(d_rel) {
        return Err(CoreError::ArtifactCorrupted(
            "Inkling-2 attn.rel_logits_proj.proj length not divisible by d_rel",
        ));
    }
    let rel_extent = raw_rel_proj.len() / d_rel;
    if hf_cfg.rel_extent > 0 && rel_extent != hf_cfg.rel_extent {
        return Err(CoreError::ArtifactCorrupted(
            "Inkling-2 attn.rel_logits_proj.proj rel_extent does not match config.json",
        ));
    }
    let attn_rel_bias = transpose_rel_bias_drel_by_extent(&raw_rel_proj, d_rel, rel_extent)?;

    Ok((
        attn_norm,
        mlp_norm,
        router_bias,
        Inkling2CausalLayerParams {
            is_swa,
            rel_extent,
            attn_res_query,
            ffn_res_query,
            attn_q_inp_norm,
            attn_k_inp_norm,
            attn_v_inp_norm,
            attn_k_conv,
            attn_v_conv,
            attn_k_conv_proj,
            attn_v_conv_proj,
            attn_post_conv,
            ffn_post_conv,
            attn_sink_proj,
            attn_gate_proj,
            attn_rel_proj,
            attn_q_clip,
            attn_rel_clip,
            attn_rel_bias,
        },
    ))
}

/// Strictly loads and validates global causal parameters (`embed_norm`, `attn_res.output_query`,
/// `middle_cycle_cross_pass_{queries,kv_queries}`, and `controllers.{attn,k,v,mlp}.*`) from HF
/// SafeTensors. Fails closed if any required tensor is missing or mismatched.
pub(crate) fn load_hf_causal_global<F>(
    read_tensor: &F,
    spec: &Inkling2TopologySpec,
    hf_cfg: &HfInkling2CausalConfig,
    loaded_layers: usize,
) -> CoreResult<Inkling2CausalGlobalParams>
where
    F: Fn(&str) -> CoreResult<Option<Vec<f32>>>,
{
    let h = spec.hidden_size;
    let rank = spec.gate_rank;
    let start = spec.loop_start.min(loaded_layers);
    let end = spec.loop_end.min(loaded_layers);
    let core_len = end.saturating_sub(start);

    let embed_norm = require_tensor_len(
        read_tensor,
        &[
            "model.llm.embed_norm.weight".to_string(),
            "model.llm.tok_embeddings_norm.weight".to_string(),
        ],
        h,
        "missing or invalid Inkling-2 model.llm.embed_norm.weight",
    )?;
    let output_res_query = require_tensor_len(
        read_tensor,
        &[
            "model.llm.attn_res.output_query".to_string(),
            "model.llm.output_res_query.weight".to_string(),
        ],
        h,
        "missing or invalid Inkling-2 model.llm.attn_res.output_query",
    )?;

    let mut loop_layers = Vec::with_capacity(core_len);
    if core_len > 0 {
        let full_core_len = spec.loop_end.saturating_sub(spec.loop_start);
        let expected_q_len = 2 * full_core_len * h;
        let cp_queries = require_tensor_len(
            read_tensor,
            &["model.llm.middle_cycle_cross_pass_queries".to_string()],
            expected_q_len,
            "missing or invalid Inkling-2 model.llm.middle_cycle_cross_pass_queries",
        )?;
        let cp_kv_queries = require_tensor_len(
            read_tensor,
            &["model.llm.middle_cycle_cross_pass_kv_queries".to_string()],
            expected_q_len,
            "missing or invalid Inkling-2 model.llm.middle_cycle_cross_pass_kv_queries",
        )?;

        let ctrl_names = ["attn", "k", "v", "mlp"];
        for idx in 0..core_len {
            let l = start + idx;
            let mut msg_query = Vec::with_capacity(4 * h);
            // Order `[q, k, v, ffn]` matching `Inkling2GgufEngine::open` & `run_causal_layer`.
            let q_off = (2 * idx) * h;
            let ffn_off = (2 * idx + 1) * h;
            let k_off = (2 * idx) * h;
            let v_off = (2 * idx + 1) * h;
            msg_query.extend_from_slice(&cp_queries[q_off..q_off + h]);
            msg_query.extend_from_slice(&cp_kv_queries[k_off..k_off + h]);
            msg_query.extend_from_slice(&cp_kv_queries[v_off..v_off + h]);
            msg_query.extend_from_slice(&cp_queries[ffn_off..ffn_off + h]);

            let mut ctrls_vec = Vec::with_capacity(4);
            for cname in ctrl_names {
                let cp = format!("model.llm.layers.{l}.controllers.{cname}");
                let ctrl_down = require_tensor_len(
                    read_tensor,
                    &[format!("{cp}.down_weight")],
                    rank * 2 * h,
                    "missing or invalid Inkling-2 controller down_weight",
                )?;
                let ctrl_gain = require_tensor_len(
                    read_tensor,
                    &[format!("{cp}.gain_weight")],
                    h * rank,
                    "missing or invalid Inkling-2 controller gain_weight",
                )?;
                let ctrl_forget = require_tensor_len(
                    read_tensor,
                    &[format!("{cp}.forget_weight")],
                    h * rank,
                    "missing or invalid Inkling-2 controller forget_weight",
                )?;
                ctrls_vec.push(Inkling2LoopControllerParams {
                    rank,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
            let ctrls: [Inkling2LoopControllerParams; 4] = ctrls_vec
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 Inkling-2 loop controllers"))?;
            loop_layers.push(Inkling2LoopLayerParams { msg_query, ctrls });
        }
    }

    Ok(Inkling2CausalGlobalParams {
        embed_norm,
        output_res_query,
        loop_layers,
        qk_clip: hf_cfg.qk_clip,
        relative_length: hf_cfg.d_rel,
        relative_clip: hf_cfg.rel_clip,
        log_scale_floor: hf_cfg.log_scale_floor,
        log_scale_alpha: hf_cfg.log_scale_alpha,
        situ_beta: hf_cfg.situ_beta,
        situ_linear_beta: hf_cfg.situ_linear_beta,
        final_logit_softcapping: hf_cfg.final_logit_softcapping,
    })
}

/// De-interleaves HuggingFace `Inkling-2` `mlp.experts.w13_weight` rows from even/odd interleaved
/// `[gate_0, up_0, gate_1, up_1, ...]` into canonical split `[gate_0..gate_{inter-1}; up_0..up_{inter-1}]`
/// matching GGUF `ffn_gate_up_exps`, `Inkling2CausalDecodeSession`, and `tv_ink2_moe_g32_situ_w13`.
#[must_use]
pub fn deinterleave_hf_w13_gate_up(raw: &[f32], inter: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 2 * inter * hidden];
    for j in 0..inter {
        let g_src = (2 * j) * hidden;
        let u_src = (2 * j + 1) * hidden;
        let g_dst = j * hidden;
        let u_dst = (inter + j) * hidden;
        out[g_dst..g_dst + hidden].copy_from_slice(&raw[g_src..g_src + hidden]);
        out[u_dst..u_dst + hidden].copy_from_slice(&raw[u_src..u_src + hidden]);
    }
    out
}

/// Converts global-layer HF `static_w` `[n_conv, kv_dim]` (lag 0 at row 0 -> lag `n_conv-1` at
/// last row) into chronological `[kv_dim, n_conv]` matching `CausalShortConvBuf::step`.
pub fn transpose_and_reverse_static_sconv(
    raw: &[f32],
    n_conv: usize,
    kv_dim: usize,
) -> CoreResult<Vec<f32>> {
    if n_conv == 0 || kv_dim == 0 || raw.len() != n_conv * kv_dim {
        return Err(CoreError::ArtifactCorrupted(
            "invalid Inkling-2 static_w dimensions for transpose+reverse",
        ));
    }
    let mut out = vec![0.0_f32; kv_dim * n_conv];
    for c in 0..kv_dim {
        for k in 0..n_conv {
            let lag = n_conv - 1 - k;
            out[c * n_conv + k] = raw[lag * kv_dim + c];
        }
    }
    Ok(out)
}

pub(crate) fn encode_causal_global_params(buf: &mut Vec<u8>, g: &Inkling2CausalGlobalParams) {
    write_f32_slice(buf, &g.embed_norm);
    write_f32_slice(buf, &g.output_res_query);
    buf.extend_from_slice(&g.qk_clip.to_le_bytes());
    buf.extend_from_slice(&(g.relative_length as u32).to_le_bytes());
    buf.extend_from_slice(&g.relative_clip.to_le_bytes());
    buf.extend_from_slice(&(g.log_scale_floor as u32).to_le_bytes());
    buf.extend_from_slice(&g.log_scale_alpha.to_le_bytes());
    buf.extend_from_slice(&g.situ_beta.to_le_bytes());
    buf.extend_from_slice(&g.situ_linear_beta.to_le_bytes());
    buf.extend_from_slice(&g.final_logit_softcapping.to_le_bytes());
    buf.extend_from_slice(&(g.loop_layers.len() as u32).to_le_bytes());
    for lw in &g.loop_layers {
        write_f32_slice(buf, &lw.msg_query);
        for c in &lw.ctrls {
            buf.extend_from_slice(&(c.rank as u32).to_le_bytes());
            write_f32_slice(buf, &c.ctrl_down);
            write_f32_slice(buf, &c.ctrl_gain);
            write_f32_slice(buf, &c.ctrl_forget);
        }
    }
}

pub(crate) fn decode_causal_global_params(
    raw: &[u8],
    cur: &mut usize,
) -> CoreResult<Inkling2CausalGlobalParams> {
    let embed_norm = read_f32_vec(raw, cur)?;
    let output_res_query = read_f32_vec(raw, cur)?;
    let qk_clip = read_f32(raw, cur)?;
    let relative_length = read_u32(raw, cur)? as usize;
    let relative_clip = read_f32(raw, cur)?;
    let log_scale_floor = read_u32(raw, cur)? as usize;
    let log_scale_alpha = read_f32(raw, cur)?;
    let situ_beta = read_f32(raw, cur)?;
    let situ_linear_beta = read_f32(raw, cur)?;
    let final_logit_softcapping = read_f32(raw, cur)?;
    let n_loop = read_u32(raw, cur)? as usize;
    let mut loop_layers = Vec::with_capacity(n_loop);
    for _ in 0..n_loop {
        let msg_query = read_f32_vec(raw, cur)?;
        let mut ctrls_v = Vec::with_capacity(4);
        for _ in 0..4 {
            let rank = read_u32(raw, cur)? as usize;
            let ctrl_down = read_f32_vec(raw, cur)?;
            let ctrl_gain = read_f32_vec(raw, cur)?;
            let ctrl_forget = read_f32_vec(raw, cur)?;
            ctrls_v.push(Inkling2LoopControllerParams {
                rank,
                ctrl_down,
                ctrl_gain,
                ctrl_forget,
            });
        }
        let ctrls: [Inkling2LoopControllerParams; 4] = ctrls_v.try_into().map_err(|_| {
            CoreError::ArtifactCorrupted("expected 4 loop controllers in causal TVQPACK payload")
        })?;
        loop_layers.push(Inkling2LoopLayerParams { msg_query, ctrls });
    }
    Ok(Inkling2CausalGlobalParams {
        embed_norm,
        output_res_query,
        loop_layers,
        qk_clip,
        relative_length,
        relative_clip,
        log_scale_floor,
        log_scale_alpha,
        situ_beta,
        situ_linear_beta,
        final_logit_softcapping,
    })
}

pub(crate) fn encode_causal_layer_params(buf: &mut Vec<u8>, cp: &Inkling2CausalLayerParams) {
    buf.push(u8::from(cp.is_swa));
    buf.extend_from_slice(&(cp.rel_extent as u32).to_le_bytes());
    write_opt_f32_slice(buf, cp.attn_res_query.as_deref());
    write_f32_slice(buf, &cp.ffn_res_query);
    write_opt_f32_slice(buf, cp.attn_q_inp_norm.as_deref());
    write_opt_f32_slice(buf, cp.attn_k_inp_norm.as_deref());
    write_opt_f32_slice(buf, cp.attn_v_inp_norm.as_deref());
    write_f32_slice(buf, &cp.attn_k_conv);
    write_f32_slice(buf, &cp.attn_v_conv);
    write_f32_slice(buf, &cp.attn_post_conv);
    write_f32_slice(buf, &cp.ffn_post_conv);
    write_f32_slice(buf, &cp.attn_sink_proj);
    write_opt_f32_slice(buf, cp.attn_gate_proj.as_deref());
    write_opt_f32_slice(buf, cp.attn_rel_proj.as_deref());
    write_f32_slice(buf, &cp.attn_q_clip);
    write_f32_slice(buf, &cp.attn_rel_clip);
    write_f32_slice(buf, &cp.attn_rel_bias);
    write_opt_f32_slice(buf, cp.attn_k_conv_proj.as_deref());
    write_opt_f32_slice(buf, cp.attn_v_conv_proj.as_deref());
}

pub(crate) fn decode_causal_layer_params(
    raw: &[u8],
    cur: &mut usize,
    payload_ver: u32,
) -> CoreResult<Inkling2CausalLayerParams> {
    let is_swa = read_u8(raw, cur)? != 0;
    let rel_extent = read_u32(raw, cur)? as usize;
    let attn_res_query = read_opt_f32_vec(raw, cur)?;
    let ffn_res_query = read_f32_vec(raw, cur)?;
    let attn_q_inp_norm = read_opt_f32_vec(raw, cur)?;
    let attn_k_inp_norm = read_opt_f32_vec(raw, cur)?;
    let attn_v_inp_norm = read_opt_f32_vec(raw, cur)?;
    let attn_k_conv = read_f32_vec(raw, cur)?;
    let attn_v_conv = read_f32_vec(raw, cur)?;
    let attn_post_conv = read_f32_vec(raw, cur)?;
    let ffn_post_conv = read_f32_vec(raw, cur)?;
    let attn_sink_proj = read_f32_vec(raw, cur)?;
    let attn_gate_proj = read_opt_f32_vec(raw, cur)?;
    let attn_rel_proj = read_opt_f32_vec(raw, cur)?;
    let attn_q_clip = read_f32_vec(raw, cur)?;
    let attn_rel_clip = read_f32_vec(raw, cur)?;
    let attn_rel_bias = read_f32_vec(raw, cur)?;
    let (attn_k_conv_proj, attn_v_conv_proj) = if payload_ver >= 4 {
        (read_opt_f32_vec(raw, cur)?, read_opt_f32_vec(raw, cur)?)
    } else {
        (None, None)
    };
    Ok(Inkling2CausalLayerParams {
        is_swa,
        rel_extent,
        attn_res_query,
        ffn_res_query,
        attn_q_inp_norm,
        attn_k_inp_norm,
        attn_v_inp_norm,
        attn_k_conv,
        attn_v_conv,
        attn_k_conv_proj,
        attn_v_conv_proj,
        attn_post_conv,
        ffn_post_conv,
        attn_sink_proj,
        attn_gate_proj,
        attn_rel_proj,
        attn_q_clip,
        attn_rel_clip,
        attn_rel_bias,
    })
}

fn write_f32_slice(buf: &mut Vec<u8>, vals: &[f32]) {
    buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_opt_f32_slice(buf: &mut Vec<u8>, opt: Option<&[f32]>) {
    match opt {
        Some(vals) => {
            buf.push(1);
            write_f32_slice(buf, vals);
        }
        None => buf.push(0),
    }
}

fn read_u8(raw: &[u8], cur: &mut usize) -> CoreResult<u8> {
    let b = *raw
        .get(*cur)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading u8"))?;
    *cur += 1;
    Ok(b)
}

fn read_u32(raw: &[u8], cur: &mut usize) -> CoreResult<u32> {
    let end = cur
        .checked_add(4)
        .ok_or(CoreError::ArtifactCorrupted("u32 cursor overflow"))?;
    let s = raw
        .get(*cur..end)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading u32"))?;
    *cur = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32(raw: &[u8], cur: &mut usize) -> CoreResult<f32> {
    let v = f32::from_bits(read_u32(raw, cur)?);
    if !v.is_finite() {
        return Err(CoreError::ArtifactCorrupted(
            "non-finite f32 in causal TVQPACK payload",
        ));
    }
    Ok(v)
}

fn read_f32_vec(raw: &[u8], cur: &mut usize) -> CoreResult<Vec<f32>> {
    let len = read_u32(raw, cur)? as usize;
    let bytes = len
        .checked_mul(4)
        .ok_or(CoreError::ArtifactCorrupted("f32 vec byte length overflow"))?;
    let end = cur
        .checked_add(bytes)
        .ok_or(CoreError::ArtifactCorrupted("f32 vec cursor overflow"))?;
    let slice = raw.get(*cur..end).ok_or(CoreError::ArtifactCorrupted(
        "unexpected EOF reading causal f32 vec",
    ))?;
    *cur = end;
    let mut out = Vec::with_capacity(len);
    for c in slice.chunks_exact(4) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if !v.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite f32 element in causal TVQPACK payload",
            ));
        }
        out.push(v);
    }
    Ok(out)
}

fn read_opt_f32_vec(raw: &[u8], cur: &mut usize) -> CoreResult<Option<Vec<f32>>> {
    if read_u8(raw, cur)? != 0 {
        Ok(Some(read_f32_vec(raw, cur)?))
    } else {
        Ok(None)
    }
}
