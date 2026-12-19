//! Per-family, per-layer strict preflight validation across all 10 supported model families
//! (`TV-13`, `TV-19`).
//!
//! Validates EVERY declared layer `0..num_layers` for required roles (attention/mixer tensors
//! respecting legitimate hybrid patterns such as Qwen4 DeltaNet+FullAttn and Nemotron-H
//! Mamba2/Attention/MoE/MLP, norms, FFN/MoE router + full `0..num_experts` coverage or 3D slab
//! covering all `num_experts`, embeddings & LM head with legitimate tied-embedding support,
//! tensor shapes/dtypes/payload bounds, and Qwen4 PLE completeness).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_loader_gguf::{ShardedGgufReader, ggml_tensor_byte_len};

use crate::family_auto_adapter::SupportedModelFamily;
use crate::qwen4_math::audit_qwen4_ple;
use crate::qwen4_surgery::{Qwen4HcGdnAudit, Qwen4HcMode, audit_qwen4_hc_and_gdn};

/// Normalized tensor metadata fed into per-family preflight validation.
#[derive(Clone, Debug)]
pub(crate) struct PreflightTensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype_label: String,
    pub byte_len: u64,
}

/// Complete context passed to [`validate_family_preflight`].
pub(crate) struct PreflightContext<'a> {
    pub family: SupportedModelFamily,
    pub is_gguf: bool,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub experts_per_tok: usize,
    pub hybrid_pattern: Option<&'a str>,
    pub tie_word_embeddings: Option<bool>,
    pub first_k_dense_replace: usize,
    pub moe_latent_size: Option<usize>,
    pub tensors: &'a [PreflightTensorInfo],
    pub gguf_reader: Option<&'a ShardedGgufReader>,
    pub payload_bounds_ok: bool,
}

/// Result of per-family, per-layer strict preflight validation.
#[derive(Clone, Debug, Default)]
pub(crate) struct PreflightOutcome {
    pub detected_router_layers: Vec<usize>,
    pub detected_expert_tensors: usize,
    pub detected_shared_expert_layers: usize,
    pub detected_gqa_layers: usize,
    pub warnings: Vec<String>,
    pub missing_tensors: Vec<String>,
}

use crate::family_preflight_layers::{
    StMoeNaming, TensorMap, check_1d_norm, check_2d_proj, push_missing, validate_dense_ffn_layer,
    validate_gguf_moe_layer, validate_gqa_attention_layer, validate_mla_attention_layer,
    validate_st_moe_layer,
};

/// Validates a single Nemotron-H layer according to its `hybrid_override_pattern` character
/// (`M` = Mamba2, `*`/`A` = Attention, `E` = Latent ReLU^2 MoE, `-` = Dense MLP).
#[allow(clippy::too_many_arguments)]
fn validate_nemotron_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    role_char: Option<char>,
    scope: &str,
    missing: &mut Vec<String>,
    gqa_layers: &mut BTreeSet<usize>,
    router_layers: &mut BTreeSet<usize>,
    expert_tensors: &mut usize,
) -> (bool, bool) {
    let h = ctx.hidden_size;
    let norm_candidates = if ctx.is_gguf {
        vec![format!("blk.{layer}.attn_norm.weight")]
    } else {
        vec![
            format!("backbone.layers.{layer}.norm.weight"),
            format!("model.layers.{layer}.input_layernorm.weight"),
        ]
    };
    let _ = check_1d_norm(tmap, &norm_candidates, h, scope, "norm", missing);

    let has_mamba = if ctx.is_gguf {
        tmap.contains_key(format!("blk.{layer}.ssm_in.weight").as_str())
            || tmap.contains_key(format!("blk.{layer}.ssm_out.weight").as_str())
    } else {
        tmap.contains_key(format!("backbone.layers.{layer}.mixer.in_proj.weight").as_str())
            || tmap.contains_key(format!("backbone.layers.{layer}.mixer.A_log").as_str())
    };
    let has_attn = if ctx.is_gguf {
        tmap.contains_key(format!("blk.{layer}.attn_q.weight").as_str())
            || tmap.contains_key(format!("blk.{layer}.attn_k.weight").as_str())
    } else {
        tmap.contains_key(format!("backbone.layers.{layer}.mixer.q_proj.weight").as_str())
            || tmap.contains_key(format!("backbone.layers.{layer}.mixer.k_proj.weight").as_str())
            || tmap.contains_key(format!("model.layers.{layer}.self_attn.q_proj.weight").as_str())
    };
    let has_moe = if ctx.is_gguf {
        tmap.contains_key(format!("blk.{layer}.ffn_gate_inp.weight").as_str())
            || tmap.contains_key(format!("blk.{layer}.ffn_up_exps.weight").as_str())
    } else {
        tmap.contains_key(format!("backbone.layers.{layer}.mixer.gate.weight").as_str())
            || tmap.contains_key(
                format!("backbone.layers.{layer}.mixer.fc1_latent_proj.weight").as_str(),
            )
    };
    let has_dense_mlp = if ctx.is_gguf {
        tmap.contains_key(format!("blk.{layer}.ffn_up.weight").as_str())
    } else {
        tmap.contains_key(format!("backbone.layers.{layer}.mixer.up_proj.weight").as_str())
    };

    let inferred_role = if has_mamba {
        Some('M')
    } else if has_attn {
        Some('*')
    } else if has_moe {
        Some('E')
    } else if has_dense_mlp {
        Some('-')
    } else {
        None
    };
    let effective_role = role_char.or(inferred_role);

    match effective_role {
        Some('M') => {
            if ctx.is_gguf {
                let _ = check_2d_proj(
                    tmap,
                    &format!("blk.{layer}.ssm_in.weight"),
                    true,
                    Some(h),
                    None,
                    scope,
                    "mamba2.ssm_in",
                    missing,
                );
                let _ = check_2d_proj(
                    tmap,
                    &format!("blk.{layer}.ssm_out.weight"),
                    true,
                    None,
                    Some(h),
                    scope,
                    "mamba2.ssm_out",
                    missing,
                );
            } else {
                let p = format!("backbone.layers.{layer}.mixer");
                let _ = check_2d_proj(
                    tmap,
                    &format!("{p}.in_proj.weight"),
                    false,
                    Some(h),
                    None,
                    scope,
                    "mamba2.in_proj",
                    missing,
                );
                let _ = check_2d_proj(
                    tmap,
                    &format!("{p}.out_proj.weight"),
                    false,
                    None,
                    Some(h),
                    scope,
                    "mamba2.out_proj",
                    missing,
                );
                let a_log = format!("{p}.A_log");
                if !tmap.contains_key(a_log.as_str()) {
                    push_missing(missing, scope, "mamba2.A_log", &a_log, "missing");
                }
            }
            (true, false)
        }
        Some('*') | Some('A') => {
            let attn_prefix = if tmap
                .contains_key(format!("model.layers.{layer}.self_attn.q_proj.weight").as_str())
            {
                format!("model.layers.{layer}.self_attn")
            } else {
                format!("backbone.layers.{layer}.mixer")
            };
            if validate_gqa_attention_layer(tmap, ctx, layer, &attn_prefix, scope, missing) {
                gqa_layers.insert(layer);
            }
            (true, false)
        }
        Some('E') => {
            let (ok, cnt) = if ctx.is_gguf {
                validate_gguf_moe_layer(tmap, ctx, layer, true, scope, missing)
            } else {
                validate_st_moe_layer(
                    tmap,
                    ctx,
                    layer,
                    StMoeNaming::NemotronLatent,
                    scope,
                    missing,
                )
            };
            *expert_tensors += cnt;
            if ok {
                router_layers.insert(layer);
            }
            (false, true)
        }
        Some('-') => {
            if ctx.is_gguf {
                let _ = check_2d_proj(
                    tmap,
                    &format!("blk.{layer}.ffn_up.weight"),
                    true,
                    Some(h),
                    None,
                    scope,
                    "mlp.up",
                    missing,
                );
                let _ = check_2d_proj(
                    tmap,
                    &format!("blk.{layer}.ffn_down.weight"),
                    true,
                    None,
                    Some(h),
                    scope,
                    "mlp.down",
                    missing,
                );
            } else {
                let p = format!("backbone.layers.{layer}.mixer");
                let _ = check_2d_proj(
                    tmap,
                    &format!("{p}.up_proj.weight"),
                    false,
                    Some(h),
                    None,
                    scope,
                    "mlp.up",
                    missing,
                );
                let _ = check_2d_proj(
                    tmap,
                    &format!("{p}.down_proj.weight"),
                    false,
                    None,
                    Some(h),
                    scope,
                    "mlp.down",
                    missing,
                );
            }
            (false, false)
        }
        other => {
            push_missing(
                missing,
                scope,
                "layer_role",
                &format!("backbone.layers.{layer}.mixer.*"),
                &format!("missing layer tensors or unknown hybrid pattern token {other:?}"),
            );
            (false, false)
        }
    }
}

/// Runs complete per-family, per-layer preflight validation over every declared layer
/// `0..ctx.num_layers` (`TV-13`, `TV-19`).
pub(crate) fn validate_family_preflight(ctx: &PreflightContext<'_>) -> PreflightOutcome {
    let mut out = PreflightOutcome::default();
    let mut tmap: TensorMap<'_> = BTreeMap::new();
    for t in ctx.tensors {
        if t.shape.is_empty() || t.shape.contains(&0) || t.byte_len == 0 || t.dtype_label.is_empty()
        {
            push_missing(
                &mut out.missing_tensors,
                "tensor",
                "layout",
                &t.name,
                &format!(
                    "invalid shape={:?} dtype={} byte_len={}",
                    t.shape, t.dtype_label, t.byte_len
                ),
            );
        }
        tmap.insert(t.name.as_str(), t);
    }

    if !ctx.payload_bounds_ok {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "shard_payload",
            "gguf_shards",
            "shard payload bounds failed strict verification",
        );
    }
    if ctx.family == SupportedModelFamily::Unknown {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "family",
            "model_type/architecture",
            "unrecognized model family",
        );
        return out;
    }
    if ctx.num_layers == 0 {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "num_layers",
            "num_hidden_layers/block_count",
            "declared layer count is 0",
        );
    }
    if ctx.hidden_size == 0 {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "hidden_size",
            "hidden_size/embedding_length",
            "declared hidden size is 0",
        );
    }

    // Verify GGML dtype + byte lengths on GGUF tensors.
    if let Some(reader) = ctx.gguf_reader {
        for name in reader.tensor_names() {
            if let Some(loc) = reader.tensor_info(name) {
                let valid = if loc.dims.is_empty() || loc.dims.contains(&0) {
                    false
                } else if let Ok(rb) = ggml_tensor_byte_len(loc.ggml_type, loc.dims[0]) {
                    loc.dims[1..]
                        .iter()
                        .copied()
                        .try_fold(rb, usize::checked_mul)
                        .is_some_and(|exp| exp == loc.byte_len)
                } else {
                    false
                };
                if !valid {
                    push_missing(
                        &mut out.missing_tensors,
                        "tensor",
                        "ggml_layout",
                        name,
                        &format!(
                            "corrupt GGML dtype={} dims={:?} byte_len={}",
                            loc.ggml_type, loc.dims, loc.byte_len
                        ),
                    );
                }
            }
        }
    }

    // 1. Global embedding check.
    let emb_candidates: Vec<&str> = if ctx.is_gguf {
        vec!["token_embd.weight"]
    } else if ctx.family == SupportedModelFamily::NemotronH {
        vec!["backbone.embeddings.weight", "model.embed_tokens.weight"]
    } else if ctx.family == SupportedModelFamily::Inkling2 {
        vec![
            "model.llm.embed.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ]
    } else {
        vec![
            "model.embed_tokens.weight",
            "embed_tokens.weight",
            "transformer.wte.weight",
        ]
    };
    let mut emb_valid = false;
    let mut found_emb_name: Option<&str> = None;
    for cand in &emb_candidates {
        if let Some(t) = tmap.get(cand) {
            found_emb_name = Some(*cand);
            let ok = if ctx.is_gguf {
                t.shape.len() == 2
                    && (ctx.hidden_size == 0 || t.shape[0] == ctx.hidden_size)
                    && (ctx.vocab_size == 0 || t.shape[1] == ctx.vocab_size)
            } else {
                t.shape.len() == 2
                    && (ctx.vocab_size == 0 || t.shape[0] == ctx.vocab_size)
                    && (ctx.hidden_size == 0 || t.shape[1] == ctx.hidden_size)
            };
            if ok {
                emb_valid = true;
            } else {
                push_missing(
                    &mut out.missing_tensors,
                    "global",
                    "embedding",
                    cand,
                    &format!(
                        "shape mismatch {:?} for hidden={} vocab={}",
                        t.shape, ctx.hidden_size, ctx.vocab_size
                    ),
                );
            }
            break;
        }
    }
    if found_emb_name.is_none() {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "embedding",
            emb_candidates[0],
            "missing",
        );
    }

    // 2. Global final norm check + canonical Qwen4 HC & GDN audit (`TV-13`).
    let qwen4_hc_gdn_audit: Option<Qwen4HcGdnAudit> =
        if ctx.is_gguf && ctx.family == SupportedModelFamily::Qwen4Exp {
            ctx.gguf_reader
                .map(|r| audit_qwen4_hc_and_gdn(r, ctx.num_layers, ctx.hidden_size))
        } else {
            None
        };
    let hc_streams = qwen4_hc_gdn_audit.as_ref().map_or(1, |a| a.hc_streams);
    let qwen4_global_norm_audited = qwen4_hc_gdn_audit
        .as_ref()
        .is_some_and(|a| a.hc_mode != Qwen4HcMode::Absent);
    if !qwen4_global_norm_audited {
        let norm_candidates: Vec<String> = if ctx.is_gguf {
            vec!["output_norm.weight".to_string()]
        } else if ctx.family == SupportedModelFamily::NemotronH {
            vec![
                "backbone.norm_f.weight".to_string(),
                "model.norm.weight".to_string(),
            ]
        } else if ctx.family == SupportedModelFamily::Inkling2 {
            vec![
                "model.llm.norm.weight".to_string(),
                "model.norm.weight".to_string(),
                "norm.weight".to_string(),
            ]
        } else {
            vec![
                "model.norm.weight".to_string(),
                "norm.weight".to_string(),
                "transformer.ln_f.weight".to_string(),
            ]
        };
        let _ = check_1d_norm(
            &tmap,
            &norm_candidates,
            ctx.hidden_size,
            "global",
            "final_norm",
            &mut out.missing_tensors,
        );
    }

    // 3. Global LM head check (respecting legitimate tied embeddings!).
    let lm_candidates: &[&str] = if ctx.is_gguf {
        &["output.weight"]
    } else if ctx.family == SupportedModelFamily::Inkling2 {
        &[
            "model.llm.unembed.weight",
            "lm_head.weight",
            "output.weight",
        ]
    } else {
        &["lm_head.weight", "output.weight"]
    };
    let found_lm = lm_candidates
        .iter()
        .find_map(|&n| tmap.get(n).map(|t| (n, *t)));
    match found_lm {
        Some((lm_name, t)) => {
            let ok = if ctx.is_gguf {
                t.shape.len() == 2
                    && (ctx.hidden_size == 0 || t.shape[0] == ctx.hidden_size)
                    && t.shape[1] > 0
                    && (ctx.vocab_size == 0
                        || t.shape[1] == ctx.vocab_size
                        || ctx.family == SupportedModelFamily::Inkling2)
            } else {
                t.shape.len() == 2
                    && (ctx.hidden_size == 0 || t.shape[1] == ctx.hidden_size)
                    && (ctx.vocab_size == 0 || t.shape[0] == ctx.vocab_size)
            };
            if !ok {
                push_missing(
                    &mut out.missing_tensors,
                    "global",
                    "lm_head",
                    lm_name,
                    &format!(
                        "shape mismatch {:?} for hidden={} vocab={}",
                        t.shape, ctx.hidden_size, ctx.vocab_size
                    ),
                );
            }
        }
        None => {
            let tied_allowed = if ctx.is_gguf {
                ctx.tie_word_embeddings != Some(false) && emb_valid
            } else {
                ctx.tie_word_embeddings == Some(true) && emb_valid
            };
            if !tied_allowed {
                push_missing(
                    &mut out.missing_tensors,
                    "global",
                    "lm_head",
                    lm_candidates[0],
                    "missing LM head and tie_word_embeddings is not enabled",
                );
            }
        }
    }

    // 4. Qwen4 GGUF canonical HC + GDN + PLE completeness audit (`TV-13`).
    if let Some(ref hc_gdn) = qwen4_hc_gdn_audit {
        for issue in &hc_gdn.issues {
            out.missing_tensors.push(issue.to_missing_entry());
        }
        out.warnings
            .extend(hc_gdn.degradation_notes.iter().cloned());
    }
    if ctx.family == SupportedModelFamily::Qwen4Exp
        && let Some(reader) = ctx.gguf_reader
    {
        let ple_audit = audit_qwen4_ple(
            reader,
            ctx.num_layers,
            ctx.hidden_size,
            hc_streams,
            ctx.vocab_size,
        );
        for issue in &ple_audit.issues {
            out.missing_tensors.push(issue.to_missing_entry());
        }
    }

    // 5. Per-layer validation across EVERY declared layer `0..ctx.num_layers`.
    let mut router_layers = BTreeSet::new();
    let mut shared_layers = BTreeSet::new();
    let mut gqa_layers = BTreeSet::new();
    let mut nemotron_any_mixer = false;
    let mut nemotron_any_moe = false;

    if ctx.family == SupportedModelFamily::NemotronH
        && let Some(pat) = ctx.hybrid_pattern
        && !pat.is_empty()
        && pat.chars().count() != ctx.num_layers
    {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "hybrid_override_pattern",
            "hybrid_override_pattern",
            &format!(
                "pattern length {} != num_layers {}",
                pat.chars().count(),
                ctx.num_layers
            ),
        );
    }

    for l in 0..ctx.num_layers {
        let scope = if ctx.is_gguf {
            format!("blk.{l}")
        } else {
            format!("layer.{l}")
        };

        // Shared expert count tracking + completeness check when present on a layer.
        let has_shared = if ctx.is_gguf {
            tmap.contains_key(format!("blk.{l}.ffn_gate_shexp.weight").as_str())
                || tmap.contains_key(format!("blk.{l}.ffn_up_shexp.weight").as_str())
                || tmap.contains_key(format!("blk.{l}.ffn_down_shexp.weight").as_str())
        } else {
            tmap.keys().any(|k| {
                (k.starts_with(&format!("model.layers.{l}."))
                    || k.starts_with(&format!("backbone.layers.{l}.")))
                    && k.contains("shared_expert")
            })
        };
        if has_shared {
            shared_layers.insert(l);
        }

        match ctx.family {
            SupportedModelFamily::Qwen2
            | SupportedModelFamily::Qwen35
            | SupportedModelFamily::Llama3
            | SupportedModelFamily::Mistral
            | SupportedModelFamily::Gemma4
            | SupportedModelFamily::Gemma3
            | SupportedModelFamily::HunYuanDense
            | SupportedModelFamily::SenseNovaLoop => {
                validate_standard_norms(
                    &tmap,
                    ctx.is_gguf,
                    l,
                    ctx.hidden_size,
                    &scope,
                    &mut out.missing_tensors,
                );
                let attn_prefix = format!("model.layers.{l}.self_attn");
                if validate_gqa_attention_layer(
                    &tmap,
                    ctx,
                    l,
                    &attn_prefix,
                    &scope,
                    &mut out.missing_tensors,
                ) {
                    gqa_layers.insert(l);
                }
                let _ = validate_dense_ffn_layer(&tmap, ctx, l, &scope, &mut out.missing_tensors);
            }
            SupportedModelFamily::DeepSeekV41Flash => {
                validate_ds41_layer(
                    &tmap,
                    ctx,
                    l,
                    &scope,
                    &mut out.missing_tensors,
                    &mut gqa_layers,
                    &mut router_layers,
                    &mut out.detected_expert_tensors,
                );
            }
            SupportedModelFamily::Mixtral => {
                validate_standard_norms(
                    &tmap,
                    ctx.is_gguf,
                    l,
                    ctx.hidden_size,
                    &scope,
                    &mut out.missing_tensors,
                );
                let attn_prefix = format!("model.layers.{l}.self_attn");
                if validate_gqa_attention_layer(
                    &tmap,
                    ctx,
                    l,
                    &attn_prefix,
                    &scope,
                    &mut out.missing_tensors,
                ) {
                    gqa_layers.insert(l);
                }
                let (ok, cnt) = if ctx.is_gguf {
                    validate_gguf_moe_layer(&tmap, ctx, l, false, &scope, &mut out.missing_tensors)
                } else {
                    validate_st_moe_layer(
                        &tmap,
                        ctx,
                        l,
                        StMoeNaming::Mixtral,
                        &scope,
                        &mut out.missing_tensors,
                    )
                };
                out.detected_expert_tensors += cnt;
                if ok {
                    router_layers.insert(l);
                }
            }
            SupportedModelFamily::Qwen3MoE => {
                validate_standard_norms(
                    &tmap,
                    ctx.is_gguf,
                    l,
                    ctx.hidden_size,
                    &scope,
                    &mut out.missing_tensors,
                );
                let attn_prefix = format!("model.layers.{l}.self_attn");
                if validate_gqa_attention_layer(
                    &tmap,
                    ctx,
                    l,
                    &attn_prefix,
                    &scope,
                    &mut out.missing_tensors,
                ) {
                    gqa_layers.insert(l);
                }
                let (ok, cnt) = if ctx.is_gguf {
                    validate_gguf_moe_layer(&tmap, ctx, l, false, &scope, &mut out.missing_tensors)
                } else {
                    validate_st_moe_layer(
                        &tmap,
                        ctx,
                        l,
                        StMoeNaming::StandardMlp,
                        &scope,
                        &mut out.missing_tensors,
                    )
                };
                out.detected_expert_tensors += cnt;
                if ok {
                    router_layers.insert(l);
                }
            }
            SupportedModelFamily::DeepSeekV3 => {
                validate_standard_norms(
                    &tmap,
                    ctx.is_gguf,
                    l,
                    ctx.hidden_size,
                    &scope,
                    &mut out.missing_tensors,
                );
                if validate_mla_attention_layer(&tmap, ctx, l, &scope, &mut out.missing_tensors) {
                    gqa_layers.insert(l);
                }
                if l < ctx.first_k_dense_replace {
                    let _ =
                        validate_dense_ffn_layer(&tmap, ctx, l, &scope, &mut out.missing_tensors);
                } else {
                    let (ok, cnt) = if ctx.is_gguf {
                        validate_gguf_moe_layer(
                            &tmap,
                            ctx,
                            l,
                            false,
                            &scope,
                            &mut out.missing_tensors,
                        )
                    } else {
                        validate_st_moe_layer(
                            &tmap,
                            ctx,
                            l,
                            StMoeNaming::StandardMlp,
                            &scope,
                            &mut out.missing_tensors,
                        )
                    };
                    out.detected_expert_tensors += cnt;
                    if ok {
                        router_layers.insert(l);
                    }
                }
            }
            SupportedModelFamily::Qwen4Exp => {
                validate_qwen4_layer(
                    &tmap,
                    ctx,
                    l,
                    qwen4_hc_gdn_audit.as_ref(),
                    &scope,
                    &mut out.missing_tensors,
                    &mut gqa_layers,
                    &mut router_layers,
                    &mut out.detected_expert_tensors,
                );
            }
            SupportedModelFamily::Inkling2 => {
                if ctx.is_gguf {
                    let is_full_sep =
                        tmap.contains_key(format!("blk.{l}.attn_q_inp_norm.weight").as_str());
                    if is_full_sep {
                        for n in [
                            "attn_q_inp_norm.weight",
                            "attn_k_inp_norm.weight",
                            "attn_v_inp_norm.weight",
                        ] {
                            let _ = check_1d_norm(
                                &tmap,
                                &[format!("blk.{l}.{n}")],
                                ctx.hidden_size,
                                &scope,
                                n,
                                &mut out.missing_tensors,
                            );
                        }
                    } else {
                        let _ = check_1d_norm(
                            &tmap,
                            &[format!("blk.{l}.attn_norm.weight")],
                            ctx.hidden_size,
                            &scope,
                            "attn_norm",
                            &mut out.missing_tensors,
                        );
                    }
                    let _ = check_1d_norm(
                        &tmap,
                        &[format!("blk.{l}.ffn_norm.weight")],
                        ctx.hidden_size,
                        &scope,
                        "ffn_norm",
                        &mut out.missing_tensors,
                    );
                } else if tmap
                    .contains_key(format!("model.llm.layers.{l}.attn.wq_du.weight").as_str())
                {
                    let is_full_sep = tmap
                        .contains_key(format!("model.llm.layers.{l}.q_input_norm.weight").as_str());
                    if is_full_sep {
                        for n in [
                            "q_input_norm.weight",
                            "k_input_norm.weight",
                            "v_input_norm.weight",
                        ] {
                            let _ = check_1d_norm(
                                &tmap,
                                &[format!("model.llm.layers.{l}.{n}")],
                                ctx.hidden_size,
                                &scope,
                                n,
                                &mut out.missing_tensors,
                            );
                        }
                    } else {
                        let _ = check_1d_norm(
                            &tmap,
                            &[format!("model.llm.layers.{l}.attn_norm.weight")],
                            ctx.hidden_size,
                            &scope,
                            "attn_norm",
                            &mut out.missing_tensors,
                        );
                    }
                    let _ = check_1d_norm(
                        &tmap,
                        &[format!("model.llm.layers.{l}.mlp_norm.weight")],
                        ctx.hidden_size,
                        &scope,
                        "mlp_norm",
                        &mut out.missing_tensors,
                    );
                    let q_ok = check_2d_proj(
                        &tmap,
                        &format!("model.llm.layers.{l}.attn.wq_du.weight"),
                        false,
                        Some(ctx.hidden_size),
                        None,
                        &scope,
                        "attention.q",
                        &mut out.missing_tensors,
                    )
                    .is_some();
                    let k_ok = check_2d_proj(
                        &tmap,
                        &format!("model.llm.layers.{l}.attn.wk_dv.weight"),
                        false,
                        Some(ctx.hidden_size),
                        None,
                        &scope,
                        "attention.k",
                        &mut out.missing_tensors,
                    )
                    .is_some();
                    let v_ok = check_2d_proj(
                        &tmap,
                        &format!("model.llm.layers.{l}.attn.wv_dv.weight"),
                        false,
                        Some(ctx.hidden_size),
                        None,
                        &scope,
                        "attention.v",
                        &mut out.missing_tensors,
                    )
                    .is_some();
                    let o_ok = check_2d_proj(
                        &tmap,
                        &format!("model.llm.layers.{l}.attn.wo_ud.weight"),
                        false,
                        None,
                        Some(ctx.hidden_size),
                        &scope,
                        "attention.o",
                        &mut out.missing_tensors,
                    )
                    .is_some();
                    if q_ok && k_ok && v_ok && o_ok {
                        gqa_layers.insert(l);
                    }
                    let router_ok = check_2d_proj(
                        &tmap,
                        &format!("model.llm.layers.{l}.mlp.gate.weight"),
                        false,
                        Some(ctx.hidden_size),
                        Some(ctx.num_experts),
                        &scope,
                        "moe.router",
                        &mut out.missing_tensors,
                    )
                    .is_some();
                    let mut exp_ok = true;
                    let mut exp_cnt = 0_usize;
                    for suffix in ["w13_weight", "w2_weight"] {
                        let tname = format!("model.llm.layers.{l}.mlp.experts.{suffix}");
                        match tmap.get(tname.as_str()) {
                            Some(t)
                                if t.shape.len() == 3
                                    && (ctx.num_experts == 0 || t.shape[0] == ctx.num_experts) =>
                            {
                                exp_cnt += 1;
                            }
                            Some(t) => {
                                push_missing(
                                    &mut out.missing_tensors,
                                    &scope,
                                    "moe.experts",
                                    &tname,
                                    &format!(
                                        "expected 3D [{} , ..], got {:?}",
                                        ctx.num_experts, t.shape
                                    ),
                                );
                                exp_ok = false;
                            }
                            None => {
                                push_missing(
                                    &mut out.missing_tensors,
                                    &scope,
                                    "moe.experts",
                                    &tname,
                                    "missing",
                                );
                                exp_ok = false;
                            }
                        }
                    }
                    out.detected_expert_tensors += exp_cnt;
                    if router_ok && exp_ok {
                        router_layers.insert(l);
                    }
                    continue;
                } else {
                    validate_standard_norms(
                        &tmap,
                        false,
                        l,
                        ctx.hidden_size,
                        &scope,
                        &mut out.missing_tensors,
                    );
                }
                let attn_prefix = format!("model.layers.{l}.self_attn");
                if validate_gqa_attention_layer(
                    &tmap,
                    ctx,
                    l,
                    &attn_prefix,
                    &scope,
                    &mut out.missing_tensors,
                ) {
                    gqa_layers.insert(l);
                }
                let (ok, cnt) = if ctx.is_gguf {
                    validate_gguf_moe_layer(&tmap, ctx, l, false, &scope, &mut out.missing_tensors)
                } else {
                    validate_st_moe_layer(
                        &tmap,
                        ctx,
                        l,
                        StMoeNaming::StandardMlp,
                        &scope,
                        &mut out.missing_tensors,
                    )
                };
                out.detected_expert_tensors += cnt;
                if ok {
                    router_layers.insert(l);
                }
            }
            SupportedModelFamily::NemotronH => {
                let role_char = ctx.hybrid_pattern.and_then(|p| p.chars().nth(l));
                let (is_mixer, is_moe) = validate_nemotron_layer(
                    &tmap,
                    ctx,
                    l,
                    role_char,
                    &scope,
                    &mut out.missing_tensors,
                    &mut gqa_layers,
                    &mut router_layers,
                    &mut out.detected_expert_tensors,
                );
                nemotron_any_mixer |= is_mixer;
                nemotron_any_moe |= is_moe;
            }
            SupportedModelFamily::Unknown => {}
        }
    }

    if ctx.family == SupportedModelFamily::NemotronH && ctx.num_layers > 0 {
        if ctx.hybrid_pattern.is_none_or(str::is_empty) && !nemotron_any_mixer {
            push_missing(
                &mut out.missing_tensors,
                "global",
                "nemotron_mixer",
                "backbone.layers.{l}.mixer.{in_proj,q_proj}.weight",
                "no Mamba2 or Attention mixer layer found",
            );
        }
        if ctx.num_experts > 0
            && ctx
                .hybrid_pattern
                .is_none_or(|p| p.is_empty() || p.contains('E'))
            && !nemotron_any_moe
        {
            push_missing(
                &mut out.missing_tensors,
                "global",
                "nemotron_moe",
                "backbone.layers.{l}.mixer.gate.weight",
                "num_experts > 0 declared but no MoE layer found",
            );
        }
    }

    if ctx.family.is_moe() && ctx.experts_per_tok > ctx.num_experts {
        push_missing(
            &mut out.missing_tensors,
            "global",
            "moe_topk",
            "experts_per_tok",
            &format!(
                "experts_per_tok ({}) exceeds num_experts ({})",
                ctx.experts_per_tok, ctx.num_experts
            ),
        );
    }

    if (ctx.family.is_moe() || ctx.num_experts > 0)
        && !router_layers.is_empty()
        && ctx.num_layers > 0
        && router_layers.len() < ctx.num_layers
    {
        out.warnings.push(format!(
            "partial_moe_layers: {} of {} layers contain MoE routers",
            router_layers.len(),
            ctx.num_layers
        ));
    }

    out.detected_router_layers = router_layers.into_iter().collect();
    out.detected_shared_expert_layers = shared_layers.len();
    out.detected_gqa_layers = gqa_layers.len();
    out
}

fn validate_standard_norms(
    tmap: &TensorMap<'_>,
    is_gguf: bool,
    layer: usize,
    hidden: usize,
    scope: &str,
    missing: &mut Vec<String>,
) {
    if is_gguf {
        let _ = check_1d_norm(
            tmap,
            &[format!("blk.{layer}.attn_norm.weight")],
            hidden,
            scope,
            "attn_norm",
            missing,
        );
        let _ = check_1d_norm(
            tmap,
            &[
                format!("blk.{layer}.ffn_norm.weight"),
                format!("blk.{layer}.post_attention_norm.weight"),
            ],
            hidden,
            scope,
            "ffn_norm",
            missing,
        );
    } else {
        let _ = check_1d_norm(
            tmap,
            &[format!("model.layers.{layer}.input_layernorm.weight")],
            hidden,
            scope,
            "input_layernorm",
            missing,
        );
        let _ = check_1d_norm(
            tmap,
            &[format!(
                "model.layers.{layer}.post_attention_layernorm.weight"
            )],
            hidden,
            scope,
            "post_attention_layernorm",
            missing,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_qwen4_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    hc_gdn_audit: Option<&Qwen4HcGdnAudit>,
    scope: &str,
    missing: &mut Vec<String>,
    gqa_layers: &mut BTreeSet<usize>,
    router_layers: &mut BTreeSet<usize>,
    expert_tensors: &mut usize,
) {
    let h = ctx.hidden_size;

    // Norms & hybrid mixer: delegate GGUF HC + GDN identically to `audit_qwen4_hc_and_gdn` (`TV-13`).
    if ctx.is_gguf {
        let full_hc_mode = hc_gdn_audit.is_some_and(|a| a.hc_mode == Qwen4HcMode::FullModule);
        if !full_hc_mode {
            validate_standard_norms(tmap, true, layer, h, scope, missing);
        }

        let is_dn = hc_gdn_audit.is_some_and(|a| a.gdn_layers.contains(&layer));
        let is_gqa = tmap.contains_key(format!("blk.{layer}.attn_q.weight").as_str())
            || tmap.contains_key(format!("blk.{layer}.attn_k.weight").as_str())
            || tmap.contains_key(format!("blk.{layer}.attn_v.weight").as_str())
            || tmap.contains_key(format!("blk.{layer}.attn_output.weight").as_str());

        if is_dn {
            // Completely validated by canonical `audit_qwen4_hc_and_gdn` above.
        } else if is_gqa {
            if validate_gqa_attention_layer(tmap, ctx, layer, "", scope, missing) {
                gqa_layers.insert(layer);
            }
        } else {
            push_missing(
                missing,
                scope,
                "mixer",
                &format!("blk.{layer}.{{attn_qkv+ssm_out | attn_{{q,k,v,output}}}}.weight"),
                "missing both DeltaNet and FullAttn attention mixer weights",
            );
        }

        let (ok, cnt) = validate_gguf_moe_layer(tmap, ctx, layer, false, scope, missing);
        *expert_tensors += cnt;
        if ok {
            router_layers.insert(layer);
        }
        // Validate shared expert 4-piece weights when present (or on Qwen4Exp GGUF).
        let sh_g = format!("blk.{layer}.ffn_gate_shexp.weight");
        let sh_u = format!("blk.{layer}.ffn_up_shexp.weight");
        let sh_d = format!("blk.{layer}.ffn_down_shexp.weight");
        let sh_i = format!("blk.{layer}.ffn_gate_inp_shexp.weight");
        if tmap.contains_key(sh_g.as_str())
            || tmap.contains_key(sh_u.as_str())
            || tmap.contains_key(sh_d.as_str())
            || tmap.contains_key(sh_i.as_str())
        {
            let _ = check_2d_proj(
                tmap,
                &sh_g,
                true,
                Some(h),
                None,
                scope,
                "shared_expert.gate",
                missing,
            );
            let _ = check_2d_proj(
                tmap,
                &sh_u,
                true,
                Some(h),
                None,
                scope,
                "shared_expert.up",
                missing,
            );
            let _ = check_2d_proj(
                tmap,
                &sh_d,
                true,
                None,
                Some(h),
                scope,
                "shared_expert.down",
                missing,
            );
            let _ = check_1d_norm(tmap, &[sh_i], h, scope, "shared_expert.gate_inp", missing);
        }
    } else {
        validate_standard_norms(tmap, false, layer, h, scope, missing);
        let lin_qkvz = format!("model.layers.{layer}.linear_attn.in_proj_qkvz.weight");
        let lin_qkv = format!("model.layers.{layer}.linear_attn.in_proj_qkv.weight");
        let lin_out = format!("model.layers.{layer}.linear_attn.out_proj.weight");
        let is_dn = tmap.contains_key(lin_qkvz.as_str())
            || tmap.contains_key(lin_qkv.as_str())
            || tmap.contains_key(lin_out.as_str());
        let attn_prefix = format!("model.layers.{layer}.self_attn");
        let is_gqa = tmap.contains_key(format!("{attn_prefix}.q_proj.weight").as_str())
            || tmap.contains_key(format!("{attn_prefix}.k_proj.weight").as_str())
            || tmap.contains_key(format!("{attn_prefix}.v_proj.weight").as_str())
            || tmap.contains_key(format!("{attn_prefix}.o_proj.weight").as_str());

        if is_dn {
            let in_name = if tmap.contains_key(lin_qkvz.as_str()) {
                &lin_qkvz
            } else {
                &lin_qkv
            };
            let _ = check_2d_proj(
                tmap,
                in_name,
                false,
                Some(h),
                None,
                scope,
                "deltanet.in",
                missing,
            );
            let _ = check_2d_proj(
                tmap,
                &lin_out,
                false,
                None,
                Some(h),
                scope,
                "deltanet.out_proj",
                missing,
            );
        } else if is_gqa {
            if validate_gqa_attention_layer(tmap, ctx, layer, &attn_prefix, scope, missing) {
                gqa_layers.insert(layer);
            }
        } else {
            push_missing(
                missing,
                scope,
                "mixer",
                &format!("model.layers.{layer}.{{linear_attn | self_attn}}.*"),
                "missing both DeltaNet and FullAttn attention mixer weights",
            );
        }

        let (ok, cnt) =
            validate_st_moe_layer(tmap, ctx, layer, StMoeNaming::StandardMlp, scope, missing);
        *expert_tensors += cnt;
        if ok {
            router_layers.insert(layer);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_ds41_layer(
    tmap: &TensorMap<'_>,
    ctx: &PreflightContext<'_>,
    layer: usize,
    scope: &str,
    missing: &mut Vec<String>,
    gqa_layers: &mut BTreeSet<usize>,
    router_layers: &mut BTreeSet<usize>,
    expert_tensors: &mut usize,
) {
    let has_hc_attn = tmap.contains_key(format!("layers.{layer}.hc_attn_fn").as_str())
        || tmap.contains_key(format!("model.layers.{layer}.hc_attn_fn").as_str())
        || tmap.contains_key(format!("blk.{layer}.hc_attn_fn.weight").as_str());
    if !has_hc_attn {
        validate_standard_norms(tmap, ctx.is_gguf, layer, ctx.hidden_size, scope, missing);
    }
    let has_ds41_attn = tmap.contains_key(format!("layers.{layer}.attn.wq_a.weight").as_str())
        || tmap.contains_key(format!("layers.{layer}.attn.wq_b.weight").as_str())
        || tmap.contains_key(format!("model.layers.{layer}.attn.wq_a.weight").as_str())
        || tmap.contains_key(format!("model.layers.{layer}.self_attn.wq.weight").as_str())
        || tmap.contains_key(format!("blk.{layer}.attn_wq.weight").as_str());
    if has_ds41_attn
        || validate_gqa_attention_layer(
            tmap,
            ctx,
            layer,
            &format!("model.layers.{layer}.self_attn"),
            scope,
            missing,
        )
    {
        gqa_layers.insert(layer);
    }
    if ctx.is_gguf {
        let (ok, cnt) = validate_gguf_moe_layer(tmap, ctx, layer, false, scope, missing);
        *expert_tensors += cnt;
        if ok {
            router_layers.insert(layer);
        }
        return;
    }
    // Check official DeepSeek-V4.1 `layers.{l}.ffn.{gate,experts.{e}.w1/w2/w3}` naming first (`A3-C3`).
    let ds41_gate = format!("layers.{layer}.ffn.gate.weight");
    let ds41_model_gate = format!("model.layers.{layer}.ffn.gate.weight");
    let ds41_prefix = if tmap.contains_key(ds41_gate.as_str()) {
        Some(format!("layers.{layer}.ffn"))
    } else if tmap.contains_key(ds41_model_gate.as_str()) {
        Some(format!("model.layers.{layer}.ffn"))
    } else {
        None
    };
    if let Some(p) = ds41_prefix {
        let mut found_experts = 0_usize;
        let expected_e = ctx.num_experts.max(1);
        for e in 0..expected_e {
            let has_w1 = tmap.contains_key(format!("{p}.experts.{e}.w1.weight").as_str());
            let has_w2 = tmap.contains_key(format!("{p}.experts.{e}.w2.weight").as_str());
            let has_w3 = tmap.contains_key(format!("{p}.experts.{e}.w3.weight").as_str());
            if has_w1 && has_w2 && has_w3 {
                found_experts += 3;
            } else {
                push_missing(
                    missing,
                    scope,
                    "ds41_expert",
                    &format!("{p}.experts.{e}.w{{1,2,3}}.weight"),
                    "missing DS4.1 routed expert projection(s)",
                );
            }
        }
        *expert_tensors += found_experts;
        router_layers.insert(layer);
    } else {
        let (ok, cnt) =
            validate_st_moe_layer(tmap, ctx, layer, StMoeNaming::StandardMlp, scope, missing);
        *expert_tensors += cnt;
        if ok {
            router_layers.insert(layer);
        }
    }
}
