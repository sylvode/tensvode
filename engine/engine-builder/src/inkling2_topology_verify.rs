//! Strict pre-allocation `Inkling-2` topology verification, 3-preset disambiguation,
//! W13 / short-convolution coordinate inverse mappings, and bounded chunked payload streaming
//! (`D02`, R2 `§2.2` row 1, `§4.1`, `§9.1`, `C01`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_loader_manifest::sha2::Sha256Stream;
use tensvode_model_ir::{ArtifactTensorInfo, sha256_hex};

use crate::artifact_binder::BoundTensorRecord;
use crate::inkling2_native_bridge::{INKLING2_CONTEXT_BASELINE_1M, Inkling2TopologySpec};

/// The three distinct `Inkling-2` architectural presets across the codebase (`§2.2` row 1).
///
/// These three presets have incompatible attention / hidden / vocabulary dimensions and MUST NEVER
/// be silently interchanged under a generic `"inkling2-mini"` alias (`C01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Inkling2PresetKind {
    /// Official `thinkingmachines/Inkling-2-Mini`: `H=2304`, `24 Q / 8 KV`, `head_dim=128`
    /// (`Q_width=3072 != H`), `vocab=201024` (`unpadded=200058`), fixed 3-pass.
    OfficialMini24Q8Kv,
    /// `Inkling2LoopConfig` (`model-config/src/loop_models.rs`): `H=2304`, `18 Q / 6 KV`,
    /// `head_dim=128` (`Q_width=2304 == H`), `vocab=201024` (`unpadded=200058`).
    LoopConfig18Q6Kv,
    /// `Inkling2VarLoopConfig` reference (`inkling2_varloop.rs`): `H=2048`, `16 Q / 4 KV`,
    /// `head_dim=128` (`Q_width=2048`), `vocab=131072`, variable `1..=5` passes.
    VarLoopRef2048,
}

impl Inkling2PresetKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OfficialMini24Q8Kv => "official_mini_24q_8kv",
            Self::LoopConfig18Q6Kv => "loop_config_18q_6kv",
            Self::VarLoopRef2048 => "varloop_ref_2048",
        }
    }

    /// Parses an explicit unambiguous preset identifier; rejects ambiguous `"inkling2-mini"`.
    pub fn parse_unambiguous(label: &str) -> CoreResult<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "official_mini_24q_8kv" | "inkling2_mini_24q_8kv" => Ok(Self::OfficialMini24Q8Kv),
            "loop_config_18q_6kv" | "inkling2_loop_18q_6kv" => Ok(Self::LoopConfig18Q6Kv),
            "varloop_ref_2048" | "tml_varloop_ref_2048" => Ok(Self::VarLoopRef2048),
            _ => Err(CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                None,
                Some("preset".to_string()),
                "official_mini_24q_8kv, loop_config_18q_6kv, or varloop_ref_2048",
                label,
                "disambiguate Inkling-2 preset explicitly or resolve from verified bound tensors (C01)",
            ))),
        }
    }

    /// Returns the canonical [`Inkling2TopologySpec`] for this preset.
    #[must_use]
    pub fn canonical_spec(self) -> Inkling2TopologySpec {
        match self {
            Self::OfficialMini24Q8Kv => Inkling2TopologySpec::official_mini_128e(),
            Self::LoopConfig18Q6Kv => {
                let mut s = Inkling2TopologySpec::official_mini_128e();
                s.num_attention_heads = 18;
                s.num_key_value_heads = 6;
                s
            }
            Self::VarLoopRef2048 => Inkling2TopologySpec {
                model_type: "inkling2_varloop".to_string(),
                hidden_size: 2048,
                num_hidden_layers: 24,
                loop_start: 6,
                loop_end: 18,
                num_passes: 3,
                gate_rank: 64,
                is_varloop: true,
                num_attention_heads: 16,
                num_key_value_heads: 4,
                head_dim: 128,
                n_routed_experts: 128,
                num_experts_per_tok: 8,
                intermediate_size: 1024,
                route_scale: 8.0,
                vocab_size: 131_072,
                unpadded_vocab_size: 131_072,
                rms_norm_eps: 1e-6,
                sliding_window_size: 1024,
                attn_res_block_size: 6,
                sconv_kernel_size: 4,
                vision_num_layers: None,
                vision_hidden_size: None,
                context_baseline_tokens: INKLING2_CONTEXT_BASELINE_1M,
            },
        }
    }

    /// Classifies `spec` into one of the 3 canonical presets when its core dimensions match.
    #[must_use]
    pub fn classify_spec(spec: &Inkling2TopologySpec) -> Option<Self> {
        for cand in [
            Self::OfficialMini24Q8Kv,
            Self::LoopConfig18Q6Kv,
            Self::VarLoopRef2048,
        ] {
            let cs = cand.canonical_spec();
            if spec.hidden_size == cs.hidden_size
                && spec.num_hidden_layers == cs.num_hidden_layers
                && spec.num_attention_heads == cs.num_attention_heads
                && spec.num_key_value_heads == cs.num_key_value_heads
                && spec.head_dim == cs.head_dim
                && spec.vocab_size == cs.vocab_size
                && spec.is_varloop == cs.is_varloop
            {
                return Some(cand);
            }
        }
        None
    }
}

/// Dimension axis convention of a bound tensor descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Inkling2TensorAxisOrder {
    /// HuggingFace SafeTensors / TVQPACK row-major `[out_dim, in_dim]` (or `[experts, out, in]`).
    RowMajorOutIn,
    /// GGML / GGUF `[in_dim, out_dim]` (or `[in, out, experts]`).
    GgmlInOut,
}

/// Lightweight pre-allocation tensor descriptor checked by
/// [`VerifiedInkling2Topology::resolve_verified`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2BoundTensorDesc {
    pub name: String,
    pub shape: Vec<usize>,
    pub axis_order: Inkling2TensorAxisOrder,
}

impl Inkling2BoundTensorDesc {
    #[must_use]
    pub fn row_major(name: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            shape,
            axis_order: Inkling2TensorAxisOrder::RowMajorOutIn,
        }
    }

    #[must_use]
    pub fn ggml(name: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            shape,
            axis_order: Inkling2TensorAxisOrder::GgmlInOut,
        }
    }

    #[must_use]
    pub fn from_bound_records(
        records: &BTreeMap<String, BoundTensorRecord>,
        axis_order: Inkling2TensorAxisOrder,
    ) -> Vec<Self> {
        records
            .values()
            .map(|r| Self {
                name: r.name.clone(),
                shape: r.dims.clone(),
                axis_order,
            })
            .collect()
    }

    #[must_use]
    pub fn from_artifact_tensors(
        tensors: &[ArtifactTensorInfo],
        axis_order: Inkling2TensorAxisOrder,
    ) -> Vec<Self> {
        tensors
            .iter()
            .map(|t| Self {
                name: t.name.clone(),
                shape: t.shape.clone(),
                axis_order,
            })
            .collect()
    }

    fn dims_2d_out_in(&self) -> Option<(usize, usize)> {
        if self.shape.len() != 2 {
            return None;
        }
        match self.axis_order {
            Inkling2TensorAxisOrder::RowMajorOutIn => Some((self.shape[0], self.shape[1])),
            Inkling2TensorAxisOrder::GgmlInOut => Some((self.shape[1], self.shape[0])),
        }
    }

    fn dims_3d_exp_out_in(&self) -> Option<(usize, usize, usize)> {
        if self.shape.len() != 3 {
            return None;
        }
        match self.axis_order {
            Inkling2TensorAxisOrder::RowMajorOutIn => {
                Some((self.shape[0], self.shape[1], self.shape[2]))
            }
            Inkling2TensorAxisOrder::GgmlInOut => {
                Some((self.shape[2], self.shape[1], self.shape[0]))
            }
        }
    }
}

/// Witness returned after pre-allocation verification of config fields against every bound
/// `Inkling-2` tensor (`Q/K/V/O`, embedding, vocab, SWA/global table, rel-bias, MoE experts,
/// and loop controllers, `D02`, `C01`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifiedInkling2Topology {
    pub matched_preset: Option<Inkling2PresetKind>,
    pub spec: Inkling2TopologySpec,
    pub q_proj_width: usize,
    pub kv_proj_width: usize,
    pub gqa_group_size: usize,
    pub padded_vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub tied_lm_head: bool,
    pub is_swa_by_layer: Vec<bool>,
    pub d_rel: usize,
    pub swa_rel_extent: usize,
    pub global_rel_extent: usize,
    pub derived_fields: BTreeMap<String, String>,
    pub canonical_param_ids: BTreeMap<String, String>,
    pub topology_digest: String,
}

impl VerifiedInkling2Topology {
    /// Verifies `spec` and optional `declared_preset` against actual bound tensor shapes BEFORE
    /// any KV cache, scratch workspace, or GPU buffer is allocated (`C01`).
    ///
    /// - `Q` projection output width (`num_attention_heads * head_dim`) is NOT required to equal
    ///   `hidden_size` (e.g. `24 * 128 = 3072` with `hidden_size = 2304`), provided GQA grouping
    ///   `num_attention_heads % num_key_value_heads == 0` holds and `O` input width equals `Q`
    ///   output width.
    /// - Every mismatch fails closed with a [`CoreError::Compose`] naming both the offending config
    ///   field (`port_or_state`) and the offending tensor name + actual shape (`node_or_region` / `actual`).
    pub fn resolve_verified(
        spec: &Inkling2TopologySpec,
        declared_preset: Option<Inkling2PresetKind>,
        bound_tensors: &[Inkling2BoundTensorDesc],
    ) -> CoreResult<Self> {
        spec.validate()?;

        if spec.num_attention_heads % spec.num_key_value_heads != 0 {
            return Err(mismatch_err(
                "config",
                "num_attention_heads/num_key_value_heads",
                "num_attention_heads divisible by num_key_value_heads",
                format!(
                    "num_attention_heads={} num_key_value_heads={}",
                    spec.num_attention_heads, spec.num_key_value_heads
                ),
            ));
        }
        if spec.unpadded_vocab_size > spec.vocab_size {
            return Err(mismatch_err(
                "config",
                "unpadded_vocab_size/vocab_size",
                format!("unpadded_vocab_size <= vocab_size ({})", spec.vocab_size),
                format!("unpadded_vocab_size={}", spec.unpadded_vocab_size),
            ));
        }

        // 1. Strict 3-preset disambiguation (`C01`).
        if let Some(preset) = declared_preset {
            let ps = preset.canonical_spec();
            for (field, exp, act) in [
                ("hidden_size", ps.hidden_size, spec.hidden_size),
                (
                    "num_hidden_layers",
                    ps.num_hidden_layers,
                    spec.num_hidden_layers,
                ),
                (
                    "num_attention_heads",
                    ps.num_attention_heads,
                    spec.num_attention_heads,
                ),
                (
                    "num_key_value_heads",
                    ps.num_key_value_heads,
                    spec.num_key_value_heads,
                ),
                ("head_dim", ps.head_dim, spec.head_dim),
                ("vocab_size", ps.vocab_size, spec.vocab_size),
            ] {
                if exp != act {
                    return Err(mismatch_err(
                        preset.as_str(),
                        field,
                        format!("{}={exp} for preset {}", field, preset.as_str()),
                        format!("{field}={act}"),
                    ));
                }
            }
            if ps.is_varloop != spec.is_varloop {
                return Err(mismatch_err(
                    preset.as_str(),
                    "is_varloop",
                    format!("is_varloop={}", ps.is_varloop),
                    format!("is_varloop={}", spec.is_varloop),
                ));
            }
        }

        if bound_tensors.is_empty() {
            return Err(mismatch_err(
                "bound_tensors",
                "tensor_index",
                "non-empty bound tensor descriptors",
                "0 tensors",
            ));
        }

        let mut by_name: BTreeMap<&str, &Inkling2BoundTensorDesc> = BTreeMap::new();
        for t in bound_tensors {
            if t.shape.is_empty() || t.shape.contains(&0) {
                return Err(mismatch_err(
                    &t.name,
                    "tensor_shape",
                    "non-empty positive dimensions",
                    format!("{} shape={:?}", t.name, t.shape),
                ));
            }
            if by_name.insert(t.name.as_str(), t).is_some() {
                return Err(mismatch_err(
                    &t.name,
                    "duplicate_tensor",
                    "unique bound tensor key",
                    format!("duplicate key {}", t.name),
                ));
            }
        }

        let h = spec.hidden_size;
        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();
        let gqa_group_size = spec.num_attention_heads / spec.num_key_value_heads;
        let n_layers = spec.num_hidden_layers;
        let n_exp = spec.n_routed_experts;
        let inter = spec.intermediate_size;
        let n_conv = spec.sconv_kernel_size.max(1);
        let block = spec.attn_res_block_size.max(1);

        let mut derived_fields = BTreeMap::new();
        let mut resolved_spec = spec.clone();
        if resolved_spec.unpadded_vocab_size == 0 {
            resolved_spec.unpadded_vocab_size = resolved_spec.vocab_size;
            derived_fields.insert(
                "unpadded_vocab_size".to_string(),
                format!("derived_equal_to_padded_vocab:{}", resolved_spec.vocab_size),
            );
        }

        let mut canonical_param_ids = BTreeMap::new();

        // 2. Embedding & LM Head verification (`vocab_size`, `unpadded_vocab_size`, `hidden_size`).
        let emb = find_any(
            &by_name,
            &[
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "token_embd.weight",
                "embed_tokens.weight",
            ],
        )
        .ok_or_else(|| {
            mismatch_err(
                "embed_tokens",
                "vocab_size/hidden_size",
                format!("[{}, {h}]", spec.vocab_size),
                "<missing embed_tokens tensor>",
            )
        })?;
        check_2d_exact(emb, spec.vocab_size, h, "vocab_size/hidden_size")?;
        canonical_param_ids.insert(emb.name.clone(), "trunk.embed_tokens".to_string());

        let lm_head_opt = find_any(
            &by_name,
            &[
                "lm_head.weight",
                "language_model.lm_head.weight",
                "output.weight",
            ],
        );
        let tied_lm_head = if let Some(lm) = lm_head_opt {
            check_2d_exact(lm, spec.vocab_size, h, "vocab_size/hidden_size")?;
            canonical_param_ids.insert(lm.name.clone(), "trunk.lm_head".to_string());
            false
        } else {
            derived_fields.insert("lm_head".to_string(), "tied_to_embed_tokens".to_string());
            true
        };

        if let Some(fnorm) = find_any(
            &by_name,
            &[
                "model.norm.weight",
                "language_model.model.norm.weight",
                "output_norm.weight",
                "final_norm.weight",
            ],
        ) {
            check_1d_exact(fnorm, h, "hidden_size")?;
            canonical_param_ids.insert(fnorm.name.clone(), "trunk.final_norm".to_string());
        }

        // Reject stray layer indices >= num_hidden_layers or expert indices >= n_routed_experts.
        for name in by_name.keys() {
            if let Some(l_idx) = extract_indexed_segment(name, "layers.")
                .or_else(|| extract_indexed_segment(name, "blk."))
                && l_idx >= n_layers
            {
                return Err(mismatch_err(
                    name,
                    "num_hidden_layers",
                    format!("layer index < {n_layers}"),
                    format!("{} has layer index {l_idx}", name),
                ));
            }
            if let Some(e_idx) = extract_indexed_segment(name, "experts.")
                && e_idx >= n_exp
            {
                return Err(mismatch_err(
                    name,
                    "n_routed_experts",
                    format!("expert index < {n_exp}"),
                    format!("{} has expert index {e_idx}", name),
                ));
            }
        }

        // 3. Per-layer Q/K/V/O, Global/SWA table, Relative Bias, Short-Conv, and MoE Experts.
        let mut is_swa_by_layer = Vec::with_capacity(n_layers);
        let mut observed_d_rel: Option<usize> = None;
        let mut swa_rel_extent = 0_usize;
        let mut global_rel_extent = 0_usize;

        for l in 0..n_layers {
            let is_swa = (l + 1) % block != 0;
            is_swa_by_layer.push(is_swa);

            let q_t = find_layer_tensor(&by_name, l, &["self_attn.q_proj.weight", "attn_q.weight"])
                .ok_or_else(|| {
                    mismatch_err(
                        &format!("layers.{l}.self_attn.q_proj.weight"),
                        "num_attention_heads/head_dim/hidden_size",
                        format!("[{q_dim}, {h}]"),
                        "<missing Q projection>",
                    )
                })?;
            check_2d_exact(q_t, q_dim, h, "num_attention_heads/head_dim/hidden_size")?;
            canonical_param_ids.insert(q_t.name.clone(), format!("trunk.layers.{l}.wq"));

            let k_t = find_layer_tensor(&by_name, l, &["self_attn.k_proj.weight", "attn_k.weight"])
                .ok_or_else(|| {
                    mismatch_err(
                        &format!("layers.{l}.self_attn.k_proj.weight"),
                        "num_key_value_heads/head_dim/hidden_size",
                        format!("[{kv_dim}, {h}]"),
                        "<missing K projection>",
                    )
                })?;
            check_2d_exact(k_t, kv_dim, h, "num_key_value_heads/head_dim/hidden_size")?;
            canonical_param_ids.insert(k_t.name.clone(), format!("trunk.layers.{l}.wk"));

            let v_t = find_layer_tensor(&by_name, l, &["self_attn.v_proj.weight", "attn_v.weight"])
                .ok_or_else(|| {
                    mismatch_err(
                        &format!("layers.{l}.self_attn.v_proj.weight"),
                        "num_key_value_heads/head_dim/hidden_size",
                        format!("[{kv_dim}, {h}]"),
                        "<missing V projection>",
                    )
                })?;
            check_2d_exact(v_t, kv_dim, h, "num_key_value_heads/head_dim/hidden_size")?;
            canonical_param_ids.insert(v_t.name.clone(), format!("trunk.layers.{l}.wv"));

            let o_t = find_layer_tensor(
                &by_name,
                l,
                &["self_attn.o_proj.weight", "attn_output.weight"],
            )
            .ok_or_else(|| {
                mismatch_err(
                    &format!("layers.{l}.self_attn.o_proj.weight"),
                    "hidden_size/q_proj_width",
                    format!("[{h}, {q_dim}]"),
                    "<missing O projection>",
                )
            })?;
            check_2d_exact(o_t, h, q_dim, "hidden_size/num_attention_heads/head_dim")?;
            canonical_param_ids.insert(o_t.name.clone(), format!("trunk.layers.{l}.wo"));

            // Global vs SWA dynamic short-conv check.
            for dyn_suffix in [
                "self_attn.dynamic_k_sconv.weight",
                "self_attn.dynamic_v_sconv.weight",
                "attn_k_conv_proj.weight",
                "attn_v_conv_proj.weight",
            ] {
                if let Some(dyn_t) = find_layer_tensor(&by_name, l, &[dyn_suffix]) {
                    if is_swa {
                        return Err(mismatch_err(
                            &dyn_t.name,
                            "attn_res_block_size/global_layer_table",
                            format!("SWA layer {l} must not carry global dynamic sconv proj"),
                            format!("{} shape={:?} on SWA layer {l}", dyn_t.name, dyn_t.shape),
                        ));
                    }
                    check_2d_exact(
                        dyn_t,
                        spec.num_key_value_heads * n_conv,
                        h,
                        "num_key_value_heads/sconv_kernel_size/hidden_size",
                    )?;
                }
            }

            // Relative bias & relative projection verification.
            if let Some(rb_t) = find_layer_tensor(
                &by_name,
                l,
                &[
                    "self_attn.rel_bias",
                    "self_attn.attn_rel_bias",
                    "attn_rel_bias.weight",
                ],
            ) {
                let Some((extent, d_rel_cur)) = rb_t.dims_2d_out_in() else {
                    return Err(mismatch_err(
                        &rb_t.name,
                        "rel_bias",
                        "2D [rel_extent, d_rel]",
                        format!("{} shape={:?}", rb_t.name, rb_t.shape),
                    ));
                };
                if let Some(prev_d) = observed_d_rel {
                    if prev_d != d_rel_cur {
                        return Err(mismatch_err(
                            &rb_t.name,
                            "d_rel",
                            format!("consistent d_rel={prev_d}"),
                            format!("{} shape={:?}", rb_t.name, rb_t.shape),
                        ));
                    }
                } else {
                    observed_d_rel = Some(d_rel_cur);
                }
                if is_swa {
                    swa_rel_extent = swa_rel_extent.max(extent);
                } else {
                    global_rel_extent = global_rel_extent.max(extent);
                }
                if let Some(rp_t) = find_layer_tensor(
                    &by_name,
                    l,
                    &[
                        "self_attn.rel_proj.weight",
                        "self_attn.attn_rel_proj.weight",
                        "attn_rel_proj.weight",
                    ],
                ) {
                    check_2d_exact(
                        rp_t,
                        spec.num_attention_heads * d_rel_cur,
                        h,
                        "num_attention_heads/d_rel/hidden_size",
                    )?;
                }
            }

            // MoE Router & Experts verification.
            let router_t =
                find_layer_tensor(&by_name, l, &["mlp.gate.weight", "ffn_gate_inp.weight"])
                    .ok_or_else(|| {
                        mismatch_err(
                            &format!("layers.{l}.mlp.gate.weight"),
                            "n_routed_experts/hidden_size",
                            format!("[{n_exp}, {h}]"),
                            "<missing MoE router gate>",
                        )
                    })?;
            check_2d_exact(router_t, n_exp, h, "n_routed_experts/hidden_size")?;
            canonical_param_ids.insert(
                router_t.name.clone(),
                format!("trunk.layers.{l}.moe.router"),
            );

            if let Some(w13_t) = find_layer_tensor(
                &by_name,
                l,
                &["mlp.experts.w13_weight", "ffn_gate_up_exps.weight"],
            ) {
                check_3d_exact(
                    w13_t,
                    n_exp,
                    2 * inter,
                    h,
                    "n_routed_experts/intermediate_size/hidden_size",
                )?;
                canonical_param_ids.insert(w13_t.name.clone(), format!("trunk.layers.{l}.moe.w13"));
            } else {
                for e in 0..n_exp {
                    let per_e =
                        find_layer_tensor(&by_name, l, &[&format!("mlp.experts.{e}.w13.weight")])
                            .ok_or_else(|| {
                            mismatch_err(
                                &format!("layers.{l}.mlp.experts.w13_weight"),
                                "n_routed_experts/intermediate_size",
                                format!("[{n_exp}, {}, {h}]", 2 * inter),
                                format!("<missing expert {e} w13 on layer {l}>"),
                            )
                        })?;
                    check_2d_exact(per_e, 2 * inter, h, "intermediate_size/hidden_size")?;
                }
            }

            if let Some(w2_t) = find_layer_tensor(
                &by_name,
                l,
                &["mlp.experts.w2_weight", "ffn_down_exps.weight"],
            ) {
                check_3d_exact(
                    w2_t,
                    n_exp,
                    h,
                    inter,
                    "n_routed_experts/hidden_size/intermediate_size",
                )?;
                canonical_param_ids.insert(w2_t.name.clone(), format!("trunk.layers.{l}.moe.w2"));
            } else {
                for e in 0..n_exp {
                    let per_e =
                        find_layer_tensor(&by_name, l, &[&format!("mlp.experts.{e}.w2.weight")])
                            .ok_or_else(|| {
                                mismatch_err(
                                    &format!("layers.{l}.mlp.experts.w2_weight"),
                                    "n_routed_experts/intermediate_size",
                                    format!("[{n_exp}, {h}, {inter}]"),
                                    format!("<missing expert {e} w2 on layer {l}>"),
                                )
                            })?;
                    check_2d_exact(per_e, h, inter, "hidden_size/intermediate_size")?;
                }
            }
        }

        // 4. Loop controller verification across core layers `0..(loop_end - loop_start)`.
        let core_len = spec.loop_end - spec.loop_start;
        for name in by_name.keys() {
            if let Some(c_idx) = extract_indexed_segment(name, "loop_layers.")
                && c_idx >= core_len
            {
                return Err(mismatch_err(
                    name,
                    "loop_start/loop_end",
                    format!("core index < {core_len}"),
                    format!("{} has out-of-range loop core index {c_idx}", name),
                ));
            }
        }

        if spec.num_passes > 1 || spec.is_varloop {
            for c_idx in 0..core_len {
                let mq = find_any(
                    &by_name,
                    &[
                        &format!("model.loop_layers.{c_idx}.msg_query"),
                        &format!("loop_layers.{c_idx}.msg_query"),
                    ],
                )
                .ok_or_else(|| {
                    mismatch_err(
                        &format!("model.loop_layers.{c_idx}.msg_query"),
                        "loop_start/loop_end/hidden_size",
                        format!("[4, {h}] or [{}]", 4 * h),
                        "<missing loop msg_query>",
                    )
                })?;
                let mq_ok = mq.shape == [4 * h] || mq.shape == [4, h] || mq.shape == [h, 4];
                if !mq_ok {
                    return Err(mismatch_err(
                        &mq.name,
                        "hidden_size",
                        format!("[4, {h}] or [{}]", 4 * h),
                        format!("{} shape={:?}", mq.name, mq.shape),
                    ));
                }
                canonical_param_ids.insert(
                    mq.name.clone(),
                    format!("trunk.loop_core.{c_idx}.msg_query"),
                );

                for (ctrl_i, ctrl_tag) in ["q", "k", "v", "ffn"].iter().enumerate() {
                    let down = find_any(
                        &by_name,
                        &[
                            &format!("model.loop_layers.{c_idx}.ctrls.{ctrl_i}.down_weight"),
                            &format!("model.loop_layers.{c_idx}.{ctrl_tag}_ctrl.down_weight"),
                            &format!("loop_layers.{c_idx}.ctrls.{ctrl_i}.ctrl_down"),
                        ],
                    )
                    .ok_or_else(|| {
                        mismatch_err(
                            &format!("model.loop_layers.{c_idx}.ctrls.{ctrl_i}.down_weight"),
                            "gate_rank/hidden_size",
                            format!("[{}, {}]", spec.gate_rank, 2 * h),
                            "<missing loop controller down_weight>",
                        )
                    })?;
                    check_2d_exact(down, spec.gate_rank, 2 * h, "gate_rank/hidden_size")?;
                    canonical_param_ids.insert(
                        down.name.clone(),
                        format!("trunk.loop_core.{c_idx}.ctrl_{ctrl_tag}.down"),
                    );

                    for (role, suffixes) in [
                        (
                            "gain",
                            [
                                format!("model.loop_layers.{c_idx}.ctrls.{ctrl_i}.gain_weight"),
                                format!("model.loop_layers.{c_idx}.{ctrl_tag}_ctrl.gain_weight"),
                                format!("loop_layers.{c_idx}.ctrls.{ctrl_i}.ctrl_gain"),
                            ],
                        ),
                        (
                            "forget",
                            [
                                format!("model.loop_layers.{c_idx}.ctrls.{ctrl_i}.forget_weight"),
                                format!("model.loop_layers.{c_idx}.{ctrl_tag}_ctrl.forget_weight"),
                                format!("loop_layers.{c_idx}.ctrls.{ctrl_i}.ctrl_forget"),
                            ],
                        ),
                    ] {
                        let refs: [&str; 3] = [&suffixes[0], &suffixes[1], &suffixes[2]];
                        let t = find_any(&by_name, &refs).ok_or_else(|| {
                            mismatch_err(
                                &suffixes[0],
                                "hidden_size/gate_rank",
                                format!("[{h}, {}]", spec.gate_rank),
                                "<missing loop controller projection>",
                            )
                        })?;
                        check_2d_exact(t, h, spec.gate_rank, "hidden_size/gate_rank")?;
                        canonical_param_ids.insert(
                            t.name.clone(),
                            format!("trunk.loop_core.{c_idx}.ctrl_{ctrl_tag}.{role}"),
                        );
                    }
                }
            }
        }

        let d_rel = match observed_d_rel {
            Some(d) => {
                derived_fields.insert("d_rel".to_string(), format!("verified_from_rel_bias:{d}"));
                d
            }
            None => {
                derived_fields.insert("d_rel".to_string(), "default_4".to_string());
                4
            }
        };
        if swa_rel_extent == 0 {
            swa_rel_extent = resolved_spec.sliding_window_size.clamp(4, 1024);
        }
        if global_rel_extent == 0 {
            global_rel_extent = 64;
        }

        let matched_preset =
            declared_preset.or_else(|| Inkling2PresetKind::classify_spec(&resolved_spec));
        let padded_vocab = resolved_spec.vocab_size;
        let unpadded_vocab = resolved_spec.effective_unpadded_vocab();

        let digest_payload = format!(
            "verified-ink2-topo-v1|preset={:?}|h={h}|l={n_layers}|loop={}..{}x{}|var={}|q={q_dim}|kv={kv_dim}|e={n_exp}|inter={inter}|v={padded_vocab}/{unpadded_vocab}|tied={tied_lm_head}|drel={d_rel}|params={}",
            matched_preset,
            resolved_spec.loop_start,
            resolved_spec.loop_end,
            resolved_spec.num_passes,
            resolved_spec.is_varloop,
            canonical_param_ids.len()
        );
        let topology_digest = sha256_hex(digest_payload.as_bytes());

        Ok(Self {
            matched_preset,
            spec: resolved_spec,
            q_proj_width: q_dim,
            kv_proj_width: kv_dim,
            gqa_group_size,
            padded_vocab_size: padded_vocab,
            unpadded_vocab_size: unpadded_vocab,
            tied_lm_head,
            is_swa_by_layer,
            d_rel,
            swa_rel_extent,
            global_rel_extent,
            derived_fields,
            canonical_param_ids,
            topology_digest,
        })
    }
}

// ============================================================================
// Coordinate Inverse Mappings (`D02`, `§4.1`, `§9.1`)
// ============================================================================

/// Maps a flat index in the canonical split de-interleaved `w13` buffer
/// (`[gate_0..gate_{inter-1}; up_0..up_{inter-1}]`, shape `[2 * inter, hidden]`) back to its
/// exact flat index in the HuggingFace even/odd interleaved `mlp.experts.w13_weight` slice
/// (`[gate_0, up_0, gate_1, up_1, ...]`, shape `[2 * inter, hidden]`).
pub fn map_w13_deinterleaved_to_source(
    deinterleaved_idx: usize,
    inter: usize,
    hidden: usize,
) -> CoreResult<usize> {
    let total = check_w13_bounds(deinterleaved_idx, inter, hidden)?;
    let _ = total;
    let dst_row = deinterleaved_idx / hidden;
    let col = deinterleaved_idx % hidden;
    let src_row = if dst_row < inter {
        2 * dst_row
    } else {
        2 * (dst_row - inter) + 1
    };
    Ok(src_row * hidden + col)
}

/// Maps a flat index in the HuggingFace even/odd interleaved `mlp.experts.w13_weight` slice
/// (`[gate_0, up_0, gate_1, up_1, ...]`) to its exact flat index in the canonical split
/// de-interleaved `w13` buffer (`[gate_0..gate_{inter-1}; up_0..up_{inter-1}]`).
pub fn map_source_to_w13_deinterleaved(
    source_idx: usize,
    inter: usize,
    hidden: usize,
) -> CoreResult<usize> {
    let _ = check_w13_bounds(source_idx, inter, hidden)?;
    let src_row = source_idx / hidden;
    let col = source_idx % hidden;
    let j = src_row / 2;
    let dst_row = if src_row % 2 == 0 { j } else { inter + j };
    Ok(dst_row * hidden + col)
}

/// Maps a flat runtime chronological short-convolution weight index (`[channels, n_conv]`,
/// `c * n_conv + k` where `k = n_conv - 1` is lag `0`) back to its HuggingFace `static_w`
/// source index (`[n_conv, channels]`, `lag * channels + c`).
pub fn map_short_conv_coord_inverse(
    runtime_idx: usize,
    n_conv: usize,
    channels: usize,
) -> CoreResult<usize> {
    let _ = check_sconv_bounds(runtime_idx, n_conv, channels)?;
    let c = runtime_idx / n_conv;
    let k = runtime_idx % n_conv;
    let lag = n_conv - 1 - k;
    Ok(lag * channels + c)
}

/// Forward counterpart of [`map_short_conv_coord_inverse`]: maps a flat HuggingFace `static_w`
/// index (`[n_conv, channels]`, `lag * channels + c`) into runtime chronological `[channels, n_conv]`.
pub fn map_source_to_short_conv_coord(
    source_idx: usize,
    n_conv: usize,
    channels: usize,
) -> CoreResult<usize> {
    let _ = check_sconv_bounds(source_idx, n_conv, channels)?;
    let lag = source_idx / channels;
    let c = source_idx % channels;
    let k = n_conv - 1 - lag;
    Ok(c * n_conv + k)
}

fn check_w13_bounds(idx: usize, inter: usize, hidden: usize) -> CoreResult<usize> {
    if inter == 0 || hidden == 0 {
        return Err(CoreError::InvalidLayout(
            "w13 coordinate map requires inter > 0 and hidden > 0",
        ));
    }
    let total = 2_usize
        .checked_mul(inter)
        .and_then(|v| v.checked_mul(hidden))
        .ok_or(CoreError::InvalidLayout("w13 coordinate product overflow"))?;
    if idx >= total {
        return Err(CoreError::InvalidLayout(
            "w13 coordinate index out of bounds",
        ));
    }
    Ok(total)
}

fn check_sconv_bounds(idx: usize, n_conv: usize, channels: usize) -> CoreResult<usize> {
    if n_conv == 0 || channels == 0 {
        return Err(CoreError::InvalidLayout(
            "short_conv coordinate map requires n_conv > 0 and channels > 0",
        ));
    }
    let total = n_conv
        .checked_mul(channels)
        .ok_or(CoreError::InvalidLayout(
            "short_conv coordinate product overflow",
        ))?;
    if idx >= total {
        return Err(CoreError::InvalidLayout(
            "short_conv coordinate index out of bounds",
        ));
    }
    Ok(total)
}

// ============================================================================
// Streaming / Chunked Multi-Segment Payload Writer (`D02`, `§9.1`)
// ============================================================================

/// Segment payload source consumed by [`write_chunked_segments_synced`] without materializing a
/// monolithic whole-model `Vec<u8>` in RAM.
#[derive(Clone, Debug)]
pub enum PayloadSegmentSource<'a> {
    /// Borrowed in-memory byte slice streamed in `<= chunk_cap_bytes` windows.
    Bytes(&'a [u8]),
    /// Byte range `[offset, offset + len)` streamed directly from an immutable file shard on disk.
    FileRange {
        path: &'a Path,
        offset: u64,
        len: u64,
    },
    /// Deterministic zero padding of `len` bytes streamed via the bounded scratch buffer.
    ZeroPad { len: u64 },
}

impl<'a> From<&'a [u8]> for PayloadSegmentSource<'a> {
    fn from(slice: &'a [u8]) -> Self {
        Self::Bytes(slice)
    }
}

/// Auditable streaming write receipt returned by [`write_chunked_segments_synced`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkedWriteReceipt {
    pub total_bytes: u64,
    pub payload_sha256: String,
    /// Per-segment `(byte_offset, byte_len)` inside the output stream.
    pub segment_spans: Vec<(u64, u64)>,
    /// Per-segment lowercase SHA-256 hex digest.
    pub segment_sha256s: Vec<String>,
    /// Peak scratch buffer allocation in bytes (`<= chunk_cap_bytes`).
    pub max_scratch_bytes: usize,
}

/// Streams multiple payload segments sequentially to `writer` in bounded `<= chunk_cap_bytes`
/// chunks, computing both per-segment and full-payload SHA-256 digests and flushing `writer`
/// before returning (`§9.1`).
///
/// Fails closed on zero `chunk_cap_bytes`, `u64` offset overflow, out-of-bounds file ranges, or
/// truncated short reads (Gate 1).
pub fn write_chunked_segments_synced<W: Write>(
    writer: &mut W,
    chunk_cap_bytes: usize,
    segments: &[PayloadSegmentSource<'_>],
) -> CoreResult<ChunkedWriteReceipt> {
    if chunk_cap_bytes == 0 {
        return Err(CoreError::Config(
            "write_chunked_segments_synced requires chunk_cap_bytes >= 1",
        ));
    }

    let need_scratch = segments
        .iter()
        .filter_map(|s| match s {
            PayloadSegmentSource::Bytes(_) => None,
            PayloadSegmentSource::FileRange { len, .. } | PayloadSegmentSource::ZeroPad { len } => {
                Some((*len).min(chunk_cap_bytes as u64) as usize)
            }
        })
        .max()
        .unwrap_or(0);
    let mut scratch = vec![0_u8; need_scratch];

    let mut total_hasher = Sha256Stream::new();
    let mut cursor = 0_u64;
    let mut segment_spans = Vec::with_capacity(segments.len());
    let mut segment_sha256s = Vec::with_capacity(segments.len());

    for seg in segments {
        let seg_start = cursor;
        let mut seg_hasher = Sha256Stream::new();
        let seg_len = match seg {
            PayloadSegmentSource::Bytes(bytes) => {
                for chunk in bytes.chunks(chunk_cap_bytes) {
                    writer.write_all(chunk).map_err(|e| {
                        CoreError::IoError(format!("chunked segment write failed: {e}"))
                    })?;
                    seg_hasher.update(chunk);
                    total_hasher.update(chunk);
                }
                bytes.len() as u64
            }
            PayloadSegmentSource::FileRange { path, offset, len } => {
                let mut file = File::open(path).map_err(|e| {
                    CoreError::IoError(format!(
                        "failed to open segment source {}: {e}",
                        path.display()
                    ))
                })?;
                let meta_len = file
                    .metadata()
                    .map_err(|e| {
                        CoreError::IoError(format!(
                            "failed to stat segment source {}: {e}",
                            path.display()
                        ))
                    })?
                    .len();
                let end = offset.checked_add(*len).ok_or(CoreError::InvalidLayout(
                    "FileRange offset + len overflow in write_chunked_segments_synced",
                ))?;
                if end > meta_len {
                    return Err(CoreError::ArtifactCorrupted(
                        "FileRange exceeds physical file length (short read refused)",
                    ));
                }
                file.seek(SeekFrom::Start(*offset)).map_err(|e| {
                    CoreError::IoError(format!(
                        "failed to seek segment source {}: {e}",
                        path.display()
                    ))
                })?;
                let mut rem = *len;
                while rem > 0 {
                    let take = (rem.min(chunk_cap_bytes as u64)) as usize;
                    file.read_exact(&mut scratch[..take]).map_err(|e| {
                        CoreError::IoError(format!(
                            "short or failed read on {}: {e}",
                            path.display()
                        ))
                    })?;
                    writer.write_all(&scratch[..take]).map_err(|e| {
                        CoreError::IoError(format!("chunked file segment write failed: {e}"))
                    })?;
                    seg_hasher.update(&scratch[..take]);
                    total_hasher.update(&scratch[..take]);
                    rem -= take as u64;
                }
                *len
            }
            PayloadSegmentSource::ZeroPad { len } => {
                scratch.fill(0);
                let mut rem = *len;
                while rem > 0 {
                    let take = (rem.min(chunk_cap_bytes as u64)) as usize;
                    writer.write_all(&scratch[..take]).map_err(|e| {
                        CoreError::IoError(format!("chunked zero-pad write failed: {e}"))
                    })?;
                    seg_hasher.update(&scratch[..take]);
                    total_hasher.update(&scratch[..take]);
                    rem -= take as u64;
                }
                *len
            }
        };

        cursor = cursor.checked_add(seg_len).ok_or(CoreError::InvalidLayout(
            "cumulative payload byte offset overflow in write_chunked_segments_synced",
        ))?;
        segment_spans.push((seg_start, seg_len));
        segment_sha256s.push(seg_hasher.finalize_hex());
    }

    writer
        .flush()
        .map_err(|e| CoreError::IoError(format!("chunked payload flush failed: {e}")))?;

    Ok(ChunkedWriteReceipt {
        total_bytes: cursor,
        payload_sha256: total_hasher.finalize_hex(),
        segment_spans,
        segment_sha256s,
        max_scratch_bytes: scratch.len(),
    })
}

// ============================================================================
// Internal Descriptor Helpers
// ============================================================================

fn mismatch_err(
    tensor_or_scope: &str,
    config_field: &str,
    expected: impl Into<String>,
    actual: impl Into<String>,
) -> CoreError {
    CoreError::compose(ComposeDiagnostic::new(
        ComposeErrorCode::PortSemantics,
        "",
        Some(tensor_or_scope.to_string()),
        Some(config_field.to_string()),
        expected,
        actual,
        "align Inkling-2 config/preset fields with actual bound tensor shapes before allocating KV or device memory (C01)",
    ))
}

fn find_any<'a>(
    by_name: &BTreeMap<&str, &'a Inkling2BoundTensorDesc>,
    candidates: &[&str],
) -> Option<&'a Inkling2BoundTensorDesc> {
    for &c in candidates {
        if let Some(&t) = by_name.get(c) {
            return Some(t);
        }
    }
    None
}

fn find_layer_tensor<'a>(
    by_name: &BTreeMap<&str, &'a Inkling2BoundTensorDesc>,
    layer_idx: usize,
    suffixes: &[&str],
) -> Option<&'a Inkling2BoundTensorDesc> {
    for &sfx in suffixes {
        for candidate in [
            format!("model.layers.{layer_idx}.{sfx}"),
            format!("language_model.model.layers.{layer_idx}.{sfx}"),
            format!("layers.{layer_idx}.{sfx}"),
            format!("blk.{layer_idx}.{sfx}"),
        ] {
            if let Some(&t) = by_name.get(candidate.as_str()) {
                return Some(t);
            }
        }
    }
    None
}

fn extract_indexed_segment(name: &str, prefix: &str) -> Option<usize> {
    let idx = name.find(prefix)?;
    let rest = &name[idx + prefix.len()..];
    let digits_end = rest.find('.').unwrap_or(rest.len());
    rest[..digits_end].parse::<usize>().ok()
}

fn check_1d_exact(
    t: &Inkling2BoundTensorDesc,
    expected_len: usize,
    config_field: &str,
) -> CoreResult<()> {
    if t.shape != [expected_len] {
        return Err(mismatch_err(
            &t.name,
            config_field,
            format!("[{expected_len}]"),
            format!("{} shape={:?}", t.name, t.shape),
        ));
    }
    Ok(())
}

fn check_2d_exact(
    t: &Inkling2BoundTensorDesc,
    expected_out: usize,
    expected_in: usize,
    config_field: &str,
) -> CoreResult<()> {
    let Some((out_d, in_d)) = t.dims_2d_out_in() else {
        return Err(mismatch_err(
            &t.name,
            config_field,
            format!("2D [{expected_out}, {expected_in}]"),
            format!("{} shape={:?}", t.name, t.shape),
        ));
    };
    if out_d != expected_out || in_d != expected_in {
        return Err(mismatch_err(
            &t.name,
            config_field,
            format!("[{expected_out}, {expected_in}]"),
            format!("{} shape={:?} (out={out_d}, in={in_d})", t.name, t.shape),
        ));
    }
    Ok(())
}

fn check_3d_exact(
    t: &Inkling2BoundTensorDesc,
    expected_e: usize,
    expected_out: usize,
    expected_in: usize,
    config_field: &str,
) -> CoreResult<()> {
    let Some((e_d, out_d, in_d)) = t.dims_3d_exp_out_in() else {
        return Err(mismatch_err(
            &t.name,
            config_field,
            format!("3D [{expected_e}, {expected_out}, {expected_in}]"),
            format!("{} shape={:?}", t.name, t.shape),
        ));
    };
    if e_d != expected_e || out_d != expected_out || in_d != expected_in {
        return Err(mismatch_err(
            &t.name,
            config_field,
            format!("[{expected_e}, {expected_out}, {expected_in}]"),
            format!(
                "{} shape={:?} (experts={e_d}, out={out_d}, in={in_d})",
                t.name, t.shape
            ),
        ));
    }
    Ok(())
}

/// Synthesizes a complete matching bound tensor descriptor list for `spec` (used by unit tests
/// and preflight schema checks).
#[must_use]
pub fn build_expected_bound_descriptors_for_spec(
    spec: &Inkling2TopologySpec,
) -> Vec<Inkling2BoundTensorDesc> {
    let h = spec.hidden_size;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    let n_exp = spec.n_routed_experts;
    let inter = spec.intermediate_size;
    let n_conv = spec.sconv_kernel_size.max(1);
    let block = spec.attn_res_block_size.max(1);
    let d_rel = 4_usize;

    let mut out = Vec::new();
    out.push(Inkling2BoundTensorDesc::row_major(
        "model.embed_tokens.weight",
        vec![spec.vocab_size, h],
    ));
    out.push(Inkling2BoundTensorDesc::row_major(
        "model.norm.weight",
        vec![h],
    ));
    out.push(Inkling2BoundTensorDesc::row_major(
        "lm_head.weight",
        vec![spec.vocab_size, h],
    ));

    for l in 0..spec.num_hidden_layers {
        let is_swa = (l + 1) % block != 0;
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![q_dim, h],
        ));
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![kv_dim, h],
        ));
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![kv_dim, h],
        ));
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![h, q_dim],
        ));
        let rel_ext = if is_swa { 64 } else { 128 };
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.self_attn.rel_bias"),
            vec![rel_ext, d_rel],
        ));
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.self_attn.rel_proj.weight"),
            vec![spec.num_attention_heads * d_rel, h],
        ));
        if !is_swa {
            out.push(Inkling2BoundTensorDesc::row_major(
                format!("model.layers.{l}.self_attn.dynamic_k_sconv.weight"),
                vec![spec.num_key_value_heads * n_conv, h],
            ));
            out.push(Inkling2BoundTensorDesc::row_major(
                format!("model.layers.{l}.self_attn.dynamic_v_sconv.weight"),
                vec![spec.num_key_value_heads * n_conv, h],
            ));
        }
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.mlp.gate.weight"),
            vec![n_exp, h],
        ));
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.mlp.experts.w13_weight"),
            vec![n_exp, 2 * inter, h],
        ));
        out.push(Inkling2BoundTensorDesc::row_major(
            format!("model.layers.{l}.mlp.experts.w2_weight"),
            vec![n_exp, h, inter],
        ));
    }

    let core_len = spec.loop_end.saturating_sub(spec.loop_start);
    if spec.num_passes > 1 || spec.is_varloop {
        for c in 0..core_len {
            out.push(Inkling2BoundTensorDesc::row_major(
                format!("model.loop_layers.{c}.msg_query"),
                vec![4, h],
            ));
            for i in 0..4 {
                out.push(Inkling2BoundTensorDesc::row_major(
                    format!("model.loop_layers.{c}.ctrls.{i}.down_weight"),
                    vec![spec.gate_rank, 2 * h],
                ));
                out.push(Inkling2BoundTensorDesc::row_major(
                    format!("model.loop_layers.{c}.ctrls.{i}.gain_weight"),
                    vec![h, spec.gate_rank],
                ));
                out.push(Inkling2BoundTensorDesc::row_major(
                    format!("model.loop_layers.{c}.ctrls.{i}.forget_weight"),
                    vec![h, spec.gate_rank],
                ));
            }
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::inkling2_hf_causal_load::{
        deinterleave_hf_w13_gate_up, transpose_and_reverse_static_sconv,
    };
    use std::collections::BTreeSet;

    #[test]
    fn c01_resolves_all_three_presets_including_q3072_ne_h2304_and_rejects_cross_preset_mismatch() {
        let presets = [
            Inkling2PresetKind::OfficialMini24Q8Kv,
            Inkling2PresetKind::LoopConfig18Q6Kv,
            Inkling2PresetKind::VarLoopRef2048,
        ];

        // Ambiguous generic `"inkling2-mini"` name MUST fail closed.
        assert!(Inkling2PresetKind::parse_unambiguous("inkling2-mini").is_err());

        for p in presets {
            let spec = p.canonical_spec();
            let tensors = build_expected_bound_descriptors_for_spec(&spec);
            let verified =
                VerifiedInkling2Topology::resolve_verified(&spec, Some(p), &tensors).unwrap();
            assert_eq!(verified.matched_preset, Some(p));
            if p == Inkling2PresetKind::OfficialMini24Q8Kv {
                // Q output width 24*128 = 3072 != hidden_size 2304 is strictly VALID!
                assert_eq!(verified.q_proj_width, 3072);
                assert_eq!(verified.spec.hidden_size, 2304);
                assert_ne!(verified.q_proj_width, verified.spec.hidden_size);
                assert_eq!(verified.gqa_group_size, 3);
                assert_eq!(verified.padded_vocab_size, 201_024);
                assert_eq!(verified.unpadded_vocab_size, 200_058);
            }

            // Negative control (`C01`): pairing preset `p` with ANY other preset's real tensors
            // or preset tag MUST fail closed naming both the config field and offending tensor/preset!
            for other in presets {
                if other == p {
                    continue;
                }
                let other_tensors =
                    build_expected_bound_descriptors_for_spec(&other.canonical_spec());
                let err_tensors =
                    VerifiedInkling2Topology::resolve_verified(&spec, Some(p), &other_tensors)
                        .unwrap_err();
                let msg = err_tensors.to_string();
                assert!(
                    msg.contains("weight")
                        || msg.contains("vocab_size")
                        || msg.contains("hidden_size"),
                    "unexpected error message: {msg}"
                );

                let err_preset =
                    VerifiedInkling2Topology::resolve_verified(&spec, Some(other), &tensors)
                        .unwrap_err();
                assert_eq!(
                    err_preset.compose_code(),
                    Some(ComposeErrorCode::PortSemantics)
                );
            }
        }
    }

    #[test]
    fn c01_negative_controls_catch_o_proj_mismatch_swa_global_violation_and_loop_ctrl_corruption() {
        let spec = Inkling2PresetKind::OfficialMini24Q8Kv.canonical_spec();
        let base_tensors = build_expected_bound_descriptors_for_spec(&spec);

        // 1. O-proj input width mismatch against Q-proj output width (2304 instead of 3072).
        let mut bad_o = base_tensors.clone();
        let o_entry = bad_o
            .iter_mut()
            .find(|t| t.name == "model.layers.0.self_attn.o_proj.weight")
            .unwrap();
        o_entry.shape = vec![2304, 2304];
        let err_o = VerifiedInkling2Topology::resolve_verified(&spec, None, &bad_o).unwrap_err();
        let err_o_str = err_o.to_string();
        assert!(err_o_str.contains("model.layers.0.self_attn.o_proj.weight"));
        assert!(err_o_str.contains("num_attention_heads"));

        // 2. Global dynamic short-conv tensor placed on SWA layer 0 (`(0+1) % 6 != 0`).
        let mut bad_swa = base_tensors.clone();
        bad_swa.push(Inkling2BoundTensorDesc::row_major(
            "model.layers.0.self_attn.dynamic_k_sconv.weight",
            vec![8 * 4, 2304],
        ));
        let err_swa =
            VerifiedInkling2Topology::resolve_verified(&spec, None, &bad_swa).unwrap_err();
        assert!(err_swa.to_string().contains("global_layer_table"));

        // 3. Wrong loop controller gate_rank (32 instead of 64).
        let mut bad_ctrl = base_tensors;
        let ctrl_entry = bad_ctrl
            .iter_mut()
            .find(|t| t.name == "model.loop_layers.3.ctrls.2.down_weight")
            .unwrap();
        ctrl_entry.shape = vec![32, 2 * 2304];
        let err_ctrl =
            VerifiedInkling2Topology::resolve_verified(&spec, None, &bad_ctrl).unwrap_err();
        assert!(err_ctrl.to_string().contains("gate_rank"));
        assert!(
            err_ctrl
                .to_string()
                .contains("model.loop_layers.3.ctrls.2.down_weight")
        );
    }

    #[test]
    fn w13_and_short_conv_coordinate_inverse_maps_are_exact_bijections() {
        let inter = 7;
        let hidden = 11;
        let raw_w13: Vec<f32> = (0..(2 * inter * hidden)).map(|i| (i + 1) as f32).collect();
        let deint = deinterleave_hf_w13_gate_up(&raw_w13, inter, hidden);

        let mut seen_src = BTreeSet::new();
        for (d_idx, &val) in deint.iter().enumerate() {
            let s_idx = map_w13_deinterleaved_to_source(d_idx, inter, hidden).unwrap();
            assert!(seen_src.insert(s_idx));
            assert_eq!(raw_w13[s_idx], val);
            assert_eq!(
                map_source_to_w13_deinterleaved(s_idx, inter, hidden).unwrap(),
                d_idx
            );
        }
        assert_eq!(seen_src.len(), raw_w13.len());
        assert!(map_w13_deinterleaved_to_source(raw_w13.len(), inter, hidden).is_err());
        assert!(map_w13_deinterleaved_to_source(0, 0, hidden).is_err());

        // Short-conv transpose+reverse inverse verification.
        let n_conv = 4;
        let channels = 9;
        let raw_sc: Vec<f32> = (0..(n_conv * channels))
            .map(|i| (i * 3 + 5) as f32)
            .collect();
        let runtime_sc = transpose_and_reverse_static_sconv(&raw_sc, n_conv, channels).unwrap();
        let mut seen_sc = BTreeSet::new();
        for (r_idx, &val) in runtime_sc.iter().enumerate() {
            let s_idx = map_short_conv_coord_inverse(r_idx, n_conv, channels).unwrap();
            assert!(seen_sc.insert(s_idx));
            assert_eq!(raw_sc[s_idx], val);
            assert_eq!(
                map_source_to_short_conv_coord(s_idx, n_conv, channels).unwrap(),
                r_idx
            );
        }
        assert_eq!(seen_sc.len(), raw_sc.len());
        assert!(map_short_conv_coord_inverse(raw_sc.len(), n_conv, channels).is_err());
    }

    #[test]
    fn chunked_segment_writer_streams_file_ranges_and_rejects_short_reads() {
        let tmp_path =
            std::env::temp_dir().join(format!("tv_d02_chunked_seg_{}.bin", std::process::id()));
        let disk_bytes: Vec<u8> = (0..257).map(|i| (i % 251) as u8).collect();
        std::fs::write(&tmp_path, &disk_bytes).unwrap();

        let seg_a = b"TVQPACK_HEAD_SEGMENT";
        let segs = [
            PayloadSegmentSource::Bytes(seg_a),
            PayloadSegmentSource::FileRange {
                path: &tmp_path,
                offset: 17,
                len: 193,
            },
            PayloadSegmentSource::ZeroPad { len: 15 },
        ];

        let mut sink = Vec::new();
        let receipt = write_chunked_segments_synced(&mut sink, 32, &segs).unwrap();
        assert!(receipt.max_scratch_bytes <= 32);
        assert_eq!(receipt.total_bytes, (seg_a.len() + 193 + 15) as u64);

        let mut expected = Vec::new();
        expected.extend_from_slice(seg_a);
        expected.extend_from_slice(&disk_bytes[17..17 + 193]);
        expected.extend_from_slice(&[0_u8; 15]);
        assert_eq!(sink, expected);
        assert_eq!(receipt.payload_sha256, sha256_hex(&expected));

        // Negative control: out-of-bounds FileRange (short read) MUST fail closed!
        let bad_segs = [PayloadSegmentSource::FileRange {
            path: &tmp_path,
            offset: 200,
            len: 100,
        }];
        let mut bad_sink = Vec::new();
        assert!(write_chunked_segments_synced(&mut bad_sink, 32, &bad_segs).is_err());

        let _ = std::fs::remove_file(&tmp_path);
    }
}
