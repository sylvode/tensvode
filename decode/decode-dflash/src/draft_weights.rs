//! Full `DFlash2DraftModel` weight loader, candidate selector, and non-causal forward pass.
//!
//! Matches the HuggingFace `DFlash2DraftModel` SafeTensors layout (global projection/norm weights,
//! rank-factorized candidate selector codebooks, and `num_hidden_layers` non-causal QK-Norm GQA +
//! SwiGLU + optional dynamic convolution mixing blocks).

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::HiddenTapBuffer;

use crate::DFlashProposal;
use crate::draft_loader::DFlash2DraftSpec;

const DEFAULT_RMS_NORM_EPS: f32 = 1e-6;
const DEFAULT_ROPE_THETA: f32 = 1_000_000.0;

/// Dynamic local convolution mixing weights attached to an attention or MLP sublayer.
#[derive(Clone, Debug)]
pub struct DFlash2ConvMixingWeights {
    /// Base kernel of shape `[conv_kernel_size, 2, hidden_size]`.
    pub base_kernel: Vec<f32>,
    /// Dynamic kernel projection of shape `[conv_proj_dim, hidden_size]`.
    pub kernel_projection_weight: Vec<f32>,
    pub kernel_size: usize,
    pub group_size: usize,
    pub proj_dim: usize,
}

/// Rank-factorized candidate selector narrowing the full vocabulary to `selector_top_k` tokens.
#[derive(Clone, Debug)]
pub struct DFlash2CandidateSelector {
    /// Hidden-to-rank projection of shape `[selector_rank, hidden_size]`.
    pub hidden_projection_weight: Vec<f32>,
    /// Predecessor token codebook of shape `[vocab_size, selector_rank]`.
    pub predecessor_codebook: Vec<f32>,
    /// Successor token codebook of shape `[vocab_size, selector_rank]`.
    pub successor_codebook: Vec<f32>,
    pub selector_rank: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
}

/// Per-layer weights for a single non-causal `DFlash2DraftModel` transformer block.
#[derive(Clone, Debug)]
pub struct DFlash2DraftLayerWeights {
    pub input_layernorm_weight: Vec<f32>,
    pub post_attention_layernorm_weight: Vec<f32>,
    pub q_proj_weight: Vec<f32>,
    pub k_proj_weight: Vec<f32>,
    pub v_proj_weight: Vec<f32>,
    pub o_proj_weight: Vec<f32>,
    pub q_norm_weight: Vec<f32>,
    pub k_norm_weight: Vec<f32>,
    pub attention_conv: Option<DFlash2ConvMixingWeights>,
    pub mlp_gate_proj_weight: Vec<f32>,
    pub mlp_up_proj_weight: Vec<f32>,
    pub mlp_down_proj_weight: Vec<f32>,
    pub mlp_conv: Option<DFlash2ConvMixingWeights>,
}

/// Executable runtime for `DFlash2DraftModel` with validated weights and full non-causal
/// block-parallel forward pass.
#[derive(Clone, Debug)]
pub struct DFlash2DraftModelRuntime {
    spec: DFlash2DraftSpec,
    /// Target tap fusion projection of shape `[hidden_size, target_layer_ids.len() * hidden_size]`.
    fc_weight: Vec<f32>,
    /// RMSNorm applied after `fc` projection, shape `[hidden_size]`.
    hidden_norm_weight: Vec<f32>,
    /// Final RMSNorm applied after all draft layers, shape `[hidden_size]`.
    norm_weight: Vec<f32>,
    candidate_selector: DFlash2CandidateSelector,
    layers: Vec<DFlash2DraftLayerWeights>,
    rms_norm_eps: f32,
}

impl DFlash2DraftModelRuntime {
    /// Returns the canonical SafeTensors tensor names expected for `spec`.
    #[must_use]
    pub fn expected_tensor_names(spec: &DFlash2DraftSpec, include_conv: bool) -> Vec<String> {
        let mut names = vec![
            "fc.weight".to_string(),
            "hidden_norm.weight".to_string(),
            "norm.weight".to_string(),
            "candidate_selector.hidden_projection.weight".to_string(),
            "candidate_selector.predecessor_codebook".to_string(),
            "candidate_selector.successor_codebook".to_string(),
        ];
        for i in 0..spec.num_hidden_layers {
            names.push(format!("layers.{i}.input_layernorm.weight"));
            names.push(format!("layers.{i}.post_attention_layernorm.weight"));
            names.push(format!("layers.{i}.self_attn.q_proj.weight"));
            names.push(format!("layers.{i}.self_attn.k_proj.weight"));
            names.push(format!("layers.{i}.self_attn.v_proj.weight"));
            names.push(format!("layers.{i}.self_attn.o_proj.weight"));
            names.push(format!("layers.{i}.self_attn.q_norm.weight"));
            names.push(format!("layers.{i}.self_attn.k_norm.weight"));
            if include_conv {
                names.push(format!("layers.{i}.attention_conv.base_kernel"));
                names.push(format!(
                    "layers.{i}.attention_conv.kernel_projection.weight"
                ));
            }
            names.push(format!("layers.{i}.mlp.gate_proj.weight"));
            names.push(format!("layers.{i}.mlp.up_proj.weight"));
            names.push(format!("layers.{i}.mlp.down_proj.weight"));
            if include_conv {
                names.push(format!("layers.{i}.mlp_conv.base_kernel"));
                names.push(format!("layers.{i}.mlp_conv.kernel_projection.weight"));
            }
        }
        names
    }

    /// Loads and validates a `DFlash2DraftModelRuntime` from a flat `name -> f32` weight map.
    ///
    /// Rejects missing required tensors, shape mismatches, half-populated optional convolution
    /// pairs, and non-finite weights.
    pub fn from_weight_map(
        spec: DFlash2DraftSpec,
        map: &BTreeMap<String, Vec<f32>>,
    ) -> CoreResult<Self> {
        validate_spec_dimensions(&spec)?;

        let h = spec.hidden_size;
        let num_taps = spec.target_layer_ids.len();
        let fc_in = num_taps.checked_mul(h).ok_or(CoreError::InvalidLayout(
            "DFlash2 fc input dimension overflow",
        ))?;
        let fc_len = h.checked_mul(fc_in).ok_or(CoreError::InvalidLayout(
            "DFlash2 fc weight length overflow",
        ))?;
        let q_dim = spec
            .num_attention_heads
            .checked_mul(spec.head_dim)
            .ok_or(CoreError::InvalidLayout("DFlash2 q_dim overflow"))?;
        let kv_dim = spec
            .num_key_value_heads
            .checked_mul(spec.head_dim)
            .ok_or(CoreError::InvalidLayout("DFlash2 kv_dim overflow"))?;
        let inter = spec.intermediate_size;
        let rank = spec.selector_rank;
        let vocab = spec.vocab_size;

        let fc_weight = take_tensor(map, "fc.weight", fc_len)?;
        let hidden_norm_weight = take_tensor(map, "hidden_norm.weight", h)?;
        let norm_weight = take_tensor(map, "norm.weight", h)?;

        let sel_proj_len = rank.checked_mul(h).ok_or(CoreError::InvalidLayout(
            "DFlash2 selector hidden_projection length overflow",
        ))?;
        let codebook_len = vocab.checked_mul(rank).ok_or(CoreError::InvalidLayout(
            "DFlash2 selector codebook length overflow",
        ))?;
        let candidate_selector = DFlash2CandidateSelector {
            hidden_projection_weight: take_tensor(
                map,
                "candidate_selector.hidden_projection.weight",
                sel_proj_len,
            )?,
            predecessor_codebook: take_tensor(
                map,
                "candidate_selector.predecessor_codebook",
                codebook_len,
            )?,
            successor_codebook: take_tensor(
                map,
                "candidate_selector.successor_codebook",
                codebook_len,
            )?,
            selector_rank: rank,
            vocab_size: vocab,
            hidden_size: h,
        };

        let q_proj_len = q_dim
            .checked_mul(h)
            .ok_or(CoreError::InvalidLayout("DFlash2 q_proj length overflow"))?;
        let kv_proj_len = kv_dim
            .checked_mul(h)
            .ok_or(CoreError::InvalidLayout("DFlash2 kv_proj length overflow"))?;
        let o_proj_len = h
            .checked_mul(q_dim)
            .ok_or(CoreError::InvalidLayout("DFlash2 o_proj length overflow"))?;
        let mlp_up_len = inter
            .checked_mul(h)
            .ok_or(CoreError::InvalidLayout("DFlash2 mlp proj length overflow"))?;
        let mlp_down_len = h
            .checked_mul(inter)
            .ok_or(CoreError::InvalidLayout("DFlash2 mlp down length overflow"))?;

        let mut layers = Vec::with_capacity(spec.num_hidden_layers);
        for i in 0..spec.num_hidden_layers {
            let input_layernorm_weight =
                take_tensor(map, &format!("layers.{i}.input_layernorm.weight"), h)?;
            let post_attention_layernorm_weight = take_tensor(
                map,
                &format!("layers.{i}.post_attention_layernorm.weight"),
                h,
            )?;
            let q_proj_weight = take_tensor(
                map,
                &format!("layers.{i}.self_attn.q_proj.weight"),
                q_proj_len,
            )?;
            let k_proj_weight = take_tensor(
                map,
                &format!("layers.{i}.self_attn.k_proj.weight"),
                kv_proj_len,
            )?;
            let v_proj_weight = take_tensor(
                map,
                &format!("layers.{i}.self_attn.v_proj.weight"),
                kv_proj_len,
            )?;
            let o_proj_weight = take_tensor(
                map,
                &format!("layers.{i}.self_attn.o_proj.weight"),
                o_proj_len,
            )?;
            let q_norm_weight = take_tensor(
                map,
                &format!("layers.{i}.self_attn.q_norm.weight"),
                spec.head_dim,
            )?;
            let k_norm_weight = take_tensor(
                map,
                &format!("layers.{i}.self_attn.k_norm.weight"),
                spec.head_dim,
            )?;
            let attention_conv = take_optional_conv(
                map,
                &format!("layers.{i}.attention_conv.base_kernel"),
                &format!("layers.{i}.attention_conv.kernel_projection.weight"),
                &spec,
            )?;
            let mlp_gate_proj_weight =
                take_tensor(map, &format!("layers.{i}.mlp.gate_proj.weight"), mlp_up_len)?;
            let mlp_up_proj_weight =
                take_tensor(map, &format!("layers.{i}.mlp.up_proj.weight"), mlp_up_len)?;
            let mlp_down_proj_weight = take_tensor(
                map,
                &format!("layers.{i}.mlp.down_proj.weight"),
                mlp_down_len,
            )?;
            let mlp_conv = take_optional_conv(
                map,
                &format!("layers.{i}.mlp_conv.base_kernel"),
                &format!("layers.{i}.mlp_conv.kernel_projection.weight"),
                &spec,
            )?;

            layers.push(DFlash2DraftLayerWeights {
                input_layernorm_weight,
                post_attention_layernorm_weight,
                q_proj_weight,
                k_proj_weight,
                v_proj_weight,
                o_proj_weight,
                q_norm_weight,
                k_norm_weight,
                attention_conv,
                mlp_gate_proj_weight,
                mlp_up_proj_weight,
                mlp_down_proj_weight,
                mlp_conv,
            });
        }

        Ok(Self {
            spec,
            fc_weight,
            hidden_norm_weight,
            norm_weight,
            candidate_selector,
            layers,
            rms_norm_eps: DEFAULT_RMS_NORM_EPS,
        })
    }

    /// Builds a deterministic, variance-scaled `DFlash2DraftModelRuntime` for testing and
    /// benchmarking without loading an on-disk checkpoint.
    pub fn deterministic_scaled(spec: DFlash2DraftSpec, seed: u64) -> CoreResult<Self> {
        validate_spec_dimensions(&spec)?;

        let mut rng = SplitMix64::new(seed);
        let mut map = BTreeMap::new();

        let h = spec.hidden_size;
        let fc_in = spec
            .target_layer_ids
            .len()
            .checked_mul(h)
            .ok_or(CoreError::InvalidLayout(
                "DFlash2 fc input dimension overflow",
            ))?;
        let q_dim = spec
            .num_attention_heads
            .checked_mul(spec.head_dim)
            .ok_or(CoreError::InvalidLayout("DFlash2 q_dim overflow"))?;
        let kv_dim = spec
            .num_key_value_heads
            .checked_mul(spec.head_dim)
            .ok_or(CoreError::InvalidLayout("DFlash2 kv_dim overflow"))?;
        let inter = spec.intermediate_size;
        let rank = spec.selector_rank;
        let vocab = spec.vocab_size;

        let fc_scale = 1.0 / (fc_in as f32).sqrt();
        let h_scale = 1.0 / (h as f32).sqrt();
        let q_scale = 1.0 / (q_dim as f32).sqrt();
        let inter_scale = 1.0 / (inter as f32).sqrt();
        let rank_scale = 1.0 / (rank as f32).sqrt();

        map.insert("fc.weight".to_string(), rng.scaled_vec(h * fc_in, fc_scale));
        map.insert("hidden_norm.weight".to_string(), vec![1.0_f32; h]);
        map.insert("norm.weight".to_string(), vec![1.0_f32; h]);
        map.insert(
            "candidate_selector.hidden_projection.weight".to_string(),
            rng.scaled_vec(rank * h, h_scale),
        );
        map.insert(
            "candidate_selector.predecessor_codebook".to_string(),
            rng.scaled_vec(vocab * rank, rank_scale),
        );
        map.insert(
            "candidate_selector.successor_codebook".to_string(),
            rng.scaled_vec(vocab * rank, rank_scale),
        );

        let conv_dims = compute_conv_dims(&spec);
        for i in 0..spec.num_hidden_layers {
            map.insert(
                format!("layers.{i}.input_layernorm.weight"),
                vec![1.0_f32; h],
            );
            map.insert(
                format!("layers.{i}.post_attention_layernorm.weight"),
                vec![1.0_f32; h],
            );
            map.insert(
                format!("layers.{i}.self_attn.q_proj.weight"),
                rng.scaled_vec(q_dim * h, h_scale),
            );
            map.insert(
                format!("layers.{i}.self_attn.k_proj.weight"),
                rng.scaled_vec(kv_dim * h, h_scale),
            );
            map.insert(
                format!("layers.{i}.self_attn.v_proj.weight"),
                rng.scaled_vec(kv_dim * h, h_scale),
            );
            map.insert(
                format!("layers.{i}.self_attn.o_proj.weight"),
                rng.scaled_vec(h * q_dim, q_scale),
            );
            map.insert(
                format!("layers.{i}.self_attn.q_norm.weight"),
                vec![1.0_f32; spec.head_dim],
            );
            map.insert(
                format!("layers.{i}.self_attn.k_norm.weight"),
                vec![1.0_f32; spec.head_dim],
            );
            map.insert(
                format!("layers.{i}.mlp.gate_proj.weight"),
                rng.scaled_vec(inter * h, h_scale),
            );
            map.insert(
                format!("layers.{i}.mlp.up_proj.weight"),
                rng.scaled_vec(inter * h, h_scale),
            );
            map.insert(
                format!("layers.{i}.mlp.down_proj.weight"),
                rng.scaled_vec(h * inter, inter_scale),
            );

            if let Some((base_len, proj_dim)) = conv_dims {
                let conv_scale = 0.05 * h_scale;
                map.insert(
                    format!("layers.{i}.attention_conv.base_kernel"),
                    rng.scaled_vec(base_len, 0.05),
                );
                map.insert(
                    format!("layers.{i}.attention_conv.kernel_projection.weight"),
                    rng.scaled_vec(proj_dim * h, conv_scale),
                );
                map.insert(
                    format!("layers.{i}.mlp_conv.base_kernel"),
                    rng.scaled_vec(base_len, 0.05),
                );
                map.insert(
                    format!("layers.{i}.mlp_conv.kernel_projection.weight"),
                    rng.scaled_vec(proj_dim * h, conv_scale),
                );
            }
        }

        Self::from_weight_map(spec, &map)
    }

    /// Returns the validated `DFlash2DraftSpec`.
    #[must_use]
    pub fn spec(&self) -> &DFlash2DraftSpec {
        &self.spec
    }

    /// Returns the rank-factorized candidate selector weights.
    #[must_use]
    pub fn candidate_selector(&self) -> &DFlash2CandidateSelector {
        &self.candidate_selector
    }

    /// Returns the loaded per-layer weights.
    #[must_use]
    pub fn layers(&self) -> &[DFlash2DraftLayerWeights] {
        &self.layers
    }

    /// Projects `hidden_row` through `candidate_selector.hidden_projection`, combines with
    /// `predecessor_codebook[predecessor_token]`, scores against `successor_codebook`, and returns
    /// the deterministic Top-`selector_top_k` candidate token IDs.
    pub fn select_top_k_candidates(
        &self,
        hidden_row: &[f32],
        predecessor_token: TokenId,
    ) -> CoreResult<Vec<TokenId>> {
        let sel = &self.candidate_selector;
        if hidden_row.len() != sel.hidden_size {
            return Err(CoreError::InvalidLayout(
                "select_top_k_candidates hidden_row length does not match hidden_size",
            ));
        }
        ensure_all_finite(
            hidden_row,
            "non-finite value in hidden_row for candidate selection",
        )?;
        let pred_idx = predecessor_token.0 as usize;
        if pred_idx >= sel.vocab_size {
            return Err(CoreError::InvalidLayout(
                "predecessor_token exceeds DFlash2 vocab_size",
            ));
        }

        let rank = sel.selector_rank;
        let mut query = linear_matvec(
            &sel.hidden_projection_weight,
            hidden_row,
            rank,
            sel.hidden_size,
        );
        let pred_slice = &sel.predecessor_codebook[pred_idx * rank..(pred_idx + 1) * rank];
        for r in 0..rank {
            query[r] += pred_slice[r];
        }

        let top_k = self.spec.selector_top_k.min(sel.vocab_size);
        if top_k == 0 {
            return Err(CoreError::Config("DFlash2 selector_top_k must be > 0"));
        }

        // Maintain a descending-sorted top-k buffer (tie-broken by smaller TokenId) in O(V * k)
        // worst-case / O(V) typical without allocating a full-vocab sort buffer.
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
        for v in 0..sel.vocab_size {
            let succ_slice = &sel.successor_codebook[v * rank..(v + 1) * rank];
            let score = dot_slice(&query, succ_slice);
            if !score.is_finite() {
                return Err(CoreError::NumericalFault(
                    "non-finite candidate selector score",
                ));
            }
            let tok = v as u32;
            if top.len() < top_k || is_better_candidate(tok, score, top[top.len() - 1]) {
                let mut pos = top.len();
                while pos > 0 && is_better_candidate(tok, score, top[pos - 1]) {
                    pos -= 1;
                }
                top.insert(pos, (tok, score));
                if top.len() > top_k {
                    top.pop();
                }
            }
        }

        Ok(top.into_iter().map(|(id, _)| TokenId(id)).collect())
    }

    /// Runs the full non-causal `DFlash2DraftModel` forward pass conditioned on `taps` and
    /// `frontier_token`, narrows each draft slot `1..block_size` via `select_top_k_candidates`,
    /// and invokes `target_lm_head_score` to select greedy draft tokens.
    ///
    /// Always sets `has_exact_conditional_q = false` whenever at least one draft token is proposed
    /// so `DFlashProposal::validate_verification_mode` locks verification to deterministic greedy.
    pub fn propose_block(
        &self,
        frontier_token: TokenId,
        taps: &HiddenTapBuffer,
        target_embed_row: impl Fn(TokenId) -> CoreResult<Vec<f32>>,
        target_lm_head_score: impl Fn(&[f32], &[TokenId]) -> CoreResult<TokenId>,
    ) -> CoreResult<DFlashProposal> {
        let h = self.spec.hidden_size;
        if (frontier_token.0 as usize) >= self.spec.vocab_size {
            return Err(CoreError::InvalidLayout(
                "frontier_token exceeds DFlash2 vocab_size",
            ));
        }

        // 1. Gather target hidden taps for `spec.target_layer_ids`, concatenate, and project via `fc` + `hidden_norm`.
        let num_taps = self.spec.target_layer_ids.len();
        let mut concat_taps = Vec::with_capacity(num_taps * h);
        for &layer_id in &self.spec.target_layer_ids {
            let activation =
                taps.layer_activations
                    .get(&layer_id)
                    .ok_or(CoreError::InvalidLayout(
                        "HiddenTapBuffer missing required DFlash2 target layer tap",
                    ))?;
            if activation.len() < h || activation.len() % h != 0 {
                return Err(CoreError::InvalidLayout(
                    "HiddenTapBuffer activation length must be a positive multiple of hidden_size",
                ));
            }
            let last_row = &activation[activation.len() - h..];
            ensure_all_finite(
                last_row,
                "non-finite value in HiddenTapBuffer target layer tap",
            )?;
            concat_taps.extend_from_slice(last_row);
        }

        let fc_proj = linear_matvec(&self.fc_weight, &concat_taps, h, num_taps * h);
        let target_context = rms_norm_row(&fc_proj, &self.hidden_norm_weight, self.rms_norm_eps)?;

        let block_size = self.spec.block_size;
        if block_size <= 1 {
            return Ok(DFlashProposal {
                draft_tokens: Vec::new(),
                draft_raw_logits: Vec::new(),
                has_exact_conditional_q: true,
            });
        }

        // 2. Build `[embed(frontier_token), embed(mask_token_id), ...]` of length `block_size`.
        let frontier_embed = target_embed_row(frontier_token)?;
        if frontier_embed.len() != h {
            return Err(CoreError::InvalidLayout(
                "target_embed_row for frontier_token does not match hidden_size",
            ));
        }
        ensure_all_finite(
            &frontier_embed,
            "non-finite value in frontier_token embedding",
        )?;

        let mask_embed = target_embed_row(TokenId(self.spec.mask_token_id))?;
        if mask_embed.len() != h {
            return Err(CoreError::InvalidLayout(
                "target_embed_row for mask_token_id does not match hidden_size",
            ));
        }
        ensure_all_finite(&mask_embed, "non-finite value in mask_token_id embedding")?;

        let mut hidden: Vec<Vec<f32>> = Vec::with_capacity(block_size);
        hidden.push(frontier_embed);
        for _ in 1..block_size {
            hidden.push(mask_embed.clone());
        }

        // 3. Run all non-causal QK-Norm GQA + SwiGLU (+ optional conv mixing) transformer blocks.
        for layer in &self.layers {
            self.forward_layer(layer, &target_context, &mut hidden)?;
        }

        // 4. Apply final RMSNorm.
        for row in &mut hidden {
            *row = rms_norm_row(row, &self.norm_weight, self.rms_norm_eps)?;
        }

        // 5. Decode draft slots `1..block_size` via candidate selector + target LM head scorer.
        let draft_len = block_size - 1;
        let mut draft_tokens = Vec::with_capacity(draft_len);
        let mut draft_raw_logits = Vec::with_capacity(draft_len);
        let mut predecessor = frontier_token;

        for slot_hidden in hidden.iter().skip(1) {
            let candidates = self.select_top_k_candidates(slot_hidden, predecessor)?;
            let picked = target_lm_head_score(slot_hidden, &candidates)?;
            if (picked.0 as usize) >= self.spec.vocab_size {
                return Err(CoreError::InvalidLayout(
                    "target_lm_head_score returned out-of-range TokenId",
                ));
            }
            draft_tokens.push(picked);
            draft_raw_logits.push(Vec::new());
            predecessor = picked;
        }

        Ok(DFlashProposal {
            draft_tokens,
            draft_raw_logits,
            has_exact_conditional_q: false,
        })
    }

    fn forward_layer(
        &self,
        layer: &DFlash2DraftLayerWeights,
        target_context: &[f32],
        hidden: &mut [Vec<f32>],
    ) -> CoreResult<()> {
        let seq_len = hidden.len();
        let h = self.spec.hidden_size;
        let num_heads = self.spec.num_attention_heads;
        let num_kv_heads = self.spec.num_key_value_heads;
        let head_dim = self.spec.head_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let kv_group_size = num_heads / num_kv_heads;
        let inter = self.spec.intermediate_size;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Pre-attention RMSNorm on block tokens.
        let mut normed = Vec::with_capacity(seq_len);
        for row in hidden.iter() {
            normed.push(rms_norm_row(
                row,
                &layer.input_layernorm_weight,
                self.rms_norm_eps,
            )?);
        }

        // Project Q from block tokens `[0..seq_len]`.
        let mut q_all = Vec::with_capacity(seq_len);
        for (pos, row) in normed.iter().enumerate() {
            let mut q = linear_matvec(&layer.q_proj_weight, row, q_dim, h);
            apply_head_rms_norm_and_rope(
                &mut q,
                num_heads,
                head_dim,
                &layer.q_norm_weight,
                pos + 1,
                self.rms_norm_eps,
            )?;
            q_all.push(q);
        }

        // Project K and V from `[target_context, normed[0], ..., normed[seq_len - 1]]`
        // so every draft slot attends bidirectionally to both target context and all block tokens.
        let kv_len = 1 + seq_len;
        let mut k_all = Vec::with_capacity(kv_len);
        let mut v_all = Vec::with_capacity(kv_len);

        let mut k_ctx = linear_matvec(&layer.k_proj_weight, target_context, kv_dim, h);
        apply_head_rms_norm_and_rope(
            &mut k_ctx,
            num_kv_heads,
            head_dim,
            &layer.k_norm_weight,
            0,
            self.rms_norm_eps,
        )?;
        let v_ctx = linear_matvec(&layer.v_proj_weight, target_context, kv_dim, h);
        k_all.push(k_ctx);
        v_all.push(v_ctx);

        for (pos, row) in normed.iter().enumerate() {
            let mut k = linear_matvec(&layer.k_proj_weight, row, kv_dim, h);
            apply_head_rms_norm_and_rope(
                &mut k,
                num_kv_heads,
                head_dim,
                &layer.k_norm_weight,
                pos + 1,
                self.rms_norm_eps,
            )?;
            let v = linear_matvec(&layer.v_proj_weight, row, kv_dim, h);
            k_all.push(k);
            v_all.push(v);
        }

        // Non-causal GQA attention over `kv_len` keys/values.
        let mut attn_out = Vec::with_capacity(seq_len);
        let mut scores = vec![0.0_f32; kv_len];
        for q_row in &q_all {
            let mut concat_heads = vec![0.0_f32; q_dim];
            for head in 0..num_heads {
                let kv_head = head / kv_group_size;
                let q_slice = &q_row[head * head_dim..(head + 1) * head_dim];
                let mut max_score = f32::NEG_INFINITY;
                for ki in 0..kv_len {
                    let k_slice = &k_all[ki][kv_head * head_dim..(kv_head + 1) * head_dim];
                    let s = dot_slice(q_slice, k_slice) * scale;
                    if !s.is_finite() {
                        return Err(CoreError::NumericalFault(
                            "non-finite attention score in DFlash2 forward pass",
                        ));
                    }
                    scores[ki] = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                let mut denom = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_score).exp();
                    denom += *s;
                }
                if !denom.is_finite() || denom <= 0.0 {
                    return Err(CoreError::NumericalFault(
                        "invalid softmax denominator in DFlash2 forward pass",
                    ));
                }
                let inv_denom = 1.0 / denom;
                let out_slice = &mut concat_heads[head * head_dim..(head + 1) * head_dim];
                for ki in 0..kv_len {
                    let weight = scores[ki] * inv_denom;
                    let v_slice = &v_all[ki][kv_head * head_dim..(kv_head + 1) * head_dim];
                    for d in 0..head_dim {
                        out_slice[d] += weight * v_slice[d];
                    }
                }
            }
            attn_out.push(linear_matvec(&layer.o_proj_weight, &concat_heads, h, q_dim));
        }

        if let Some(conv) = &layer.attention_conv {
            attn_out = apply_dynamic_conv(&attn_out, conv, h)?;
        }

        // Attention residual add.
        for t in 0..seq_len {
            for d in 0..h {
                hidden[t][d] += attn_out[t][d];
            }
        }

        // SwiGLU MLP sublayer.
        let mut mlp_out = Vec::with_capacity(seq_len);
        for row in hidden.iter() {
            let post_norm = rms_norm_row(
                row,
                &layer.post_attention_layernorm_weight,
                self.rms_norm_eps,
            )?;
            let gate = linear_matvec(&layer.mlp_gate_proj_weight, &post_norm, inter, h);
            let up = linear_matvec(&layer.mlp_up_proj_weight, &post_norm, inter, h);
            let mut act = Vec::with_capacity(inter);
            for idx in 0..inter {
                act.push(silu(gate[idx]) * up[idx]);
            }
            mlp_out.push(linear_matvec(&layer.mlp_down_proj_weight, &act, h, inter));
        }

        if let Some(conv) = &layer.mlp_conv {
            mlp_out = apply_dynamic_conv(&mlp_out, conv, h)?;
        }

        // MLP residual add.
        for t in 0..seq_len {
            for d in 0..h {
                hidden[t][d] += mlp_out[t][d];
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Weight validation & math helpers
// ---------------------------------------------------------------------------

fn validate_spec_dimensions(spec: &DFlash2DraftSpec) -> CoreResult<()> {
    if spec.hidden_size == 0
        || spec.num_hidden_layers == 0
        || spec.num_attention_heads == 0
        || spec.num_key_value_heads == 0
        || spec.head_dim == 0
        || spec.intermediate_size == 0
        || spec.vocab_size == 0
        || spec.block_size == 0
        || spec.selector_rank == 0
        || spec.selector_top_k == 0
    {
        return Err(CoreError::Config(
            "DFlash2DraftSpec dimensions, block_size, and selector parameters must be > 0",
        ));
    }
    if !spec
        .num_attention_heads
        .is_multiple_of(spec.num_key_value_heads)
    {
        return Err(CoreError::Config(
            "DFlash2DraftSpec num_attention_heads must be divisible by num_key_value_heads",
        ));
    }
    if spec.target_layer_ids.is_empty() {
        return Err(CoreError::Config(
            "DFlash2DraftSpec target_layer_ids must be non-empty",
        ));
    }
    if (spec.mask_token_id as usize) >= spec.vocab_size {
        return Err(CoreError::Config(
            "DFlash2DraftSpec mask_token_id must be < vocab_size",
        ));
    }
    Ok(())
}

fn compute_conv_dims(spec: &DFlash2DraftSpec) -> Option<(usize, usize)> {
    if spec.conv_kernel_size == 0
        || spec.conv_group_size == 0
        || !spec.hidden_size.is_multiple_of(spec.conv_group_size)
    {
        return None;
    }
    let num_groups = spec.hidden_size / spec.conv_group_size;
    let base_len = spec
        .conv_kernel_size
        .checked_mul(2)?
        .checked_mul(spec.hidden_size)?;
    let proj_dim = spec
        .conv_kernel_size
        .checked_mul(2)?
        .checked_mul(num_groups)?;
    Some((base_len, proj_dim))
}

fn take_tensor(
    map: &BTreeMap<String, Vec<f32>>,
    name: &str,
    expected_len: usize,
) -> CoreResult<Vec<f32>> {
    let data = map.get(name).ok_or(CoreError::InvalidLayout(
        "missing required DFlash2 tensor in weight map",
    ))?;
    if data.len() != expected_len {
        return Err(CoreError::InvalidLayout(
            "DFlash2 tensor length mismatch against DFlash2DraftSpec",
        ));
    }
    ensure_all_finite(data, "non-finite weight in DFlash2 tensor")?;
    Ok(data.clone())
}

fn take_optional_conv(
    map: &BTreeMap<String, Vec<f32>>,
    base_name: &str,
    proj_name: &str,
    spec: &DFlash2DraftSpec,
) -> CoreResult<Option<DFlash2ConvMixingWeights>> {
    match (map.get(base_name), map.get(proj_name)) {
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => Err(CoreError::InvalidLayout(
            "DFlash2 optional conv weights must provide both base_kernel and kernel_projection.weight",
        )),
        (Some(base), Some(proj)) => {
            let (base_len, proj_dim) = compute_conv_dims(spec).ok_or(CoreError::Config(
                "DFlash2 conv weights present but conv_kernel_size/conv_group_size invalid for hidden_size",
            ))?;
            let proj_len =
                proj_dim
                    .checked_mul(spec.hidden_size)
                    .ok_or(CoreError::InvalidLayout(
                        "DFlash2 conv projection length overflow",
                    ))?;
            if base.len() != base_len || proj.len() != proj_len {
                return Err(CoreError::InvalidLayout(
                    "DFlash2 optional conv tensor length mismatch against DFlash2DraftSpec",
                ));
            }
            ensure_all_finite(base, "non-finite weight in DFlash2 conv base_kernel")?;
            ensure_all_finite(proj, "non-finite weight in DFlash2 conv kernel_projection")?;
            Ok(Some(DFlash2ConvMixingWeights {
                base_kernel: base.clone(),
                kernel_projection_weight: proj.clone(),
                kernel_size: spec.conv_kernel_size,
                group_size: spec.conv_group_size,
                proj_dim,
            }))
        }
    }
}

fn ensure_all_finite(slice: &[f32], msg: &'static str) -> CoreResult<()> {
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(msg));
    }
    Ok(())
}

fn is_better_candidate(tok: u32, score: f32, other: (u32, f32)) -> bool {
    match score.total_cmp(&other.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => tok < other.0,
    }
}

fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

fn linear_matvec(weight: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(out_dim);
    for r in 0..out_dim {
        let row = &weight[r * in_dim..(r + 1) * in_dim];
        out.push(dot_slice(row, x));
    }
    out
}

fn rms_norm_row(x: &[f32], weight: &[f32], eps: f32) -> CoreResult<Vec<f32>> {
    let n = x.len();
    if n == 0 || weight.len() != n {
        return Err(CoreError::InvalidLayout(
            "RMSNorm input and weight dimensions must match and be non-empty",
        ));
    }
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / (sum_sq / (n as f32) + eps).sqrt();
    if !inv_rms.is_finite() {
        return Err(CoreError::NumericalFault(
            "non-finite RMSNorm normalization factor",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(x[i] * inv_rms * weight[i]);
    }
    Ok(out)
}

fn apply_head_rms_norm_and_rope(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    norm_weight: &[f32],
    position: usize,
    eps: f32,
) -> CoreResult<()> {
    let half = head_dim / 2;
    let pos_f = position as f32;
    for head in 0..num_heads {
        let slice = &mut vec[head * head_dim..(head + 1) * head_dim];
        let normed = rms_norm_row(slice, norm_weight, eps)?;
        slice.copy_from_slice(&normed);
        if head_dim >= 2 {
            for i in 0..half {
                let exponent = (2 * i) as f32 / (head_dim as f32);
                let inv_freq = DEFAULT_ROPE_THETA.powf(-exponent);
                let angle = pos_f * inv_freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = slice[i];
                let x1 = slice[i + half];
                slice[i] = x0 * cos_a - x1 * sin_a;
                slice[i + half] = x0 * sin_a + x1 * cos_a;
            }
        }
    }
    Ok(())
}

fn apply_dynamic_conv(
    xs: &[Vec<f32>],
    conv: &DFlash2ConvMixingWeights,
    hidden_size: usize,
) -> CoreResult<Vec<Vec<f32>>> {
    let seq_len = xs.len();
    let num_groups = hidden_size / conv.group_size;
    let mut out = Vec::with_capacity(seq_len);

    for t in 0..seq_len {
        let dyn_k = linear_matvec(
            &conv.kernel_projection_weight,
            &xs[t],
            conv.proj_dim,
            hidden_size,
        );
        let mut mixed = xs[t].clone();
        for k in 0..conv.kernel_size {
            let offset = k + 1;
            // Direction 0: backward neighbor (t - offset), Direction 1: forward neighbor (t + offset).
            for dir in 0..2 {
                let neighbor_idx = if dir == 0 {
                    t.checked_sub(offset)
                } else {
                    let fwd = t + offset;
                    if fwd < seq_len { Some(fwd) } else { None }
                };
                let Some(n_idx) = neighbor_idx else {
                    continue;
                };
                let slot_idx = k * 2 + dir;
                let base_offset = slot_idx * hidden_size;
                let dyn_offset = slot_idx * num_groups;
                let neighbor = &xs[n_idx];
                for c in 0..hidden_size {
                    let g = c / conv.group_size;
                    let w = conv.base_kernel[base_offset + c] + dyn_k[dyn_offset + g];
                    mixed[c] += w * neighbor[c];
                }
            }
        }
        ensure_all_finite(&mixed, "non-finite value in DFlash2 dynamic conv output")?;
        out.push(mixed);
    }

    Ok(out)
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a deterministic value in `[-1.0, 1.0]` scaled by `scale`.
    fn next_scaled_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = (bits as f32) / ((1_u32 << 24) as f32);
        (unit * 2.0 - 1.0) * scale
    }

    fn scaled_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(self.next_scaled_f32(scale));
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use tensvode_decode_core::SamplingParams;

    use crate::draft_loader::DFLASH2_ARCHITECTURE;

    fn small_test_spec(num_layers: usize) -> DFlash2DraftSpec {
        DFlash2DraftSpec {
            architecture: DFLASH2_ARCHITECTURE.to_string(),
            hidden_size: 16,
            num_hidden_layers: num_layers,
            num_target_layers: 12,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 4,
            intermediate_size: 32,
            vocab_size: 64,
            is_causal: false,
            eos_token_id: Some(63),
            block_size: 6,
            conv_group_size: 4,
            conv_kernel_size: 2,
            mask_token_id: 62,
            selector_rank: 8,
            selector_top_k: 5,
            target_layer_ids: vec![1, 5, 9],
        }
    }

    fn build_full_weight_map(
        spec: &DFlash2DraftSpec,
        include_conv: bool,
    ) -> BTreeMap<String, Vec<f32>> {
        let mut rng = SplitMix64::new(42);
        let mut map = BTreeMap::new();
        let h = spec.hidden_size;
        let fc_in = spec.target_layer_ids.len() * h;
        let q_dim = spec.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_key_value_heads * spec.head_dim;
        let inter = spec.intermediate_size;
        let rank = spec.selector_rank;
        let vocab = spec.vocab_size;

        map.insert("fc.weight".to_string(), rng.scaled_vec(h * fc_in, 0.1));
        map.insert("hidden_norm.weight".to_string(), vec![1.0; h]);
        map.insert("norm.weight".to_string(), vec![1.0; h]);
        map.insert(
            "candidate_selector.hidden_projection.weight".to_string(),
            rng.scaled_vec(rank * h, 0.2),
        );
        map.insert(
            "candidate_selector.predecessor_codebook".to_string(),
            rng.scaled_vec(vocab * rank, 0.2),
        );
        map.insert(
            "candidate_selector.successor_codebook".to_string(),
            rng.scaled_vec(vocab * rank, 0.2),
        );

        let (base_len, proj_dim) = compute_conv_dims(spec).unwrap();
        for i in 0..spec.num_hidden_layers {
            map.insert(format!("layers.{i}.input_layernorm.weight"), vec![1.0; h]);
            map.insert(
                format!("layers.{i}.post_attention_layernorm.weight"),
                vec![1.0; h],
            );
            map.insert(
                format!("layers.{i}.self_attn.q_proj.weight"),
                rng.scaled_vec(q_dim * h, 0.1),
            );
            map.insert(
                format!("layers.{i}.self_attn.k_proj.weight"),
                rng.scaled_vec(kv_dim * h, 0.1),
            );
            map.insert(
                format!("layers.{i}.self_attn.v_proj.weight"),
                rng.scaled_vec(kv_dim * h, 0.1),
            );
            map.insert(
                format!("layers.{i}.self_attn.o_proj.weight"),
                rng.scaled_vec(h * q_dim, 0.1),
            );
            map.insert(
                format!("layers.{i}.self_attn.q_norm.weight"),
                vec![1.0; spec.head_dim],
            );
            map.insert(
                format!("layers.{i}.self_attn.k_norm.weight"),
                vec![1.0; spec.head_dim],
            );
            map.insert(
                format!("layers.{i}.mlp.gate_proj.weight"),
                rng.scaled_vec(inter * h, 0.1),
            );
            map.insert(
                format!("layers.{i}.mlp.up_proj.weight"),
                rng.scaled_vec(inter * h, 0.1),
            );
            map.insert(
                format!("layers.{i}.mlp.down_proj.weight"),
                rng.scaled_vec(h * inter, 0.1),
            );
            if include_conv {
                map.insert(
                    format!("layers.{i}.attention_conv.base_kernel"),
                    rng.scaled_vec(base_len, 0.05),
                );
                map.insert(
                    format!("layers.{i}.attention_conv.kernel_projection.weight"),
                    rng.scaled_vec(proj_dim * h, 0.05),
                );
                map.insert(
                    format!("layers.{i}.mlp_conv.base_kernel"),
                    rng.scaled_vec(base_len, 0.05),
                );
                map.insert(
                    format!("layers.{i}.mlp_conv.kernel_projection.weight"),
                    rng.scaled_vec(proj_dim * h, 0.05),
                );
            }
        }
        map
    }

    #[test]
    fn from_weight_map_validates_81_tensor_naming_and_rejects_shape_mismatches() {
        let spec = small_test_spec(5);
        let expected_names = DFlash2DraftModelRuntime::expected_tensor_names(&spec, true);
        // 6 global tensors + 5 layers * 15 tensors/layer = 81 tensors.
        assert_eq!(expected_names.len(), 81);

        let map = build_full_weight_map(&spec, true);
        assert_eq!(map.len(), 81);
        for name in &expected_names {
            assert!(map.contains_key(name), "missing expected tensor `{name}`");
        }

        let runtime = DFlash2DraftModelRuntime::from_weight_map(spec.clone(), &map).unwrap();
        assert_eq!(runtime.layers().len(), 5);
        assert!(runtime.layers()[0].attention_conv.is_some());
        assert!(runtime.layers()[0].mlp_conv.is_some());

        // Without optional conv tensors (6 + 5 * 11 = 61 tensors) also succeeds cleanly.
        let map_no_conv = build_full_weight_map(&spec, false);
        assert_eq!(map_no_conv.len(), 61);
        let runtime_no_conv =
            DFlash2DraftModelRuntime::from_weight_map(spec.clone(), &map_no_conv).unwrap();
        assert!(runtime_no_conv.layers()[0].attention_conv.is_none());
        assert!(runtime_no_conv.layers()[0].mlp_conv.is_none());

        // Reject shape mismatch on `fc.weight`.
        let mut bad_fc = map.clone();
        bad_fc.get_mut("fc.weight").unwrap().pop();
        assert!(DFlash2DraftModelRuntime::from_weight_map(spec.clone(), &bad_fc).is_err());

        // Reject shape mismatch on `candidate_selector.successor_codebook`.
        let mut bad_cb = map.clone();
        bad_cb
            .get_mut("candidate_selector.successor_codebook")
            .unwrap()
            .push(0.0);
        assert!(DFlash2DraftModelRuntime::from_weight_map(spec.clone(), &bad_cb).is_err());

        // Reject missing required tensor.
        let mut missing_q = map.clone();
        missing_q.remove("layers.2.self_attn.q_proj.weight");
        assert!(DFlash2DraftModelRuntime::from_weight_map(spec.clone(), &missing_q).is_err());

        // Reject half-populated optional conv pair.
        let mut half_conv = map;
        half_conv.remove("layers.0.attention_conv.kernel_projection.weight");
        assert!(DFlash2DraftModelRuntime::from_weight_map(spec, &half_conv).is_err());
    }

    #[test]
    fn select_top_k_candidates_returns_unique_valid_deterministic_top_k() {
        let spec = small_test_spec(2);
        let runtime = DFlash2DraftModelRuntime::deterministic_scaled(spec.clone(), 12345).unwrap();

        let hidden_row: Vec<f32> = (0..spec.hidden_size)
            .map(|i| ((i as f32) * 0.31).sin() * 0.5)
            .collect();

        let first = runtime
            .select_top_k_candidates(&hidden_row, TokenId(7))
            .unwrap();
        let second = runtime
            .select_top_k_candidates(&hidden_row, TokenId(7))
            .unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), spec.selector_top_k);

        let mut unique = BTreeSet::new();
        for &tok in &first {
            assert!((tok.0 as usize) < spec.vocab_size);
            assert!(unique.insert(tok.0), "duplicate candidate token returned");
        }

        // Verify ranking matches brute-force full-vocab scoring.
        let sel = runtime.candidate_selector();
        let rank = sel.selector_rank;
        let mut query = linear_matvec(
            &sel.hidden_projection_weight,
            &hidden_row,
            rank,
            sel.hidden_size,
        );
        let pred = &sel.predecessor_codebook[7 * rank..8 * rank];
        for r in 0..rank {
            query[r] += pred[r];
        }
        let mut all_scores: Vec<(u32, f32)> = (0..sel.vocab_size)
            .map(|v| {
                let s = dot_slice(&query, &sel.successor_codebook[v * rank..(v + 1) * rank]);
                (v as u32, s)
            })
            .collect();
        all_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let expected: Vec<TokenId> = all_scores
            .into_iter()
            .take(spec.selector_top_k)
            .map(|(id, _)| TokenId(id))
            .collect();
        assert_eq!(first, expected);
    }

    #[test]
    fn propose_block_produces_valid_draft_tokens_and_enforces_greedy_lock() {
        let spec = small_test_spec(3);
        let runtime = DFlash2DraftModelRuntime::deterministic_scaled(spec.clone(), 999).unwrap();

        let mut taps = HiddenTapBuffer::default();
        taps.layer_activations
            .insert(1, vec![0.25; spec.hidden_size]);
        taps.layer_activations
            .insert(5, vec![-0.15; spec.hidden_size]);
        // Multi-token tap buffer (2 * hidden_size): runtime extracts the frontier row.
        let mut tap9 = vec![0.05; spec.hidden_size];
        tap9.extend(vec![0.40; spec.hidden_size]);
        taps.layer_activations.insert(9, tap9);

        let embed_fn = |tok: TokenId| -> CoreResult<Vec<f32>> {
            let mut row = Vec::with_capacity(spec.hidden_size);
            for d in 0..spec.hidden_size {
                let phase = (tok.0 as f32) * 0.13 + (d as f32) * 0.29;
                row.push(phase.sin() * 0.4);
            }
            Ok(row)
        };

        let lm_head_fn = |hidden: &[f32], candidates: &[TokenId]| -> CoreResult<TokenId> {
            assert_eq!(hidden.len(), spec.hidden_size);
            assert_eq!(candidates.len(), spec.selector_top_k);
            let mut best_tok = candidates[0];
            let mut best_score = f32::NEG_INFINITY;
            for &cand in candidates {
                let mut score = 0.0_f32;
                for (d, &h_val) in hidden.iter().enumerate() {
                    let w = ((cand.0 as f32) * 0.19 + (d as f32) * 0.07).cos();
                    score += h_val * w;
                }
                if score > best_score {
                    best_score = score;
                    best_tok = cand;
                }
            }
            Ok(best_tok)
        };

        let prop = runtime
            .propose_block(TokenId(11), &taps, embed_fn, lm_head_fn)
            .unwrap();

        assert_eq!(prop.draft_tokens.len(), spec.block_size - 1);
        assert_eq!(prop.draft_raw_logits.len(), spec.block_size - 1);
        assert!(!prop.has_exact_conditional_q);
        for &tok in &prop.draft_tokens {
            assert!((tok.0 as usize) < spec.vocab_size);
        }

        // Determinism check: identical inputs produce identical draft tokens.
        let prop2 = runtime
            .propose_block(TokenId(11), &taps, embed_fn, lm_head_fn)
            .unwrap();
        assert_eq!(prop.draft_tokens, prop2.draft_tokens);

        // Zero-relaxation greedy verification lock: greedy passes, stochastic fails.
        let greedy = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        prop.validate_verification_mode(&greedy).unwrap();

        let stochastic = SamplingParams {
            temperature: 0.7,
            ..SamplingParams::default()
        };
        assert!(prop.validate_verification_mode(&stochastic).is_err());

        // Missing target tap layer is cleanly rejected.
        let mut incomplete_taps = taps;
        incomplete_taps.layer_activations.remove(&5);
        assert!(
            runtime
                .propose_block(TokenId(11), &incomplete_taps, embed_fn, lm_head_fn)
                .is_err()
        );
    }
}
