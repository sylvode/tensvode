//! DeepSeek-V4.1 Multimodal Vision Encoder (`32`-layer ViT + biased `3x3` Aligner + 3 separator
//! embeddings) and multimodal router/Engram barrier enforcement (`Q77`, `DS.3` #7).
//!
//! - 32-layer ViT (`patch = 14`, 2D RoPE across row/col patch coordinates, unclamped GELU MLP).
//! - Biased Aligner (`3x3` spatial fold `9216 -> 5120 -> GELU -> 5120` with `w1.bias` & `w2.bias`).
//! - Three separator embeddings (`image_start`, `image_newline`, `image_end`).
//! - `image_mask = true` enforces BOTH:
//!   1. Backbone router switches from text `bias` to visual `bias_vl` (`ds.route.v1`).
//!   2. `engram_mask = false` AND `NgramHashState` records `DEAD = -1` (`DS41_ENGRAM_DEAD`) so
//!      text tokens after an image NEVER form n-grams across image boundaries.
//! - Text-only packages (`excluded_branches` containing `"vision"` or `"aligner"`) explicitly
//!   reject image requests with `QuantErrorCode::ClosureIncomplete` (exit 58).

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    CancelToken, DS41_ENGRAM_DEAD, DS41_RMS_EPS, DsRouteOutput, EngramLookupOutput, NgramHashState,
    ds_route_from_logits, engram_lookup_ids,
};

/// Canonical DeepSeek-V4.1 ViT depth (`32` layers).
pub const DS41_VIT_NUM_LAYERS: usize = 32;
/// Canonical DeepSeek-V4.1 ViT patch size (`14 × 14` pixels).
pub const DS41_VIT_PATCH_SIZE: usize = 14;
/// Canonical DeepSeek-V4.1 ViT hidden dimension (`1024`).
pub const DS41_VIT_HIDDEN_DIM: usize = 1024;
/// Canonical DeepSeek-V4.1 Aligner spatial fold factor (`3 × 3 = 9`).
pub const DS41_ALIGNER_FOLD: usize = 3;
/// Canonical DeepSeek-V4.1 Aligner folded input dimension (`9 * 1024 = 9216`).
pub const DS41_ALIGNER_IN_DIM: usize = DS41_ALIGNER_FOLD * DS41_ALIGNER_FOLD * DS41_VIT_HIDDEN_DIM;
/// Canonical DeepSeek-V4.1 LLM hidden dimension (`5120`).
pub const DS41_LLM_HIDDEN_DIM: usize = 5120;

/// Configuration for the DeepSeek-V4.1 ViT + Biased Aligner multimodal branch.
#[derive(Clone, Debug, PartialEq)]
pub struct Ds41VisionConfig {
    pub num_layers: usize,
    pub patch_size: usize,
    pub vit_hidden: usize,
    pub vit_mlp_hidden: usize,
    pub aligner_fold: usize,
    pub llm_hidden: usize,
    pub rope_theta: f64,
    /// When `true` (e.g. text-only standalone `TVQPACK` excluding `vision`/`aligner`), all image
    /// encoding requests are explicitly rejected.
    pub text_only_package: bool,
}

impl Ds41VisionConfig {
    /// Canonical DeepSeek-V4.1-Flash-1214 multimodal configuration
    /// (`32` layers, `patch = 14`, `1024` ViT hidden, `3x3` fold `9216 -> 5120 -> 5120`).
    #[must_use]
    pub const fn canonical_1214() -> Self {
        Self {
            num_layers: DS41_VIT_NUM_LAYERS,
            patch_size: DS41_VIT_PATCH_SIZE,
            vit_hidden: DS41_VIT_HIDDEN_DIM,
            vit_mlp_hidden: DS41_VIT_HIDDEN_DIM * 4,
            aligner_fold: DS41_ALIGNER_FOLD,
            llm_hidden: DS41_LLM_HIDDEN_DIM,
            rope_theta: 10_000.0,
            text_only_package: false,
        }
    }

    /// Creates a text-only configuration derived from package `excluded_branches`.
    #[must_use]
    pub fn from_excluded_branches(mut base: Self, excluded_branches: &[String]) -> Self {
        if excluded_branches
            .iter()
            .any(|b| b.eq_ignore_ascii_case("vision") || b.eq_ignore_ascii_case("aligner"))
        {
            base.text_only_package = true;
        }
        base
    }

    /// Expected Aligner folded input width (`aligner_fold^2 * vit_hidden`, canonical `9216`).
    #[must_use]
    pub const fn aligner_in_dim(&self) -> usize {
        self.aligner_fold * self.aligner_fold * self.vit_hidden
    }
}

/// Applies 2D RoPE (first half of vector rotated by row coordinate `r`, second half by column
/// coordinate `c`) to a ViT patch vector (`dim` divisible by 4).
pub fn apply_2d_rope(vec: &mut [f32], row: usize, col: usize, theta: f64) -> CoreResult<()> {
    let dim = vec.len();
    if dim < 4 || !dim.is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_2d_rope",
            format!("2D RoPE vector dim ({dim}) must be a positive multiple of 4"),
        ));
    }
    let half = dim / 2;
    let quarter = dim / 4;
    for pair in 0..quarter {
        let freq = theta.powf(-((2 * pair) as f64) / (half as f64));
        // Row (Y-axis) rotation on [0..half]
        let (sr, cr) = ((row as f64) * freq).sin_cos();
        let rx0 = f64::from(vec[2 * pair]);
        let rx1 = f64::from(vec[2 * pair + 1]);
        vec[2 * pair] = (rx0 * cr - rx1 * sr) as f32;
        vec[2 * pair + 1] = (rx0 * sr + rx1 * cr) as f32;
        // Column (X-axis) rotation on [half..dim]
        let (sc, cc) = ((col as f64) * freq).sin_cos();
        let cx0 = f64::from(vec[half + 2 * pair]);
        let cx1 = f64::from(vec[half + 2 * pair + 1]);
        vec[half + 2 * pair] = (cx0 * cc - cx1 * sc) as f32;
        vec[half + 2 * pair + 1] = (cx0 * sc + cx1 * cc) as f32;
    }
    Ok(())
}

/// Exact Gaussian Error Linear Unit (GELU) with NO activation clamping (ViT unclamped MLP & Aligner).
#[inline]
#[must_use]
pub fn gelu_unclamped(x: f32) -> f32 {
    let xf = f64::from(x);
    let inner = (2.0_f64 / std::f64::consts::PI).sqrt() * (xf + 0.044_715 * xf * xf * xf);
    (0.5 * xf * (1.0 + inner.tanh())) as f32
}

/// One ViT transformer block with 2D RoPE self-attention and unclamped GELU MLP.
#[derive(Clone, Debug)]
pub struct Ds41VitLayerWeights {
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub mlp_fc1_w: Vec<f32>,
    pub mlp_fc1_b: Vec<f32>,
    pub mlp_fc2_w: Vec<f32>,
    pub mlp_fc2_b: Vec<f32>,
}

/// Biased `3x3` spatial-folding Aligner (`9*vit_hidden -> llm_hidden -> GELU -> llm_hidden`)
/// with explicit `w1.bias` and `w2.bias` (`DS.3` #7).
#[derive(Clone, Debug)]
pub struct Ds41AlignerWeights {
    pub w1: Vec<f32>,
    pub w1_bias: Vec<f32>,
    pub w2: Vec<f32>,
    pub w2_bias: Vec<f32>,
}

/// Three canonical visual separator embeddings (`image_start`, `image_newline`, `image_end`).
#[derive(Clone, Debug, PartialEq)]
pub struct Ds41VisionSeparators {
    pub image_start: Vec<f32>,
    pub image_newline: Vec<f32>,
    pub image_end: Vec<f32>,
}

/// Encoded multimodal image sequence ready for splicing into the DS V4.1 text embedding stream.
#[derive(Clone, Debug, PartialEq)]
pub struct Ds41EncodedVisionSpan {
    /// `[total_visual_tokens, llm_hidden]` flattened row-major embeddings including
    /// `image_start`, per-row folded image tokens + `image_newline`, and `image_end`.
    pub embeddings: Vec<f32>,
    pub num_tokens: usize,
    pub folded_rows: usize,
    pub folded_cols: usize,
    /// All `true` (`len == num_tokens`), enforcing `bias_vl` routing & Engram `DEAD = -1` barrier.
    pub image_mask: Vec<bool>,
    /// All `false` (`len == num_tokens`), blocking Engram lookup/injection on visual spans.
    pub engram_mask: Vec<bool>,
}

/// DeepSeek-V4.1 ViT + post-ViT `vision.norm` + Biased Aligner + Separator encoder (`Q77`, `DS.3` #7).
#[derive(Clone, Debug)]
pub struct Ds41VisionEncoder {
    pub config: Ds41VisionConfig,
    /// Patch projection `[vit_hidden, 3 * patch_size * patch_size]` + bias `[vit_hidden]`.
    pub patch_proj_w: Vec<f32>,
    pub patch_proj_b: Vec<f32>,
    pub layers: Vec<Ds41VitLayerWeights>,
    /// Final post-ViT `vision.norm.weight` (`[vit_hidden]`, `A3-M3`) applied before `3x3` Aligner folding.
    pub post_vit_norm_w: Vec<f32>,
    pub aligner: Ds41AlignerWeights,
    pub separators: Ds41VisionSeparators,
}

fn linear_bias(w: &[f32], b: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = f64::from(b[r]);
        for c in 0..in_dim {
            acc += f64::from(row[c]) * f64::from(x[c]);
        }
        out[r] = acc as f32;
    }
    out
}

fn layer_norm_unit(x: &[f32]) -> Vec<f32> {
    let n = x.len().max(1) as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv = (var + DS41_RMS_EPS).sqrt().recip();
    x.iter()
        .map(|&v| ((f64::from(v) - mean) * inv) as f32)
        .collect()
}

impl Ds41VisionEncoder {
    /// Constructs a deterministic reference encoder with arbitrary layer count / dims (supports
    /// full 32-layer ViT depth while keeping unit tests fast).
    #[must_use]
    pub fn deterministic_reference(config: Ds41VisionConfig) -> Self {
        let vh = config.vit_hidden;
        let vm = config.vit_mlp_hidden;
        let lh = config.llm_hidden;
        let ain = config.aligner_in_dim();
        let patch_in = 3 * config.patch_size * config.patch_size;
        let fill = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let v = ((i.wrapping_mul(29).wrapping_add(seed * 73)) % 83) as f32;
                    (v - 41.0) * 0.004
                })
                .collect()
        };
        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            layers.push(Ds41VitLayerWeights {
                wq: fill(vh * vh, l * 10 + 1),
                wk: fill(vh * vh, l * 10 + 2),
                wv: fill(vh * vh, l * 10 + 3),
                wo: fill(vh * vh, l * 10 + 4),
                mlp_fc1_w: fill(vm * vh, l * 10 + 5),
                mlp_fc1_b: fill(vm, l * 10 + 6),
                mlp_fc2_w: fill(vh * vm, l * 10 + 7),
                mlp_fc2_b: fill(vh, l * 10 + 8),
            });
        }
        Self {
            patch_proj_w: fill(vh * patch_in, 901),
            patch_proj_b: fill(vh, 902),
            layers,
            post_vit_norm_w: vec![1.0_f32; vh],
            aligner: Ds41AlignerWeights {
                w1: fill(lh * ain, 903),
                w1_bias: fill(lh, 904),
                w2: fill(lh * lh, 905),
                w2_bias: fill(lh, 906),
            },
            separators: Ds41VisionSeparators {
                image_start: vec![0.11_f32; lh],
                image_newline: vec![0.22_f32; lh],
                image_end: vec![0.33_f32; lh],
            },
            config,
        }
    }

    /// Encodes an RGB `[height, width, 3]` image through patchification (`patch = 14`), 32-layer
    /// 2D-RoPE unclamped-MLP ViT, biased `3x3` Aligner, and 3 separator embeddings.
    ///
    /// Explicitly rejects image requests when `config.text_only_package == true` (`ClosureIncomplete`
    /// exit 58).
    pub fn encode_image_rgb(
        &self,
        rgb: &[f32],
        height: usize,
        width: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Ds41EncodedVisionSpan> {
        cancel.check("ds41.vision.encode")?;
        if self.config.text_only_package {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "Ds41VisionEncoder::encode_image_rgb",
                "text-only DeepSeek-V4.1 package excludes vision/aligner branch and rejects image requests",
            ));
        }
        let p = self.config.patch_size;
        let fold = self.config.aligner_fold;
        let unit = p * fold;
        if height == 0 || width == 0 || !height.is_multiple_of(unit) || !width.is_multiple_of(unit)
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41VisionEncoder::encode_image_rgb",
                format!(
                    "image dimensions ({height}x{width}) must be positive multiples of patch*fold ({unit})"
                ),
            ));
        }
        if rgb.len() != height * width * 3 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41VisionEncoder::encode_image_rgb",
                format!(
                    "RGB buffer len {} != height*width*3 ({})",
                    rgb.len(),
                    height * width * 3
                ),
            ));
        }
        if rgb.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "Ds41VisionEncoder::encode_image_rgb",
                "non-finite RGB pixel value rejected",
            ));
        }

        let grid_h = height / p;
        let grid_w = width / p;
        let vh = self.config.vit_hidden;
        let vm = self.config.vit_mlp_hidden;
        let patch_in = 3 * p * p;

        // 1. Patchify and project to `vit_hidden`.
        let mut patches = Vec::with_capacity(grid_h * grid_w);
        for pr in 0..grid_h {
            for pc in 0..grid_w {
                let mut raw = Vec::with_capacity(patch_in);
                for dy in 0..p {
                    for dx in 0..p {
                        let base = ((pr * p + dy) * width + (pc * p + dx)) * 3;
                        raw.push(rgb[base]);
                        raw.push(rgb[base + 1]);
                        raw.push(rgb[base + 2]);
                    }
                }
                patches.push(linear_bias(
                    &self.patch_proj_w,
                    &self.patch_proj_b,
                    vh,
                    patch_in,
                    &raw,
                ));
            }
        }

        // 2. ViT layers (`32` canonical): 2D RoPE bidirectional self-attention + unclamped GELU MLP.
        let inv_sqrt_d = (vh as f64).sqrt().recip();
        let n_patches = patches.len();
        for lw in &self.layers {
            cancel.check("ds41.vision.vit_layer")?;
            let mut qs = Vec::with_capacity(n_patches);
            let mut ks = Vec::with_capacity(n_patches);
            let mut vs = Vec::with_capacity(n_patches);
            for (idx, tok) in patches.iter().enumerate() {
                let r = idx / grid_w;
                let c = idx % grid_w;
                let normed = layer_norm_unit(tok);
                let mut q = linear_bias(&lw.wq, &vec![0.0_f32; vh], vh, vh, &normed);
                let mut k = linear_bias(&lw.wk, &vec![0.0_f32; vh], vh, vh, &normed);
                apply_2d_rope(&mut q, r, c, self.config.rope_theta)?;
                apply_2d_rope(&mut k, r, c, self.config.rope_theta)?;
                let v = linear_bias(&lw.wv, &vec![0.0_f32; vh], vh, vh, &normed);
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let mut next_patches = Vec::with_capacity(n_patches);
            for i in 0..n_patches {
                let mut max_s = f64::NEG_INFINITY;
                let mut scores = Vec::with_capacity(n_patches);
                for k_vec in &ks {
                    let dot: f64 = qs[i]
                        .iter()
                        .zip(k_vec.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let s = dot * inv_sqrt_d;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut denom = 0.0_f64;
                let mut acc = vec![0.0_f64; vh];
                for (j, &s) in scores.iter().enumerate() {
                    let w = (s - max_s).exp();
                    denom += w;
                    for d in 0..vh {
                        acc[d] += w * f64::from(vs[j][d]);
                    }
                }
                let ctx: Vec<f32> = acc.iter().map(|&v| (v / denom) as f32).collect();
                let o = linear_bias(&lw.wo, &vec![0.0_f32; vh], vh, vh, &ctx);
                let h_mid: Vec<f32> = patches[i]
                    .iter()
                    .zip(o.iter())
                    .map(|(&a, &b)| a + b)
                    .collect();

                // Unclamped GELU MLP (explicitly NO SwiGLU clamp!).
                let normed2 = layer_norm_unit(&h_mid);
                let mut fc1 = linear_bias(&lw.mlp_fc1_w, &lw.mlp_fc1_b, vm, vh, &normed2);
                for v in &mut fc1 {
                    *v = gelu_unclamped(*v);
                }
                let fc2 = linear_bias(&lw.mlp_fc2_w, &lw.mlp_fc2_b, vh, vm, &fc1);
                let h_out: Vec<f32> = h_mid.iter().zip(fc2.iter()).map(|(&a, &b)| a + b).collect();
                next_patches.push(h_out);
            }
            patches = next_patches;
        }

        // 2b. Apply final `vision.norm.weight` (`[vit_hidden]`) to all ViT patches before 3x3 folding (`A3-M3`).
        for patch in &mut patches {
            let normed = layer_norm_unit(patch);
            for (dst, (&nv, &w)) in patch
                .iter_mut()
                .zip(normed.iter().zip(self.post_vit_norm_w.iter()))
            {
                *dst = nv * w;
            }
        }

        // 3. Biased 3x3 Aligner (`9*vh -> lh -> GELU -> lh`, with `w1_bias` & `w2_bias`) +
        //    3 separator embeddings (`image_start`, per-row `image_newline`, `image_end`).
        let folded_rows = grid_h / fold;
        let folded_cols = grid_w / fold;
        let ain = self.config.aligner_in_dim();
        let lh = self.config.llm_hidden;

        let num_tokens = 1 + folded_rows * (folded_cols + 1) + 1;
        let mut embeddings = Vec::with_capacity(num_tokens * lh);
        embeddings.extend_from_slice(&self.separators.image_start);

        for fr in 0..folded_rows {
            for fc in 0..folded_cols {
                let mut folded = Vec::with_capacity(ain);
                for dy in 0..fold {
                    for dx in 0..fold {
                        let p_idx = (fr * fold + dy) * grid_w + (fc * fold + dx);
                        folded.extend_from_slice(&patches[p_idx]);
                    }
                }
                let mut h1 = linear_bias(&self.aligner.w1, &self.aligner.w1_bias, lh, ain, &folded);
                for v in &mut h1 {
                    *v = gelu_unclamped(*v);
                }
                let h2 = linear_bias(&self.aligner.w2, &self.aligner.w2_bias, lh, lh, &h1);
                embeddings.extend_from_slice(&h2);
            }
            embeddings.extend_from_slice(&self.separators.image_newline);
        }
        embeddings.extend_from_slice(&self.separators.image_end);

        Ok(Ds41EncodedVisionSpan {
            embeddings,
            num_tokens,
            folded_rows,
            folded_cols,
            image_mask: vec![true; num_tokens],
            engram_mask: vec![false; num_tokens],
        })
    }
}

/// Combined multimodal barrier verification output proving BOTH:
/// 1. `image_mask = true` switches router bias to `bias_vl` (`ds.route.v1`).
/// 2. `image_mask = true` sets `engram_mask = false` AND pushes `DEAD = -1` into `NgramHashState`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ds41MultimodalBarrierOutput {
    pub route: DsRouteOutput,
    pub engram_lookup: EngramLookupOutput,
    pub engram_mask: Vec<bool>,
    pub ngram_state_after: NgramHashState,
    pub dead_barrier_positions: Vec<usize>,
}

/// Enforces both DS V4.1 multimodal barriers (`bias_vl` router switch + Engram `DEAD = -1` /
/// `engram_mask = false`) across a mixed text+image sequence (`Q77`, `DS.3` #7).
#[allow(clippy::too_many_arguments)]
pub fn apply_ds41_multimodal_barriers(
    token_ids: &[u32],
    image_mask: &[bool],
    router_logits: &[f32],
    num_experts: usize,
    bias_text: &[f32],
    bias_vl: Option<&[f32]>,
    top_k: usize,
    compressed_vocab_map: &[u32],
    ngram_state: &mut NgramHashState,
    cancel: &CancelToken,
) -> CoreResult<Ds41MultimodalBarrierOutput> {
    if token_ids.len() != image_mask.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_ds41_multimodal_barriers",
            "token_ids and image_mask lengths must match",
        ));
    }
    let engram_mask: Vec<bool> = image_mask.iter().map(|&is_img| !is_img).collect();

    // 1. Router switches to `bias_vl` strictly for `image_mask[t] == true` tokens.
    let route = ds_route_from_logits(
        router_logits,
        token_ids.len(),
        num_experts,
        bias_text,
        bias_vl,
        Some(image_mask),
        None,
        top_k,
        cancel,
    )?;

    // 2. Engram lookup sets `engram_mask = false` and pushes `DS41_ENGRAM_DEAD = -1` on image tokens.
    let mut dead_barrier_positions = Vec::new();
    let mut probe_state = *ngram_state;
    for (pos, (&tid, &emask)) in token_ids.iter().zip(engram_mask.iter()).enumerate() {
        let comp = if emask {
            let idx = tid as usize;
            if idx >= compressed_vocab_map.len() {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "apply_ds41_multimodal_barriers",
                    "token_id exceeds compressed_vocab_map",
                ));
            }
            compressed_vocab_map[idx]
        } else {
            0
        };
        let _ = probe_state.step(comp, emask);
        if !emask && probe_state.history[0] == DS41_ENGRAM_DEAD {
            dead_barrier_positions.push(pos);
        }
    }

    let engram_lookup = engram_lookup_ids(
        token_ids,
        &engram_mask,
        compressed_vocab_map,
        ngram_state,
        cancel,
    )?;

    Ok(Ds41MultimodalBarrierOutput {
        route,
        engram_lookup,
        engram_mask,
        ngram_state_after: *ngram_state,
        dead_barrier_positions,
    })
}
