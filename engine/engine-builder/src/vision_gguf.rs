//! Real GGUF multimodal projector (`mmproj-*.gguf`) vision encoder supporting
//! `clip.vision.projector_type == "inkling2v"` (`Inkling-2-Mini` ViT + 2x2 spatial merge +
//! two-layer GELU projector).
//!
//! Zero external C-SDK dependencies and zero `unsafe` code: weights are decoded directly from
//! `ShardedGgufReader` (`F16` / `BF16` / `F32`) and executed via cache-friendly multi-threaded
//! `std::thread::scope` GEMM and multi-head bidirectional self-attention.

use std::path::{Path, PathBuf};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader, decode_ggml_bytes_to_f32};

use crate::vision_image::DecodedRgbImage;

/// Parsed vision tower hyperparameters from `mmproj-*.gguf` metadata.
#[derive(Clone, Debug)]
pub struct MmprojVisionConfig {
    pub projector_type: String,
    pub image_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

/// Encoded image tokens ready to splice into a multimodal LLM's embedding prefill stream.
#[derive(Clone, Debug)]
pub struct EncodedVisionTokens {
    pub num_tokens: usize,
    pub hidden_dim: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub embeddings: Vec<f32>,
}

struct ViTLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ls1: Option<Vec<f32>>,
    ls2: Option<Vec<f32>>,
    wq: Vec<f32>,
    bq: Option<Vec<f32>>,
    wk: Vec<f32>,
    bk: Option<Vec<f32>>,
    wv: Vec<f32>,
    bv: Option<Vec<f32>>,
    wo: Vec<f32>,
    bo: Option<Vec<f32>>,
    ffn_up_w: Vec<f32>,
    ffn_up_b: Option<Vec<f32>>,
    ffn_down_w: Vec<f32>,
    ffn_down_b: Option<Vec<f32>>,
}

/// Loaded `mmproj-*.gguf` vision encoder ready to encode RGB images into LLM hidden space.
pub struct MmprojGgufVisionEncoder {
    config: MmprojVisionConfig,
    patch_embd_w: Vec<f32>,  // [n_embd, 3 * patch_size * patch_size]
    position_embd: Vec<f32>, // [pos_grid * pos_grid, n_embd]
    pos_grid_base: usize,
    class_embd: Option<Vec<f32>>, // [n_embd] (already summed with class_position_embd)
    pre_ln: Option<(Vec<f32>, Vec<f32>)>,
    layers: Vec<ViTLayer>,
    mm1_w: Vec<f32>, // [mm1_out, merge_dim]
    mm1_b: Option<Vec<f32>>,
    mm1_out: usize,
    mm2_w: Vec<f32>, // [proj_dim, mm1_out]
    mm2_b: Option<Vec<f32>>,
}

/// Auto-discovers a sibling `mmproj*.gguf` file next to `model_path` (or via `TV_MMPROJ_PATH`).
#[must_use]
pub fn discover_sibling_mmproj(model_path: &Path) -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("TV_MMPROJ_PATH") {
        let p = PathBuf::from(env_path.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent()?
    };
    for candidate in [
        "mmproj-F16.gguf",
        "mmproj-f16.gguf",
        "mmproj-BF16.gguf",
        "mmproj-bf16.gguf",
        "mmproj-F32.gguf",
        "mmproj.gguf",
    ] {
        let p = dir.join(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("mmproj"))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

impl MmprojGgufVisionEncoder {
    /// Opens and validates a GGUF multimodal vision projector (`mmproj-*.gguf`).
    pub fn open(path: &Path) -> CoreResult<Self> {
        let reader = ShardedGgufReader::open(path)?;
        let meta = reader.metadata();
        let projector_type = match meta.get("clip.vision.projector_type") {
            Some(GgufValue::Str(s)) => s.clone(),
            _ => "mlp".to_string(),
        };
        let image_size = kv_usize(meta, "clip.vision.image_size").unwrap_or(640);
        let patch_size = kv_usize(meta, "clip.vision.patch_size").unwrap_or(20);
        let spatial_merge_size = kv_usize(meta, "clip.vision.spatial_merge_size").unwrap_or(2);
        let embedding_length = kv_usize(meta, "clip.vision.embedding_length").ok_or(
            CoreError::ArtifactCorrupted("missing clip.vision.embedding_length in mmproj"),
        )?;
        let feed_forward_length = kv_usize(meta, "clip.vision.feed_forward_length").ok_or(
            CoreError::ArtifactCorrupted("missing clip.vision.feed_forward_length in mmproj"),
        )?;
        let block_count = kv_usize(meta, "clip.vision.block_count").ok_or(
            CoreError::ArtifactCorrupted("missing clip.vision.block_count in mmproj"),
        )?;
        let head_count = kv_usize(meta, "clip.vision.attention.head_count").ok_or(
            CoreError::ArtifactCorrupted("missing clip.vision.attention.head_count in mmproj"),
        )?;
        let projection_dim = kv_usize(meta, "clip.vision.projection_dim").ok_or(
            CoreError::ArtifactCorrupted("missing clip.vision.projection_dim in mmproj"),
        )?;
        let layer_norm_eps =
            kv_f32(meta, "clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-5);
        let image_mean = kv_f32_3(meta, "clip.vision.image_mean").unwrap_or([0.5, 0.5, 0.5]);
        let image_std = kv_f32_3(meta, "clip.vision.image_std").unwrap_or([0.5, 0.5, 0.5]);

        if patch_size == 0
            || spatial_merge_size == 0
            || head_count == 0
            || embedding_length % head_count != 0
        {
            return Err(CoreError::InvalidLayout("invalid mmproj vision dimensions"));
        }

        let config = MmprojVisionConfig {
            projector_type,
            image_size,
            patch_size,
            spatial_merge_size,
            embedding_length,
            feed_forward_length,
            block_count,
            head_count,
            projection_dim,
            layer_norm_eps,
            image_mean,
            image_std,
        };

        let patch_embd_w = read_tensor_f32(&reader, "v.patch_embd.weight")?;
        let expected_patch_w = embedding_length * 3 * patch_size * patch_size;
        if patch_embd_w.len() != expected_patch_w {
            return Err(CoreError::InvalidLayout(
                "v.patch_embd.weight size mismatch",
            ));
        }
        let position_embd = read_tensor_f32(&reader, "v.position_embd.weight")?;
        let n_pos = position_embd.len() / embedding_length;
        let pos_grid_base = isqrt_exact(n_pos).ok_or(CoreError::InvalidLayout(
            "v.position_embd.weight position count must be a square grid",
        ))?;

        let class_embd = match try_read_tensor_f32(&reader, "v.class_embd")? {
            Some(mut cls) => {
                if let Some(cls_pos) = try_read_tensor_f32(&reader, "v.class_position_embd.weight")?
                {
                    for (c, &p) in cls.iter_mut().zip(cls_pos.iter()) {
                        *c += p;
                    }
                }
                Some(cls)
            }
            None => None,
        };

        let pre_ln = match (
            try_read_tensor_f32(&reader, "v.pre_ln.weight")?,
            try_read_tensor_f32(&reader, "v.pre_ln.bias")?,
        ) {
            (Some(w), Some(b)) => Some((w, b)),
            (Some(w), None) => Some((w, vec![0.0_f32; embedding_length])),
            _ => None,
        };

        let mut layers = Vec::with_capacity(block_count);
        for i in 0..block_count {
            layers.push(ViTLayer {
                ln1_w: read_tensor_f32(&reader, &format!("v.blk.{i}.ln1.weight"))?,
                ln1_b: try_read_tensor_f32(&reader, &format!("v.blk.{i}.ln1.bias"))?
                    .unwrap_or_else(|| vec![0.0; embedding_length]),
                ln2_w: read_tensor_f32(&reader, &format!("v.blk.{i}.ln2.weight"))?,
                ln2_b: try_read_tensor_f32(&reader, &format!("v.blk.{i}.ln2.bias"))?
                    .unwrap_or_else(|| vec![0.0; embedding_length]),
                ls1: try_read_tensor_f32(&reader, &format!("v.blk.{i}.ls1.weight"))?,
                ls2: try_read_tensor_f32(&reader, &format!("v.blk.{i}.ls2.weight"))?,
                wq: read_tensor_f32(&reader, &format!("v.blk.{i}.attn_q.weight"))?,
                bq: try_read_tensor_f32(&reader, &format!("v.blk.{i}.attn_q.bias"))?,
                wk: read_tensor_f32(&reader, &format!("v.blk.{i}.attn_k.weight"))?,
                bk: try_read_tensor_f32(&reader, &format!("v.blk.{i}.attn_k.bias"))?,
                wv: read_tensor_f32(&reader, &format!("v.blk.{i}.attn_v.weight"))?,
                bv: try_read_tensor_f32(&reader, &format!("v.blk.{i}.attn_v.bias"))?,
                wo: read_tensor_f32(&reader, &format!("v.blk.{i}.attn_out.weight"))?,
                bo: try_read_tensor_f32(&reader, &format!("v.blk.{i}.attn_out.bias"))?,
                ffn_up_w: read_tensor_f32(&reader, &format!("v.blk.{i}.ffn_up.weight"))?,
                ffn_up_b: try_read_tensor_f32(&reader, &format!("v.blk.{i}.ffn_up.bias"))?,
                ffn_down_w: read_tensor_f32(&reader, &format!("v.blk.{i}.ffn_down.weight"))?,
                ffn_down_b: try_read_tensor_f32(&reader, &format!("v.blk.{i}.ffn_down.bias"))?,
            });
        }

        let merge_dim = spatial_merge_size * spatial_merge_size * embedding_length;
        let mm1_name = if reader.tensor_info("mm.1.weight").is_some() {
            "mm.1.weight"
        } else {
            "mm.0.weight"
        };
        let mm1_loc = reader
            .tensor_info(mm1_name)
            .ok_or(CoreError::ArtifactCorrupted(
                "missing mm.1.weight in mmproj",
            ))?;
        if mm1_loc.dims.len() != 2 || mm1_loc.dims[0] != merge_dim {
            return Err(CoreError::InvalidLayout("mm.1.weight shape mismatch"));
        }
        let mm1_out = mm1_loc.dims[1];
        let mm1_w = read_tensor_f32(&reader, mm1_name)?;
        let mm1_b = try_read_tensor_f32(
            &reader,
            if mm1_name == "mm.1.weight" {
                "mm.1.bias"
            } else {
                "mm.0.bias"
            },
        )?;
        let mm2_w = read_tensor_f32(&reader, "mm.2.weight")?;
        if mm2_w.len() != mm1_out * projection_dim {
            return Err(CoreError::InvalidLayout("mm.2.weight shape mismatch"));
        }
        let mm2_b = try_read_tensor_f32(&reader, "mm.2.bias")?;

        Ok(Self {
            config,
            patch_embd_w,
            position_embd,
            pos_grid_base,
            class_embd,
            pre_ln,
            layers,
            mm1_w,
            mm1_b,
            mm1_out,
            mm2_w,
            mm2_b,
        })
    }

    #[must_use]
    pub fn config(&self) -> &MmprojVisionConfig {
        &self.config
    }

    /// Loads an image from a path or OpenAI `image_url` data URI and encodes it to vision tokens.
    pub fn encode_image_url_or_path(&self, url_or_path: &str) -> CoreResult<EncodedVisionTokens> {
        let img = DecodedRgbImage::from_image_url_or_path(url_or_path)?;
        self.encode_image(&img)
    }

    /// Encodes raw PNG/BMP/PPM image bytes directly through the vision encoder (`DIY13`).
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> CoreResult<EncodedVisionTokens> {
        let img = DecodedRgbImage::from_bytes(bytes)?;
        self.encode_image(&img)
    }

    /// Runs full ViT + spatial merge + MLP projection on a decoded RGB image.
    pub fn encode_image(&self, image: &DecodedRgbImage) -> CoreResult<EncodedVisionTokens> {
        let p = self.config.patch_size;
        let m = self.config.spatial_merge_size;
        let d = self.config.embedding_length;
        let max_side = std::env::var("TV_VISION_MAX_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= p * m)
            .unwrap_or(self.config.image_size);

        let aligned = image.resize_aligned(max_side, p * m);
        let chw = aligned.to_normalized_chw(self.config.image_mean, self.config.image_std);
        let gh = aligned.height / p;
        let gw = aligned.width / p;
        let n_patches = gh * gw;
        let patch_dim = 3 * p * p;

        // 1. Extract CHW patches [n_patches, 3*p*p].
        let hw = aligned.width * aligned.height;
        let mut patches = vec![0.0_f32; n_patches * patch_dim];
        for py in 0..gh {
            for px in 0..gw {
                let dst = &mut patches[(py * gw + px) * patch_dim..(py * gw + px + 1) * patch_dim];
                for c in 0..3 {
                    let c_off = c * hw;
                    let d_c = c * p * p;
                    for ky in 0..p {
                        let row_off = c_off + (py * p + ky) * aligned.width + px * p;
                        let dst_row = d_c + ky * p;
                        dst[dst_row..dst_row + p].copy_from_slice(&chw[row_off..row_off + p]);
                    }
                }
            }
        }

        // 2. Patch Conv2D projection -> [n_patches, d].
        let mut patch_emb =
            linear_parallel(&patches, n_patches, patch_dim, &self.patch_embd_w, d, None);

        // 3. Add 2D bilinearly interpolated position embeddings.
        let pos_interp = interpolate_pos_emb(&self.position_embd, self.pos_grid_base, gh, gw, d);
        for (dst, &pe) in patch_emb.iter_mut().zip(pos_interp.iter()) {
            *dst += pe;
        }

        // 4. Optional CLS token prepend.
        let has_cls = self.class_embd.is_some();
        let seq_len = n_patches + usize::from(has_cls);
        let mut x = Vec::with_capacity(seq_len * d);
        if let Some(ref cls) = self.class_embd {
            x.extend_from_slice(cls);
        }
        x.extend_from_slice(&patch_emb);

        // 5. Optional pre-LayerNorm.
        if let Some((ref w, ref b)) = self.pre_ln {
            layer_norm_in_place(&mut x, seq_len, d, w, b, self.config.layer_norm_eps);
        }

        // 6. ViT encoder blocks (Pre-LN + MHSA + LayerScale + FFN + LayerScale).
        let n_head = self.config.head_count;
        let head_dim = d / n_head;
        let ffn_dim = self.config.feed_forward_length;
        for layer in &self.layers {
            let mut h = x.clone();
            layer_norm_in_place(
                &mut h,
                seq_len,
                d,
                &layer.ln1_w,
                &layer.ln1_b,
                self.config.layer_norm_eps,
            );
            let q = linear_parallel(&h, seq_len, d, &layer.wq, d, layer.bq.as_deref());
            let k = linear_parallel(&h, seq_len, d, &layer.wk, d, layer.bk.as_deref());
            let v = linear_parallel(&h, seq_len, d, &layer.wv, d, layer.bv.as_deref());
            let attn = mhsa_parallel(&q, &k, &v, seq_len, n_head, head_dim);
            let attn_out = linear_parallel(&attn, seq_len, d, &layer.wo, d, layer.bo.as_deref());
            add_scaled_residual(&mut x, &attn_out, layer.ls1.as_deref(), seq_len, d);

            let mut h2 = x.clone();
            layer_norm_in_place(
                &mut h2,
                seq_len,
                d,
                &layer.ln2_w,
                &layer.ln2_b,
                self.config.layer_norm_eps,
            );
            let mut up = linear_parallel(
                &h2,
                seq_len,
                d,
                &layer.ffn_up_w,
                ffn_dim,
                layer.ffn_up_b.as_deref(),
            );
            gelu_in_place(&mut up);
            let dn = linear_parallel(
                &up,
                seq_len,
                ffn_dim,
                &layer.ffn_down_w,
                d,
                layer.ffn_down_b.as_deref(),
            );
            add_scaled_residual(&mut x, &dn, layer.ls2.as_deref(), seq_len, d);
        }

        // 7. Drop CLS token and perform spatial m x m merge.
        let patch_states = if has_cls { &x[d..] } else { &x[..] };
        let out_h = gh / m;
        let out_w = gw / m;
        let num_tokens = out_h * out_w;
        let merge_dim = m * m * d;
        let mut merged = Vec::with_capacity(num_tokens * merge_dim);
        for ry in 0..out_h {
            for rx in 0..out_w {
                for dy in 0..m {
                    for dx in 0..m {
                        let pidx = (ry * m + dy) * gw + (rx * m + dx);
                        merged.extend_from_slice(&patch_states[pidx * d..(pidx + 1) * d]);
                    }
                }
            }
        }

        // 8. Two-layer GELU projector -> [num_tokens, projection_dim].
        let mut proj_h = linear_parallel(
            &merged,
            num_tokens,
            merge_dim,
            &self.mm1_w,
            self.mm1_out,
            self.mm1_b.as_deref(),
        );
        gelu_in_place(&mut proj_h);
        let embeddings = linear_parallel(
            &proj_h,
            num_tokens,
            self.mm1_out,
            &self.mm2_w,
            self.config.projection_dim,
            self.mm2_b.as_deref(),
        );

        Ok(EncodedVisionTokens {
            num_tokens,
            hidden_dim: self.config.projection_dim,
            grid_h: out_h,
            grid_w: out_w,
            embeddings,
        })
    }
}

fn interpolate_pos_emb(pos_emb: &[f32], base: usize, gh: usize, gw: usize, d: usize) -> Vec<f32> {
    if gh == base && gw == base {
        return pos_emb.to_vec();
    }
    let mut out = vec![0.0_f32; gh * gw * d];
    for y in 0..gh {
        let fy = if gh > 1 {
            (y as f32) * ((base - 1) as f32) / ((gh - 1) as f32)
        } else {
            0.0
        };
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(base - 1);
        let wy = fy - (y0 as f32);
        for x in 0..gw {
            let fx = if gw > 1 {
                (x as f32) * ((base - 1) as f32) / ((gw - 1) as f32)
            } else {
                0.0
            };
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(base - 1);
            let wx = fx - (x0 as f32);

            let p00 = &pos_emb[(y0 * base + x0) * d..(y0 * base + x0 + 1) * d];
            let p01 = &pos_emb[(y0 * base + x1) * d..(y0 * base + x1 + 1) * d];
            let p10 = &pos_emb[(y1 * base + x0) * d..(y1 * base + x0 + 1) * d];
            let p11 = &pos_emb[(y1 * base + x1) * d..(y1 * base + x1 + 1) * d];
            let dst = &mut out[(y * gw + x) * d..(y * gw + x + 1) * d];
            let w00 = (1.0 - wx) * (1.0 - wy);
            let w01 = wx * (1.0 - wy);
            let w10 = (1.0 - wx) * wy;
            let w11 = wx * wy;
            for j in 0..d {
                dst[j] = p00[j] * w00 + p01[j] * w01 + p10[j] * w10 + p11[j] * w11;
            }
        }
    }
    out
}

fn layer_norm_in_place(x: &mut [f32], seq_len: usize, d: usize, w: &[f32], b: &[f32], eps: f32) {
    let inv_d = 1.0_f32 / (d as f32);
    for t in 0..seq_len {
        let row = &mut x[t * d..(t + 1) * d];
        let mut mean = 0.0_f32;
        for &v in row.iter() {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0_f32;
        for &v in row.iter() {
            let diff = v - mean;
            var += diff * diff;
        }
        let inv_std = 1.0_f32 / (var * inv_d + eps).sqrt();
        for j in 0..d {
            row[j] = (row[j] - mean) * inv_std * w[j] + b[j];
        }
    }
}

fn gelu_in_place(x: &mut [f32]) {
    // Exact tanh-approximation GELU matching PyTorch nn.GELU(approximate="tanh") / CLIP ViT.
    const SQRT_2_OVER_PI: f32 = 0.797_884_6_f32;
    for v in x.iter_mut() {
        let xv = *v;
        let inner = SQRT_2_OVER_PI * (xv + 0.044_715_f32 * xv * xv * xv);
        *v = 0.5_f32 * xv * (1.0_f32 + inner.tanh());
    }
}

fn add_scaled_residual(
    x: &mut [f32],
    delta: &[f32],
    scale: Option<&[f32]>,
    seq_len: usize,
    d: usize,
) {
    if let Some(ls) = scale {
        for t in 0..seq_len {
            let base = t * d;
            for j in 0..d {
                x[base + j] += delta[base + j] * ls[j];
            }
        }
    } else {
        for (dst, &dv) in x.iter_mut().zip(delta.iter()) {
            *dst += dv;
        }
    }
}

/// Multi-threaded cache-blocked `Y = X @ W^T + bias` (`X: [seq_len, in_dim]`, `W: [out_dim, in_dim]`).
fn linear_parallel(
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len * out_dim];
    let n_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(seq_len.max(1));

    if n_threads <= 1 || seq_len * out_dim * in_dim < 262_144 {
        linear_rows_chunk(x, 0, seq_len, in_dim, w, out_dim, bias, &mut out);
        return out;
    }

    let rows_per_thread = seq_len.div_ceil(n_threads);
    std::thread::scope(|scope| {
        for (tid, out_chunk) in out.chunks_mut(rows_per_thread * out_dim).enumerate() {
            let t_start = tid * rows_per_thread;
            let t_count = out_chunk.len() / out_dim;
            scope.spawn(move || {
                linear_rows_chunk(x, t_start, t_count, in_dim, w, out_dim, bias, out_chunk);
            });
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn linear_rows_chunk(
    x: &[f32],
    t_start: usize,
    t_count: usize,
    in_dim: usize,
    w: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    // 4-output-row register blocking for auto-vectorized NEON/AVX2 FMA throughput.
    let mut o = 0_usize;
    while o + 4 <= out_dim {
        let w0 = &w[o * in_dim..(o + 1) * in_dim];
        let w1 = &w[(o + 1) * in_dim..(o + 2) * in_dim];
        let w2 = &w[(o + 2) * in_dim..(o + 3) * in_dim];
        let w3 = &w[(o + 3) * in_dim..(o + 4) * in_dim];
        let (b0, b1, b2, b3) = match bias {
            Some(b) => (b[o], b[o + 1], b[o + 2], b[o + 3]),
            None => (0.0, 0.0, 0.0, 0.0),
        };
        for dt in 0..t_count {
            let xv = &x[(t_start + dt) * in_dim..(t_start + dt + 1) * in_dim];
            let mut a0 = b0;
            let mut a1 = b1;
            let mut a2 = b2;
            let mut a3 = b3;
            for k in 0..in_dim {
                let xk = xv[k];
                a0 += xk * w0[k];
                a1 += xk * w1[k];
                a2 += xk * w2[k];
                a3 += xk * w3[k];
            }
            let base = dt * out_dim + o;
            out[base] = a0;
            out[base + 1] = a1;
            out[base + 2] = a2;
            out[base + 3] = a3;
        }
        o += 4;
    }
    while o < out_dim {
        let wo = &w[o * in_dim..(o + 1) * in_dim];
        let bo = bias.map_or(0.0, |b| b[o]);
        for dt in 0..t_count {
            let xv = &x[(t_start + dt) * in_dim..(t_start + dt + 1) * in_dim];
            let mut acc = bo;
            for k in 0..in_dim {
                acc += xv[k] * wo[k];
            }
            out[dt * out_dim + o] = acc;
        }
        o += 1;
    }
}

/// Multi-head bidirectional self-attention parallelized across heads.
fn mhsa_parallel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    n_head: usize,
    head_dim: usize,
) -> Vec<f32> {
    let d = n_head * head_dim;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut head_outs = vec![vec![0.0_f32; seq_len * head_dim]; n_head];

    std::thread::scope(|scope| {
        for (h, h_out) in head_outs.iter_mut().enumerate() {
            scope.spawn(move || {
                let h_off = h * head_dim;
                let mut scores = vec![0.0_f32; seq_len];
                for tq in 0..seq_len {
                    let qv = &q[tq * d + h_off..tq * d + h_off + head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for (tk, sc) in scores.iter_mut().enumerate() {
                        let kv = &k[tk * d + h_off..tk * d + h_off + head_dim];
                        let mut dot = 0.0_f32;
                        for j in 0..head_dim {
                            dot += qv[j] * kv[j];
                        }
                        let s = dot * scale;
                        *sc = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0_f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv_sum = 1.0_f32 / sum_e;
                    let dst = &mut h_out[tq * head_dim..(tq + 1) * head_dim];
                    dst.fill(0.0);
                    for (tk, &sc) in scores.iter().enumerate() {
                        let w = sc * inv_sum;
                        let vv = &v[tk * d + h_off..tk * d + h_off + head_dim];
                        for j in 0..head_dim {
                            dst[j] += w * vv[j];
                        }
                    }
                }
            });
        }
    });

    let mut out = vec![0.0_f32; seq_len * d];
    for (h, h_out) in head_outs.iter().enumerate() {
        let h_off = h * head_dim;
        for t in 0..seq_len {
            out[t * d + h_off..t * d + h_off + head_dim]
                .copy_from_slice(&h_out[t * head_dim..(t + 1) * head_dim]);
        }
    }
    out
}

fn read_tensor_f32(reader: &ShardedGgufReader, name: &str) -> CoreResult<Vec<f32>> {
    let loc = reader
        .tensor_info(name)
        .ok_or(CoreError::ArtifactCorrupted(
            "missing required mmproj tensor",
        ))?;
    let mut count = 1_usize;
    for &d in &loc.dims {
        count = count
            .checked_mul(d)
            .ok_or(CoreError::InvalidLayout("mmproj tensor element overflow"))?;
    }
    let raw = reader.read_tensor_raw_bytes(name)?;
    decode_ggml_bytes_to_f32(loc.ggml_type, &raw, count)
}

fn try_read_tensor_f32(reader: &ShardedGgufReader, name: &str) -> CoreResult<Option<Vec<f32>>> {
    if reader.tensor_info(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_tensor_f32(reader, name)?))
}

fn kv_usize(meta: &std::collections::BTreeMap<String, GgufValue>, key: &str) -> Option<usize> {
    match meta.get(key)? {
        GgufValue::U32(v) => Some(*v as usize),
        GgufValue::U64(v) => usize::try_from(*v).ok(),
        GgufValue::I32(v) => usize::try_from(*v).ok(),
        GgufValue::I64(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn kv_f32(meta: &std::collections::BTreeMap<String, GgufValue>, key: &str) -> Option<f32> {
    match meta.get(key)? {
        GgufValue::F32(v) => Some(*v),
        GgufValue::F64(v) => Some(*v as f32),
        _ => None,
    }
}

fn kv_f32_3(meta: &std::collections::BTreeMap<String, GgufValue>, key: &str) -> Option<[f32; 3]> {
    let GgufValue::Array(arr) = meta.get(key)? else {
        return None;
    };
    if arr.len() != 3 {
        return None;
    }
    let mut out = [0.0_f32; 3];
    for (i, item) in arr.iter().enumerate() {
        out[i] = match item {
            GgufValue::F32(v) => *v,
            GgufValue::F64(v) => *v as f32,
            _ => return None,
        };
    }
    Some(out)
}

fn isqrt_exact(n: usize) -> Option<usize> {
    let r = (n as f64).sqrt().round() as usize;
    if r > 0 && r * r == n { Some(r) } else { None }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_mmproj_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());

        let d = 8_usize;
        let ffn = 16_usize;
        let patch = 4_usize;
        let merge = 2_usize;
        let merge_dim = merge * merge * d; // 32
        let proj = 12_usize;

        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            (
                "v.patch_embd.weight",
                vec![patch as u64, patch as u64, 3, d as u64],
                vec![0.05; 3 * patch * patch * d],
            ),
            (
                "v.position_embd.weight",
                vec![d as u64, 4],
                vec![0.01; 4 * d],
            ),
            ("v.class_embd", vec![d as u64], vec![0.02; d]),
            (
                "v.class_position_embd.weight",
                vec![d as u64],
                vec![0.01; d],
            ),
            ("v.pre_ln.weight", vec![d as u64], vec![1.0; d]),
            ("v.pre_ln.bias", vec![d as u64], vec![0.0; d]),
            ("v.blk.0.ln1.weight", vec![d as u64], vec![1.0; d]),
            ("v.blk.0.ln1.bias", vec![d as u64], vec![0.0; d]),
            ("v.blk.0.ln2.weight", vec![d as u64], vec![1.0; d]),
            ("v.blk.0.ln2.bias", vec![d as u64], vec![0.0; d]),
            ("v.blk.0.ls1.weight", vec![d as u64], vec![0.1; d]),
            ("v.blk.0.ls2.weight", vec![d as u64], vec![0.1; d]),
            (
                "v.blk.0.attn_q.weight",
                vec![d as u64, d as u64],
                vec![0.05; d * d],
            ),
            (
                "v.blk.0.attn_k.weight",
                vec![d as u64, d as u64],
                vec![0.05; d * d],
            ),
            (
                "v.blk.0.attn_v.weight",
                vec![d as u64, d as u64],
                vec![0.05; d * d],
            ),
            (
                "v.blk.0.attn_out.weight",
                vec![d as u64, d as u64],
                vec![0.05; d * d],
            ),
            (
                "v.blk.0.ffn_up.weight",
                vec![d as u64, ffn as u64],
                vec![0.05; d * ffn],
            ),
            (
                "v.blk.0.ffn_down.weight",
                vec![ffn as u64, d as u64],
                vec![0.05; ffn * d],
            ),
            (
                "mm.1.weight",
                vec![merge_dim as u64, merge_dim as u64],
                vec![0.05; merge_dim * merge_dim],
            ),
            (
                "mm.2.weight",
                vec![merge_dim as u64, proj as u64],
                vec![0.05; merge_dim * proj],
            ),
        ];

        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&9_u64.to_le_bytes()); // 9 KVs

        let push_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            write_gguf_str(b, k);
            b.extend_from_slice(&4_u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        write_gguf_str(&mut buf, "clip.vision.projector_type");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        write_gguf_str(&mut buf, "inkling2v");
        push_u32(&mut buf, "clip.vision.image_size", 8);
        push_u32(&mut buf, "clip.vision.patch_size", patch as u32);
        push_u32(&mut buf, "clip.vision.spatial_merge_size", merge as u32);
        push_u32(&mut buf, "clip.vision.embedding_length", d as u32);
        push_u32(&mut buf, "clip.vision.feed_forward_length", ffn as u32);
        push_u32(&mut buf, "clip.vision.block_count", 1);
        push_u32(&mut buf, "clip.vision.attention.head_count", 2);
        push_u32(&mut buf, "clip.vision.projection_dim", proj as u32);

        let mut offset = 0_u64;
        for (name, dims, data) in &tensors {
            write_gguf_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                buf.extend_from_slice(&dim.to_le_bytes());
            }
            buf.extend_from_slice(&0_u32.to_le_bytes()); // F32
            buf.extend_from_slice(&offset.to_le_bytes());
            let byte_len = (data.len() * 4) as u64;
            offset += (byte_len + 31) & !31;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for (_, _, data) in &tensors {
            for &v in data {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
        }
        buf
    }

    #[test]
    fn loads_synthetic_mmproj_gguf_and_encodes_image() {
        let bytes = build_synthetic_mmproj_gguf();
        let tmp = std::env::temp_dir().join(format!("tv_test_mmproj_{}.gguf", std::process::id()));
        std::fs::write(&tmp, &bytes).unwrap();
        let encoder = MmprojGgufVisionEncoder::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(encoder.config().projector_type, "inkling2v");
        let img = DecodedRgbImage {
            width: 8,
            height: 8,
            rgb: vec![200_u8; 8 * 8 * 3],
        };
        let encoded = encoder.encode_image(&img).unwrap();
        assert_eq!(encoded.num_tokens, 1);
        assert_eq!(encoded.hidden_dim, 12);
        assert_eq!(encoded.embeddings.len(), 12);
        assert!(encoded.embeddings.iter().all(|v| v.is_finite()));
    }
}
