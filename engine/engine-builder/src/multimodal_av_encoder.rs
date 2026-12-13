//! End-to-end GGUF-backed Audio (`Whisper` / `Qwen-Audio` style Conv1d + Transformer) and
//! Temporal Video (`Qwen-VL` / `Clef-2` style 3D-patch ViT) encoders plus unified
//! [`MultimodalEmbeddingSplicer`] for interleaved Text + Image + Audio + Video LLM prefill (`P2-9`).

use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader};

use crate::multimodal_av::{
    AudioMelConfig, DecodedAudioPcm, LogMelSpectrogram, MRoPePosition3D, MRoPeSegment,
    VideoSamplePolicy, build_multimodal_3d_mrope_positions, compute_log_mel,
    pack_temporal_video_patches, sample_video_frames,
};
use crate::vision_gguf::EncodedVisionTokens;
use crate::vision_image::DecodedRgbImage;

/// Encoded audio token embeddings projected into the LLM's hidden space.
#[derive(Clone, Debug)]
pub struct EncodedAudioTokens {
    pub num_tokens: usize,
    pub hidden_dim: usize,
    pub mel_frames: usize,
    pub embeddings: Vec<f32>,
}

/// Encoded spatiotemporal video token embeddings projected into the LLM's hidden space.
#[derive(Clone, Debug)]
pub struct EncodedVideoTokens {
    pub num_tokens: usize,
    pub hidden_dim: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub embeddings: Vec<f32>,
}

/// Parsed hyperparameters for [`AudioGgufEncoder`].
#[derive(Clone, Debug)]
pub struct AudioEncoderConfig {
    pub n_mels: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f32,
}

/// Parsed hyperparameters for [`VideoGgufEncoder`].
#[derive(Clone, Debug)]
pub struct VideoEncoderConfig {
    pub temporal_patch_size: usize,
    pub patch_size: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub block_count: usize,
    pub head_count: usize,
    pub projection_dim: usize,
    pub layer_norm_eps: f32,
}

struct EncoderTransformerBlock {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

/// Real GGUF-backed Audio Encoder executing `WAV -> Log-Mel -> Conv1d(s=1)+GELU -> Conv1d(s=2)+GELU
/// -> Bidirectional Transformer Blocks -> LLM Projection`.
pub struct AudioGgufEncoder {
    config: AudioEncoderConfig,
    conv1_w: Vec<f32>, // [embed_dim, n_mels, 3]
    conv1_b: Vec<f32>, // [embed_dim]
    conv2_w: Vec<f32>, // [embed_dim, embed_dim, 3]
    conv2_b: Vec<f32>, // [embed_dim]
    blocks: Vec<EncoderTransformerBlock>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    proj_w: Vec<f32>, // [projection_dim, embed_dim]
    proj_b: Vec<f32>, // [projection_dim]
}

impl AudioGgufEncoder {
    /// Loads an audio encoder from a GGUF file or sharded directory.
    pub fn open(path: &Path) -> CoreResult<Self> {
        let reader = ShardedGgufReader::open(path)?;
        let cfg = parse_audio_config(&reader)?;
        let d = cfg.embedding_length;
        let ff = cfg.feed_forward_length;

        let conv1_w = read_checked_f32(&reader, "audio.conv1.weight", d * cfg.n_mels * 3)?;
        let conv1_b = read_opt_f32(&reader, "audio.conv1.bias", d, 0.0)?;
        let conv2_w = read_checked_f32(&reader, "audio.conv2.weight", d * d * 3)?;
        let conv2_b = read_opt_f32(&reader, "audio.conv2.bias", d, 0.0)?;

        let mut blocks = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            blocks.push(load_transformer_block(&reader, "audio", l, d, ff)?);
        }
        let post_ln_w = read_opt_f32(&reader, "audio.post_norm.weight", d, 1.0)?;
        let post_ln_b = read_opt_f32(&reader, "audio.post_norm.bias", d, 0.0)?;
        let proj_w = read_checked_f32(&reader, "audio.proj.weight", cfg.projection_dim * d)?;
        let proj_b = read_opt_f32(&reader, "audio.proj.bias", cfg.projection_dim, 0.0)?;

        Ok(Self {
            config: cfg,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            blocks,
            post_ln_w,
            post_ln_b,
            proj_w,
            proj_b,
        })
    }

    #[must_use]
    pub fn config(&self) -> &AudioEncoderConfig {
        &self.config
    }

    /// Runs the complete audio pipeline from raw RIFF/WAVE bytes into LLM-space embeddings.
    pub fn encode_wav_bytes(&self, wav_bytes: &[u8]) -> CoreResult<EncodedAudioTokens> {
        let pcm = DecodedAudioPcm::from_wav_bytes(wav_bytes)?;
        let mel_cfg = AudioMelConfig {
            n_mels: self.config.n_mels,
            ..AudioMelConfig::whisper_80()
        };
        let mel = compute_log_mel(&pcm, &mel_cfg)?;
        self.encode_log_mel(&mel)
    }

    /// Runs the Conv1d stem, Transformer encoder, and projection over a computed Log-Mel spectrogram.
    pub fn encode_log_mel(&self, mel: &LogMelSpectrogram) -> CoreResult<EncodedAudioTokens> {
        if mel.n_mels != self.config.n_mels || mel.n_frames == 0 {
            return Err(CoreError::InvalidLayout(
                "LogMelSpectrogram n_mels mismatch or zero frames",
            ));
        }
        let d = self.config.embedding_length;
        // 1) Conv1d(in=n_mels, out=d, k=3, stride=1, pad=1) + GELU
        let h1 = conv1d_k3_gelu(
            &mel.data,
            mel.n_mels,
            mel.n_frames,
            &self.conv1_w,
            &self.conv1_b,
            d,
            1,
        );
        // 2) Conv1d(in=d, out=d, k=3, stride=2, pad=1) + GELU -> 2x temporal downsampling
        let t2 = mel.n_frames.div_ceil(2);
        let mut hidden = conv1d_k3_gelu(&h1, d, mel.n_frames, &self.conv2_w, &self.conv2_b, d, 2);

        // Add sinusoidal positional encoding (Whisper convention)
        add_sinusoidal_pos_encoding(&mut hidden, t2, d);

        // 3) Transformer encoder blocks
        for blk in &self.blocks {
            hidden = run_encoder_block(
                &hidden,
                t2,
                d,
                self.config.feed_forward_length,
                self.config.head_count,
                self.config.layer_norm_eps,
                blk,
            )?;
        }

        // 4) Post LayerNorm + Linear Projection to LLM hidden_dim
        let normed = layer_norm_seq(
            &hidden,
            t2,
            d,
            &self.post_ln_w,
            &self.post_ln_b,
            self.config.layer_norm_eps,
        );
        let embeddings = linear_seq(
            &normed,
            t2,
            d,
            &self.proj_w,
            Some(&self.proj_b),
            self.config.projection_dim,
        );

        Ok(EncodedAudioTokens {
            num_tokens: t2,
            hidden_dim: self.config.projection_dim,
            mel_frames: mel.n_frames,
            embeddings,
        })
    }
}

/// Real GGUF-backed Spatiotemporal Video Encoder executing `RGB Frames -> Temporal Sampling ->
/// 3D Patch Packing -> Patch Projection -> Transformer Blocks -> LLM Projection`.
pub struct VideoGgufEncoder {
    config: VideoEncoderConfig,
    patch_dim: usize,
    patch_w: Vec<f32>, // [embed_dim, patch_dim]
    patch_b: Vec<f32>, // [embed_dim]
    blocks: Vec<EncoderTransformerBlock>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    proj_w: Vec<f32>, // [projection_dim, embed_dim]
    proj_b: Vec<f32>, // [projection_dim]
}

impl VideoGgufEncoder {
    /// Loads a spatiotemporal video encoder from a GGUF file or sharded directory.
    pub fn open(path: &Path) -> CoreResult<Self> {
        let reader = ShardedGgufReader::open(path)?;
        let cfg = parse_video_config(&reader)?;
        let d = cfg.embedding_length;
        let ff = cfg.feed_forward_length;
        let patch_dim = 3 * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;

        let patch_w = read_checked_f32(&reader, "video.patch_embd.weight", d * patch_dim)?;
        let patch_b = read_opt_f32(&reader, "video.patch_embd.bias", d, 0.0)?;

        let mut blocks = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            blocks.push(load_transformer_block(&reader, "video", l, d, ff)?);
        }
        let post_ln_w = read_opt_f32(&reader, "video.post_norm.weight", d, 1.0)?;
        let post_ln_b = read_opt_f32(&reader, "video.post_norm.bias", d, 0.0)?;
        let proj_w = read_checked_f32(&reader, "video.proj.weight", cfg.projection_dim * d)?;
        let proj_b = read_opt_f32(&reader, "video.proj.bias", cfg.projection_dim, 0.0)?;

        Ok(Self {
            config: cfg,
            patch_dim,
            patch_w,
            patch_b,
            blocks,
            post_ln_w,
            post_ln_b,
            proj_w,
            proj_b,
        })
    }

    #[must_use]
    pub fn config(&self) -> &VideoEncoderConfig {
        &self.config
    }

    /// Samples video frames per `policy`, packs 3D patches, and executes the GGUF video ViT.
    pub fn encode_video_frames(
        &self,
        frames: &[DecodedRgbImage],
        fps: f32,
        policy: &VideoSamplePolicy,
    ) -> CoreResult<EncodedVideoTokens> {
        if frames.is_empty() {
            return Err(CoreError::InvalidLayout(
                "video frame slice must be non-empty",
            ));
        }
        let sampled_meta = sample_video_frames(frames.len(), f64::from(fps), policy);
        let sampled_frames: Vec<DecodedRgbImage> = sampled_meta
            .iter()
            .filter_map(|s| frames.get(s.frame_index).cloned())
            .collect();
        let patches = pack_temporal_video_patches(
            &sampled_frames,
            self.config.temporal_patch_size,
            self.config.patch_size,
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        )?;
        if patches.patch_dim != self.patch_dim {
            return Err(CoreError::InvalidLayout(
                "video patch_dim mismatch with GGUF video.patch_embd.weight",
            ));
        }
        let num_tokens = patches.grid_t * patches.grid_h * patches.grid_w;
        let d = self.config.embedding_length;

        let mut hidden = linear_seq(
            &patches.data,
            num_tokens,
            self.patch_dim,
            &self.patch_w,
            Some(&self.patch_b),
            d,
        );
        add_sinusoidal_pos_encoding(&mut hidden, num_tokens, d);

        for blk in &self.blocks {
            hidden = run_encoder_block(
                &hidden,
                num_tokens,
                d,
                self.config.feed_forward_length,
                self.config.head_count,
                self.config.layer_norm_eps,
                blk,
            )?;
        }

        let normed = layer_norm_seq(
            &hidden,
            num_tokens,
            d,
            &self.post_ln_w,
            &self.post_ln_b,
            self.config.layer_norm_eps,
        );
        let embeddings = linear_seq(
            &normed,
            num_tokens,
            d,
            &self.proj_w,
            Some(&self.proj_b),
            self.config.projection_dim,
        );

        Ok(EncodedVideoTokens {
            num_tokens,
            hidden_dim: self.config.projection_dim,
            grid_t: patches.grid_t,
            grid_h: patches.grid_h,
            grid_w: patches.grid_w,
            embeddings,
        })
    }
}

/// One interleaved span fed into [`MultimodalEmbeddingSplicer`].
pub enum MultimodalSpan<'a> {
    Text {
        num_tokens: usize,
        embeddings: &'a [f32],
    },
    Image(&'a EncodedVisionTokens),
    Audio(&'a EncodedAudioTokens),
    Video(&'a EncodedVideoTokens),
}

/// Unified prefill sequence `[total_tokens, hidden_dim]` with aligned 3D M-RoPE coordinates.
#[derive(Clone, Debug)]
pub struct SplicedMultimodalSequence {
    pub total_tokens: usize,
    pub hidden_dim: usize,
    pub embeddings: Vec<f32>,
    pub mrope_positions: Vec<MRoPePosition3D>,
}

/// Splices interleaved Text, Image, Audio, and Video token embeddings into a single contiguous
/// LLM prefill tensor with monotonic 3D M-RoPE coordinates.
pub struct MultimodalEmbeddingSplicer;

impl MultimodalEmbeddingSplicer {
    pub fn splice(
        hidden_dim: usize,
        spans: &[MultimodalSpan<'_>],
    ) -> CoreResult<SplicedMultimodalSequence> {
        if hidden_dim == 0 {
            return Err(CoreError::InvalidLayout("hidden_dim must be non-zero"));
        }
        let mut total_tokens = 0_usize;
        let mut segments = Vec::with_capacity(spans.len());
        let mut embeddings = Vec::new();

        for span in spans {
            match span {
                MultimodalSpan::Text {
                    num_tokens,
                    embeddings: emb,
                } => {
                    if emb.len() != num_tokens.saturating_mul(hidden_dim) {
                        return Err(CoreError::InvalidLayout(
                            "text span embedding length mismatch",
                        ));
                    }
                    embeddings.extend_from_slice(emb);
                    total_tokens = total_tokens.saturating_add(*num_tokens);
                    segments.push(MRoPeSegment::Text { len: *num_tokens });
                }
                MultimodalSpan::Image(vis) => {
                    if vis.hidden_dim != hidden_dim
                        || vis.embeddings.len() != vis.num_tokens.saturating_mul(hidden_dim)
                    {
                        return Err(CoreError::InvalidLayout(
                            "image span hidden_dim or length mismatch",
                        ));
                    }
                    embeddings.extend_from_slice(&vis.embeddings);
                    total_tokens = total_tokens.saturating_add(vis.num_tokens);
                    segments.push(MRoPeSegment::Image {
                        grid_h: vis.grid_h,
                        grid_w: vis.grid_w,
                    });
                }
                MultimodalSpan::Audio(aud) => {
                    if aud.hidden_dim != hidden_dim
                        || aud.embeddings.len() != aud.num_tokens.saturating_mul(hidden_dim)
                    {
                        return Err(CoreError::InvalidLayout(
                            "audio span hidden_dim or length mismatch",
                        ));
                    }
                    embeddings.extend_from_slice(&aud.embeddings);
                    total_tokens = total_tokens.saturating_add(aud.num_tokens);
                    // 1D temporal audio spans advance identically along (t, h, w).
                    segments.push(MRoPeSegment::Text {
                        len: aud.num_tokens,
                    });
                }
                MultimodalSpan::Video(vid) => {
                    if vid.hidden_dim != hidden_dim
                        || vid.embeddings.len() != vid.num_tokens.saturating_mul(hidden_dim)
                    {
                        return Err(CoreError::InvalidLayout(
                            "video span hidden_dim or length mismatch",
                        ));
                    }
                    embeddings.extend_from_slice(&vid.embeddings);
                    total_tokens = total_tokens.saturating_add(vid.num_tokens);
                    segments.push(MRoPeSegment::Video {
                        grid_t: vid.grid_t,
                        grid_h: vid.grid_h,
                        grid_w: vid.grid_w,
                    });
                }
            }
        }

        let mrope_positions = build_multimodal_3d_mrope_positions(&segments);
        if mrope_positions.len() != total_tokens {
            return Err(CoreError::InvalidLayout(
                "3D M-RoPE position count mismatch with spliced token count",
            ));
        }

        Ok(SplicedMultimodalSequence {
            total_tokens,
            hidden_dim,
            embeddings,
            mrope_positions,
        })
    }
}

fn meta_usize(reader: &ShardedGgufReader, key: &str, default: usize) -> usize {
    match reader.metadata().get(key) {
        Some(GgufValue::U32(v)) => *v as usize,
        Some(GgufValue::U64(v)) => usize::try_from(*v).unwrap_or(default),
        Some(GgufValue::I32(v)) if *v >= 0 => *v as usize,
        Some(GgufValue::I64(v)) if *v >= 0 => usize::try_from(*v).unwrap_or(default),
        _ => default,
    }
}

fn meta_f32(reader: &ShardedGgufReader, key: &str, default: f32) -> f32 {
    match reader.metadata().get(key) {
        Some(GgufValue::F32(v)) if v.is_finite() => *v,
        Some(GgufValue::F64(v)) if v.is_finite() => *v as f32,
        _ => default,
    }
}

fn parse_audio_config(reader: &ShardedGgufReader) -> CoreResult<AudioEncoderConfig> {
    let n_mels = meta_usize(reader, "audio.n_mels", 80);
    let embedding_length = meta_usize(reader, "audio.embedding_length", 0);
    let feed_forward_length = meta_usize(reader, "audio.feed_forward_length", 0);
    let block_count = meta_usize(reader, "audio.block_count", 0);
    let head_count = meta_usize(reader, "audio.head_count", 1);
    let projection_dim = meta_usize(reader, "audio.projection_dim", embedding_length);
    if n_mels == 0
        || embedding_length == 0
        || feed_forward_length == 0
        || head_count == 0
        || embedding_length % head_count != 0
    {
        return Err(CoreError::Config(
            "invalid or missing audio.* metadata in GGUF audio encoder",
        ));
    }
    Ok(AudioEncoderConfig {
        n_mels,
        embedding_length,
        feed_forward_length,
        block_count,
        head_count,
        projection_dim,
        layer_norm_eps: meta_f32(reader, "audio.layer_norm_eps", 1e-5),
    })
}

fn parse_video_config(reader: &ShardedGgufReader) -> CoreResult<VideoEncoderConfig> {
    let temporal_patch_size = meta_usize(reader, "video.temporal_patch_size", 2);
    let patch_size = meta_usize(reader, "video.patch_size", 14);
    let embedding_length = meta_usize(reader, "video.embedding_length", 0);
    let feed_forward_length = meta_usize(reader, "video.feed_forward_length", 0);
    let block_count = meta_usize(reader, "video.block_count", 0);
    let head_count = meta_usize(reader, "video.head_count", 1);
    let projection_dim = meta_usize(reader, "video.projection_dim", embedding_length);
    if temporal_patch_size == 0
        || patch_size == 0
        || embedding_length == 0
        || feed_forward_length == 0
        || head_count == 0
        || embedding_length % head_count != 0
    {
        return Err(CoreError::Config(
            "invalid or missing video.* metadata in GGUF video encoder",
        ));
    }
    Ok(VideoEncoderConfig {
        temporal_patch_size,
        patch_size,
        embedding_length,
        feed_forward_length,
        block_count,
        head_count,
        projection_dim,
        layer_norm_eps: meta_f32(reader, "video.layer_norm_eps", 1e-5),
    })
}

fn read_checked_f32(
    reader: &ShardedGgufReader,
    name: &str,
    expected_len: usize,
) -> CoreResult<Vec<f32>> {
    let v = reader.read_tensor_f32(name)?;
    if v.len() != expected_len {
        return Err(CoreError::ArtifactCorrupted(
            "multimodal GGUF encoder tensor element count mismatch",
        ));
    }
    Ok(v)
}

fn read_opt_f32(
    reader: &ShardedGgufReader,
    name: &str,
    expected_len: usize,
    fill: f32,
) -> CoreResult<Vec<f32>> {
    if reader.tensor_info(name).is_some() {
        read_checked_f32(reader, name, expected_len)
    } else {
        Ok(vec![fill; expected_len])
    }
}

fn load_transformer_block(
    reader: &ShardedGgufReader,
    prefix: &str,
    l: usize,
    d: usize,
    ff: usize,
) -> CoreResult<EncoderTransformerBlock> {
    Ok(EncoderTransformerBlock {
        ln1_w: read_opt_f32(
            reader,
            &format!("{prefix}.blk.{l}.attn_norm.weight"),
            d,
            1.0,
        )?,
        ln1_b: read_opt_f32(reader, &format!("{prefix}.blk.{l}.attn_norm.bias"), d, 0.0)?,
        wq: read_checked_f32(reader, &format!("{prefix}.blk.{l}.attn_q.weight"), d * d)?,
        wk: read_checked_f32(reader, &format!("{prefix}.blk.{l}.attn_k.weight"), d * d)?,
        wv: read_checked_f32(reader, &format!("{prefix}.blk.{l}.attn_v.weight"), d * d)?,
        wo: read_checked_f32(reader, &format!("{prefix}.blk.{l}.attn_out.weight"), d * d)?,
        ln2_w: read_opt_f32(reader, &format!("{prefix}.blk.{l}.ffn_norm.weight"), d, 1.0)?,
        ln2_b: read_opt_f32(reader, &format!("{prefix}.blk.{l}.ffn_norm.bias"), d, 0.0)?,
        ffn_up: read_checked_f32(reader, &format!("{prefix}.blk.{l}.ffn_up.weight"), ff * d)?,
        ffn_down: read_checked_f32(reader, &format!("{prefix}.blk.{l}.ffn_down.weight"), d * ff)?,
    })
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6_f32 * (x + 0.044_715 * x * x * x)).tanh())
}

fn conv1d_k3_gelu(
    input: &[f32], // [in_ch, in_len] or [in_len, in_ch] -> LogMel is [in_ch, in_len] for conv1; we standardize [t, c]
    in_ch: usize,
    in_len: usize,
    weight: &[f32], // [out_ch, in_ch, 3]
    bias: &[f32],   // [out_ch]
    out_ch: usize,
    stride: usize,
) -> Vec<f32> {
    let out_len = in_len.div_ceil(stride);
    let mut out = vec![0.0_f32; out_len * out_ch];
    let is_mel_layout = stride == 1 && input.len() == in_ch * in_len;
    for t_out in 0..out_len {
        let center = (t_out * stride) as isize;
        for oc in 0..out_ch {
            let mut acc = bias[oc];
            let w_oc = &weight[oc * in_ch * 3..(oc + 1) * in_ch * 3];
            for k in 0..3_usize {
                let t_in = center + (k as isize) - 1;
                if t_in < 0 || (t_in as usize) >= in_len {
                    continue;
                }
                let tu = t_in as usize;
                for ic in 0..in_ch {
                    let x_val = if is_mel_layout {
                        input[ic * in_len + tu]
                    } else {
                        input[tu * in_ch + ic]
                    };
                    acc = w_oc[ic * 3 + k].mul_add(x_val, acc);
                }
            }
            out[t_out * out_ch + oc] = gelu_exact(acc);
        }
    }
    out
}

fn add_sinusoidal_pos_encoding(seq: &mut [f32], seq_len: usize, dim: usize) {
    let half = dim / 2;
    if half == 0 {
        return;
    }
    let log_timescale = (10_000.0_f32).ln() / ((half.saturating_sub(1)).max(1) as f32);
    for t in 0..seq_len {
        let row = &mut seq[t * dim..(t + 1) * dim];
        for i in 0..half {
            let angle = (t as f32) * (-log_timescale * (i as f32)).exp();
            row[i] += angle.sin();
            row[half + i] += angle.cos();
        }
    }
}

fn layer_norm_seq(
    x: &[f32],
    seq_len: usize,
    dim: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len * dim];
    let inv_d = 1.0_f32 / (dim as f32);
    for t in 0..seq_len {
        let row = &x[t * dim..(t + 1) * dim];
        let mean: f32 = row.iter().sum::<f32>() * inv_d;
        let var: f32 = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() * inv_d;
        let inv_std = 1.0_f32 / (var + eps).sqrt();
        let dst = &mut out[t * dim..(t + 1) * dim];
        for i in 0..dim {
            dst[i] = (row[i] - mean) * inv_std * w[i] + b[i];
        }
    }
    out
}

fn linear_seq(
    x: &[f32],
    seq_len: usize,
    in_dim: usize,
    w: &[f32], // [out_dim, in_dim]
    bias: Option<&[f32]>,
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len * out_dim];
    for t in 0..seq_len {
        let x_row = &x[t * in_dim..(t + 1) * in_dim];
        let y_row = &mut out[t * out_dim..(t + 1) * out_dim];
        for (o, dst) in y_row.iter_mut().enumerate() {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0_f32, |b| b[o]);
            for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
                acc = xv.mul_add(wv, acc);
            }
            *dst = acc;
        }
    }
    out
}

fn run_encoder_block(
    x: &[f32],
    seq_len: usize,
    dim: usize,
    ff_dim: usize,
    n_heads: usize,
    eps: f32,
    blk: &EncoderTransformerBlock,
) -> CoreResult<Vec<f32>> {
    let head_dim = dim / n_heads;
    let n1 = layer_norm_seq(x, seq_len, dim, &blk.ln1_w, &blk.ln1_b, eps);
    let q = linear_seq(&n1, seq_len, dim, &blk.wq, None, dim);
    let k = linear_seq(&n1, seq_len, dim, &blk.wk, None, dim);
    let v = linear_seq(&n1, seq_len, dim, &blk.wv, None, dim);

    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut ctx = vec![0.0_f32; seq_len * dim];
    let mut scores = vec![0.0_f32; seq_len];
    for h in 0..n_heads {
        let h_off = h * head_dim;
        for tq in 0..seq_len {
            let q_vec = &q[tq * dim + h_off..tq * dim + h_off + head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for (tk, slot) in scores.iter_mut().enumerate() {
                let k_vec = &k[tk * dim + h_off..tk * dim + h_off + head_dim];
                let mut dot = 0.0_f32;
                for i in 0..head_dim {
                    dot = q_vec[i].mul_add(k_vec[i], dot);
                }
                *slot = dot * scale;
                max_s = max_s.max(*slot);
            }
            let mut sum = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            let dst = &mut ctx[tq * dim + h_off..tq * dim + h_off + head_dim];
            for (tk, &p) in scores.iter().enumerate() {
                let w_p = p * inv;
                let v_vec = &v[tk * dim + h_off..tk * dim + h_off + head_dim];
                for i in 0..head_dim {
                    dst[i] = w_p.mul_add(v_vec[i], dst[i]);
                }
            }
        }
    }

    let attn_out = linear_seq(&ctx, seq_len, dim, &blk.wo, None, dim);
    let mut h1 = vec![0.0_f32; seq_len * dim];
    for i in 0..h1.len() {
        h1[i] = x[i] + attn_out[i];
    }

    let n2 = layer_norm_seq(&h1, seq_len, dim, &blk.ln2_w, &blk.ln2_b, eps);
    let mut up = linear_seq(&n2, seq_len, dim, &blk.ffn_up, None, ff_dim);
    for v_ref in &mut up {
        *v_ref = gelu_exact(*v_ref);
    }
    let down = linear_seq(&up, seq_len, ff_dim, &blk.ffn_down, None, dim);
    for i in 0..h1.len() {
        h1[i] += down[i];
    }
    Ok(h1)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::Write;
    use tensvode_loader_gguf::{GGML_TYPE_F32, GgufValue};

    fn write_minimal_gguf_v3(
        path: &Path,
        meta: &[(&str, GgufValue)],
        tensors: &[(&str, Vec<u64>, Vec<f32>)],
    ) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            match v {
                GgufValue::U32(n) => {
                    out.extend_from_slice(&4_u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                GgufValue::F32(f) => {
                    out.extend_from_slice(&6_u32.to_le_bytes());
                    out.extend_from_slice(&f.to_le_bytes());
                }
                _ => {}
            }
        }
        let mut offset = 0_u64;
        for (name, dims, data) in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            let bytes = (data.len() * 4) as u64;
            offset += bytes.div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, data) in tensors {
            for &f in data {
                out.extend_from_slice(&f.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&out).unwrap();
    }

    fn synth_wav_16bit(sample_rate: u32, num_samples: usize) -> Vec<u8> {
        let data_bytes = (num_samples * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..num_samples {
            let s = ((i as f32) * 0.12).sin() * 12_000.0;
            wav.extend_from_slice(&(s as i16).to_le_bytes());
        }
        wav
    }

    #[test]
    fn audio_and_video_gguf_encoders_and_multimodal_splicer_run_end_to_end() {
        let tmp = std::env::temp_dir().join(format!("tv_av_enc_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let llm_dim = 16_usize;

        // 1) Build synthetic GGUF audio encoder (n_mels=8, d=8, ff=16, blocks=1, heads=2, proj=16)
        let aud_path = tmp.join("audio_enc.gguf");
        let w = |n: usize, c: f32| -> Vec<f32> {
            (0..n).map(|i| (((i % 7) as f32) - 3.0) * c).collect()
        };
        write_minimal_gguf_v3(
            &aud_path,
            &[
                ("audio.n_mels", GgufValue::U32(8)),
                ("audio.embedding_length", GgufValue::U32(8)),
                ("audio.feed_forward_length", GgufValue::U32(16)),
                ("audio.block_count", GgufValue::U32(1)),
                ("audio.head_count", GgufValue::U32(2)),
                ("audio.projection_dim", GgufValue::U32(llm_dim as u32)),
            ],
            &[
                ("audio.conv1.weight", vec![3, 8, 8], w(8 * 8 * 3, 0.05)),
                ("audio.conv2.weight", vec![3, 8, 8], w(8 * 8 * 3, 0.05)),
                ("audio.blk.0.attn_q.weight", vec![8, 8], w(64, 0.08)),
                ("audio.blk.0.attn_k.weight", vec![8, 8], w(64, 0.08)),
                ("audio.blk.0.attn_v.weight", vec![8, 8], w(64, 0.08)),
                ("audio.blk.0.attn_out.weight", vec![8, 8], w(64, 0.08)),
                ("audio.blk.0.ffn_up.weight", vec![8, 16], w(128, 0.05)),
                ("audio.blk.0.ffn_down.weight", vec![16, 8], w(128, 0.05)),
                (
                    "audio.proj.weight",
                    vec![8, llm_dim as u64],
                    w(8 * llm_dim, 0.1),
                ),
            ],
        );

        let audio_enc = AudioGgufEncoder::open(&aud_path).unwrap();
        let wav = synth_wav_16bit(16_000, 1_600);
        let aud_toks = audio_enc.encode_wav_bytes(&wav).unwrap();
        assert!(aud_toks.num_tokens > 0);
        assert_eq!(aud_toks.hidden_dim, llm_dim);
        assert_eq!(aud_toks.num_tokens, aud_toks.mel_frames.div_ceil(2));
        assert!(aud_toks.embeddings.iter().all(|v| v.is_finite()));

        // 2) Build synthetic GGUF video encoder (t_patch=2, patch=2, d=8, ff=16, blocks=1, heads=2, proj=16)
        let vid_path = tmp.join("video_enc.gguf");
        let patch_dim = 3 * 2 * 2 * 2; // 24
        write_minimal_gguf_v3(
            &vid_path,
            &[
                ("video.temporal_patch_size", GgufValue::U32(2)),
                ("video.patch_size", GgufValue::U32(2)),
                ("video.embedding_length", GgufValue::U32(8)),
                ("video.feed_forward_length", GgufValue::U32(16)),
                ("video.block_count", GgufValue::U32(1)),
                ("video.head_count", GgufValue::U32(2)),
                ("video.projection_dim", GgufValue::U32(llm_dim as u32)),
            ],
            &[
                (
                    "video.patch_embd.weight",
                    vec![patch_dim as u64, 8],
                    w(patch_dim * 8, 0.04),
                ),
                ("video.blk.0.attn_q.weight", vec![8, 8], w(64, 0.08)),
                ("video.blk.0.attn_k.weight", vec![8, 8], w(64, 0.08)),
                ("video.blk.0.attn_v.weight", vec![8, 8], w(64, 0.08)),
                ("video.blk.0.attn_out.weight", vec![8, 8], w(64, 0.08)),
                ("video.blk.0.ffn_up.weight", vec![8, 16], w(128, 0.05)),
                ("video.blk.0.ffn_down.weight", vec![16, 8], w(128, 0.05)),
                (
                    "video.proj.weight",
                    vec![8, llm_dim as u64],
                    w(8 * llm_dim, 0.1),
                ),
            ],
        );

        let video_enc = VideoGgufEncoder::open(&vid_path).unwrap();
        let frames: Vec<DecodedRgbImage> = (0..4)
            .map(|f| DecodedRgbImage {
                width: 4,
                height: 4,
                rgb: (0..4 * 4 * 3).map(|i| ((i + f * 17) % 251) as u8).collect(),
            })
            .collect();
        let policy = VideoSamplePolicy {
            target_fps: 4.0,
            max_frames: 4,
            temporal_patch_size: 2,
        };
        let vid_toks = video_enc
            .encode_video_frames(&frames, 4.0, &policy)
            .unwrap();
        assert_eq!(vid_toks.grid_t, 2);
        assert_eq!(vid_toks.grid_h, 2);
        assert_eq!(vid_toks.grid_w, 2);
        assert_eq!(vid_toks.num_tokens, 8);
        assert_eq!(vid_toks.hidden_dim, llm_dim);
        assert!(vid_toks.embeddings.iter().all(|v| v.is_finite()));

        // 3) Unified multimodal splice: Text(2) + Audio + Video(8) + Text(1)
        let t_prefix = vec![0.25_f32; 2 * llm_dim];
        let t_suffix = vec![-0.5_f32; llm_dim];
        let spliced = MultimodalEmbeddingSplicer::splice(
            llm_dim,
            &[
                MultimodalSpan::Text {
                    num_tokens: 2,
                    embeddings: &t_prefix,
                },
                MultimodalSpan::Audio(&aud_toks),
                MultimodalSpan::Video(&vid_toks),
                MultimodalSpan::Text {
                    num_tokens: 1,
                    embeddings: &t_suffix,
                },
            ],
        )
        .unwrap();

        let expected_total = 2 + aud_toks.num_tokens + vid_toks.num_tokens + 1;
        assert_eq!(spliced.total_tokens, expected_total);
        assert_eq!(spliced.embeddings.len(), expected_total * llm_dim);
        assert_eq!(spliced.mrope_positions.len(), expected_total);
        assert!(spliced.mrope_positions.last().unwrap().t > spliced.mrope_positions[0].t);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
