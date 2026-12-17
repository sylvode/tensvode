//! Complete real DeepSeek-V4.1-Flash-1214 forward pass and autoregressive generation engine
//! matching `/inference/model.py`, `/inference/kernel.py`, and `/inference/engram.py` across
//! both `R0` direct HF SafeTensors and `R1`/`R3`+ sealed `TVQPACK` v1.0 packages.
//!
//! Supports full 1M (`1,048,576`) context baseline via on-the-fly YaRN RoPE frequencies,
//! 4-stream Hyper-Connections (`1+19` Sinkhorn), all 4 heterogeneous attention classes
//! (`SWA-only`, `ratio=2 FP32 compressor + indexer`, `ratio=1 BF16 compressor + 2-level candidate
//! generator`, and `secondary indexer reuse`), SSD-paged L1/L14 Engram lookup & gated injection,
//! dual-bias `sqrtsoftplus` 384-expert MoE with `swiglu_limit=10.0` + `BeforeDownCast`, and
//! optional Apple Silicon Metal GPU acceleration (`ds41_real_metal`).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    CancelToken, DS41_ENGRAM_DEAD, DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS, DS41_INIT_PRE_MIX,
    HcLayerParams, NgramHashState, bf16_to_f32, ds_hc_compute_coeffs, ds41_engram_offsets,
    ds41_engram_primes, f32_to_bf16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, hc_post_comb, hc_pre, linear_gemv, ue8m0_to_f32,
};

use crate::ds41_real_config::{Ds41RealConfig, Ds41RuntimeTokenizer};
use crate::ds41_real_weights::{
    Ds41CompressorWeights, Ds41EngramResidentWeights, Ds41IndexerWeights, Ds41LayerFixedWeights,
    Ds41LinearWeight, Ds41WeightProvider,
};

/// Result of a real DeepSeek-V4.1 forward/generation run.
#[derive(Clone, Debug)]
pub struct Ds41GenerateOutput {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub last_logits: Vec<f32>,
    pub text: String,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub verified_weight_bytes_read: usize,
    pub verified_engram_rows_read: usize,
    pub backend_label: &'static str,
}

#[inline]
fn bf16_round(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

#[inline]
fn fast_log2_ceil(x: f32) -> i32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    exp - 127 + i32::from(man != 0)
}

#[inline]
fn fast_pow2(exp: i32) -> f32 {
    let biased = (exp + 127).clamp(0, 254) as u32;
    f32::from_bits(biased << 23)
}

/// Exact `inference/kernel.py::act_quant_kernel(..., block_size=32, round_scale=True, inplace=True)`.
pub(crate) fn act_quant_fp8_ue8m0_inplace(x: &mut [f32]) {
    const FP8_MAX: f32 = 448.0;
    const FP8_MAX_INV: f32 = 1.0 / 448.0;
    for chunk in x.chunks_mut(32) {
        let amax = chunk
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(1e-4_f32);
        let scale = fast_pow2(fast_log2_ceil(amax * FP8_MAX_INV));
        let inv_s = 1.0 / scale;
        for v in chunk.iter_mut() {
            let clamped = (*v * inv_s).clamp(-FP8_MAX, FP8_MAX);
            let q = f32_to_fp8_e4m3_rne(clamped, true);
            *v = bf16_round(fp8_e4m3_to_f32(q) * scale);
        }
    }
}

/// Exact `inference/kernel.py::fp4_quant_kernel(..., block_size=32, scale_dtype=FE8M0, inplace=True)`.
fn fp4_act_quant_ue8m0_inplace(x: &mut [f32]) {
    const FP4_MAX: f32 = 6.0;
    const FP4_MAX_INV: f32 = 1.0 / 6.0;
    let floor = 6.0_f32 * f32::from_bits(1_u32 << 23); // 6 * 2^-126
    for chunk in x.chunks_mut(32) {
        let amax = chunk
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(floor);
        let scale = fast_pow2(fast_log2_ceil(amax * FP4_MAX_INV));
        let inv_s = 1.0 / scale;
        for v in chunk.iter_mut() {
            let clamped = (*v * inv_s).clamp(-FP4_MAX, FP4_MAX);
            let nib = f32_to_fp4_e2m1_rne(clamped).unwrap_or(0);
            *v = bf16_round(fp4_e2m1_to_f32(nib) * scale);
        }
    }
}

/// Exact `inference/kernel.py::fp4_quant_kernel(..., block_size=16, scale_dtype=FP8, inplace=True)`.
fn fp4_act_quant_e4m3_inplace(x: &mut [f32]) {
    const FP4_MAX: f32 = 6.0;
    const FLOOR: f32 = 6.0 * (1.0 / 512.0); // 6 * 2^-9
    for chunk in x.chunks_mut(16) {
        let amax = chunk
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()))
            .max(FLOOR);
        let s_fp8 = f32_to_fp8_e4m3_rne(amax / FP4_MAX, true);
        let scale = fp8_e4m3_to_f32(s_fp8);
        let inv_s = 1.0 / scale;
        for v in chunk.iter_mut() {
            let clamped = (*v * inv_s).clamp(-FP4_MAX, FP4_MAX);
            let nib = f32_to_fp4_e2m1_rne(clamped).unwrap_or(0);
            *v = bf16_round(fp4_e2m1_to_f32(nib) * scale);
        }
    }
}

fn rms_norm_bf16(x: &[f32], weight: &[f32], eps: f64) -> Vec<f32> {
    let n = x.len();
    let mut sum_sq = 0.0_f64;
    for &v in x {
        let vf = f64::from(v);
        sum_sq += vf * vf;
    }
    let inv = (sum_sq / (n as f64) + eps).sqrt().recip();
    let mut out = Vec::with_capacity(n);
    for (&v, &w) in x.iter().zip(weight.iter()) {
        out.push(bf16_round((f64::from(v) * inv * f64::from(w)) as f32));
    }
    out
}

fn precompute_rope_inv_freqs(
    dim: usize,
    original_seq_len: usize,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f64> {
    let half = dim / 2;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push(1.0 / base.powf((2 * i) as f64 / (dim as f64)));
    }
    if original_seq_len > 0 {
        let corrected_dim = |rotations: f64| -> f64 {
            (dim as f64)
                * ((original_seq_len as f64) / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((dim - 1) as f64);
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }
    freqs
}

/// Applies adjacent-pair complex rotary embedding to the LAST `rope_dim` elements of `vec`.
fn apply_rotary_emb_tail(vec: &mut [f32], pos: usize, inv_freqs: &[f64], inverse: bool) {
    let rd = inv_freqs.len() * 2;
    let start = vec.len().saturating_sub(rd);
    let tail = &mut vec[start..];
    let p = pos as f64;
    for (i, &freq) in inv_freqs.iter().enumerate() {
        let angle = p * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = f64::from(tail[2 * i]);
        let x1 = f64::from(tail[2 * i + 1]);
        let (y0, y1) = if inverse {
            (x0 * cos_a + x1 * sin_a, -x0 * sin_a + x1 * cos_a)
        } else {
            (x0 * cos_a - x1 * sin_a, x0 * sin_a + x1 * cos_a)
        };
        tail[2 * i] = bf16_round(y0 as f32);
        tail[2 * i + 1] = bf16_round(y1 as f32);
    }
}

/// Executes a single-token linear projection `y[N] = x[K] @ W[N, K]^T` matching `inference/model.py::linear`.
/// Uses dynamic FP8 activation quantization for FP8 & MXFP4 weights, optional Apple Metal GPU
/// acceleration, and multi-threaded CPU row-tiling for large matrices.
fn linear_vec(x: &[f32], w: &Ds41LinearWeight, round_out_bf16: bool) -> CoreResult<Vec<f32>> {
    match w {
        Ds41LinearWeight::Fp8Block32 {
            rows,
            cols,
            weights,
            scales,
        } => {
            let mut x_q = x.to_vec();
            act_quant_fp8_ue8m0_inplace(&mut x_q);
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            if *rows >= 256
                && let Ok(mut y) = crate::ds41_real_metal::try_metal_fp8_block32_gemv(
                    weights, scales, &x_q, *rows, *cols,
                )
            {
                if round_out_bf16 {
                    for v in &mut y {
                        *v = bf16_round(*v);
                    }
                }
                return Ok(y);
            }
            let mut y = cpu_fp8_block32_gemv(weights, scales, &x_q, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::Mxfp4 {
            rows,
            cols,
            i8_packed,
            scales,
        } => {
            let mut x_q = x.to_vec();
            act_quant_fp8_ue8m0_inplace(&mut x_q);
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            if *rows >= 256
                && let Ok(mut y) = crate::ds41_real_metal::try_metal_mxfp4_gemv(
                    i8_packed, scales, &x_q, *rows, *cols,
                )
            {
                if round_out_bf16 {
                    for v in &mut y {
                        *v = bf16_round(*v);
                    }
                }
                return Ok(y);
            }
            let mut y = cpu_mxfp4_gemv(i8_packed, scales, &x_q, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::Bf16 { rows, cols, data } => {
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            if *rows >= 1024
                && let Ok(mut y) =
                    crate::ds41_real_metal::try_metal_bf16_gemv(data, x, *rows, *cols)
            {
                if round_out_bf16 {
                    for v in &mut y {
                        *v = bf16_round(*v);
                    }
                }
                return Ok(y);
            }
            let mut y = cpu_bf16_gemv(data, x, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::F32 { rows, cols, data } => {
            let mut y = cpu_f32_gemv(data, x, *rows, *cols);
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
        Ds41LinearWeight::QuantMatrix(mat) => {
            let cancel = CancelToken::new();
            let mut y = linear_gemv(x, mat, &cancel)?;
            if round_out_bf16 {
                for v in &mut y {
                    *v = bf16_round(*v);
                }
            }
            Ok(y)
        }
    }
}

fn cpu_fp8_block32_gemv(
    weights: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let s_cols = cols.div_ceil(32);
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    if n_threads <= 1 {
        fp8_block32_rows(weights, scales, x, cols, s_cols, 0, &mut y);
        return y;
    }
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r_start = t_idx * chunk;
            s.spawn(move || {
                fp8_block32_rows(weights, scales, x, cols, s_cols, r_start, y_chunk);
            });
        }
    });
    y
}

fn fp8_block32_rows(
    weights: &[u8],
    scales: &[u8],
    x: &[f32],
    cols: usize,
    s_cols: usize,
    r_start: usize,
    y_out: &mut [f32],
) {
    for (local_r, dst) in y_out.iter_mut().enumerate() {
        let r = r_start + local_r;
        let sr = r / 32;
        let w_row = &weights[r * cols..(r + 1) * cols];
        let s_row = &scales[sr * s_cols..(sr + 1) * s_cols];
        let mut total = 0.0_f32;
        for (bk, &s_byte) in s_row.iter().enumerate() {
            let scale = ue8m0_to_f32(s_byte);
            let k0 = bk * 32;
            let k1 = (k0 + 32).min(cols);
            let mut blk_acc = 0.0_f32;
            for k in k0..k1 {
                blk_acc += fp8_e4m3_to_f32(w_row[k]) * x[k];
            }
            total += blk_acc * scale;
        }
        *dst = total;
    }
}

fn cpu_mxfp4_gemv(
    i8_packed: &[u8],
    scales: &[u8],
    x: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let packed_cols = cols / 2;
    let s_cols = cols.div_ceil(32);
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    if n_threads <= 1 {
        mxfp4_rows(i8_packed, scales, x, packed_cols, s_cols, 0, &mut y);
        return y;
    }
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r_start = t_idx * chunk;
            s.spawn(move || {
                mxfp4_rows(i8_packed, scales, x, packed_cols, s_cols, r_start, y_chunk);
            });
        }
    });
    y
}

fn mxfp4_rows(
    i8_packed: &[u8],
    scales: &[u8],
    x: &[f32],
    packed_cols: usize,
    s_cols: usize,
    r_start: usize,
    y_out: &mut [f32],
) {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (local_r, dst) in y_out.iter_mut().enumerate() {
        let r = r_start + local_r;
        let w_row = &i8_packed[r * packed_cols..(r + 1) * packed_cols];
        let s_row = &scales[r * s_cols..(r + 1) * s_cols];
        let mut total = 0.0_f32;
        for (bk, &s_byte) in s_row.iter().enumerate() {
            let scale = ue8m0_to_f32(s_byte);
            let p0 = bk * 16;
            let p1 = (p0 + 16).min(packed_cols);
            let mut blk_acc = 0.0_f32;
            for (rel, &byte) in w_row[p0..p1].iter().enumerate() {
                let k = (p0 + rel) * 2;
                blk_acc += LUT[(byte & 0x0F) as usize] * x[k]
                    + LUT[((byte >> 4) & 0x0F) as usize] * x[k + 1];
            }
            total += blk_acc * scale;
        }
        *dst = total;
    }
}

fn cpu_bf16_gemv(data: &[u16], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows];
    let n_threads = if rows >= 512 {
        std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(16)
    } else {
        1
    };
    if n_threads <= 1 {
        bf16_rows(data, x, cols, 0, &mut y);
        return y;
    }
    let chunk = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (t_idx, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let r_start = t_idx * chunk;
            s.spawn(move || {
                bf16_rows(data, x, cols, r_start, y_chunk);
            });
        }
    });
    y
}

fn bf16_rows(data: &[u16], x: &[f32], cols: usize, r_start: usize, y_out: &mut [f32]) {
    for (local_r, dst) in y_out.iter_mut().enumerate() {
        let r = r_start + local_r;
        let w_row = &data[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for c in 0..cols {
            acc += bf16_to_f32(w_row[c]) * x[c];
        }
        *dst = acc;
    }
}

fn cpu_f32_gemv(data: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; rows];
    for (r, dst) in y.iter_mut().enumerate() {
        let w_row = &data[r * cols..(r + 1) * cols];
        let mut acc = 0.0_f32;
        for c in 0..cols {
            acc += w_row[c] * x[c];
        }
        *dst = acc;
    }
    y
}

/// Level-one candidate block filter matching `inference/model.py::select_candidate_blocks`.
fn select_candidate_blocks(
    logits: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = logits.len();
    if width == 0 || block_size == 0 {
        return Vec::new();
    }
    let num_blocks = width.div_ceil(block_size);
    let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
    for (pos, &val) in logits.iter().enumerate() {
        let b = pos / block_size;
        if val > block_scores[b] {
            block_scores[b] = val;
        }
    }
    if compress_len > 0 {
        let last_block = (compress_len - 1) / block_size;
        if last_block < num_blocks {
            block_scores[last_block] = f32::INFINITY;
        }
    }
    let mut indexed: Vec<(usize, f32)> = block_scores.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let k = topk_blocks.min(num_blocks);
    let mut keep_block = vec![false; num_blocks];
    for &(b, val) in indexed.iter().take(k) {
        if val > f32::NEG_INFINITY {
            keep_block[b] = true;
        }
    }
    let mut mask = vec![false; width];
    for (pos, m) in mask.iter_mut().enumerate() {
        *m = keep_block[pos / block_size];
    }
    mask
}

/// Per-layer compressor state holding partial groups across decode steps (`ratio > 1`).
struct CompressorState {
    kv_state: Vec<f32>,
    score_state: Vec<f32>,
}

impl CompressorState {
    fn new(ratio: usize, head_dim: usize) -> Self {
        Self {
            kv_state: vec![0.0_f32; ratio * head_dim],
            score_state: vec![f32::NEG_INFINITY; ratio * head_dim],
        }
    }
}

/// Dynamic session KV & Engram hash cache supporting arbitrary sequence lengths up to 1M tokens.
pub struct Ds41SessionState {
    /// Per-layer ring buffer `[window_size][head_dim]`.
    window_kv: Vec<Vec<Vec<f32>>>,
    /// Per `kv_source_layer` compressed KV sequence `[n_compressed][head_dim]`.
    compress_kv: BTreeMap<usize, Vec<Vec<f32>>>,
    /// Per `kv_source_layer` index key sequence `[n_compressed][index_head_dim]`.
    index_k: BTreeMap<usize, Vec<Vec<f32>>>,
    /// Per `kv_source_layer` partial-group compressor buffer (`ratio > 1`).
    comp_states: BTreeMap<usize, CompressorState>,
    /// Engram rolling n-gram state.
    engram_state: NgramHashState,
}

impl Ds41SessionState {
    fn new(cfg: &Ds41RealConfig, tok: &Ds41RuntimeTokenizer) -> Self {
        let mut window_kv = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            window_kv.push(vec![vec![0.0_f32; cfg.head_dim]; cfg.sliding_window]);
        }
        let mut compress_kv = BTreeMap::new();
        let mut index_k = BTreeMap::new();
        let mut comp_states = BTreeMap::new();
        for &lid in &cfg.kv_source_layers {
            compress_kv.insert(lid, Vec::new());
            index_k.insert(lid, Vec::new());
            let r = cfg.compress_ratio_for(lid);
            if r > 1 {
                comp_states.insert(lid, CompressorState::new(r, cfg.head_dim));
            }
        }
        let comp_pad = tok
            .engram_compressed_map()
            .get(cfg.engram_pad_token_id as usize)
            .copied()
            .unwrap_or(0);
        Self {
            window_kv,
            compress_kv,
            index_k,
            comp_states,
            engram_state: NgramHashState::new(comp_pad),
        }
    }
}

/// Transient cross-layer shared attention slots matching `SharedAttentionRuntime` in `model.py`.
#[derive(Default)]
struct SharedAttnFrame {
    active_kv_source: Option<usize>,
    topk_idxs: Vec<Vec<i32>>,
    candidates: Vec<Vec<bool>>,
}

/// Complete real DeepSeek-V4.1 inference engine backed by either `R0` SafeTensors or `R1`+ `TVQPACK`.
pub struct Ds41RealEngine {
    cfg: Ds41RealConfig,
    tokenizer: Ds41RuntimeTokenizer,
    weights: Ds41WeightProvider,
    swa_inv_freqs: Vec<f64>,
    compress_inv_freqs: Vec<f64>,
    engram_primes: [[u64; 24]; 2],
    engram_offsets: [[u64; 24]; 2],
}

impl Ds41RealEngine {
    /// Opens an `R0` direct HuggingFace SafeTensors DeepSeek-V4.1 directory.
    pub fn open_hf_dir(dir: &Path) -> CoreResult<Self> {
        let cfg = Ds41RealConfig::from_dir(dir)?;
        let tokenizer = Ds41RuntimeTokenizer::load_from_dir(dir, &cfg);
        let weights = Ds41WeightProvider::open_hf_dir(dir, cfg.clone())?;
        Ok(Self::build(cfg, tokenizer, weights))
    }

    /// Opens a sealed `TVQPACK` v1.0 DeepSeek-V4.1 directory if it carries a full model tensor
    /// catalog (`__tvqpack__.tensor_catalog` + `assets/config.json`).
    pub fn try_open_tvqpack_dir(dir: &Path) -> CoreResult<Option<Self>> {
        let Ok(cfg) = Ds41RealConfig::from_dir(dir) else {
            return Ok(None);
        };
        let Some(weights) = Ds41WeightProvider::try_open_tvqpack(dir, cfg.clone())? else {
            return Ok(None);
        };
        let tokenizer = Ds41RuntimeTokenizer::load_from_dir(dir, &cfg);
        Ok(Some(Self::build(cfg, tokenizer, weights)))
    }

    fn build(
        cfg: Ds41RealConfig,
        tokenizer: Ds41RuntimeTokenizer,
        weights: Ds41WeightProvider,
    ) -> Self {
        let swa_inv_freqs = precompute_rope_inv_freqs(
            cfg.rope_head_dim,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let compress_inv_freqs = precompute_rope_inv_freqs(
            cfg.rope_head_dim,
            cfg.original_seq_len,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.beta_fast,
            cfg.beta_slow,
        );
        let engram_primes = ds41_engram_primes();
        let engram_offsets = ds41_engram_offsets(&engram_primes);
        Self {
            cfg,
            tokenizer,
            weights,
            swa_inv_freqs,
            compress_inv_freqs,
            engram_primes,
            engram_offsets,
        }
    }

    #[must_use]
    pub const fn config(&self) -> &Ds41RealConfig {
        &self.cfg
    }

    #[must_use]
    pub const fn tokenizer(&self) -> &Ds41RuntimeTokenizer {
        &self.tokenizer
    }

    #[must_use]
    pub const fn backend_label(&self) -> &'static str {
        let is_metal = cfg!(all(
            any(target_os = "macos", target_os = "ios"),
            feature = "metal"
        ));
        match (self.weights.is_tvqpack(), is_metal) {
            (true, true) => "tvqpack-ds41-metal",
            (true, false) => "tvqpack-ds41-cpu",
            (false, true) => "hf-ds41-r0-metal",
            (false, false) => "hf-ds41-r0-cpu",
        }
    }

    #[must_use]
    pub fn new_session(&self) -> Ds41SessionState {
        Ds41SessionState::new(&self.cfg, &self.tokenizer)
    }

    /// Computes Engram row IDs for each token in `input_ids` for every configured Engram layer.
    fn compute_engram_hashes(
        &self,
        input_ids: &[u32],
        state: &mut NgramHashState,
    ) -> Vec<Vec<Vec<u64>>> {
        let n_eng_layers = self.cfg.engram_layer_ids.len();
        let n_cols = self.cfg.engram_n_hash_cols();
        if n_eng_layers == 0 || n_cols == 0 {
            return Vec::new();
        }
        let mults = [DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L14_MULTS];
        let comp_map = self.tokenizer.engram_compressed_map();
        let mut out = Vec::with_capacity(input_ids.len());

        for &raw_id in input_ids {
            let is_text = raw_id != self.cfg.image_token_id;
            let comp_id = if is_text {
                comp_map.get(raw_id as usize).copied().unwrap_or(0)
            } else {
                0
            };
            let window = state.step(comp_id, is_text);
            let mut per_layer = Vec::with_capacity(n_eng_layers);
            for l_idx in 0..n_eng_layers {
                let m = mults[l_idx % 2];
                let p0 = window[0].wrapping_mul(m[0]);
                let p1 = window[1].wrapping_mul(m[1]);
                let p2 = window[2].wrapping_mul(m[2]);
                let p3 = window[3].wrapping_mul(m[3]);
                let hashes = [p0 ^ p1, (p0 ^ p1) ^ p2, ((p0 ^ p1) ^ p2) ^ p3];
                let row_cap = self
                    .cfg
                    .engram_num_embeddings
                    .get(l_idx)
                    .copied()
                    .unwrap_or(1)
                    .max(1);
                let mut cols = Vec::with_capacity(n_cols);
                for c in 0..n_cols {
                    let ord = (c / self.cfg.engram_n_heads.max(1)).min(2);
                    let h_val = hashes[ord];
                    let row_id = if c < 24 && l_idx < 2 && row_cap > 16_000_000 {
                        let prime = self.engram_primes[l_idx][c];
                        let rem = h_val.rem_euclid(prime as i64) as u64;
                        self.engram_offsets[l_idx][c] + rem
                    } else {
                        h_val.rem_euclid(row_cap as i64) as u64
                    };
                    cols.push(row_id);
                }
                per_layer.push(cols);
            }
            out.push(per_layer);
        }
        let _ = DS41_ENGRAM_DEAD;
        out
    }

    /// Executes a full exact 40-layer (or 8-layer micro) forward step over `input_ids` starting at
    /// `start_pos`, returning the final-position FP32 vocabulary logits `[vocab_size]`.
    pub fn forward_logits(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<f32>> {
        if input_ids.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_logits",
                "input_ids must be non-empty",
            ));
        }
        if start_pos + input_ids.len() > self.cfg.max_position_embeddings {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41RealEngine::forward_logits",
                format!(
                    "sequence length {} exceeds 1M baseline {}",
                    start_pos + input_ids.len(),
                    self.cfg.max_position_embeddings
                ),
            ));
        }

        // Embed tokens and expand to `hc_mult` parallel Hyper-Connection copies.
        let (h_streams, pre_mixes) = self.forward_layers_range(
            input_ids,
            start_pos,
            0..self.cfg.num_hidden_layers,
            session,
        )?;

        // Collapse final 4 streams with last layer's `ffn_pre`, apply final RMSNorm, project `lm_head`.
        let last = input_ids.len() - 1;
        let final_h = hc_pre(&h_streams[last], &pre_mixes[last], self.cfg.hidden_size)?;
        let norm_w = self.weights.load_final_norm()?;
        let final_normed = rms_norm_bf16(&final_h, &norm_w, self.cfg.rms_norm_eps);
        let lm_head = self.weights.load_lm_head()?;
        linear_vec(&final_normed, &lm_head, false)
    }

    /// Executes `embed -> layers[layer_range]` and returns the 4-stream hidden states + `pre_mix`
    /// vectors (used by full `forward_logits` and partial-shard layer verification).
    #[allow(clippy::type_complexity)]
    pub fn forward_layers_range(
        &self,
        input_ids: &[u32],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        session: &mut Ds41SessionState,
    ) -> CoreResult<(Vec<Vec<f32>>, Vec<[f32; 4]>)> {
        let seqlen = input_ids.len();
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let engram_hashes = self.compute_engram_hashes(input_ids, &mut session.engram_state);

        let mut h_streams: Vec<Vec<f32>> = Vec::with_capacity(seqlen);
        for &tid in input_ids {
            let emb = self.weights.read_embed_row(tid)?;
            let mut expanded = Vec::with_capacity(hc * dim);
            for _ in 0..hc {
                expanded.extend_from_slice(&emb);
            }
            h_streams.push(expanded);
        }
        let mut pre_mixes: Vec<[f32; 4]> = vec![DS41_INIT_PRE_MIX; seqlen];
        let mut shared = SharedAttnFrame::default();

        for layer_id in layer_range {
            let lw = self.weights.load_layer_fixed(layer_id)?;

            // Optional Engram SSD lookup + 4-stream independent RMS gated injection before attention.
            if let Some(eng_idx) = self.cfg.engram_layer_index(layer_id)
                && let Some(ref eng_w) = lw.engram
            {
                for t in 0..seqlen {
                    if input_ids[t] != self.cfg.image_token_id {
                        self.apply_engram_token(
                            layer_id,
                            &engram_hashes[t][eng_idx],
                            eng_w,
                            &mut h_streams[t],
                        )?;
                    }
                }
            }

            // 1. Attention sublayer inside 4-stream Hyper-Connections.
            let mut attn_inputs = Vec::with_capacity(seqlen);
            let mut attn_coeffs = Vec::with_capacity(seqlen);
            let hc_attn_params = HcLayerParams {
                fn_w: lw.hc_attn.fn_w.clone(),
                hidden_dim: dim,
                base: lw.hc_attn.base,
                scale: lw.hc_attn.scale,
            };
            for t in 0..seqlen {
                let coeffs = ds_hc_compute_coeffs(&h_streams[t], &hc_attn_params)?;
                let collapsed = hc_pre(&h_streams[t], &pre_mixes[t], dim)?;
                let normed = rms_norm_bf16(&collapsed, &lw.attn_norm, self.cfg.rms_norm_eps);
                attn_coeffs.push(coeffs);
                attn_inputs.push(normed);
            }

            let attn_outs = self.forward_attention(
                layer_id,
                &attn_inputs,
                start_pos,
                &lw,
                session,
                &mut shared,
            )?;

            for t in 0..seqlen {
                let updated = hc_post_comb(
                    &h_streams[t],
                    &attn_outs[t],
                    &attn_coeffs[t].post,
                    &attn_coeffs[t].comb,
                    dim,
                )?;
                h_streams[t] = updated.into_iter().map(bf16_round).collect();
            }

            // 2. MoE FFN sublayer inside 4-stream Hyper-Connections.
            let hc_ffn_params = HcLayerParams {
                fn_w: lw.hc_ffn.fn_w.clone(),
                hidden_dim: dim,
                base: lw.hc_ffn.base,
                scale: lw.hc_ffn.scale,
            };
            for t in 0..seqlen {
                let ffn_coeffs = ds_hc_compute_coeffs(&h_streams[t], &hc_ffn_params)?;
                // FFN uses `attn_coeffs.pre` (produced by this layer's attention HC step!).
                let collapsed = hc_pre(&h_streams[t], &attn_coeffs[t].pre, dim)?;
                let normed = rms_norm_bf16(&collapsed, &lw.ffn_norm, self.cfg.rms_norm_eps);
                let is_img = input_ids[t] == self.cfg.image_token_id;
                let moe_out = self.forward_moe_token(layer_id, &normed, is_img, &lw)?;
                let updated = hc_post_comb(
                    &h_streams[t],
                    &moe_out,
                    &ffn_coeffs.post,
                    &ffn_coeffs.comb,
                    dim,
                )?;
                h_streams[t] = updated.into_iter().map(bf16_round).collect();
                pre_mixes[t] = ffn_coeffs.pre;
            }
        }
        Ok((h_streams, pre_mixes))
    }

    fn apply_engram_token(
        &self,
        layer_id: usize,
        row_ids: &[u64],
        eng_w: &Ds41EngramResidentWeights,
        h_4: &mut [f32],
    ) -> CoreResult<()> {
        let dim = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let flat_emb = self.weights.gather_engram_rows(layer_id, row_ids)?;
        let kv = linear_vec(&flat_emb, &eng_w.wkv, true)?;
        let key_all = &kv[..hc * dim];
        let val = &kv[hc * dim..hc * dim + dim];
        let eps = self.cfg.rms_norm_eps;
        let inv_sqrt_d = (dim as f64).sqrt().recip();

        for c in 0..hc {
            let h_c = &mut h_4[c * dim..(c + 1) * dim];
            let k_c = &key_all[c * dim..(c + 1) * dim];
            let w_c = &eng_w.qk_weight[c * dim..(c + 1) * dim];
            let mut h_sq = 0.0_f64;
            let mut k_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            for d in 0..dim {
                let hv = f64::from(h_c[d]);
                let kv_v = f64::from(k_c[d]);
                h_sq += hv * hv;
                k_sq += kv_v * kv_v;
                dot += hv * f64::from(w_c[d]) * kv_v;
            }
            let rstd = (h_sq / (dim as f64) + eps).sqrt().recip()
                * (k_sq / (dim as f64) + eps).sqrt().recip();
            let scaled_dot = dot * rstd * inv_sqrt_d;
            let signed_sqrt = scaled_dot.abs().max(1e-6).sqrt().copysign(scaled_dot);
            let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
            for d in 0..dim {
                h_c[d] = bf16_round((f64::from(h_c[d]) + gate * f64::from(val[d])) as f32);
            }
        }
        Ok(())
    }

    fn forward_attention(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        start_pos: usize,
        lw: &Ds41LayerFixedWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let seqlen = xs.len();
        let n_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let ratio = self.cfg.compress_ratio_for(layer_id);
        let inv_freqs = if ratio > 0 {
            &self.compress_inv_freqs
        } else {
            &self.swa_inv_freqs
        };

        // 1. Q projections + RoPE, and sliding-window KV projections + RoPE + FP8 act quant.
        let mut qrs = Vec::with_capacity(seqlen);
        let mut qs = Vec::with_capacity(seqlen);
        let mut win_kvs_new = Vec::with_capacity(seqlen);
        for (t, x) in xs.iter().enumerate() {
            let pos = start_pos + t;
            let qr = rms_norm_bf16(
                &linear_vec(x, &lw.wq_a, true)?,
                &lw.q_norm,
                self.cfg.rms_norm_eps,
            );
            let mut q_flat = linear_vec(&qr, &lw.wq_b, true)?;
            for h in 0..n_heads {
                apply_rotary_emb_tail(&mut q_flat[h * hd..(h + 1) * hd], pos, inv_freqs, false);
            }
            let mut kv = rms_norm_bf16(
                &linear_vec(x, &lw.wkv, true)?,
                &lw.kv_norm,
                self.cfg.rms_norm_eps,
            );
            apply_rotary_emb_tail(&mut kv, pos, inv_freqs, false);
            act_quant_fp8_ue8m0_inplace(&mut kv);
            qrs.push(qr);
            qs.push(q_flat);
            win_kvs_new.push(kv);
        }

        // Update sliding-window ring buffer and build window KV slice + per-query window indices.
        let (window_kv_pool, window_idxs): (Vec<Vec<f32>>, Vec<Vec<i32>>) = if start_pos == 0 {
            if seqlen <= win {
                for (i, kv) in win_kvs_new.iter().enumerate() {
                    session.window_kv[layer_id][i].copy_from_slice(kv);
                }
            } else {
                let cutoff = seqlen % win;
                let tail = &win_kvs_new[seqlen - win..];
                for i in 0..(win - cutoff) {
                    session.window_kv[layer_id][cutoff + i].copy_from_slice(&tail[i]);
                }
                for i in 0..cutoff {
                    session.window_kv[layer_id][i].copy_from_slice(&tail[win - cutoff + i]);
                }
            }
            let mut idxs = Vec::with_capacity(seqlen);
            let k_w = seqlen.min(win);
            for t in 0..seqlen {
                let lo = (t + 1).saturating_sub(win);
                let mut row = Vec::with_capacity(k_w);
                for j in 0..k_w {
                    let cand = lo + j;
                    row.push(if cand <= t { cand as i32 } else { -1 });
                }
                idxs.push(row);
            }
            (win_kvs_new, idxs)
        } else {
            // Decode step (seqlen == 1, or multi-token continuation).
            let mut idxs = Vec::with_capacity(seqlen);
            for (t, kv) in win_kvs_new.iter().enumerate() {
                let abs_pos = start_pos + t;
                session.window_kv[layer_id][abs_pos % win].copy_from_slice(kv);
                let oldest = (abs_pos % win) + 1;
                let mut row = Vec::with_capacity(win);
                for slot in (oldest..win).chain(0..oldest) {
                    row.push(if slot <= abs_pos { slot as i32 } else { -1 });
                }
                idxs.push(row);
            }
            (session.window_kv[layer_id].clone(), idxs)
        };

        // 2. Optional compressed KV + sparse Indexer path (`compress_ratio > 0`).
        let mut combined_kv = window_kv_pool;
        let mut combined_idxs = window_idxs;
        if ratio > 0 {
            let offset = combined_kv.len() as i32;
            let (comp_kv_slice, comp_idxs) = self.forward_compress_kv(
                layer_id, xs, &qrs, start_pos, offset, ratio, inv_freqs, lw, session, shared,
            )?;
            combined_kv.extend(comp_kv_slice);
            for (w_row, c_row) in combined_idxs.iter_mut().zip(comp_idxs) {
                w_row.extend(c_row);
            }
        }

        // 3. Sparse multi-head attention with learnable `attn_sink` + inverse RoPE + grouped `wo_a -> wo_b`.
        let scale = (hd as f64).sqrt().recip();
        let o_groups = self.cfg.o_groups;
        let o_rank = self.cfg.o_lora_rank;
        let group_in = lw.wo_a_group_in;
        let mut outputs = Vec::with_capacity(seqlen);

        for t in 0..seqlen {
            let pos = start_pos + t;
            let mut o_flat = vec![0.0_f32; n_heads * hd];
            for h in 0..n_heads {
                let q_h = &qs[t][h * hd..(h + 1) * hd];
                let mut max_s = -1e30_f64;
                let mut scores = Vec::with_capacity(combined_idxs[t].len());
                for &idx in &combined_idxs[t] {
                    if idx < 0 {
                        scores.push(f64::NEG_INFINITY);
                        continue;
                    }
                    let kv_v = &combined_kv[idx as usize];
                    let mut dot = 0.0_f64;
                    for d in 0..hd {
                        dot += f64::from(q_h[d]) * f64::from(kv_v[d]);
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut sum_exp = 0.0_f64;
                let mut acc = vec![0.0_f64; hd];
                for (&idx, &s) in combined_idxs[t].iter().zip(scores.iter()) {
                    if idx < 0 || !s.is_finite() {
                        continue;
                    }
                    let w = (s - max_s).exp();
                    sum_exp += w;
                    let kv_v = &combined_kv[idx as usize];
                    for d in 0..hd {
                        acc[d] += w * f64::from(kv_v[d]);
                    }
                }
                sum_exp += (f64::from(lw.attn_sink[h]) - max_s).exp();
                let inv_sum = if sum_exp > 0.0 { sum_exp.recip() } else { 0.0 };
                let o_h = &mut o_flat[h * hd..(h + 1) * hd];
                for d in 0..hd {
                    o_h[d] = bf16_round((acc[d] * inv_sum) as f32);
                }
                // Remove query's RoPE so shared compressed KV stays in one rotated form (`model.py` L782).
                apply_rotary_emb_tail(o_h, pos, inv_freqs, true);
            }

            // `act_quant(o, 32, ue8m0, inplace=True)` then block-diagonal `wo_a` -> `wo_b`.
            act_quant_fp8_ue8m0_inplace(&mut o_flat);
            let mut proj_o = vec![0.0_f32; o_groups * o_rank];
            for g in 0..o_groups {
                let x_g = &o_flat[g * group_in..(g + 1) * group_in];
                for r in 0..o_rank {
                    let w_base = (g * o_rank + r) * group_in;
                    let mut acc = 0.0_f32;
                    for d in 0..group_in {
                        acc += x_g[d] * bf16_to_f32(lw.wo_a_bf16[w_base + d]);
                    }
                    proj_o[g * o_rank + r] = bf16_round(acc);
                }
            }
            outputs.push(linear_vec(&proj_o, &lw.wo_b, true)?);
        }
        Ok(outputs)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_compress_kv(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        qrs: &[Vec<f32>],
        start_pos: usize,
        offset: i32,
        ratio: usize,
        inv_freqs: &[f64],
        lw: &Ds41LayerFixedWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
    ) -> CoreResult<(Vec<Vec<f32>>, Vec<Vec<i32>>)> {
        let seqlen = xs.len();
        let end_pos = start_pos + seqlen;
        let compress_len = end_pos / ratio;
        let is_kv_source = self.cfg.is_kv_source(layer_id);
        let mut new_latents: Vec<Vec<f32>> = Vec::new();

        if is_kv_source {
            if let Some(ref comp_w) = lw.compressor {
                new_latents =
                    self.run_compressor(layer_id, xs, start_pos, ratio, comp_w, session)?;
            }
            shared.active_kv_source = Some(layer_id);
        }
        let kv_src = shared.active_kv_source.unwrap_or(layer_id);

        // Run indexer BEFORE rotating & FP4-quantizing `new_latents` (`model.py` L750).
        let idxs = if self.cfg.is_index_source(layer_id) {
            let computed = if compress_len == 0 {
                vec![Vec::new(); seqlen]
            } else if let Some(ref idx_w) = lw.indexer {
                self.run_indexer(
                    layer_id,
                    kv_src,
                    xs,
                    qrs,
                    &new_latents,
                    start_pos,
                    offset,
                    ratio,
                    inv_freqs,
                    idx_w,
                    session,
                    shared,
                )?
            } else {
                vec![Vec::new(); seqlen]
            };
            shared.topk_idxs = computed.clone();
            computed
        } else {
            shared.topk_idxs.clone()
        };

        // Now rotate and E4M3-FP4(G=16) quantize newly produced latents into `compress_kv_cache`.
        if is_kv_source && !new_latents.is_empty() {
            let base_group = start_pos / ratio;
            let cache = session.compress_kv.entry(layer_id).or_default();
            for (g_off, mut lat) in new_latents.into_iter().enumerate() {
                let g_idx = base_group + g_off;
                let rope_pos = if start_pos == 0 {
                    g_idx * ratio
                } else {
                    (start_pos + 1).saturating_sub(ratio)
                };
                apply_rotary_emb_tail(&mut lat, rope_pos, inv_freqs, false);
                fp4_act_quant_e4m3_inplace(&mut lat);
                if g_idx < cache.len() {
                    cache[g_idx] = lat;
                } else {
                    cache.push(lat);
                }
            }
        }

        let kv_slice = session
            .compress_kv
            .get(&kv_src)
            .map(|v| v[..compress_len.min(v.len())].to_vec())
            .unwrap_or_default();
        Ok((kv_slice, idxs))
    }

    fn run_compressor(
        &self,
        layer_id: usize,
        xs: &[Vec<f32>],
        start_pos: usize,
        ratio: usize,
        cw: &Ds41CompressorWeights,
        session: &mut Ds41SessionState,
    ) -> CoreResult<Vec<Vec<f32>>> {
        let hd = self.cfg.head_dim;
        if ratio == 1 {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                let kv = linear_vec(x, &cw.wkv, true)?;
                out.push(rms_norm_bf16(&kv, &cw.norm, self.cfg.rms_norm_eps));
            }
            return Ok(out);
        }

        let state = session
            .comp_states
            .entry(layer_id)
            .or_insert_with(|| CompressorState::new(ratio, hd));
        let mut out = Vec::new();
        for (t, x) in xs.iter().enumerate() {
            let pos = start_pos + t;
            let slot = pos % ratio;
            let kv = linear_vec(x, &cw.wkv, false)?;
            let score = if let Some(ref wg) = cw.wgate {
                let s_raw = linear_vec(x, wg, false)?;
                if s_raw.len() == 1 {
                    vec![s_raw[0]; hd]
                } else {
                    s_raw
                }
            } else {
                vec![0.0_f32; hd]
            };
            state.kv_state[slot * hd..(slot + 1) * hd].copy_from_slice(&kv);
            state.score_state[slot * hd..(slot + 1) * hd].copy_from_slice(&score);

            if (pos + 1).is_multiple_of(ratio) {
                let mut pooled = vec![0.0_f32; hd];
                for d in 0..hd {
                    let mut m = f64::NEG_INFINITY;
                    for r in 0..ratio {
                        m = m.max(f64::from(state.score_state[r * hd + d]));
                    }
                    let mut sum_e = 0.0_f64;
                    let mut acc = 0.0_f64;
                    for r in 0..ratio {
                        let e = (f64::from(state.score_state[r * hd + d]) - m).exp();
                        sum_e += e;
                        acc += e * f64::from(state.kv_state[r * hd + d]);
                    }
                    pooled[d] = bf16_round((acc / sum_e) as f32);
                }
                out.push(rms_norm_bf16(&pooled, &cw.norm, self.cfg.rms_norm_eps));
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_indexer(
        &self,
        layer_id: usize,
        kv_src: usize,
        xs: &[Vec<f32>],
        qrs: &[Vec<f32>],
        new_latents: &[Vec<f32>],
        start_pos: usize,
        offset: i32,
        ratio: usize,
        inv_freqs: &[f64],
        iw: &Ds41IndexerWeights,
        session: &mut Ds41SessionState,
        shared: &mut SharedAttnFrame,
    ) -> CoreResult<Vec<Vec<i32>>> {
        let seqlen = xs.len();
        let end_pos = start_pos + seqlen;
        let compress_len = end_pos / ratio;
        let n_ih = self.cfg.index_n_heads;
        let ihd = self.cfg.index_head_dim;

        // If this layer owns K (is a kv_source_layer), append new index keys.
        if self.cfg.is_kv_source(layer_id)
            && !new_latents.is_empty()
            && let (Some(wk), Some(k_norm)) = (&iw.wk, &iw.k_norm)
        {
            let base_group = start_pos / ratio;
            let k_cache = session.index_k.entry(layer_id).or_default();
            for (g_off, lat) in new_latents.iter().enumerate() {
                let g_idx = base_group + g_off;
                let rope_pos = if start_pos == 0 {
                    g_idx * ratio
                } else {
                    (start_pos + 1).saturating_sub(ratio)
                };
                let mut k =
                    rms_norm_bf16(&linear_vec(lat, wk, true)?, k_norm, self.cfg.rms_norm_eps);
                apply_rotary_emb_tail(&mut k, rope_pos, inv_freqs, false);
                fp4_act_quant_ue8m0_inplace(&mut k);
                if g_idx < k_cache.len() {
                    k_cache[g_idx] = k;
                } else {
                    k_cache.push(k);
                }
            }
        }

        let k_slice = session
            .index_k
            .get(&kv_src)
            .map(|v| &v[..compress_len.min(v.len())])
            .unwrap_or(&[]);
        let avail_k = k_slice.len();
        if avail_k == 0 {
            return Ok(vec![Vec::new(); seqlen]);
        }

        let w_scale = (ihd as f32).sqrt().recip() * (n_ih as f32).sqrt().recip();
        let is_cand_src = self.cfg.candidate_source_layer == Some(layer_id);
        let uses_cands = self
            .cfg
            .candidate_source_layer
            .is_some_and(|src| src < layer_id);
        let topk = self.cfg.index_topk.min(avail_k);

        let mut all_idxs = Vec::with_capacity(seqlen);
        let mut new_cands = if is_cand_src {
            Vec::with_capacity(seqlen)
        } else {
            Vec::new()
        };

        for t in 0..seqlen {
            let pos = start_pos + t;
            let mut q = linear_vec(&qrs[t], &iw.wq_b, true)?;
            for h in 0..n_ih {
                apply_rotary_emb_tail(&mut q[h * ihd..(h + 1) * ihd], pos, inv_freqs, false);
            }
            fp4_act_quant_ue8m0_inplace(&mut q);
            let mut w_proj = linear_vec(&xs[t], &iw.weights_proj, true)?;
            for w in &mut w_proj {
                *w *= w_scale;
            }

            let q_comp_len = (pos + 1) / ratio;
            let mut scores = vec![f32::NEG_INFINITY; avail_k];
            for (j, k_vec) in k_slice.iter().enumerate() {
                if j >= q_comp_len {
                    break;
                }
                let mut sum = 0.0_f32;
                for h in 0..n_ih {
                    let q_h = &q[h * ihd..(h + 1) * ihd];
                    let mut dot = 0.0_f32;
                    for d in 0..ihd {
                        dot += q_h[d] * k_vec[d];
                    }
                    sum += dot.max(0.0) * w_proj[h];
                }
                scores[j] = sum;
            }

            if is_cand_src {
                let mask = select_candidate_blocks(
                    &scores,
                    q_comp_len,
                    self.cfg.candidate_topk_blocks,
                    self.cfg.candidate_block_size,
                );
                new_cands.push(mask);
            } else if uses_cands && let Some(mask) = shared.candidates.get(t) {
                for (j, s) in scores.iter_mut().enumerate() {
                    if !mask.get(j).copied().unwrap_or(false) {
                        *s = f32::NEG_INFINITY;
                    }
                }
            }

            let mut order: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut picked: Vec<usize> = order.iter().take(topk).map(|&(idx, _)| idx).collect();
            picked.sort_unstable();
            let mapped: Vec<i32> = picked
                .into_iter()
                .map(|idx| {
                    if idx < q_comp_len {
                        (idx as i32) + offset
                    } else {
                        -1
                    }
                })
                .collect();
            all_idxs.push(mapped);
        }

        if is_cand_src {
            shared.candidates = new_cands;
        }
        Ok(all_idxs)
    }

    fn forward_moe_token(
        &self,
        layer_id: usize,
        x: &[f32],
        is_image: bool,
        lw: &Ds41LayerFixedWeights,
    ) -> CoreResult<Vec<f32>> {
        let dim = self.cfg.hidden_size;
        // 1. Gate scores (`model.py` lines 813-829).
        let raw_scores = linear_vec(x, &lw.gate_weight, false)?;
        let inv_temp = 1.0 / self.cfg.gate_temp.max(1e-6);
        let mut scores = Vec::with_capacity(raw_scores.len());
        for &r in &raw_scores {
            let v = f64::from(r * inv_temp);
            let s = match self.cfg.scoring_func.as_str() {
                "sigmoid" => 1.0 / (1.0 + (-v).exp()),
                _ => {
                    // `sqrt(softplus(v))`
                    let sp = if v > 20.0 {
                        v
                    } else if v < -20.0 {
                        v.exp()
                    } else {
                        (1.0 + v.exp()).ln()
                    };
                    sp.sqrt()
                }
            };
            scores.push(s as f32);
        }
        if self.cfg.scoring_func == "softmax" {
            let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0_f64;
            for s in &mut scores {
                let e = (f64::from(*s - m)).exp();
                sum += e;
                *s = e as f32;
            }
            for s in &mut scores {
                *s = (f64::from(*s) / sum) as f32;
            }
        }

        let bias = if is_image {
            lw.gate_bias_vl.as_deref().unwrap_or(&lw.gate_bias)
        } else {
            &lw.gate_bias
        };
        let mut biased: Vec<(usize, f32)> = scores
            .iter()
            .enumerate()
            .map(|(i, &s)| (i, s + bias.get(i).copied().unwrap_or(0.0)))
            .collect();
        biased.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let k = self.cfg.num_experts_per_tok.min(biased.len());
        let mut indices = Vec::with_capacity(k);
        let mut weights = Vec::with_capacity(k);
        let mut w_sum = 0.0_f64;
        for &(eid, _) in biased.iter().take(k) {
            indices.push(eid);
            let w = scores[eid];
            weights.push(w);
            w_sum += f64::from(w);
        }
        if self.cfg.norm_topk_prob && k > 1 {
            let denom = w_sum + 1e-20;
            for w in &mut weights {
                *w = (f64::from(*w) / denom) as f32;
            }
        }
        for w in &mut weights {
            *w *= self.cfg.routed_scaling_factor;
        }

        // 2. Execute top-k routed experts with `BeforeDownCast` route weighting + `swiglu_limit`.
        let mut y = vec![0.0_f32; dim];
        for (&eid, &rw) in indices.iter().zip(weights.iter()) {
            let exp = self.weights.load_routed_expert(layer_id, eid)?;
            let out = self.run_expert_swiglu(x, &exp.w1, &exp.w2, &exp.w3, Some(rw))?;
            for d in 0..dim {
                y[d] += out[d];
            }
        }

        // 3. Shared expert (`FP8 32x32`, no route weight).
        let shared_out =
            self.run_expert_swiglu(x, &lw.shared_w1, &lw.shared_w2, &lw.shared_w3, None)?;
        for d in 0..dim {
            y[d] = bf16_round(y[d] + shared_out[d]);
        }
        Ok(y)
    }

    fn run_expert_swiglu(
        &self,
        x: &[f32],
        w1: &Ds41LinearWeight,
        w2: &Ds41LinearWeight,
        w3: &Ds41LinearWeight,
        route_weight: Option<f32>,
    ) -> CoreResult<Vec<f32>> {
        let mut gate = linear_vec(x, w1, true)?;
        let mut up = linear_vec(x, w3, true)?;
        let limit = self.cfg.swiglu_limit;
        let rw = route_weight.unwrap_or(1.0);
        let mut act = Vec::with_capacity(gate.len());
        for (g, u) in gate.iter_mut().zip(up.iter_mut()) {
            if limit > 0.0 {
                *u = u.clamp(-limit, limit);
                *g = g.min(limit);
            }
            let gf = f64::from(*g);
            let silu = gf / (1.0 + (-gf).exp());
            let val = (silu * f64::from(*u) * f64::from(rw)) as f32;
            act.push(bf16_round(val));
        }
        linear_vec(&act, w2, true)
    }

    /// Runs prompt prefill followed by `max_new_tokens` autoregressive decode steps.
    pub fn generate_tokens(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
    ) -> CoreResult<Ds41GenerateOutput> {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(CoreError::Config(
                "temperature must be a finite value >= 0.0",
            ));
        }
        let max_new = max_new_tokens.max(1);
        let t_start = Instant::now();
        let prompt_tokens = self.tokenizer.encode_user_prompt(prompt)?;
        let mut session = self.new_session();

        let mut logits = self.forward_logits(&prompt_tokens, 0, &mut session)?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut generated = Vec::with_capacity(max_new);
        let mut cur_pos = prompt_tokens.len();
        let mut finish_reason = "length";

        let mut next_tok = sample_logits_deterministic(&logits, temperature, cur_pos as u64);
        generated.push(next_tok);
        if next_tok == self.cfg.eos_token_id {
            finish_reason = "stop";
        } else {
            for step in 1..max_new {
                logits = self.forward_logits(&[next_tok], cur_pos, &mut session)?;
                cur_pos += 1;
                next_tok =
                    sample_logits_deterministic(&logits, temperature, (cur_pos + step) as u64);
                generated.push(next_tok);
                if next_tok == self.cfg.eos_token_id {
                    finish_reason = "stop";
                    break;
                }
            }
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let itl_ms = if generated.len() > 1 {
            decode_ms / ((generated.len() - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = (generated.len() as f64) / (total_ms / 1000.0).max(1e-6);
        let (wb, er) = self.weights.stats();
        let text = self.tokenizer.decode_tokens(&generated);

        Ok(Ds41GenerateOutput {
            prompt_tokens,
            generated_tokens: generated,
            last_logits: logits,
            text,
            finish_reason,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: wb,
            verified_engram_rows_read: er,
            backend_label: self.backend_label(),
        })
    }
}

fn sample_logits_deterministic(logits: &[f32], temperature: f32, seed: u64) -> u32 {
    if temperature <= 0.0 || logits.is_empty() {
        let mut best_idx = 0_usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }
    let inv_t = 1.0 / temperature.max(1e-5);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut best_idx = 0_usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut rng = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    for (i, &v) in logits.iter().enumerate() {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = (((rng >> 11) as f64) + 0.5) / ((1_u64 << 53) as f64);
        let gumbel = -(-u.ln()).ln();
        let score = f64::from((v - max_l) * inv_t) + gumbel;
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx as u32
}
