//! Exact mathematical building blocks for `qwen4exp` models:
//! - 4-Stream Hyper-Connections (`build_hc_mix`, `build_hc_combine`)
//! - Layer-1 Per-Layer Embedding (PLE) N-gram hashing and dilated causal convolution
//! - Depthwise causal 1D convolution with rolling state
//! - Exact Gated DeltaNet recurrent step with modulo K/V head mapping and post-norm sigmoid gate
//! - Softmax-before-TopK sparse MoE expert routing

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader};

use crate::qwen4_gguf::{
    QuantizedGgmlMatrix, dot_f32, matvec_quantized, read_optional_1d_f32, rms_norm_f32,
    sigmoid_f32, silu_f32,
};

/// 4-stream Hyper-Connection mixer and scatter weights for an attention, FFN, or output head block.
#[derive(Clone, Debug)]
pub(crate) struct HcModuleWeights {
    /// Flattened grouped RMSNorm weights of length `hc * n_embd` (stream-major).
    pub norm: Vec<f32>,
    /// Merged `[down | inject]` projection (`[hc_dim, n_lo + hc]`), when present.
    pub down_inject: Option<QuantizedGgmlMatrix>,
    /// Standalone `down` projection (`[hc_dim, n_lo]`), used when not merged or for output head.
    pub down: Option<QuantizedGgmlMatrix>,
    /// Standalone `inject` projection (`[hc_dim, hc]`), used when not merged.
    pub inject: Option<QuantizedGgmlMatrix>,
    /// Up-projection (`[n_lo, hc_dim]`) producing per-stream sigmoid gates.
    pub up: QuantizedGgmlMatrix,
}

impl HcModuleWeights {
    /// Loads a layer Hyper-Connection module (`kind` is `"hc_attn"` or `"hc_ffn"`),
    /// returning `Ok(None)` when the GGUF omits Hyper-Connection tensors.
    pub(crate) fn try_from_reader_layer(
        reader: &ShardedGgufReader,
        prefix: &str,
        kind: &str,
    ) -> CoreResult<Option<Self>> {
        let norm_name = format!("{prefix}.{kind}_norm.weight");
        let Some(norm) = read_optional_1d_f32(reader, &norm_name)? else {
            return Ok(None);
        };
        let up = QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.{kind}_up.weight"))?;
        let down_inject = QuantizedGgmlMatrix::try_from_reader(
            reader,
            &format!("{prefix}.{kind}_down_inject.weight"),
        )?;
        let (down, inject) = if down_inject.is_some() {
            (None, None)
        } else {
            let d = QuantizedGgmlMatrix::try_from_reader(
                reader,
                &format!("{prefix}.{kind}_down.weight"),
            )?;
            let inj = QuantizedGgmlMatrix::try_from_reader(
                reader,
                &format!("{prefix}.{kind}_inject.weight"),
            )?;
            (d, inj)
        };
        if down_inject.is_none() && down.is_none() {
            return Err(CoreError::ArtifactCorrupted(
                "Hyper-Connection module missing both down_inject and down projection",
            ));
        }
        Ok(Some(Self {
            norm,
            down_inject,
            down,
            inject,
            up,
        }))
    }

    /// Loads the final output-head Hyper-Connection module (`output_hc_norm`, `output_hc_down`,
    /// `output_hc_up`), returning `Ok(None)` when absent.
    pub(crate) fn try_from_reader_head(reader: &ShardedGgufReader) -> CoreResult<Option<Self>> {
        let Some(norm) = read_optional_1d_f32(reader, "output_hc_norm.weight")? else {
            return Ok(None);
        };
        let down = QuantizedGgmlMatrix::from_reader(reader, "output_hc_down.weight")?;
        let up = QuantizedGgmlMatrix::from_reader(reader, "output_hc_up.weight")?;
        Ok(Some(Self {
            norm,
            down_inject: None,
            down: Some(down),
            inject: None,
            up,
        }))
    }

    /// Returns total resident byte size of this Hyper-Connection module.
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> usize {
        let mat_opt = |m: Option<&QuantizedGgmlMatrix>| m.map_or(0, |w| w.raw_bytes.len());
        self.norm
            .len()
            .saturating_mul(4)
            .saturating_add(mat_opt(self.down_inject.as_ref()))
            .saturating_add(mat_opt(self.down.as_ref()))
            .saturating_add(mat_opt(self.inject.as_ref()))
            .saturating_add(self.up.raw_bytes.len())
    }
}

/// Executes exact `qwen4exp` Hyper-Connection stream mixing (`build_hc_mix`):
/// 1. Grouped RMSNorm per stream `s in 0..hc` scaled by `w_norm[s*n_embd..(s+1)*n_embd]`.
/// 2. Flatten `xn` to `[hc * n_embd]`, project through `down_inject` (or `down`) scaled by `1/hc`.
/// 3. Apply `silu` to `lo`, project through `up` to obtain per-element `gate` (`[hc * n_embd]`).
/// 4. Collapse streams: `mixed[d] = (1/hc) * sum_s xn[s, d] * sigmoid(gate[s, d])`.
pub(crate) fn build_hc_mix(
    res_hc: &[Vec<f32>],
    hc_mod: &HcModuleWeights,
    rms_eps: f32,
) -> CoreResult<(Vec<f32>, Option<Vec<f32>>)> {
    let hc = res_hc.len();
    if hc == 0 {
        return Err(CoreError::InvalidLayout(
            "build_hc_mix requires at least one Hyper-Connection stream",
        ));
    }
    let n_embd = res_hc[0].len();
    let hc_dim = hc * n_embd;
    if hc_mod.norm.len() != hc_dim {
        return Err(CoreError::InvalidLayout(
            "build_hc_mix norm length mismatch with hc * n_embd",
        ));
    }

    let mut xn = Vec::with_capacity(hc_dim);
    for (s, stream) in res_hc.iter().enumerate() {
        let w_slice = &hc_mod.norm[s * n_embd..(s + 1) * n_embd];
        let normed = rms_norm_f32(stream, w_slice, rms_eps);
        xn.extend_from_slice(&normed);
    }

    let inv_hc = 1.0_f32 / (hc as f32);
    let (mut lo, inject) = if let Some(w_di) = &hc_mod.down_inject {
        if w_di.out_dim <= hc {
            return Err(CoreError::InvalidLayout(
                "build_hc_mix down_inject out_dim must exceed stream count",
            ));
        }
        let mut lo_inject = matvec_quantized(w_di, &xn)?;
        for v in &mut lo_inject {
            *v *= inv_hc;
        }
        let n_lo = w_di.out_dim - hc;
        let inj = lo_inject[n_lo..].to_vec();
        lo_inject.truncate(n_lo);
        (lo_inject, Some(inj))
    } else if let Some(w_down) = &hc_mod.down {
        let mut lo_vec = matvec_quantized(w_down, &xn)?;
        for v in &mut lo_vec {
            *v *= inv_hc;
        }
        let inj = match &hc_mod.inject {
            Some(w_inj) => {
                let mut inj_vec = matvec_quantized(w_inj, &xn)?;
                for v in &mut inj_vec {
                    *v *= inv_hc;
                }
                Some(inj_vec)
            }
            None => None,
        };
        (lo_vec, inj)
    } else {
        return Err(CoreError::InvalidLayout(
            "build_hc_mix missing down_inject and down projections",
        ));
    };

    for v in &mut lo {
        *v = silu_f32(*v);
    }

    let gate = matvec_quantized(&hc_mod.up, &lo)?;
    if gate.len() != hc_dim {
        return Err(CoreError::InvalidLayout(
            "build_hc_mix up projection output mismatch with hc * n_embd",
        ));
    }

    let mut mixed = vec![0.0_f32; n_embd];
    for s in 0..hc {
        let base = s * n_embd;
        for d in 0..n_embd {
            let g = sigmoid_f32(gate[base + d]);
            mixed[d] = xn[base + d].mul_add(g, mixed[d]);
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }

    Ok((mixed, inject))
}

/// Executes exact `qwen4exp` Hyper-Connection stream scatter (`build_hc_combine`):
/// `res_hc[s][d] += 2.0 * sigmoid(inject[s]) * block_out[d]`.
pub(crate) fn build_hc_combine(res_hc: &mut [Vec<f32>], block_out: &[f32], inject: &[f32]) {
    for (s, stream) in res_hc.iter_mut().enumerate() {
        let w = 2.0_f32 * sigmoid_f32(inject.get(s).copied().unwrap_or(0.0));
        for (dst, &b) in stream.iter_mut().zip(block_out.iter()) {
            *dst = w.mul_add(b, *dst);
        }
    }
}

/// Rolling state for a depthwise causal 1D convolution with configurable dilation.
///
/// Stores `hist_steps = (kernel_size - 1) * dilation` previous input frames in time-major order
/// (`history[step * channels + c]`, where `step = 0` is oldest and `step = hist_steps - 1` is `t - 1`).
#[derive(Clone, Debug)]
pub(crate) struct CausalConv1dState {
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    hist_steps: usize,
    history: Vec<f32>,
}

impl CausalConv1dState {
    /// Creates a zero-initialized causal conv1d rolling history buffer.
    #[must_use]
    pub(crate) fn new(channels: usize, kernel_size: usize, dilation: usize) -> Self {
        let k = kernel_size.max(1);
        let d = dilation.max(1);
        let hist_steps = (k - 1) * d;
        Self {
            channels,
            kernel_size: k,
            dilation: d,
            hist_steps,
            history: vec![0.0_f32; hist_steps * channels],
        }
    }

    /// Runs one causal depthwise conv1d step over `[history, input]`, shifts `input` into the
    /// rolling history buffer, and returns `silu(conv_out)`.
    ///
    /// Weight layout follows GGML `[kernel_size, channels]`: channel `c` has `kernel_size`
    /// contiguous taps at `weight[c * kernel_size .. (c + 1) * kernel_size]`, where tap `k`
    /// multiplies input at `t - (kernel_size - 1 - k) * dilation`.
    pub(crate) fn step_and_silu(&mut self, input: &[f32], weight: &[f32]) -> CoreResult<Vec<f32>> {
        if input.len() != self.channels {
            return Err(CoreError::InvalidLayout(
                "CausalConv1dState input length mismatch with channel count",
            ));
        }
        if weight.len() != self.channels * self.kernel_size {
            return Err(CoreError::InvalidLayout(
                "CausalConv1dState weight length mismatch with kernel_size * channels",
            ));
        }

        let k_max = self.kernel_size - 1;
        let mut out = vec![0.0_f32; self.channels];

        for c in 0..self.channels {
            let w_base = c * self.kernel_size;
            let mut acc = 0.0_f32;
            for k in 0..k_max {
                let lag = (k_max - k) * self.dilation;
                let hist_idx = self.hist_steps - lag;
                let x_val = self.history[hist_idx * self.channels + c];
                acc = weight[w_base + k].mul_add(x_val, acc);
            }
            acc = weight[w_base + k_max].mul_add(input[c], acc);
            out[c] = silu_f32(acc);
        }

        if self.hist_steps > 0 {
            if self.hist_steps > 1 {
                self.history.copy_within(self.channels.., 0);
            }
            let last_off = (self.hist_steps - 1) * self.channels;
            self.history[last_off..last_off + self.channels].copy_from_slice(input);
        }

        Ok(out)
    }
}

/// Parsed GGUF metadata for `qwen4exp` Per-Layer Embedding (PLE) N-gram hashing.
#[derive(Clone, Debug)]
pub(crate) struct PleConfig {
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    #[allow(dead_code)]
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: i64,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Extracts PLE N-gram configuration from GGUF metadata. Returns `None` when
    /// `qwen4exp.ple.layers` is absent or empty.
    #[must_use]
    pub(crate) fn from_metadata(
        metadata: &BTreeMap<String, GgufValue>,
        fallback_head_dim: usize,
    ) -> Option<Self> {
        let layers_u64 = metadata_u64_array(metadata, "qwen4exp.ple.layers")?;
        if layers_u64.is_empty() {
            return None;
        }
        let layers: Vec<usize> = layers_u64
            .into_iter()
            .filter_map(|v| usize::try_from(v).ok())
            .collect();
        if layers.is_empty() {
            return None;
        }

        let ngram_size = metadata_usize(metadata, "qwen4exp.ple.ngram_size")?;
        let heads_per_ngram = metadata_usize(metadata, "qwen4exp.ple.heads_per_ngram")?;
        let conv_kernel = metadata_usize(metadata, "qwen4exp.ple.conv_kernel")?;
        let eos_token_id = metadata_i64(metadata, "qwen4exp.ple.eos_token_id")?;
        if ngram_size < 2 || heads_per_ngram == 0 || conv_kernel == 0 {
            return None;
        }
        let n_heads = (ngram_size - 1).checked_mul(heads_per_ngram)?;
        let head_dim = metadata_usize(metadata, "qwen4exp.embedding_length_per_layer_input")
            .filter(|&v| v > 0)
            .unwrap_or(fallback_head_dim);

        let layer_multipliers = metadata_u64_array(metadata, "qwen4exp.ple.layer_multipliers")?;
        let head_offsets = metadata_u64_array(metadata, "qwen4exp.ple.head_offsets")?;
        let head_vocab_sizes = metadata_u64_array(metadata, "qwen4exp.ple.head_vocab_sizes")?;
        if layer_multipliers.len() < ngram_size
            || head_offsets.len() < n_heads
            || head_vocab_sizes.len() < n_heads
        {
            return None;
        }
        if head_vocab_sizes.iter().take(n_heads).any(|&v| v == 0) {
            return None;
        }

        Some(Self {
            layers,
            ngram_size,
            heads_per_ngram,
            n_heads,
            head_dim,
            conv_kernel,
            eos_token_id,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }

    /// Returns `true` if `layer_idx` executes a PLE block.
    #[must_use]
    pub(crate) fn is_ple_layer(&self, layer_idx: usize) -> bool {
        self.layers.contains(&layer_idx)
    }
}

/// Computes the `n_heads` row indices into `per_layer_token_embd.weight` for `cur_tok`
/// given the preceding tokens in `prev_tokens` (oldest-first).
///
/// An EOS token (or missing predecessor before sequence start) cuts all earlier positions
/// in the n-gram window to `eos_token_id`, while `cur_tok` itself is never cut.
#[must_use]
pub(crate) fn compute_ple_ngram_rows(
    cfg: &PleConfig,
    cur_tok: u32,
    prev_tokens: &[u32],
) -> Vec<u32> {
    let mut ctx = vec![0_i64; cfg.ngram_size];
    ctx[0] = i64::from(cur_tok);
    let mut cut = false;
    for s in 1..cfg.ngram_size {
        let t = if cut || prev_tokens.len() < s {
            -1_i64
        } else {
            i64::from(prev_tokens[prev_tokens.len() - s])
        };
        cut = cut || t < 0 || t == cfg.eos_token_id;
        ctx[s] = if cut { cfg.eos_token_id } else { t };
    }

    let mut rows = Vec::with_capacity(cfg.n_heads);
    for n in 2..=cfg.ngram_size {
        let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.layer_multipliers[0]);
        for (&ctx_val, &mult) in ctx.iter().zip(cfg.layer_multipliers.iter()).take(n).skip(1) {
            mixed ^= (ctx_val as u64).wrapping_mul(mult);
        }
        let base = (n - 2) * cfg.heads_per_ngram;
        for g in 0..cfg.heads_per_ngram {
            let h_i = base + g;
            let row = (mixed % cfg.head_vocab_sizes[h_i]) + cfg.head_offsets[h_i];
            rows.push(row as u32);
        }
    }
    rows
}

/// Weights for a Layer-1 (or configured) Per-Layer Embedding (PLE) block.
#[derive(Clone, Debug)]
pub(crate) struct PleLayerWeights {
    pub key: QuantizedGgmlMatrix,
    pub value: QuantizedGgmlMatrix,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>,
    pub conv_kernel: usize,
    pub ngram_size: usize,
}

impl PleLayerWeights {
    /// Loads all PLE projection, norm, and conv1d weights for `layer_idx`, returning `Ok(None)`
    /// if `blk.{layer_idx}.ple_key.weight` is absent.
    pub(crate) fn try_from_reader(
        reader: &ShardedGgufReader,
        layer_idx: usize,
        conv_kernel: usize,
        ngram_size: usize,
    ) -> CoreResult<Option<Self>> {
        let prefix = format!("blk.{layer_idx}");
        let Some(key) =
            QuantizedGgmlMatrix::try_from_reader(reader, &format!("{prefix}.ple_key.weight"))?
        else {
            return Ok(None);
        };
        let value =
            QuantizedGgmlMatrix::from_reader(reader, &format!("{prefix}.ple_value.weight"))?;
        let norm_key = read_optional_1d_f32(reader, &format!("{prefix}.ple_norm_key.weight"))?
            .ok_or(CoreError::ArtifactCorrupted(
                "PLE layer missing ple_norm_key.weight",
            ))?;
        let norm_query = read_optional_1d_f32(reader, &format!("{prefix}.ple_norm_query.weight"))?
            .ok_or(CoreError::ArtifactCorrupted(
                "PLE layer missing ple_norm_query.weight",
            ))?;
        let norm_conv = read_optional_1d_f32(reader, &format!("{prefix}.ple_norm_conv.weight"))?
            .ok_or(CoreError::ArtifactCorrupted(
                "PLE layer missing ple_norm_conv.weight",
            ))?;
        let conv1d = read_optional_1d_f32(reader, &format!("{prefix}.ple_conv1d.weight"))?.ok_or(
            CoreError::ArtifactCorrupted("PLE layer missing ple_conv1d.weight"),
        )?;

        Ok(Some(Self {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            conv_kernel,
            ngram_size,
        }))
    }

    /// Returns total resident byte size of this PLE layer module.
    #[must_use]
    pub(crate) fn resident_bytes(&self) -> usize {
        self.key
            .raw_bytes
            .len()
            .saturating_add(self.value.raw_bytes.len())
            .saturating_add(self.norm_key.len().saturating_mul(4))
            .saturating_add(self.norm_query.len().saturating_mul(4))
            .saturating_add(self.norm_conv.len().saturating_mul(4))
            .saturating_add(self.conv1d.len().saturating_mul(4))
    }
}

/// Snapshotable runtime state for a PLE block (rolling token window + dilated causal conv1d).
#[derive(Clone, Debug)]
pub(crate) struct PleState {
    pub prev_tokens: Vec<u32>,
    pub conv: CausalConv1dState,
}

impl PleState {
    /// Initializes an empty PLE state for `hc_dim` channels, `conv_kernel`, and `ngram_size`.
    #[must_use]
    pub(crate) fn new(hc_dim: usize, conv_kernel: usize, ngram_size: usize) -> Self {
        Self {
            prev_tokens: Vec::with_capacity(ngram_size),
            conv: CausalConv1dState::new(hc_dim, conv_kernel, ngram_size),
        }
    }

    /// Appends `tok` to the rolling predecessor window, retaining at most `max_prev` entries.
    pub(crate) fn record_token(&mut self, tok: u32, max_prev: usize) {
        if max_prev == 0 {
            self.prev_tokens.clear();
            return;
        }
        if self.prev_tokens.len() >= max_prev {
            let excess = self.prev_tokens.len() + 1 - max_prev;
            self.prev_tokens.drain(0..excess);
        }
        self.prev_tokens.push(tok);
    }
}

/// Executes exact `qwen4exp` Per-Layer Embedding (`build_ple`) and updates `res_hc` in place:
/// `res_hc += gated + silu(dilated_conv1d(grouped_norm(gated)))`.
pub(crate) fn build_ple(
    res_hc: &mut [Vec<f32>],
    emb: &[f32],
    ple: &PleLayerWeights,
    ple_state: &mut PleState,
    rms_eps: f32,
) -> CoreResult<()> {
    let hc = res_hc.len();
    if hc == 0 {
        return Err(CoreError::InvalidLayout(
            "build_ple requires at least one Hyper-Connection stream",
        ));
    }
    let n_embd = res_hc[0].len();
    let hc_dim = hc * n_embd;

    let key_raw = matvec_quantized(&ple.key, emb)?;
    let value = matvec_quantized(&ple.value, emb)?;
    if key_raw.len() != hc_dim || value.len() != n_embd {
        return Err(CoreError::InvalidLayout(
            "build_ple key/value projection dimension mismatch",
        ));
    }

    let inv_sqrt_embd = 1.0_f32 / (n_embd as f32).sqrt();
    let mut gated = vec![0.0_f32; hc_dim];
    let mut normalized = Vec::with_capacity(hc_dim);

    for (c, stream_c) in res_hc.iter().enumerate().take(hc) {
        let base = c * n_embd;
        let key_c = rms_norm_f32(
            &key_raw[base..base + n_embd],
            &ple.norm_key[base..base + n_embd],
            rms_eps,
        );
        let query_c = rms_norm_f32(stream_c, &ple.norm_query[base..base + n_embd], rms_eps);
        let s = dot_f32(&key_c, &query_c) * inv_sqrt_embd;
        let sgn = if s > 0.0 {
            1.0_f32
        } else if s < 0.0 {
            -1.0_f32
        } else {
            0.0_f32
        };
        let mag = s.abs().max(1e-6_f32).sqrt();
        let gate = sigmoid_f32(sgn * mag);

        for d in 0..n_embd {
            gated[base + d] = value[d] * gate;
        }
        let norm_c = rms_norm_f32(
            &gated[base..base + n_embd],
            &ple.norm_conv[base..base + n_embd],
            rms_eps,
        );
        normalized.extend_from_slice(&norm_c);
    }

    let conv_out = ple_state.conv.step_and_silu(&normalized, &ple.conv1d)?;

    for (c, stream) in res_hc.iter_mut().enumerate() {
        let base = c * n_embd;
        for (d, dst) in stream.iter_mut().enumerate() {
            *dst += gated[base + d] + conv_out[base + d];
        }
    }
    Ok(())
}

/// Executes the exact `qwen4exp` Gated DeltaNet recurrent update and post-norm sigmoid gate:
/// - Scales L2-normalized `q` by `1 / sqrt(k_dim)`.
/// - Maps V-head `vh` to K/Q-head `kh = vh % num_k_heads` (modulo mapping).
/// - Updates state `S[vh]` (`[k_dim, v_dim]`):
///   `S *= decay`; `pred = S^T k`; `delta = beta * (v - pred)`; `S += k * delta^T`; `out = S^T q_scaled`.
/// - Applies `rms_norm(out[vh], ssm_norm, rms_eps) * sigmoid(z[vh])` per V-head.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_deltanet_recurrence(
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
) -> Vec<f32> {
    let q_scale = 1.0_f32 / (k_dim.max(1) as f32).sqrt();
    let mut y = vec![0.0_f32; num_v_heads * v_dim];

    for vh in 0..num_v_heads {
        let kh = vh % num_k_heads.max(1);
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
            let g = sigmoid_f32(z.get(v_base + j).copied().unwrap_or(0.0));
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

/// Computes Softmax over all router logits first, selects the `top_k` largest probabilities
/// (breaking ties by ascending expert ID), and renormalizes the selected weights to sum to `1.0`.
#[must_use]
pub(crate) fn select_top_k_softmax_first(logits: &[f32], top_k: usize) -> (Vec<u32>, Vec<f32>) {
    select_top_k_softmax_first_masked(logits, top_k, None)
}

/// Computes Softmax-before-TopK routing with optional pre-selection logical expert masking (`A1.10`).
///
/// Eliminated experts (not present in `allowed_source_ids`) are masked to `-inf` BEFORE softmax,
/// top-k selection (breaking ties by ascending original source ID), and renormalization so that
/// logical masked routing matches a physically rewritten GGUF subset bit-for-bit.
#[must_use]
pub(crate) fn select_top_k_softmax_first_masked(
    logits: &[f32],
    top_k: usize,
    allowed_source_ids: Option<&[usize]>,
) -> (Vec<u32>, Vec<f32>) {
    if logits.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let candidates: Vec<(usize, f32)> = match allowed_source_ids {
        Some(allowed) => allowed
            .iter()
            .copied()
            .filter_map(|id| logits.get(id).copied().map(|v| (id, v)))
            .collect(),
        None => logits.iter().copied().enumerate().collect(),
    };
    if candidates.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let k = top_k.min(candidates.len()).max(1);
    let max_val = candidates
        .iter()
        .map(|&(_, v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = candidates
        .into_iter()
        .map(|(idx, v)| (idx, (v - max_val).exp()))
        .collect();
    let total_exp: f32 = probs.iter().map(|&(_, p)| p).sum();
    if total_exp > 0.0 {
        let inv_total = 1.0_f32 / total_exp;
        for &mut (_, ref mut p) in &mut probs {
            *p *= inv_total;
        }
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    probs.truncate(k);

    let top_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
    let inv_top = if top_sum > 0.0 {
        1.0_f32 / top_sum
    } else {
        1.0_f32 / (k as f32)
    };
    let ids: Vec<u32> = probs.iter().map(|&(idx, _)| idx as u32).collect();
    let weights: Vec<f32> = probs.iter().map(|&(_, p)| p * inv_top).collect();
    (ids, weights)
}

/// Applies interleaved Partial-RoPE over the first `rotary_dim` channels of each head.
pub(crate) fn apply_partial_rope(
    x: &[f32],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
) -> CoreResult<Vec<f32>> {
    let partial_factor = (rotary_dim as f32) / (head_dim.max(1) as f32);
    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    {
        if let Ok(out) = tensvode_metal_core::gpu_partial_rope_f32(
            x,
            &[pos as u32],
            num_heads,
            head_dim,
            rope_theta,
            partial_factor,
            true,
        ) {
            return Ok(out);
        }
    }
    let _ = partial_factor;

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
            let x0 = x[base + 2 * d];
            let x1 = x[base + 2 * d + 1];
            out[base + 2 * d] = x0 * cs - x1 * sn;
            out[base + 2 * d + 1] = x1 * cs + x0 * sn;
        }
    }
    Ok(out)
}

/// Applies per-head RMSNorm in place over `[num_heads, head_dim]`.
pub(crate) fn apply_per_head_rmsnorm(
    buf: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) {
    if weight.len() != head_dim {
        return;
    }
    for h in 0..num_heads {
        let base = h * head_dim;
        if base + head_dim <= buf.len() {
            let normed = rms_norm_f32(&buf[base..base + head_dim], weight, eps);
            buf[base..base + head_dim].copy_from_slice(&normed);
        }
    }
}

/// L2-normalizes `v` in place with additive epsilon under the square root.
pub(crate) fn l2_normalize_in_place(v: &mut [f32], eps: f32) {
    let norm = (v.iter().map(|&x| x * x).sum::<f32>() + eps).sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Legacy per-layer embedding injection fallback for synthetic GGUFs without `qwen4exp.ple.layers`.
pub(crate) fn inject_ple_for_layer(
    streams: &mut [Vec<f32>],
    ple_row: &[f32],
    layer_idx: usize,
    main_layers: usize,
) {
    if streams.is_empty() || main_layers == 0 || ple_row.is_empty() {
        return;
    }
    let chunk_len = ple_row.len() / main_layers;
    if chunk_len == 0 {
        return;
    }
    let start = layer_idx * chunk_len;
    let slice = &ple_row[start..start + chunk_len];
    let scale = 1.0_f32 / (chunk_len as f32).sqrt();
    for stream in streams.iter_mut() {
        for (d, s_val) in stream.iter_mut().enumerate() {
            *s_val += scale * slice[d % chunk_len];
        }
    }
}

/// Legacy linear Hyper-Connection stream mix fallback for synthetic GGUFs without `hc_*_norm`.
pub(crate) fn mix_hc_streams(streams: &[Vec<f32>], weights: Option<&[f32]>) -> Vec<f32> {
    let dim = streams.first().map_or(0, Vec::len);
    let mut out = vec![0.0_f32; dim];
    if streams.is_empty() {
        return out;
    }
    let uniform = 1.0_f32 / (streams.len() as f32);
    for (s_idx, stream) in streams.iter().enumerate() {
        let w = weights
            .and_then(|ws| ws.get(s_idx).copied())
            .unwrap_or(uniform);
        for (o, &v) in out.iter_mut().zip(stream.iter()) {
            *o = w.mul_add(v, *o);
        }
    }
    out
}

/// Legacy linear Hyper-Connection stream scatter fallback for synthetic GGUFs without `hc_*_norm`.
pub(crate) fn scatter_hc_streams(streams: &mut [Vec<f32>], delta: &[f32], weights: Option<&[f32]>) {
    for (s_idx, stream) in streams.iter_mut().enumerate() {
        let w = weights.and_then(|ws| ws.get(s_idx).copied()).unwrap_or(1.0);
        for (dst, &d) in stream.iter_mut().zip(delta.iter()) {
            *dst = w.mul_add(d, *dst);
        }
    }
}

fn metadata_usize(metadata: &BTreeMap<String, GgufValue>, key: &str) -> Option<usize> {
    match metadata.get(key)? {
        GgufValue::U8(v) => Some(usize::from(*v)),
        GgufValue::U16(v) => Some(usize::from(*v)),
        GgufValue::U32(v) => Some(*v as usize),
        GgufValue::I32(v) if *v >= 0 => Some(*v as usize),
        GgufValue::U64(v) => usize::try_from(*v).ok(),
        GgufValue::I64(v) if *v >= 0 => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn metadata_i64(metadata: &BTreeMap<String, GgufValue>, key: &str) -> Option<i64> {
    match metadata.get(key)? {
        GgufValue::U8(v) => Some(i64::from(*v)),
        GgufValue::I8(v) => Some(i64::from(*v)),
        GgufValue::U16(v) => Some(i64::from(*v)),
        GgufValue::I16(v) => Some(i64::from(*v)),
        GgufValue::U32(v) => Some(i64::from(*v)),
        GgufValue::I32(v) => Some(i64::from(*v)),
        GgufValue::U64(v) => i64::try_from(*v).ok(),
        GgufValue::I64(v) => Some(*v),
        _ => None,
    }
}

fn metadata_u64_array(metadata: &BTreeMap<String, GgufValue>, key: &str) -> Option<Vec<u64>> {
    let GgufValue::Array(items) = metadata.get(key)? else {
        return None;
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let v = match item {
            GgufValue::U8(x) => u64::from(*x),
            GgufValue::U16(x) => u64::from(*x),
            GgufValue::U32(x) => u64::from(*x),
            GgufValue::I32(x) if *x >= 0 => *x as u64,
            GgufValue::U64(x) => *x,
            GgufValue::I64(x) if *x >= 0 => *x as u64,
            _ => return None,
        };
        out.push(v);
    }
    Some(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_loader_gguf::GGML_TYPE_F32;

    fn f32_matrix(in_dim: usize, out_dim: usize, values: &[f32]) -> QuantizedGgmlMatrix {
        assert_eq!(values.len(), in_dim * out_dim);
        let mut raw_bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        QuantizedGgmlMatrix {
            in_dim,
            out_dim,
            ggml_type: GGML_TYPE_F32,
            raw_bytes,
        }
    }

    #[test]
    fn hc_mix_and_combine_match_exact_equations() {
        // hc = 2, n_embd = 2, hc_dim = 4, n_lo = 2.
        let res_hc = vec![vec![1.0_f32, 3.0], vec![2.0_f32, 2.0]];
        let norm = vec![1.0_f32; 4];
        // Zero down_inject -> lo = 0, inject = 0 -> gate = 0 -> sigmoid(gate) = 0.5.
        let down_inject = f32_matrix(4, 4, &[0.0_f32; 16]);
        let up = f32_matrix(2, 4, &[0.0_f32; 8]);
        let hc_mod = HcModuleWeights {
            norm,
            down_inject: Some(down_inject),
            down: None,
            inject: None,
            up,
        };

        let (mixed, inject) = build_hc_mix(&res_hc, &hc_mod, 1e-6).unwrap();
        let inj = inject.unwrap();
        assert_eq!(inj, vec![0.0_f32, 0.0]);

        let xn0 = rms_norm_f32(&res_hc[0], &[1.0, 1.0], 1e-6);
        let xn1 = rms_norm_f32(&res_hc[1], &[1.0, 1.0], 1e-6);
        // mixed[d] = (1/2) * (xn0[d]*0.5 + xn1[d]*0.5)
        for d in 0..2 {
            let expected = 0.5 * (xn0[d] * 0.5 + xn1[d] * 0.5);
            assert!((mixed[d] - expected).abs() < 1e-6);
        }

        // inject = [0, 0] -> 2 * sigmoid(0) = 1.0 -> plain residual add.
        let mut updated = res_hc.clone();
        build_hc_combine(&mut updated, &[0.5, -0.25], &inj);
        assert!((updated[0][0] - 1.5).abs() < 1e-6);
        assert!((updated[0][1] - 2.75).abs() < 1e-6);
        assert!((updated[1][0] - 2.5).abs() < 1e-6);
        assert!((updated[1][1] - 1.75).abs() < 1e-6);
    }

    #[test]
    fn ple_ngram_rows_handle_eos_cut_and_xor_hashing() {
        let cfg = PleConfig {
            layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 2,
            n_heads: 4,
            head_dim: 4,
            conv_kernel: 4,
            eos_token_id: 99,
            layer_multipliers: vec![3, 5, 7],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![17, 19, 23, 29],
        };

        // Case 1: no predecessors -> both prev slots become EOS (99).
        let rows0 = compute_ple_ngram_rows(&cfg, 10, &[]);
        let m2 = (10_u64 * 3) ^ (99_u64 * 5);
        let m3 = m2 ^ (99_u64 * 7);
        assert_eq!(
            rows0,
            vec![
                (m2 % 17) as u32,
                (m2 % 19 + 100) as u32,
                (m3 % 23 + 200) as u32,
                (m3 % 29 + 300) as u32,
            ]
        );

        // Case 2: EOS at t-1 cuts t-2 to EOS as well.
        let rows_cut = compute_ple_ngram_rows(&cfg, 10, &[42, 99]);
        assert_eq!(rows_cut, rows0);

        // Case 3: Normal context [42, 7] with current token 10.
        let rows_norm = compute_ple_ngram_rows(&cfg, 10, &[42, 7]);
        let n2 = (10_u64 * 3) ^ (7_u64 * 5);
        let n3 = n2 ^ (42_u64 * 7);
        assert_eq!(
            rows_norm,
            vec![
                (n2 % 17) as u32,
                (n2 % 19 + 100) as u32,
                (n3 % 23 + 200) as u32,
                (n3 % 29 + 300) as u32,
            ]
        );
    }

    #[test]
    fn causal_conv1d_standard_and_dilated_match_reference() {
        // Standard causal conv1d: channels = 2, kernel = 3, dilation = 1.
        let mut conv = CausalConv1dState::new(2, 3, 1);
        // Channel 0 taps: [1, 2, 3], Channel 1 taps: [0.5, 1.0, 2.0].
        let w = vec![1.0_f32, 2.0, 3.0, 0.5, 1.0, 2.0];

        let y0 = conv.step_and_silu(&[1.0, 2.0], &w).unwrap();
        assert!((y0[0] - silu_f32(3.0)).abs() < 1e-6);
        assert!((y0[1] - silu_f32(4.0)).abs() < 1e-6);

        let y1 = conv.step_and_silu(&[4.0, 1.0], &w).unwrap();
        // ch0: 2*1 + 3*4 = 14; ch1: 1*2 + 2*1 = 4
        assert!((y1[0] - silu_f32(14.0)).abs() < 1e-6);
        assert!((y1[1] - silu_f32(4.0)).abs() < 1e-6);

        // Dilated causal conv1d: channels = 1, kernel = 2, dilation = 3.
        let mut dconv = CausalConv1dState::new(1, 2, 3);
        let dw = vec![2.0_f32, 1.0];
        let _ = dconv.step_and_silu(&[5.0], &dw).unwrap(); // t=0
        let _ = dconv.step_and_silu(&[0.0], &dw).unwrap(); // t=1
        let _ = dconv.step_and_silu(&[0.0], &dw).unwrap(); // t=2
        let y3 = dconv.step_and_silu(&[1.0], &dw).unwrap(); // t=3: 2*x[0] + 1*x[3] = 11
        assert!((y3[0] - silu_f32(11.0)).abs() < 1e-6);
    }

    #[test]
    fn deltanet_recurrence_uses_modulo_heads_decayed_pred_and_post_norm_gate() {
        // num_k_heads = 2, num_v_heads = 4 -> vh=2 maps to kh=0 (modulo!), vh=3 maps to kh=1.
        let q = vec![1.0_f32, 0.0, 0.0, 1.0];
        let k = vec![1.0_f32, 0.0, 0.0, 1.0];
        let v = vec![2.0_f32, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0];
        let z = vec![0.0_f32; 8]; // sigmoid(0) = 0.5
        let decay = vec![0.5_f32; 4];
        let beta = vec![1.0_f32; 4];
        let norm_w = vec![1.0_f32, 1.0];
        let mut state = vec![0.0_f32; 4 * 2 * 2];

        let out = run_deltanet_recurrence(
            &q,
            &k,
            &v,
            &z,
            &decay,
            &beta,
            Some(&norm_w),
            &mut state,
            2,
            4,
            2,
            2,
            1e-6,
        );
        // For vh=2 (kh=0, q=[1,0], k=[1,0], v=[4,0]):
        // S[0,0] = 4, out_raw = [4/sqrt(2), 0], rms_norm -> [sqrt(2), 0], * sigmoid(0) -> [sqrt(2)/2, 0]
        let expected_vh2_0 = (2.0_f32).sqrt() * 0.5;
        assert!((out[4] - expected_vh2_0).abs() < 1e-4);
        assert!(out[5].abs() < 1e-5);
    }

    #[test]
    fn moe_softmax_before_topk_renormalizes_to_one() {
        let logits = vec![1.0_f32, 3.0, 2.0, -1.0, 0.5];
        let (ids, weights) = select_top_k_softmax_first(&logits, 2);
        assert_eq!(ids, vec![1, 2]);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(weights[0] > weights[1]);
    }
}
