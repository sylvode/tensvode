//! Exact mathematical building blocks for `qwen4exp` models:
//! - 4-Stream Hyper-Connections (`build_hc_mix`, `build_hc_combine`)
//! - Layer-1 Per-Layer Embedding (PLE) N-gram hashing and dilated causal convolution
//! - Depthwise causal 1D convolution with rolling state
//! - Exact Gated DeltaNet recurrent step with modulo K/V head mapping and post-norm sigmoid gate
//! - Softmax-before-TopK sparse MoE expert routing

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{ComposeDiagnostic, ComposeErrorCode, CoreError, CoreResult};
use tensvode_loader_gguf::{GgufValue, ShardedGgufReader, ggml_tensor_byte_len};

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
    fn missing_hc_err(
        layer_prefix: Option<&str>,
        tensor_name: String,
        expected: &str,
    ) -> CoreError {
        CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightDigest,
            "",
            layer_prefix.map(ToOwned::to_owned),
            Some(tensor_name),
            expected,
            "missing",
            "restore missing Qwen4 Hyper-Connection tensor before load",
        ))
    }

    /// Loads a layer Hyper-Connection module (`kind` is `"hc_attn"` or `"hc_ffn"`).
    ///
    /// Returns `Ok(None)` ONLY when ALL tensors for this HC module are absent. If ANY
    /// sibling tensor (`_norm`, `_up`, `_down_inject`, `_down`, `_inject`) is present while
    /// another required tensor in the module is missing, fails closed with exact tensor
    /// localization (`TV-13`).
    pub(crate) fn try_from_reader_layer(
        reader: &ShardedGgufReader,
        prefix: &str,
        kind: &str,
    ) -> CoreResult<Option<Self>> {
        let norm_name = format!("{prefix}.{kind}_norm.weight");
        let up_name = format!("{prefix}.{kind}_up.weight");
        let di_name = format!("{prefix}.{kind}_down_inject.weight");
        let down_name = format!("{prefix}.{kind}_down.weight");
        let inject_name = format!("{prefix}.{kind}_inject.weight");

        let any_present = reader.tensor_info(&norm_name).is_some()
            || reader.tensor_info(&up_name).is_some()
            || reader.tensor_info(&di_name).is_some()
            || reader.tensor_info(&down_name).is_some()
            || reader.tensor_info(&inject_name).is_some();
        if !any_present {
            return Ok(None);
        }

        let norm = read_optional_1d_f32(reader, &norm_name)?.ok_or_else(|| {
            Self::missing_hc_err(Some(prefix), norm_name.clone(), "1D [hc_dim] HC norm")
        })?;
        let up = QuantizedGgmlMatrix::try_from_reader(reader, &up_name)?.ok_or_else(|| {
            Self::missing_hc_err(Some(prefix), up_name.clone(), "2D [n_lo, hc_dim] HC up")
        })?;
        let down_inject = QuantizedGgmlMatrix::try_from_reader(reader, &di_name)?;
        let (down, inject) = if down_inject.is_some() {
            (None, None)
        } else {
            let d = QuantizedGgmlMatrix::try_from_reader(reader, &down_name)?;
            let inj = QuantizedGgmlMatrix::try_from_reader(reader, &inject_name)?;
            match (d, inj) {
                (Some(d), Some(inj)) => (Some(d), Some(inj)),
                (None, Some(_)) => {
                    return Err(Self::missing_hc_err(
                        Some(prefix),
                        down_name,
                        "2D [hc_dim, n_lo] HC down",
                    ));
                }
                (Some(_), None) => {
                    return Err(Self::missing_hc_err(
                        Some(prefix),
                        inject_name,
                        "2D [hc_dim, hc_streams] HC inject",
                    ));
                }
                (None, None) => {
                    return Err(Self::missing_hc_err(
                        Some(prefix),
                        di_name,
                        "2D [hc_dim, n_lo + hc_streams] HC down_inject (or split down + inject)",
                    ));
                }
            }
        };
        Ok(Some(Self {
            norm,
            down_inject,
            down,
            inject,
            up,
        }))
    }

    /// Loads the final output-head Hyper-Connection module (`output_hc_norm`, `output_hc_down`,
    /// `output_hc_up`).
    ///
    /// Returns `Ok(None)` ONLY when ALL 3 output HC tensors are absent; fails closed with
    /// exact tensor localization whenever only a partial subset is present (`TV-13`).
    pub(crate) fn try_from_reader_head(reader: &ShardedGgufReader) -> CoreResult<Option<Self>> {
        let norm_name = "output_hc_norm.weight";
        let down_name = "output_hc_down.weight";
        let up_name = "output_hc_up.weight";
        let any_present = reader.tensor_info(norm_name).is_some()
            || reader.tensor_info(down_name).is_some()
            || reader.tensor_info(up_name).is_some();
        if !any_present {
            return Ok(None);
        }
        let norm = read_optional_1d_f32(reader, norm_name)?.ok_or_else(|| {
            Self::missing_hc_err(None, norm_name.to_string(), "1D [hc_dim] output HC norm")
        })?;
        let down = QuantizedGgmlMatrix::try_from_reader(reader, down_name)?.ok_or_else(|| {
            Self::missing_hc_err(
                None,
                down_name.to_string(),
                "2D [hc_dim, n_lo] output HC down",
            )
        })?;
        let up = QuantizedGgmlMatrix::try_from_reader(reader, up_name)?.ok_or_else(|| {
            Self::missing_hc_err(None, up_name.to_string(), "2D [n_lo, hc_dim] output HC up")
        })?;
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
    /// both `qwen4exp.ple.layers` and `qwen4exp.ple_layer_indices` are absent or empty.
    #[must_use]
    pub(crate) fn from_metadata(
        metadata: &BTreeMap<String, GgufValue>,
        fallback_head_dim: usize,
    ) -> Option<Self> {
        let layers_u64 = metadata_u64_array(metadata, "qwen4exp.ple.layers")
            .or_else(|| metadata_u64_array(metadata, "qwen4exp.ple_layer_indices"))?;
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

/// Structured localization of a missing or shape/dtype-corrupted Qwen4 PLE item (`TV-13`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Qwen4PleIssue {
    pub layer: Option<usize>,
    pub tensor_name: String,
    pub expected: String,
    pub actual: String,
}

impl Qwen4PleIssue {
    pub(crate) fn to_core_error(&self) -> CoreError {
        CoreError::compose(ComposeDiagnostic::new(
            ComposeErrorCode::WeightDigest,
            "",
            self.layer.map(|l| format!("blk.{l}")),
            Some(self.tensor_name.clone()),
            self.expected.clone(),
            self.actual.clone(),
            "restore missing or invalid Qwen4 PLE tensor/metadata before strict load",
        ))
    }

    pub(crate) fn to_missing_entry(&self) -> String {
        match self.layer {
            Some(l) => format!(
                "blk.{l}: ple ({}: expected {}, got {})",
                self.tensor_name, self.expected, self.actual
            ),
            None => format!(
                "global: ple ({}: expected {}, got {})",
                self.tensor_name, self.expected, self.actual
            ),
        }
    }
}

/// Joint metadata + tensor-name audit result for Qwen4 Per-Layer Embeddings (`TV-13`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Qwen4PleAudit {
    pub ple_layers: Vec<usize>,
    pub issues: Vec<Qwen4PleIssue>,
}

const PLE_LAYER_TENSOR_SUFFIXES: &[&str] = &[
    "ple_key.weight",
    "ple_value.weight",
    "ple_norm_key.weight",
    "ple_norm_query.weight",
    "ple_norm_conv.weight",
    "ple_conv1d.weight",
];

pub(crate) fn check_ggml_tensor_layout(
    loc: &tensvode_loader_gguf::ShardedTensorLocation,
) -> Result<(), String> {
    if loc.dims.is_empty() || loc.dims.contains(&0) {
        return Err(format!("invalid dims {:?}", loc.dims));
    }
    let row_bytes = ggml_tensor_byte_len(loc.ggml_type, loc.dims[0])
        .map_err(|e| format!("unsupported or invalid ggml_type {}: {e}", loc.ggml_type))?;
    let outer: usize = loc.dims[1..]
        .iter()
        .copied()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or_else(|| "dimension product overflow".to_string())?;
    let expected_bytes = row_bytes
        .checked_mul(outer)
        .ok_or_else(|| "byte length overflow".to_string())?;
    if loc.byte_len != expected_bytes {
        return Err(format!(
            "byte_len {} != expected {} for ggml_type {} dims {:?}",
            loc.byte_len, expected_bytes, loc.ggml_type, loc.dims
        ));
    }
    Ok(())
}

/// Jointly discovers declared PLE layers from BOTH GGUF metadata (`qwen4exp.ple.*` /
/// `qwen4exp.ple_layer_indices` / `qwen4exp.embedding_length_per_layer_input`) and actual
/// tensor names (`per_layer_token_embd.weight`, `blk.<L>.ple_*`), then verifies EVERY
/// accompanying PLE tensor, dtype, and shape (`TV-13`).
#[must_use]
pub(crate) fn audit_qwen4_ple(
    reader: &ShardedGgufReader,
    main_layers: usize,
    hidden_dim: usize,
    hc_streams: usize,
    vocab_size: usize,
) -> Qwen4PleAudit {
    let meta = reader.metadata();
    let has_ple_metadata = meta.keys().any(|k| {
        k.starts_with("qwen4exp.ple.")
            || k == "qwen4exp.ple_layer_indices"
            || k == "qwen4exp.embedding_length_per_layer_input"
    });

    let mut meta_layers = BTreeSet::new();
    for key in ["qwen4exp.ple.layers", "qwen4exp.ple_layer_indices"] {
        if let Some(arr) = metadata_u64_array(meta, key) {
            for v in arr {
                if let Ok(idx) = usize::try_from(v) {
                    meta_layers.insert(idx);
                }
            }
        }
    }

    let mut tensor_layers = BTreeSet::new();
    for name in reader.tensor_names() {
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some((l_str, suffix)) = rest.split_once('.') {
                if let Ok(layer_idx) = l_str.parse::<usize>() {
                    if PLE_LAYER_TENSOR_SUFFIXES.contains(&suffix)
                        || matches!(suffix, "ple_inp_gate.weight" | "inp_gate.weight")
                    {
                        tensor_layers.insert(layer_idx);
                    }
                }
            }
        }
    }

    let ple_embd_loc = reader.tensor_info("per_layer_token_embd.weight");
    let mut joint_layers: BTreeSet<usize> = meta_layers.union(&tensor_layers).copied().collect();

    // Legacy synthetic fallback table: ONLY `per_layer_token_embd.weight` with no `qwen4exp.ple.*`
    // metadata and no `blk.*.ple_*` tensors, shaped `[ple_per_layer * main_layers, vocab_size]`.
    let is_legacy_table_only = !has_ple_metadata
        && joint_layers.is_empty()
        && ple_embd_loc.is_some_and(|loc| {
            loc.dims.len() == 2
                && main_layers > 0
                && vocab_size > 0
                && loc.dims[1] == vocab_size
                && loc.dims[0] > 0
                && loc.dims[0] % main_layers == 0
                && check_ggml_tensor_layout(loc).is_ok()
        });
    if is_legacy_table_only
        || (!has_ple_metadata && joint_layers.is_empty() && ple_embd_loc.is_none())
    {
        return Qwen4PleAudit::default();
    }

    let mut issues = Vec::new();
    let fallback_row_elems = ple_embd_loc
        .and_then(|loc| loc.dims.first().copied())
        .unwrap_or(0);
    let ple_cfg = PleConfig::from_metadata(meta, fallback_row_elems);

    if ple_cfg.is_none() {
        let missing_keys: Vec<&str> = [
            ("qwen4exp.ple.layers", !meta_layers.is_empty()),
            (
                "qwen4exp.ple.ngram_size",
                metadata_usize(meta, "qwen4exp.ple.ngram_size").is_some_and(|v| v >= 2),
            ),
            (
                "qwen4exp.ple.heads_per_ngram",
                metadata_usize(meta, "qwen4exp.ple.heads_per_ngram").is_some_and(|v| v > 0),
            ),
            (
                "qwen4exp.ple.conv_kernel",
                metadata_usize(meta, "qwen4exp.ple.conv_kernel").is_some_and(|v| v > 0),
            ),
            (
                "qwen4exp.ple.eos_token_id",
                metadata_i64(meta, "qwen4exp.ple.eos_token_id").is_some(),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                metadata_u64_array(meta, "qwen4exp.ple.layer_multipliers")
                    .is_some_and(|a| !a.is_empty()),
            ),
            (
                "qwen4exp.ple.head_offsets",
                metadata_u64_array(meta, "qwen4exp.ple.head_offsets")
                    .is_some_and(|a| !a.is_empty()),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                metadata_u64_array(meta, "qwen4exp.ple.head_vocab_sizes")
                    .is_some_and(|a| !a.is_empty() && !a.contains(&0)),
            ),
        ]
        .into_iter()
        .filter_map(|(k, ok)| (!ok).then_some(k))
        .collect();
        let key_desc = if missing_keys.is_empty() {
            "qwen4exp.ple.*".to_string()
        } else {
            missing_keys.join(", ")
        };
        issues.push(Qwen4PleIssue {
            layer: None,
            tensor_name: key_desc,
            expected: "complete valid qwen4exp.ple.* metadata".to_string(),
            actual: "missing or invalid PLE metadata".to_string(),
        });
    }

    if joint_layers.is_empty() {
        issues.push(Qwen4PleIssue {
            layer: None,
            tensor_name: "qwen4exp.ple.layers".to_string(),
            expected: "at least one PLE layer index in [0..main_layers)".to_string(),
            actual: "empty PLE layer set while PLE metadata/table is present".to_string(),
        });
    }

    for &l in &joint_layers {
        if l >= main_layers {
            issues.push(Qwen4PleIssue {
                layer: Some(l),
                tensor_name: format!("blk.{l}.ple_*"),
                expected: format!("layer index < main_layers ({main_layers})"),
                actual: format!("out-of-range PLE layer index {l}"),
            });
        }
        if !meta_layers.is_empty() && !meta_layers.contains(&l) {
            issues.push(Qwen4PleIssue {
                layer: Some(l),
                tensor_name: format!("blk.{l}.ple_*"),
                expected: format!("layer {l} declared in qwen4exp.ple.layers ({meta_layers:?})"),
                actual: format!("undeclared PLE tensors present on blk.{l}"),
            });
        }
    }

    // Validate per_layer_token_embd.weight table.
    let mut verified_ple_row_elems: Option<usize> = None;
    match ple_embd_loc {
        None => {
            issues.push(Qwen4PleIssue {
                layer: None,
                tensor_name: "per_layer_token_embd.weight".to_string(),
                expected: "2D [ple_head_dim, table_rows] embedding table".to_string(),
                actual: "missing".to_string(),
            });
        }
        Some(loc) => {
            if let Err(reason) = check_ggml_tensor_layout(loc) {
                issues.push(Qwen4PleIssue {
                    layer: None,
                    tensor_name: "per_layer_token_embd.weight".to_string(),
                    expected: "valid GGML 2D PLE embedding table".to_string(),
                    actual: reason,
                });
            } else if loc.dims.len() != 2 {
                issues.push(Qwen4PleIssue {
                    layer: None,
                    tensor_name: "per_layer_token_embd.weight".to_string(),
                    expected: "2D [ple_head_dim, table_rows]".to_string(),
                    actual: format!("{:?}", loc.dims),
                });
            } else {
                let (row_elems, table_rows) = (loc.dims[0], loc.dims[1]);
                verified_ple_row_elems = Some(row_elems);
                if let Some(ref cfg) = ple_cfg {
                    if cfg.head_dim > 0 && row_elems != cfg.head_dim {
                        issues.push(Qwen4PleIssue {
                            layer: None,
                            tensor_name: "per_layer_token_embd.weight".to_string(),
                            expected: format!("dim[0] == ple_head_dim ({})", cfg.head_dim),
                            actual: format!("{:?}", loc.dims),
                        });
                    }
                    let min_rows = cfg
                        .head_offsets
                        .iter()
                        .zip(cfg.head_vocab_sizes.iter())
                        .take(cfg.n_heads)
                        .map(|(&off, &sz)| off.saturating_add(sz))
                        .max()
                        .unwrap_or(0);
                    if (table_rows as u64) < min_rows {
                        issues.push(Qwen4PleIssue {
                            layer: None,
                            tensor_name: "per_layer_token_embd.weight".to_string(),
                            expected: format!(
                                "dim[1] >= {min_rows} (max head_offset + head_vocab_size)"
                            ),
                            actual: format!("dim[1] == {table_rows}"),
                        });
                    }
                }
            }
        }
    }

    let hc_dim = hc_streams.max(1).saturating_mul(hidden_dim);
    let expected_ple_in_dim = ple_cfg.as_ref().and_then(|cfg| {
        let hd = verified_ple_row_elems.unwrap_or(cfg.head_dim);
        (hd > 0).then(|| cfg.n_heads.saturating_mul(hd))
    });
    let expected_conv_k = ple_cfg.as_ref().map(|c| c.conv_kernel);

    // Check EVERY required accompanying PLE tensor + dtype + shape on EVERY declared PLE layer.
    for &l in &joint_layers {
        let prefix = format!("blk.{l}");
        let key_name = format!("{prefix}.ple_key.weight");
        let val_name = format!("{prefix}.ple_value.weight");
        let nk_name = format!("{prefix}.ple_norm_key.weight");
        let nq_name = format!("{prefix}.ple_norm_query.weight");
        let nc_name = format!("{prefix}.ple_norm_conv.weight");
        let conv_name = format!("{prefix}.ple_conv1d.weight");

        // 1) ple_key.weight: 2D [ple_in_dim, hc_dim]
        match reader.tensor_info(&key_name) {
            None => issues.push(Qwen4PleIssue {
                layer: Some(l),
                tensor_name: key_name,
                expected: match expected_ple_in_dim {
                    Some(id) => format!("2D [{id}, {hc_dim}]"),
                    None => format!("2D [ple_in_dim, {hc_dim}]"),
                },
                actual: "missing".to_string(),
            }),
            Some(loc) => {
                if let Err(reason) = check_ggml_tensor_layout(loc) {
                    issues.push(Qwen4PleIssue {
                        layer: Some(l),
                        tensor_name: key_name,
                        expected: "valid GGML 2D ple_key.weight".to_string(),
                        actual: reason,
                    });
                } else if loc.dims.len() != 2
                    || (hc_dim > 0 && loc.dims[1] != hc_dim)
                    || expected_ple_in_dim.is_some_and(|id| loc.dims[0] != id)
                {
                    issues.push(Qwen4PleIssue {
                        layer: Some(l),
                        tensor_name: key_name,
                        expected: match expected_ple_in_dim {
                            Some(id) => format!("2D [{id}, {hc_dim}]"),
                            None => format!("2D [ple_in_dim, {hc_dim}]"),
                        },
                        actual: format!("{:?}", loc.dims),
                    });
                }
            }
        }

        // 2) ple_value.weight: 2D [ple_in_dim, hidden_dim]
        match reader.tensor_info(&val_name) {
            None => issues.push(Qwen4PleIssue {
                layer: Some(l),
                tensor_name: val_name,
                expected: match expected_ple_in_dim {
                    Some(id) => format!("2D [{id}, {hidden_dim}]"),
                    None => format!("2D [ple_in_dim, {hidden_dim}]"),
                },
                actual: "missing".to_string(),
            }),
            Some(loc) => {
                if let Err(reason) = check_ggml_tensor_layout(loc) {
                    issues.push(Qwen4PleIssue {
                        layer: Some(l),
                        tensor_name: val_name,
                        expected: "valid GGML 2D ple_value.weight".to_string(),
                        actual: reason,
                    });
                } else if loc.dims.len() != 2
                    || (hidden_dim > 0 && loc.dims[1] != hidden_dim)
                    || expected_ple_in_dim.is_some_and(|id| loc.dims[0] != id)
                {
                    issues.push(Qwen4PleIssue {
                        layer: Some(l),
                        tensor_name: val_name,
                        expected: match expected_ple_in_dim {
                            Some(id) => format!("2D [{id}, {hidden_dim}]"),
                            None => format!("2D [ple_in_dim, {hidden_dim}]"),
                        },
                        actual: format!("{:?}", loc.dims),
                    });
                }
            }
        }

        // 3-5) ple_norm_key, ple_norm_query, ple_norm_conv: 1D [hc_dim]
        for norm_name in [nk_name, nq_name, nc_name] {
            match reader.tensor_info(&norm_name) {
                None => issues.push(Qwen4PleIssue {
                    layer: Some(l),
                    tensor_name: norm_name,
                    expected: format!("1D [{hc_dim}]"),
                    actual: "missing".to_string(),
                }),
                Some(loc) => {
                    if let Err(reason) = check_ggml_tensor_layout(loc) {
                        issues.push(Qwen4PleIssue {
                            layer: Some(l),
                            tensor_name: norm_name,
                            expected: format!("valid GGML 1D [{hc_dim}]"),
                            actual: reason,
                        });
                    } else if loc.dims.len() != 1 || (hc_dim > 0 && loc.dims[0] != hc_dim) {
                        issues.push(Qwen4PleIssue {
                            layer: Some(l),
                            tensor_name: norm_name,
                            expected: format!("1D [{hc_dim}]"),
                            actual: format!("{:?}", loc.dims),
                        });
                    }
                }
            }
        }

        // 6) ple_conv1d.weight: [conv_kernel, hc_dim] or 1D [conv_kernel * hc_dim]
        match reader.tensor_info(&conv_name) {
            None => issues.push(Qwen4PleIssue {
                layer: Some(l),
                tensor_name: conv_name,
                expected: match expected_conv_k {
                    Some(k) => format!("[{k}, {hc_dim}]"),
                    None => format!("[conv_kernel, {hc_dim}]"),
                },
                actual: "missing".to_string(),
            }),
            Some(loc) => {
                if let Err(reason) = check_ggml_tensor_layout(loc) {
                    issues.push(Qwen4PleIssue {
                        layer: Some(l),
                        tensor_name: conv_name,
                        expected: "valid GGML ple_conv1d.weight".to_string(),
                        actual: reason,
                    });
                } else if let Some(k) = expected_conv_k {
                    let expected_elems = k.saturating_mul(hc_dim);
                    let shape_ok = (loc.dims == [k, hc_dim])
                        || (loc.dims.len() == 1 && loc.dims[0] == expected_elems);
                    if hc_dim > 0 && !shape_ok {
                        issues.push(Qwen4PleIssue {
                            layer: Some(l),
                            tensor_name: conv_name,
                            expected: format!("[{k}, {hc_dim}]"),
                            actual: format!("{:?}", loc.dims),
                        });
                    }
                }
            }
        }
    }

    // Keep valid layers sorted.
    joint_layers.retain(|&l| l < main_layers);
    Qwen4PleAudit {
        ple_layers: joint_layers.into_iter().collect(),
        issues,
    }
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
    /// Strictly loads ALL 6 required PLE weights for `layer_idx`, failing closed with exact
    /// layer & tensor localization if ANY tensor is missing or dimension-mismatched (`TV-13`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_reader_strict(
        reader: &ShardedGgufReader,
        layer_idx: usize,
        conv_kernel: usize,
        ngram_size: usize,
        expected_ple_in_dim: usize,
        hidden_dim: usize,
        hc_dim: usize,
    ) -> CoreResult<Self> {
        let prefix = format!("blk.{layer_idx}");
        let missing_err = |tensor_name: String, expected: String| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::WeightDigest,
                "",
                Some(prefix.clone()),
                Some(tensor_name),
                expected,
                "missing",
                "restore missing Qwen4 PLE tensor before strict load",
            ))
        };
        let shape_err = |tensor_name: String, expected: String, actual: String| {
            CoreError::compose(ComposeDiagnostic::new(
                ComposeErrorCode::PortSemantics,
                "",
                Some(prefix.clone()),
                Some(tensor_name),
                expected,
                actual,
                "verify Qwen4 PLE tensor shape matches model dimensions",
            ))
        };

        let key_name = format!("{prefix}.ple_key.weight");
        let key = QuantizedGgmlMatrix::try_from_reader(reader, &key_name)?.ok_or_else(|| {
            missing_err(
                key_name.clone(),
                format!("2D [{expected_ple_in_dim}, {hc_dim}]"),
            )
        })?;
        if (expected_ple_in_dim > 0 && key.in_dim != expected_ple_in_dim) || key.out_dim != hc_dim {
            return Err(shape_err(
                key_name,
                format!("2D [{expected_ple_in_dim}, {hc_dim}]"),
                format!("2D [{}, {}]", key.in_dim, key.out_dim),
            ));
        }

        let val_name = format!("{prefix}.ple_value.weight");
        let value = QuantizedGgmlMatrix::try_from_reader(reader, &val_name)?.ok_or_else(|| {
            missing_err(
                val_name.clone(),
                format!("2D [{expected_ple_in_dim}, {hidden_dim}]"),
            )
        })?;
        if (expected_ple_in_dim > 0 && value.in_dim != expected_ple_in_dim)
            || value.out_dim != hidden_dim
        {
            return Err(shape_err(
                val_name,
                format!("2D [{expected_ple_in_dim}, {hidden_dim}]"),
                format!("2D [{}, {}]", value.in_dim, value.out_dim),
            ));
        }

        let nk_name = format!("{prefix}.ple_norm_key.weight");
        let norm_key = read_optional_1d_f32(reader, &nk_name)?
            .ok_or_else(|| missing_err(nk_name.clone(), format!("1D [{hc_dim}]")))?;
        if norm_key.len() != hc_dim {
            return Err(shape_err(
                nk_name,
                format!("1D [{hc_dim}]"),
                format!("1D [{}]", norm_key.len()),
            ));
        }

        let nq_name = format!("{prefix}.ple_norm_query.weight");
        let norm_query = read_optional_1d_f32(reader, &nq_name)?
            .ok_or_else(|| missing_err(nq_name.clone(), format!("1D [{hc_dim}]")))?;
        if norm_query.len() != hc_dim {
            return Err(shape_err(
                nq_name,
                format!("1D [{hc_dim}]"),
                format!("1D [{}]", norm_query.len()),
            ));
        }

        let nc_name = format!("{prefix}.ple_norm_conv.weight");
        let norm_conv = read_optional_1d_f32(reader, &nc_name)?
            .ok_or_else(|| missing_err(nc_name.clone(), format!("1D [{hc_dim}]")))?;
        if norm_conv.len() != hc_dim {
            return Err(shape_err(
                nc_name,
                format!("1D [{hc_dim}]"),
                format!("1D [{}]", norm_conv.len()),
            ));
        }

        let conv_name = format!("{prefix}.ple_conv1d.weight");
        let conv1d = read_optional_1d_f32(reader, &conv_name)?
            .ok_or_else(|| missing_err(conv_name.clone(), format!("[{conv_kernel}, {hc_dim}]")))?;
        if conv1d.len() != conv_kernel.saturating_mul(hc_dim) {
            return Err(shape_err(
                conv_name,
                format!("[{conv_kernel}, {hc_dim}]"),
                format!("{} elements", conv1d.len()),
            ));
        }

        Ok(Self {
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d,
            conv_kernel,
            ngram_size,
        })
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
///
/// Computes `inv_freq`, `angle = (pos as f64) * inv_freq`, and `sin_cos()` strictly in `f64`
/// (matching `tensvode-model-rope`) so 1M-context positions (`pos = 1_048_575`) avoid `f32`
/// phase drift, and never silently swallows accelerator errors.
pub(crate) fn apply_partial_rope(
    x: &[f32],
    pos: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
) -> CoreResult<Vec<f32>> {
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(CoreError::Config(
            "apply_partial_rope requires finite positive rope_theta",
        ));
    }
    if x.len() < num_heads.saturating_mul(head_dim) || rotary_dim > head_dim {
        return Err(CoreError::InvalidLayout(
            "apply_partial_rope input length or rotary_dim mismatch",
        ));
    }
    let mut out = x.to_vec();
    let half_rot = rotary_dim / 2;
    let inv_rotary = 1.0_f64 / (rotary_dim.max(1) as f64);
    let theta_f64 = f64::from(rope_theta);
    let pos_f64 = pos as f64;
    for h in 0..num_heads {
        let base = h * head_dim;
        for d in 0..half_rot {
            let inv_freq = theta_f64.powf(-((2 * d) as f64) * inv_rotary);
            let angle = pos_f64 * inv_freq;
            let (sn, cs) = angle.sin_cos();
            let x0 = f64::from(x[base + 2 * d]);
            let x1 = f64::from(x[base + 2 * d + 1]);
            out[base + 2 * d] = (x0 * cs - x1 * sn) as f32;
            out[base + 2 * d + 1] = (x1 * cs + x0 * sn) as f32;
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

    #[test]
    fn apply_partial_rope_1m_context_matches_f64_reference_without_f32_drift() {
        let pos = 1_048_575_usize;
        let head_dim = 64_usize;
        let rotary_dim = 64_usize;
        let theta = 10_000.0_f32;
        let x: Vec<f32> = (0..head_dim).map(|i| ((i as f32) * 0.13).sin()).collect();
        let out = apply_partial_rope(&x, pos, 1, head_dim, rotary_dim, theta).unwrap();

        let mut max_err = 0.0_f64;
        for d in 0..(rotary_dim / 2) {
            let inv_freq = f64::from(theta).powf(-((2 * d) as f64) / (rotary_dim as f64));
            let (sn, cs) = ((pos as f64) * inv_freq).sin_cos();
            let exp0 = f64::from(x[2 * d]) * cs - f64::from(x[2 * d + 1]) * sn;
            let exp1 = f64::from(x[2 * d + 1]) * cs + f64::from(x[2 * d]) * sn;
            max_err = max_err
                .max((f64::from(out[2 * d]) - exp0).abs())
                .max((f64::from(out[2 * d + 1]) - exp1).abs());
        }
        assert!(
            max_err < 1e-6,
            "1M context RoPE drift too high: {max_err} (old f32 path had ~0.025 drift!)"
        );
    }
}
