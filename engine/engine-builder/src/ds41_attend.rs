//! DeepSeek-V4.1 heterogeneous 4-class sparse/window attention (`ds.attend.v1`, `Q69`, `DS.3` #3–4).
//!
//! Models all four heterogeneous DS V4.1 attention classes across the 40-layer backbone:
//! - Class A (`L0/1`): SWA-128 (`theta = 10_000`, no YaRN, no compressor, no indexer).
//! - Class B (`L2/8/14`): `ratio = 2` FP32 compressor with `wgate` + full indexer YaRN
//!   (`theta = 160_000, orig = 65_536, factor = 16, beta_fast = 32, beta_slow = 1`).
//! - Class C (`L20`): `ratio = 1` BF16 compressor WITHOUT `wgate` + full indexer YaRN +
//!   `top-2048` candidate blocks forcing newest visible block `(compress_lens - 1) / 8` to `+inf`.
//! - Class D (`L24/28/32/36`): NO compressor + NO `wk/k_norm`, reusing `L20` `index_k`,
//!   `compress_kv`, and candidates; plus consumer layers reusing upstream `compress_kv` & `topk_idxs`.
//!
//! Includes all three dynamic KV quant caches (`FP8 G=32 UE8M0` 128-slot ring window KV,
//! `FP4 G=32 UE8M0` index Q/K with `ReLU(q*k)*u` scoring, `FP4 G=16 E4M3` compressed KV),
//! online softmax initialized at `scores_max = -1e30` with `exp(attn_sink_h - m_h)` denominator,
//! conjugate inverse RoPE (`inverse = true`) on the last 64 dims of `sparse_attn` output,
//! dynamic `FP8 G=32 UE8M0` output activation quantization, 8-group block-diagonal `wo_a -> wo_b`,
//! and isolated [`DsSessionState`] with exact full/chunked/decode/fork parity and atomic rollback.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_ops::{
    ActQuantMode, CancelToken, NgramHashState, QuantizedActivation, activation_quantize,
    dequantize_activation_row,
};

/// Canonical DeepSeek-V4.1 backbone layer count (`40`).
pub const DS41_NUM_LAYERS: usize = 40;
/// Canonical sliding-window ring capacity (`128` tokens).
pub const DS41_WINDOW_SIZE: usize = 128;
/// Canonical indexer block granularity (`8` compressed entries per block).
pub const DS41_INDEX_BLOCK_SIZE: usize = 8;
/// Canonical top-K candidate blocks selected by the indexer (`2048`).
pub const DS41_INDEX_TOP_K_BLOCKS: usize = 2048;
/// Canonical number of `wo_a` block-diagonal groups (`8`).
pub const DS41_WO_A_GROUPS: usize = 8;
/// Canonical number of trailing dimensions receiving forward/conjugate-inverse RoPE (`64`).
pub const DS41_ROPE_TAIL_DIM: usize = 64;
/// Canonical initial online-softmax `scores_max` (`-1e30`).
pub const DS41_ONLINE_SOFTMAX_INIT_MAX: f64 = -1e30_f64;

/// Canonical DeepSeek-V4.1 compressed KV + indexer producer layers (`L2, L8, L14, L20`).
pub const DS41_KV_PRODUCER_LAYERS: [usize; 4] = [2, 8, 14, 20];
/// Canonical DeepSeek-V4.1 L20-reusing producer layers (`L24, L28, L32, L36`).
pub const DS41_L20_REUSE_LAYERS: [usize; 4] = [24, 28, 32, 36];

/// Standard (`L0/1`) and YaRN (`L2..39`) RoPE configuration (`DS.3` #3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ds41RopeConfig {
    pub theta: f64,
    pub use_yarn: bool,
    pub orig_max_pos: usize,
    pub yarn_factor: f64,
    pub beta_fast: f64,
    pub beta_slow: f64,
}

impl Ds41RopeConfig {
    /// `L0/1` local sliding-window RoPE (`theta = 10_000`, no YaRN).
    #[must_use]
    pub const fn swa_local() -> Self {
        Self {
            theta: 10_000.0,
            use_yarn: false,
            orig_max_pos: 65_536,
            yarn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }

    /// `L2..39` and indexer YaRN RoPE (`theta = 160_000, orig = 65_536, factor = 16, beta_fast = 32, beta_slow = 1`).
    #[must_use]
    pub const fn full_yarn() -> Self {
        Self {
            theta: 160_000.0,
            use_yarn: true,
            orig_max_pos: 65_536,
            yarn_factor: 16.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

/// Heterogeneous DS V4.1 attention layer classification across all 40 layers (`DS.3` #3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ds41AttentionClass {
    /// `L0/1`: SWA-128 (`theta = 10_000`, no YaRN, no compressor, no indexer).
    SwaOnly,
    /// `L2/8/14`: `ratio = 2` FP32 compressor WITH `wgate` + full YaRN indexer.
    CompressorRatio2Producer,
    /// `L20`: `ratio = 1` BF16 compressor WITHOUT `wgate` + full YaRN indexer.
    CompressorRatio1Producer,
    /// `L24/28/32/36`: NO compressor, NO `wk/k_norm`; reuses `L20` `index_k`, `compress_kv`, & candidates.
    ReuseL20IndexProducer,
    /// Consumer layers reusing upstream producer's `compress_kv` and `topk_idxs`.
    Consumer {
        kv_source_layer: usize,
        candidate_source_layer: usize,
    },
}

/// Cross-layer dependency edge kind tracked between DS V4.1 attention layers (`DS.4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ds41CrossLayerEdgeKind {
    CompressedKv,
    IndexerKey,
    CandidateMask,
}

/// Directed cross-layer dependency edge `(source_layer -> consumer_layer)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Ds41CrossLayerEdge {
    pub kind: Ds41CrossLayerEdgeKind,
    pub source_layer: usize,
    pub consumer_layer: usize,
}

/// Classifies any canonical 40-layer DS V4.1 layer index into its exact attention class (`DS.3`).
#[must_use]
pub const fn ds41_layer_attention_class(layer_idx: usize) -> Ds41AttentionClass {
    match layer_idx {
        0 | 1 => Ds41AttentionClass::SwaOnly,
        2 | 8 | 14 => Ds41AttentionClass::CompressorRatio2Producer,
        20 => Ds41AttentionClass::CompressorRatio1Producer,
        24 | 28 | 32 | 36 => Ds41AttentionClass::ReuseL20IndexProducer,
        3..=7 => Ds41AttentionClass::Consumer {
            kv_source_layer: 2,
            candidate_source_layer: 2,
        },
        9..=13 => Ds41AttentionClass::Consumer {
            kv_source_layer: 8,
            candidate_source_layer: 8,
        },
        15..=19 => Ds41AttentionClass::Consumer {
            kv_source_layer: 14,
            candidate_source_layer: 14,
        },
        21..=23 => Ds41AttentionClass::Consumer {
            kv_source_layer: 20,
            candidate_source_layer: 20,
        },
        25..=27 => Ds41AttentionClass::Consumer {
            kv_source_layer: 20,
            candidate_source_layer: 24,
        },
        29..=31 => Ds41AttentionClass::Consumer {
            kv_source_layer: 20,
            candidate_source_layer: 28,
        },
        33..=35 => Ds41AttentionClass::Consumer {
            kv_source_layer: 20,
            candidate_source_layer: 32,
        },
        _ => Ds41AttentionClass::Consumer {
            kv_source_layer: 20,
            candidate_source_layer: 36,
        },
    }
}

/// Returns the authoritative RoPE configuration for layer `layer_idx`.
#[must_use]
pub const fn ds41_layer_rope_config(layer_idx: usize) -> Ds41RopeConfig {
    match ds41_layer_attention_class(layer_idx) {
        Ds41AttentionClass::SwaOnly => Ds41RopeConfig::swa_local(),
        _ => Ds41RopeConfig::full_yarn(),
    }
}

/// Enumerates all canonical cross-layer `compressed_kv`, `indexer_key`, and `candidate_mask`
/// edges across a 40-layer DeepSeek-V4.1 backbone (used by both runtime and `ds41_editor`).
#[must_use]
pub fn ds41_canonical_cross_layer_edges(num_layers: usize) -> Vec<Ds41CrossLayerEdge> {
    let mut edges = Vec::new();
    for l in 0..num_layers {
        match ds41_layer_attention_class(l) {
            Ds41AttentionClass::ReuseL20IndexProducer => {
                if 20 < num_layers {
                    edges.push(Ds41CrossLayerEdge {
                        kind: Ds41CrossLayerEdgeKind::CompressedKv,
                        source_layer: 20,
                        consumer_layer: l,
                    });
                    edges.push(Ds41CrossLayerEdge {
                        kind: Ds41CrossLayerEdgeKind::IndexerKey,
                        source_layer: 20,
                        consumer_layer: l,
                    });
                    edges.push(Ds41CrossLayerEdge {
                        kind: Ds41CrossLayerEdgeKind::CandidateMask,
                        source_layer: 20,
                        consumer_layer: l,
                    });
                }
            }
            Ds41AttentionClass::Consumer {
                kv_source_layer,
                candidate_source_layer,
            } => {
                if kv_source_layer < num_layers {
                    edges.push(Ds41CrossLayerEdge {
                        kind: Ds41CrossLayerEdgeKind::CompressedKv,
                        source_layer: kv_source_layer,
                        consumer_layer: l,
                    });
                }
                if candidate_source_layer < num_layers {
                    edges.push(Ds41CrossLayerEdge {
                        kind: Ds41CrossLayerEdgeKind::CandidateMask,
                        source_layer: candidate_source_layer,
                        consumer_layer: l,
                    });
                }
            }
            _ => {}
        }
    }
    edges
}

#[inline]
fn round_bf16_f32(v: f32) -> f32 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return v;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    f32::from_bits(rounded & 0xFFFF_0000)
}

fn yarn_correction_dim(num_rotations: f64, dim: usize, theta: f64, orig_max_pos: usize) -> f64 {
    let denom = 2.0 * theta.ln();
    let ratio = (orig_max_pos as f64) / (num_rotations * 2.0 * std::f64::consts::PI);
    (dim as f64) * ratio.ln() / denom
}

/// Applies forward (`inverse = false`) or conjugate inverse (`inverse = true`) RoPE (with optional
/// YaRN ramp) to the **last `rope_dim` dimensions** of a vector `vec` (`head_dim >= rope_dim`,
/// `rope_dim` even).
pub fn apply_rope_tail(
    vec: &mut [f32],
    pos: usize,
    rope_dim: usize,
    cfg: Ds41RopeConfig,
    inverse: bool,
) -> CoreResult<()> {
    if rope_dim == 0 || !rope_dim.is_multiple_of(2) || rope_dim > vec.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "apply_rope_tail",
            format!(
                "invalid rope_dim {rope_dim} for head_dim {} (must be even and <= head_dim)",
                vec.len()
            ),
        ));
    }
    let half = rope_dim / 2;
    let start = vec.len() - rope_dim;
    let low = yarn_correction_dim(cfg.beta_fast, rope_dim, cfg.theta, cfg.orig_max_pos).floor();
    let high = yarn_correction_dim(cfg.beta_slow, rope_dim, cfg.theta, cfg.orig_max_pos).ceil();
    let span = (high - low).max(1e-6);

    for pair in 0..half {
        let exponent = (2 * pair) as f64 / (rope_dim as f64);
        let base_inv_freq = cfg.theta.powf(-exponent);
        let inv_freq = if cfg.use_yarn && cfg.yarn_factor > 1.0 {
            let ramp = (((pair as f64) - low) / span).clamp(0.0, 1.0);
            base_inv_freq / cfg.yarn_factor * ramp + base_inv_freq * (1.0 - ramp)
        } else {
            base_inv_freq
        };
        let angle = (pos as f64) * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let sin_eff = if inverse { -sin_a } else { sin_a };

        let x0 = f64::from(vec[start + 2 * pair]);
        let x1 = f64::from(vec[start + 2 * pair + 1]);
        vec[start + 2 * pair] = (x0 * cos_a - x1 * sin_eff) as f32;
        vec[start + 2 * pair + 1] = (x0 * sin_eff + x1 * cos_a) as f32;
    }
    Ok(())
}

/// Quantized single-slot KV pair stored in a 128-slot `FP8 G=32 UE8M0` window ring.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowKvEntry {
    pub pos: usize,
    pub k_fp8: QuantizedActivation,
    pub v_fp8: QuantizedActivation,
}

/// 128-slot sliding-window KV ring cache dynamically quantized in `FP8 G=32 UE8M0`.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowKvRingCache {
    pub capacity: usize,
    pub kv_dim: usize,
    pub total_written: usize,
    slots: Vec<Option<WindowKvEntry>>,
}

impl WindowKvRingCache {
    #[must_use]
    pub fn new(capacity: usize, kv_dim: usize) -> Self {
        let cap = capacity.max(1);
        Self {
            capacity: cap,
            kv_dim,
            total_written: 0,
            slots: vec![None; cap],
        }
    }

    /// Appends one `(k, v)` vector at logical position `pos`, quantizing via `FP8 G=32 UE8M0`.
    pub fn push(
        &mut self,
        pos: usize,
        k: &[f32],
        v: &[f32],
        cancel: &CancelToken,
    ) -> CoreResult<()> {
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "WindowKvRingCache::push",
                format!(
                    "expected kv_dim {}, got k={} v={}",
                    self.kv_dim,
                    k.len(),
                    v.len()
                ),
            ));
        }
        let k_fp8 = activation_quantize(k, 1, self.kv_dim, ActQuantMode::Fp8E4M3G32Ue8m0, cancel)?;
        let v_fp8 = activation_quantize(v, 1, self.kv_dim, ActQuantMode::Fp8E4M3G32Ue8m0, cancel)?;
        let slot_idx = pos % self.capacity;
        self.slots[slot_idx] = Some(WindowKvEntry { pos, k_fp8, v_fp8 });
        self.total_written = self.total_written.max(pos + 1);
        Ok(())
    }

    /// Returns visible window entries in ascending logical position order up to `max_pos`.
    #[must_use]
    pub fn visible_entries(&self, max_pos: usize) -> Vec<&WindowKvEntry> {
        let min_pos = max_pos.saturating_sub(self.capacity - 1);
        let mut out: Vec<&WindowKvEntry> = self
            .slots
            .iter()
            .filter_map(Option::as_ref)
            .filter(|e| e.pos >= min_pos && e.pos <= max_pos)
            .collect();
        out.sort_by_key(|e| e.pos);
        out
    }

    /// Returns the count of currently populated ring slots (`<= capacity`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Odd/even streaming partial state for `ratio = 2` FP32 compressor (`L2/8/14`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompressorPartialState {
    pub kv_state: Option<(Vec<f32>, Vec<f32>)>,
    pub score_state: Option<f32>,
    pub pending_pos: Option<usize>,
}

/// Single compressed KV entry quantized in `FP4 G=16 E4M3`.
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedKvEntry {
    pub compressed_idx: usize,
    pub end_pos: usize,
    pub k_fp4: QuantizedActivation,
    pub v_fp4: QuantizedActivation,
}

/// Compressed KV cache storing `FP4 G=16 E4M3` entries plus odd/even `ratio = 2` partial state.
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedKvCache {
    pub ratio: usize,
    pub kv_dim: usize,
    pub partial: CompressorPartialState,
    pub entries: Vec<CompressedKvEntry>,
}

impl CompressedKvCache {
    #[must_use]
    pub fn new(ratio: usize, kv_dim: usize) -> Self {
        Self {
            ratio: ratio.max(1),
            kv_dim,
            partial: CompressorPartialState::default(),
            entries: Vec::new(),
        }
    }

    /// Number of committed compressed KV entries (`compress_lens`).
    #[must_use]
    pub fn compress_len(&self) -> usize {
        self.entries.len()
    }

    /// Feeds one **unrotated** token `(k, v)` into either the `ratio = 2` FP32 `wgate` compressor
    /// (`L2/8/14`) or the `ratio = 1` BF16 gate-free compressor (`L20`), returning `Ok(true)` when a
    /// compressed entry is emitted.
    pub fn push_token(
        &mut self,
        pos: usize,
        k: &[f32],
        v: &[f32],
        wgate: Option<&[f32]>,
        cancel: &CancelToken,
    ) -> CoreResult<bool> {
        Ok(self
            .push_token_with_rope(pos, k, v, wgate, None, cancel)?
            .is_some())
    }

    /// Feeds one **unrotated** token `(k, v)` into the compressor (`A3-C2`):
    /// - `ratio = 1` (`L20`, BF16, no `wgate`): BF16-rounds `(k, v)`, optionally applies forward RoPE
    ///   to `k` at `pos`, quantizes to `FP4 G=16 E4M3`, and returns `Ok(Some(pos))`.
    /// - `ratio = 2` (`L2/8/14`, FP32 with `wgate`): pools UNROTATED `(k_prev, k_cur)` and
    ///   `(v_prev, v_cur)` BEFORE RoPE, applies post-pool unit `RMSNorm`, applies forward RoPE to
    ///   pooled `k` at **group-start position `2j`** (`pending_pos`, NOT `2j+1`), quantizes to
    ///   `FP4 G=16 E4M3`, and returns `Ok(Some(group_start_pos))`.
    pub fn push_token_with_rope(
        &mut self,
        pos: usize,
        k: &[f32],
        v: &[f32],
        wgate: Option<&[f32]>,
        rope: Option<(usize, Ds41RopeConfig)>,
        cancel: &CancelToken,
    ) -> CoreResult<Option<usize>> {
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CompressedKvCache::push_token",
                "k/v length mismatch",
            ));
        }
        if self.ratio == 1 {
            // L20: ratio=1 BF16 compressor WITHOUT wgate!
            if wgate.is_some() {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "CompressedKvCache::push_token",
                    "ratio=1 L20 compressor must NOT supply wgate",
                ));
            }
            let mut k_bf16: Vec<f32> = k.iter().map(|&x| round_bf16_f32(x)).collect();
            let v_bf16: Vec<f32> = v.iter().map(|&x| round_bf16_f32(x)).collect();
            if let Some((rdim, rcfg)) = rope {
                apply_rope_tail(&mut k_bf16, pos, rdim, rcfg, false)?;
            }
            let k_fp4 = activation_quantize(
                &k_bf16,
                1,
                self.kv_dim,
                ActQuantMode::Fp4E2M1G16E4M3,
                cancel,
            )?;
            let v_fp4 = activation_quantize(
                &v_bf16,
                1,
                self.kv_dim,
                ActQuantMode::Fp4E2M1G16E4M3,
                cancel,
            )?;
            let idx = self.entries.len();
            self.entries.push(CompressedKvEntry {
                compressed_idx: idx,
                end_pos: pos,
                k_fp4,
                v_fp4,
            });
            return Ok(Some(pos));
        }

        // L2/8/14: ratio=2 FP32 compressor WITH wgate (pool unrotated KV BEFORE RoPE + post-pool RMSNorm).
        let wg = wgate.ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "CompressedKvCache::push_token",
                "ratio=2 FP32 compressor requires wgate weights",
            )
        })?;
        if wg.len() != self.kv_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CompressedKvCache::push_token",
                format!("wgate len {} != kv_dim {}", wg.len(), self.kv_dim),
            ));
        }
        let score_cur: f32 = k
            .iter()
            .zip(wg.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>() as f32;
        if !score_cur.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "CompressedKvCache::push_token",
                "non-finite compressor gate score",
            ));
        }

        match self.partial.kv_state.take() {
            None => {
                self.partial.kv_state = Some((k.to_vec(), v.to_vec()));
                self.partial.score_state = Some(score_cur);
                self.partial.pending_pos = Some(pos);
                Ok(None)
            }
            Some((k_prev, v_prev)) => {
                let s_prev = self.partial.score_state.take().unwrap_or(0.0);
                let group_start_pos = self.partial.pending_pos.take().unwrap_or(pos);
                let m = f64::from(s_prev).max(f64::from(score_cur));
                let e0 = (f64::from(s_prev) - m).exp();
                let e1 = (f64::from(score_cur) - m).exp();
                let denom = e0 + e1;
                let w0 = e0 / denom;
                let w1 = e1 / denom;

                let mut k_comp = vec![0.0_f32; self.kv_dim];
                let mut v_comp = vec![0.0_f32; self.kv_dim];
                for d in 0..self.kv_dim {
                    k_comp[d] = (w0 * f64::from(k_prev[d]) + w1 * f64::from(k[d])) as f32;
                    v_comp[d] = (w0 * f64::from(v_prev[d]) + w1 * f64::from(v[d])) as f32;
                }
                // Post-pool RMSNorm on compressed K/V before RoPE (DS.3 #3, A3-C2).
                rms_norm_inplace(&mut k_comp);
                rms_norm_inplace(&mut v_comp);
                if let Some((rdim, rcfg)) = rope {
                    apply_rope_tail(&mut k_comp, group_start_pos, rdim, rcfg, false)?;
                }
                let k_fp4 = activation_quantize(
                    &k_comp,
                    1,
                    self.kv_dim,
                    ActQuantMode::Fp4E2M1G16E4M3,
                    cancel,
                )?;
                let v_fp4 = activation_quantize(
                    &v_comp,
                    1,
                    self.kv_dim,
                    ActQuantMode::Fp4E2M1G16E4M3,
                    cancel,
                )?;
                let idx = self.entries.len();
                self.entries.push(CompressedKvEntry {
                    compressed_idx: idx,
                    end_pos: pos,
                    k_fp4,
                    v_fp4,
                });
                Ok(Some(group_start_pos))
            }
        }
    }
}

fn rms_norm_inplace(v: &mut [f32]) {
    if v.is_empty() {
        return;
    }
    let mean_sq = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / (v.len() as f64);
    let inv = (mean_sq + 1e-6_f64).sqrt().recip();
    for x in v.iter_mut() {
        *x = (f64::from(*x) * inv) as f32;
    }
}

/// Indexer key cache dynamically quantized in `FP4 G=32 UE8M0` for `ReLU(q*k) * u` scoring.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexKCache {
    pub index_dim: usize,
    pub keys_fp4: Vec<QuantizedActivation>,
}

impl IndexKCache {
    #[must_use]
    pub fn new(index_dim: usize) -> Self {
        Self {
            index_dim,
            keys_fp4: Vec::new(),
        }
    }

    pub fn push(&mut self, k_idx: &[f32], cancel: &CancelToken) -> CoreResult<()> {
        if k_idx.len() != self.index_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "IndexKCache::push",
                format!(
                    "index_k len {} != index_dim {}",
                    k_idx.len(),
                    self.index_dim
                ),
            ));
        }
        let q = activation_quantize(
            k_idx,
            1,
            self.index_dim,
            ActQuantMode::Fp4E2M1G32Ue8m0,
            cancel,
        )?;
        self.keys_fp4.push(q);
        Ok(())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.keys_fp4.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys_fp4.is_empty()
    }

    /// Scores compressed KV blocks using quantized `FP4 G=32 UE8M0` `ReLU(q*k) * u`,
    /// forces the newest visible block `(compress_lens - 1) / block_size` to `+inf`, and
    /// selects up to `top_k_blocks` sorted block indices.
    pub fn select_topk_blocks(
        &self,
        index_q: &[f32],
        head_u_weights: &[f32],
        compress_lens: usize,
        block_size: usize,
        top_k_blocks: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Vec<usize>> {
        if compress_lens == 0 || self.keys_fp4.is_empty() || top_k_blocks == 0 {
            return Ok(Vec::new());
        }
        if block_size == 0 || head_u_weights.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "IndexKCache::select_topk_blocks",
                "block_size and head_u_weights must be non-empty",
            ));
        }
        let n_heads = head_u_weights.len();
        if index_q.len() != n_heads * self.index_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "IndexKCache::select_topk_blocks",
                format!(
                    "index_q len {} != n_heads({n_heads}) * index_dim({})",
                    index_q.len(),
                    self.index_dim
                ),
            ));
        }

        // Dynamically quantize index_q to FP4 G=32 UE8M0 per head, then dequantize to match quantized math.
        let mut q_deq = vec![0.0_f32; index_q.len()];
        for h in 0..n_heads {
            let slice = &index_q[h * self.index_dim..(h + 1) * self.index_dim];
            let q_fp4 = activation_quantize(
                slice,
                1,
                self.index_dim,
                ActQuantMode::Fp4E2M1G32Ue8m0,
                cancel,
            )?;
            dequantize_activation_row(
                &q_fp4,
                0,
                &mut q_deq[h * self.index_dim..(h + 1) * self.index_dim],
            )?;
        }

        let visible_len = compress_lens.min(self.keys_fp4.len());
        let num_blocks = visible_len.div_ceil(block_size);
        let newest_block = (visible_len - 1) / block_size;
        let mut block_scores = vec![f64::NEG_INFINITY; num_blocks];
        let mut k_buf = vec![0.0_f32; self.index_dim];

        for t in 0..visible_len {
            dequantize_activation_row(&self.keys_fp4[t], 0, &mut k_buf)?;
            let mut token_score = 0.0_f64;
            for (h, &u_h) in head_u_weights.iter().enumerate() {
                let q_h = &q_deq[h * self.index_dim..(h + 1) * self.index_dim];
                let mut dot = 0.0_f64;
                for d in 0..self.index_dim {
                    dot += f64::from(q_h[d]) * f64::from(k_buf[d]);
                }
                token_score += dot.max(0.0) * f64::from(u_h);
            }
            let b = t / block_size;
            if token_score > block_scores[b] {
                block_scores[b] = token_score;
            }
        }
        // Normative DS.3 #3 rule: newest visible block `(compress_lens - 1) / 8` is forced to +inf.
        block_scores[newest_block] = f64::INFINITY;

        let mut ranked: Vec<(usize, f64)> = block_scores.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = top_k_blocks.min(ranked.len());
        let mut chosen: Vec<usize> = ranked[..take].iter().map(|&(idx, _)| idx).collect();
        chosen.sort_unstable();
        Ok(chosen)
    }

    /// Direct per-entry scoring (`L2/8/14`, `DS.3` #3, `A3-C1`): scores every visible compressed
    /// entry `0..compress_lens` directly without block-8 pooling and without forcing newest block to
    /// `+inf`, selecting up to `top_k_entries` sorted entry indices.
    pub fn select_topk_entries_direct(
        &self,
        index_q: &[f32],
        head_u_weights: &[f32],
        compress_lens: usize,
        top_k_entries: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Vec<usize>> {
        if compress_lens == 0 || self.keys_fp4.is_empty() || top_k_entries == 0 {
            return Ok(Vec::new());
        }
        let visible_len = compress_lens.min(self.keys_fp4.len());
        let all_candidates: Vec<usize> = (0..visible_len).collect();
        self.score_candidate_entry_indices(
            index_q,
            head_u_weights,
            &all_candidates,
            top_k_entries,
            cancel,
        )
    }

    /// Secondary indexer refinement (`L24/28/32/36`, `DS.3` #3, `A3-C1`): re-scores `L20`'s cached
    /// `index_k` entries belonging to `L20`'s `candidate_blocks` using this layer's own `index_q`
    /// and `head_u_weights` (`ReLU(q*k) * u`) to select refined `top_k_entries` entry indices.
    #[allow(clippy::too_many_arguments)]
    pub fn rescore_candidate_blocks(
        &self,
        index_q: &[f32],
        head_u_weights: &[f32],
        compress_lens: usize,
        candidate_blocks: &[usize],
        block_size: usize,
        top_k_entries: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Vec<usize>> {
        if compress_lens == 0
            || self.keys_fp4.is_empty()
            || candidate_blocks.is_empty()
            || top_k_entries == 0
        {
            return Ok(Vec::new());
        }
        if block_size == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "IndexKCache::rescore_candidate_blocks",
                "block_size must be >= 1",
            ));
        }
        let visible_len = compress_lens.min(self.keys_fp4.len());
        let mut cand_entries = Vec::new();
        for &blk in candidate_blocks {
            let start = blk.saturating_mul(block_size);
            if start >= visible_len {
                continue;
            }
            let end = start.saturating_add(block_size).min(visible_len);
            cand_entries.extend(start..end);
        }
        cand_entries.sort_unstable();
        cand_entries.dedup();
        self.score_candidate_entry_indices(
            index_q,
            head_u_weights,
            &cand_entries,
            top_k_entries,
            cancel,
        )
    }

    fn score_candidate_entry_indices(
        &self,
        index_q: &[f32],
        head_u_weights: &[f32],
        candidate_entries: &[usize],
        top_k_entries: usize,
        cancel: &CancelToken,
    ) -> CoreResult<Vec<usize>> {
        if candidate_entries.is_empty() || top_k_entries == 0 {
            return Ok(Vec::new());
        }
        if head_u_weights.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "IndexKCache::score_candidate_entry_indices",
                "head_u_weights must be non-empty",
            ));
        }
        let n_heads = head_u_weights.len();
        if index_q.len() != n_heads * self.index_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "IndexKCache::score_candidate_entry_indices",
                format!(
                    "index_q len {} != n_heads({n_heads}) * index_dim({})",
                    index_q.len(),
                    self.index_dim
                ),
            ));
        }
        let mut q_deq = vec![0.0_f32; index_q.len()];
        for h in 0..n_heads {
            let slice = &index_q[h * self.index_dim..(h + 1) * self.index_dim];
            let q_fp4 = activation_quantize(
                slice,
                1,
                self.index_dim,
                ActQuantMode::Fp4E2M1G32Ue8m0,
                cancel,
            )?;
            dequantize_activation_row(
                &q_fp4,
                0,
                &mut q_deq[h * self.index_dim..(h + 1) * self.index_dim],
            )?;
        }

        let mut ranked = Vec::with_capacity(candidate_entries.len());
        let mut k_buf = vec![0.0_f32; self.index_dim];
        for &t in candidate_entries {
            if t >= self.keys_fp4.len() {
                continue;
            }
            dequantize_activation_row(&self.keys_fp4[t], 0, &mut k_buf)?;
            let mut token_score = 0.0_f64;
            for (h, &u_h) in head_u_weights.iter().enumerate() {
                let q_h = &q_deq[h * self.index_dim..(h + 1) * self.index_dim];
                let mut dot = 0.0_f64;
                for d in 0..self.index_dim {
                    dot += f64::from(q_h[d]) * f64::from(k_buf[d]);
                }
                token_score += dot.max(0.0) * f64::from(u_h);
            }
            ranked.push((t, token_score));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let take = top_k_entries.min(ranked.len());
        let mut chosen: Vec<usize> = ranked[..take].iter().map(|&(idx, _)| idx).collect();
        chosen.sort_unstable();
        Ok(chosen)
    }
}

/// Explicit associative online-softmax chunk summary `(max_score, norm_sum, weighted_val)`
/// supporting empty chunks and single-sink finalization after all chunks merge (`D09A`).
#[derive(Clone, Debug, PartialEq)]
pub struct OnlineSoftmaxChunkSummary {
    pub head_dim: usize,
    pub is_empty: bool,
    pub visible_count: usize,
    pub max_score: f64,
    pub norm_sum: f64,
    pub weighted_val: Vec<f64>,
}

impl OnlineSoftmaxChunkSummary {
    /// Creates an explicit empty chunk summary (identity element under [`Self::merge`]).
    #[must_use]
    pub fn empty(head_dim: usize) -> Self {
        Self {
            head_dim,
            is_empty: true,
            visible_count: 0,
            max_score: DS41_ONLINE_SOFTMAX_INIT_MAX,
            norm_sum: 0.0,
            weighted_val: vec![0.0_f64; head_dim],
        }
    }

    /// Summarizes one chunk of `(key, value)` rows against `q_head`, validating per-row dimensions
    /// and finiteness before accumulating.
    pub fn summarize_chunk(
        q_head: &[f32],
        keys_and_values: &[(&[f32], &[f32])],
    ) -> CoreResult<Self> {
        if q_head.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "OnlineSoftmaxChunkSummary::summarize_chunk",
                "q_head must be non-empty",
            ));
        }
        if q_head.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "OnlineSoftmaxChunkSummary::summarize_chunk",
                "non-finite query rejected",
            ));
        }
        let head_dim = q_head.len();
        if keys_and_values.is_empty() {
            return Ok(Self::empty(head_dim));
        }
        let inv_sqrt_d = (head_dim as f64).sqrt().recip();
        let mut m_h = f64::NEG_INFINITY;
        let mut l_h = 0.0_f64;
        let mut acc = vec![0.0_f64; head_dim];

        for &(k_vec, v_vec) in keys_and_values {
            if k_vec.len() != head_dim || v_vec.len() != head_dim {
                return Err(CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "OnlineSoftmaxChunkSummary::summarize_chunk",
                    "key/value head_dim mismatch",
                ));
            }
            if k_vec.iter().any(|v| !v.is_finite()) || v_vec.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "OnlineSoftmaxChunkSummary::summarize_chunk",
                    "non-finite key or value row rejected",
                ));
            }
            let mut dot = 0.0_f64;
            for d in 0..head_dim {
                dot += f64::from(q_head[d]) * f64::from(k_vec[d]);
            }
            let score = dot * inv_sqrt_d;
            if !score.is_finite() {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "OnlineSoftmaxChunkSummary::summarize_chunk",
                    "non-finite attention score rejected",
                ));
            }
            let m_new = if m_h.is_finite() {
                m_h.max(score)
            } else {
                score
            };
            let alpha = if m_h.is_finite() {
                (m_h - m_new).exp()
            } else {
                0.0
            };
            let p = (score - m_new).exp();
            l_h = l_h * alpha + p;
            for d in 0..head_dim {
                acc[d] = acc[d] * alpha + p * f64::from(v_vec[d]);
            }
            m_h = m_new;
        }

        Ok(Self {
            head_dim,
            is_empty: false,
            visible_count: keys_and_values.len(),
            max_score: m_h,
            norm_sum: l_h,
            weighted_val: acc,
        })
    }

    /// Associatively merges two chunk summaries by rescaling both to their common max (`D09A`).
    pub fn merge(&self, other: &Self) -> CoreResult<Self> {
        if self.head_dim != other.head_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "OnlineSoftmaxChunkSummary::merge",
                "chunk summary head_dim mismatch",
            ));
        }
        if self.is_empty {
            return Ok(other.clone());
        }
        if other.is_empty {
            return Ok(self.clone());
        }
        let m_common = self.max_score.max(other.max_score);
        let a_scale = (self.max_score - m_common).exp();
        let b_scale = (other.max_score - m_common).exp();
        let mut weighted_val = vec![0.0_f64; self.head_dim];
        for d in 0..self.head_dim {
            weighted_val[d] = self.weighted_val[d] * a_scale + other.weighted_val[d] * b_scale;
        }
        Ok(Self {
            head_dim: self.head_dim,
            is_empty: false,
            visible_count: self.visible_count.saturating_add(other.visible_count),
            max_score: m_common,
            norm_sum: self.norm_sum * a_scale + other.norm_sum * b_scale,
            weighted_val,
        })
    }

    /// Finalizes the merged summary applying `attn_sink_h` **strictly ONCE** (`D09A`).
    /// When the merged summary is empty and `attn_sink_h` is finite, returns an all-zero head output.
    pub fn finalize_with_single_sink(&self, attn_sink_h: f32) -> CoreResult<Vec<f32>> {
        if !attn_sink_h.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "OnlineSoftmaxChunkSummary::finalize_with_single_sink",
                "non-finite attn_sink_h rejected",
            ));
        }
        if self.is_empty {
            return Ok(vec![0.0_f32; self.head_dim]);
        }
        let sink = f64::from(attn_sink_h);
        let m_h = self.max_score;
        let l_h = self.norm_sum;
        let mut out = vec![0.0_f32; self.head_dim];
        if m_h >= sink {
            let denom = l_h + (sink - m_h).exp();
            for d in 0..self.head_dim {
                out[d] = (self.weighted_val[d] / denom) as f32;
            }
        } else {
            let scale = (m_h - sink).exp();
            let denom = l_h * scale + 1.0;
            for d in 0..self.head_dim {
                out[d] = (self.weighted_val[d] * scale / denom) as f32;
            }
        }
        Ok(out)
    }
}

/// Online softmax attention over a stream of `(key, value)` vectors initialized at
/// `scores_max = -1e30` with single `exp(attn_sink_h - m_h)` denominator term (`DS.3` #4, `D09A`).
pub fn online_softmax_sparse_attn_head(
    q_head: &[f32],
    keys_and_values: &[(&[f32], &[f32])],
    attn_sink_h: f32,
) -> CoreResult<Vec<f32>> {
    if !attn_sink_h.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "online_softmax_sparse_attn_head",
            "non-finite attn_sink_h rejected",
        ));
    }
    let summary = OnlineSoftmaxChunkSummary::summarize_chunk(q_head, keys_and_values)?;
    summary.finalize_with_single_sink(attn_sink_h)
}

/// Applies conjugate inverse RoPE (`inverse = true`) on the last `rope_dim` dims of every head's
/// `sparse_attn` output, dynamically quantizes with `FP8 G=32 UE8M0`, and runs 8-group
/// block-diagonal `wo_a` einsum -> `wo_b` (`DS.3` #4).
#[allow(clippy::too_many_arguments)]
pub fn ds41_attend_output_project(
    sparse_attn_out: &[f32],
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    rope_cfg: Ds41RopeConfig,
    wo_a_groups: &[Vec<f32>],
    group_mid_dim: usize,
    wo_b: &[f32],
    hidden_dim: usize,
    cancel: &CancelToken,
) -> CoreResult<Vec<f32>> {
    let total_attn = num_heads * head_dim;
    if sparse_attn_out.len() != total_attn || wo_a_groups.len() != DS41_WO_A_GROUPS {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds41_attend_output_project",
            "sparse_attn_out shape or wo_a group count (!= 8) mismatch",
        ));
    }
    if !total_attn.is_multiple_of(DS41_WO_A_GROUPS) || group_mid_dim == 0 || hidden_dim == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds41_attend_output_project",
            "total_attn must be divisible by 8 with positive group_mid_dim and hidden_dim",
        ));
    }
    let group_in_dim = total_attn / DS41_WO_A_GROUPS;
    let total_mid = DS41_WO_A_GROUPS * group_mid_dim;
    if wo_b.len() != hidden_dim * total_mid {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds41_attend_output_project",
            format!(
                "wo_b len {} != hidden_dim({hidden_dim}) * total_mid({total_mid})",
                wo_b.len()
            ),
        ));
    }

    // 1. Conjugate inverse RoPE (`inverse = true`) on the last `rope_dim` dims of each head.
    let mut unrotated = sparse_attn_out.to_vec();
    for h in 0..num_heads {
        apply_rope_tail(
            &mut unrotated[h * head_dim..(h + 1) * head_dim],
            pos,
            rope_dim,
            rope_cfg,
            true,
        )?;
    }

    // 2. Dynamic `act_quant(FP8, G=32, UE8M0)` before 8-group block-diagonal `wo_a`.
    let act_fp8 = activation_quantize(
        &unrotated,
        1,
        total_attn,
        ActQuantMode::Fp8E4M3G32Ue8m0,
        cancel,
    )?;
    let mut act_deq = vec![0.0_f32; total_attn];
    dequantize_activation_row(&act_fp8, 0, &mut act_deq)?;

    // 3. 8-group block-diagonal `wo_a` einsum (strictly zero cross-group leakage!).
    let mut mid = vec![0.0_f32; total_mid];
    for (g, w_g) in wo_a_groups.iter().enumerate() {
        if w_g.len() != group_mid_dim * group_in_dim {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ds41_attend_output_project",
                format!("wo_a group {g} len mismatch"),
            ));
        }
        let x_g = &act_deq[g * group_in_dim..(g + 1) * group_in_dim];
        let m_g = &mut mid[g * group_mid_dim..(g + 1) * group_mid_dim];
        for r in 0..group_mid_dim {
            let row = &w_g[r * group_in_dim..(r + 1) * group_in_dim];
            let mut acc = 0.0_f64;
            for c in 0..group_in_dim {
                acc += f64::from(row[c]) * f64::from(x_g[c]);
            }
            m_g[r] = acc as f32;
        }
    }

    // 3b. Dynamic `act_quant(FP8, G=32, UE8M0)` before `wo_b` (DS.3 #4, A3-M2).
    let mid_fp8 = activation_quantize(&mid, 1, total_mid, ActQuantMode::Fp8E4M3G32Ue8m0, cancel)?;
    let mut mid_deq = vec![0.0_f32; total_mid];
    dequantize_activation_row(&mid_fp8, 0, &mut mid_deq)?;

    // 4. Final `wo_b` projection `[hidden_dim, 8 * group_mid_dim]`.
    let mut out = vec![0.0_f32; hidden_dim];
    for r in 0..hidden_dim {
        let row = &wo_b[r * total_mid..(r + 1) * total_mid];
        let mut acc = 0.0_f64;
        for c in 0..total_mid {
            acc += f64::from(row[c]) * f64::from(mid_deq[c]);
        }
        out[r] = acc as f32;
    }
    Ok(out)
}

/// Complete isolated DeepSeek-V4.1 per-session state (`Q61`, `Q69`, `Q77`).
///
/// Holds all 40 `window_kv` rings, 4 `compress_kv` caches + odd/even `CompressorPartialState`,
/// 4 `index_k` caches, 3 `mtp_window_kv` rings, `NgramHashState`, cached per-producer candidate
/// block lists, and the logical sequence `position` cursor.
#[derive(Clone, Debug, PartialEq)]
pub struct DsSessionState {
    pub session_id: u64,
    pub position: usize,
    pub window_kv: Vec<WindowKvRingCache>,
    pub compress_kv: BTreeMap<usize, CompressedKvCache>,
    pub index_k: BTreeMap<usize, IndexKCache>,
    /// Per-(producer_layer, token_pos) top-K candidate blocks (`L20` top-2048 blocks).
    pub topk_blocks_by_pos: BTreeMap<(usize, usize), Vec<usize>>,
    pub last_topk_blocks: BTreeMap<usize, Vec<usize>>,
    /// Per-(producer_layer, token_pos) direct/refined top-K compressed entry indices (`L2/8/14` & `L24/28/32/36`, `A3-C1`).
    pub topk_entries_by_pos: BTreeMap<(usize, usize), Vec<usize>>,
    pub last_topk_entries: BTreeMap<usize, Vec<usize>>,
    pub ngram_state: NgramHashState,
    pub mtp_window_kv: Vec<WindowKvRingCache>,
}

/// Deep atomic snapshot of [`DsSessionState`] for exact speculative rollback (`draft.verify_commit.v1`).
#[derive(Clone, Debug, PartialEq)]
pub struct DsSessionSnapshot {
    pub state: DsSessionState,
}

impl DsSessionState {
    /// Creates a clean canonical 40-layer DS V4.1 session state (`40` window rings, `4` compress KV
    /// caches at `L2/8/14/20`, `4` index K caches at `L2/8/14/20`, `3` MTP window rings).
    #[must_use]
    pub fn new_canonical(
        session_id: u64,
        kv_dim: usize,
        index_dim: usize,
        mtp_kv_dim: usize,
        compressed_pad_id: u32,
    ) -> Self {
        Self::new_custom(
            session_id,
            DS41_NUM_LAYERS,
            DS41_WINDOW_SIZE,
            kv_dim,
            index_dim,
            mtp_kv_dim,
            &[(2, 2), (8, 2), (14, 2), (20, 1)],
            compressed_pad_id,
        )
    }

    /// Creates a configurable session state (canonical 40-layer or compact multi-layer for tests).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new_custom(
        session_id: u64,
        num_layers: usize,
        window_size: usize,
        kv_dim: usize,
        index_dim: usize,
        mtp_kv_dim: usize,
        producers: &[(usize, usize)],
        compressed_pad_id: u32,
    ) -> Self {
        let window_kv = (0..num_layers)
            .map(|_| WindowKvRingCache::new(window_size, kv_dim))
            .collect();
        let mut compress_kv = BTreeMap::new();
        let mut index_k = BTreeMap::new();
        for &(layer, ratio) in producers {
            if layer < num_layers {
                compress_kv.insert(layer, CompressedKvCache::new(ratio, kv_dim));
                index_k.insert(layer, IndexKCache::new(index_dim));
            }
        }
        let mtp_window_kv = (0..3)
            .map(|_| WindowKvRingCache::new(window_size, mtp_kv_dim))
            .collect();
        Self {
            session_id,
            position: 0,
            window_kv,
            compress_kv,
            index_k,
            topk_blocks_by_pos: BTreeMap::new(),
            last_topk_blocks: BTreeMap::new(),
            topk_entries_by_pos: BTreeMap::new(),
            last_topk_entries: BTreeMap::new(),
            ngram_state: NgramHashState::new(compressed_pad_id),
            mtp_window_kv,
        }
    }

    /// Forks this session into a completely isolated child session with `new_session_id`.
    #[must_use]
    pub fn fork(&self, new_session_id: u64) -> Self {
        let mut cloned = self.clone();
        cloned.session_id = new_session_id;
        cloned
    }

    /// Captures an atomic rollback snapshot of all 40 `window_kv`, 4 `compress_kv` + partial state,
    /// 4 `index_k`, 3 `mtp_window_kv`, `ngram_state`, and `position`.
    #[must_use]
    pub fn snapshot(&self) -> DsSessionSnapshot {
        DsSessionSnapshot {
            state: self.clone(),
        }
    }

    /// Atomically restores every cache, partial compressor state, n-gram state, and cursor from `snap`.
    pub fn rollback(&mut self, snap: &DsSessionSnapshot) -> CoreResult<()> {
        if snap.state.session_id != self.session_id {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "DsSessionState::rollback",
                format!(
                    "snapshot session_id {} != active session_id {}",
                    snap.state.session_id, self.session_id
                ),
            ));
        }
        *self = snap.state.clone();
        Ok(())
    }
}

/// Per-layer weights for executing one heterogeneous DS V4.1 attention layer (`ds.attend.v1`).
#[derive(Clone, Debug)]
pub struct Ds41AttendLayerWeights {
    pub layer_idx: usize,
    pub class: Ds41AttentionClass,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub index_dim: usize,
    pub index_heads: usize,
    pub block_size: usize,
    pub top_k_blocks: usize,
    pub attn_sink: Vec<f32>,
    /// Present ONLY for `CompressorRatio2Producer` (`L2/8/14`); MUST be `None` for `L20` and `L24/28/32/36`.
    pub wgate: Option<Vec<f32>>,
    /// Present for `L2/8/14/20` (full indexer); `None` for `L0/1` and `L24/28/32/36` (which reuse `L20`).
    pub indexer_u: Option<Vec<f32>>,
    pub wo_a_groups: Vec<Vec<f32>>,
    pub group_mid_dim: usize,
    pub wo_b: Vec<f32>,
    pub hidden_dim: usize,
}

impl Ds41AttendLayerWeights {
    /// Validates structural class invariants (e.g. `L20` has no `wgate`, `L24/28/32/36` have no compressor).
    pub fn validate(&self) -> CoreResult<()> {
        if self.attn_sink.len() != self.num_heads {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "Ds41AttendLayerWeights::validate",
                "attn_sink len != num_heads",
            ));
        }
        match self.class {
            Ds41AttentionClass::CompressorRatio2Producer => {
                if self.wgate.is_none() || self.indexer_u.is_none() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41AttendLayerWeights::validate",
                        "L2/8/14 ratio=2 producer requires wgate and indexer_u",
                    ));
                }
            }
            Ds41AttentionClass::CompressorRatio1Producer => {
                if self.wgate.is_some() {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "Ds41AttendLayerWeights::validate",
                        "L20 ratio=1 BF16 compressor must NOT define wgate",
                    ));
                }
                if self.indexer_u.is_none() {
                    return Err(CoreError::quant(
                        QuantErrorCode::ClosureIncomplete,
                        "Ds41AttendLayerWeights::validate",
                        "L20 requires full indexer_u weights",
                    ));
                }
            }
            Ds41AttentionClass::ReuseL20IndexProducer => {
                if self.wgate.is_some() {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "Ds41AttendLayerWeights::validate",
                        "L24/28/32/36 must NOT define compressor wgate",
                    ));
                }
            }
            Ds41AttentionClass::SwaOnly | Ds41AttentionClass::Consumer { .. } => {}
        }
        Ok(())
    }
}

/// Per-token pre-projected `(q, k, v, index_q, index_k)` inputs to [`ds41_attend_step_chunk`].
#[derive(Clone, Debug)]
pub struct Ds41AttendTokenInputs {
    /// `[num_heads * head_dim]`
    pub q: Vec<f32>,
    /// `[head_dim]` (single KV head or shared latent K)
    pub k: Vec<f32>,
    /// `[head_dim]`
    pub v: Vec<f32>,
    /// Optional `[index_heads * index_dim]` for indexer producers (`L2/8/14/20` and `L24/28/32/36`).
    pub index_q: Option<Vec<f32>>,
    /// Optional `[index_dim]` for full indexer key producers (`L2/8/14/20` ONLY; `None` for `L24/28/32/36`).
    pub index_k: Option<Vec<f32>>,
}

/// Executes a causal chunk of `tokens.len()` tokens starting at `start_pos` through one DS V4.1
/// heterogeneous attention layer (`ds.attend.v1`), mutating ONLY the isolated [`DsSessionState`].
///
/// Guarantees exact parity between full prefill, arbitrary odd/even chunked prefill (crossing
/// `ratio = 2` and `block_size = 8` boundaries), token-by-token decode, and prefix fork!
pub fn ds41_attend_step_chunk(
    weights: &Ds41AttendLayerWeights,
    session: &mut DsSessionState,
    tokens: &[Ds41AttendTokenInputs],
    start_pos: usize,
    cancel: &CancelToken,
) -> CoreResult<Vec<Vec<f32>>> {
    cancel.check("ds.attend.v1")?;
    weights.validate()?;
    let layer = weights.layer_idx;
    if layer >= session.window_kv.len() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ds.attend.v1",
            format!(
                "layer {layer} out of range for session with {} layers",
                session.window_kv.len()
            ),
        ));
    }
    let rope_cfg = ds41_layer_rope_config(layer);
    let mut outputs = Vec::with_capacity(tokens.len());

    for (offset, tok) in tokens.iter().enumerate() {
        cancel.check("ds.attend.v1")?;
        let pos = start_pos + offset;
        if tok.q.len() != weights.num_heads * weights.head_dim
            || tok.k.len() != weights.head_dim
            || tok.v.len() != weights.head_dim
        {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "ds.attend.v1",
                "q/k/v input dimension mismatch",
            ));
        }

        // Apply forward RoPE to trailing `rope_dim` dims of Q and K.
        let mut q_rot = tok.q.clone();
        for h in 0..weights.num_heads {
            apply_rope_tail(
                &mut q_rot[h * weights.head_dim..(h + 1) * weights.head_dim],
                pos,
                weights.rope_dim,
                rope_cfg,
                false,
            )?;
        }
        let mut k_rot = tok.k.clone();
        apply_rope_tail(&mut k_rot, pos, weights.rope_dim, rope_cfg, false)?;

        // 1. Always push into this layer's 128-slot FP8 G=32 UE8M0 window ring.
        session.window_kv[layer].push(pos, &k_rot, &tok.v, cancel)?;

        // 2. Class-specific compressor & indexer updates (`A3-C1`, `A3-C2`).
        enum SelectedKvSpan {
            None,
            Blocks {
                src_layer: usize,
                blocks: Vec<usize>,
            },
            Entries {
                src_layer: usize,
                entries: Vec<usize>,
            },
        }
        let selected_kv = match weights.class {
            Ds41AttentionClass::SwaOnly => SelectedKvSpan::None,
            Ds41AttentionClass::CompressorRatio2Producer => {
                // L2/8/14: pool UNROTATED KV before RoPE + post-pool RMSNorm + rotate compressed K
                // and index_k at group-start position `2j` (NOT `2j+1`!), then direct top-K entries
                // without block-8 pooling or newest-block +inf (`A3-C1`, `A3-C2`).
                let emitted_start_pos = {
                    let comp = session.compress_kv.get_mut(&layer).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("missing CompressedKvCache for producer layer {layer}"),
                        )
                    })?;
                    comp.push_token_with_rope(
                        pos,
                        &tok.k,
                        &tok.v,
                        weights.wgate.as_deref(),
                        Some((weights.rope_dim, rope_cfg)),
                        cancel,
                    )?
                };
                if let Some(group_start_pos) = emitted_start_pos {
                    let idx_k = tok.index_k.as_deref().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("producer layer {layer} requires index_k on compressed step"),
                        )
                    })?;
                    let mut idx_k_rot = idx_k.to_vec();
                    let rdim = weights.rope_dim.min(weights.index_dim);
                    apply_rope_tail(&mut idx_k_rot, group_start_pos, rdim, rope_cfg, false)?;
                    let cache = session.index_k.get_mut(&layer).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("missing IndexKCache for producer layer {layer}"),
                        )
                    })?;
                    cache.push(&idx_k_rot, cancel)?;
                }
                let compress_lens = session
                    .compress_kv
                    .get(&layer)
                    .map_or(0, CompressedKvCache::compress_len);
                let topk_entries = if compress_lens > 0 {
                    let iq = tok.index_q.as_deref().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("producer layer {layer} requires index_q"),
                        )
                    })?;
                    let u = weights.indexer_u.as_deref().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("producer layer {layer} requires indexer_u"),
                        )
                    })?;
                    let mut iq_rot = iq.to_vec();
                    let rdim = weights.rope_dim.min(weights.index_dim);
                    for h in 0..weights.index_heads {
                        apply_rope_tail(
                            &mut iq_rot[h * weights.index_dim..(h + 1) * weights.index_dim],
                            pos,
                            rdim,
                            rope_cfg,
                            false,
                        )?;
                    }
                    let idx_cache = session.index_k.get(&layer).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            "missing IndexKCache",
                        )
                    })?;
                    let max_entries = weights
                        .top_k_blocks
                        .saturating_mul(weights.block_size.max(1));
                    idx_cache.select_topk_entries_direct(
                        &iq_rot,
                        u,
                        compress_lens,
                        max_entries,
                        cancel,
                    )?
                } else {
                    Vec::new()
                };
                session
                    .topk_entries_by_pos
                    .insert((layer, pos), topk_entries.clone());
                session
                    .last_topk_entries
                    .insert(layer, topk_entries.clone());
                SelectedKvSpan::Entries {
                    src_layer: layer,
                    entries: topk_entries,
                }
            }
            Ds41AttentionClass::CompressorRatio1Producer => {
                // L20: ratio=1 BF16 compressor without wgate + block-8 candidate generation with
                // newest visible block forced to +inf (`DS.3` #3).
                let emitted_start_pos = {
                    let comp = session.compress_kv.get_mut(&layer).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("missing CompressedKvCache for producer layer {layer}"),
                        )
                    })?;
                    comp.push_token_with_rope(
                        pos,
                        &tok.k,
                        &tok.v,
                        weights.wgate.as_deref(),
                        Some((weights.rope_dim, rope_cfg)),
                        cancel,
                    )?
                };
                if let Some(rot_pos) = emitted_start_pos {
                    let idx_k = tok.index_k.as_deref().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("producer layer {layer} requires index_k on compressed step"),
                        )
                    })?;
                    let mut idx_k_rot = idx_k.to_vec();
                    let rdim = weights.rope_dim.min(weights.index_dim);
                    apply_rope_tail(&mut idx_k_rot, rot_pos, rdim, rope_cfg, false)?;
                    let cache = session.index_k.get_mut(&layer).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("missing IndexKCache for producer layer {layer}"),
                        )
                    })?;
                    cache.push(&idx_k_rot, cancel)?;
                }
                let compress_lens = session
                    .compress_kv
                    .get(&layer)
                    .map_or(0, CompressedKvCache::compress_len);
                let topk_blocks = if compress_lens > 0 {
                    let iq = tok.index_q.as_deref().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("producer layer {layer} requires index_q"),
                        )
                    })?;
                    let u = weights.indexer_u.as_deref().ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            format!("producer layer {layer} requires indexer_u"),
                        )
                    })?;
                    let mut iq_rot = iq.to_vec();
                    let rdim = weights.rope_dim.min(weights.index_dim);
                    for h in 0..weights.index_heads {
                        apply_rope_tail(
                            &mut iq_rot[h * weights.index_dim..(h + 1) * weights.index_dim],
                            pos,
                            rdim,
                            rope_cfg,
                            false,
                        )?;
                    }
                    let idx_cache = session.index_k.get(&layer).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            "missing IndexKCache",
                        )
                    })?;
                    idx_cache.select_topk_blocks(
                        &iq_rot,
                        u,
                        compress_lens,
                        weights.block_size,
                        weights.top_k_blocks,
                        cancel,
                    )?
                } else {
                    Vec::new()
                };
                session
                    .topk_blocks_by_pos
                    .insert((layer, pos), topk_blocks.clone());
                session.last_topk_blocks.insert(layer, topk_blocks.clone());
                SelectedKvSpan::Blocks {
                    src_layer: layer,
                    blocks: topk_blocks,
                }
            }
            Ds41AttentionClass::ReuseL20IndexProducer => {
                // L24/28/32/36: NO compressor, NO wk/k_norm -> re-score L20's `index_k` within L20's
                // candidate blocks using this layer's own `index_q` + `indexer_u` to select refined
                // top-K entries (`DS.3` #3, `A3-C1`).
                if tok.index_k.is_some() {
                    return Err(CoreError::quant(
                        QuantErrorCode::DomainMismatch,
                        "ds.attend.v1",
                        "L24/28/32/36 must NOT supply wk/index_k; they reuse L20 index_k",
                    ));
                }
                let src = 20_usize;
                let cand_blocks = session
                    .topk_blocks_by_pos
                    .get(&(src, pos))
                    .or_else(|| session.last_topk_blocks.get(&src))
                    .cloned()
                    .unwrap_or_default();
                let compress_lens = session.compress_kv.get(&src).map_or(0, |c| {
                    c.entries.iter().take_while(|e| e.end_pos <= pos).count()
                });
                let refined_entries = if compress_lens > 0
                    && !cand_blocks.is_empty()
                    && let (Some(iq), Some(u)) =
                        (tok.index_q.as_deref(), weights.indexer_u.as_deref())
                {
                    let mut iq_rot = iq.to_vec();
                    let rdim = weights.rope_dim.min(weights.index_dim);
                    for h in 0..weights.index_heads {
                        apply_rope_tail(
                            &mut iq_rot[h * weights.index_dim..(h + 1) * weights.index_dim],
                            pos,
                            rdim,
                            rope_cfg,
                            false,
                        )?;
                    }
                    let idx_cache = session.index_k.get(&src).ok_or_else(|| {
                        CoreError::quant(
                            QuantErrorCode::ClosureIncomplete,
                            "ds.attend.v1",
                            "missing L20 IndexKCache for secondary re-scoring",
                        )
                    })?;
                    let max_entries = weights
                        .top_k_blocks
                        .saturating_mul(weights.block_size.max(1));
                    idx_cache.rescore_candidate_blocks(
                        &iq_rot,
                        u,
                        compress_lens,
                        &cand_blocks,
                        weights.block_size,
                        max_entries,
                        cancel,
                    )?
                } else {
                    // Explicit fallback if caller omits secondary index_q/indexer_u: expand candidate blocks deterministically.
                    let mut expanded = Vec::new();
                    for &blk in &cand_blocks {
                        let start = blk.saturating_mul(weights.block_size);
                        let end = start.saturating_add(weights.block_size).min(compress_lens);
                        expanded.extend(start..end);
                    }
                    expanded
                };
                session.topk_blocks_by_pos.insert((layer, pos), cand_blocks);
                session
                    .topk_entries_by_pos
                    .insert((layer, pos), refined_entries.clone());
                session
                    .last_topk_entries
                    .insert(layer, refined_entries.clone());
                SelectedKvSpan::Entries {
                    src_layer: src,
                    entries: refined_entries,
                }
            }
            Ds41AttentionClass::Consumer {
                kv_source_layer,
                candidate_source_layer,
            } => {
                if let Some(entries) = session
                    .topk_entries_by_pos
                    .get(&(candidate_source_layer, pos))
                    .or_else(|| session.last_topk_entries.get(&candidate_source_layer))
                    .cloned()
                {
                    SelectedKvSpan::Entries {
                        src_layer: kv_source_layer,
                        entries,
                    }
                } else {
                    let blocks = session
                        .topk_blocks_by_pos
                        .get(&(candidate_source_layer, pos))
                        .or_else(|| session.last_topk_blocks.get(&candidate_source_layer))
                        .cloned()
                        .unwrap_or_default();
                    SelectedKvSpan::Blocks {
                        src_layer: kv_source_layer,
                        blocks,
                    }
                }
            }
        };

        // 3. Gather dequantized (K, V) pairs from window ring + causally visible selected compressed entries.
        let mut kv_storage: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for entry in session.window_kv[layer].visible_entries(pos) {
            let mut k_d = vec![0.0_f32; weights.head_dim];
            let mut v_d = vec![0.0_f32; weights.head_dim];
            dequantize_activation_row(&entry.k_fp8, 0, &mut k_d)?;
            dequantize_activation_row(&entry.v_fp8, 0, &mut v_d)?;
            kv_storage.push((k_d, v_d));
        }
        match selected_kv {
            SelectedKvSpan::None => {}
            SelectedKvSpan::Blocks { src_layer, blocks } => {
                if let Some(comp) = session.compress_kv.get(&src_layer) {
                    for blk in blocks {
                        let start_e = blk * weights.block_size;
                        let end_e = (start_e + weights.block_size).min(comp.entries.len());
                        for e in &comp.entries[start_e..end_e] {
                            if e.end_pos > pos {
                                continue;
                            }
                            let mut k_d = vec![0.0_f32; weights.head_dim];
                            let mut v_d = vec![0.0_f32; weights.head_dim];
                            dequantize_activation_row(&e.k_fp4, 0, &mut k_d)?;
                            dequantize_activation_row(&e.v_fp4, 0, &mut v_d)?;
                            kv_storage.push((k_d, v_d));
                        }
                    }
                }
            }
            SelectedKvSpan::Entries { src_layer, entries } => {
                if let Some(comp) = session.compress_kv.get(&src_layer) {
                    for idx in entries {
                        if let Some(e) = comp.entries.get(idx)
                            && e.end_pos <= pos
                        {
                            let mut k_d = vec![0.0_f32; weights.head_dim];
                            let mut v_d = vec![0.0_f32; weights.head_dim];
                            dequantize_activation_row(&e.k_fp4, 0, &mut k_d)?;
                            dequantize_activation_row(&e.v_fp4, 0, &mut v_d)?;
                            kv_storage.push((k_d, v_d));
                        }
                    }
                }
            }
        }
        let kv_refs: Vec<(&[f32], &[f32])> = kv_storage
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();

        // 4. Online softmax sparse_attn with scores_max = -1e30 + exp(attn_sink_h - m_h).
        let mut attn_concat = Vec::with_capacity(weights.num_heads * weights.head_dim);
        for h in 0..weights.num_heads {
            let q_h = &q_rot[h * weights.head_dim..(h + 1) * weights.head_dim];
            let h_out = online_softmax_sparse_attn_head(q_h, &kv_refs, weights.attn_sink[h])?;
            attn_concat.extend_from_slice(&h_out);
        }

        // 5. Conjugate inverse RoPE on last `rope_dim` dims + FP8 G=32 UE8M0 + 8-group wo_a -> wo_b.
        let proj_out = ds41_attend_output_project(
            &attn_concat,
            weights.num_heads,
            weights.head_dim,
            weights.rope_dim,
            pos,
            rope_cfg,
            &weights.wo_a_groups,
            weights.group_mid_dim,
            &weights.wo_b,
            weights.hidden_dim,
            cancel,
        )?;
        outputs.push(proj_out);
    }

    // Advance session position cursor to reflect processed causal positions (A3-M2).
    session.position = session.position.max(start_pos + tokens.len());
    Ok(outputs)
}
