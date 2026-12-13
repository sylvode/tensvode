//! Frontier 2026 model architecture primitives (`P2-10`):
//! - **DeepSeek-V3/R1 Multi-Head Latent Attention (MLA)** with low-rank compressed KV cache
//!   (`c_KV + k_R`, >90% KV cache VRAM savings vs standard MHA) and decoupled RoPE
//! - **Gemma 3/4** QK-RMSNorm + interleaved local sliding-window / global attention + logit softcap
//! - **Llama 4 Maverick/Scout** iRoPE chunked local vs temperature-scaled global NoPE attention

use tensvode_core_error::{CoreError, CoreResult};

// ============================================================================
// 1. DeepSeek-V3 / R1 Multi-Head Latent Attention (MLA)
// ============================================================================

/// Configuration for DeepSeek-V3/R1 Multi-Head Latent Attention (MLA).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepSeekMlaConfig {
    pub num_heads: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
}

impl DeepSeekMlaConfig {
    /// DeepSeek-V3 / R1 671B production MLA geometry (`128` heads, `kv_lora_rank = 512`, `rope = 64`).
    #[must_use]
    pub const fn deepseek_v3_671b() -> Self {
        Self {
            num_heads: 128,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
        }
    }

    /// Compressed KV elements cached per token (`kv_lora_rank + qk_rope_head_dim`).
    #[must_use]
    pub const fn cached_elems_per_token(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Equivalent standard uncompressed MHA KV elements per token (`num_heads * (qk_dim + v_dim)`).
    #[must_use]
    pub const fn standard_mha_elems_per_token(&self) -> usize {
        self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim)
    }

    /// Exact KV cache compression factor relative to standard MHA (`~71.1x` on DeepSeek-V3!).
    #[must_use]
    pub fn kv_compression_ratio(&self) -> f64 {
        let compressed = self.cached_elems_per_token().max(1) as f64;
        (self.standard_mha_elems_per_token() as f64) / compressed
    }
}

/// Low-rank compressed KV cache for DeepSeek MLA storing only `(c_KV[kv_lora_rank], k_R[rope_dim])`
/// per token instead of per-head K and V tensors.
#[derive(Clone, Debug)]
pub struct MlaCompressedKvCache {
    config: DeepSeekMlaConfig,
    /// `[seq_len, kv_lora_rank]` compressed latent KV vectors.
    c_kv: Vec<f32>,
    /// `[seq_len, qk_rope_head_dim]` shared decoupled-RoPE key vectors.
    k_rope: Vec<f32>,
    seq_len: usize,
}

impl MlaCompressedKvCache {
    #[must_use]
    pub fn new(config: DeepSeekMlaConfig) -> Self {
        Self {
            config,
            c_kv: Vec::new(),
            k_rope: Vec::new(),
            seq_len: 0,
        }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.seq_len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    pub fn append_token(&mut self, c_kv_tok: &[f32], k_rope_tok: &[f32]) -> CoreResult<()> {
        if c_kv_tok.len() != self.config.kv_lora_rank
            || k_rope_tok.len() != self.config.qk_rope_head_dim
        {
            return Err(CoreError::InvalidLayout(
                "MLA compressed KV token slice dimension mismatch",
            ));
        }
        self.c_kv.extend_from_slice(c_kv_tok);
        self.k_rope.extend_from_slice(k_rope_tok);
        self.seq_len += 1;
        Ok(())
    }

    /// Executes one MLA decode attention step from compressed `(c_KV, k_R)` cache using
    /// per-head up-projection weights `w_uk: [n_heads, qk_nope_head_dim, kv_lora_rank]` and
    /// `w_uv: [n_heads, v_head_dim, kv_lora_rank]`.
    pub fn attend_decode_step(
        &self,
        q_nope: &[f32], // [num_heads, qk_nope_head_dim]
        q_rope: &[f32], // [num_heads, qk_rope_head_dim]
        w_uk: &[f32],   // [num_heads, qk_nope_head_dim, kv_lora_rank]
        w_uv: &[f32],   // [num_heads, v_head_dim, kv_lora_rank]
    ) -> CoreResult<Vec<f32>> {
        let c = self.config;
        let nh = c.num_heads;
        let r = c.kv_lora_rank;
        let dn = c.qk_nope_head_dim;
        let dr = c.qk_rope_head_dim;
        let dv = c.v_head_dim;
        if self.seq_len == 0 {
            return Ok(vec![0.0_f32; nh * dv]);
        }
        if q_nope.len() != nh * dn
            || q_rope.len() != nh * dr
            || w_uk.len() != nh * dn * r
            || w_uv.len() != nh * dv * r
        {
            return Err(CoreError::InvalidLayout(
                "MLA decode attention tensor dimension mismatch",
            ));
        }

        let scale = 1.0_f32 / ((dn + dr) as f32).sqrt();
        let mut out = vec![0.0_f32; nh * dv];
        let mut q_absorbed = vec![0.0_f32; r];
        let mut scores = vec![0.0_f32; self.seq_len];
        let mut latent_ctx = vec![0.0_f32; r];

        for h in 0..nh {
            // Absorb W_UK^T into q_nope: q_absorbed[k] = sum_d q_nope[h, d] * W_UK[h, d, k]
            // (eliminates expanding K_nope for all past tokens!).
            q_absorbed.fill(0.0);
            let qn_h = &q_nope[h * dn..(h + 1) * dn];
            let qr_h = &q_rope[h * dr..(h + 1) * dr];
            let wuk_h = &w_uk[h * dn * r..(h + 1) * dn * r];
            for (d, &qv) in qn_h.iter().enumerate() {
                let row = &wuk_h[d * r..(d + 1) * r];
                for k in 0..r {
                    q_absorbed[k] = qv.mul_add(row[k], q_absorbed[k]);
                }
            }

            let mut max_s = f32::NEG_INFINITY;
            for (t, slot) in scores.iter_mut().enumerate() {
                let c_t = &self.c_kv[t * r..(t + 1) * r];
                let kr_t = &self.k_rope[t * dr..(t + 1) * dr];
                let mut dot = 0.0_f32;
                for k in 0..r {
                    dot = q_absorbed[k].mul_add(c_t[k], dot);
                }
                for d in 0..dr {
                    dot = qr_h[d].mul_add(kr_t[d], dot);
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

            // Weighted sum directly in compressed latent space (`r` dims), then project via W_UV!
            latent_ctx.fill(0.0);
            for (t, &p) in scores.iter().enumerate() {
                let w_p = p * inv;
                let c_t = &self.c_kv[t * r..(t + 1) * r];
                for k in 0..r {
                    latent_ctx[k] = w_p.mul_add(c_t[k], latent_ctx[k]);
                }
            }

            let wuv_h = &w_uv[h * dv * r..(h + 1) * dv * r];
            let dst = &mut out[h * dv..(h + 1) * dv];
            for (d, slot) in dst.iter_mut().enumerate() {
                let row = &wuv_h[d * r..(d + 1) * r];
                let mut acc = 0.0_f32;
                for k in 0..r {
                    acc = row[k].mul_add(latent_ctx[k], acc);
                }
                *slot = acc;
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 2. Gemma 3/4 (QK-RMSNorm + Sliding Window + Logit Softcap) & Llama 4 (iRoPE)
// ============================================================================

/// Gemma 3/4 attention layer configuration (interleaved local SWA + global + softcap).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gemma3AttentionConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub sliding_window: Option<usize>,
    pub attn_logit_softcap: Option<f32>,
    pub rms_eps: f32,
}

/// Applies Gemma 3/4 per-head QK-RMSNorm, optional sliding window masking, and logit softcapping
/// `tanh(score / cap) * cap` during GQA decode.
#[allow(clippy::too_many_arguments)]
pub fn gemma3_gqa_decode_step(
    cfg: &Gemma3AttentionConfig,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    seq_len: usize,
) -> CoreResult<Vec<f32>> {
    let nh = cfg.num_heads;
    let nkvh = cfg.num_kv_heads;
    let hd = cfg.head_dim;
    if nh == 0
        || nkvh == 0
        || nh % nkvh != 0
        || hd == 0
        || q_norm_w.len() != hd
        || k_norm_w.len() != hd
    {
        return Err(CoreError::InvalidLayout(
            "invalid Gemma3 attention dimensions",
        ));
    }
    if q.len() != nh * hd
        || k_cache.len() != nkvh * seq_len * hd
        || v_cache.len() != nkvh * seq_len * hd
    {
        return Err(CoreError::InvalidLayout("Gemma3 Q/K/V length mismatch"));
    }
    let group = nh / nkvh;
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let start_t = cfg
        .sliding_window
        .map_or(0, |win| seq_len.saturating_sub(win));
    let mut out = vec![0.0_f32; nh * hd];
    let mut qn = vec![0.0_f32; hd];
    let mut kn = vec![0.0_f32; hd];

    for h in 0..nh {
        let kvh = h / group;
        rms_norm_vec(&q[h * hd..(h + 1) * hd], q_norm_w, cfg.rms_eps, &mut qn);
        let mut m_prev = f32::NEG_INFINITY;
        let mut l_sum = 0.0_f32;
        let mut o_acc = vec![0.0_f32; hd];
        for t in start_t..seq_len {
            let k_raw = &k_cache[(kvh * seq_len + t) * hd..(kvh * seq_len + t + 1) * hd];
            let v_raw = &v_cache[(kvh * seq_len + t) * hd..(kvh * seq_len + t + 1) * hd];
            rms_norm_vec(k_raw, k_norm_w, cfg.rms_eps, &mut kn);
            let mut dot = 0.0_f32;
            for d in 0..hd {
                dot = qn[d].mul_add(kn[d], dot);
            }
            let mut score = dot * scale;
            if let Some(cap) = cfg.attn_logit_softcap {
                if cap > 0.0 {
                    score = (score / cap).tanh() * cap;
                }
            }
            let m_new = m_prev.max(score);
            let alpha = (m_prev - m_new).exp();
            let p = (score - m_new).exp();
            l_sum = l_sum * alpha + p;
            for d in 0..hd {
                o_acc[d] = o_acc[d] * alpha + p * v_raw[d];
            }
            m_prev = m_new;
        }
        if l_sum > 0.0 {
            let inv = 1.0 / l_sum;
            let dst = &mut out[h * hd..(h + 1) * hd];
            for d in 0..hd {
                dst[d] = o_acc[d] * inv;
            }
        }
    }
    Ok(out)
}

/// Llama 4 Maverick/Scout iRoPE attention scheduling descriptor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama4IropeConfig {
    /// Local RoPE chunk window size (typically `8192` tokens).
    pub chunk_size: usize,
    /// Global NoPE layers occur every `nope_layer_interval` layers (typically every 4th layer).
    pub nope_layer_interval: usize,
    /// Dynamic temperature scaling factor (`attn_temperature_tuning`) for global NoPE layers.
    pub attn_scale_beta: f32,
    pub floor_scale: f32,
}

impl Llama4IropeConfig {
    #[must_use]
    pub const fn llama4_maverick_default() -> Self {
        Self {
            chunk_size: 8192,
            nope_layer_interval: 4,
            attn_scale_beta: 0.1,
            floor_scale: 8192.0,
        }
    }

    #[must_use]
    pub const fn is_global_nope_layer(&self, layer_idx: usize) -> bool {
        self.nope_layer_interval > 0 && (layer_idx + 1) % self.nope_layer_interval == 0
    }

    /// Computes Llama 4 global NoPE query temperature scale `1 + beta * ln(1 + floor((pos + 1) / floor_scale))`.
    #[must_use]
    pub fn global_nope_query_scale(&self, pos: usize) -> f32 {
        let bucket = (((pos + 1) as f32) / self.floor_scale.max(1.0)).floor();
        1.0 + self.attn_scale_beta * (1.0 + bucket).ln()
    }

    /// Returns active key index range `[start..=pos]` for layer `layer_idx` at token `pos`.
    #[must_use]
    pub const fn active_kv_window(&self, layer_idx: usize, pos: usize) -> (usize, usize) {
        if self.is_global_nope_layer(layer_idx) || self.chunk_size == 0 {
            (0, pos)
        } else {
            let chunk_start = (pos / self.chunk_size) * self.chunk_size;
            (chunk_start, pos)
        }
    }
}

fn rms_norm_vec(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut sq = 0.0_f32;
    for &v in x {
        sq = v.mul_add(v, sq);
    }
    let inv = 1.0_f32 / (sq / (x.len().max(1) as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_mla_absorbed_decode_matches_explicit_uncompressed_mha_exact() {
        let v3 = DeepSeekMlaConfig::deepseek_v3_671b();
        assert!(v3.kv_compression_ratio() > 70.0);

        let cfg = DeepSeekMlaConfig {
            num_heads: 2,
            kv_lora_rank: 4,
            qk_nope_head_dim: 4,
            qk_rope_head_dim: 2,
            v_head_dim: 4,
        };
        let mut cache = MlaCompressedKvCache::new(cfg);
        let c_toks = [
            [0.3_f32, -0.4, 0.5, 0.2],
            [-0.2, 0.7, -0.1, 0.4],
            [0.6, 0.1, -0.5, -0.3],
        ];
        let kr_toks = [[0.5_f32, -0.5], [-0.3, 0.8], [0.2, 0.4]];
        for (c, kr) in c_toks.iter().zip(kr_toks.iter()) {
            cache.append_token(c, kr).unwrap();
        }

        let q_nope: Vec<f32> = (0..8).map(|i| ((i as f32) * 0.21).sin()).collect();
        let q_rope: Vec<f32> = (0..4).map(|i| ((i as f32) * 0.33).cos()).collect();
        let w_uk: Vec<f32> = (0..32).map(|i| (((i % 7) as f32) - 3.0) * 0.1).collect();
        let w_uv: Vec<f32> = (0..32).map(|i| (((i % 5) as f32) - 2.0) * 0.12).collect();

        let absorbed = cache
            .attend_decode_step(&q_nope, &q_rope, &w_uk, &w_uv)
            .unwrap();

        // Explicit uncompressed MHA reference expanding K_nope = W_UK * c_KV and V = W_UV * c_KV.
        let scale = 1.0_f64 / 6.0_f64.sqrt();
        for h in 0..2 {
            let mut scores = [0.0_f64; 3];
            let mut max_s = f64::NEG_INFINITY;
            for t in 0..3 {
                let mut dot = 0.0_f64;
                for d in 0..4 {
                    let mut k_nope_d = 0.0_f64;
                    for k in 0..4 {
                        k_nope_d += f64::from(w_uk[(h * 4 + d) * 4 + k]) * f64::from(c_toks[t][k]);
                    }
                    dot += f64::from(q_nope[h * 4 + d]) * k_nope_d;
                }
                for d in 0..2 {
                    dot += f64::from(q_rope[h * 2 + d]) * f64::from(kr_toks[t][d]);
                }
                scores[t] = dot * scale;
                max_s = max_s.max(scores[t]);
            }
            let mut sum = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            for d in 0..4 {
                let mut expected = 0.0_f64;
                for t in 0..3 {
                    let mut v_d = 0.0_f64;
                    for k in 0..4 {
                        v_d += f64::from(w_uv[(h * 4 + d) * 4 + k]) * f64::from(c_toks[t][k]);
                    }
                    expected += (scores[t] / sum) * v_d;
                }
                assert!(
                    (f64::from(absorbed[h * 4 + d]) - expected).abs() < 1e-5,
                    "MLA absorbed vs explicit MHA diverged at h={h} d={d}"
                );
            }
        }
    }

    #[test]
    fn gemma3_softcap_swa_and_llama4_irope_scheduling_verify() {
        let g_cfg = Gemma3AttentionConfig {
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            sliding_window: Some(2),
            attn_logit_softcap: Some(30.0),
            rms_eps: 1e-6,
        };
        let q = [0.5_f32; 8];
        let k = [0.3_f32; 16]; // seq_len = 4
        let v = [
            1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 5.0, 6.0, 7.0, 8.0,
        ];
        let w = [1.0_f32; 4];
        let out = gemma3_gqa_decode_step(&g_cfg, &q, &k, &v, &w, &w, 4).unwrap();
        // Sliding window=2 sees only tokens 2 and 3 (values [5,6,7,8]).
        assert!((out[0] - 5.0).abs() < 1e-4 && (out[3] - 8.0).abs() < 1e-4);

        let l4 = Llama4IropeConfig::llama4_maverick_default();
        assert!(!l4.is_global_nope_layer(0));
        assert!(l4.is_global_nope_layer(3));
        assert_eq!(l4.active_kv_window(0, 10_000), (8192, 10_000));
        assert_eq!(l4.active_kv_window(3, 10_000), (0, 10_000));
        assert!(l4.global_nope_query_scale(16_384) > l4.global_nope_query_scale(0));
    }
}
