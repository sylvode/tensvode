//! `tensvode-model-attention` — GQA causal & bidirectional attention layer, DeepSeek-V2/V3 MLA
//! compressed latent KV attention, and Qwen3-MoE / DeepSeek-V3 sparse MoE routing.

pub mod mla;

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_linear::LinearLayer;
use tensvode_model_rope::apply_rope_with_positions;

#[derive(Clone, Debug)]
pub struct GqaAttentionLayer {
    pub q_proj: LinearLayer,
    pub k_proj: LinearLayer,
    pub v_proj: LinearLayer,
    pub o_proj: LinearLayer,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// TV-06: Optional per-head Q/K RMSNorm weights (`[head_dim]`, e.g., Qwen3).
    pub q_norm_weight: Option<Vec<f32>>,
    pub k_norm_weight: Option<Vec<f32>>,
    pub qk_norm_eps: f32,
    /// TV-05: Optional causal sliding window (`Some(w)` attends strictly to `[pos - w + 1 ..= pos]`).
    pub sliding_window: Option<usize>,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
}

fn apply_per_head_rmsnorm(
    buf: &mut [f32],
    weight: Option<&[f32]>,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> CoreResult<()> {
    if let Some(w) = weight {
        let expected = seq_len.saturating_mul(num_heads).saturating_mul(head_dim);
        if w.len() != head_dim || buf.len() != expected {
            return Err(CoreError::InvalidLayout(
                "per-head Q/K RMSNorm weight or tensor dimension mismatch",
            ));
        }
        for head_vec in buf.chunks_exact_mut(head_dim) {
            let mean_sq = head_vec
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (head_dim as f64);
            let inv_rms = (1.0_f64 / (mean_sq + f64::from(eps)).sqrt()) as f32;
            for (dst, &gamma) in head_vec.iter_mut().zip(w.iter()) {
                *dst = (*dst) * inv_rms * gamma;
            }
        }
    }
    Ok(())
}

fn add_row_bias(
    buf: &mut [f32],
    bias: Option<&[f32]>,
    seq_len: usize,
    dim: usize,
) -> CoreResult<()> {
    if let Some(b) = bias {
        if b.len() != dim || buf.len() != seq_len.saturating_mul(dim) {
            return Err(CoreError::InvalidLayout(
                "GQA projection bias length mismatch",
            ));
        }
        for row in buf.chunks_exact_mut(dim) {
            for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                *dst += bv;
            }
        }
    }
    Ok(())
}

impl GqaAttentionLayer {
    /// Adds optional Q/K/V projection biases row-wise, applies RoPE, appends to KV cache,
    /// and computes GQA attention output prior to `o_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_from_qkv(
        &self,
        mut q_raw: Vec<f32>,
        mut k_raw: Vec<f32>,
        mut v_new: Vec<f32>,
        seq_len: usize,
        start_pos: usize,
        prior_k: &[f32],
        prior_v: &[f32],
        causal: bool,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if self.num_kv_heads == 0 || self.head_dim == 0 {
            return Err(CoreError::InvalidLayout("invalid GQA head configuration"));
        }
        let q_dim = self.num_q_heads.saturating_mul(self.head_dim);
        let kv_dim = self.num_kv_heads.saturating_mul(self.head_dim);

        add_row_bias(&mut q_raw, self.q_bias.as_deref(), seq_len, q_dim)?;
        add_row_bias(&mut k_raw, self.k_bias.as_deref(), seq_len, kv_dim)?;
        add_row_bias(&mut v_new, self.v_bias.as_deref(), seq_len, kv_dim)?;

        // TV-06: Apply per-head Q/K RMSNorm BEFORE RoPE (Qwen3 canonical order).
        apply_per_head_rmsnorm(
            &mut q_raw,
            self.q_norm_weight.as_deref(),
            seq_len,
            self.num_q_heads,
            self.head_dim,
            self.qk_norm_eps,
        )?;
        apply_per_head_rmsnorm(
            &mut k_raw,
            self.k_norm_weight.as_deref(),
            seq_len,
            self.num_kv_heads,
            self.head_dim,
            self.qk_norm_eps,
        )?;

        let positions: Vec<u32> = (0..seq_len).map(|i| (start_pos + i) as u32).collect();
        let q_rope = apply_rope_with_positions(
            &q_raw,
            &positions,
            self.num_q_heads,
            self.head_dim,
            self.rope_theta,
        )?;
        let k_new = apply_rope_with_positions(
            &k_raw,
            &positions,
            self.num_kv_heads,
            self.head_dim,
            self.rope_theta,
        )?;

        let mut full_k = Vec::with_capacity(prior_k.len() + k_new.len());
        full_k.extend_from_slice(prior_k);
        full_k.extend_from_slice(&k_new);

        let mut full_v = Vec::with_capacity(prior_v.len() + v_new.len());
        full_v.extend_from_slice(prior_v);
        full_v.extend_from_slice(&v_new);

        let total_kv_len = full_k.len() / kv_dim;
        let attn = gqa_attention_ref(
            &q_rope,
            &full_k,
            &full_v,
            seq_len,
            total_kv_len,
            start_pos,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            causal,
            self.sliding_window,
        )?;
        Ok((attn, full_k, full_v))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_kv(
        &self,
        x: &[f32],
        seq_len: usize,
        start_pos: usize,
        prior_k: &[f32],
        prior_v: &[f32],
        causal: bool,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let q_raw = self.q_proj.forward(x, seq_len, None, backend, ctx)?;
        let k_raw = self.k_proj.forward(x, seq_len, None, backend, ctx)?;
        let v_new = self.v_proj.forward(x, seq_len, None, backend, ctx)?;

        let (attn, full_k, full_v) = self.attend_from_qkv(
            q_raw, k_raw, v_new, seq_len, start_pos, prior_k, prior_v, causal,
        )?;
        let out = self.o_proj.forward(&attn, seq_len, None, backend, ctx)?;
        Ok((out, full_k, full_v))
    }
}

#[allow(clippy::too_many_arguments)]
fn gqa_attention_ref(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    q_len: usize,
    kv_len: usize,
    q_start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> CoreResult<Vec<f32>> {
    if num_kv_heads == 0 || num_q_heads % num_kv_heads != 0 || head_dim == 0 {
        return Err(CoreError::InvalidLayout("invalid GQA head configuration"));
    }
    if q.len() != q_len * num_q_heads * head_dim
        || k_cache.len() != kv_len * num_kv_heads * head_dim
        || v_cache.len() != kv_len * num_kv_heads * head_dim
    {
        return Err(CoreError::InvalidLayout(
            "GQA tensor slice dimension mismatch",
        ));
    }
    let group_ratio = num_q_heads / num_kv_heads;
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0_f32; q.len()];

    for qi in 0..q_len {
        let abs_q_pos = q_start_pos + qi;
        for qh in 0..num_q_heads {
            let kvh = qh / group_ratio;
            let q_off = (qi * num_q_heads + qh) * head_dim;
            let mut scores = Vec::with_capacity(kv_len);
            let mut max_score = f64::NEG_INFINITY;

            for ki in 0..kv_len {
                let outside_window = sliding_window.is_some_and(|w| ki + w <= abs_q_pos);
                if causal && (ki > abs_q_pos || outside_window) {
                    scores.push(f64::NEG_INFINITY);
                    continue;
                }
                let k_off = (ki * num_kv_heads + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_off + d]) * f64::from(k_cache[k_off + d]);
                }
                let s = dot * scale;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }

            if !max_score.is_finite() {
                return Err(CoreError::NumericalFault(
                    "all keys masked out in GQA attention",
                ));
            }

            let mut exp_sum = 0.0_f64;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_score).exp();
                    exp_sum += *s;
                } else {
                    *s = 0.0;
                }
            }

            let out_off = (qi * num_q_heads + qh) * head_dim;
            for (ki, &score) in scores.iter().enumerate() {
                let prob = score / exp_sum;
                if prob == 0.0 {
                    continue;
                }
                let v_off = (ki * num_kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    out[out_off + d] += (prob * f64::from(v_cache[v_off + d])) as f32;
                }
            }
        }
    }
    Ok(out)
}
