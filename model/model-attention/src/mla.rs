//! DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) and Qwen3-MoE / DeepSeek-V3 Sparse MoE Router.
//!
//! Implements compressed latent KV caching (`c_kv` + shared `k_pe` per token, yielding >50x KV
//! memory savings vs standard MHA on DeepSeek-V3) with decoupled RoPE, plus top-K Softmax
//! (Qwen3-MoE) and Sigmoid+Bias (DeepSeek-V3 auxiliary-loss-free) sparse SwiGLU MoE blocks.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_linear::LinearLayer;
use tensvode_model_rope::apply_rope_with_positions;

/// Compressed latent KV cache stored per token for DeepSeek-V2/V3 MLA.
#[derive(Clone, Debug, Default)]
pub struct MlaLatentKvCache {
    /// Concatenated normalized KV latent vectors (`[cached_len, kv_lora_rank]`).
    pub c_kv: Vec<f32>,
    /// Concatenated RoPE-rotated shared key positional vectors (`[cached_len, qk_rope_head_dim]`).
    pub k_pe: Vec<f32>,
    pub cached_len: usize,
}

impl MlaLatentKvCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.c_kv.clear();
        self.k_pe.clear();
        self.cached_len = 0;
    }

    #[must_use]
    pub fn total_cached_scalars(&self) -> usize {
        self.c_kv.len() + self.k_pe.len()
    }
}

fn rmsnorm_rows(
    buf: &mut [f32],
    weight: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> CoreResult<()> {
    if weight.len() != dim || buf.len() != rows.saturating_mul(dim) {
        return Err(CoreError::InvalidLayout(
            "MLA RMSNorm tensor or weight dimension mismatch",
        ));
    }
    for row in buf.chunks_exact_mut(dim) {
        let mean_sq = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (dim as f64);
        let inv_rms = (1.0_f64 / (mean_sq + f64::from(eps)).sqrt()) as f32;
        for (dst, &g) in row.iter_mut().zip(weight.iter()) {
            *dst = (*dst) * inv_rms * g;
        }
    }
    Ok(())
}

/// DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) layer with compressed latent KV cache.
#[derive(Clone, Debug)]
pub struct MultiHeadLatentAttention {
    pub num_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    /// `hidden -> q_lora_rank`
    pub q_a_proj: LinearLayer,
    /// `[q_lora_rank]`
    pub q_a_norm: Vec<f32>,
    /// `q_lora_rank -> num_heads * (qk_nope_head_dim + qk_rope_head_dim)`
    pub q_b_proj: LinearLayer,
    /// `hidden -> kv_lora_rank + qk_rope_head_dim`
    pub kv_a_proj_with_mqa: LinearLayer,
    /// `[kv_lora_rank]`
    pub kv_a_norm: Vec<f32>,
    /// `kv_lora_rank -> num_heads * (qk_nope_head_dim + v_head_dim)`
    pub kv_b_proj: LinearLayer,
    /// `num_heads * v_head_dim -> hidden`
    pub o_proj: LinearLayer,
}

impl MultiHeadLatentAttention {
    /// Theoretical KV cache compression ratio relative to uncompressed MHA (`2 * H * head_dim`).
    #[must_use]
    pub fn kv_compression_ratio(&self) -> f64 {
        let standard_kv_per_tok = (self.num_heads
            * (self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim))
            as f64;
        let compressed_per_tok = (self.kv_lora_rank + self.qk_rope_head_dim) as f64;
        if compressed_per_tok == 0.0 {
            1.0
        } else {
            standard_kv_per_tok / compressed_per_tok
        }
    }

    /// Runs causal MLA forward pass, appending the newly computed compressed latents
    /// `(c_kv, k_pe)` into `cache` so incremental decoding never materializes full K/V cache.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_latent_cache(
        &self,
        x: &[f32],
        seq_len: usize,
        start_pos: usize,
        cache: &mut MlaLatentKvCache,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if seq_len == 0 {
            return Ok(Vec::new());
        }
        if self.num_heads == 0
            || self.kv_lora_rank == 0
            || self.qk_nope_head_dim == 0
            || self.qk_rope_head_dim == 0
            || self.v_head_dim == 0
        {
            return Err(CoreError::InvalidLayout("invalid MLA zero dimension"));
        }
        if cache.cached_len != start_pos {
            return Err(CoreError::InvalidLayout(
                "MLA latent cache length does not match start_pos",
            ));
        }

        // 1. Query low-rank compression + RMSNorm + up-projection -> split (q_nope, q_pe).
        let mut c_q = self.q_a_proj.forward(x, seq_len, None, backend, ctx)?;
        rmsnorm_rows(
            &mut c_q,
            &self.q_a_norm,
            seq_len,
            self.q_lora_rank,
            self.rms_eps,
        )?;
        let q_full = self.q_b_proj.forward(&c_q, seq_len, None, backend, ctx)?;
        let q_head_total = self.qk_nope_head_dim + self.qk_rope_head_dim;
        let mut q_nope = vec![0.0_f32; seq_len * self.num_heads * self.qk_nope_head_dim];
        let mut q_pe_raw = vec![0.0_f32; seq_len * self.num_heads * self.qk_rope_head_dim];
        for t in 0..seq_len {
            for h in 0..self.num_heads {
                let src = (t * self.num_heads + h) * q_head_total;
                let dst_nope = (t * self.num_heads + h) * self.qk_nope_head_dim;
                let dst_pe = (t * self.num_heads + h) * self.qk_rope_head_dim;
                q_nope[dst_nope..dst_nope + self.qk_nope_head_dim]
                    .copy_from_slice(&q_full[src..src + self.qk_nope_head_dim]);
                q_pe_raw[dst_pe..dst_pe + self.qk_rope_head_dim]
                    .copy_from_slice(&q_full[src + self.qk_nope_head_dim..src + q_head_total]);
            }
        }
        let positions: Vec<u32> = (0..seq_len).map(|i| (start_pos + i) as u32).collect();
        let q_pe = apply_rope_with_positions(
            &q_pe_raw,
            &positions,
            self.num_heads,
            self.qk_rope_head_dim,
            self.rope_theta,
        )?;

        // 2. KV low-rank compression -> split (c_kv_new, k_pe_new), RMSNorm c_kv, RoPE k_pe.
        let kv_a = self
            .kv_a_proj_with_mqa
            .forward(x, seq_len, None, backend, ctx)?;
        let kv_a_dim = self.kv_lora_rank + self.qk_rope_head_dim;
        let mut c_kv_new = vec![0.0_f32; seq_len * self.kv_lora_rank];
        let mut k_pe_raw = vec![0.0_f32; seq_len * self.qk_rope_head_dim];
        for t in 0..seq_len {
            let src = t * kv_a_dim;
            c_kv_new[t * self.kv_lora_rank..(t + 1) * self.kv_lora_rank]
                .copy_from_slice(&kv_a[src..src + self.kv_lora_rank]);
            k_pe_raw[t * self.qk_rope_head_dim..(t + 1) * self.qk_rope_head_dim]
                .copy_from_slice(&kv_a[src + self.kv_lora_rank..src + kv_a_dim]);
        }
        rmsnorm_rows(
            &mut c_kv_new,
            &self.kv_a_norm,
            seq_len,
            self.kv_lora_rank,
            self.rms_eps,
        )?;
        let k_pe_new = apply_rope_with_positions(
            &k_pe_raw,
            &positions,
            1,
            self.qk_rope_head_dim,
            self.rope_theta,
        )?;

        // Append compressed latents to cache.
        cache.c_kv.extend_from_slice(&c_kv_new);
        cache.k_pe.extend_from_slice(&k_pe_new);
        cache.cached_len += seq_len;
        let total_kv = cache.cached_len;

        // 3. Up-project cached c_kv into (k_nope, v) across all tokens in cache.
        let kv_up = self
            .kv_b_proj
            .forward(&cache.c_kv, total_kv, None, backend, ctx)?;
        let kv_head_total = self.qk_nope_head_dim + self.v_head_dim;
        let scale = 1.0_f64 / ((self.qk_nope_head_dim + self.qk_rope_head_dim) as f64).sqrt();

        // 4. Causal decoupled scaled dot-product attention.
        let mut attn_out = vec![0.0_f32; seq_len * self.num_heads * self.v_head_dim];
        for qi in 0..seq_len {
            let abs_q = start_pos + qi;
            for h in 0..self.num_heads {
                let qn_off = (qi * self.num_heads + h) * self.qk_nope_head_dim;
                let qp_off = (qi * self.num_heads + h) * self.qk_rope_head_dim;
                let mut scores = Vec::with_capacity(total_kv);
                let mut max_s = f64::NEG_INFINITY;
                for ki in 0..total_kv {
                    if ki > abs_q {
                        scores.push(f64::NEG_INFINITY);
                        continue;
                    }
                    let kn_off = (ki * self.num_heads + h) * kv_head_total;
                    let kp_off = ki * self.qk_rope_head_dim;
                    let mut dot = 0.0_f64;
                    for d in 0..self.qk_nope_head_dim {
                        dot += f64::from(q_nope[qn_off + d]) * f64::from(kv_up[kn_off + d]);
                    }
                    for d in 0..self.qk_rope_head_dim {
                        dot += f64::from(q_pe[qp_off + d]) * f64::from(cache.k_pe[kp_off + d]);
                    }
                    let s = dot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                    scores.push(s);
                }
                let mut exp_sum = 0.0_f64;
                for s in &mut scores {
                    if s.is_finite() {
                        let e = (*s - max_s).exp();
                        *s = e;
                        exp_sum += e;
                    } else {
                        *s = 0.0;
                    }
                }
                let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };
                let out_off = (qi * self.num_heads + h) * self.v_head_dim;
                for d in 0..self.v_head_dim {
                    let mut acc = 0.0_f64;
                    for (ki, &p) in scores.iter().enumerate() {
                        if p > 0.0 {
                            let v_off =
                                (ki * self.num_heads + h) * kv_head_total + self.qk_nope_head_dim;
                            acc += (p * inv_sum) * f64::from(kv_up[v_off + d]);
                        }
                    }
                    attn_out[out_off + d] = acc as f32;
                }
            }
        }

        // 5. Output projection.
        self.o_proj.forward(&attn_out, seq_len, None, backend, ctx)
    }
}

/// Router gating family for Sparse MoE blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRouterKind {
    /// Qwen3-MoE canonical Softmax over router logits, optional top-k renormalization.
    SoftmaxTopK { norm_topk_prob: bool },
    /// DeepSeek-V3 auxiliary-loss-free Sigmoid routing with per-expert bias & scaling factor.
    SigmoidTopKWithBias,
}

/// Single SwiGLU FFN expert (`down(silu(gate(x)) * up(x))`).
#[derive(Clone, Debug)]
pub struct SwiGluExpert {
    pub gate_proj: LinearLayer,
    pub up_proj: LinearLayer,
    pub down_proj: LinearLayer,
}

impl SwiGluExpert {
    pub fn forward_token(
        &self,
        x_tok: &[f32],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let gate = self.gate_proj.forward(x_tok, 1, None, backend, ctx)?;
        let up = self.up_proj.forward(x_tok, 1, None, backend, ctx)?;
        let mut act = Vec::with_capacity(gate.len());
        for (&g, &u) in gate.iter().zip(up.iter()) {
            let silu = g / (1.0 + (-g).exp());
            act.push(silu * u);
        }
        self.down_proj.forward(&act, 1, None, backend, ctx)
    }
}

/// Sparse MoE block supporting Qwen3-MoE (Softmax Top-K) and DeepSeek-V3 (Sigmoid + Bias + Shared Expert).
#[derive(Clone, Debug)]
pub struct SparseMoeRouterBlock {
    pub hidden_dim: usize,
    pub top_k: usize,
    pub router_kind: MoeRouterKind,
    pub routed_scaling_factor: f32,
    /// `hidden_dim -> num_experts`
    pub router_gate: LinearLayer,
    /// Optional DeepSeek-V3 auxiliary-loss-free selection bias (`[num_experts]`).
    pub e_score_correction_bias: Option<Vec<f32>>,
    pub routed_experts: Vec<SwiGluExpert>,
    pub shared_expert: Option<SwiGluExpert>,
}

impl SparseMoeRouterBlock {
    /// Routes each token to its top-K experts and combines weighted expert outputs (+ optional shared expert).
    pub fn forward(
        &self,
        x: &[f32],
        seq_len: usize,
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        let num_experts = self.routed_experts.len();
        if num_experts == 0 || self.top_k == 0 || self.top_k > num_experts {
            return Err(CoreError::InvalidLayout(
                "invalid SparseMoeRouterBlock expert count or top_k",
            ));
        }
        if x.len() != seq_len.saturating_mul(self.hidden_dim) {
            return Err(CoreError::InvalidLayout(
                "SparseMoeRouterBlock input length mismatch",
            ));
        }
        let router_logits = self.router_gate.forward(x, seq_len, None, backend, ctx)?;
        let mut out = vec![0.0_f32; x.len()];

        for t in 0..seq_len {
            let x_tok = &x[t * self.hidden_dim..(t + 1) * self.hidden_dim];
            let logits = &router_logits[t * num_experts..(t + 1) * num_experts];

            let (weights, selected): (Vec<f32>, Vec<usize>) = match self.router_kind {
                MoeRouterKind::SoftmaxTopK { norm_topk_prob } => {
                    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<f64> =
                        logits.iter().map(|&v| f64::from(v - max_l).exp()).collect();
                    let sum: f64 = probs.iter().sum();
                    for p in &mut probs {
                        *p /= sum.max(1e-12);
                    }
                    let mut idx: Vec<usize> = (0..num_experts).collect();
                    idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                    idx.truncate(self.top_k);
                    let mut top_w: Vec<f64> = idx.iter().map(|&i| probs[i]).collect();
                    if norm_topk_prob {
                        let tw_sum: f64 = top_w.iter().sum();
                        if tw_sum > 0.0 {
                            for w in &mut top_w {
                                *w /= tw_sum;
                            }
                        }
                    }
                    (
                        top_w
                            .into_iter()
                            .map(|w| (w as f32) * self.routed_scaling_factor)
                            .collect(),
                        idx,
                    )
                }
                MoeRouterKind::SigmoidTopKWithBias => {
                    let scores: Vec<f64> = logits
                        .iter()
                        .map(|&v| 1.0_f64 / (1.0_f64 + (-f64::from(v)).exp()))
                        .collect();
                    let mut idx: Vec<usize> = (0..num_experts).collect();
                    let bias = self.e_score_correction_bias.as_deref();
                    idx.sort_by(|&a, &b| {
                        let sa = scores[a] + bias.map_or(0.0, |bs| f64::from(bs[a]));
                        let sb = scores[b] + bias.map_or(0.0, |bs| f64::from(bs[b]));
                        sb.total_cmp(&sa)
                    });
                    idx.truncate(self.top_k);
                    let mut top_w: Vec<f64> = idx.iter().map(|&i| scores[i]).collect();
                    let tw_sum: f64 = top_w.iter().sum();
                    if tw_sum > 0.0 {
                        for w in &mut top_w {
                            *w /= tw_sum;
                        }
                    }
                    (
                        top_w
                            .into_iter()
                            .map(|w| (w as f32) * self.routed_scaling_factor)
                            .collect(),
                        idx,
                    )
                }
            };

            let dst = &mut out[t * self.hidden_dim..(t + 1) * self.hidden_dim];
            for (&e_idx, &w) in selected.iter().zip(weights.iter()) {
                let y = self.routed_experts[e_idx].forward_token(x_tok, backend, ctx)?;
                for (d, &yv) in dst.iter_mut().zip(y.iter()) {
                    *d += w * yv;
                }
            }
            if let Some(shared) = &self.shared_expert {
                let ys = shared.forward_token(x_tok, backend, ctx)?;
                for (d, &yv) in dst.iter_mut().zip(ys.iter()) {
                    *d += yv;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_backend_core::{DType, DeviceDescriptor, ExecutionContext, LogicalOpKind};

    struct RefCpuBackend;
    impl ComputeBackend for RefCpuBackend {
        fn descriptor(&self) -> &DeviceDescriptor {
            unreachable!("descriptor not used in MLA unit test")
        }
        fn supports_op(&self, _op: LogicalOpKind, _dtype: DType, _backward: bool) -> bool {
            true
        }
        fn matmul_f32(
            &self,
            a: &[f32],
            b: &[f32],
            m: usize,
            k: usize,
            n: usize,
            _ctx: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = vec![0.0_f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0_f64;
                    for p in 0..k {
                        acc += f64::from(a[i * k + p]) * f64::from(b[p * n + j]);
                    }
                    out[i * n + j] = acc as f32;
                }
            }
            Ok(out)
        }
        fn rmsnorm_f32(
            &self,
            x: &[f32],
            w: &[f32],
            eps: f32,
            hidden: usize,
            _ctx: &mut ExecutionContext<'_>,
        ) -> CoreResult<Vec<f32>> {
            let mut out = x.to_vec();
            rmsnorm_rows(&mut out, w, x.len() / hidden, hidden, eps)?;
            Ok(out)
        }
    }

    fn det_linear(in_dim: usize, out_dim: usize, seed: usize) -> LinearLayer {
        let weight = (0..in_dim * out_dim)
            .map(|i| (((i * 17 + seed * 31 + 7) % 61) as f32 - 30.0) * 0.02)
            .collect();
        LinearLayer {
            in_features: in_dim,
            out_features: out_dim,
            weight,
        }
    }

    #[test]
    fn deepseek_v3_mla_latent_cache_incremental_matches_full_prefill_and_compresses_kv() {
        let hidden = 32;
        let num_heads = 4;
        let q_lora_rank = 12;
        let kv_lora_rank = 8;
        let qk_nope = 8;
        let qk_rope = 4;
        let v_dim = 8;
        let mla = MultiHeadLatentAttention {
            num_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim: qk_nope,
            qk_rope_head_dim: qk_rope,
            v_head_dim: v_dim,
            rms_eps: 1e-6,
            rope_theta: 10_000.0,
            q_a_proj: det_linear(hidden, q_lora_rank, 1),
            q_a_norm: vec![1.0; q_lora_rank],
            q_b_proj: det_linear(q_lora_rank, num_heads * (qk_nope + qk_rope), 2),
            kv_a_proj_with_mqa: det_linear(hidden, kv_lora_rank + qk_rope, 3),
            kv_a_norm: vec![1.0; kv_lora_rank],
            kv_b_proj: det_linear(kv_lora_rank, num_heads * (qk_nope + v_dim), 4),
            o_proj: det_linear(num_heads * v_dim, hidden, 5),
        };
        assert!(mla.kv_compression_ratio() > 6.0);

        let seq_len = 5;
        let x: Vec<f32> = (0..seq_len * hidden)
            .map(|i| (((i * 13 + 5) % 47) as f32 - 23.0) * 0.05)
            .collect();
        let backend = RefCpuBackend;
        let mut ctx = ExecutionContext::eager();

        // Full prefill in one shot.
        let mut cache_full = MlaLatentKvCache::new();
        let y_full = mla
            .forward_with_latent_cache(&x, seq_len, 0, &mut cache_full, &backend, &mut ctx)
            .unwrap();
        assert_eq!(cache_full.cached_len, seq_len);
        assert_eq!(
            cache_full.total_cached_scalars(),
            seq_len * (kv_lora_rank + qk_rope)
        );

        // Prefill 3 tokens + 2 incremental single-token decodes.
        let mut cache_inc = MlaLatentKvCache::new();
        let y_p = mla
            .forward_with_latent_cache(&x[..3 * hidden], 3, 0, &mut cache_inc, &backend, &mut ctx)
            .unwrap();
        let y_d1 = mla
            .forward_with_latent_cache(
                &x[3 * hidden..4 * hidden],
                1,
                3,
                &mut cache_inc,
                &backend,
                &mut ctx,
            )
            .unwrap();
        let y_d2 = mla
            .forward_with_latent_cache(
                &x[4 * hidden..5 * hidden],
                1,
                4,
                &mut cache_inc,
                &backend,
                &mut ctx,
            )
            .unwrap();

        let mut y_cat = y_p;
        y_cat.extend_from_slice(&y_d1);
        y_cat.extend_from_slice(&y_d2);
        let max_diff = y_full
            .iter()
            .zip(y_cat.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "MLA incremental decode diverged from full prefill: max_diff={max_diff:.3e}"
        );
    }

    #[test]
    fn sparse_moe_supports_qwen3_softmax_and_deepseek_v3_sigmoid_bias_with_shared_expert() {
        let hidden = 16;
        let ffn = 24;
        let make_expert = |s: usize| SwiGluExpert {
            gate_proj: det_linear(hidden, ffn, s),
            up_proj: det_linear(hidden, ffn, s + 10),
            down_proj: det_linear(ffn, hidden, s + 20),
        };
        let x: Vec<f32> = (0..3 * hidden)
            .map(|i| (((i * 11 + 3) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let backend = RefCpuBackend;
        let mut ctx = ExecutionContext::eager();

        let qwen3_moe = SparseMoeRouterBlock {
            hidden_dim: hidden,
            top_k: 2,
            router_kind: MoeRouterKind::SoftmaxTopK {
                norm_topk_prob: true,
            },
            routed_scaling_factor: 1.0,
            router_gate: det_linear(hidden, 4, 100),
            e_score_correction_bias: None,
            routed_experts: (0..4).map(|i| make_expert(i * 3 + 1)).collect(),
            shared_expert: None,
        };
        let y_q3 = qwen3_moe.forward(&x, 3, &backend, &mut ctx).unwrap();
        assert_eq!(y_q3.len(), 3 * hidden);
        assert!(y_q3.iter().all(|v| v.is_finite()));
        assert!(y_q3.iter().any(|v| v.abs() > 1e-4));

        let ds_moe = SparseMoeRouterBlock {
            hidden_dim: hidden,
            top_k: 2,
            router_kind: MoeRouterKind::SigmoidTopKWithBias,
            routed_scaling_factor: 2.5,
            router_gate: det_linear(hidden, 4, 100),
            e_score_correction_bias: Some(vec![0.1, -0.2, 0.3, 0.0]),
            routed_experts: (0..4).map(|i| make_expert(i * 3 + 1)).collect(),
            shared_expert: Some(make_expert(50)),
        };
        let y_ds = ds_moe.forward(&x, 3, &backend, &mut ctx).unwrap();
        assert_eq!(y_ds.len(), 3 * hidden);
        assert!(y_ds.iter().all(|v| v.is_finite()));
        assert_ne!(y_q3, y_ds);
    }
}
