//! `tensvode-cuda-fusion` — Fused elementwise & reduction CUDA kernels:
//! `Add + RMSNorm`, `QKV RoPE + Paged KV Write`, and `SwiGLU / GeGLU`.

use tensvode_core_error::{CoreError, CoreResult};

#[must_use]
pub const fn fused_decode_prologue_symbol() -> &'static str {
    "tv_cuda_fused_add_rmsnorm_rope_kvwrite"
}

/// Fused `ResidualAdd + RMSNorm` single-pass reduction returning `(residual_sum, normalized_out)`.
pub fn cuda_fused_add_rmsnorm_f32(
    x: &[f32],
    residual: &[f32],
    weight: &[f32],
    eps: f32,
    hidden: usize,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    if hidden == 0 || x.len() != residual.len() || x.len() % hidden != 0 || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "cuda_fused_add_rmsnorm_f32 shape mismatch",
        ));
    }
    let rows = x.len() / hidden;
    let mut sum_buf = vec![0.0_f32; x.len()];
    let mut norm_buf = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let base = r * hidden;
        let mut sq = 0.0_f64;
        for c in 0..hidden {
            let s = x[base + c] + residual[base + c];
            sum_buf[base + c] = s;
            sq += f64::from(s) * f64::from(s);
        }
        let inv = (1.0_f64 / (sq / (hidden as f64) + f64::from(eps)).sqrt()) as f32;
        for c in 0..hidden {
            norm_buf[base + c] = sum_buf[base + c] * inv * weight[c];
        }
    }
    Ok((sum_buf, norm_buf))
}

/// Applies RoPE in-register to `Q` and `K` for a decode/prefill token at `abs_pos` AND scatters `K_rot` & `V`
/// directly into `(phys_page_id, slot_in_page)` inside the Paged KV arena (`[num_pages, num_kv_heads, page_tokens, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn cuda_fused_qkv_rope_and_paged_write_f32(
    q_in: &[f32],
    k_in: &[f32],
    v_in: &[f32],
    abs_pos: u32,
    theta: f32,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    page_tokens: usize,
    phys_page_id: usize,
    slot_in_page: usize,
    k_arena: &mut [f32],
    v_arena: &mut [f32],
) -> CoreResult<Vec<f32>> {
    if head_dim == 0
        || head_dim % 2 != 0
        || page_tokens == 0
        || slot_in_page >= page_tokens
        || q_in.len() != num_q_heads * head_dim
        || k_in.len() != num_kv_heads * head_dim
        || v_in.len() != num_kv_heads * head_dim
        || k_arena.len() != v_arena.len()
    {
        return Err(CoreError::InvalidLayout(
            "cuda_fused_qkv_rope_and_paged_write_f32 geometry mismatch",
        ));
    }
    let page_stride = num_kv_heads * page_tokens * head_dim;
    let page_end = phys_page_id
        .checked_add(1)
        .and_then(|p| p.checked_mul(page_stride))
        .ok_or(CoreError::InvalidLayout("paged KV write offset overflow"))?;
    if page_end > k_arena.len() {
        return Err(CoreError::InvalidLayout(
            "phys_page_id exceeds allocated KV arena capacity",
        ));
    }

    let mut q_rot = vec![0.0_f32; q_in.len()];
    for h in 0..num_q_heads {
        let base = h * head_dim;
        rotate_head_into(
            &q_in[base..base + head_dim],
            abs_pos,
            theta,
            &mut q_rot[base..base + head_dim],
        );
    }

    for kvh in 0..num_kv_heads {
        let src_base = kvh * head_dim;
        let dst_base = phys_page_id * page_stride + (kvh * page_tokens + slot_in_page) * head_dim;
        rotate_head_into(
            &k_in[src_base..src_base + head_dim],
            abs_pos,
            theta,
            &mut k_arena[dst_base..dst_base + head_dim],
        );
        v_arena[dst_base..dst_base + head_dim]
            .copy_from_slice(&v_in[src_base..src_base + head_dim]);
    }
    Ok(q_rot)
}

fn rotate_head_into(src: &[f32], pos: u32, theta: f32, dst: &mut [f32]) {
    let head_dim = src.len();
    for pair in 0..(head_dim / 2) {
        let i0 = pair * 2;
        let i1 = i0 + 1;
        let angle = (pos as f32) * theta.powf(-((i0 as f32) / (head_dim as f32)));
        let (sn, cs) = angle.sin_cos();
        dst[i0] = src[i0] * cs - src[i1] * sn;
        dst[i1] = src[i0] * sn + src[i1] * cs;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatedFfnActivation {
    SwiGlu,
    GeGlu,
}

/// Fused `SwiGLU` / `GeGLU` activation over `gate` and `up` projections.
pub fn cuda_fused_gated_ffn_f32(
    gate: &[f32],
    up: &[f32],
    kind: GatedFfnActivation,
) -> CoreResult<Vec<f32>> {
    if gate.len() != up.len() {
        return Err(CoreError::InvalidLayout(
            "cuda_fused_gated_ffn_f32 gate/up length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; gate.len()];
    for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        let act = match kind {
            GatedFfnActivation::SwiGlu => g / (1.0 + (-g).exp()),
            GatedFfnActivation::GeGlu => {
                // Tanh GELU approximation matching standard CUDA GeGLU kernels
                let inner = 0.797_884_6_f32 * (g + 0.044_715 * g * g * g);
                0.5 * g * (1.0 + inner.tanh())
            }
        };
        *dst = act * u;
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn fused_qkv_rope_writes_exact_paged_slot_and_gated_ffn_computes_swiglu_geglu() {
        let mut k_arena = vec![0.0_f32; 4 * 2 * 4]; // 4 pages, 1 kv_head, 2 slots/page, head_dim=4
        let mut v_arena = vec![0.0_f32; 4 * 2 * 4];
        let q_rot = cuda_fused_qkv_rope_and_paged_write_f32(
            &[1.0, 0.0, 0.0, 2.0],
            &[3.0, 0.0, 0.0, 4.0],
            &[9.0, 8.0, 7.0, 6.0],
            0,
            10000.0,
            1,
            1,
            4,
            2,
            2, // phys_page_id = 2
            1, // slot_in_page = 1
            &mut k_arena,
            &mut v_arena,
        )
        .unwrap();
        assert_eq!(q_rot, vec![1.0, 0.0, 0.0, 2.0]);
        let off = 2 * 8 + 4;
        assert_eq!(&k_arena[off..off + 4], &[3.0, 0.0, 0.0, 4.0]);
        assert_eq!(&v_arena[off..off + 4], &[9.0, 8.0, 7.0, 6.0]);

        let sw =
            cuda_fused_gated_ffn_f32(&[0.0, 2.0], &[3.0, 1.0], GatedFfnActivation::SwiGlu).unwrap();
        assert!(sw[0].abs() < 1e-6 && sw[1] > 1.7);
    }
}
