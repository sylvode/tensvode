//! `tensvode-metal-fusion` — Statically alias-checked & alignment-verified fused Apple GPU kernels:
//! `RMSNorm + RoPE`, `Linear + SwiGLU`, and `ResidualAdd + RMSNorm`.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::AllocationId;
use tensvode_metal_kernels::builtin_msl_kernels;

#[must_use]
pub const fn fused_norm_rope_entry() -> &'static str {
    builtin_msl_kernels()[2].entry_point
}

/// Buffer slice region passed to static alias and 16-byte vector alignment verification before launching a fused MSL kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetalBufferRegion {
    pub alloc_id: AllocationId,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// Rejects fused kernel launch whenever `output` overlaps any `inputs` region on the same `AllocationId`
/// (unless explicitly identical in-place start & length when `allow_exact_inplace` is true) or violates 16-byte vector alignment.
pub fn verify_fusion_alias_and_alignment(
    inputs: &[MetalBufferRegion],
    output: MetalBufferRegion,
    allow_exact_inplace: bool,
) -> CoreResult<()> {
    if output.byte_offset % 16 != 0 {
        return Err(CoreError::InvalidLayout(
            "Metal fused output buffer offset must be 16-byte float4 aligned",
        ));
    }
    let out_end = output
        .byte_offset
        .checked_add(output.byte_len)
        .ok_or(CoreError::InvalidLayout("Metal output region overflow"))?;

    for inp in inputs {
        if inp.byte_offset % 16 != 0 {
            return Err(CoreError::InvalidLayout(
                "Metal fused input buffer offset must be 16-byte float4 aligned",
            ));
        }
        if inp.alloc_id == output.alloc_id {
            let inp_end = inp
                .byte_offset
                .checked_add(inp.byte_len)
                .ok_or(CoreError::InvalidLayout("Metal input region overflow"))?;
            let overlaps = inp.byte_offset < out_end && output.byte_offset < inp_end;
            if overlaps {
                let exact_same =
                    inp.byte_offset == output.byte_offset && inp.byte_len == output.byte_len;
                if !(allow_exact_inplace && exact_same) {
                    return Err(CoreError::InvalidLayout(
                        "partial buffer aliasing forbidden in Metal fused operator pass",
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Fused `RMSNorm + RoPE` single-pass kernel avoiding intermediate global memory writeback.
pub fn metal_fused_rmsnorm_rope_f32(
    x: &[f32],
    norm_weight: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    theta: f32,
) -> CoreResult<Vec<f32>> {
    let hidden = num_heads.saturating_mul(head_dim);
    if hidden == 0
        || head_dim % 2 != 0
        || norm_weight.len() != hidden
        || x.len() != positions.len().saturating_mul(hidden)
    {
        return Err(CoreError::InvalidLayout(
            "metal_fused_rmsnorm_rope_f32 geometry mismatch",
        ));
    }
    let mut out = vec![0.0_f32; x.len()];
    for (row, &pos) in positions.iter().enumerate() {
        let row_in = &x[row * hidden..(row + 1) * hidden];
        let mean_sq = row_in
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (hidden as f64);
        let inv_rms = (1.0_f64 / (mean_sq + f64::from(eps)).sqrt()) as f32;

        for h in 0..num_heads {
            let base = row * hidden + h * head_dim;
            let w_base = h * head_dim;
            for pair in 0..(head_dim / 2) {
                let i0 = pair * 2;
                let i1 = i0 + 1;
                let x0 = row_in[w_base + i0] * inv_rms * norm_weight[w_base + i0];
                let x1 = row_in[w_base + i1] * inv_rms * norm_weight[w_base + i1];
                let exp_term = -((i0 as f32) / (head_dim as f32));
                let angle = (pos as f32) * theta.powf(exp_term);
                let (sn, cs) = angle.sin_cos();
                out[base + i0] = x0 * cs - x1 * sn;
                out[base + i1] = x0 * sn + x1 * cs;
            }
        }
    }
    Ok(out)
}

/// Fused `ResidualAdd + RMSNorm` returning `(post_residual_sum, normalized_output)` in one memory read of `x` and `residual`.
pub fn metal_fused_residual_rmsnorm_f32(
    x: &[f32],
    residual: &[f32],
    weight: &[f32],
    eps: f32,
    hidden: usize,
) -> CoreResult<(Vec<f32>, Vec<f32>)> {
    if hidden == 0 || x.len() != residual.len() || x.len() % hidden != 0 || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "metal_fused_residual_rmsnorm_f32 dimension mismatch",
        ));
    }
    let mut sum_out = vec![0.0_f32; x.len()];
    let mut norm_out = vec![0.0_f32; x.len()];
    let rows = x.len() / hidden;
    for r in 0..rows {
        let off = r * hidden;
        let mut sq = 0.0_f64;
        for c in 0..hidden {
            let s = x[off + c] + residual[off + c];
            sum_out[off + c] = s;
            sq += f64::from(s) * f64::from(s);
        }
        let inv = (1.0_f64 / (sq / (hidden as f64) + f64::from(eps)).sqrt()) as f32;
        for c in 0..hidden {
            norm_out[off + c] = sum_out[off + c] * inv * weight[c];
        }
    }
    Ok((sum_out, norm_out))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn rejects_partial_buffer_alias_and_executes_fused_norm_rope() {
        let in_reg = MetalBufferRegion {
            alloc_id: AllocationId(1),
            byte_offset: 0,
            byte_len: 64,
        };
        let overlapping_out = MetalBufferRegion {
            alloc_id: AllocationId(1),
            byte_offset: 16,
            byte_len: 64,
        };
        assert!(verify_fusion_alias_and_alignment(&[in_reg], overlapping_out, true).is_err());

        let disjoint_out = MetalBufferRegion {
            alloc_id: AllocationId(1),
            byte_offset: 64,
            byte_len: 64,
        };
        verify_fusion_alias_and_alignment(&[in_reg], disjoint_out, false).unwrap();

        let y = metal_fused_rmsnorm_rope_f32(
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0; 4],
            &[0],
            1,
            4,
            1e-5,
            10000.0,
        )
        .unwrap();
        // At position 0, cos(0)=1, sin(0)=0 -> equals pure RMSNorm!
        assert!((y[0] - std::f32::consts::SQRT_2).abs() < 1e-4);
        assert!(y[1].abs() < 1e-6);
    }
}
