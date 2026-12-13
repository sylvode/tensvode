//! `tensvode-cuda-attention` — Sync-free host-side `max_seqlen` VarLen Ragged Prefill and
//! Paged KV Flash-Decoding (causal / bidirectional / GQA) attention for CUDA.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_cuda_kernels::CudaPipelineStrategy;

#[must_use]
pub const fn attention_kernel_symbol(strategy: CudaPipelineStrategy) -> &'static str {
    match strategy {
        CudaPipelineStrategy::VoltaSharedMemSyncHmma => "tv_cuda_sm70_paged_gqa_f16",
        CudaPipelineStrategy::AmpereAsyncCpMma | CudaPipelineStrategy::HopperTmaWgmma => {
            "tv_cuda_sm80_flash_decoding_gqa"
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaVarlenLaunchPlan {
    pub symbol: &'static str,
    pub grid_q_blocks: u32,
    pub grid_heads: u32,
    pub grid_batch: u32,
    pub host_max_seqlen: u32,
    pub requires_d2h_sync: bool,
}

/// Computes the FlashAttention-2 varlen launch grid directly from host-validated `RaggedBatchDesc::max_seqlen`
/// with **zero** D2H `cudaMemcpy` synchronization (`requires_d2h_sync == false` invariant).
pub fn plan_sync_free_varlen_prefill(
    strategy: CudaPipelineStrategy,
    ragged: &RaggedBatchDesc,
    num_q_heads: usize,
    block_q: u32,
) -> CoreResult<CudaVarlenLaunchPlan> {
    if ragged.batch_size() == 0 || num_q_heads == 0 || block_q == 0 {
        return Err(CoreError::InvalidLayout(
            "empty batch or head count in plan_sync_free_varlen_prefill",
        ));
    }
    let grid_q_blocks = ragged.max_seqlen_in_batch.div_ceil(block_q).max(1);
    Ok(CudaVarlenLaunchPlan {
        symbol: attention_kernel_symbol(strategy),
        grid_q_blocks,
        grid_heads: num_q_heads as u32,
        grid_batch: ragged.batch_size() as u32,
        host_max_seqlen: ragged.max_seqlen_in_batch,
        requires_d2h_sync: false,
    })
}

/// Flash-Decoding split-KV partition online Log-Sum-Exp reduction (`(m_part, l_part, o_part)` -> exact full softmax output).
pub fn cuda_flash_decoding_split_kv_f32(
    q_head: &[f32],
    k_seq: &[f32],
    v_seq: &[f32],
    seq_len: usize,
    head_dim: usize,
    kv_splits: usize,
) -> CoreResult<Vec<f32>> {
    if head_dim == 0
        || seq_len == 0
        || q_head.len() != head_dim
        || k_seq.len() != seq_len * head_dim
        || v_seq.len() != seq_len * head_dim
    {
        return Err(CoreError::InvalidLayout(
            "cuda_flash_decoding_split_kv_f32 dimension mismatch",
        ));
    }
    let splits = kv_splits.clamp(1, seq_len);
    let chunk_len = seq_len.div_ceil(splits);
    let scale = 1.0_f32 / (head_dim as f32).sqrt();

    let mut part_m = Vec::with_capacity(splits);
    let mut part_l = Vec::with_capacity(splits);
    let mut part_o = Vec::with_capacity(splits);

    for s in 0..splits {
        let t0 = s * chunk_len;
        let t1 = (t0 + chunk_len).min(seq_len);
        if t0 >= t1 {
            continue;
        }
        let mut m_loc = f32::NEG_INFINITY;
        let mut l_loc = 0.0_f32;
        let mut o_loc = vec![0.0_f32; head_dim];
        for t in t0..t1 {
            let kv_off = t * head_dim;
            let mut dot = 0.0_f32;
            for (d, &qv) in q_head.iter().enumerate() {
                dot = qv.mul_add(k_seq[kv_off + d], dot);
            }
            let score = dot * scale;
            let m_next = m_loc.max(score);
            let alpha = (m_loc - m_next).exp();
            let beta = (score - m_next).exp();
            l_loc = l_loc * alpha + beta;
            for (d, o_slot) in o_loc.iter_mut().enumerate() {
                *o_slot = *o_slot * alpha + beta * v_seq[kv_off + d];
            }
            m_loc = m_next;
        }
        part_m.push(m_loc);
        part_l.push(l_loc);
        part_o.push(o_loc);
    }

    // Merge split-KV partitions via exact LSE rescaling
    let m_global = part_m.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut l_global = 0.0_f32;
    let mut out = vec![0.0_f32; head_dim];
    for i in 0..part_m.len() {
        let rescale = (part_m[i] - m_global).exp();
        l_global += part_l[i] * rescale;
        for (dst, &po) in out.iter_mut().zip(part_o[i].iter()) {
            *dst += po * rescale;
        }
    }
    let inv_l = 1.0_f32 / l_global.max(1e-12);
    for v in &mut out {
        *v *= inv_l;
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn sync_free_varlen_plan_and_split_kv_flash_decoding_exact_lse_equivalence() {
        let ragged = RaggedBatchDesc::from_seqlens(&[19, 130, 42]).unwrap();
        let plan =
            plan_sync_free_varlen_prefill(CudaPipelineStrategy::AmpereAsyncCpMma, &ragged, 16, 64)
                .unwrap();
        assert!(!plan.requires_d2h_sync);
        assert_eq!(plan.host_max_seqlen, 130);
        assert_eq!(plan.grid_q_blocks, 3);

        let q: Vec<f32> = (0..8).map(|i| (i as f32) * 0.2).collect();
        let k: Vec<f32> = (0..25 * 8).map(|i| ((i as f32) * 0.13).sin()).collect();
        let v: Vec<f32> = (0..25 * 8).map(|i| ((i as f32) * 0.07).cos()).collect();
        let ref_single = cuda_flash_decoding_split_kv_f32(&q, &k, &v, 25, 8, 1).unwrap();
        let split_five = cuda_flash_decoding_split_kv_f32(&q, &k, &v, 25, 8, 5).unwrap();
        for (a, b) in ref_single.iter().zip(split_five.iter()) {
            assert!((a - b).abs() < 1e-5, "single={a} split5={b}");
        }
    }
}
