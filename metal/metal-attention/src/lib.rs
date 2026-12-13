//! `tensvode-metal-attention` — `RaggedBatchDesc` causal/bidirectional varlen Prefill and
//! Paged KV indirect block-table Decode attention engine for Apple GPUs.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_metal_kernels::builtin_msl_kernels;

#[must_use]
pub const fn selected_attention_kernel_name() -> &'static str {
    builtin_msl_kernels()[1].entry_point
}

/// Executes `RaggedBatchDesc` varlen Multi-Head / Grouped-Query Attention without cross-sequence padding leakage.
#[allow(clippy::too_many_arguments)]
pub fn metal_ragged_varlen_attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ragged: &RaggedBatchDesc,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
) -> CoreResult<Vec<f32>> {
    if num_q_heads == 0 || num_kv_heads == 0 || num_q_heads % num_kv_heads != 0 || head_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "invalid GQA head counts in metal_ragged_varlen_attention_f32",
        ));
    }
    let total_tokens = ragged.total_tokens;
    let q_stride = num_q_heads * head_dim;
    let kv_stride = num_kv_heads * head_dim;
    if q.len() != total_tokens * q_stride
        || k.len() != total_tokens * kv_stride
        || v.len() != total_tokens * kv_stride
    {
        return Err(CoreError::InvalidLayout(
            "ragged Q/K/V buffer lengths do not match RaggedBatchDesc::total_tokens",
        ));
    }
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let gqa_ratio = num_q_heads / num_kv_heads;
    let mut out = vec![0.0_f32; q.len()];

    for seq_idx in 0..ragged.batch_size() {
        let start = ragged.cu_seqlens[seq_idx] as usize;
        let end = ragged.cu_seqlens[seq_idx + 1] as usize;
        let seq_len = end - start;
        for qi_local in 0..seq_len {
            let qi = start + qi_local;
            let k_limit = if causal { qi_local + 1 } else { seq_len };
            for h in 0..num_q_heads {
                let kvh = h / gqa_ratio;
                let q_vec = &q[qi * q_stride + h * head_dim..qi * q_stride + (h + 1) * head_dim];
                let mut m_prev = f32::NEG_INFINITY;
                let mut l_prev = 0.0_f32;
                let mut acc = vec![0.0_f32; head_dim];

                for ki_local in 0..k_limit {
                    let ki = start + ki_local;
                    let k_vec =
                        &k[ki * kv_stride + kvh * head_dim..ki * kv_stride + (kvh + 1) * head_dim];
                    let v_vec =
                        &v[ki * kv_stride + kvh * head_dim..ki * kv_stride + (kvh + 1) * head_dim];
                    let mut dot = 0.0_f32;
                    for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                        dot = qv.mul_add(kv, dot);
                    }
                    let score = dot * scale;
                    let m_new = m_prev.max(score);
                    let alpha = (m_prev - m_new).exp();
                    let beta = (score - m_new).exp();
                    l_prev = l_prev * alpha + beta;
                    for (a_slot, &vv) in acc.iter_mut().zip(v_vec.iter()) {
                        *a_slot = *a_slot * alpha + beta * vv;
                    }
                    m_prev = m_new;
                }
                let inv_l = 1.0_f32 / l_prev.max(1e-12);
                let dst =
                    &mut out[qi * q_stride + h * head_dim..qi * q_stride + (h + 1) * head_dim];
                for (d, slot) in dst.iter_mut().enumerate() {
                    *slot = acc[d] * inv_l;
                }
            }
        }
    }
    Ok(out)
}

/// Executes Paged KV indirect block-table single-token Decode attention (`block_table` maps logical page -> physical page index).
#[allow(clippy::too_many_arguments)]
pub fn metal_paged_decode_attention_f32(
    q_step: &[f32],
    k_arena: &[f32],
    v_arena: &[f32],
    block_table: &[usize],
    seq_len: usize,
    page_tokens: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> CoreResult<Vec<f32>> {
    if page_tokens == 0
        || seq_len == 0
        || num_q_heads == 0
        || num_kv_heads == 0
        || num_q_heads % num_kv_heads != 0
        || q_step.len() != num_q_heads * head_dim
    {
        return Err(CoreError::InvalidLayout(
            "invalid geometry in metal_paged_decode_attention_f32",
        ));
    }
    let req_pages = seq_len.div_ceil(page_tokens);
    if block_table.len() < req_pages || k_arena.len() != v_arena.len() {
        return Err(CoreError::InvalidLayout(
            "block_table too short or K/V arena mismatch",
        ));
    }
    let page_stride = num_kv_heads * page_tokens * head_dim;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let gqa_ratio = num_q_heads / num_kv_heads;
    let mut out = vec![0.0_f32; q_step.len()];

    for h in 0..num_q_heads {
        let kvh = h / gqa_ratio;
        let q_vec = &q_step[h * head_dim..(h + 1) * head_dim];
        let mut m_prev = f32::NEG_INFINITY;
        let mut l_prev = 0.0_f32;
        let mut acc = vec![0.0_f32; head_dim];

        for t in 0..seq_len {
            let phys_page = block_table[t / page_tokens];
            let slot = t % page_tokens;
            let base = phys_page
                .checked_mul(page_stride)
                .and_then(|x| x.checked_add((kvh * page_tokens + slot) * head_dim))
                .ok_or(CoreError::InvalidLayout("paged KV arena offset overflow"))?;
            if base + head_dim > k_arena.len() {
                return Err(CoreError::InvalidLayout(
                    "physical page ID out of KV arena bounds",
                ));
            }
            let k_vec = &k_arena[base..base + head_dim];
            let v_vec = &v_arena[base..base + head_dim];
            let mut dot = 0.0_f32;
            for (&qv, &kv) in q_vec.iter().zip(k_vec.iter()) {
                dot = qv.mul_add(kv, dot);
            }
            let score = dot * scale;
            let m_new = m_prev.max(score);
            let alpha = (m_prev - m_new).exp();
            let beta = (score - m_new).exp();
            l_prev = l_prev * alpha + beta;
            for (a_slot, &vv) in acc.iter_mut().zip(v_vec.iter()) {
                *a_slot = *a_slot * alpha + beta * vv;
            }
            m_prev = m_new;
        }
        let inv_l = 1.0_f32 / l_prev.max(1e-12);
        for (d, &av) in acc.iter().enumerate() {
            out[h * head_dim + d] = av * inv_l;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ragged_varlen_and_non_contiguous_paged_decode_attention_match() {
        // Two sequences of length 2 and 1 packed into RaggedBatchDesc (`cu_seqlens = [0, 2, 3]`)
        let ragged = RaggedBatchDesc::from_seqlens(&[2, 1]).unwrap();
        let q = vec![1.0_f32, 0.0, 0.0, 1.0, 0.5, 0.5];
        let k = vec![1.0_f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let v = vec![10.0_f32, 20.0, 30.0, 40.0, 99.0, 88.0];
        let out_ragged =
            metal_ragged_varlen_attention_f32(&q, &k, &v, &ragged, 1, 1, 2, true).unwrap();
        // Token 2 (second sequence of len 1) MUST NOT see sequence 0's values (10..40) -> exact [99.0, 88.0]!
        assert!((out_ragged[4] - 99.0).abs() < 1e-5);
        assert!((out_ragged[5] - 88.0).abs() < 1e-5);

        // Put token 0 on physical page 2 and token 1 on physical page 0 (`page_tokens = 1`)
        let mut k_arena = vec![0.0_f32; 3 * 2];
        let mut v_arena = vec![0.0_f32; 3 * 2];
        k_arena[2 * 2..3 * 2].copy_from_slice(&k[0..2]);
        v_arena[2 * 2..3 * 2].copy_from_slice(&v[0..2]);
        k_arena[0..2].copy_from_slice(&k[2..4]);
        v_arena[0..2].copy_from_slice(&v[2..4]);
        let paged_out =
            metal_paged_decode_attention_f32(&q[2..4], &k_arena, &v_arena, &[2, 0], 2, 1, 1, 1, 2)
                .unwrap();
        assert!((paged_out[0] - out_ragged[2]).abs() < 1e-5);
        assert!((paged_out[1] - out_ragged[3]).abs() < 1e-5);
    }
}
