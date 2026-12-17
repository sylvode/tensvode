//! Multi-GPU NVIDIA CUDA Expert-Parallel (`EP`) adapter for [`crate::ds41_real_forward`].
//!
//! Automatically binds to [`tensvode_cuda_core::global_cuda_ds41_runtime`] when compiled with
//! `--features cuda` on hosts with 1..=8 live NVIDIA GPUs (`SM70`..`SM121`). On CPU-only or
//! Metal-only builds, compiles to zero-overhead `None` stubs.

use tensvode_core_error::CoreResult;

use crate::ds41_real_metal::DS41_VERIFY_MAX_BATCH;
use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LinearWeight};

#[cfg(feature = "cuda")]
mod imp {
    use tensvode_core_error::CoreResult;
    use tensvode_cuda_core::{
        CUDA_DS41_MAX_BATCH, CudaDs41DedupExpertRef, CudaDs41LinearRef, CudaDs41SharedExpertRef,
        global_cuda_ds41_runtime,
    };

    use crate::ds41_real_metal::{DS41_VERIFY_MAX_BATCH, weight_buf_cache_id};
    use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LinearWeight};

    const MIN_CUDA_ELEMS: usize = 4_096;
    /// Minimum output row count to trigger Row-Sharded Multi-GPU Tensor-Parallel (`TP`) GEMM
    /// (accelerates `wq_b` `[32,768, 1,536]` and `lm_head` `[129,280, 5,120]` across all GPUs!).
    const MIN_CUDA_TP_ROWS: usize = 16_384;

    #[must_use]
    pub(crate) fn cuda_ds41_gpu_count() -> usize {
        global_cuda_ds41_runtime().map_or(0, |rt| rt.gpu_count())
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn cuda_ds41_graph_capture_ready() -> bool {
        global_cuda_ds41_runtime().is_some_and(|rt| rt.supports_cuda_graph_capture())
    }

    fn as_cuda_ref(w: &Ds41LinearWeight) -> Option<CudaDs41LinearRef<'_>> {
        match w {
            Ds41LinearWeight::Fp8Block32 {
                rows,
                cols,
                weights,
                scales,
            } => Some(CudaDs41LinearRef::Fp8Block32 {
                id: weight_buf_cache_id(weights),
                weights: weights.as_bytes(),
                scales: scales.as_bytes(),
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Mxfp4 {
                rows,
                cols,
                i8_packed,
                scales,
            } => Some(CudaDs41LinearRef::Mxfp4 {
                id: weight_buf_cache_id(i8_packed),
                packed: i8_packed.as_bytes(),
                scales: scales.as_bytes(),
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Bf16 { rows, cols, data } => Some(CudaDs41LinearRef::Bf16 {
                id: weight_buf_cache_id(data),
                data: data.as_bytes(),
                rows: *rows,
                cols: *cols,
            }),
            Ds41LinearWeight::Ih4Swar {
                rows,
                cols,
                group_size,
                bits_per_4,
                swar_words,
                scales,
            } => Some(CudaDs41LinearRef::Ih4Swar {
                id: weight_buf_cache_id(swar_words),
                swar_words_bytes: swar_words.as_bytes(),
                scales_bytes: scales.as_bytes(),
                rows: *rows,
                cols: *cols,
                group_size: *group_size,
                bits_per_4: *bits_per_4,
            }),
            Ds41LinearWeight::F32 { .. } | Ds41LinearWeight::QuantMatrix(_) => None,
        }
    }

    pub(crate) fn try_cuda_resident_gemv(
        w: &Ds41LinearWeight,
        x: &[f32],
        round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        let rt = global_cuda_ds41_runtime()?;
        let r = as_cuda_ref(w)?;
        if r.rows().saturating_mul(r.cols()) < MIN_CUDA_ELEMS {
            return None;
        }
        if rt.gpu_count() >= 2 && r.rows() >= MIN_CUDA_TP_ROWS {
            Some(rt.batch_gemm_tp(r, x, 1, round_bf16))
        } else {
            Some(rt.batch_gemm_on_gpu(0, r, x, 1, round_bf16))
        }
    }

    pub(crate) fn try_cuda_batch_gemm(
        w: &Ds41LinearWeight,
        x_flat: &[f32],
        m_tokens: usize,
        round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return None;
        }
        let rt = global_cuda_ds41_runtime()?;
        let r = as_cuda_ref(w)?;
        if r.rows().saturating_mul(r.cols()) < MIN_CUDA_ELEMS {
            return None;
        }
        if rt.gpu_count() >= 2 && r.rows() >= MIN_CUDA_TP_ROWS {
            Some(rt.batch_gemm_tp(r, x_flat, m_tokens, round_bf16))
        } else {
            Some(rt.batch_gemm_on_gpu(0, r, x_flat, m_tokens, round_bf16))
        }
    }

    pub(crate) fn try_cuda_batch_gemm_group(
        ws: &[(&Ds41LinearWeight, bool)],
        x_flat: &[f32],
        m_tokens: usize,
    ) -> Option<CoreResult<Vec<Vec<f32>>>> {
        if ws.is_empty() || m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return None;
        }
        let rt = global_cuda_ds41_runtime()?;
        let mut refs = Vec::with_capacity(ws.len());
        for &(w, round_bf16) in ws {
            let r = as_cuda_ref(w)?;
            if r.rows().saturating_mul(r.cols()) < MIN_CUDA_ELEMS {
                return None;
            }
            // Large projections (`wq_b` / `lm_head`) benefit more from multi-GPU TP than single-GPU group.
            if rt.gpu_count() >= 2 && r.rows() >= MIN_CUDA_TP_ROWS {
                return None;
            }
            refs.push((r, round_bf16));
        }
        Some(rt.batch_gemm_group_on_gpu(0, &refs, x_flat, m_tokens))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_cuda_batch_wo_ab(
        wo_a: &Ds41LinearWeight,
        o_groups: usize,
        o_rank: usize,
        group_in: usize,
        wo_b: &Ds41LinearWeight,
        o_flat: &[f32],
        m_tokens: usize,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return None;
        }
        let rt = global_cuda_ds41_runtime()?;
        let ra = as_cuda_ref(wo_a)?;
        if matches!(ra, CudaDs41LinearRef::Mxfp4 { .. }) {
            return None;
        }
        let rb = as_cuda_ref(wo_b)?;
        if ra.rows().saturating_mul(ra.cols()) < MIN_CUDA_ELEMS
            || rb.rows().saturating_mul(rb.cols()) < MIN_CUDA_ELEMS
        {
            return None;
        }
        Some(rt.batch_wo_ab_on_gpu(0, ra, o_groups, o_rank, group_in, rb, o_flat, m_tokens))
    }

    pub(crate) fn try_cuda_resident_moe_ep(
        x: &[f32],
        routed: &[(usize, &Ds41ExpertWeights, f32)],
        shared_w1: &Ds41LinearWeight,
        shared_w2: &Ds41LinearWeight,
        shared_w3: &Ds41LinearWeight,
        swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        let rt = global_cuda_ds41_runtime()?;
        let sh = CudaDs41SharedExpertRef {
            w1: as_cuda_ref(shared_w1)?,
            w2: as_cuda_ref(shared_w2)?,
            w3: as_cuda_ref(shared_w3)?,
        };
        if sh.w1.rows().saturating_mul(sh.w1.cols()) < MIN_CUDA_ELEMS {
            return None;
        }
        let mut r_refs = Vec::with_capacity(routed.len());
        for &(eid, exp, rw) in routed {
            let mut rw8 = [0.0_f32; CUDA_DS41_MAX_BATCH];
            rw8[0] = rw;
            r_refs.push(CudaDs41DedupExpertRef {
                expert_id: eid,
                w1: as_cuda_ref(&exp.w1)?,
                w2: as_cuda_ref(&exp.w2)?,
                w3: as_cuda_ref(&exp.w3)?,
                token_mask: 1_u32,
                route_weights: rw8,
            });
        }
        Some(rt.batch_moe_dedup_ep(x, 1, &r_refs, sh, swiglu_limit))
    }

    pub(crate) fn try_cuda_batch_moe_dedup_ep(
        x_flat: &[f32],
        m_tokens: usize,
        unique_routed: &[(usize, &Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
        shared_w1: &Ds41LinearWeight,
        shared_w2: &Ds41LinearWeight,
        shared_w3: &Ds41LinearWeight,
        swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        if m_tokens == 0 || m_tokens > CUDA_DS41_MAX_BATCH {
            return None;
        }
        let rt = global_cuda_ds41_runtime()?;
        let sh = CudaDs41SharedExpertRef {
            w1: as_cuda_ref(shared_w1)?,
            w2: as_cuda_ref(shared_w2)?,
            w3: as_cuda_ref(shared_w3)?,
        };
        if sh.w1.rows().saturating_mul(sh.w1.cols()) < MIN_CUDA_ELEMS {
            return None;
        }
        let mut r_refs = Vec::with_capacity(unique_routed.len());
        for &(eid, exp, mask, weights) in unique_routed {
            r_refs.push(CudaDs41DedupExpertRef {
                expert_id: eid,
                w1: as_cuda_ref(&exp.w1)?,
                w2: as_cuda_ref(&exp.w2)?,
                w3: as_cuda_ref(&exp.w3)?,
                token_mask: mask,
                route_weights: weights,
            });
        }
        Some(rt.batch_moe_dedup_ep(x_flat, m_tokens, &r_refs, sh, swiglu_limit))
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use tensvode_core_error::CoreResult;

    use crate::ds41_real_metal::DS41_VERIFY_MAX_BATCH;
    use crate::ds41_real_weights::{Ds41ExpertWeights, Ds41LinearWeight};

    #[must_use]
    pub(crate) const fn cuda_ds41_gpu_count() -> usize {
        0
    }

    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn cuda_ds41_graph_capture_ready() -> bool {
        false
    }

    pub(crate) fn try_cuda_resident_gemv(
        _w: &Ds41LinearWeight,
        _x: &[f32],
        _round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_cuda_batch_gemm(
        _w: &Ds41LinearWeight,
        _x_flat: &[f32],
        _m_tokens: usize,
        _round_bf16: bool,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_cuda_batch_gemm_group(
        _ws: &[(&Ds41LinearWeight, bool)],
        _x_flat: &[f32],
        _m_tokens: usize,
    ) -> Option<CoreResult<Vec<Vec<f32>>>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_cuda_batch_wo_ab(
        _wo_a: &Ds41LinearWeight,
        _o_groups: usize,
        _o_rank: usize,
        _group_in: usize,
        _wo_b: &Ds41LinearWeight,
        _o_flat: &[f32],
        _m_tokens: usize,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_cuda_resident_moe_ep(
        _x: &[f32],
        _routed: &[(usize, &Ds41ExpertWeights, f32)],
        _shared_w1: &Ds41LinearWeight,
        _shared_w2: &Ds41LinearWeight,
        _shared_w3: &Ds41LinearWeight,
        _swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }

    pub(crate) fn try_cuda_batch_moe_dedup_ep(
        _x_flat: &[f32],
        _m_tokens: usize,
        _unique_routed: &[(usize, &Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
        _shared_w1: &Ds41LinearWeight,
        _shared_w2: &Ds41LinearWeight,
        _shared_w3: &Ds41LinearWeight,
        _swiglu_limit: f32,
    ) -> Option<CoreResult<Vec<f32>>> {
        None
    }
}

pub(crate) fn cuda_ds41_gpu_count() -> usize {
    imp::cuda_ds41_gpu_count()
}

#[allow(dead_code)]
pub(crate) fn cuda_ds41_graph_capture_ready() -> bool {
    imp::cuda_ds41_graph_capture_ready()
}

pub(crate) fn try_cuda_resident_gemv(
    w: &Ds41LinearWeight,
    x: &[f32],
    round_bf16: bool,
) -> Option<CoreResult<Vec<f32>>> {
    imp::try_cuda_resident_gemv(w, x, round_bf16)
}

pub(crate) fn try_cuda_batch_gemm(
    w: &Ds41LinearWeight,
    x_flat: &[f32],
    m_tokens: usize,
    round_bf16: bool,
) -> Option<CoreResult<Vec<f32>>> {
    imp::try_cuda_batch_gemm(w, x_flat, m_tokens, round_bf16)
}

pub(crate) fn try_cuda_batch_gemm_group(
    ws: &[(&Ds41LinearWeight, bool)],
    x_flat: &[f32],
    m_tokens: usize,
) -> Option<CoreResult<Vec<Vec<f32>>>> {
    imp::try_cuda_batch_gemm_group(ws, x_flat, m_tokens)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_cuda_batch_wo_ab(
    wo_a: &Ds41LinearWeight,
    o_groups: usize,
    o_rank: usize,
    group_in: usize,
    wo_b: &Ds41LinearWeight,
    o_flat: &[f32],
    m_tokens: usize,
) -> Option<CoreResult<Vec<f32>>> {
    imp::try_cuda_batch_wo_ab(wo_a, o_groups, o_rank, group_in, wo_b, o_flat, m_tokens)
}

pub(crate) fn try_cuda_resident_moe_ep(
    x: &[f32],
    routed: &[(usize, &Ds41ExpertWeights, f32)],
    shared_w1: &Ds41LinearWeight,
    shared_w2: &Ds41LinearWeight,
    shared_w3: &Ds41LinearWeight,
    swiglu_limit: f32,
) -> Option<CoreResult<Vec<f32>>> {
    imp::try_cuda_resident_moe_ep(x, routed, shared_w1, shared_w2, shared_w3, swiglu_limit)
}

pub(crate) fn try_cuda_batch_moe_dedup_ep(
    x_flat: &[f32],
    m_tokens: usize,
    unique_routed: &[(usize, &Ds41ExpertWeights, u32, [f32; DS41_VERIFY_MAX_BATCH])],
    shared_w1: &Ds41LinearWeight,
    shared_w2: &Ds41LinearWeight,
    shared_w3: &Ds41LinearWeight,
    swiglu_limit: f32,
) -> Option<CoreResult<Vec<f32>>> {
    imp::try_cuda_batch_moe_dedup_ep(
        x_flat,
        m_tokens,
        unique_routed,
        shared_w1,
        shared_w2,
        shared_w3,
        swiglu_limit,
    )
}
