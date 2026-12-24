//! Aligned layer slab packing and device/host backing descriptors for `Inkling-2` TVQPACK v5
//! causal execution on AMD ROCm GPUs and unified-memory APUs.

use tensvode_core_dtype::f32_to_bf16;
use tensvode_core_error::{CoreError, CoreResult};

#[cfg(unix)]
use crate::hip_memory::{HipDeviceBuffer, HipHostPinnedBuffer};
#[cfg(unix)]
use crate::hip_queue::HipStream;
use crate::rocm_inkling2_kernels::{
    RocmInkling2LayerRef, RocmInkling2ModelSpec, validate_v5_expert_format_geometry,
};
#[cfg(unix)]
use crate::rocm_uma::RocmUmaBuffer;

pub(crate) const VRAM_SAFETY_RESERVE_BYTES: u64 = 64 * 1024 * 1024;

pub(crate) fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

pub(crate) fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerOffsets {
    pub(crate) total_bytes: usize,
    pub(crate) is_swa: bool,
    pub(crate) rel_extent: usize,
    pub(crate) w13_format_tag: u8,
    pub(crate) w13_exp_bytes: u64,
    pub(crate) w13_exp_groups: u64,
    pub(crate) w2_format_tag: u8,
    pub(crate) w2_exp_bytes: u64,
    pub(crate) w2_exp_groups: u64,
    pub(crate) attn_res_queries: usize,
    pub(crate) wq: usize,
    pub(crate) wk: usize,
    pub(crate) wv: usize,
    pub(crate) wo: usize,
    pub(crate) router_w: usize,
    pub(crate) router_b: usize,
    pub(crate) sink: usize,
    pub(crate) gate: Option<usize>,
    pub(crate) rel_proj: Option<usize>,
    pub(crate) q_norm: usize,
    pub(crate) k_norm: usize,
    pub(crate) v_norm: usize,
    pub(crate) mlp_norm: usize,
    pub(crate) attn_res_q: Option<usize>,
    pub(crate) ffn_res_q: usize,
    pub(crate) k_conv: usize,
    pub(crate) v_conv: usize,
    pub(crate) k_conv_proj: Option<usize>,
    pub(crate) v_conv_proj: Option<usize>,
    pub(crate) attn_post_conv: usize,
    pub(crate) ffn_post_conv: usize,
    pub(crate) q_clip: usize,
    pub(crate) rel_clip: usize,
    pub(crate) rel_bias: usize,
    pub(crate) w13_packed: usize,
    pub(crate) w13_scales: usize,
    pub(crate) w2_packed: usize,
    pub(crate) w2_scales: usize,
}

impl LayerOffsets {
    pub(crate) fn pack_layer(
        spec: &RocmInkling2ModelSpec,
        lr: &RocmInkling2LayerRef<'_>,
    ) -> CoreResult<(Self, Vec<u8>)> {
        let h = spec.hidden_size;
        let q_dim = spec.q_dim();
        let kv_dim = spec.kv_dim();
        let n_head = spec.num_attention_heads;
        let n_head_kv = spec.num_key_value_heads;
        let d_rel = spec.relative_length.max(1);
        let n_conv = spec.sconv_kernel_size.max(1);
        let n_exp = spec.n_routed_experts;
        let inter = spec.intermediate_size;

        if lr.wq_du.len() != q_dim * h
            || lr.wk_dv.len() != kv_dim * h
            || lr.wv_dv.len() != kv_dim * h
            || lr.wo_ud.len() != h * q_dim
            || lr.router_weight.len() != n_exp * h
            || lr.router_bias.len() != n_exp
            || lr.attn_norm.len() != h
            || lr.mlp_norm.len() != h
            || lr.ffn_res_query.len() != h
            || lr.attn_k_conv.len() != kv_dim * n_conv
            || lr.attn_v_conv.len() != kv_dim * n_conv
            || lr.attn_post_conv.len() != h * n_conv
            || lr.ffn_post_conv.len() != h * n_conv
            || lr.attn_sink_proj.len() != n_head * h
            || lr.attn_q_clip.len() != q_dim
            || lr.attn_rel_clip.len() != n_head * d_rel
            || lr.attn_rel_bias.len() != lr.rel_extent.max(1) * d_rel
        {
            return Err(CoreError::InvalidLayout(
                "RocmInkling2LayerRef dense/conv/clip tensor length mismatch",
            ));
        }

        let (w13_exp_bytes, w13_exp_groups) = validate_v5_expert_format_geometry(
            lr.w13_format_tag,
            n_exp,
            2 * inter,
            h,
            lr.w13_packed,
            lr.w13_scales_f16,
            "RocmInkling2LayerRef::w13",
        )?;
        let (w2_exp_bytes, w2_exp_groups) = validate_v5_expert_format_geometry(
            lr.w2_format_tag,
            n_exp,
            h,
            inter,
            lr.w2_packed,
            lr.w2_scales_f16,
            "RocmInkling2LayerRef::w2",
        )?;

        let mut blob = Vec::new();
        let push_aligned = |buf: &mut Vec<u8>, bytes: &[u8]| -> usize {
            let rem = buf.len() % 16;
            if rem != 0 {
                buf.resize(buf.len() + (16 - rem), 0);
            }
            let off = buf.len();
            buf.extend_from_slice(bytes);
            off
        };

        let wq = push_aligned(&mut blob, &f32_to_bf16_le_bytes(lr.wq_du));
        let wk = push_aligned(&mut blob, &f32_to_bf16_le_bytes(lr.wk_dv));
        let wv = push_aligned(&mut blob, &f32_to_bf16_le_bytes(lr.wv_dv));
        let wo = push_aligned(&mut blob, &f32_to_bf16_le_bytes(lr.wo_ud));
        let router_w = push_aligned(&mut blob, &f32_to_bf16_le_bytes(lr.router_weight));
        let router_b = push_aligned(&mut blob, &f32_to_le_bytes(lr.router_bias));
        let sink = push_aligned(&mut blob, &f32_to_bf16_le_bytes(lr.attn_sink_proj));

        let gate = match lr.attn_gate_proj {
            Some(g) => {
                if g.len() != q_dim * h {
                    return Err(CoreError::InvalidLayout("attn_gate_proj length mismatch"));
                }
                Some(push_aligned(&mut blob, &f32_to_bf16_le_bytes(g)))
            }
            None => None,
        };
        let rel_proj = match lr.attn_rel_proj {
            Some(r) => {
                if r.len() != n_head * d_rel * h {
                    return Err(CoreError::InvalidLayout("attn_rel_proj length mismatch"));
                }
                Some(push_aligned(&mut blob, &f32_to_bf16_le_bytes(r)))
            }
            None => None,
        };

        let q_norm_src = lr.attn_q_inp_norm.unwrap_or(lr.attn_norm);
        let k_norm_src = lr.attn_k_inp_norm.unwrap_or(lr.attn_norm);
        let v_norm_src = lr.attn_v_inp_norm.unwrap_or(lr.attn_norm);
        if q_norm_src.len() != h || k_norm_src.len() != h || v_norm_src.len() != h {
            return Err(CoreError::InvalidLayout("attn_*_inp_norm length mismatch"));
        }
        let q_norm = push_aligned(&mut blob, &f32_to_le_bytes(q_norm_src));
        let k_norm = push_aligned(&mut blob, &f32_to_le_bytes(k_norm_src));
        let v_norm = push_aligned(&mut blob, &f32_to_le_bytes(v_norm_src));
        let mlp_norm = push_aligned(&mut blob, &f32_to_le_bytes(lr.mlp_norm));

        let (attn_res_q, attn_res_queries) = match lr.attn_res_query {
            Some(rq) => {
                let nq = rq.len() / h;
                if (nq != 1 && nq != 3) || rq.len() != nq * h {
                    return Err(CoreError::InvalidLayout(
                        "attn_res_query length must be h or 3*h",
                    ));
                }
                (Some(push_aligned(&mut blob, &f32_to_le_bytes(rq))), nq)
            }
            None => (None, 0),
        };
        let ffn_res_q = push_aligned(&mut blob, &f32_to_le_bytes(lr.ffn_res_query));

        let k_conv = push_aligned(&mut blob, &f32_to_le_bytes(lr.attn_k_conv));
        let v_conv = push_aligned(&mut blob, &f32_to_le_bytes(lr.attn_v_conv));
        let k_conv_proj = match lr.attn_k_conv_proj {
            Some(kp) => {
                if kp.len() != n_head_kv * n_conv * h {
                    return Err(CoreError::InvalidLayout("attn_k_conv_proj length mismatch"));
                }
                Some(push_aligned(&mut blob, &f32_to_bf16_le_bytes(kp)))
            }
            None => None,
        };
        let v_conv_proj = match lr.attn_v_conv_proj {
            Some(vp) => {
                if vp.len() != n_head_kv * n_conv * h {
                    return Err(CoreError::InvalidLayout("attn_v_conv_proj length mismatch"));
                }
                Some(push_aligned(&mut blob, &f32_to_bf16_le_bytes(vp)))
            }
            None => None,
        };
        let attn_post_conv = push_aligned(&mut blob, &f32_to_le_bytes(lr.attn_post_conv));
        let ffn_post_conv = push_aligned(&mut blob, &f32_to_le_bytes(lr.ffn_post_conv));
        let q_clip = push_aligned(&mut blob, &f32_to_le_bytes(lr.attn_q_clip));
        let rel_clip = push_aligned(&mut blob, &f32_to_le_bytes(lr.attn_rel_clip));
        let rel_bias = push_aligned(&mut blob, &f32_to_le_bytes(lr.attn_rel_bias));

        let w13_packed = push_aligned(&mut blob, lr.w13_packed);
        let w13_scales = push_aligned(&mut blob, &u16_to_le_bytes(lr.w13_scales_f16));
        let w2_packed = push_aligned(&mut blob, lr.w2_packed);
        let w2_scales = push_aligned(&mut blob, &u16_to_le_bytes(lr.w2_scales_f16));

        if blob.len() % 16 != 0 {
            blob.resize(blob.len() + (16 - (blob.len() % 16)), 0);
        }
        let total_bytes = blob.len();
        Ok((
            Self {
                total_bytes,
                is_swa: lr.is_swa,
                rel_extent: lr.rel_extent,
                w13_format_tag: lr.w13_format_tag,
                w13_exp_bytes,
                w13_exp_groups,
                w2_format_tag: lr.w2_format_tag,
                w2_exp_bytes,
                w2_exp_groups,
                attn_res_queries,
                wq,
                wk,
                wv,
                wo,
                router_w,
                router_b,
                sink,
                gate,
                rel_proj,
                q_norm,
                k_norm,
                v_norm,
                mlp_norm,
                attn_res_q,
                ffn_res_q,
                k_conv,
                v_conv,
                k_conv_proj,
                v_conv_proj,
                attn_post_conv,
                ffn_post_conv,
                q_clip,
                rel_clip,
                rel_bias,
                w13_packed,
                w13_scales,
                w2_packed,
                w2_scales,
            },
            blob,
        ))
    }
}

#[cfg(unix)]
#[derive(Debug)]
pub(crate) enum LayerBacking {
    Resident(Vec<RocmUmaBuffer>),
    Streamed {
        host_slabs: Vec<HipHostPinnedBuffer>,
        staging_ring: [HipDeviceBuffer; 2],
        dma_stream: HipStream,
        ring_parity: usize,
        cached_ring_layer: [Option<usize>; 2],
    },
}

#[cfg(unix)]
#[derive(Debug)]
pub(crate) struct GpuLoopCtrlSlot {
    pub(crate) rank: usize,
    pub(crate) d_down: RocmUmaBuffer,
    pub(crate) d_gain: RocmUmaBuffer,
    pub(crate) d_forget: RocmUmaBuffer,
}

#[cfg(unix)]
#[derive(Debug)]
pub(crate) struct GpuLoopLayer {
    pub(crate) d_msg_query: RocmUmaBuffer,
    pub(crate) ctrls: [GpuLoopCtrlSlot; 4],
}

#[cfg(unix)]
#[derive(Debug)]
pub(crate) struct GpuGlobalBackbone {
    pub(crate) d_embed_bf16: RocmUmaBuffer,
    pub(crate) d_embed_norm: RocmUmaBuffer,
    pub(crate) d_output_res_query: RocmUmaBuffer,
    pub(crate) d_final_norm: RocmUmaBuffer,
}
