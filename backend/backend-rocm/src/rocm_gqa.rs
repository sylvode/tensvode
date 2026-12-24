//! Multi-head / grouped-query causal GQA operator (`tv_rocm_causal_gqa_f32`) supporting arbitrary
//! `head_dim` (`128`, `256`, `257`, ...), per-(batch, head) KV addressing, SWA windowing, virtual
//! zero-logit attention sink, relative position bias, and sigmoid output gating.

#![allow(unsafe_code)]

#[cfg(unix)]
use core::ffi::c_void;
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use tensvode_backend_device::ExecutionChannel;
use tensvode_core_error::{CoreError, CoreResult};

#[cfg(unix)]
use crate::RocmBackendHandle;
#[cfg(unix)]
use crate::dense::{
    ROCM_DENSE_KERNEL_NAMES, ROCM_DENSE_MODULE_LABEL, build_rocm_dense_kernels_source,
};
#[cfg(unix)]
use crate::hip_memory::HipDeviceBuffer;
use crate::hip_memory::validate_positive_dim_u32;
#[cfg(unix)]
use crate::hip_module::HipKernelLaunchConfig;
#[cfg(unix)]
use crate::hip_queue::{HipStream, combine_primary_and_cleanup};

/// Parameters for multi-head / grouped-query causal GQA execution (`tv_rocm_causal_gqa_f32`).
#[derive(Clone, Copy, Debug)]
pub struct RocmCausalGqaParams<'a> {
    pub q: &'a [f32],
    pub k_cache: &'a [f32],
    pub v_cache: &'a [f32],
    pub sink_bias: Option<&'a [f32]>,
    pub rel_q: Option<&'a [f32]>,
    pub rel_bias: Option<&'a [f32]>,
    pub gate_logits: Option<&'a [f32]>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub query_pos: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub window_size: Option<usize>,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub use_virtual_zero_sink: bool,
    pub qk_scale: f32,
}

pub(crate) fn validate_causal_gqa_params(p: &RocmCausalGqaParams<'_>) -> CoreResult<()> {
    let _ = validate_positive_dim_u32(p.batch_size, "GQA batch_size must be non-zero u32")?;
    let _ = validate_positive_dim_u32(p.seq_len, "GQA seq_len must be non-zero u32")?;
    let _ = validate_positive_dim_u32(p.num_q_heads, "GQA num_q_heads must be non-zero u32")?;
    let _ = validate_positive_dim_u32(p.num_kv_heads, "GQA num_kv_heads must be non-zero u32")?;
    let _ = validate_positive_dim_u32(p.head_dim, "GQA head_dim must be non-zero u32")?;
    if p.num_kv_heads > p.num_q_heads || !p.num_q_heads.is_multiple_of(p.num_kv_heads) {
        return Err(CoreError::InvalidLayout(
            "GQA num_q_heads must be divisible by num_kv_heads",
        ));
    }
    if !p.qk_scale.is_finite() || p.qk_scale <= 0.0 {
        return Err(CoreError::InvalidLayout(
            "GQA qk_scale must be finite and positive",
        ));
    }
    let bh = p
        .batch_size
        .checked_mul(p.num_q_heads)
        .ok_or(CoreError::InvalidLayout("GQA batch*heads overflow"))?;
    let _ = validate_positive_dim_u32(bh, "GQA batch*heads exceeds u32")?;
    let q_expected = bh
        .checked_mul(p.head_dim)
        .ok_or(CoreError::InvalidLayout("GQA q len overflow"))?;
    let kv_expected = p
        .batch_size
        .checked_mul(p.seq_len)
        .and_then(|v| v.checked_mul(p.num_kv_heads))
        .and_then(|v| v.checked_mul(p.head_dim))
        .ok_or(CoreError::InvalidLayout("GQA kv_cache len overflow"))?;
    if p.q.len() != q_expected || p.k_cache.len() != kv_expected || p.v_cache.len() != kv_expected {
        return Err(CoreError::InvalidLayout(
            "GQA q / k_cache / v_cache slice lengths do not match geometry",
        ));
    }
    if let Some(sb) = p.sink_bias
        && sb.len() != bh
    {
        return Err(CoreError::InvalidLayout("GQA sink_bias length mismatch"));
    }
    if p.rel_q.is_some() != p.rel_bias.is_some() {
        return Err(CoreError::InvalidLayout(
            "GQA rel_q and rel_bias must be provided together",
        ));
    }
    if let (Some(rq), Some(rb)) = (p.rel_q, p.rel_bias)
        && (p.d_rel == 0
            || p.rel_extent == 0
            || rq.len() != bh * p.d_rel
            || rb.len() != p.rel_extent * p.d_rel)
    {
        return Err(CoreError::InvalidLayout(
            "GQA rel_q / rel_bias dimensions invalid",
        ));
    }
    if let Some(gl) = p.gate_logits
        && gl.len() != q_expected
    {
        return Err(CoreError::InvalidLayout("GQA gate_logits length mismatch"));
    }
    Ok(())
}

/// Exact CPU reference for [`RocmCausalGqaParams`] used for numeric parity verification.
pub fn causal_gqa_cpu_reference(p: &RocmCausalGqaParams<'_>) -> CoreResult<Vec<f32>> {
    validate_causal_gqa_params(p)?;
    let total_bh = p.batch_size * p.num_q_heads;
    let mut out = vec![0.0_f32; total_bh * p.head_dim];
    let group_size = (p.num_q_heads / p.num_kv_heads).max(1);
    let valid_end = (p.query_pos + 1).min(p.seq_len);
    let win_start = match p.window_size {
        Some(w) if w > 0 && valid_end > w => valid_end - w,
        _ => 0,
    };

    for bh in 0..total_bh {
        let b = bh / p.num_q_heads;
        let h = bh % p.num_q_heads;
        let kh = (h / group_size).min(p.num_kv_heads - 1);
        let q_bh = &p.q[bh * p.head_dim..(bh + 1) * p.head_dim];
        let sink_h = p.sink_bias.map_or(0.0_f32, |sb| sb[bh]);

        let mut max_s = if p.use_virtual_zero_sink {
            0.0_f32
        } else {
            f32::NEG_INFINITY
        };
        let mut scores = Vec::with_capacity(valid_end.saturating_sub(win_start));
        for pos in win_start..valid_end {
            let kv_off = (((b * p.seq_len + pos) * p.num_kv_heads) + kh) * p.head_dim;
            let k_vec = &p.k_cache[kv_off..kv_off + p.head_dim];
            let dot: f32 = q_bh.iter().zip(k_vec.iter()).map(|(a, c)| a * c).sum();
            let dist = p.query_pos.saturating_sub(pos);
            let rel_term = match (p.rel_q, p.rel_bias) {
                (Some(rq), Some(rb)) if dist < p.rel_extent => {
                    let rq_h = &rq[bh * p.d_rel..(bh + 1) * p.d_rel];
                    let rb_d = &rb[dist * p.d_rel..(dist + 1) * p.d_rel];
                    rq_h.iter().zip(rb_d.iter()).map(|(a, c)| a * c).sum()
                }
                _ => 0.0_f32,
            };
            let s = dot * p.qk_scale + rel_term - sink_h;
            if s > max_s {
                max_s = s;
            }
            scores.push((pos, s));
        }

        let mut denom = if p.use_virtual_zero_sink {
            (-max_s).exp()
        } else {
            0.0_f32
        };
        for &(_, s) in &scores {
            denom += (s - max_s).exp();
        }
        let inv_denom = if denom > 0.0 { 1.0_f32 / denom } else { 0.0 };
        let out_bh = &mut out[bh * p.head_dim..(bh + 1) * p.head_dim];
        for &(pos, s) in &scores {
            let w = (s - max_s).exp() * inv_denom;
            let kv_off = (((b * p.seq_len + pos) * p.num_kv_heads) + kh) * p.head_dim;
            let v_vec = &p.v_cache[kv_off..kv_off + p.head_dim];
            for d in 0..p.head_dim {
                out_bh[d] += w * v_vec[d];
            }
        }
        if let Some(gl) = p.gate_logits {
            let g_bh = &gl[bh * p.head_dim..(bh + 1) * p.head_dim];
            for d in 0..p.head_dim {
                out_bh[d] *= 1.0_f32 / (1.0_f32 + (-g_bh[d]).exp());
            }
        }
    }
    Ok(out)
}

/// Launches multi-head / grouped-query causal GQA (`tv_rocm_causal_gqa_f32`) on AMD ROCm GPU.
#[cfg(unix)]
pub fn causal_gqa_f32_rocm(
    backend: &RocmBackendHandle,
    p: &RocmCausalGqaParams<'_>,
) -> CoreResult<Vec<f32>> {
    validate_causal_gqa_params(p)?;
    backend.ensure_dispatch_permitted(ExecutionChannel::PublicDispatch)?;
    let drv = backend.live_driver()?;
    let ordinal = backend.device_ordinal();
    let src = build_rocm_dense_kernels_source();
    let module =
        backend.get_or_load_module(ROCM_DENSE_MODULE_LABEL, &src, ROCM_DENSE_KERNEL_NAMES)?;

    let stream = HipStream::new(Arc::clone(drv), ordinal)?;
    let d_q = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, p.q)?;
    let d_k = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, p.k_cache)?;
    let d_v = HipDeviceBuffer::from_f32_slice(Arc::clone(drv), ordinal, p.v_cache)?;
    let d_sink = match p.sink_bias {
        Some(sb) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            sb,
        )?),
        None => None,
    };
    let d_rel_q = match p.rel_q {
        Some(rq) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            rq,
        )?),
        None => None,
    };
    let d_rel_b = match p.rel_bias {
        Some(rb) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            rb,
        )?),
        None => None,
    };
    let d_gate = match p.gate_logits {
        Some(gl) => Some(HipDeviceBuffer::from_f32_slice(
            Arc::clone(drv),
            ordinal,
            gl,
        )?),
        None => None,
    };
    let out_elems = p.batch_size * p.num_q_heads * p.head_dim;
    let d_out = HipDeviceBuffer::alloc(Arc::clone(drv), ordinal, out_elems * 4)?;

    let op_res = (|| -> CoreResult<Vec<f32>> {
        let mut pq = d_q.device_ptr_u64();
        let mut pk = d_k.device_ptr_u64();
        let mut pv = d_v.device_ptr_u64();
        let mut ps = d_sink
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut prq = d_rel_q
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut prb = d_rel_b
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut pg = d_gate
            .as_ref()
            .map_or(0_u64, HipDeviceBuffer::device_ptr_u64);
        let mut po = d_out.device_ptr_u64();

        let (mut b_u, mut seq_u) = (p.batch_size as u32, p.seq_len as u32);
        let mut qpos_u = u32::try_from(p.query_pos)
            .map_err(|_| CoreError::InvalidLayout("GQA query_pos exceeds u32"))?;
        let (mut nh_u, mut nkv_u, mut hd_u) = (
            p.num_q_heads as u32,
            p.num_kv_heads as u32,
            p.head_dim as u32,
        );
        let mut win_u = match p.window_size {
            Some(w) => u32::try_from(w)
                .map_err(|_| CoreError::InvalidLayout("GQA window_size exceeds u32"))?,
            None => 0_u32,
        };
        let mut drel_u =
            u32::try_from(p.d_rel).map_err(|_| CoreError::InvalidLayout("GQA d_rel > u32"))?;
        let mut rext_u = u32::try_from(p.rel_extent)
            .map_err(|_| CoreError::InvalidLayout("GQA rel_extent > u32"))?;
        let mut flags: u32 = u32::from(p.use_virtual_zero_sink)
            | (u32::from(d_sink.is_some()) << 1)
            | (u32::from(d_rel_q.is_some() && d_rel_b.is_some()) << 2)
            | (u32::from(d_gate.is_some()) << 3);
        let mut scale_f = p.qk_scale;

        let mut params: [*mut c_void; 19] = [
            (&raw mut pq).cast(),
            (&raw mut pk).cast(),
            (&raw mut pv).cast(),
            (&raw mut ps).cast(),
            (&raw mut prq).cast(),
            (&raw mut prb).cast(),
            (&raw mut pg).cast(),
            (&raw mut po).cast(),
            (&raw mut b_u).cast(),
            (&raw mut seq_u).cast(),
            (&raw mut qpos_u).cast(),
            (&raw mut nh_u).cast(),
            (&raw mut nkv_u).cast(),
            (&raw mut hd_u).cast(),
            (&raw mut win_u).cast(),
            (&raw mut drel_u).cast(),
            (&raw mut rext_u).cast(),
            (&raw mut flags).cast(),
            (&raw mut scale_f).cast(),
        ];
        let cfg = HipKernelLaunchConfig::new_1d((p.batch_size * p.num_q_heads) as u32, 256, 0)?;
        // SAFETY: `params` matches all 19 parameters of `tv_rocm_causal_gqa_f32`.
        let launch =
            unsafe { module.launch_timed("tv_rocm_causal_gqa_f32", cfg, &stream, &mut params)? };
        let _ = backend.record_timed_launch("dense.causal_gqa_f32", &launch);
        d_out.read_f32_vec(out_elems)
    })();

    let mut cleanup = Vec::new();
    if let Err(e) = d_out.close() {
        cleanup.push(e);
    }
    for opt_buf in [d_gate, d_rel_b, d_rel_q, d_sink] {
        if let Some(buf) = opt_buf
            && let Err(e) = buf.close()
        {
            cleanup.push(e);
        }
    }
    if let Err(e) = d_v.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_k.close() {
        cleanup.push(e);
    }
    if let Err(e) = d_q.close() {
        cleanup.push(e);
    }
    if let Err(e) = stream.close() {
        cleanup.push(e);
    }
    combine_primary_and_cleanup(op_res, cleanup)
}
