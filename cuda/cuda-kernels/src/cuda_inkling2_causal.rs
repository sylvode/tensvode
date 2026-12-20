//! GPU-resident 48-effective-layer + 2-bit MoE causal autoregressive accelerator for standalone
//! fused `Inkling-2 + JEV` `TVQPACK` serving (`tv serve --model <tvqpack>`).
//!
//! Keeps all 24 physical layers' BF16 attention/router/controller weights, all 3,072 packed 2-bit
//! MoE experts (`{-1.5, -0.5, +0.5, +1.5} * scale`), and the BF16 201K LM-head resident in GPU
//! HBM (~6.8 GiB total for full 128E `Inkling-2-Mini`), accelerating causal prefill & decode on
//! SM70..SM120 GPUs while keeping CPU fallback explicit and non-silent.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

/// Header-free SM70..SM120 CUDA C kernels for BF16 GEMV and fused per-group-32 (Q4/Q2) SITU MoE.
pub const CUDA_INKLING2_CAUSAL_SOURCE: &str = r#"
__device__ __forceinline__ float tv_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp = (unsigned int)((h >> 10) & 0x1fu);
    unsigned int mant = (unsigned int)(h & 0x03ffu);
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        int e = -14;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e -= 1;
        }
        mant &= 0x03ffu;
        return __uint_as_float(sign | ((unsigned int)(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return __uint_as_float(sign | (0xffu << 23) | (mant << 13));
    }
    return __uint_as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

extern "C" __global__ void tv_ink2_gemv_bf16(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols
) {
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    const unsigned short* w_row = w + (unsigned long long)row * (unsigned long long)cols;
    float acc = 0.0f;
    for (unsigned int c = tid; c < cols; c += blockDim.x) {
        float wv = __uint_as_float(((unsigned int)w_row[c]) << 16);
        acc += wv * x[c];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if ((tid & 31u) == 0u) {
        s_sum[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (unsigned int k = 0u; k < 8u; ++k) {
            tot += s_sum[k];
        }
        out[row] = tot;
    }
}

extern "C" __global__ void tv_ink2_moe_g32_situ_w13(
    const unsigned char* __restrict__ packed_w13,
    const unsigned short* __restrict__ scales_w13_f16,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ x,
    float* __restrict__ mid,
    unsigned int top_k,
    unsigned int inter,
    unsigned int h,
    unsigned long long exp_bytes,
    unsigned long long exp_groups,
    unsigned int expert_bits,
    float beta,
    float inv_beta,
    float lb,
    float inv_lb
) {
    unsigned int j = blockIdx.x;
    unsigned int slot = blockIdx.y;
    if (j >= inter || slot >= top_k) return;
    __shared__ float s_g[8];
    __shared__ float s_u[8];
    unsigned int tid = threadIdx.x;
    unsigned int eid = exp_ids[slot];
    const unsigned char* base = packed_w13 + (unsigned long long)eid * exp_bytes;
    const unsigned short* s_base = scales_w13_f16 + (unsigned long long)eid * exp_groups;
    unsigned long long g_base = (unsigned long long)j * (unsigned long long)h;
    unsigned long long u_base = (unsigned long long)(inter + j) * (unsigned long long)h;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (expert_bits == 4u) {
        for (unsigned int c = tid; c < h; c += blockDim.x) {
            unsigned long long gi = g_base + (unsigned long long)c;
            unsigned long long ui = u_base + (unsigned long long)c;
            unsigned int gc = (gi & 1ull) ? (((unsigned int)base[gi >> 1] >> 4) & 0xFu) : ((unsigned int)base[gi >> 1] & 0xFu);
            unsigned int uc = (ui & 1ull) ? (((unsigned int)base[ui >> 1] >> 4) & 0xFu) : ((unsigned int)base[ui >> 1] & 0xFu);
            float sg = tv_f16_to_f32(s_base[gi >> 5]);
            float su = tv_f16_to_f32(s_base[ui >> 5]);
            float xv = x[c];
            acc_g += ((float)gc - 7.5f) * sg * xv;
            acc_u += ((float)uc - 7.5f) * su * xv;
        }
    } else {
        for (unsigned int c = tid; c < h; c += blockDim.x) {
            unsigned long long gi = g_base + (unsigned long long)c;
            unsigned long long ui = u_base + (unsigned long long)c;
            unsigned int gc = ((unsigned int)base[gi >> 2] >> ((gi & 3ull) << 1)) & 3u;
            unsigned int uc = ((unsigned int)base[ui >> 2] >> ((ui & 3ull) << 1)) & 3u;
            float sg = tv_f16_to_f32(s_base[gi >> 5]);
            float su = tv_f16_to_f32(s_base[ui >> 5]);
            float xv = x[c];
            acc_g += ((float)gc - 1.5f) * sg * xv;
            acc_u += ((float)uc - 1.5f) * su * xv;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, offset);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, offset);
    }
    if ((tid & 31u) == 0u) {
        s_g[tid >> 5] = acc_g;
        s_u[tid >> 5] = acc_u;
    }
    __syncthreads();
    if (tid == 0u) {
        float gv = 0.0f;
        float uv = 0.0f;
        for (unsigned int k = 0u; k < 8u; ++k) {
            gv += s_g[k];
            uv += s_u[k];
        }
        float sig = 1.0f / (1.0f + expf(-gv));
        float g_act = beta * tanhf(gv * inv_beta) * sig;
        float u_act = (lb > 0.0f) ? (lb * tanhf(uv * inv_lb)) : uv;
        mid[(unsigned long long)slot * (unsigned long long)inter + (unsigned long long)j] = g_act * u_act;
    }
}

extern "C" __global__ void tv_ink2_moe_g32_w2_accum(
    const unsigned char* __restrict__ packed_w2,
    const unsigned short* __restrict__ scales_w2_f16,
    const unsigned int* __restrict__ exp_ids,
    const float* __restrict__ exp_weights,
    const float* __restrict__ mid,
    float* __restrict__ out,
    unsigned int top_k,
    unsigned int h,
    unsigned int inter,
    unsigned long long exp_bytes,
    unsigned long long exp_groups,
    unsigned int expert_bits
) {
    unsigned int row = blockIdx.x;
    if (row >= h) return;
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    float total = 0.0f;
    for (unsigned int slot = 0u; slot < top_k; ++slot) {
        unsigned int eid = exp_ids[slot];
        float rw = exp_weights[slot];
        const unsigned char* base = packed_w2 + (unsigned long long)eid * exp_bytes;
        const unsigned short* s_base = scales_w2_f16 + (unsigned long long)eid * exp_groups;
        const float* m_slot = mid + (unsigned long long)slot * (unsigned long long)inter;
        unsigned long long r_base = (unsigned long long)row * (unsigned long long)inter;
        float acc = 0.0f;
        if (expert_bits == 4u) {
            for (unsigned int c = tid; c < inter; c += blockDim.x) {
                unsigned long long wi = r_base + (unsigned long long)c;
                unsigned int wc = (wi & 1ull) ? (((unsigned int)base[wi >> 1] >> 4) & 0xFu) : ((unsigned int)base[wi >> 1] & 0xFu);
                float sw = tv_f16_to_f32(s_base[wi >> 5]);
                acc += ((float)wc - 7.5f) * sw * m_slot[c];
            }
        } else {
            for (unsigned int c = tid; c < inter; c += blockDim.x) {
                unsigned long long wi = r_base + (unsigned long long)c;
                unsigned int wc = ((unsigned int)base[wi >> 2] >> ((wi & 3ull) << 1)) & 3u;
                float sw = tv_f16_to_f32(s_base[wi >> 5]);
                acc += ((float)wc - 1.5f) * sw * m_slot[c];
            }
        }
        total += rw * acc;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, offset);
    }
    if ((tid & 31u) == 0u) {
        s_sum[tid >> 5] = total;
    }
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (unsigned int k = 0u; k < 8u; ++k) {
            tot += s_sum[k];
        }
        out[row] = tot;
    }
}
"#;

/// Host-side layer upload descriptor for [`CudaInkling2CausalResident`].
pub struct CudaInkling2CausalLayerRef<'a> {
    pub wq_du: &'a [f32],
    pub wk_dv: &'a [f32],
    pub wv_dv: &'a [f32],
    pub wo_ud: &'a [f32],
    pub attn_sink_proj: &'a [f32],
    pub attn_gate_proj: Option<&'a [f32]>,
    pub attn_rel_proj: Option<&'a [f32]>,
    pub router_weight: &'a [f32],
    pub experts_w13_packed: &'a [u8],
    pub experts_w13_scales_f16: &'a [u16],
    pub experts_w2_packed: &'a [u8],
    pub experts_w2_scales_f16: &'a [u16],
}

/// Host-side cross-pass loop controller upload descriptor (`[q, k, v, ffn]`).
pub struct CudaInkling2LoopCtrlRef<'a> {
    pub rank: usize,
    pub ctrl_down: &'a [f32],
    pub ctrl_gain: &'a [f32],
    pub ctrl_forget: &'a [f32],
}

struct GpuCausalLayer {
    wq_du: u64,
    wk_dv: u64,
    wv_dv: u64,
    wo_ud: u64,
    attn_sink_proj: u64,
    attn_gate_proj: Option<u64>,
    attn_rel_proj: Option<u64>,
    router_weight: u64,
    w13_packed: u64,
    w13_scales: u64,
    w2_packed: u64,
    w2_scales: u64,
}

struct GpuLoopCtrl {
    rank: usize,
    down: u64,
    gain: u64,
    forget: u64,
}

/// GPU-resident causal dense-GEMV + 2-bit SITU MoE + LM-head accelerator for `Inkling2FusedRuntime`.
pub struct CudaInkling2CausalResident {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    fn_gemv_bf16: usize,
    fn_moe_w13: usize,
    fn_moe_w2: usize,
    hidden_size: usize,
    q_dim: usize,
    kv_dim: usize,
    n_head: usize,
    d_rel: usize,
    n_exp: usize,
    inter: usize,
    vocab_size: usize,
    w13_exp_bytes: u64,
    w13_exp_groups: u64,
    w2_exp_bytes: u64,
    w2_exp_groups: u64,
    expert_bits: u32,
    layers: Vec<GpuCausalLayer>,
    loop_ctrls: Vec<[GpuLoopCtrl; 4]>,
    d_lm_head: u64,
    d_in_a: u64,
    d_in_b: u64,
    d_in_c: u64,
    d_out_q: u64,
    d_out_k: u64,
    d_out_v: u64,
    d_out_sink: u64,
    d_out_gate: u64,
    d_out_rel: u64,
    d_out_h: u64,
    d_out_router: u64,
    d_out_logits: u64,
    d_exp_ids: u64,
    d_exp_weights: u64,
    d_moe_mid: u64,
    d_ctrl_h: u64,
    max_top_k: usize,
    allocations: Vec<u64>,
}

unsafe impl Send for CudaInkling2CausalResident {}

impl Drop for CudaInkling2CausalResident {
    fn drop(&mut self) {
        let _ = self.driver.set_current_context(self.primary_ctx);
        let _ = self.driver.synchronize_stream(self.stream);
        for &p in &self.allocations {
            let _ = self.driver.free_device_bytes(p);
        }
        self.driver.unload_module(self.module);
        self.driver.destroy_stream(self.stream);
    }
}

/// IEEE-754 round-to-nearest-even (RNE) `f32 -> bf16` conversion.
#[must_use]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

fn f32_slice_to_bf16_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    out
}

fn u16_slice_to_le(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_le(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

impl CudaInkling2CausalResident {
    /// Uploads all 24 layers, 12 loop controllers, 3,072 packed 2-bit experts, and BF16 LM-head
    /// into GPU VRAM once for fast causal autoregressive inference.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        n_head: usize,
        d_rel: usize,
        n_exp: usize,
        top_k: usize,
        inter: usize,
        vocab_size: usize,
        expert_bits: u8,
        layers_ref: &[CudaInkling2CausalLayerRef<'_>],
        loop_ctrls_ref: &[[CudaInkling2LoopCtrlRef<'_>; 4]],
        lm_head: &[f32],
    ) -> CoreResult<Self> {
        if hidden_size == 0 || q_dim == 0 || kv_dim == 0 || layers_ref.is_empty() {
            return Err(CoreError::Config(
                "CudaInkling2CausalResident requires non-zero dimensions and layers",
            ));
        }
        if expert_bits != 2 && expert_bits != 4 {
            return Err(CoreError::Config(
                "CudaInkling2CausalResident expert_bits must be 2 or 4",
            ));
        }
        if lm_head.len() != vocab_size * hidden_size {
            return Err(CoreError::InvalidLayout(
                "CudaInkling2CausalResident lm_head dimension mismatch",
            ));
        }
        let w13_elems = 2 * inter * hidden_size;
        let w2_elems = hidden_size * inter;
        let w13_exp_bytes = if expert_bits == 4 {
            w13_elems.div_ceil(2) as u64
        } else {
            w13_elems.div_ceil(4) as u64
        };
        let w2_exp_bytes = if expert_bits == 4 {
            w2_elems.div_ceil(2) as u64
        } else {
            w2_elems.div_ceil(4) as u64
        };
        let w13_exp_groups = w13_elems.div_ceil(32) as u64;
        let w2_exp_groups = w2_elems.div_ceil(32) as u64;

        driver.set_current_context(primary_ctx)?;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_INKLING2_CAUSAL_SOURCE,
            "tv_cuda_inkling2_causal_v2",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let fn_gemv_bf16 = driver.get_function(module, b"tv_ink2_gemv_bf16\0")?;
        let fn_moe_w13 = driver.get_function(module, b"tv_ink2_moe_g32_situ_w13\0")?;
        let fn_moe_w2 = driver.get_function(module, b"tv_ink2_moe_g32_w2_accum\0")?;
        let stream = driver.create_stream()?;

        let mut allocations = Vec::new();
        let mut alloc_upload = |bytes: &[u8]| -> CoreResult<u64> {
            let p = driver.alloc_device_bytes(bytes.len().max(256))?;
            allocations.push(p);
            if !bytes.is_empty() {
                driver.memcpy_htod_async(p, bytes, stream)?;
            }
            Ok(p)
        };

        let mut layers = Vec::with_capacity(layers_ref.len());
        for lr in layers_ref {
            if lr.experts_w13_packed.len() != n_exp * (w13_exp_bytes as usize)
                || lr.experts_w2_packed.len() != n_exp * (w2_exp_bytes as usize)
                || lr.experts_w13_scales_f16.len() != n_exp * (w13_exp_groups as usize)
                || lr.experts_w2_scales_f16.len() != n_exp * (w2_exp_groups as usize)
            {
                return Err(CoreError::InvalidLayout(
                    "CudaInkling2CausalResident per-group-32 expert slab size mismatch",
                ));
            }
            layers.push(GpuCausalLayer {
                wq_du: alloc_upload(&f32_slice_to_bf16_le(lr.wq_du))?,
                wk_dv: alloc_upload(&f32_slice_to_bf16_le(lr.wk_dv))?,
                wv_dv: alloc_upload(&f32_slice_to_bf16_le(lr.wv_dv))?,
                wo_ud: alloc_upload(&f32_slice_to_bf16_le(lr.wo_ud))?,
                attn_sink_proj: alloc_upload(&f32_slice_to_bf16_le(lr.attn_sink_proj))?,
                attn_gate_proj: match lr.attn_gate_proj {
                    Some(g) => Some(alloc_upload(&f32_slice_to_bf16_le(g))?),
                    None => None,
                },
                attn_rel_proj: match lr.attn_rel_proj {
                    Some(r) => Some(alloc_upload(&f32_slice_to_bf16_le(r))?),
                    None => None,
                },
                router_weight: alloc_upload(&f32_slice_to_bf16_le(lr.router_weight))?,
                w13_packed: alloc_upload(lr.experts_w13_packed)?,
                w13_scales: alloc_upload(&u16_slice_to_le(lr.experts_w13_scales_f16))?,
                w2_packed: alloc_upload(lr.experts_w2_packed)?,
                w2_scales: alloc_upload(&u16_slice_to_le(lr.experts_w2_scales_f16))?,
            });
        }

        let mut max_rank = 64_usize;
        let mut loop_ctrls = Vec::with_capacity(loop_ctrls_ref.len());
        for group in loop_ctrls_ref {
            let mut g_vec = Vec::with_capacity(4);
            for c in group {
                max_rank = max_rank.max(c.rank.max(1));
                g_vec.push(GpuLoopCtrl {
                    rank: c.rank,
                    down: alloc_upload(&f32_slice_to_bf16_le(c.ctrl_down))?,
                    gain: alloc_upload(&f32_slice_to_bf16_le(c.ctrl_gain))?,
                    forget: alloc_upload(&f32_slice_to_bf16_le(c.ctrl_forget))?,
                });
            }
            let arr: [GpuLoopCtrl; 4] = g_vec
                .try_into()
                .map_err(|_| CoreError::InvalidLayout("expected 4 GPU loop controllers"))?;
            loop_ctrls.push(arr);
        }

        let d_lm_head = alloc_upload(&f32_slice_to_bf16_le(lm_head))?;
        let max_top_k = top_k.max(1);
        let max_in_elems = (2 * hidden_size).max(q_dim);
        let mut alloc_scratch = |elems: usize| -> CoreResult<u64> {
            let p = driver.alloc_device_bytes((elems * 4).max(256))?;
            allocations.push(p);
            Ok(p)
        };
        let d_in_a = alloc_scratch(max_in_elems)?;
        let d_in_b = alloc_scratch(hidden_size)?;
        let d_in_c = alloc_scratch(hidden_size)?;
        let d_out_q = alloc_scratch(q_dim)?;
        let d_out_k = alloc_scratch(kv_dim)?;
        let d_out_v = alloc_scratch(kv_dim)?;
        let d_out_sink = alloc_scratch(n_head)?;
        let d_out_gate = alloc_scratch(q_dim)?;
        let d_out_rel = alloc_scratch((n_head * d_rel).max(1))?;
        let d_out_h = alloc_scratch(hidden_size)?;
        let d_out_router = alloc_scratch(n_exp)?;
        let d_out_logits = alloc_scratch(vocab_size)?;
        let d_exp_ids = alloc_scratch(max_top_k)?;
        let d_exp_weights = alloc_scratch(max_top_k)?;
        let d_moe_mid = alloc_scratch(max_top_k * inter)?;
        let d_ctrl_h = alloc_scratch(max_rank)?;
        driver.synchronize_stream(stream)?;

        Ok(Self {
            driver,
            primary_ctx,
            stream,
            module,
            fn_gemv_bf16,
            fn_moe_w13,
            fn_moe_w2,
            hidden_size,
            q_dim,
            kv_dim,
            n_head,
            d_rel,
            n_exp,
            inter,
            vocab_size,
            w13_exp_bytes,
            w13_exp_groups,
            w2_exp_bytes,
            w2_exp_groups,
            expert_bits: u32::from(expert_bits),
            layers,
            loop_ctrls,
            d_lm_head,
            d_in_a,
            d_in_b,
            d_in_c,
            d_out_q,
            d_out_k,
            d_out_v,
            d_out_sink,
            d_out_gate,
            d_out_rel,
            d_out_h,
            d_out_router,
            d_out_logits,
            d_exp_ids,
            d_exp_weights,
            d_moe_mid,
            d_ctrl_h,
            max_top_k,
            allocations,
        })
    }

    fn launch_gemv(
        &self,
        w_ptr: u64,
        x_ptr: u64,
        out_ptr: u64,
        rows: usize,
        cols: usize,
    ) -> CoreResult<()> {
        let mut w = w_ptr;
        let mut x = x_ptr;
        let mut out = out_ptr;
        let mut r_u = rows as u32;
        let mut c_u = cols as u32;
        let mut params: [*mut c_void; 5] = [
            (&raw mut w).cast(),
            (&raw mut x).cast(),
            (&raw mut out).cast(),
            (&raw mut r_u).cast(),
            (&raw mut c_u).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_gemv_bf16,
                [r_u, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut params,
            )
        }
    }

    /// Runs Q, K, V, Sink, optional Rel, and optional Gate projections for `layer_idx` in one
    /// synchronized GPU stream batch.
    #[allow(clippy::type_complexity)]
    pub fn project_attn_inputs(
        &mut self,
        layer_idx: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
    ) -> CoreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )> {
        let l = self.layers.get(layer_idx).ok_or(CoreError::InvalidLayout(
            "GPU causal layer_idx out of bounds",
        ))?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(self.d_in_a, &f32_slice_to_le(q_in), self.stream)?;
        self.driver
            .memcpy_htod_async(self.d_in_b, &f32_slice_to_le(k_in), self.stream)?;
        self.driver
            .memcpy_htod_async(self.d_in_c, &f32_slice_to_le(v_in), self.stream)?;

        self.launch_gemv(
            l.wq_du,
            self.d_in_a,
            self.d_out_q,
            self.q_dim,
            self.hidden_size,
        )?;
        self.launch_gemv(
            l.wk_dv,
            self.d_in_b,
            self.d_out_k,
            self.kv_dim,
            self.hidden_size,
        )?;
        self.launch_gemv(
            l.wv_dv,
            self.d_in_c,
            self.d_out_v,
            self.kv_dim,
            self.hidden_size,
        )?;
        self.launch_gemv(
            l.attn_sink_proj,
            self.d_in_a,
            self.d_out_sink,
            self.n_head,
            self.hidden_size,
        )?;
        if let Some(rel_ptr) = l.attn_rel_proj {
            self.launch_gemv(
                rel_ptr,
                self.d_in_a,
                self.d_out_rel,
                self.n_head * self.d_rel,
                self.hidden_size,
            )?;
        }
        if let Some(gate_ptr) = l.attn_gate_proj {
            self.launch_gemv(
                gate_ptr,
                self.d_in_a,
                self.d_out_gate,
                self.q_dim,
                self.hidden_size,
            )?;
        }

        let mut b_q = vec![0_u8; self.q_dim * 4];
        let mut b_k = vec![0_u8; self.kv_dim * 4];
        let mut b_v = vec![0_u8; self.kv_dim * 4];
        let mut b_s = vec![0_u8; self.n_head * 4];
        let mut b_r = l
            .attn_rel_proj
            .map(|_| vec![0_u8; self.n_head * self.d_rel * 4]);
        let mut b_g = l.attn_gate_proj.map(|_| vec![0_u8; self.q_dim * 4]);
        self.driver
            .memcpy_dtoh_async(&mut b_q, self.d_out_q, self.stream)?;
        self.driver
            .memcpy_dtoh_async(&mut b_k, self.d_out_k, self.stream)?;
        self.driver
            .memcpy_dtoh_async(&mut b_v, self.d_out_v, self.stream)?;
        self.driver
            .memcpy_dtoh_async(&mut b_s, self.d_out_sink, self.stream)?;
        if let Some(ref mut br) = b_r {
            self.driver
                .memcpy_dtoh_async(br, self.d_out_rel, self.stream)?;
        }
        if let Some(ref mut bg) = b_g {
            self.driver
                .memcpy_dtoh_async(bg, self.d_out_gate, self.stream)?;
        }
        self.driver.synchronize_stream(self.stream)?;
        Ok((
            le_bytes_to_f32_vec(&b_q),
            le_bytes_to_f32_vec(&b_k),
            le_bytes_to_f32_vec(&b_v),
            le_bytes_to_f32_vec(&b_s),
            b_r.as_deref().map(le_bytes_to_f32_vec),
            b_g.as_deref().map(le_bytes_to_f32_vec),
        ))
    }

    pub fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
        let l = self.layers.get(layer_idx).ok_or(CoreError::InvalidLayout(
            "GPU causal layer_idx out of bounds",
        ))?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(self.d_in_a, &f32_slice_to_le(attn_out), self.stream)?;
        self.launch_gemv(
            l.wo_ud,
            self.d_in_a,
            self.d_out_h,
            self.hidden_size,
            self.q_dim,
        )?;
        let mut out = vec![0_u8; self.hidden_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.d_out_h, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_bytes_to_f32_vec(&out))
    }

    pub fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
        let l = self.layers.get(layer_idx).ok_or(CoreError::InvalidLayout(
            "GPU causal layer_idx out of bounds",
        ))?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(self.d_in_a, &f32_slice_to_le(ffn_normed), self.stream)?;
        self.launch_gemv(
            l.router_weight,
            self.d_in_a,
            self.d_out_router,
            self.n_exp,
            self.hidden_size,
        )?;
        let mut out = vec![0_u8; self.n_exp * 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.d_out_router, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_bytes_to_f32_vec(&out))
    }

    /// Runs Top-K 2-bit packed SITU MoE (`w13` + SITU + weighted `w2` reduction) entirely on GPU.
    pub fn run_moe_2bit_situ(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<Vec<f32>> {
        if exp_ids.is_empty()
            || exp_ids.len() > self.max_top_k
            || exp_ids.len() != exp_weights.len()
        {
            return Err(CoreError::InvalidLayout("invalid GPU MoE top_k selection"));
        }
        let l = self.layers.get(layer_idx).ok_or(CoreError::InvalidLayout(
            "GPU causal layer_idx out of bounds",
        ))?;
        let ids_u32: Vec<u32> = exp_ids.iter().map(|&i| i as u32).collect();
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(self.d_in_a, &f32_slice_to_le(x), self.stream)?;
        self.driver
            .memcpy_htod_async(self.d_exp_ids, &u32_slice_to_le(&ids_u32), self.stream)?;
        self.driver.memcpy_htod_async(
            self.d_exp_weights,
            &f32_slice_to_le(exp_weights),
            self.stream,
        )?;

        let mut p_w13 = l.w13_packed;
        let mut s_w13 = l.w13_scales;
        let mut d_ids = self.d_exp_ids;
        let mut d_x = self.d_in_a;
        let mut d_mid = self.d_moe_mid;
        let mut tk_u = exp_ids.len() as u32;
        let mut inter_u = self.inter as u32;
        let mut h_u = self.hidden_size as u32;
        let mut exp_b13 = self.w13_exp_bytes;
        let mut exp_g13 = self.w13_exp_groups;
        let mut bits_u = self.expert_bits;
        let mut beta = situ_beta;
        let mut inv_beta = 1.0_f32 / situ_beta.max(1e-6);
        let mut lb = situ_linear_beta;
        let mut inv_lb = if situ_linear_beta > 0.0 {
            1.0_f32 / situ_linear_beta
        } else {
            0.0
        };
        let mut p1: [*mut c_void; 15] = [
            (&raw mut p_w13).cast(),
            (&raw mut s_w13).cast(),
            (&raw mut d_ids).cast(),
            (&raw mut d_x).cast(),
            (&raw mut d_mid).cast(),
            (&raw mut tk_u).cast(),
            (&raw mut inter_u).cast(),
            (&raw mut h_u).cast(),
            (&raw mut exp_b13).cast(),
            (&raw mut exp_g13).cast(),
            (&raw mut bits_u).cast(),
            (&raw mut beta).cast(),
            (&raw mut inv_beta).cast(),
            (&raw mut lb).cast(),
            (&raw mut inv_lb).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_moe_w13,
                [inter_u, tk_u, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p1,
            )?;
        }

        let mut p_w2 = l.w2_packed;
        let mut s_w2 = l.w2_scales;
        let mut d_wts = self.d_exp_weights;
        let mut d_out = self.d_out_h;
        let mut exp_b2 = self.w2_exp_bytes;
        let mut exp_g2 = self.w2_exp_groups;
        let mut p2: [*mut c_void; 12] = [
            (&raw mut p_w2).cast(),
            (&raw mut s_w2).cast(),
            (&raw mut d_ids).cast(),
            (&raw mut d_wts).cast(),
            (&raw mut d_mid).cast(),
            (&raw mut d_out).cast(),
            (&raw mut tk_u).cast(),
            (&raw mut h_u).cast(),
            (&raw mut inter_u).cast(),
            (&raw mut exp_b2).cast(),
            (&raw mut exp_g2).cast(),
            (&raw mut bits_u).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.fn_moe_w2,
                [h_u, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p2,
            )?;
        }

        let mut out = vec![0_u8; self.hidden_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.d_out_h, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_bytes_to_f32_vec(&out))
    }

    /// Runs a cross-pass low-rank loop controller (`ctrl_down`, `ctrl_gain`, `ctrl_forget`) on GPU.
    pub fn run_loop_controller(
        &mut self,
        core_idx: usize,
        slot: usize,
        gate_in_2h: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let ctrl = self
            .loop_ctrls
            .get(core_idx)
            .and_then(|g| g.get(slot))
            .ok_or(CoreError::InvalidLayout(
                "GPU loop controller index out of bounds",
            ))?;
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(self.d_in_a, &f32_slice_to_le(gate_in_2h), self.stream)?;
        self.launch_gemv(
            ctrl.down,
            self.d_in_a,
            self.d_ctrl_h,
            ctrl.rank,
            2 * self.hidden_size,
        )?;
        self.launch_gemv(
            ctrl.gain,
            self.d_ctrl_h,
            self.d_out_h,
            self.hidden_size,
            ctrl.rank,
        )?;
        self.launch_gemv(
            ctrl.forget,
            self.d_ctrl_h,
            self.d_in_b,
            self.hidden_size,
            ctrl.rank,
        )?;
        let mut b_gain = vec![0_u8; self.hidden_size * 4];
        let mut b_forget = vec![0_u8; self.hidden_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut b_gain, self.d_out_h, self.stream)?;
        self.driver
            .memcpy_dtoh_async(&mut b_forget, self.d_in_b, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok((le_bytes_to_f32_vec(&b_gain), le_bytes_to_f32_vec(&b_forget)))
    }

    /// Projects `final_hidden` through the GPU-resident BF16 LM-head (`[vocab_size, hidden_size]`).
    pub fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver
            .memcpy_htod_async(self.d_in_a, &f32_slice_to_le(final_hidden), self.stream)?;
        self.launch_gemv(
            self.d_lm_head,
            self.d_in_a,
            self.d_out_logits,
            self.vocab_size,
            self.hidden_size,
        )?;
        let mut out = vec![0_u8; self.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.d_out_logits, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(le_bytes_to_f32_vec(&out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_inkling2_causal_source_is_header_free_and_bf16_rne_matches_reference() {
        assert!(!CUDA_INKLING2_CAUSAL_SOURCE.contains("#include"));
        assert!(CUDA_INKLING2_CAUSAL_SOURCE.contains("tv_ink2_gemv_bf16"));
        assert!(CUDA_INKLING2_CAUSAL_SOURCE.contains("tv_ink2_moe_g32_situ_w13"));
        assert!(CUDA_INKLING2_CAUSAL_SOURCE.contains("tv_ink2_moe_g32_w2_accum"));
        assert!(CUDA_INKLING2_CAUSAL_SOURCE.contains("tv_f16_to_f32"));

        // Verify RNE tie-to-even rounding boundary (1.0 + 2^-8 -> ties to even 1.0, 1.0 + 3*2^-8 -> rounds up).
        let tie_even = f32::from_bits(0x3f80_8000);
        assert_eq!(f32_to_bf16_rne(tie_even), 0x3f80);
        let tie_odd = f32::from_bits(0x3f81_8000);
        assert_eq!(f32_to_bf16_rne(tie_odd), 0x3f82);
        let above = f32::from_bits(0x3f80_8001);
        assert_eq!(f32_to_bf16_rne(above), 0x3f81);
    }
}
