//! Metal GPU state structures, shared read-only weights, pipeline compilation, slot scratch/KV
//! allocation, and compute/blit dispatch helpers for `MetalResidentGemma4Session`.

#![allow(unsafe_code)]

use core::ffi::c_void;
use core::sync::atomic::{Ordering, compiler_fence};

use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLDevice, MTLLibrary};

use crate::metal_gemma4_types::{
    GEMMA4_MAX_PREFILL_BATCH, Gemma4QuantKind, Gemma4QuantMatrixUpload, Gemma4ResidentConfig,
};
use crate::metal_gpu_exec::imp::{
    MtlSize, alloc_shared_buffer, create_shared_f32_buffer, create_shared_u8_buffer,
    pipeline_from_library,
};
use crate::metal_resident_1m::initial_kv_capacity_for_1m;

pub(crate) type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;
pub(crate) type MtlPso = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub(crate) type Buf<'a> = &'a ProtocolObject<dyn MTLBuffer>;

pub(crate) const SPLITKV_MAX_SPLITS: usize = 64;
const QUANT_SUFFIXES: [&str; 7] = ["f32", "f16", "q4_0", "q8_0", "q4_k", "q5_k", "q6_k"];

pub(crate) const fn sz(width: usize, height: usize) -> MtlSize {
    MtlSize {
        width,
        height,
        depth: 1,
    }
}

fn load_quant_psos(
    device: &ProtocolObject<dyn MTLDevice>,
    lib: &ProtocolObject<dyn MTLLibrary>,
    prefix: &str,
) -> Result<Vec<MtlPso>, String> {
    QUANT_SUFFIXES
        .iter()
        .map(|s| {
            pipeline_from_library(device, lib, &format!("{prefix}_{s}"))
                .map_err(|e| format!("compile {prefix}_{s}: {e}"))
        })
        .collect()
}

pub(crate) struct KqFastPipelines {
    pub(crate) gemv_q4_k_fast: MtlPso,
    pub(crate) gemv_q5_k_fast: MtlPso,
    pub(crate) gemv_q6_k_fast: MtlPso,
    pub(crate) gemv_q8_0_fast: MtlPso,
    pub(crate) qkv_gemv_q4k_mixed: MtlPso,
    pub(crate) ffn_geglu_q4_k_fast: MtlPso,
    pub(crate) gemm32_q4_k: MtlPso,
    pub(crate) gemm64_q4_k: MtlPso,
    pub(crate) gemm32_q5_k: MtlPso,
    pub(crate) gemm64_q5_k: MtlPso,
    pub(crate) gemm32_q6_k: MtlPso,
    pub(crate) gemm64_q6_k: MtlPso,
    pub(crate) gemm32_q8_0: MtlPso,
    pub(crate) ffn_geglu_gemm32_q4_k: MtlPso,
    pub(crate) ffn_geglu_gemm64_q4_k: MtlPso,
}

pub(crate) fn build_kq_psos(
    dev: &ProtocolObject<dyn MTLDevice>,
    kq_lib: &ProtocolObject<dyn MTLLibrary>,
) -> Result<KqFastPipelines, String> {
    let pk = |n: &str| pipeline_from_library(dev, kq_lib, n).map_err(|e| format!("PSO {n}: {e}"));
    Ok(KqFastPipelines {
        gemv_q4_k_fast: pk("tv_kq_gemv_q4_k_fast")?,
        gemv_q5_k_fast: pk("tv_kq_gemv_q5_k_fast")?,
        gemv_q6_k_fast: pk("tv_kq_gemv_q6_k_fast")?,
        gemv_q8_0_fast: pk("tv_kq_gemv_q8_0_fast")?,
        qkv_gemv_q4k_mixed: pk("tv_kq_qkv_gemv_q4k_mixed")?,
        ffn_geglu_q4_k_fast: pk("tv_kq_ffn_geglu_q4_k_fast")?,
        gemm32_q4_k: pk("tv_kq_gemm32_q4_k")?,
        gemm64_q4_k: pk("tv_kq_gemm64_q4_k")?,
        gemm32_q5_k: pk("tv_kq_gemm32_q5_k")?,
        gemm64_q5_k: pk("tv_kq_gemm64_q5_k")?,
        gemm32_q6_k: pk("tv_kq_gemm32_q6_k")?,
        gemm64_q6_k: pk("tv_kq_gemm64_q6_k")?,
        gemm32_q8_0: pk("tv_kq_gemm32_q8_0")?,
        ffn_geglu_gemm32_q4_k: pk("tv_kq_ffn_geglu_gemm32_q4_k")?,
        ffn_geglu_gemm64_q4_k: pk("tv_kq_ffn_geglu_gemm64_q4_k")?,
    })
}

pub(crate) struct Gemma4Pipelines {
    pub(crate) kq: KqFastPipelines,
    pub(crate) gemv: Vec<MtlPso>,
    pub(crate) gemm_m: Vec<MtlPso>,
    pub(crate) ffn_geglu: Vec<MtlPso>,
    pub(crate) embed: Vec<MtlPso>,
    pub(crate) ffn_geglu_m_q4_0: MtlPso,
    pub(crate) geglu_mul_ple: MtlPso,
    pub(crate) geglu_mul: MtlPso,
    pub(crate) attn_decode: MtlPso,
    pub(crate) attn_splitkv_stage1: MtlPso,
    pub(crate) attn_splitkv_reduce: MtlPso,
    pub(crate) softcap: MtlPso,
    pub(crate) argmax_stage1: MtlPso,
    pub(crate) argmax_stage2: MtlPso,
    // Hardware-tuned fast decode / Grouped Split-KV / FA2 / Metal 4 NAX GEMMs.
    pub(crate) gemv_q4_0_fast: MtlPso,
    pub(crate) qkv_gemv_q4_0: MtlPso,
    pub(crate) ffn_geglu_q4_0_fast: MtlPso,
    pub(crate) ple_gate_mul_q4_0: MtlPso,
    pub(crate) gemv_f16_fast: MtlPso,
    pub(crate) rmsnorm_fast: MtlPso,
    pub(crate) res_add_scale_fast: MtlPso,
    pub(crate) res_add_next_norm_fast: MtlPso,
    pub(crate) ple_norm_add_fast: MtlPso,
    pub(crate) qkv_norm_rope_kv_store_fast: MtlPso,
    pub(crate) attn_grouped_splitkv_s1: MtlPso,
    pub(crate) attn_splitkv_reduce_fast: MtlPso,
    pub(crate) attn_flash_prefill_hd256: MtlPso,
    pub(crate) attn_flash_prefill_hd512: MtlPso,
    pub(crate) gemm32_q4_0: MtlPso,
    pub(crate) gemm64_q4_0: MtlPso,
    pub(crate) gemm64_f16: MtlPso,
    pub(crate) gemm64_q8_0: MtlPso,
    pub(crate) gemm64_f32: MtlPso,
    pub(crate) ffn_geglu_gemm64_q4_0: MtlPso,
}

pub(crate) struct GpuMat {
    pub(crate) buf: MtlBuf,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) kind: Gemma4QuantKind,
    pub(crate) byte_len: usize,
}

pub(crate) struct GpuKv {
    pub(crate) k: MtlBuf,
    pub(crate) v: MtlBuf,
    pub(crate) is_swa: bool,
    pub(crate) head_dim: usize,
    pub(crate) kv_bytes: usize,
}

pub(crate) struct GpuLayer {
    pub(crate) is_swa: bool,
    pub(crate) head_dim: usize,
    pub(crate) kv_source: usize,
    pub(crate) attn_norm: MtlBuf,
    pub(crate) wq: GpuMat,
    pub(crate) wk: Option<GpuMat>,
    pub(crate) wv: Option<GpuMat>,
    pub(crate) wo: GpuMat,
    pub(crate) attn_q_norm: MtlBuf,
    pub(crate) attn_k_norm: Option<MtlBuf>,
    pub(crate) post_attention_norm: MtlBuf,
    pub(crate) ffn_norm: MtlBuf,
    pub(crate) ffn_gate: GpuMat,
    pub(crate) ffn_up: GpuMat,
    pub(crate) ffn_down: GpuMat,
    pub(crate) post_ffw_norm: MtlBuf,
    pub(crate) inp_gate: Option<GpuMat>,
    pub(crate) proj: Option<GpuMat>,
    pub(crate) post_norm: Option<MtlBuf>,
    pub(crate) layer_output_scale: f32,
}

/// Immutable GPU-resident model weights, RoPE tables, and compiled Metal pipelines shared
/// zero-copy across concurrent inference slots (`clone_shared_slot`).
pub(crate) struct Gemma4SharedWeights {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) psos: Gemma4Pipelines,
    pub(crate) config: Gemma4ResidentConfig,
    pub(crate) token_embd: GpuMat,
    pub(crate) output_head: Option<GpuMat>,
    pub(crate) output_norm: MtlBuf,
    pub(crate) per_layer_model_proj: Option<GpuMat>,
    pub(crate) per_layer_proj_norm: Option<MtlBuf>,
    pub(crate) inv_freqs_swa: MtlBuf,
    pub(crate) inv_freqs_global: MtlBuf,
    pub(crate) layers: Vec<GpuLayer>,
    pub(crate) weight_bytes: usize,
}

// SAFETY: All MTLBuffers, MTLComputePipelineStates, and MTLDevice inside
// Gemma4SharedWeights are strictly read-only after construction; Metal permits concurrent
// read-only access from multiple command queues and threads.
unsafe impl Send for Gemma4SharedWeights {}
unsafe impl Sync for Gemma4SharedWeights {}

pub(crate) struct ScratchBufs {
    pub(crate) token_ids: MtlBuf,
    pub(crate) h: MtlBuf,
    pub(crate) x_norm: MtlBuf,
    pub(crate) branch: MtlBuf,
    pub(crate) q_cur: MtlBuf,
    pub(crate) k_cur: MtlBuf,
    pub(crate) v_cur: MtlBuf,
    pub(crate) q_rot: MtlBuf,
    pub(crate) attn_ctx: MtlBuf,
    pub(crate) ffn_mid: MtlBuf,
    pub(crate) ffn_up_tmp: MtlBuf,
    pub(crate) ple_proj: MtlBuf,
    pub(crate) ple_tok: MtlBuf,
    pub(crate) inp_ple: MtlBuf,
    pub(crate) ple_gate: MtlBuf,
    pub(crate) split_m: MtlBuf,
    pub(crate) split_l: MtlBuf,
    pub(crate) split_o: MtlBuf,
    pub(crate) logits: MtlBuf,
    pub(crate) argmax_s1_vals: MtlBuf,
    pub(crate) argmax_s1_idxs: MtlBuf,
    pub(crate) argmax_out: MtlBuf,
    pub(crate) seg_token_ids: MtlBuf,
    pub(crate) seg_token_cap: usize,
    pub(crate) seg_ple_tok: MtlBuf,
    pub(crate) seg_ple_cap: usize,
}

pub(crate) fn zero_buf(buf: &ProtocolObject<dyn MTLBuffer>, bytes: usize) {
    if bytes == 0 {
        return;
    }
    // SAFETY: `buf` is StorageModeShared with length >= `bytes`.
    unsafe {
        let ptr = buf.contents().as_ptr().cast::<u8>();
        core::ptr::write_bytes(ptr, 0, bytes);
        core::hint::black_box(ptr);
    }
    compiler_fence(Ordering::SeqCst);
}

pub(crate) fn alloc_zeroed(
    device: &ProtocolObject<dyn MTLDevice>,
    bytes: usize,
) -> Result<MtlBuf, String> {
    let len = bytes.max(16);
    let b = alloc_shared_buffer(device, len).map_err(|e| format!("alloc ({len} B): {e}"))?;
    zero_buf(&b, len);
    Ok(b)
}

pub(crate) fn up_mat(
    device: &ProtocolObject<dyn MTLDevice>,
    m: &Gemma4QuantMatrixUpload,
) -> Result<GpuMat, String> {
    let buf = create_shared_u8_buffer(device, &m.raw_bytes)
        .map_err(|e| format!("upload mat ({} B): {e}", m.raw_bytes.len()))?;
    Ok(GpuMat {
        buf,
        in_dim: m.in_dim,
        out_dim: m.out_dim,
        kind: m.kind,
        byte_len: m.raw_bytes.len(),
    })
}

pub(crate) fn up_f32(
    device: &ProtocolObject<dyn MTLDevice>,
    data: &[f32],
) -> Result<MtlBuf, String> {
    if data.is_empty() {
        return alloc_zeroed(device, 16);
    }
    create_shared_f32_buffer(device, data).map_err(|e| format!("upload f32: {e}"))
}

pub(crate) fn up_mat_opt(
    device: &ProtocolObject<dyn MTLDevice>,
    m: Option<&Gemma4QuantMatrixUpload>,
    total: &mut usize,
) -> Result<Option<GpuMat>, String> {
    let Some(m) = m else { return Ok(None) };
    let g = up_mat(device, m)?;
    *total += g.byte_len;
    Ok(Some(g))
}

pub(crate) fn up_f32_opt(
    device: &ProtocolObject<dyn MTLDevice>,
    v: Option<&Vec<f32>>,
) -> Result<Option<MtlBuf>, String> {
    v.map(|d| up_f32(device, d)).transpose()
}

pub(crate) fn write_slice<T: Copy>(buf: &ProtocolObject<dyn MTLBuffer>, dst_off: usize, src: &[T]) {
    if src.is_empty() {
        return;
    }
    // SAFETY: `buf` is StorageModeShared with sufficient capacity and slot GPU work is idle.
    unsafe {
        let dst = buf.contents().as_ptr().cast::<T>().add(dst_off);
        core::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
}

pub(crate) fn blit_copy(
    blit: &AnyObject,
    src: &ProtocolObject<dyn MTLBuffer>,
    src_off: usize,
    dst: &ProtocolObject<dyn MTLBuffer>,
    dst_off: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    // SAFETY: `blit` is an active MTLBlitCommandEncoder; ranges are validated in bounds.
    unsafe {
        let _: () = msg_send![
            blit,
            copyFromBuffer: src,
            sourceOffset: src_off,
            toBuffer: dst,
            destinationOffset: dst_off,
            size: len
        ];
    }
}

#[inline]
pub(crate) fn maybe_barrier(enc: &AnyObject, concurrent: bool) {
    if !concurrent {
        return;
    }
    // SAFETY: `enc` is an active concurrent MTLComputeCommandEncoder; scope 1 = Buffers.
    unsafe {
        let _: () = msg_send![enc, memoryBarrierWithScope: 1_usize];
    }
}

pub(crate) fn k1<T: Copy>(
    enc: &AnyObject,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    bufs: &[Buf<'_>],
    p: &T,
    g: (usize, usize),
    tw: usize,
) {
    dispatch(enc, pso, bufs, Some(p), sz(g.0, g.1), sz(tw, 1));
}

pub(crate) fn dispatch<T: Copy>(
    enc: &AnyObject,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    bufs: &[&ProtocolObject<dyn MTLBuffer>],
    params: Option<&T>,
    grid: MtlSize,
    tg: MtlSize,
) {
    // SAFETY: `enc` is an active MTLComputeCommandEncoder; all buffers/PSOs outlive commit.
    unsafe {
        let _: () = msg_send![enc, setComputePipelineState: pso];
        for (i, b) in bufs.iter().enumerate() {
            let _: () = msg_send![enc, setBuffer: *b, offset: 0_usize, atIndex: i];
        }
        if let Some(p) = params {
            let ptr = core::ptr::from_ref(p).cast::<c_void>();
            let _: () = msg_send![
                enc, setBytes: ptr, length: core::mem::size_of::<T>(), atIndex: bufs.len()
            ];
        }
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }
}

pub(crate) fn dispatch_off<T: Copy>(
    enc: &AnyObject,
    pso: &ProtocolObject<dyn MTLComputePipelineState>,
    bufs: &[(&ProtocolObject<dyn MTLBuffer>, usize)],
    params: Option<&T>,
    grid: MtlSize,
    tg: MtlSize,
) {
    // SAFETY: `enc` is an active MTLComputeCommandEncoder; all buffers/offsets validated.
    unsafe {
        let _: () = msg_send![enc, setComputePipelineState: pso];
        for (i, &(b, off)) in bufs.iter().enumerate() {
            let _: () = msg_send![enc, setBuffer: b, offset: off, atIndex: i];
        }
        if let Some(p) = params {
            let ptr = core::ptr::from_ref(p).cast::<c_void>();
            let _: () = msg_send![
                enc, setBytes: ptr, length: core::mem::size_of::<T>(), atIndex: bufs.len()
            ];
        }
        let _: () = msg_send![enc, dispatchThreadgroups: grid, threadsPerThreadgroup: tg];
    }
}

pub(crate) fn build_psos(
    dev: &ProtocolObject<dyn MTLDevice>,
    base_lib: &ProtocolObject<dyn MTLLibrary>,
    fast_lib: &ProtocolObject<dyn MTLLibrary>,
    kq_lib: &ProtocolObject<dyn MTLLibrary>,
) -> Result<Gemma4Pipelines, String> {
    let pb = |n: &str| pipeline_from_library(dev, base_lib, n).map_err(|e| format!("PSO {n}: {e}"));
    let pf = |n: &str| pipeline_from_library(dev, fast_lib, n).map_err(|e| format!("PSO {n}: {e}"));
    Ok(Gemma4Pipelines {
        kq: build_kq_psos(dev, kq_lib)?,
        gemv: load_quant_psos(dev, base_lib, "tv_g4_gemv")?,
        gemm_m: load_quant_psos(dev, base_lib, "tv_g4_gemm_m")?,
        ffn_geglu: load_quant_psos(dev, base_lib, "tv_g4_ffn_geglu")?,
        embed: load_quant_psos(dev, base_lib, "tv_g4_embed")?,
        ffn_geglu_m_q4_0: pb("tv_g4_ffn_geglu_m_q4_0")?,
        geglu_mul_ple: pb("tv_g4_geglu_mul_ple")?,
        geglu_mul: pb("tv_g4_geglu_mul")?,
        attn_decode: pb("tv_g4_attn_decode")?,
        attn_splitkv_stage1: pb("tv_g4_attn_splitkv_stage1")?,
        attn_splitkv_reduce: pb("tv_g4_attn_splitkv_reduce")?,
        softcap: pb("tv_g4_softcap")?,
        argmax_stage1: pb("tv_g4_argmax_stage1")?,
        argmax_stage2: pb("tv_g4_argmax_stage2")?,
        gemv_q4_0_fast: pf("tv_g4_gemv_q4_0_fast")?,
        qkv_gemv_q4_0: pf("tv_g4_qkv_gemv_q4_0")?,
        ffn_geglu_q4_0_fast: pf("tv_g4_ffn_geglu_q4_0_fast")?,
        ple_gate_mul_q4_0: pf("tv_g4_ple_gate_mul_q4_0")?,
        gemv_f16_fast: pf("tv_g4_gemv_f16_fast")?,
        rmsnorm_fast: pf("tv_g4_rmsnorm_fast")?,
        res_add_scale_fast: pf("tv_g4_res_add_scale_fast")?,
        res_add_next_norm_fast: pf("tv_g4_res_add_next_norm_fast")?,
        ple_norm_add_fast: pf("tv_g4_ple_norm_add_fast")?,
        qkv_norm_rope_kv_store_fast: pf("tv_g4_qkv_norm_rope_kv_store_fast")?,
        attn_grouped_splitkv_s1: pf("tv_g4_attn_grouped_splitkv_s1")?,
        attn_splitkv_reduce_fast: pf("tv_g4_attn_splitkv_reduce_fast")?,
        attn_flash_prefill_hd256: pf("tv_g4_attn_flash_prefill_hd256")?,
        attn_flash_prefill_hd512: pf("tv_g4_attn_flash_prefill_hd512")?,
        gemm32_q4_0: pf("tv_g4_gemm32_q4_0")?,
        gemm64_q4_0: pf("tv_g4_gemm64_q4_0")?,
        gemm64_f16: pf("tv_g4_gemm64_f16")?,
        gemm64_q8_0: pf("tv_g4_gemm64_q8_0")?,
        gemm64_f32: pf("tv_g4_gemm64_f32")?,
        ffn_geglu_gemm64_q4_0: pf("tv_g4_ffn_geglu_gemm64_q4_0")?,
    })
}

pub(crate) fn alloc_slot_state(
    device: &ProtocolObject<dyn MTLDevice>,
    c: &Gemma4ResidentConfig,
) -> Result<(Vec<GpuKv>, ScratchBufs, usize, usize, usize), String> {
    let swa_kv_cap = if c.sliding_window > 0 {
        c.sliding_window + GEMMA4_MAX_PREFILL_BATCH
    } else {
        0
    };
    let global_kv_cap = initial_kv_capacity_for_1m(c.max_seq_len);
    let mut kv_caches = Vec::with_capacity(c.n_layer_kv);
    let mut kv_bytes_total = 0_usize;
    for &is_swa in &c.is_swa[..c.n_layer_kv] {
        let hd = if is_swa {
            c.head_dim_swa
        } else {
            c.head_dim_global
        };
        let cap = if is_swa { swa_kv_cap } else { global_kv_cap };
        let kv_bytes = c
            .num_kv_heads
            .checked_mul(cap)
            .and_then(|v| v.checked_mul(hd * 2))
            .ok_or_else(|| "KV cache byte size overflow".to_string())?;
        kv_bytes_total += kv_bytes * 2;
        kv_caches.push(GpuKv {
            k: alloc_zeroed(device, kv_bytes)?,
            v: alloc_zeroed(device, kv_bytes)?,
            is_swa,
            head_dim: hd,
            kv_bytes,
        });
    }

    let mk_s = |elems: usize| alloc_zeroed(device, elems * 4);
    let max_hd = c.head_dim_swa.max(c.head_dim_global);
    let (max_q, max_kv, b) = (
        c.num_q_heads * max_hd,
        c.num_kv_heads * max_hd,
        GEMMA4_MAX_PREFILL_BATCH,
    );
    let ple_t = c.num_layers.saturating_mul(c.ple_dim).max(1);
    let scratch = ScratchBufs {
        token_ids: mk_s(b)?,
        h: mk_s(b * c.hidden_dim)?,
        x_norm: mk_s(b * c.hidden_dim)?,
        branch: mk_s(b * c.hidden_dim)?,
        q_cur: mk_s(b * max_q)?,
        k_cur: mk_s(b * max_kv)?,
        v_cur: mk_s(b * max_kv)?,
        q_rot: mk_s(b * max_q)?,
        attn_ctx: mk_s(b * max_q)?,
        ffn_mid: mk_s(b * c.ffn_dim)?,
        ffn_up_tmp: mk_s(b * c.ffn_dim)?,
        ple_proj: mk_s(b * ple_t)?,
        ple_tok: mk_s(b * ple_t)?,
        inp_ple: mk_s(b * ple_t)?,
        ple_gate: mk_s(b * c.ple_dim.max(1))?,
        split_m: mk_s(c.num_q_heads * SPLITKV_MAX_SPLITS)?,
        split_l: mk_s(c.num_q_heads * SPLITKV_MAX_SPLITS)?,
        split_o: mk_s(c.num_q_heads * SPLITKV_MAX_SPLITS * max_hd)?,
        logits: mk_s(c.vocab_size)?,
        argmax_s1_vals: mk_s(256)?,
        argmax_s1_idxs: mk_s(256)?,
        argmax_out: mk_s(4)?,
        seg_token_ids: mk_s(4)?,
        seg_token_cap: 4,
        seg_ple_tok: mk_s(4)?,
        seg_ple_cap: 4,
    };
    Ok((
        kv_caches,
        scratch,
        swa_kv_cap,
        global_kv_cap,
        kv_bytes_total,
    ))
}
