//! Multi-GPU NVIDIA CUDA P2P Tensor Parallelism (`TP = 2, 4, 8`) resident decode session.
//!
//! Uses Megatron-LM column/row sharding so each Transformer layer requires only 2 small
//! `[hidden_dim]` AllReduces (after row-parallel `O_proj` and row-parallel `Down_proj`):
//! - Column-parallel `Q` (`num_q_heads / tp`), `Gate` & `Up` (`ffn_dim / tp`), and `K`/`V`
//!   (`num_kv_heads / tp` when divisible, otherwise cleanly replicated across ranks).
//! - Row-parallel `O_proj` (`q_dim / tp -> hidden_dim`) and `Down_proj` (`ffn_dim / tp -> hidden_dim`).
//! - Rank 0 exclusively owns `lm_head`, `d_logits`, and `d_argmax` to save VRAM on ranks `1..tp`.
//! - Real multi-GPU AllReduce:
//!   - **Direct UVA P2P kernel** (`tv_cuda_tp_direct_p2p_reduce_add`) when full-mesh
//!     `cuCtxEnablePeerAccess` succeeds (reads peer partials directly over NVLink / PCIe BAR!).
//!   - **Universal `cuMemcpyPeerAsync` + local fused reduction** (`tv_cuda_tp_local_reduce_add`)
//!     whenever P2P BAR access is disabled by PCIe ACS/IOMMU or `TV_CUDA_P2P_MODE=peer_copy`.

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_device_receipt::{
    CudaDeferredFreeError, CudaStepControlCoordinator, CudaStepControlFrame, StagedAllocationGuard,
};
use crate::cuda_resident::{
    CUDA_Q4_0_BLOCK_ELEMS, CudaResidentLayerWeightsRef, CudaResidentPrecision, CudaResidentSpec,
    pack_f32_to_f16_le, pack_f32_transposed_to_f16_le, pack_f32_transposed_to_q4_0_split,
};
use crate::cuda_resident_quant::{
    CUDA_NVFP4_BLOCK_ELEMS, pack_f32_transposed_to_fp8_e4m3, pack_f32_transposed_to_nvfp4_split,
};
use crate::cuda_resident_quant_src::CUDA_RESIDENT_QUANT_EXT_SOURCE;
use crate::cuda_resident_src::CUDA_RESIDENT_SM70_SOURCE;

const MAX_TP_RANKS: usize = 8;

/// Header-free CUDA C++ AllReduce kernels appended to the resident module for TP=2..8.
pub const CUDA_RESIDENT_TP_ALLREDUCE_SOURCE: &str = r#"
// Sum `tp_size` contiguous `[hidden]` slices in `Gathered` and add into `Hidden[i]`.
extern "C" __global__ void tv_cuda_tp_local_reduce_add(
    float* __restrict__ Hidden,
    const float* __restrict__ Gathered,
    uint32_t hidden,
    uint32_t tp_size)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float sum = 0.0f;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        sum += Gathered[(uint64_t)r * (uint64_t)hidden + i];
    }
    Hidden[i] += sum;
}

// Direct UVA P2P AllReduce over NVLink / PCIe P2P BAR (up to 8 GPUs): reads each peer's
// `d_partial` directly via device pointers stored in `PeerPtrs[0..tp_size]` and adds into `Hidden`.
extern "C" __global__ void tv_cuda_tp_direct_p2p_reduce_add(
    float* __restrict__ Hidden,
    const uint64_t* __restrict__ PeerPtrs,
    uint32_t hidden,
    uint32_t tp_size)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float sum = 0.0f;
    for (uint32_t r = 0u; r < tp_size; ++r) {
        const float* p = reinterpret_cast<const float*>(PeerPtrs[r]);
        sum += p[i];
    }
    Hidden[i] += sum;
}
"#;

/// AllReduce transport mode selected for [`CudaResidentTpSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaTpAllReduceMode {
    DirectUvaP2p,
    PeerCopyAsync,
}

#[derive(Clone, Copy)]
struct TpWeight {
    primary: u64,
    aux: u64,
}

struct TpLayer {
    attn_norm: u64,
    qkv_w: TpWeight,
    qkv_bias: u64,
    o_w: TpWeight,
    ffn_norm: u64,
    gate_w: TpWeight,
    up_w: TpWeight,
    down_w: TpWeight,
    k_cache: u64,
    v_cache: u64,
}

struct TpFuncs {
    embed_f16: usize,
    rmsnorm_1row: usize,
    gemv_f16_bias: usize,
    gemv_swiglu_f16: usize,
    gemv_q4_0_bias: usize,
    gemv_swiglu_q4_0: usize,
    quantize_x_q8_1: usize,
    gemv_q4_0_dp4a_bias: usize,
    gemv_swiglu_q4_0_dp4a: usize,
    gemv_fp8_bias: usize,
    gemv_swiglu_fp8: usize,
    gemv_nvfp4_bias: usize,
    gemv_swiglu_nvfp4: usize,
    rope_kv_write_f16: usize,
    gqa_splitkv_part1: usize,
    gqa_splitkv_reduce: usize,
    argmax_f32: usize,
    tp_local_reduce_add: usize,
    tp_direct_p2p_reduce_add: usize,
}

struct TpRankContext {
    ordinal: usize,
    ctx: usize,
    stream: usize,
    ev_ready: usize,
    module: usize,
    funcs: TpFuncs,
    allocations: Vec<u64>,
    vram_bytes: usize,
    d_embed: u64,
    d_final_norm: u64,
    d_lm_head: Option<TpWeight>,
    d_inv_freqs: u64,
    d_zero_bias: u64,
    d_step_state: u64,
    layers: Vec<TpLayer>,
    d_hidden: u64,
    d_normed: u64,
    d_qkv: u64,
    d_attn_out: u64,
    d_partial: u64,
    d_peer_gather: u64,
    d_peer_ptrs: u64,
    d_gate: u64,
    d_logits: u64,
    d_argmax: u64,
    d_xq_qs: u64,
    d_xq_d: u64,
    d_xq_sub_sum: u64,
    d_split_m: u64,
    d_split_l: u64,
    d_split_acc: u64,
}

/// Multi-GPU NVIDIA CUDA P2P Tensor Parallel resident decode session (`TP = 2..=8`).
pub struct CudaResidentTpSession {
    driver: Arc<DynamicCudaDriver>,
    spec: CudaResidentSpec,
    precision: CudaResidentPrecision,
    tp_size: usize,
    kv_capacity: usize,
    local_q_heads: usize,
    local_kv_heads: usize,
    local_ffn_dim: usize,
    split_kv_splits: u32,
    allreduce_mode: CudaTpAllReduceMode,
    p2p_mesh_enabled: bool,
    compiler_used: String,
    ranks: Vec<TpRankContext>,
    last_step_control: Option<CudaStepControlFrame>,
    deferred_free_errors: Vec<CudaDeferredFreeError>,
}

unsafe impl Send for CudaResidentTpSession {}

impl Drop for CudaResidentTpSession {
    fn drop(&mut self) {
        for r in &self.ranks {
            let _ = self.driver.set_current_context(r.ctx);
            let _ = self.driver.synchronize_stream(r.stream);
            self.driver.destroy_event(r.ev_ready);
            for &p in &r.allocations {
                let _ = self.driver.free_device_bytes(p);
            }
            self.driver.unload_module(r.module);
            self.driver.destroy_stream(r.stream);
        }
    }
}

fn slice_cols_f32(
    w_in_out: &[f32],
    in_dim: usize,
    full_out: usize,
    col_start: usize,
    col_len: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(in_dim * col_len);
    for r in 0..in_dim {
        let base = r * full_out + col_start;
        out.extend_from_slice(&w_in_out[base..base + col_len]);
    }
    out
}

fn slice_rows_f32(w_in_out: &[f32], full_out: usize, row_start: usize, row_len: usize) -> Vec<f32> {
    w_in_out[row_start * full_out..(row_start + row_len) * full_out].to_vec()
}

fn f32_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn le_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn upload_tp_linear(
    driver: &DynamicCudaDriver,
    stream: usize,
    allocs: &mut Vec<u64>,
    vram: &mut usize,
    w_in_out: &[f32],
    in_dim: usize,
    out_dim: usize,
    precision: CudaResidentPrecision,
) -> CoreResult<TpWeight> {
    let mut up = |bytes: &[u8]| -> CoreResult<u64> {
        let sz = bytes.len().max(256);
        let p = driver.alloc_device_bytes(sz)?;
        allocs.push(p);
        *vram = vram.saturating_add(sz);
        if !bytes.is_empty() {
            driver.memcpy_htod_async(p, bytes, stream)?;
        }
        Ok(p)
    };
    match precision {
        CudaResidentPrecision::Fp16 => Ok(TpWeight {
            primary: up(&pack_f32_transposed_to_f16_le(w_in_out, in_dim, out_dim))?,
            aux: 0,
        }),
        CudaResidentPrecision::Q4_0 | CudaResidentPrecision::Q4_0Dp4a => {
            let (sc, qs) = pack_f32_transposed_to_q4_0_split(w_in_out, in_dim, out_dim);
            Ok(TpWeight {
                primary: up(&sc)?,
                aux: up(&qs)?,
            })
        }
        CudaResidentPrecision::Fp8E4M3 => {
            let (fp8, sc) = pack_f32_transposed_to_fp8_e4m3(w_in_out, in_dim, out_dim);
            Ok(TpWeight {
                primary: up(&fp8)?,
                aux: up(&sc)?,
            })
        }
        CudaResidentPrecision::Nvfp4 => {
            let (sc, qs) = pack_f32_transposed_to_nvfp4_split(w_in_out, in_dim, out_dim);
            Ok(TpWeight {
                primary: up(&sc)?,
                aux: up(&qs)?,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_tp_qkv(
    driver: &DynamicCudaDriver,
    stream: usize,
    allocs: &mut Vec<u64>,
    vram: &mut usize,
    q_w: &[f32],
    k_w: &[f32],
    v_w: &[f32],
    in_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    precision: CudaResidentPrecision,
) -> CoreResult<TpWeight> {
    let mut up = |bytes: &[u8]| -> CoreResult<u64> {
        let sz = bytes.len().max(256);
        let p = driver.alloc_device_bytes(sz)?;
        allocs.push(p);
        *vram = vram.saturating_add(sz);
        if !bytes.is_empty() {
            driver.memcpy_htod_async(p, bytes, stream)?;
        }
        Ok(p)
    };
    match precision {
        CudaResidentPrecision::Fp16 => {
            let mut buf = pack_f32_transposed_to_f16_le(q_w, in_dim, q_dim);
            buf.extend_from_slice(&pack_f32_transposed_to_f16_le(k_w, in_dim, kv_dim));
            buf.extend_from_slice(&pack_f32_transposed_to_f16_le(v_w, in_dim, kv_dim));
            Ok(TpWeight {
                primary: up(&buf)?,
                aux: 0,
            })
        }
        CudaResidentPrecision::Q4_0 | CudaResidentPrecision::Q4_0Dp4a => {
            let (mut sc, mut qs) = pack_f32_transposed_to_q4_0_split(q_w, in_dim, q_dim);
            let (sk, qk) = pack_f32_transposed_to_q4_0_split(k_w, in_dim, kv_dim);
            let (sv, qv) = pack_f32_transposed_to_q4_0_split(v_w, in_dim, kv_dim);
            sc.extend_from_slice(&sk);
            sc.extend_from_slice(&sv);
            qs.extend_from_slice(&qk);
            qs.extend_from_slice(&qv);
            Ok(TpWeight {
                primary: up(&sc)?,
                aux: up(&qs)?,
            })
        }
        CudaResidentPrecision::Fp8E4M3 => {
            let (mut f, mut s) = pack_f32_transposed_to_fp8_e4m3(q_w, in_dim, q_dim);
            let (fk, sk) = pack_f32_transposed_to_fp8_e4m3(k_w, in_dim, kv_dim);
            let (fv, sv) = pack_f32_transposed_to_fp8_e4m3(v_w, in_dim, kv_dim);
            f.extend_from_slice(&fk);
            f.extend_from_slice(&fv);
            s.extend_from_slice(&sk);
            s.extend_from_slice(&sv);
            Ok(TpWeight {
                primary: up(&f)?,
                aux: up(&s)?,
            })
        }
        CudaResidentPrecision::Nvfp4 => {
            let (mut s, mut q) = pack_f32_transposed_to_nvfp4_split(q_w, in_dim, q_dim);
            let (sk, qk) = pack_f32_transposed_to_nvfp4_split(k_w, in_dim, kv_dim);
            let (sv, qv) = pack_f32_transposed_to_nvfp4_split(v_w, in_dim, kv_dim);
            s.extend_from_slice(&sk);
            s.extend_from_slice(&sv);
            q.extend_from_slice(&qk);
            q.extend_from_slice(&qv);
            Ok(TpWeight {
                primary: up(&s)?,
                aux: up(&q)?,
            })
        }
    }
}

fn resolve_tp_funcs(driver: &DynamicCudaDriver, module: usize) -> CoreResult<TpFuncs> {
    Ok(TpFuncs {
        embed_f16: driver.get_function(module, b"tv_cuda_embed_f16\0")?,
        rmsnorm_1row: driver.get_function(module, b"tv_cuda_rmsnorm_1row\0")?,
        gemv_f16_bias: driver.get_function(module, b"tv_cuda_gemv_f16_bias\0")?,
        gemv_swiglu_f16: driver.get_function(module, b"tv_cuda_gemv_swiglu_f16\0")?,
        gemv_q4_0_bias: driver.get_function(module, b"tv_cuda_gemv_q4_0_bias\0")?,
        gemv_swiglu_q4_0: driver.get_function(module, b"tv_cuda_gemv_swiglu_q4_0\0")?,
        quantize_x_q8_1: driver.get_function(module, b"tv_cuda_quantize_x_q8_1\0")?,
        gemv_q4_0_dp4a_bias: driver.get_function(module, b"tv_cuda_gemv_q4_0_dp4a_bias\0")?,
        gemv_swiglu_q4_0_dp4a: driver.get_function(module, b"tv_cuda_gemv_swiglu_q4_0_dp4a\0")?,
        gemv_fp8_bias: driver.get_function(module, b"tv_cuda_gemv_fp8_bias\0")?,
        gemv_swiglu_fp8: driver.get_function(module, b"tv_cuda_gemv_swiglu_fp8\0")?,
        gemv_nvfp4_bias: driver.get_function(module, b"tv_cuda_gemv_nvfp4_bias\0")?,
        gemv_swiglu_nvfp4: driver.get_function(module, b"tv_cuda_gemv_swiglu_nvfp4\0")?,
        rope_kv_write_f16: driver.get_function(module, b"tv_cuda_rope_kv_write_f16\0")?,
        gqa_splitkv_part1: driver.get_function(module, b"tv_cuda_gqa_splitkv_part1\0")?,
        gqa_splitkv_reduce: driver.get_function(module, b"tv_cuda_gqa_splitkv_reduce\0")?,
        argmax_f32: driver.get_function(module, b"tv_cuda_argmax_f32\0")?,
        tp_local_reduce_add: driver.get_function(module, b"tv_cuda_tp_local_reduce_add\0")?,
        tp_direct_p2p_reduce_add: driver
            .get_function(module, b"tv_cuda_tp_direct_p2p_reduce_add\0")?,
    })
}

impl CudaResidentTpSession {
    /// Creates a real multi-GPU CUDA P2P Tensor Parallel session across `ordinals` (`2..=8` GPUs).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        ordinals: &[usize],
        sm: SmVersion,
        spec: CudaResidentSpec,
        embed_table: &[f32],
        layers: &[CudaResidentLayerWeightsRef<'_>],
        final_norm: &[f32],
        lm_head_w: &[f32],
        precision: CudaResidentPrecision,
    ) -> CoreResult<Self> {
        spec.validate()?;
        let tp = ordinals.len();
        if !(2..=MAX_TP_RANKS).contains(&tp) {
            return Err(CoreError::Config(
                "CudaResidentTpSession requires 2..=8 GPU ordinals",
            ));
        }
        if spec.num_q_heads % tp != 0 || spec.ffn_dim % tp != 0 {
            return Err(CoreError::Config(
                "CudaResidentTpSession requires num_q_heads and ffn_dim divisible by tp_size",
            ));
        }

        let full_gqa_ratio = spec.num_q_heads / spec.num_kv_heads;
        let local_q_heads = spec.num_q_heads / tp;
        let kv_sharded = spec.num_kv_heads % tp == 0;
        let local_kv_heads = if kv_sharded {
            spec.num_kv_heads / tp
        } else if full_gqa_ratio % local_q_heads == 0 {
            1
        } else {
            return Err(CoreError::Config(
                "CudaResidentTpSession requires num_kv_heads divisible by tp or gqa_ratio divisible by local_q_heads",
            ));
        };
        let local_q_dim = local_q_heads * spec.head_dim;
        let local_kv_dim = local_kv_heads * spec.head_dim;
        let local_ffn_dim = spec.ffn_dim / tp;
        let split_kv_splits: u32 = if spec.max_seq_len >= 4096 { 32 } else { 16 };

        let full_src = format!(
            "{CUDA_RESIDENT_SM70_SOURCE}\n{CUDA_RESIDENT_QUANT_EXT_SOURCE}\n{CUDA_RESIDENT_TP_ALLREDUCE_SOURCE}"
        );
        let compiled = compile_cuda_source_to_ptx(&full_src, "tv_cuda_resident_tp_v1", sm)?;

        let embed_f16 = pack_f32_to_f16_le(embed_table);
        let final_norm_le = f32_le(final_norm);
        let inv_freqs = crate::cuda_resident_1m::compute_cuda_yarn_inv_freqs_f32(
            spec.head_dim,
            spec.rope_theta,
            spec.max_seq_len,
        );
        let inv_freqs_le = f32_le(&inv_freqs);
        let init_kv_cap =
            crate::cuda_resident_1m::initial_cuda_kv_capacity_for_1m(spec.max_seq_len);
        let kv_cache_bytes = init_kv_cap.saturating_mul(local_kv_dim).saturating_mul(2);
        let full_q_dim = spec.q_dim();
        let full_kv_dim = spec.kv_dim();

        let mut ranks = Vec::with_capacity(tp);
        for (rank_idx, &ord) in ordinals.iter().enumerate() {
            let ctx = driver.retain_and_set_primary_context(ord)?;
            let module = driver.load_module(&compiled.ptx_nul)?;
            let funcs = resolve_tp_funcs(&driver, module)?;
            let stream = driver.create_stream()?;
            let ev_ready = driver.create_event()?;

            let mut allocs = Vec::new();
            let mut vram = 0_usize;
            let alloc_zero = |a: &mut Vec<u64>, v: &mut usize, n: usize| -> CoreResult<u64> {
                let sz = n.max(256);
                let p = driver.alloc_device_bytes(sz)?;
                a.push(p);
                *v = v.saturating_add(sz);
                driver.memset_d8_async(p, 0, sz, stream)?;
                Ok(p)
            };
            let up_bytes = |a: &mut Vec<u64>, v: &mut usize, b: &[u8]| -> CoreResult<u64> {
                let sz = b.len().max(256);
                let p = driver.alloc_device_bytes(sz)?;
                a.push(p);
                *v = v.saturating_add(sz);
                if !b.is_empty() {
                    driver.memcpy_htod_async(p, b, stream)?;
                }
                Ok(p)
            };

            let d_embed = up_bytes(&mut allocs, &mut vram, &embed_f16)?;
            let d_final_norm = up_bytes(&mut allocs, &mut vram, &final_norm_le)?;
            let d_lm_head = if rank_idx == 0 {
                Some(upload_tp_linear(
                    &driver,
                    stream,
                    &mut allocs,
                    &mut vram,
                    lm_head_w,
                    spec.hidden_dim,
                    spec.vocab_size,
                    precision,
                )?)
            } else {
                None
            };
            let d_inv_freqs = up_bytes(&mut allocs, &mut vram, &inv_freqs_le)?;
            let d_zero_bias = alloc_zero(&mut allocs, &mut vram, 256)?;
            let d_step_state = alloc_zero(&mut allocs, &mut vram, 16)?;

            let q_col_start = rank_idx * local_q_dim;
            let kv_col_start = if kv_sharded {
                rank_idx * local_kv_dim
            } else {
                ((rank_idx * local_q_heads) / full_gqa_ratio) * spec.head_dim
            };
            let ffn_col_start = rank_idx * local_ffn_dim;

            let mut dev_layers = Vec::with_capacity(layers.len());
            for layer in layers {
                let attn_norm = up_bytes(&mut allocs, &mut vram, &f32_le(layer.attn_norm))?;
                let q_slice = slice_cols_f32(
                    layer.q_w,
                    spec.hidden_dim,
                    full_q_dim,
                    q_col_start,
                    local_q_dim,
                );
                let k_slice = slice_cols_f32(
                    layer.k_w,
                    spec.hidden_dim,
                    full_kv_dim,
                    kv_col_start,
                    local_kv_dim,
                );
                let v_slice = slice_cols_f32(
                    layer.v_w,
                    spec.hidden_dim,
                    full_kv_dim,
                    kv_col_start,
                    local_kv_dim,
                );
                let qkv_w = upload_tp_qkv(
                    &driver,
                    stream,
                    &mut allocs,
                    &mut vram,
                    &q_slice,
                    &k_slice,
                    &v_slice,
                    spec.hidden_dim,
                    local_q_dim,
                    local_kv_dim,
                    precision,
                )?;
                let qkv_bias =
                    if layer.q_bias.is_some() || layer.k_bias.is_some() || layer.v_bias.is_some() {
                        let mut fused_b = vec![0.0_f32; local_q_dim + 2 * local_kv_dim];
                        if let Some(qb) = layer.q_bias {
                            fused_b[..local_q_dim]
                                .copy_from_slice(&qb[q_col_start..q_col_start + local_q_dim]);
                        }
                        if let Some(kb) = layer.k_bias {
                            fused_b[local_q_dim..local_q_dim + local_kv_dim]
                                .copy_from_slice(&kb[kv_col_start..kv_col_start + local_kv_dim]);
                        }
                        if let Some(vb) = layer.v_bias {
                            fused_b[local_q_dim + local_kv_dim..]
                                .copy_from_slice(&vb[kv_col_start..kv_col_start + local_kv_dim]);
                        }
                        up_bytes(&mut allocs, &mut vram, &f32_le(&fused_b))?
                    } else {
                        0
                    };
                let o_slice = slice_rows_f32(layer.o_w, spec.hidden_dim, q_col_start, local_q_dim);
                let o_w = upload_tp_linear(
                    &driver,
                    stream,
                    &mut allocs,
                    &mut vram,
                    &o_slice,
                    local_q_dim,
                    spec.hidden_dim,
                    precision,
                )?;
                let ffn_norm = up_bytes(&mut allocs, &mut vram, &f32_le(layer.ffn_norm))?;
                let gate_slice = slice_cols_f32(
                    layer.gate_w,
                    spec.hidden_dim,
                    spec.ffn_dim,
                    ffn_col_start,
                    local_ffn_dim,
                );
                let up_slice = slice_cols_f32(
                    layer.up_w,
                    spec.hidden_dim,
                    spec.ffn_dim,
                    ffn_col_start,
                    local_ffn_dim,
                );
                let down_slice =
                    slice_rows_f32(layer.down_w, spec.hidden_dim, ffn_col_start, local_ffn_dim);
                let gate_w = upload_tp_linear(
                    &driver,
                    stream,
                    &mut allocs,
                    &mut vram,
                    &gate_slice,
                    spec.hidden_dim,
                    local_ffn_dim,
                    precision,
                )?;
                let up_w = upload_tp_linear(
                    &driver,
                    stream,
                    &mut allocs,
                    &mut vram,
                    &up_slice,
                    spec.hidden_dim,
                    local_ffn_dim,
                    precision,
                )?;
                let down_w = upload_tp_linear(
                    &driver,
                    stream,
                    &mut allocs,
                    &mut vram,
                    &down_slice,
                    local_ffn_dim,
                    spec.hidden_dim,
                    precision,
                )?;
                let k_cache = alloc_zero(&mut allocs, &mut vram, kv_cache_bytes)?;
                let v_cache = alloc_zero(&mut allocs, &mut vram, kv_cache_bytes)?;
                dev_layers.push(TpLayer {
                    attn_norm,
                    qkv_w,
                    qkv_bias,
                    o_w,
                    ffn_norm,
                    gate_w,
                    up_w,
                    down_w,
                    k_cache,
                    v_cache,
                });
            }

            let max_k_blocks = spec
                .hidden_dim
                .max(local_ffn_dim)
                .max(local_q_dim)
                .div_ceil(CUDA_Q4_0_BLOCK_ELEMS);
            let split_slots = local_q_heads.saturating_mul(split_kv_splits as usize);
            let d_hidden = alloc_zero(&mut allocs, &mut vram, spec.hidden_dim * 4)?;
            let d_normed = alloc_zero(&mut allocs, &mut vram, spec.hidden_dim * 4)?;
            let d_qkv = alloc_zero(&mut allocs, &mut vram, (local_q_dim + 2 * local_kv_dim) * 4)?;
            let d_attn_out = alloc_zero(&mut allocs, &mut vram, local_q_dim * 4)?;
            let d_partial = alloc_zero(&mut allocs, &mut vram, spec.hidden_dim * 4)?;
            let d_peer_gather = alloc_zero(&mut allocs, &mut vram, tp * spec.hidden_dim * 4)?;
            let d_peer_ptrs = alloc_zero(&mut allocs, &mut vram, tp * 8)?;
            let d_gate = alloc_zero(&mut allocs, &mut vram, local_ffn_dim * 4)?;
            let d_logits = if rank_idx == 0 {
                alloc_zero(&mut allocs, &mut vram, spec.vocab_size * 4)?
            } else {
                0
            };
            let d_argmax = if rank_idx == 0 {
                alloc_zero(&mut allocs, &mut vram, 16)?
            } else {
                0
            };
            let d_xq_qs = alloc_zero(&mut allocs, &mut vram, max_k_blocks * 32)?;
            let d_xq_d = alloc_zero(&mut allocs, &mut vram, max_k_blocks * 4)?;
            let d_xq_sub_sum = alloc_zero(&mut allocs, &mut vram, max_k_blocks * 16)?;
            let d_split_m = alloc_zero(&mut allocs, &mut vram, split_slots * 4)?;
            let d_split_l = alloc_zero(&mut allocs, &mut vram, split_slots * 4)?;
            let d_split_acc = alloc_zero(&mut allocs, &mut vram, split_slots * spec.head_dim * 4)?;
            driver.synchronize_stream(stream)?;

            ranks.push(TpRankContext {
                ordinal: ord,
                ctx,
                stream,
                ev_ready,
                module,
                funcs,
                allocations: allocs,
                vram_bytes: vram,
                d_embed,
                d_final_norm,
                d_lm_head,
                d_inv_freqs,
                d_zero_bias,
                d_step_state,
                layers: dev_layers,
                d_hidden,
                d_normed,
                d_qkv,
                d_attn_out,
                d_partial,
                d_peer_gather,
                d_peer_ptrs,
                d_gate,
                d_logits,
                d_argmax,
                d_xq_qs,
                d_xq_d,
                d_xq_sub_sum,
                d_split_m,
                d_split_l,
                d_split_acc,
            });
        }

        // Probe & enable full-mesh CUDA P2P peer access across all selected GPUs.
        let mut full_mesh_p2p = true;
        for i in 0..tp {
            driver.set_current_context(ranks[i].ctx)?;
            for j in 0..tp {
                if i == j {
                    continue;
                }
                let can = driver
                    .can_access_peer(ranks[i].ordinal, ranks[j].ordinal)
                    .unwrap_or(false);
                if can {
                    let enabled = driver.enable_peer_access(ranks[j].ctx).unwrap_or(false);
                    if !enabled {
                        full_mesh_p2p = false;
                    }
                } else {
                    full_mesh_p2p = false;
                }
            }
        }

        // Upload each rank's array of all peer `d_partial` device pointers for Direct UVA P2P.
        let mut peer_ptr_bytes = Vec::with_capacity(tp * 8);
        for r in &ranks {
            peer_ptr_bytes.extend_from_slice(&r.d_partial.to_le_bytes());
        }
        for r in &ranks {
            driver.set_current_context(r.ctx)?;
            driver.memcpy_htod_async(r.d_peer_ptrs, &peer_ptr_bytes, r.stream)?;
            driver.synchronize_stream(r.stream)?;
        }

        let force_peer_copy = matches!(
            std::env::var("TV_CUDA_P2P_MODE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "peer_copy" | "copy" | "memcpy"
        );
        let allreduce_mode = if full_mesh_p2p && !force_peer_copy {
            CudaTpAllReduceMode::DirectUvaP2p
        } else {
            CudaTpAllReduceMode::PeerCopyAsync
        };

        Ok(Self {
            driver,
            spec,
            precision,
            tp_size: tp,
            kv_capacity: init_kv_cap,
            local_q_heads,
            local_kv_heads,
            local_ffn_dim,
            split_kv_splits,
            allreduce_mode,
            p2p_mesh_enabled: full_mesh_p2p,
            compiler_used: compiled.compiler_used,
            ranks,
            last_step_control: None,
            deferred_free_errors: Vec::new(),
        })
    }

    #[must_use]
    pub const fn tp_size(&self) -> usize {
        self.tp_size
    }

    #[must_use]
    pub const fn p2p_mesh_enabled(&self) -> bool {
        self.p2p_mesh_enabled
    }

    #[must_use]
    pub const fn allreduce_mode(&self) -> CudaTpAllReduceMode {
        self.allreduce_mode
    }

    #[must_use]
    pub fn total_vram_bytes(&self) -> usize {
        self.ranks.iter().map(|r| r.vram_bytes).sum()
    }

    #[must_use]
    pub fn compiler_used(&self) -> &str {
        &self.compiler_used
    }

    pub fn reset_kv(&mut self) {
        if let Some(r0) = self.ranks.first() {
            let _ = self.driver.set_current_context(r0.ctx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_rank_linear(
        &self,
        r: &TpRankContext,
        d_x: u64,
        w: TpWeight,
        d_bias: u64,
        d_y: u64,
        k: usize,
        n: usize,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut wp = w.primary;
        let mut b = if d_bias != 0 { d_bias } else { r.d_zero_bias };
        let mut y = d_y;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let mut has_b = u32::from(d_bias != 0);
        let mut add_r = 0_u32;
        let grid = [(n.div_ceil(8)) as u32, 1, 1];
        let block = [32, 8, 1];

        match self.precision {
            CudaResidentPrecision::Fp16 => {
                let mut params: [*mut c_void; 8] = [
                    (&raw mut x).cast(),
                    (&raw mut wp).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_f16_bias,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0 => {
                let mut wq = w.aux;
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut x).cast(),
                    (&raw mut wp).cast(),
                    (&raw mut wq).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_q4_0_bias,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0Dp4a => {
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut xq_qs = r.d_xq_qs;
                let mut xq_d = r.d_xq_d;
                let mut xq_sub = r.d_xq_sub_sum;
                let mut qp: [*mut c_void; 6] = [
                    (&raw mut x).cast(),
                    (&raw mut xq_qs).cast(),
                    (&raw mut xq_d).cast(),
                    (&raw mut xq_sub).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.quantize_x_q8_1,
                        [bpr.max(1), 1, 1],
                        [32, 1, 1],
                        0,
                        r.stream,
                        &mut qp,
                    )?;
                }
                let mut wq = w.aux;
                let mut params: [*mut c_void; 11] = [
                    (&raw mut xq_qs).cast(),
                    (&raw mut xq_d).cast(),
                    (&raw mut xq_sub).cast(),
                    (&raw mut wp).cast(),
                    (&raw mut wq).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_q4_0_dp4a_bias,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let mut ws = w.aux;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut wp).cast(),
                    (&raw mut ws).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_fp8_bias,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Nvfp4 => {
                let mut wq = w.aux;
                let mut bpr = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut x).cast(),
                    (&raw mut wp).cast(),
                    (&raw mut wq).cast(),
                    (&raw mut b).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                    (&raw mut has_b).cast(),
                    (&raw mut add_r).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_nvfp4_bias,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_rank_swiglu(
        &self,
        r: &TpRankContext,
        d_x: u64,
        w_gate: TpWeight,
        w_up: TpWeight,
        d_y: u64,
        k: usize,
        n: usize,
    ) -> CoreResult<()> {
        let mut x = d_x;
        let mut y = d_y;
        let mut ku = k as u32;
        let mut nu = n as u32;
        let grid = [(n.div_ceil(8)) as u32, 1, 1];
        let block = [32, 8, 1];
        match self.precision {
            CudaResidentPrecision::Fp16 => {
                let mut wg = w_gate.primary;
                let mut wu = w_up.primary;
                let mut params: [*mut c_void; 6] = [
                    (&raw mut x).cast(),
                    (&raw mut wg).cast(),
                    (&raw mut wu).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_swiglu_f16,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0 => {
                let mut wgs = w_gate.primary;
                let mut wgq = w_gate.aux;
                let mut wus = w_up.primary;
                let mut wuq = w_up.aux;
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut wgs).cast(),
                    (&raw mut wgq).cast(),
                    (&raw mut wus).cast(),
                    (&raw mut wuq).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_swiglu_q4_0,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Q4_0Dp4a => {
                let mut bpr = k.div_ceil(CUDA_Q4_0_BLOCK_ELEMS) as u32;
                let mut xq_qs = r.d_xq_qs;
                let mut xq_d = r.d_xq_d;
                let mut xq_sub = r.d_xq_sub_sum;
                let mut qp: [*mut c_void; 6] = [
                    (&raw mut x).cast(),
                    (&raw mut xq_qs).cast(),
                    (&raw mut xq_d).cast(),
                    (&raw mut xq_sub).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.quantize_x_q8_1,
                        [bpr.max(1), 1, 1],
                        [32, 1, 1],
                        0,
                        r.stream,
                        &mut qp,
                    )?;
                }
                let mut wgs = w_gate.primary;
                let mut wgq = w_gate.aux;
                let mut wus = w_up.primary;
                let mut wuq = w_up.aux;
                let mut params: [*mut c_void; 10] = [
                    (&raw mut xq_qs).cast(),
                    (&raw mut xq_d).cast(),
                    (&raw mut xq_sub).cast(),
                    (&raw mut wgs).cast(),
                    (&raw mut wgq).cast(),
                    (&raw mut wus).cast(),
                    (&raw mut wuq).cast(),
                    (&raw mut y).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_swiglu_q4_0_dp4a,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Fp8E4M3 => {
                let mut wgp = w_gate.primary;
                let mut wgs = w_gate.aux;
                let mut wup = w_up.primary;
                let mut wus = w_up.aux;
                let mut params: [*mut c_void; 8] = [
                    (&raw mut x).cast(),
                    (&raw mut wgp).cast(),
                    (&raw mut wgs).cast(),
                    (&raw mut wup).cast(),
                    (&raw mut wus).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_swiglu_fp8,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
            CudaResidentPrecision::Nvfp4 => {
                let mut wgs = w_gate.primary;
                let mut wgq = w_gate.aux;
                let mut wus = w_up.primary;
                let mut wuq = w_up.aux;
                let mut bpr = k.div_ceil(CUDA_NVFP4_BLOCK_ELEMS) as u32;
                let mut params: [*mut c_void; 9] = [
                    (&raw mut x).cast(),
                    (&raw mut wgs).cast(),
                    (&raw mut wgq).cast(),
                    (&raw mut wus).cast(),
                    (&raw mut wuq).cast(),
                    (&raw mut y).cast(),
                    (&raw mut ku).cast(),
                    (&raw mut nu).cast(),
                    (&raw mut bpr).cast(),
                ];
                unsafe {
                    self.driver.launch_kernel_raw(
                        r.funcs.gemv_swiglu_nvfp4,
                        grid,
                        block,
                        0,
                        r.stream,
                        &mut params,
                    )
                }
            }
        }
    }

    fn allreduce_partial_into_hidden(&self) -> CoreResult<()> {
        let hidden_u = self.spec.hidden_dim as u32;
        let hidden_bytes = self.spec.hidden_dim * 4;
        let tp_u = self.tp_size as u32;

        // 1. Signal every rank's `d_partial` ready event.
        for r in &self.ranks {
            self.driver.set_current_context(r.ctx)?;
            self.driver.record_event(r.ev_ready, r.stream)?;
        }

        // 2. Wait on all peer events and reduce into `d_hidden`.
        match self.allreduce_mode {
            CudaTpAllReduceMode::DirectUvaP2p => {
                for r in &self.ranks {
                    self.driver.set_current_context(r.ctx)?;
                    for peer in &self.ranks {
                        if peer.ordinal != r.ordinal {
                            self.driver.stream_wait_event(r.stream, peer.ev_ready)?;
                        }
                    }
                    let mut hid = r.d_hidden;
                    let mut ptrs = r.d_peer_ptrs;
                    let mut hu = hidden_u;
                    let mut tpu = tp_u;
                    let mut params: [*mut c_void; 4] = [
                        (&raw mut hid).cast(),
                        (&raw mut ptrs).cast(),
                        (&raw mut hu).cast(),
                        (&raw mut tpu).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.tp_direct_p2p_reduce_add,
                            [hidden_u.div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            r.stream,
                            &mut params,
                        )?;
                    }
                }
            }
            CudaTpAllReduceMode::PeerCopyAsync => {
                for r in &self.ranks {
                    self.driver.set_current_context(r.ctx)?;
                    for (p_idx, peer) in self.ranks.iter().enumerate() {
                        if peer.ordinal != r.ordinal {
                            self.driver.stream_wait_event(r.stream, peer.ev_ready)?;
                        }
                        let dst = r.d_peer_gather + (p_idx * hidden_bytes) as u64;
                        self.driver.memcpy_peer_async(
                            dst,
                            r.ctx,
                            peer.d_partial,
                            peer.ctx,
                            hidden_bytes,
                            r.stream,
                        )?;
                    }
                    let mut hid = r.d_hidden;
                    let mut gath = r.d_peer_gather;
                    let mut hu = hidden_u;
                    let mut tpu = tp_u;
                    let mut params: [*mut c_void; 4] = [
                        (&raw mut hid).cast(),
                        (&raw mut gath).cast(),
                        (&raw mut hu).cast(),
                        (&raw mut tpu).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.tp_local_reduce_add,
                            [hidden_u.div_ceil(256), 1, 1],
                            [256, 1, 1],
                            0,
                            r.stream,
                            &mut params,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn run_forward_all_ranks(&self, token_id: u32, pos: usize) -> CoreResult<()> {
        if pos >= self.spec.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentTpSession position exceeds max_seq_len",
            ));
        }
        let mut step_buf = [0_u8; 8];
        step_buf[0..4].copy_from_slice(&token_id.to_le_bytes());
        step_buf[4..8].copy_from_slice(&(pos as u32).to_le_bytes());

        let hidden_u = self.spec.hidden_dim as u32;
        let vocab_u = self.spec.vocab_size as u32;
        let eps = self.spec.rms_eps;
        let local_q_dim = self.local_q_heads * self.spec.head_dim;
        let local_kv_dim = self.local_kv_heads * self.spec.head_dim;
        let local_qkv_dim = local_q_dim + 2 * local_kv_dim;
        let half_dim = (self.spec.head_dim / 2) as u32;
        let num_q_u = self.local_q_heads as u32;
        let num_kv_u = self.local_kv_heads as u32;
        let gqa_ratio = (self.local_q_heads / self.local_kv_heads) as u32;
        let head_dim_u = self.spec.head_dim as u32;
        let kv_dim_u = local_kv_dim as u32;

        // 1. Upload step state & embedding on all ranks in parallel.
        for r in &self.ranks {
            self.driver.set_current_context(r.ctx)?;
            self.driver
                .memcpy_htod_async(r.d_step_state, &step_buf, r.stream)?;
            let mut emb = r.d_embed;
            let mut dst = r.d_hidden;
            let mut ss = r.d_step_state;
            let mut vu = vocab_u;
            let mut hu = hidden_u;
            let mut params: [*mut c_void; 5] = [
                (&raw mut emb).cast(),
                (&raw mut dst).cast(),
                (&raw mut ss).cast(),
                (&raw mut vu).cast(),
                (&raw mut hu).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    r.funcs.embed_f16,
                    [hidden_u.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    r.stream,
                    &mut params,
                )?;
            }
        }

        // 2. Transformer layers: attention shard -> P2P AllReduce -> FFN shard -> P2P AllReduce.
        for layer_idx in 0..self.spec.num_layers {
            for r in &self.ranks {
                self.driver.set_current_context(r.ctx)?;
                let layer = &r.layers[layer_idx];
                {
                    let mut x = r.d_hidden;
                    let mut w = layer.attn_norm;
                    let mut y = r.d_normed;
                    let mut hu = hidden_u;
                    let mut e = eps;
                    let mut params: [*mut c_void; 5] = [
                        (&raw mut x).cast(),
                        (&raw mut w).cast(),
                        (&raw mut y).cast(),
                        (&raw mut hu).cast(),
                        (&raw mut e).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.rmsnorm_1row,
                            [1, 1, 1],
                            [256, 1, 1],
                            0,
                            r.stream,
                            &mut params,
                        )?;
                    }
                }
                self.enqueue_rank_linear(
                    r,
                    r.d_normed,
                    layer.qkv_w,
                    layer.qkv_bias,
                    r.d_qkv,
                    self.spec.hidden_dim,
                    local_qkv_dim,
                )?;

                let d_q = r.d_qkv;
                let d_k = r.d_qkv + (local_q_dim as u64) * 4;
                let d_v = r.d_qkv + ((local_q_dim + local_kv_dim) as u64) * 4;
                {
                    let mut q = d_q;
                    let mut k = d_k;
                    let mut v = d_v;
                    let mut inv = r.d_inv_freqs;
                    let mut kc = layer.k_cache;
                    let mut vc = layer.v_cache;
                    let mut ss = r.d_step_state;
                    let mut hd = head_dim_u;
                    let mut nq = num_q_u;
                    let mut nkv = num_kv_u;
                    let mut kvd = kv_dim_u;
                    let mut params: [*mut c_void; 11] = [
                        (&raw mut q).cast(),
                        (&raw mut k).cast(),
                        (&raw mut v).cast(),
                        (&raw mut inv).cast(),
                        (&raw mut kc).cast(),
                        (&raw mut vc).cast(),
                        (&raw mut ss).cast(),
                        (&raw mut hd).cast(),
                        (&raw mut nq).cast(),
                        (&raw mut nkv).cast(),
                        (&raw mut kvd).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.rope_kv_write_f16,
                            [half_dim.div_ceil(32), num_q_u, 1],
                            [32, 1, 1],
                            0,
                            r.stream,
                            &mut params,
                        )?;
                    }
                }
                {
                    let mut q = d_q;
                    let mut kc = layer.k_cache;
                    let mut vc = layer.v_cache;
                    let mut sm = r.d_split_m;
                    let mut sl = r.d_split_l;
                    let mut sa = r.d_split_acc;
                    let mut ss = r.d_step_state;
                    let mut nq = num_q_u;
                    let mut gr = gqa_ratio;
                    let mut hd = head_dim_u;
                    let mut kvd = kv_dim_u;
                    let mut ns = self.split_kv_splits;
                    let mut p1: [*mut c_void; 12] = [
                        (&raw mut q).cast(),
                        (&raw mut kc).cast(),
                        (&raw mut vc).cast(),
                        (&raw mut sm).cast(),
                        (&raw mut sl).cast(),
                        (&raw mut sa).cast(),
                        (&raw mut ss).cast(),
                        (&raw mut nq).cast(),
                        (&raw mut gr).cast(),
                        (&raw mut hd).cast(),
                        (&raw mut kvd).cast(),
                        (&raw mut ns).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.gqa_splitkv_part1,
                            [num_q_u, self.split_kv_splits, 1],
                            [128, 1, 1],
                            0,
                            r.stream,
                            &mut p1,
                        )?;
                    }
                    let mut out = r.d_attn_out;
                    let mut p2: [*mut c_void; 7] = [
                        (&raw mut sm).cast(),
                        (&raw mut sl).cast(),
                        (&raw mut sa).cast(),
                        (&raw mut out).cast(),
                        (&raw mut nq).cast(),
                        (&raw mut hd).cast(),
                        (&raw mut ns).cast(),
                    ];
                    let red_threads = (head_dim_u.div_ceil(32) * 32).clamp(32, 256);
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.gqa_splitkv_reduce,
                            [num_q_u, 1, 1],
                            [red_threads, 1, 1],
                            0,
                            r.stream,
                            &mut p2,
                        )?;
                    }
                }
                self.enqueue_rank_linear(
                    r,
                    r.d_attn_out,
                    layer.o_w,
                    0,
                    r.d_partial,
                    local_q_dim,
                    self.spec.hidden_dim,
                )?;
            }

            // Attention P2P AllReduce + Residual add into d_hidden on every rank.
            self.allreduce_partial_into_hidden()?;

            // FFN shard on every rank.
            for r in &self.ranks {
                self.driver.set_current_context(r.ctx)?;
                let layer = &r.layers[layer_idx];
                {
                    let mut x = r.d_hidden;
                    let mut w = layer.ffn_norm;
                    let mut y = r.d_normed;
                    let mut hu = hidden_u;
                    let mut e = eps;
                    let mut params: [*mut c_void; 5] = [
                        (&raw mut x).cast(),
                        (&raw mut w).cast(),
                        (&raw mut y).cast(),
                        (&raw mut hu).cast(),
                        (&raw mut e).cast(),
                    ];
                    unsafe {
                        self.driver.launch_kernel_raw(
                            r.funcs.rmsnorm_1row,
                            [1, 1, 1],
                            [256, 1, 1],
                            0,
                            r.stream,
                            &mut params,
                        )?;
                    }
                }
                self.enqueue_rank_swiglu(
                    r,
                    r.d_normed,
                    layer.gate_w,
                    layer.up_w,
                    r.d_gate,
                    self.spec.hidden_dim,
                    self.local_ffn_dim,
                )?;
                self.enqueue_rank_linear(
                    r,
                    r.d_gate,
                    layer.down_w,
                    0,
                    r.d_partial,
                    self.local_ffn_dim,
                    self.spec.hidden_dim,
                )?;
            }

            // FFN P2P AllReduce + Residual add into d_hidden on every rank.
            self.allreduce_partial_into_hidden()?;
        }

        // 3. Final RMSNorm + LM Head exclusively on rank 0.
        let r0 = &self.ranks[0];
        self.driver.set_current_context(r0.ctx)?;
        {
            let mut x = r0.d_hidden;
            let mut w = r0.d_final_norm;
            let mut y = r0.d_normed;
            let mut hu = hidden_u;
            let mut e = eps;
            let mut params: [*mut c_void; 5] = [
                (&raw mut x).cast(),
                (&raw mut w).cast(),
                (&raw mut y).cast(),
                (&raw mut hu).cast(),
                (&raw mut e).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    r0.funcs.rmsnorm_1row,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    r0.stream,
                    &mut params,
                )?;
            }
        }
        let lm_w = r0
            .d_lm_head
            .ok_or(CoreError::InvalidLayout("rank 0 missing lm_head"))?;
        self.enqueue_rank_linear(
            r0,
            r0.d_normed,
            lm_w,
            0,
            r0.d_logits,
            self.spec.hidden_dim,
            self.spec.vocab_size,
        )
    }

    /// Two-phase atomic reserve-then-commit dynamic KV capacity expansion across all TP ranks
    /// (`4,096 -> 1,048,576` tokens, `C20`/`F29`/`A3.08`). Every raw `u64` device pointer is
    /// registered IMMEDIATELY upon allocation inside [`StagedAllocationGuard`], so any copy or
    /// final stream-sync failure frees ALL ranks' staged allocations without leaking and records
    /// any deferred-free errors explicitly.
    fn ensure_kv_capacity(&mut self, needed_tokens: usize) -> CoreResult<()> {
        if needed_tokens <= self.kv_capacity {
            return Ok(());
        }
        let new_cap = crate::cuda_resident_1m::next_growing_cuda_kv_capacity(
            self.kv_capacity,
            needed_tokens,
            self.spec.max_seq_len,
        )?;
        let local_kv_dim = self.local_kv_heads * self.spec.head_dim;
        let old_bytes = self
            .kv_capacity
            .saturating_mul(local_kv_dim)
            .saturating_mul(2);
        let new_bytes = new_cap.saturating_mul(local_kv_dim).saturating_mul(2);

        // Phase 1: Register every allocation immediately in a context-bound RAII guard.
        let driver_for_guard = Arc::clone(&self.driver);
        let mut guard = StagedAllocationGuard::new(move |ctx, ptr| {
            driver_for_guard.set_current_context(ctx)?;
            driver_for_guard.free_device_bytes(ptr)
        });
        let mut staged_all: Vec<Vec<(u64, u64)>> = Vec::with_capacity(self.ranks.len());
        let reserve_res: CoreResult<()> = (|| {
            for (rank_idx, r) in self.ranks.iter().enumerate() {
                self.driver.set_current_context(r.ctx)?;
                self.driver.synchronize_stream(r.stream)?;
                let mut new_kvs = Vec::with_capacity(r.layers.len());
                for layer in &r.layers {
                    let nk = self.driver.alloc_device_bytes(new_bytes.max(256))?;
                    guard.register(rank_idx, r.ctx, nk);
                    let nv = self.driver.alloc_device_bytes(new_bytes.max(256))?;
                    guard.register(rank_idx, r.ctx, nv);
                    if old_bytes > 0 {
                        self.driver
                            .memcpy_dtod_async(nk, layer.k_cache, old_bytes, r.stream)?;
                        self.driver
                            .memcpy_dtod_async(nv, layer.v_cache, old_bytes, r.stream)?;
                    }
                    new_kvs.push((nk, nv));
                }
                self.driver.synchronize_stream(r.stream)?;
                staged_all.push(new_kvs);
            }
            Ok(())
        })();

        if let Err(e) = reserve_res {
            let free_errs = guard.rollback_now();
            self.deferred_free_errors.extend(free_errs);
            return Err(e);
        }

        // Phase 2: Commit atomically across all ranks now that every rank succeeded.
        let _committed = guard.commit_and_disarm();
        for (rank_idx, (r, new_kvs)) in self.ranks.iter_mut().zip(staged_all).enumerate() {
            let ctx_res = self.driver.set_current_context(r.ctx);
            for (layer, (nk, nv)) in r.layers.iter_mut().zip(new_kvs) {
                let (old_k, old_v) = (layer.k_cache, layer.v_cache);
                layer.k_cache = nk;
                layer.v_cache = nv;
                r.allocations.retain(|&p| p != old_k && p != old_v);
                r.allocations.push(nk);
                r.allocations.push(nv);
                for old_ptr in [old_k, old_v] {
                    let free_res = match &ctx_res {
                        Ok(()) => self.driver.free_device_bytes(old_ptr),
                        Err(err) => Err(err.clone()),
                    };
                    if let Err(err) = free_res {
                        self.deferred_free_errors.push(CudaDeferredFreeError {
                            rank_idx,
                            ctx: r.ctx,
                            device_ptr: old_ptr,
                            reason: err.to_string(),
                        });
                    }
                }
            }
            let delta = new_bytes.saturating_sub(old_bytes) * 2 * r.layers.len();
            r.vram_bytes = r.vram_bytes.saturating_add(delta);
        }
        self.kv_capacity = new_cap;
        Ok(())
    }

    /// Returns the currently committed uniform KV capacity shared by all TP ranks.
    #[must_use]
    pub fn kv_capacity(&self) -> usize {
        self.kv_capacity
    }

    /// Returns any deferred device-pointer free errors recorded during rollback or KV rotation.
    #[must_use]
    pub fn deferred_free_errors(&self) -> &[CudaDeferredFreeError] {
        &self.deferred_free_errors
    }

    /// Returns the last committed multi-rank step control frame.
    #[must_use]
    pub const fn last_step_control(&self) -> Option<CudaStepControlFrame> {
        self.last_step_control
    }

    /// Validates and broadcasts `(token_id, position, route_digest, depth_cfg, epoch)` across
    /// all TP ranks, aborting BEFORE commit on any rank divergence (`F29`/`A3.08`).
    pub fn synchronize_step_control_frame(
        &mut self,
        frame: CudaStepControlFrame,
        rank_proposals: Option<&[CudaStepControlFrame]>,
    ) -> CoreResult<CudaStepControlFrame> {
        frame.validate(self.spec.vocab_size, self.spec.max_seq_len)?;
        if let Some(prev) = self.last_step_control {
            if frame.epoch <= prev.epoch {
                return Err(CoreError::InvalidLayout(
                    "CudaResidentTpSession step control epoch must advance monotonically",
                ));
            }
        }
        if let Some(proposals) = rank_proposals {
            if proposals.len() != self.tp_size {
                return Err(CoreError::InvalidLayout(
                    "CudaResidentTpSession rank_proposals count must match tp_size",
                ));
            }
            CudaStepControlCoordinator::validate_and_broadcast(frame, proposals)?;
        }
        self.ensure_kv_capacity(frame.position + 1)?;
        let payload = frame.to_le_bytes();
        for r in &self.ranks {
            self.driver.set_current_context(r.ctx)?;
            self.driver
                .memcpy_htod_async(r.d_step_state, &payload, r.stream)?;
            self.driver.synchronize_stream(r.stream)?;
        }
        self.last_step_control = Some(frame);
        Ok(frame)
    }

    /// Broadcasts a Rank-0 step control decision across all TP ranks before issuing kernels (`F29`).
    pub fn synchronize_step_control(&mut self, token_id: u32, pos: usize) -> CoreResult<()> {
        let next_epoch = self
            .last_step_control
            .map_or(1, |f| f.epoch.saturating_add(1));
        let frame = CudaStepControlFrame {
            token_id,
            position: pos,
            route_digest: 0,
            depth_cfg: 1,
            epoch: next_epoch,
        };
        let _ = self.synchronize_step_control_frame(frame, None)?;
        Ok(())
    }

    pub fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.ensure_kv_capacity(pos + 1)?;
        self.run_forward_all_ranks(token_id, pos)?;
        let r0 = &self.ranks[0];
        self.driver.set_current_context(r0.ctx)?;
        let mut out = vec![0_u8; self.spec.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out, r0.d_logits, r0.stream)?;
        self.driver.synchronize_stream(r0.stream)?;
        Ok(le_f32(&out))
    }

    pub fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.ensure_kv_capacity(pos + 1)?;
        self.run_forward_all_ranks(token_id, pos)?;
        let r0 = &self.ranks[0];
        self.driver.set_current_context(r0.ctx)?;
        let mut logits = r0.d_logits;
        let mut out_tok = r0.d_argmax;
        let mut vocab = self.spec.vocab_size as u32;
        let mut params: [*mut c_void; 3] = [
            (&raw mut logits).cast(),
            (&raw mut out_tok).cast(),
            (&raw mut vocab).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                r0.funcs.argmax_f32,
                [1, 1, 1],
                [256, 1, 1],
                0,
                r0.stream,
                &mut params,
            )?;
        }
        let mut tok = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut tok, r0.d_argmax, r0.stream)?;
        self.driver.synchronize_stream(r0.stream)?;
        Ok(u32::from_le_bytes(tok))
    }

    /// Chunked prefill across all TP ranks (`TP = 2..=8`), advancing KV in bounded slices of
    /// `chunk_size` tokens (honoring `TV_CUDA_TP_CHUNK_SIZE`) and returning total chunks executed.
    pub fn prefill_tokens_chunked(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        chunk_size: usize,
    ) -> CoreResult<usize> {
        if token_ids.is_empty() {
            return Ok(0);
        }
        self.ensure_kv_capacity(start_pos + token_ids.len())?;
        let eff_chunk = std::env::var("TV_CUDA_TP_CHUNK_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(chunk_size.max(1));
        let mut chunks = 0_usize;
        let mut offset = 0_usize;
        while offset < token_ids.len() {
            let end = (offset + eff_chunk).min(token_ids.len());
            for (i, &tok) in token_ids[offset..end].iter().enumerate() {
                self.run_forward_all_ranks(tok, start_pos + offset + i)?;
            }
            chunks += 1;
            offset = end;
        }
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp_allreduce_source_is_header_free_and_sharding_helpers_exact() {
        assert!(!CUDA_RESIDENT_TP_ALLREDUCE_SOURCE.contains("#include"));
        assert!(CUDA_RESIDENT_TP_ALLREDUCE_SOURCE.contains("tv_cuda_tp_local_reduce_add"));
        assert!(CUDA_RESIDENT_TP_ALLREDUCE_SOURCE.contains("tv_cuda_tp_direct_p2p_reduce_add"));

        // Verify Megatron column + row sharding reproduces exact W_out * (W_in * x) sum across TP=2.
        let x = [1.0_f32, -2.0, 0.5, 3.0];
        let w_col: Vec<f32> = (0..16).map(|i| (i as f32 - 7.0) * 0.25).collect(); // [4, 4]
        let w_row: Vec<f32> = (0..16).map(|i| (i as f32 - 5.0) * 0.2).collect(); // [4, 4]

        let mut h_ref = [0.0_f32; 4];
        for c in 0..4 {
            for r in 0..4 {
                h_ref[c] += x[r] * w_col[r * 4 + c];
            }
        }
        let mut y_ref = [0.0_f32; 4];
        for c in 0..4 {
            for r in 0..4 {
                y_ref[c] += h_ref[r] * w_row[r * 4 + c];
            }
        }

        let mut y_tp = [0.0_f32; 4];
        for rank in 0..2 {
            let wc_r = slice_cols_f32(&w_col, 4, 4, rank * 2, 2);
            let wr_r = slice_rows_f32(&w_row, 4, rank * 2, 2);
            let mut h_r = [0.0_f32; 2];
            for c in 0..2 {
                for r in 0..4 {
                    h_r[c] += x[r] * wc_r[r * 2 + c];
                }
            }
            for c in 0..4 {
                for r in 0..2 {
                    y_tp[c] += h_r[r] * wr_r[r * 4 + c];
                }
            }
        }
        for i in 0..4 {
            assert!((y_ref[i] - y_tp[i]).abs() < 1e-5);
        }

        // Verify Megatron column + row sharding + AllReduce exactness across TP=2, TP=4, and TP=8!
        let hidden = 16_usize;
        let x16: Vec<f32> = (0..hidden).map(|i| ((i as f32) - 7.5) * 0.13).collect();
        let w_col16: Vec<f32> = (0..hidden * hidden)
            .map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let w_row16: Vec<f32> = (0..hidden * hidden)
            .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.04)
            .collect();
        let mut h16 = vec![0.0_f32; hidden];
        for c in 0..hidden {
            for r in 0..hidden {
                h16[c] += x16[r] * w_col16[r * hidden + c];
            }
        }
        let mut y16_ref = vec![0.0_f32; hidden];
        for c in 0..hidden {
            for r in 0..hidden {
                y16_ref[c] += h16[r] * w_row16[r * hidden + c];
            }
        }
        for tp in [2_usize, 4, 8] {
            let local_d = hidden / tp;
            let mut y_tp_sum = vec![0.0_f32; hidden];
            for rank in 0..tp {
                let wc_r = slice_cols_f32(&w_col16, hidden, hidden, rank * local_d, local_d);
                let wr_r = slice_rows_f32(&w_row16, hidden, rank * local_d, local_d);
                let mut h_r = vec![0.0_f32; local_d];
                for c in 0..local_d {
                    for r in 0..hidden {
                        h_r[c] += x16[r] * wc_r[r * local_d + c];
                    }
                }
                for c in 0..hidden {
                    for r in 0..local_d {
                        y_tp_sum[c] += h_r[r] * wr_r[r * hidden + c];
                    }
                }
            }
            for i in 0..hidden {
                assert!(
                    (y16_ref[i] - y_tp_sum[i]).abs() < 1e-4,
                    "TP={tp} mismatch at idx {i}: ref={} tp={}",
                    y16_ref[i],
                    y_tp_sum[i]
                );
            }
        }
    }
}
