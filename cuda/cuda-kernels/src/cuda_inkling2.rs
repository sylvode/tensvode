//! Single-stream full GPU-resident NVIDIA CUDA executor for `inkling2_loop`
//! (`Inkling 2 Mini` / `TML-d24-varloop`) models (SM70 V100 through SM120 Blackwell).
//!
//! Keeps all 24 physical layers, 4-controller varloop weights, 48 effective KV & causal
//! short-conv slots, and 200K LM head resident in GPU VRAM. Executes all 48 effective layers
//! + 2-stage GPU Argmax on one non-blocking CUDA stream with ZERO intermediate PCIe syncs!

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_inkling2_src::CUDA_INKLING2_RESIDENT_SOURCE;

/// Maximum depth attention residual blocks (`blk.0..23` with block size 2 -> <= 16).
pub const MAX_CUDA_INK2_RES_BLOCKS: usize = 16;

/// Supported MoE expert quantization formats for `CudaResidentInkling2Session`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaInk2MoeQuantKind {
    Nvfp4,
    Q5K,
    Q80,
}

/// Architecture configuration for [`CudaResidentInkling2Session`].
#[derive(Clone, Debug)]
pub struct CudaInkling2Config {
    pub block_count: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub attn_res_block_size: usize,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window: usize,
    pub shortconv_l_cache: usize,
    pub vocab_size_unpadded: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,
}

impl CudaInkling2Config {
    #[must_use]
    pub const fn effective_layer_count(&self) -> usize {
        self.block_count
            + self.loop_count.saturating_sub(1) * self.loop_end.saturating_sub(self.loop_start)
    }
}

/// Loop controller weights for one looped physical layer (`loop_start..loop_end`).
#[derive(Clone, Debug)]
pub struct CudaInkling2LoopLayerUpload {
    pub msg_query: Vec<f32>,
    pub ctrl_down: [Vec<f32>; 4],
    pub ctrl_gain: [Vec<f32>; 4],
    pub ctrl_forget: [Vec<f32>; 4],
}

/// Top-level model weights uploaded before streaming per-layer weights.
#[derive(Clone, Debug)]
pub struct CudaInkling2HeaderUpload {
    pub config: CudaInkling2Config,
    pub token_embd_q8: Vec<u8>,
    pub token_embd_norm: Vec<f32>,
    pub output_weight_q8: Vec<u8>,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub loop_layers: Vec<CudaInkling2LoopLayerUpload>,
}

/// One physical layer's raw quantized & dense weights for streaming VRAM upload.
#[derive(Clone, Debug)]
pub struct CudaInkling2LayerUpload {
    pub is_swa: bool,
    pub attn_res_query: Option<Vec<f32>>,
    pub attn_norm_swa: Option<Vec<f32>>,
    pub attn_q_inp_norm: Option<Vec<f32>>,
    pub attn_k_inp_norm: Option<Vec<f32>>,
    pub attn_v_inp_norm: Option<Vec<f32>>,
    pub attn_k_conv_proj: Option<Vec<f32>>,
    pub attn_v_conv_proj: Option<Vec<f32>>,
    pub wq_q8: Vec<u8>,
    pub wk_q8: Vec<u8>,
    pub wv_q8: Vec<u8>,
    pub wo_q8: Vec<u8>,
    pub wqkv_gate_q8: Vec<u8>,
    pub attn_rel_q8: Vec<u8>,
    pub attn_sink_proj: Vec<f32>,
    pub attn_q_clip: Vec<f32>,
    pub attn_rel_clip: Vec<f32>,
    pub attn_rel_bias: Vec<f32>,
    pub attn_k_conv: Vec<f32>,
    pub attn_v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate_inp: Vec<f32>,
    pub exp_probs_b: Option<Vec<f32>>,
    pub ffn_gate_up_kind: CudaInk2MoeQuantKind,
    pub ffn_gate_up_bytes: Vec<u8>,
    pub ffn_gate_up_scales: Vec<f32>,
    pub ffn_down_kind: CudaInk2MoeQuantKind,
    pub ffn_down_bytes: Vec<u8>,
    pub ffn_down_scales: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shift = (14 - new_exp) as u32;
        let m = mant | 0x0080_0000;
        let half = 1_u32 << (shift - 1);
        let rem = m & ((1_u32 << shift) - 1);
        let q = m >> shift;
        let inc = u32::from(rem > half || (rem == half && (q & 1) != 0));
        return sign | ((q + inc) as u16);
    }
    let rem = mant & 0x1FFF;
    let q = mant >> 13;
    let inc = u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
    let res = (((new_exp as u32) << 10) + q + inc).min(0x7C00);
    sign | (res as u16)
}

fn f32_slice_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_slice_to_f16_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
    }
    out
}

struct Ink2CudaFuncs {
    embd_q8_norm: usize,
    copy_f32: usize,
    rmsnorm: usize,
    mix_depth: usize,
    mix_depth_rmsnorm: usize,
    rmsnorm_pair_batch: usize,
    loop_ctrl_apply_f16: usize,
    gemv_q8_0: usize,
    wo_q8_postconv_res: usize,
    gemv_f16: usize,
    shortconv_k_clip_store: usize,
    shortconv_v_norm_store: usize,
    q_r_clip_tau: usize,
    gqa_rel_sink_gate: usize,
    router_select_topk: usize,
    moe_gate_up_nvfp4: usize,
    moe_gate_up_q5_k: usize,
    moe_down_post_nvfp4: usize,
    moe_down_post_q8_0: usize,
    lmhead_q8_argmax1: usize,
    lmhead_q8_logits: usize,
    argmax_stage2: usize,
}

struct GpuInk2Layer {
    is_swa: bool,
    attn_res_query: u64,
    attn_norm_swa: u64,
    attn_qkv_inp_norm: u64,
    attn_k_conv_proj_f16: u64,
    attn_v_conv_proj_f16: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    wo: u64,
    wqkv_gate: u64,
    attn_rel: u64,
    attn_sink_proj_f16: u64,
    attn_q_clip: u64,
    attn_rel_clip: u64,
    attn_rel_bias: u64,
    attn_k_conv: u64,
    attn_v_conv: u64,
    attn_post_conv: u64,
    ffn_res_query: u64,
    ffn_norm: u64,
    ffn_gate_inp_f16: u64,
    exp_probs_b: u64,
    ffn_gate_up_kind: CudaInk2MoeQuantKind,
    ffn_gate_up: u64,
    ffn_gate_up_scales: u64,
    ffn_down_kind: CudaInk2MoeQuantKind,
    ffn_down: u64,
    ffn_down_scales: u64,
    ffn_post_conv: u64,
}

struct GpuInk2LoopLayer {
    msg_query: u64,
    ctrl_down_f16: [u64; 4],
    ctrl_gain_f16: [u64; 4],
    ctrl_forget_f16: [u64; 4],
}

struct GpuInk2SlotState {
    is_swa: bool,
    capacity: usize,
    k_cache: u64,
    v_cache: u64,
    pos_cache: u64,
    k_conv_hist: u64,
    k_conv_bytes: usize,
    v_conv_hist: u64,
    v_conv_bytes: usize,
    attn_post_hist: u64,
    attn_post_bytes: usize,
    ffn_post_hist: u64,
    ffn_post_bytes: usize,
}

struct GpuInk2Scratch {
    cur: u64,
    inp_sa: u64,
    ffn_inp: u64,
    prelude: u64,
    bank_out: u64,
    blocks_norm: u64,
    prelude_blocks: u64,
    bank_norm: u64,
    attn_in: u64,
    attn_normed: u64,
    loop_msgs: u64,
    ctrl_pair: u64,
    ctrl_h: u64,
    q_buf: u64,
    k_raw: u64,
    v_raw: u64,
    k_dyn: u64,
    v_dyn: u64,
    r_buf: u64,
    sinks: u64,
    gate_logits: u64,
    attn_out: u64,
    ffn_in: u64,
    ffn_normed: u64,
    router_logits: u64,
    exp_ids: u64,
    exp_weights: u64,
    moe_hidden: u64,
    dummy_f32: u64,
    partial_vals: u64,
    partial_idx: u64,
    out_token: u64,
    logits_out: u64,
}

/// Full GPU-resident single-stream NVIDIA CUDA session for `Inkling-2-Mini` (48 effective layers,
/// 128-expert Top-8 NVFP4/Q5_K/Q8_0 MoE, zero intermediate PCIe syncs).
pub struct CudaResidentInkling2Session {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    cfg: CudaInkling2Config,
    funcs: Ink2CudaFuncs,
    compiler_used: String,
    vram_bytes: usize,
    allocations: Vec<u64>,
    token_embd: u64,
    token_embd_norm: u64,
    output_weight: u64,
    output_norm: u64,
    output_res_query: u64,
    layers: Vec<GpuInk2Layer>,
    loop_layers: Vec<GpuInk2LoopLayer>,
    slots: Vec<GpuInk2SlotState>,
    scratch: GpuInk2Scratch,
    seq_pos: usize,
    lm_stage1_groups: usize,
}

unsafe impl Send for CudaResidentInkling2Session {}

impl Drop for CudaResidentInkling2Session {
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

impl CudaResidentInkling2Session {
    /// Streaming layer-by-layer VRAM upload: drops each layer's host buffers immediately after
    /// async HtoD copy to minimize peak host RAM.
    pub fn new_streaming<F>(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        header: CudaInkling2HeaderUpload,
        mut load_layer: F,
    ) -> CoreResult<Self>
    where
        F: FnMut(usize) -> CoreResult<CudaInkling2LayerUpload>,
    {
        driver.set_current_context(primary_ctx)?;
        let cfg = header.config;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_INKLING2_RESIDENT_SOURCE,
            "tv_cuda_inkling2_resident_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = Ink2CudaFuncs {
            embd_q8_norm: driver.get_function(module, b"tv_ink2_embd_q8_0_norm\0")?,
            copy_f32: driver.get_function(module, b"tv_ink2_copy_f32\0")?,
            rmsnorm: driver.get_function(module, b"tv_ink2_rmsnorm\0")?,
            mix_depth: driver.get_function(module, b"tv_ink2_mix_depth\0")?,
            mix_depth_rmsnorm: driver.get_function(module, b"tv_ink2_mix_depth_rmsnorm\0")?,
            rmsnorm_pair_batch: driver.get_function(module, b"tv_ink2_rmsnorm_pair_batch\0")?,
            loop_ctrl_apply_f16: driver.get_function(module, b"tv_ink2_loop_ctrl_apply_f16\0")?,
            gemv_q8_0: driver.get_function(module, b"tv_ink2_gemv_q8_0\0")?,
            wo_q8_postconv_res: driver.get_function(module, b"tv_ink2_wo_q8_postconv_res\0")?,
            gemv_f16: driver.get_function(module, b"tv_ink2_gemv_f16\0")?,
            shortconv_k_clip_store: driver
                .get_function(module, b"tv_ink2_shortconv_k_clip_store\0")?,
            shortconv_v_norm_store: driver
                .get_function(module, b"tv_ink2_shortconv_v_norm_store\0")?,
            q_r_clip_tau: driver.get_function(module, b"tv_ink2_q_r_clip_tau\0")?,
            gqa_rel_sink_gate: driver.get_function(module, b"tv_ink2_gqa_rel_sink_gate\0")?,
            router_select_topk: driver.get_function(module, b"tv_ink2_router_select_topk\0")?,
            moe_gate_up_nvfp4: driver.get_function(module, b"tv_ink2_moe_gate_up_situ_nvfp4\0")?,
            moe_gate_up_q5_k: driver.get_function(module, b"tv_ink2_moe_gate_up_situ_q5_k\0")?,
            moe_down_post_nvfp4: driver
                .get_function(module, b"tv_ink2_moe_down_postconv_res_nvfp4\0")?,
            moe_down_post_q8_0: driver
                .get_function(module, b"tv_ink2_moe_down_postconv_res_q8_0\0")?,
            lmhead_q8_argmax1: driver
                .get_function(module, b"tv_ink2_lmhead_q8_0_softcap_argmax1\0")?,
            lmhead_q8_logits: driver
                .get_function(module, b"tv_ink2_lmhead_q8_0_softcap_logits\0")?,
            argmax_stage2: driver.get_function(module, b"tv_ink2_argmax_stage2\0")?,
        };
        let stream = driver.create_stream()?;

        let mut allocations = Vec::new();
        let mut vram_bytes = 0_usize;
        let alloc_zero = |allocs: &mut Vec<u64>, total: &mut usize, sz: usize| -> CoreResult<u64> {
            let n = sz.max(256);
            let p = driver.alloc_device_bytes(n)?;
            allocs.push(p);
            *total = total.saturating_add(n);
            driver.memset_d8_async(p, 0, n, stream)?;
            Ok(p)
        };
        let alloc_fill =
            |allocs: &mut Vec<u64>, total: &mut usize, sz: usize, byte: u8| -> CoreResult<u64> {
                let n = sz.max(256);
                let p = driver.alloc_device_bytes(n)?;
                allocs.push(p);
                *total = total.saturating_add(n);
                driver.memset_d8_async(p, byte, n, stream)?;
                Ok(p)
            };
        let up_u8 = |allocs: &mut Vec<u64>, total: &mut usize, data: &[u8]| -> CoreResult<u64> {
            let n = data.len().max(256);
            let p = driver.alloc_device_bytes(n)?;
            allocs.push(p);
            *total = total.saturating_add(n);
            if !data.is_empty() {
                driver.memcpy_htod_async(p, data, stream)?;
            }
            Ok(p)
        };
        let up_f32 = |allocs: &mut Vec<u64>, total: &mut usize, data: &[f32]| -> CoreResult<u64> {
            let bytes = f32_slice_to_le(data);
            up_u8(allocs, total, &bytes)
        };
        let up_f16 = |allocs: &mut Vec<u64>, total: &mut usize, data: &[f32]| -> CoreResult<u64> {
            let bytes = f32_slice_to_f16_le(data);
            up_u8(allocs, total, &bytes)
        };

        let token_embd = up_u8(&mut allocations, &mut vram_bytes, &header.token_embd_q8)?;
        let token_embd_norm = up_f32(&mut allocations, &mut vram_bytes, &header.token_embd_norm)?;
        let output_weight = up_u8(&mut allocations, &mut vram_bytes, &header.output_weight_q8)?;
        let output_norm = up_f32(&mut allocations, &mut vram_bytes, &header.output_norm)?;
        let output_res_query = up_f32(&mut allocations, &mut vram_bytes, &header.output_res_query)?;
        let loop_uploads = header.loop_layers;
        drop(header.token_embd_q8);
        drop(header.output_weight_q8);

        let mut layers = Vec::with_capacity(cfg.block_count);
        for i in 0..cfg.block_count {
            let l = load_layer(i)?;
            let attn_qkv_inp_norm = if l.is_swa {
                0
            } else {
                let mut cat = Vec::with_capacity(3 * cfg.n_embd);
                for opt in [&l.attn_q_inp_norm, &l.attn_k_inp_norm, &l.attn_v_inp_norm] {
                    if let Some(v) = opt {
                        cat.extend_from_slice(v);
                    } else {
                        cat.resize(cat.len() + cfg.n_embd, 1.0_f32);
                    }
                }
                up_f32(&mut allocations, &mut vram_bytes, &cat)?
            };
            layers.push(GpuInk2Layer {
                is_swa: l.is_swa,
                attn_res_query: match &l.attn_res_query {
                    Some(v) => up_f32(&mut allocations, &mut vram_bytes, v)?,
                    None => 0,
                },
                attn_norm_swa: match &l.attn_norm_swa {
                    Some(v) => up_f32(&mut allocations, &mut vram_bytes, v)?,
                    None => 0,
                },
                attn_qkv_inp_norm,
                attn_k_conv_proj_f16: match &l.attn_k_conv_proj {
                    Some(v) => up_f16(&mut allocations, &mut vram_bytes, v)?,
                    None => 0,
                },
                attn_v_conv_proj_f16: match &l.attn_v_conv_proj {
                    Some(v) => up_f16(&mut allocations, &mut vram_bytes, v)?,
                    None => 0,
                },
                wq: up_u8(&mut allocations, &mut vram_bytes, &l.wq_q8)?,
                wk: up_u8(&mut allocations, &mut vram_bytes, &l.wk_q8)?,
                wv: up_u8(&mut allocations, &mut vram_bytes, &l.wv_q8)?,
                wo: up_u8(&mut allocations, &mut vram_bytes, &l.wo_q8)?,
                wqkv_gate: up_u8(&mut allocations, &mut vram_bytes, &l.wqkv_gate_q8)?,
                attn_rel: up_u8(&mut allocations, &mut vram_bytes, &l.attn_rel_q8)?,
                attn_sink_proj_f16: up_f16(&mut allocations, &mut vram_bytes, &l.attn_sink_proj)?,
                attn_q_clip: up_f32(&mut allocations, &mut vram_bytes, &l.attn_q_clip)?,
                attn_rel_clip: up_f32(&mut allocations, &mut vram_bytes, &l.attn_rel_clip)?,
                attn_rel_bias: up_f32(&mut allocations, &mut vram_bytes, &l.attn_rel_bias)?,
                attn_k_conv: up_f32(&mut allocations, &mut vram_bytes, &l.attn_k_conv)?,
                attn_v_conv: up_f32(&mut allocations, &mut vram_bytes, &l.attn_v_conv)?,
                attn_post_conv: up_f32(&mut allocations, &mut vram_bytes, &l.attn_post_conv)?,
                ffn_res_query: up_f32(&mut allocations, &mut vram_bytes, &l.ffn_res_query)?,
                ffn_norm: up_f32(&mut allocations, &mut vram_bytes, &l.ffn_norm)?,
                ffn_gate_inp_f16: up_f16(&mut allocations, &mut vram_bytes, &l.ffn_gate_inp)?,
                exp_probs_b: match &l.exp_probs_b {
                    Some(v) => up_f32(&mut allocations, &mut vram_bytes, v)?,
                    None => 0,
                },
                ffn_gate_up_kind: l.ffn_gate_up_kind,
                ffn_gate_up: up_u8(&mut allocations, &mut vram_bytes, &l.ffn_gate_up_bytes)?,
                ffn_gate_up_scales: up_f32(
                    &mut allocations,
                    &mut vram_bytes,
                    &l.ffn_gate_up_scales,
                )?,
                ffn_down_kind: l.ffn_down_kind,
                ffn_down: up_u8(&mut allocations, &mut vram_bytes, &l.ffn_down_bytes)?,
                ffn_down_scales: up_f32(&mut allocations, &mut vram_bytes, &l.ffn_down_scales)?,
                ffn_post_conv: up_f32(&mut allocations, &mut vram_bytes, &l.ffn_post_conv)?,
            });
            driver.synchronize_stream(stream)?;
        }

        let mut loop_layers = Vec::with_capacity(loop_uploads.len());
        for ll in &loop_uploads {
            let mut cd = [0_u64; 4];
            let mut cg = [0_u64; 4];
            let mut cf = [0_u64; 4];
            for c in 0..4 {
                cd[c] = up_f16(&mut allocations, &mut vram_bytes, &ll.ctrl_down[c])?;
                cg[c] = up_f16(&mut allocations, &mut vram_bytes, &ll.ctrl_gain[c])?;
                cf[c] = up_f16(&mut allocations, &mut vram_bytes, &ll.ctrl_forget[c])?;
            }
            loop_layers.push(GpuInk2LoopLayer {
                msg_query: up_f32(&mut allocations, &mut vram_bytes, &ll.msg_query)?,
                ctrl_down_f16: cd,
                ctrl_gain_f16: cg,
                ctrl_forget_f16: cf,
            });
        }

        let n_slots = cfg.effective_layer_count();
        let core_len = cfg.loop_end - cfg.loop_start;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let hlen = cfg.shortconv_l_cache.saturating_sub(1);
        let hist_stride = hlen + 8;
        let mut slots = Vec::with_capacity(n_slots);
        for slot in 0..n_slots {
            let ip = if slot < cfg.block_count {
                slot
            } else {
                cfg.loop_start + (slot - cfg.block_count) % core_len
            };
            let is_swa = layers[ip].is_swa;
            let cap = if is_swa {
                cfg.sliding_window + 128
            } else {
                cfg.max_seq_len.max(64)
            };
            let kv_bytes = cap * kv_dim * 2;
            let k_conv_bytes = kv_dim * hist_stride * 4;
            let v_conv_bytes = kv_dim * hist_stride * 4;
            let attn_post_bytes = cfg.n_embd * hist_stride * 4;
            let ffn_post_bytes = cfg.n_embd * hist_stride * 4;
            slots.push(GpuInk2SlotState {
                is_swa,
                capacity: cap,
                k_cache: alloc_zero(&mut allocations, &mut vram_bytes, kv_bytes)?,
                v_cache: alloc_zero(&mut allocations, &mut vram_bytes, kv_bytes)?,
                pos_cache: alloc_fill(&mut allocations, &mut vram_bytes, cap * 4, 0xFF)?,
                k_conv_hist: alloc_zero(&mut allocations, &mut vram_bytes, k_conv_bytes)?,
                k_conv_bytes,
                v_conv_hist: alloc_zero(&mut allocations, &mut vram_bytes, v_conv_bytes)?,
                v_conv_bytes,
                attn_post_hist: alloc_zero(&mut allocations, &mut vram_bytes, attn_post_bytes)?,
                attn_post_bytes,
                ffn_post_hist: alloc_zero(&mut allocations, &mut vram_bytes, ffn_post_bytes)?,
                ffn_post_bytes,
            });
        }

        let lm_stage1_groups = cfg.vocab_size_unpadded.div_ceil(16);
        let q_dim = cfg.n_head * cfg.head_dim;
        let scratch = GpuInk2Scratch {
            cur: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            inp_sa: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            ffn_inp: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            prelude: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            bank_out: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            blocks_norm: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                MAX_CUDA_INK2_RES_BLOCKS * cfg.n_embd * 4,
            )?,
            prelude_blocks: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                MAX_CUDA_INK2_RES_BLOCKS * cfg.n_embd * 4,
            )?,
            bank_norm: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                MAX_CUDA_INK2_RES_BLOCKS * cfg.n_embd * 4,
            )?,
            attn_in: alloc_zero(&mut allocations, &mut vram_bytes, 3 * cfg.n_embd * 4)?,
            attn_normed: alloc_zero(&mut allocations, &mut vram_bytes, 3 * cfg.n_embd * 4)?,
            loop_msgs: alloc_zero(&mut allocations, &mut vram_bytes, 4 * cfg.n_embd * 4)?,
            ctrl_pair: alloc_zero(&mut allocations, &mut vram_bytes, 3 * 2 * cfg.n_embd * 4)?,
            ctrl_h: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                3 * cfg.loop_gate_rank * 4,
            )?,
            q_buf: alloc_zero(&mut allocations, &mut vram_bytes, q_dim * 4)?,
            k_raw: alloc_zero(&mut allocations, &mut vram_bytes, kv_dim * 4)?,
            v_raw: alloc_zero(&mut allocations, &mut vram_bytes, kv_dim * 4)?,
            k_dyn: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                cfg.shortconv_l_cache * cfg.n_head_kv * 4,
            )?,
            v_dyn: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                cfg.shortconv_l_cache * cfg.n_head_kv * 4,
            )?,
            r_buf: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                cfg.n_head * cfg.d_rel * 4,
            )?,
            sinks: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_head * 4)?,
            gate_logits: alloc_zero(&mut allocations, &mut vram_bytes, q_dim * 4)?,
            attn_out: alloc_zero(&mut allocations, &mut vram_bytes, q_dim * 4)?,
            ffn_in: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            ffn_normed: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_embd * 4)?,
            router_logits: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_expert * 4)?,
            exp_ids: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_expert_used * 4)?,
            exp_weights: alloc_zero(&mut allocations, &mut vram_bytes, cfg.n_expert_used * 4)?,
            moe_hidden: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                cfg.n_expert_used * cfg.n_ff_exp * 4,
            )?,
            dummy_f32: alloc_zero(&mut allocations, &mut vram_bytes, 256)?,
            partial_vals: alloc_zero(&mut allocations, &mut vram_bytes, lm_stage1_groups * 4)?,
            partial_idx: alloc_zero(&mut allocations, &mut vram_bytes, lm_stage1_groups * 4)?,
            out_token: alloc_zero(&mut allocations, &mut vram_bytes, 16)?,
            logits_out: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                cfg.vocab_size_unpadded * 4,
            )?,
        };
        driver.synchronize_stream(stream)?;

        Ok(Self {
            driver,
            primary_ctx,
            stream,
            module,
            cfg,
            funcs,
            compiler_used: compiled.compiler_used,
            vram_bytes,
            allocations,
            token_embd,
            token_embd_norm,
            output_weight,
            output_norm,
            output_res_query,
            layers,
            loop_layers,
            slots,
            scratch,
            seq_pos: 0,
            lm_stage1_groups,
        })
    }

    #[must_use]
    pub const fn allocated_vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[must_use]
    pub fn compiler_used(&self) -> &str {
        &self.compiler_used
    }

    #[must_use]
    pub const fn seq_pos(&self) -> usize {
        self.seq_pos
    }

    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }

    /// Resets all 48 KV and causal short-conv states on GPU to position 0.
    pub fn reset_state(&mut self) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        for s in &self.slots {
            self.driver
                .memset_d8_async(s.pos_cache, 0xFF, s.capacity * 4, self.stream)?;
            self.driver
                .memset_d8_async(s.k_conv_hist, 0, s.k_conv_bytes, self.stream)?;
            self.driver
                .memset_d8_async(s.v_conv_hist, 0, s.v_conv_bytes, self.stream)?;
            self.driver
                .memset_d8_async(s.attn_post_hist, 0, s.attn_post_bytes, self.stream)?;
            self.driver
                .memset_d8_async(s.ffn_post_hist, 0, s.ffn_post_bytes, self.stream)?;
        }
        self.driver.synchronize_stream(self.stream)?;
        self.seq_pos = 0;
        Ok(())
    }

    /// Prefills a slice of prompt tokens in a single GPU stream with ZERO intermediate host syncs
    /// and zero unnecessary LM head projections.
    pub fn prefill_tokens(&mut self, token_ids: &[u32]) -> CoreResult<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        if self.seq_pos + token_ids.len() > self.cfg.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentInkling2Session::prefill_tokens exceeds max_seq_len",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        for &tok in token_ids {
            self.enqueue_full_step(tok, self.seq_pos, false, false)?;
            self.seq_pos += 1;
        }
        self.driver.synchronize_stream(self.stream)
    }

    /// Runs all 48 effective layers + 200K LM head + 2-stage GPU Argmax with ONE single 4-byte sync.
    pub fn step_token_argmax(&mut self, token_id: u32) -> CoreResult<u32> {
        if self.seq_pos >= self.cfg.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentInkling2Session exceeded max_seq_len",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_full_step(token_id, self.seq_pos, true, false)?;
        self.seq_pos += 1;
        let mut out = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.scratch.out_token, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(u32::from_le_bytes(out))
    }

    /// Runs all 48 effective layers + soft-capped Q8_0 LM head and returns full FP32 logits.
    pub fn step_token_logits(&mut self, token_id: u32) -> CoreResult<Vec<f32>> {
        if self.seq_pos >= self.cfg.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "CudaResidentInkling2Session exceeded max_seq_len",
            ));
        }
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_full_step(token_id, self.seq_pos, false, true)?;
        self.seq_pos += 1;
        let mut out_bytes = vec![0_u8; self.cfg.vocab_size_unpadded * 4];
        self.driver
            .memcpy_dtoh_async(&mut out_bytes, self.scratch.logits_out, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn enqueue_copy(
        &self,
        src: u64,
        src_off: usize,
        dst: u64,
        dst_off: usize,
        count: usize,
    ) -> CoreResult<()> {
        if count == 0 {
            return Ok(());
        }
        let mut s = src;
        let mut d = dst;
        let mut so = src_off as u32;
        let mut doff = dst_off as u32;
        let mut cnt = count as u32;
        let mut p: [*mut c_void; 5] = [
            (&raw mut s).cast(),
            (&raw mut d).cast(),
            (&raw mut so).cast(),
            (&raw mut doff).cast(),
            (&raw mut cnt).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.copy_f32,
                [cnt.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_rmsnorm(
        &self,
        src: u64,
        gamma: u64,
        dst: u64,
        dst_off: usize,
        eps: f32,
    ) -> CoreResult<()> {
        let mut s = src;
        let mut g = if gamma != 0 {
            gamma
        } else {
            self.scratch.dummy_f32
        };
        let mut d = dst;
        let mut n = self.cfg.n_embd as u32;
        let mut doff = dst_off as u32;
        let mut e = eps;
        let mut hg = u32::from(gamma != 0);
        let mut p: [*mut c_void; 7] = [
            (&raw mut s).cast(),
            (&raw mut g).cast(),
            (&raw mut d).cast(),
            (&raw mut n).cast(),
            (&raw mut doff).cast(),
            (&raw mut e).cast(),
            (&raw mut hg).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.rmsnorm,
                [1, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_mix_depth(
        &self,
        blocks_norm: u64,
        n_blocks: usize,
        cur: u64,
        query: u64,
        n_queries: usize,
        out: u64,
    ) -> CoreResult<()> {
        let mut bn = blocks_norm;
        let mut c = cur;
        let mut q = query;
        let mut o = out;
        let mut n = self.cfg.n_embd as u32;
        let mut nb = n_blocks as u32;
        let mut nq = n_queries as u32;
        let mut p: [*mut c_void; 7] = [
            (&raw mut bn).cast(),
            (&raw mut c).cast(),
            (&raw mut q).cast(),
            (&raw mut o).cast(),
            (&raw mut n).cast(),
            (&raw mut nb).cast(),
            (&raw mut nq).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.mix_depth,
                [nq, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mix_depth_rmsnorm(
        &self,
        blocks_norm: u64,
        n_blocks: usize,
        cur: u64,
        query: u64,
        gamma: u64,
        n_queries: usize,
        gamma_stride: usize,
        eps: f32,
        out: u64,
    ) -> CoreResult<()> {
        let mut bn = blocks_norm;
        let mut c = cur;
        let mut q = query;
        let mut g = gamma;
        let mut o = out;
        let mut n = self.cfg.n_embd as u32;
        let mut nb = n_blocks as u32;
        let mut nq = n_queries as u32;
        let mut gs = gamma_stride as u32;
        let mut e = eps;
        let mut p: [*mut c_void; 10] = [
            (&raw mut bn).cast(),
            (&raw mut c).cast(),
            (&raw mut q).cast(),
            (&raw mut g).cast(),
            (&raw mut o).cast(),
            (&raw mut n).cast(),
            (&raw mut nb).cast(),
            (&raw mut nq).cast(),
            (&raw mut gs).cast(),
            (&raw mut e).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.mix_depth_rmsnorm,
                [nq, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_gemv_q8(
        &self,
        x: u64,
        w: u64,
        out: u64,
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<()> {
        let mut xp = x;
        let mut wp = w;
        let mut op = out;
        let mut in_u = in_dim as u32;
        let mut out_u = out_dim as u32;
        let mut blks = in_dim.div_ceil(32) as u32;
        let mut p: [*mut c_void; 6] = [
            (&raw mut xp).cast(),
            (&raw mut wp).cast(),
            (&raw mut op).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
            (&raw mut blks).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.gemv_q8_0,
                [out_u.div_ceil(8), 1, 1],
                [32, 4, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_gemv_f16(
        &self,
        x: u64,
        w_f16: u64,
        out: u64,
        in_dim: usize,
        out_dim: usize,
    ) -> CoreResult<()> {
        let mut xp = x;
        let mut wp = w_f16;
        let mut op = out;
        let mut in_u = in_dim as u32;
        let mut out_u = out_dim as u32;
        let mut p: [*mut c_void; 5] = [
            (&raw mut xp).cast(),
            (&raw mut wp).cast(),
            (&raw mut op).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.gemv_f16,
                [out_u.div_ceil(4), 1, 1],
                [32, 4, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_loop_control_batch(
        &self,
        cur_buf: u64,
        cur_base: usize,
        msg_base: usize,
        ll: &GpuInk2LoopLayer,
        ctrl_start: usize,
        n_branches: usize,
    ) -> CoreResult<()> {
        let n_embd = self.cfg.n_embd;
        let rank = self.cfg.loop_gate_rank;
        {
            let mut c = cur_buf;
            let mut m = self.scratch.loop_msgs;
            let mut o = self.scratch.ctrl_pair;
            let mut ne = n_embd as u32;
            let mut nb = n_branches as u32;
            let mut cb = cur_base as u32;
            let mut mb = msg_base as u32;
            let mut p: [*mut c_void; 7] = [
                (&raw mut c).cast(),
                (&raw mut m).cast(),
                (&raw mut o).cast(),
                (&raw mut ne).cast(),
                (&raw mut nb).cast(),
                (&raw mut cb).cast(),
                (&raw mut mb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.rmsnorm_pair_batch,
                    [2, nb, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        let pair_stride = (2 * n_embd * 4) as u64;
        let h_stride = (rank * 4) as u64;
        for b in 0..n_branches {
            self.enqueue_gemv_f16(
                self.scratch.ctrl_pair + (b as u64) * pair_stride,
                ll.ctrl_down_f16[ctrl_start + b],
                self.scratch.ctrl_h + (b as u64) * h_stride,
                2 * n_embd,
                rank,
            )?;
        }
        for b in 0..n_branches {
            let mut c = cur_buf;
            let mut m = self.scratch.loop_msgs;
            let mut h = self.scratch.ctrl_h + (b as u64) * h_stride;
            let mut wg = ll.ctrl_gain_f16[ctrl_start + b];
            let mut wf = ll.ctrl_forget_f16[ctrl_start + b];
            let mut ne = n_embd as u32;
            let mut rk = rank as u32;
            let mut co = (cur_base + b * n_embd) as u32;
            let mut mo = (msg_base + b * n_embd) as u32;
            let mut p: [*mut c_void; 9] = [
                (&raw mut c).cast(),
                (&raw mut m).cast(),
                (&raw mut h).cast(),
                (&raw mut wg).cast(),
                (&raw mut wf).cast(),
                (&raw mut ne).cast(),
                (&raw mut rk).cast(),
                (&raw mut co).cast(),
                (&raw mut mo).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.loop_ctrl_apply_f16,
                    [ne.div_ceil(4), 1, 1],
                    [32, 4, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }

    fn enqueue_full_step(
        &self,
        token_id: u32,
        pos: usize,
        compute_argmax: bool,
        compute_logits: bool,
    ) -> CoreResult<()> {
        let n_embd = self.cfg.n_embd;
        let start = self.cfg.loop_start;
        let end = self.cfg.loop_end;
        let n_phys = self.cfg.block_count;
        let tau = 1.0_f32
            + self.cfg.log_scale_alpha
                * (((pos + 1) as f32) / (self.cfg.log_scale_floor as f32))
                    .max(1.0_f32)
                    .ln();

        // 1. Token embedding lookup + RMSNorm -> scratch.cur.
        {
            let mut te = self.token_embd;
            let mut tn = self.token_embd_norm;
            let mut out = self.scratch.cur;
            let mut tid = token_id;
            let mut ne = n_embd as u32;
            let mut blks = n_embd.div_ceil(32) as u32;
            let mut eps = self.cfg.rms_norm_eps;
            let mut p: [*mut c_void; 7] = [
                (&raw mut te).cast(),
                (&raw mut tn).cast(),
                (&raw mut out).cast(),
                (&raw mut tid).cast(),
                (&raw mut ne).cast(),
                (&raw mut blks).cast(),
                (&raw mut eps).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.embd_q8_norm,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        let mut n_blocks = 0_usize;
        for ip in 0..start {
            self.enqueue_layer(ip, ip, pos, tau, &mut n_blocks, None, 0)?;
        }

        let prelude_blocks_len = n_blocks;
        self.enqueue_copy(self.scratch.cur, 0, self.scratch.prelude, 0, n_embd)?;
        if prelude_blocks_len > 0 {
            self.enqueue_copy(
                self.scratch.blocks_norm,
                0,
                self.scratch.prelude_blocks,
                0,
                prelude_blocks_len * n_embd,
            )?;
        }

        for pass in 0..self.cfg.loop_count {
            let mut n_bank = 0_usize;
            if pass > 0 {
                let split_at = (prelude_blocks_len + 1).min(n_blocks);
                n_bank = n_blocks.saturating_sub(split_at);
                self.enqueue_copy(self.scratch.cur, 0, self.scratch.bank_out, 0, n_embd)?;
                if n_bank > 0 {
                    self.enqueue_copy(
                        self.scratch.blocks_norm,
                        split_at * n_embd,
                        self.scratch.bank_norm,
                        0,
                        n_bank * n_embd,
                    )?;
                }
                self.enqueue_copy(self.scratch.prelude, 0, self.scratch.cur, 0, n_embd)?;
                if prelude_blocks_len > 0 {
                    self.enqueue_copy(
                        self.scratch.prelude_blocks,
                        0,
                        self.scratch.blocks_norm,
                        0,
                        prelude_blocks_len * n_embd,
                    )?;
                }
                n_blocks = prelude_blocks_len;
            }
            for ip in start..end {
                let slot = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (end - start) + (ip - start)
                };
                let ll = if pass == 0 {
                    None
                } else {
                    Some(&self.loop_layers[ip - start])
                };
                self.enqueue_layer(slot, ip, pos, tau, &mut n_blocks, ll, n_bank)?;
            }
        }

        for ip in end..n_phys {
            self.enqueue_layer(ip, ip, pos, tau, &mut n_blocks, None, 0)?;
        }

        if !compute_argmax && !compute_logits {
            return Ok(());
        }

        self.enqueue_mix_depth_rmsnorm(
            self.scratch.blocks_norm,
            n_blocks,
            self.scratch.cur,
            self.output_res_query,
            self.output_norm,
            1,
            0,
            self.cfg.rms_norm_eps,
            self.scratch.ffn_normed,
        )?;

        let mut x = self.scratch.ffn_normed;
        let mut w = self.output_weight;
        let mut in_u = n_embd as u32;
        let mut vocab_u = self.cfg.vocab_size_unpadded as u32;
        let mut blks = n_embd.div_ceil(32) as u32;
        let mut sc = self.cfg.final_logit_softcapping;

        if compute_logits {
            let mut dst = self.scratch.logits_out;
            let mut p: [*mut c_void; 7] = [
                (&raw mut x).cast(),
                (&raw mut w).cast(),
                (&raw mut dst).cast(),
                (&raw mut in_u).cast(),
                (&raw mut vocab_u).cast(),
                (&raw mut blks).cast(),
                (&raw mut sc).cast(),
            ];
            return unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.lmhead_q8_logits,
                    [self.lm_stage1_groups as u32, 1, 1],
                    [32, 4, 1],
                    0,
                    self.stream,
                    &mut p,
                )
            };
        }

        let mut pv = self.scratch.partial_vals;
        let mut pi = self.scratch.partial_idx;
        let mut p1: [*mut c_void; 8] = [
            (&raw mut x).cast(),
            (&raw mut w).cast(),
            (&raw mut pv).cast(),
            (&raw mut pi).cast(),
            (&raw mut in_u).cast(),
            (&raw mut vocab_u).cast(),
            (&raw mut blks).cast(),
            (&raw mut sc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.lmhead_q8_argmax1,
                [self.lm_stage1_groups as u32, 1, 1],
                [32, 4, 1],
                0,
                self.stream,
                &mut p1,
            )?;
        }

        let mut ot = self.scratch.out_token;
        let mut cnt = self.lm_stage1_groups as u32;
        let mut p2: [*mut c_void; 4] = [
            (&raw mut pv).cast(),
            (&raw mut pi).cast(),
            (&raw mut ot).cast(),
            (&raw mut cnt).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.argmax_stage2,
                [1, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p2,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_layer(
        &self,
        slot_idx: usize,
        ip: usize,
        pos: usize,
        tau: f32,
        n_blocks: &mut usize,
        loop_layer: Option<&GpuInk2LoopLayer>,
        n_bank: usize,
    ) -> CoreResult<()> {
        let layer = &self.layers[ip];
        let slot = &self.slots[slot_idx];
        let n_embd = self.cfg.n_embd;
        let n_embd_bytes = (n_embd * 4) as u64;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;

        self.enqueue_copy(self.scratch.cur, 0, self.scratch.inp_sa, 0, n_embd)?;

        let (k_in_off, v_in_off) = if let Some(ll) = loop_layer {
            self.enqueue_mix_depth(
                self.scratch.bank_norm,
                n_bank,
                self.scratch.bank_out,
                ll.msg_query,
                4,
                self.scratch.loop_msgs,
            )?;
            if layer.attn_res_query != 0 {
                let nq = if layer.is_swa { 1 } else { 3 };
                self.enqueue_mix_depth(
                    self.scratch.blocks_norm,
                    *n_blocks,
                    self.scratch.cur,
                    layer.attn_res_query,
                    nq,
                    self.scratch.attn_in,
                )?;
            } else {
                self.enqueue_copy(self.scratch.cur, 0, self.scratch.attn_in, 0, n_embd)?;
            }
            if layer.is_swa {
                self.enqueue_copy(
                    self.scratch.attn_in,
                    0,
                    self.scratch.attn_in,
                    n_embd,
                    n_embd,
                )?;
                self.enqueue_copy(
                    self.scratch.attn_in,
                    0,
                    self.scratch.attn_in,
                    2 * n_embd,
                    n_embd,
                )?;
            }
            self.enqueue_loop_control_batch(self.scratch.attn_in, 0, 0, ll, 0, 3)?;
            for j in 0..3 {
                let g = if layer.is_swa {
                    layer.attn_norm_swa
                } else if layer.attn_qkv_inp_norm != 0 {
                    layer.attn_qkv_inp_norm + (j as u64) * n_embd_bytes
                } else {
                    0
                };
                self.enqueue_rmsnorm(
                    self.scratch.attn_in + (j as u64) * n_embd_bytes,
                    g,
                    self.scratch.attn_normed,
                    j * n_embd,
                    eps,
                )?;
            }
            (n_embd_bytes, 2 * n_embd_bytes)
        } else if layer.attn_res_query != 0 {
            if layer.is_swa {
                if layer.attn_norm_swa != 0 {
                    self.enqueue_mix_depth_rmsnorm(
                        self.scratch.blocks_norm,
                        *n_blocks,
                        self.scratch.cur,
                        layer.attn_res_query,
                        layer.attn_norm_swa,
                        1,
                        0,
                        eps,
                        self.scratch.attn_normed,
                    )?;
                } else {
                    self.enqueue_mix_depth(
                        self.scratch.blocks_norm,
                        *n_blocks,
                        self.scratch.cur,
                        layer.attn_res_query,
                        1,
                        self.scratch.attn_in,
                    )?;
                    self.enqueue_rmsnorm(
                        self.scratch.attn_in,
                        0,
                        self.scratch.attn_normed,
                        0,
                        eps,
                    )?;
                }
                (0, 0)
            } else if layer.attn_qkv_inp_norm != 0 {
                self.enqueue_mix_depth_rmsnorm(
                    self.scratch.blocks_norm,
                    *n_blocks,
                    self.scratch.cur,
                    layer.attn_res_query,
                    layer.attn_qkv_inp_norm,
                    3,
                    n_embd,
                    eps,
                    self.scratch.attn_normed,
                )?;
                (n_embd_bytes, 2 * n_embd_bytes)
            } else {
                self.enqueue_mix_depth(
                    self.scratch.blocks_norm,
                    *n_blocks,
                    self.scratch.cur,
                    layer.attn_res_query,
                    3,
                    self.scratch.attn_in,
                )?;
                for j in 0..3 {
                    self.enqueue_rmsnorm(
                        self.scratch.attn_in + (j as u64) * n_embd_bytes,
                        0,
                        self.scratch.attn_normed,
                        j * n_embd,
                        eps,
                    )?;
                }
                (n_embd_bytes, 2 * n_embd_bytes)
            }
        } else {
            self.enqueue_rmsnorm(
                self.scratch.cur,
                layer.attn_norm_swa,
                self.scratch.attn_normed,
                0,
                eps,
            )?;
            (0, 0)
        };

        // Q, K, V, R, Gate, Sink (+ K/V dynamic conv proj on global layers).
        self.enqueue_gemv_q8(
            self.scratch.attn_normed,
            layer.wq,
            self.scratch.q_buf,
            n_embd,
            q_dim,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed + k_in_off,
            layer.wk,
            self.scratch.k_raw,
            n_embd,
            kv_dim,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed + v_in_off,
            layer.wv,
            self.scratch.v_raw,
            n_embd,
            kv_dim,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed,
            layer.attn_rel,
            self.scratch.r_buf,
            n_embd,
            self.cfg.n_head * self.cfg.d_rel,
        )?;
        self.enqueue_gemv_q8(
            self.scratch.attn_normed,
            layer.wqkv_gate,
            self.scratch.gate_logits,
            n_embd,
            q_dim,
        )?;
        self.enqueue_gemv_f16(
            self.scratch.attn_normed,
            layer.attn_sink_proj_f16,
            self.scratch.sinks,
            n_embd,
            self.cfg.n_head,
        )?;
        let dyn_dim = self.cfg.shortconv_l_cache * self.cfg.n_head_kv;
        if layer.attn_k_conv_proj_f16 != 0 {
            self.enqueue_gemv_f16(
                self.scratch.attn_normed + k_in_off,
                layer.attn_k_conv_proj_f16,
                self.scratch.k_dyn,
                n_embd,
                dyn_dim,
            )?;
        }
        if layer.attn_v_conv_proj_f16 != 0 {
            self.enqueue_gemv_f16(
                self.scratch.attn_normed + v_in_off,
                layer.attn_v_conv_proj_f16,
                self.scratch.v_dyn,
                n_embd,
                dyn_dim,
            )?;
        }

        // K shortconv+clip+store, V shortconv+norm+store, Q/R clip+tau.
        let kv_slot = if slot.is_swa {
            pos % slot.capacity
        } else {
            pos
        };
        let cache_len = (pos + 1).min(slot.capacity);
        let has_dyn = u32::from(!layer.is_swa);
        {
            let mut kr = self.scratch.k_raw;
            let mut cw = layer.attn_k_conv;
            let mut dt = self.scratch.k_dyn;
            let mut ch = slot.k_conv_hist;
            let mut kc = slot.k_cache;
            let mut pc = slot.pos_cache;
            let mut kvd = kv_dim as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut nkv = self.cfg.n_head_kv as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut hdyn = has_dyn;
            let mut kvs = kv_slot as u32;
            let mut pos_u = pos as u32;
            let mut qkc = self.cfg.qk_clip;
            let mut p: [*mut c_void; 14] = [
                (&raw mut kr).cast(),
                (&raw mut cw).cast(),
                (&raw mut dt).cast(),
                (&raw mut ch).cast(),
                (&raw mut kc).cast(),
                (&raw mut pc).cast(),
                (&raw mut kvd).cast(),
                (&raw mut hd).cast(),
                (&raw mut nkv).cast(),
                (&raw mut nc).cast(),
                (&raw mut hdyn).cast(),
                (&raw mut kvs).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut qkc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.shortconv_k_clip_store,
                    [nkv, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut vr = self.scratch.v_raw;
            let mut cw = layer.attn_v_conv;
            let mut dt = self.scratch.v_dyn;
            let mut ch = slot.v_conv_hist;
            let mut vc = slot.v_cache;
            let mut kvd = kv_dim as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut nkv = self.cfg.n_head_kv as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut hdyn = has_dyn;
            let mut kvs = kv_slot as u32;
            let mut e = eps;
            let mut p: [*mut c_void; 12] = [
                (&raw mut vr).cast(),
                (&raw mut cw).cast(),
                (&raw mut dt).cast(),
                (&raw mut ch).cast(),
                (&raw mut vc).cast(),
                (&raw mut kvd).cast(),
                (&raw mut hd).cast(),
                (&raw mut nkv).cast(),
                (&raw mut nc).cast(),
                (&raw mut hdyn).cast(),
                (&raw mut kvs).cast(),
                (&raw mut e).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.shortconv_v_norm_store,
                    [nkv, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        {
            let mut qb = self.scratch.q_buf;
            let mut qcw = layer.attn_q_clip;
            let mut rb = self.scratch.r_buf;
            let mut rcw = layer.attn_rel_clip;
            let mut nh = self.cfg.n_head as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut dr = self.cfg.d_rel as u32;
            let mut qkc = self.cfg.qk_clip;
            let mut rlc = self.cfg.rel_clip;
            let mut t_eff = if layer.is_swa { 1.0_f32 } else { tau };
            let mut p: [*mut c_void; 10] = [
                (&raw mut qb).cast(),
                (&raw mut qcw).cast(),
                (&raw mut rb).cast(),
                (&raw mut rcw).cast(),
                (&raw mut nh).cast(),
                (&raw mut hd).cast(),
                (&raw mut dr).cast(),
                (&raw mut qkc).cast(),
                (&raw mut rlc).cast(),
                (&raw mut t_eff).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.q_r_clip_tau,
                    [nh, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // 8-warp SWA/Global GQA + relative bias + zero sink + sigmoid output gate.
        {
            let mut qb = self.scratch.q_buf;
            let mut rb = self.scratch.r_buf;
            let mut sk = self.scratch.sinks;
            let mut rlb = layer.attn_rel_bias;
            let mut kc = slot.k_cache;
            let mut vc = slot.v_cache;
            let mut pc = slot.pos_cache;
            let mut gl = self.scratch.gate_logits;
            let mut ao = self.scratch.attn_out;
            let mut nh = self.cfg.n_head as u32;
            let mut nkv = self.cfg.n_head_kv as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut dr = self.cfg.d_rel as u32;
            let mut re = (if layer.is_swa {
                self.cfg.sliding_window
            } else {
                self.cfg.rel_extent
            }) as u32;
            let mut cl = cache_len as u32;
            let mut pos_u = pos as u32;
            let mut wl = if layer.is_swa {
                self.cfg.sliding_window as u32
            } else {
                u32::MAX
            };
            let mut qks = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
            let mut p: [*mut c_void; 18] = [
                (&raw mut qb).cast(),
                (&raw mut rb).cast(),
                (&raw mut sk).cast(),
                (&raw mut rlb).cast(),
                (&raw mut kc).cast(),
                (&raw mut vc).cast(),
                (&raw mut pc).cast(),
                (&raw mut gl).cast(),
                (&raw mut ao).cast(),
                (&raw mut nh).cast(),
                (&raw mut nkv).cast(),
                (&raw mut hd).cast(),
                (&raw mut dr).cast(),
                (&raw mut re).cast(),
                (&raw mut cl).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut wl).cast(),
                (&raw mut qks).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.gqa_rel_sink_gate,
                    [nh, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // Block attention residual checkpoint + fused W_o post-conv/residual.
        let is_block_start = ip % self.cfg.attn_res_block_size == 0;
        if is_block_start {
            self.enqueue_rmsnorm(
                self.scratch.inp_sa,
                0,
                self.scratch.blocks_norm,
                *n_blocks * n_embd,
                1e-6_f32,
            )?;
            *n_blocks += 1;
        }
        {
            let mut ao = self.scratch.attn_out;
            let mut wo = layer.wo;
            let mut cw = layer.attn_post_conv;
            let mut ch = slot.attn_post_hist;
            let mut res = self.scratch.inp_sa;
            let mut out = self.scratch.ffn_inp;
            let mut in_u = q_dim as u32;
            let mut out_u = n_embd as u32;
            let mut blks = q_dim.div_ceil(32) as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut ar = u32::from(!is_block_start);
            let mut p: [*mut c_void; 11] = [
                (&raw mut ao).cast(),
                (&raw mut wo).cast(),
                (&raw mut cw).cast(),
                (&raw mut ch).cast(),
                (&raw mut res).cast(),
                (&raw mut out).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut blks).cast(),
                (&raw mut nc).cast(),
                (&raw mut ar).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.wo_q8_postconv_res,
                    [out_u.div_ceil(8), 1, 1],
                    [32, 4, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // MoE FFN depth mix (+ optional loop ctrl[3]) + ffn_norm.
        if let Some(ll) = loop_layer {
            self.enqueue_mix_depth(
                self.scratch.blocks_norm,
                *n_blocks,
                self.scratch.ffn_inp,
                layer.ffn_res_query,
                1,
                self.scratch.ffn_in,
            )?;
            self.enqueue_loop_control_batch(self.scratch.ffn_in, 0, 3 * n_embd, ll, 3, 1)?;
            self.enqueue_rmsnorm(
                self.scratch.ffn_in,
                layer.ffn_norm,
                self.scratch.ffn_normed,
                0,
                eps,
            )?;
        } else {
            self.enqueue_mix_depth_rmsnorm(
                self.scratch.blocks_norm,
                *n_blocks,
                self.scratch.ffn_inp,
                layer.ffn_res_query,
                layer.ffn_norm,
                1,
                0,
                eps,
                self.scratch.ffn_normed,
            )?;
        }

        // Router GEMV + Top-K selection.
        self.enqueue_gemv_f16(
            self.scratch.ffn_normed,
            layer.ffn_gate_inp_f16,
            self.scratch.router_logits,
            n_embd,
            self.cfg.n_expert,
        )?;
        {
            let mut rl = self.scratch.router_logits;
            let mut bias = if layer.exp_probs_b != 0 {
                layer.exp_probs_b
            } else {
                self.scratch.dummy_f32
            };
            let mut ids = self.scratch.exp_ids;
            let mut wts = self.scratch.exp_weights;
            let mut ne = self.cfg.n_expert as u32;
            let mut tk = self.cfg.n_expert_used as u32;
            let mut hb = u32::from(layer.exp_probs_b != 0);
            let mut ws = self.cfg.expert_weights_scale;
            let mut p: [*mut c_void; 8] = [
                (&raw mut rl).cast(),
                (&raw mut bias).cast(),
                (&raw mut ids).cast(),
                (&raw mut wts).cast(),
                (&raw mut ne).cast(),
                (&raw mut tk).cast(),
                (&raw mut hb).cast(),
                (&raw mut ws).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.router_select_topk,
                    [1, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // Fused Gate+Up + SITU activation.
        {
            let (gu_fn, gu_blks) = match layer.ffn_gate_up_kind {
                CudaInk2MoeQuantKind::Nvfp4 | CudaInk2MoeQuantKind::Q80 => {
                    (self.funcs.moe_gate_up_nvfp4, n_embd.div_ceil(64) as u32)
                }
                CudaInk2MoeQuantKind::Q5K => {
                    (self.funcs.moe_gate_up_q5_k, n_embd.div_ceil(256) as u32)
                }
            };
            let mut x = self.scratch.ffn_normed;
            let mut sl = layer.ffn_gate_up;
            let mut sc = layer.ffn_gate_up_scales;
            let mut ids = self.scratch.exp_ids;
            let mut ho = self.scratch.moe_hidden;
            let mut in_u = n_embd as u32;
            let mut nff = self.cfg.n_ff_exp as u32;
            let mut blks = gu_blks;
            let mut tk = self.cfg.n_expert_used as u32;
            let mut sb = self.cfg.situ_beta;
            let mut slb = self.cfg.situ_linear_beta;
            let mut p: [*mut c_void; 11] = [
                (&raw mut x).cast(),
                (&raw mut sl).cast(),
                (&raw mut sc).cast(),
                (&raw mut ids).cast(),
                (&raw mut ho).cast(),
                (&raw mut in_u).cast(),
                (&raw mut nff).cast(),
                (&raw mut blks).cast(),
                (&raw mut tk).cast(),
                (&raw mut sb).cast(),
                (&raw mut slb).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    gu_fn,
                    [nff.div_ceil(2), tk, 1],
                    [32, 2, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        // Fused MoE Down + post-FFN short-conv + residual -> scratch.cur.
        {
            let (dn_fn, dn_blks) = match layer.ffn_down_kind {
                CudaInk2MoeQuantKind::Nvfp4 | CudaInk2MoeQuantKind::Q5K => (
                    self.funcs.moe_down_post_nvfp4,
                    self.cfg.n_ff_exp.div_ceil(64) as u32,
                ),
                CudaInk2MoeQuantKind::Q80 => (
                    self.funcs.moe_down_post_q8_0,
                    self.cfg.n_ff_exp.div_ceil(32) as u32,
                ),
            };
            let mut mh = self.scratch.moe_hidden;
            let mut sl = layer.ffn_down;
            let mut sc = layer.ffn_down_scales;
            let mut ids = self.scratch.exp_ids;
            let mut wts = self.scratch.exp_weights;
            let mut cw = layer.ffn_post_conv;
            let mut ch = slot.ffn_post_hist;
            let mut res = self.scratch.ffn_inp;
            let mut out = self.scratch.cur;
            let mut in_u = self.cfg.n_ff_exp as u32;
            let mut out_u = n_embd as u32;
            let mut blks = dn_blks;
            let mut tk = self.cfg.n_expert_used as u32;
            let mut nc = self.cfg.shortconv_l_cache as u32;
            let mut p: [*mut c_void; 14] = [
                (&raw mut mh).cast(),
                (&raw mut sl).cast(),
                (&raw mut sc).cast(),
                (&raw mut ids).cast(),
                (&raw mut wts).cast(),
                (&raw mut cw).cast(),
                (&raw mut ch).cast(),
                (&raw mut res).cast(),
                (&raw mut out).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut blks).cast(),
                (&raw mut tk).cast(),
                (&raw mut nc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    dn_fn,
                    [out_u.div_ceil(2), 1, 1],
                    [32, 2, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_inkling2_source_is_header_free_and_declares_all_twenty_kernels() {
        assert!(!CUDA_INKLING2_RESIDENT_SOURCE.contains("#include"));
        for sym in [
            "tv_ink2_embd_q8_0_norm",
            "tv_ink2_copy_f32",
            "tv_ink2_rmsnorm",
            "tv_ink2_mix_depth",
            "tv_ink2_mix_depth_rmsnorm",
            "tv_ink2_rmsnorm_pair_batch",
            "tv_ink2_loop_ctrl_apply_f16",
            "tv_ink2_gemv_q8_0",
            "tv_ink2_wo_q8_postconv_res",
            "tv_ink2_gemv_f16",
            "tv_ink2_shortconv_k_clip_store",
            "tv_ink2_shortconv_v_norm_store",
            "tv_ink2_q_r_clip_tau",
            "tv_ink2_gqa_rel_sink_gate",
            "tv_ink2_router_select_topk",
            "tv_ink2_moe_gate_up_situ_nvfp4",
            "tv_ink2_moe_gate_up_situ_q5_k",
            "tv_ink2_moe_down_postconv_res_nvfp4",
            "tv_ink2_moe_down_postconv_res_q8_0",
            "tv_ink2_lmhead_q8_0_softcap_argmax1",
            "tv_ink2_argmax_stage2",
            "tv_ink2_lmhead_q8_0_softcap_logits",
        ] {
            assert!(
                CUDA_INKLING2_RESIDENT_SOURCE.contains(sym),
                "missing Inkling2 CUDA kernel {sym}"
            );
        }
    }
}
