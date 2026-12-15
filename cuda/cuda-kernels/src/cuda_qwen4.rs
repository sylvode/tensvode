//! Full GPU-resident single-stream NVIDIA CUDA executor for Qwen4 hybrid MoE models
//! (`Swift-Qwen4-35B-A3B` / `qwen4exp`: 40 layers, Hyper-Connections, Layer-1 PLE,
//! Gated DeltaNet, Partial-RoPE Full GQA with FP16 KV cache, 128-expert Top-8 MoE,
//! Shared Expert, and 2-Stage GPU Argmax).

#![allow(unsafe_code)]

use core::ffi::c_void;
use std::sync::Arc;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_cuda_device::{DynamicCudaDriver, SmVersion, compile_cuda_source_to_ptx};

use crate::cuda_qwen4_src::CUDA_QWEN4_RESIDENT_SOURCE;

/// GGML block layout for Qwen4 CUDA resident tensors (adds Q2_K / Q3_K to base K-Quants).
#[must_use]
pub const fn qwen4_cuda_block_layout(ggml_type: u32) -> Option<(usize, usize)> {
    match ggml_type {
        0 => Some((1, 4)),      // F32
        1 | 30 => Some((1, 2)), // F16 / BF16
        8 => Some((32, 34)),    // Q8_0
        10 => Some((256, 84)),  // Q2_K
        11 => Some((256, 110)), // Q3_K
        12 => Some((256, 144)), // Q4_K
        13 => Some((256, 176)), // Q5_K
        14 => Some((256, 210)), // Q6_K
        23 => Some((256, 136)), // IQ4_XS
        _ => None,
    }
}

/// Raw quantized matrix upload descriptor for `CudaResidentQwen4Session`.
#[derive(Clone, Debug)]
pub struct CudaQwen4MatrixUpload {
    pub ggml_type: u32,
    pub rows: usize,
    pub cols: usize,
    pub raw_bytes: Vec<u8>,
}

/// Raw quantized 3D expert slab upload descriptor for `CudaResidentQwen4Session`.
#[derive(Clone, Debug)]
pub struct CudaQwen4ExpertSlabUpload {
    pub ggml_type: u32,
    pub num_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub raw_bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4HcUpload {
    pub norm: Vec<f32>,
    pub down_inject: CudaQwen4MatrixUpload,
    pub up: CudaQwen4MatrixUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4PleUpload {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>,
    pub in_dim: usize,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4DeltaNetUpload {
    pub qkv_gate: CudaQwen4MatrixUpload,
    pub beta_alpha: CudaQwen4MatrixUpload,
    pub conv1d: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    pub ssm_out: CudaQwen4MatrixUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4FullAttnUpload {
    pub wq: CudaQwen4MatrixUpload,
    pub wk: CudaQwen4MatrixUpload,
    pub wv: CudaQwen4MatrixUpload,
    pub wo: CudaQwen4MatrixUpload,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum CudaQwen4AttnUpload {
    DeltaNet(CudaQwen4DeltaNetUpload),
    FullAttn(CudaQwen4FullAttnUpload),
}

#[derive(Clone, Debug)]
pub struct CudaQwen4MoeUpload {
    pub router_w: Vec<f32>,
    pub shexp_gate_inp: Vec<f32>,
    pub gate_exps: CudaQwen4ExpertSlabUpload,
    pub up_exps: CudaQwen4ExpertSlabUpload,
    pub down_exps: CudaQwen4ExpertSlabUpload,
    pub shexp_gate: CudaQwen4MatrixUpload,
    pub shexp_up: CudaQwen4MatrixUpload,
    pub shexp_down: CudaQwen4MatrixUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4LayerUpload {
    pub hc_attn: CudaQwen4HcUpload,
    pub ple: Option<CudaQwen4PleUpload>,
    pub attn: CudaQwen4AttnUpload,
    pub hc_ffn: CudaQwen4HcUpload,
    pub moe: CudaQwen4MoeUpload,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_dim: usize,
    pub full_attn_heads: usize,
    pub full_attn_kv_heads: usize,
    pub full_attn_head_dim: usize,
    pub deltanet_num_k_heads: usize,
    pub deltanet_num_v_heads: usize,
    pub deltanet_k_dim: usize,
    pub deltanet_v_dim: usize,
    pub deltanet_conv_kernel: usize,
    pub num_experts: usize,
    pub expert_top_k: usize,
    pub expert_ffn_dim: usize,
    pub shared_ffn_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_conv_dilation: usize,
    pub ple_in_dim: usize,
}

#[derive(Clone, Debug)]
pub struct CudaQwen4ModelUpload {
    pub config: CudaQwen4Config,
    pub layers: Vec<CudaQwen4LayerUpload>,
    pub output_hc: CudaQwen4HcUpload,
    pub output_weight: CudaQwen4MatrixUpload,
}

#[derive(Clone, Debug)]
enum CudaQwen4AttnSnapshot {
    DeltaNet {
        conv_hist: Vec<u8>,
        state: Vec<u8>,
    },
    FullAttn {
        k_prefix: Vec<u8>,
        v_prefix: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
struct CudaQwen4LayerSnapshot {
    ple_conv_hist: Option<Vec<u8>>,
    attn: CudaQwen4AttnSnapshot,
}

/// Host-side bit-exact prefix snapshot of a `CudaResidentQwen4Session` holding all per-layer
/// FullAttn FP16 K/V prefix slices (`[0..prefix_len]`), DeltaNet recurrent states & Conv1d
/// histories, PLE dilated Conv1d histories, `conv_step`, and tenant `domain_id` isolation tag.
pub struct CudaQwen4PrefixSnapshot {
    pub prefix_len: usize,
    pub conv_step: u32,
    pub domain_id: u64,
    layers: Vec<CudaQwen4LayerSnapshot>,
    zeroized: bool,
}

impl core::fmt::Debug for CudaQwen4PrefixSnapshot {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaQwen4PrefixSnapshot")
            .field("prefix_len", &self.prefix_len)
            .field("conv_step", &self.conv_step)
            .field("domain_id", &self.domain_id)
            .field("layer_count", &self.layers.len())
            .field("approx_bytes", &self.approx_bytes())
            .field("zeroized", &self.zeroized)
            .finish()
    }
}

impl CudaQwen4PrefixSnapshot {
    /// Explicitly zeroes all snapshot buffers in place so evicted or dropped snapshots leave
    /// zero residual tenant activations in host memory.
    pub fn zeroize_now(&mut self) {
        if self.zeroized {
            return;
        }
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple_conv_hist {
                ple.fill(0);
            }
            match &mut layer.attn {
                CudaQwen4AttnSnapshot::DeltaNet { conv_hist, state } => {
                    conv_hist.fill(0);
                    state.fill(0);
                }
                CudaQwen4AttnSnapshot::FullAttn { k_prefix, v_prefix } => {
                    k_prefix.fill(0);
                    v_prefix.fill(0);
                }
            }
        }
        self.zeroized = true;
    }

    /// Returns total snapshot payload bytes across all layers.
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        self.layers.iter().fold(0_usize, |acc, l| {
            let ple_b = l.ple_conv_hist.as_ref().map_or(0, Vec::len);
            let attn_b = match &l.attn {
                CudaQwen4AttnSnapshot::DeltaNet { conv_hist, state } => {
                    conv_hist.len().saturating_add(state.len())
                }
                CudaQwen4AttnSnapshot::FullAttn { k_prefix, v_prefix } => {
                    k_prefix.len().saturating_add(v_prefix.len())
                }
            };
            acc.saturating_add(ple_b).saturating_add(attn_b)
        })
    }

    /// Returns the number of captured decoder layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Validates that this snapshot is non-zeroized and belongs strictly to `expected_domain_id`.
    pub fn validate_domain_and_active(&self, expected_domain_id: u64) -> CoreResult<()> {
        if self.domain_id != expected_domain_id {
            return Err(CoreError::ArtifactVerify(
                "cross-domain Qwen4 CUDA prefix snapshot restore denied",
            ));
        }
        if self.zeroized {
            return Err(CoreError::InvalidLayout(
                "cannot restore zeroized Qwen4 CUDA prefix snapshot",
            ));
        }
        Ok(())
    }
}

impl Drop for CudaQwen4PrefixSnapshot {
    fn drop(&mut self) {
        self.zeroize_now();
    }
}

fn f32_slice_to_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[derive(Clone, Copy)]
struct DevQ4Mat {
    d_ptr: u64,
    ggml_type: u32,
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    row_bytes: u32,
}

struct DevQ4Hc {
    norm: u64,
    down_inject: DevQ4Mat,
    up: DevQ4Mat,
}

struct DevQ4Ple {
    key: DevQ4Mat,
    value: DevQ4Mat,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv1d: u64,
    conv_hist: u64,
    conv_hist_bytes: usize,
}

struct DevQ4DeltaNet {
    qkv_gate: DevQ4Mat,
    beta_alpha: DevQ4Mat,
    conv1d: u64,
    ssm_a: u64,
    dt_bias: u64,
    ssm_norm: u64,
    ssm_out: DevQ4Mat,
    conv_hist: u64,
    conv_hist_bytes: usize,
    state: u64,
    state_bytes: usize,
}

struct DevQ4FullAttn {
    wq: DevQ4Mat,
    wk: DevQ4Mat,
    wv: DevQ4Mat,
    wo: DevQ4Mat,
    q_norm: u64,
    k_norm: u64,
    k_cache: u64,
    v_cache: u64,
    kv_cache_bytes: usize,
    fused_q_gate: bool,
}

enum DevQ4Attn {
    DeltaNet(DevQ4DeltaNet),
    FullAttn(DevQ4FullAttn),
}

struct DevQ4Moe {
    router_w: DevQ4Mat,
    shexp_gate_inp: u64,
    gate_exps: DevQ4Mat,
    up_exps: DevQ4Mat,
    down_exps: DevQ4Mat,
    shexp_gate: DevQ4Mat,
    shexp_up: DevQ4Mat,
    shexp_down: DevQ4Mat,
}

struct DevQ4Layer {
    hc_attn: DevQ4Hc,
    ple: Option<DevQ4Ple>,
    attn: DevQ4Attn,
    hc_ffn: DevQ4Hc,
    moe: DevQ4Moe,
}

struct Q4CudaFuncs {
    gemv: usize,
    moe_gate_up_swiglu: usize,
    moe_down_sum_hc: usize,
    broadcast_hc: usize,
    hc_grouped_rmsnorm: usize,
    hc_scale_silu: usize,
    hc_mix_reduce: usize,
    hc_combine_add: usize,
    ple_gate_and_norm: usize,
    ple_dilated_conv_add: usize,
    deltanet_conv1d_silu: usize,
    deltanet_fused_step: usize,
    gqa_qknorm_rope_kv_store: usize,
    gqa_decode_attn_gated: usize,
    moe_router_softmax_topk: usize,
    swiglu_mul: usize,
    argmax_stage1: usize,
    argmax_stage2: usize,
}

struct Q4CudaScratch {
    token_embd: u64,
    ple_emb: u64,
    res_hc: u64,
    hc_xn: u64,
    hc_lo_inject: u64,
    hc_lo_silu: u64,
    hc_inject: u64,
    hc_gate: u64,
    cur: u64,
    block_out: u64,
    ple_key_out: u64,
    ple_val_out: u64,
    ple_gated: u64,
    ple_normed: u64,
    dn_qkv_z: u64,
    dn_qkv_conv: u64,
    dn_ba: u64,
    dn_out: u64,
    gqa_q_full: u64,
    gqa_k_cur: u64,
    gqa_v_cur: u64,
    gqa_q_rot: u64,
    gqa_q_gate: u64,
    gqa_ctx: u64,
    moe_router_logits: u64,
    moe_top_ids: u64,
    moe_top_weights: u64,
    moe_hidden: u64,
    shexp_gate_out: u64,
    shexp_up_out: u64,
    shexp_hidden: u64,
    shexp_out: u64,
    logits: u64,
    argmax_s1_vals: u64,
    argmax_s1_idxs: u64,
    argmax_out: u64,
}

/// Full GPU-resident single-stream CUDA session for `Swift-Qwen4-35B-A3B` (40 layers,
/// Gated DeltaNet + Partial-RoPE GQA + 128-expert Top-8 MoE, ZERO intermediate PCIe syncs).
pub struct CudaResidentQwen4Session {
    driver: Arc<DynamicCudaDriver>,
    primary_ctx: usize,
    stream: usize,
    module: usize,
    cfg: CudaQwen4Config,
    funcs: Q4CudaFuncs,
    compiler_used: String,
    vram_bytes: usize,
    allocations: Vec<u64>,
    layers: Vec<DevQ4Layer>,
    output_hc: DevQ4Hc,
    output_weight: DevQ4Mat,
    scratch: Q4CudaScratch,
    conv_step: usize,
}

unsafe impl Send for CudaResidentQwen4Session {}

impl Drop for CudaResidentQwen4Session {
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

impl CudaResidentQwen4Session {
    pub fn new(
        driver: Arc<DynamicCudaDriver>,
        primary_ctx: usize,
        sm: SmVersion,
        upload: CudaQwen4ModelUpload,
    ) -> CoreResult<Self> {
        driver.set_current_context(primary_ctx)?;
        let cfg = upload.config;
        let compiled = compile_cuda_source_to_ptx(
            CUDA_QWEN4_RESIDENT_SOURCE,
            "tv_cuda_qwen4_resident_v1",
            sm,
        )?;
        let module = driver.load_module(&compiled.ptx_nul)?;
        let funcs = Q4CudaFuncs {
            gemv: driver.get_function(module, b"tv_q4c_gemv\0")?,
            moe_gate_up_swiglu: driver.get_function(module, b"tv_q4c_moe_gate_up_swiglu\0")?,
            moe_down_sum_hc: driver.get_function(module, b"tv_q4c_moe_down_sum_hc\0")?,
            broadcast_hc: driver.get_function(module, b"tv_q4c_broadcast_hc\0")?,
            hc_grouped_rmsnorm: driver.get_function(module, b"tv_q4c_hc_grouped_rmsnorm\0")?,
            hc_scale_silu: driver.get_function(module, b"tv_q4c_hc_scale_silu\0")?,
            hc_mix_reduce: driver.get_function(module, b"tv_q4c_hc_mix_reduce\0")?,
            hc_combine_add: driver.get_function(module, b"tv_q4c_hc_combine_add\0")?,
            ple_gate_and_norm: driver.get_function(module, b"tv_q4c_ple_gate_and_norm\0")?,
            ple_dilated_conv_add: driver.get_function(module, b"tv_q4c_ple_dilated_conv_add\0")?,
            deltanet_conv1d_silu: driver.get_function(module, b"tv_q4c_deltanet_conv1d_silu\0")?,
            deltanet_fused_step: driver.get_function(module, b"tv_q4c_deltanet_fused_step\0")?,
            gqa_qknorm_rope_kv_store: driver
                .get_function(module, b"tv_q4c_gqa_qknorm_rope_kv_store\0")?,
            gqa_decode_attn_gated: driver
                .get_function(module, b"tv_q4c_gqa_decode_attn_gated\0")?,
            moe_router_softmax_topk: driver
                .get_function(module, b"tv_q4c_moe_router_softmax_topk\0")?,
            swiglu_mul: driver.get_function(module, b"tv_q4c_swiglu_mul\0")?,
            argmax_stage1: driver.get_function(module, b"tv_q4c_argmax_stage1\0")?,
            argmax_stage2: driver.get_function(module, b"tv_q4c_argmax_stage2\0")?,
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
            up_u8(allocs, total, &f32_slice_to_le(data))
        };
        let up_f32_mat = |allocs: &mut Vec<u64>,
                          total: &mut usize,
                          data: &[f32],
                          rows: usize,
                          cols: usize|
         -> CoreResult<DevQ4Mat> {
            let d_ptr = up_f32(allocs, total, data)?;
            Ok(DevQ4Mat {
                d_ptr,
                ggml_type: 0,
                rows: rows as u32,
                cols: cols as u32,
                blocks_per_row: cols as u32,
                row_bytes: (cols * 4) as u32,
            })
        };
        let up_mat = |allocs: &mut Vec<u64>,
                      total: &mut usize,
                      m: CudaQwen4MatrixUpload|
         -> CoreResult<DevQ4Mat> {
            let (be, bb) = qwen4_cuda_block_layout(m.ggml_type).ok_or(CoreError::Unsupported(
                "unsupported Qwen4 CUDA matrix quant type",
            ))?;
            if m.cols == 0 || m.cols % be != 0 {
                return Err(CoreError::InvalidLayout(
                    "Qwen4 CUDA matrix cols misaligned",
                ));
            }
            let bpr = m.cols / be;
            let rb = bpr * bb;
            let d_ptr = up_u8(allocs, total, &m.raw_bytes)?;
            drop(m.raw_bytes);
            Ok(DevQ4Mat {
                d_ptr,
                ggml_type: m.ggml_type,
                rows: m.rows as u32,
                cols: m.cols as u32,
                blocks_per_row: bpr as u32,
                row_bytes: rb as u32,
            })
        };
        let up_slab = |allocs: &mut Vec<u64>,
                       total: &mut usize,
                       s: CudaQwen4ExpertSlabUpload|
         -> CoreResult<DevQ4Mat> {
            let (be, bb) = qwen4_cuda_block_layout(s.ggml_type).ok_or(CoreError::Unsupported(
                "unsupported Qwen4 CUDA slab quant type",
            ))?;
            if s.cols == 0 || s.cols % be != 0 {
                return Err(CoreError::InvalidLayout("Qwen4 CUDA slab cols misaligned"));
            }
            let bpr = s.cols / be;
            let rb = bpr * bb;
            let d_ptr = up_u8(allocs, total, &s.raw_bytes)?;
            drop(s.raw_bytes);
            Ok(DevQ4Mat {
                d_ptr,
                ggml_type: s.ggml_type,
                rows: s.rows as u32,
                cols: s.cols as u32,
                blocks_per_row: bpr as u32,
                row_bytes: rb as u32,
            })
        };
        let up_hc = |allocs: &mut Vec<u64>,
                     total: &mut usize,
                     hc: CudaQwen4HcUpload|
         -> CoreResult<DevQ4Hc> {
            Ok(DevQ4Hc {
                norm: up_f32(allocs, total, &hc.norm)?,
                down_inject: up_mat(allocs, total, hc.down_inject)?,
                up: up_mat(allocs, total, hc.up)?,
            })
        };

        let hc_dim = cfg.hc_count * cfg.hidden_size;
        let k_total = cfg.deltanet_num_k_heads * cfg.deltanet_k_dim;
        let v_total = cfg.deltanet_num_v_heads * cfg.deltanet_v_dim;
        let conv_ch = 2 * k_total + v_total;
        let q_total = cfg.full_attn_heads * cfg.full_attn_head_dim;
        let kv_total = cfg.full_attn_kv_heads * cfg.full_attn_head_dim;

        let mut layers = Vec::with_capacity(upload.layers.len());
        for layer in upload.layers {
            let hc_attn = up_hc(&mut allocations, &mut vram_bytes, layer.hc_attn)?;
            let ple = match layer.ple {
                Some(p) => {
                    let hist_steps =
                        cfg.ple_conv_kernel.saturating_sub(1) * cfg.ple_conv_dilation.max(1);
                    let conv_hist_bytes = hist_steps * hc_dim * 4;
                    Some(DevQ4Ple {
                        key: up_f32_mat(
                            &mut allocations,
                            &mut vram_bytes,
                            &p.key,
                            hc_dim,
                            p.in_dim,
                        )?,
                        value: up_f32_mat(
                            &mut allocations,
                            &mut vram_bytes,
                            &p.value,
                            cfg.hidden_size,
                            p.in_dim,
                        )?,
                        norm_key: up_f32(&mut allocations, &mut vram_bytes, &p.norm_key)?,
                        norm_query: up_f32(&mut allocations, &mut vram_bytes, &p.norm_query)?,
                        norm_conv: up_f32(&mut allocations, &mut vram_bytes, &p.norm_conv)?,
                        conv1d: up_f32(&mut allocations, &mut vram_bytes, &p.conv1d)?,
                        conv_hist: alloc_zero(&mut allocations, &mut vram_bytes, conv_hist_bytes)?,
                        conv_hist_bytes,
                    })
                }
                None => None,
            };
            let attn = match layer.attn {
                CudaQwen4AttnUpload::DeltaNet(dn) => {
                    let hist_steps = cfg.deltanet_conv_kernel.saturating_sub(1);
                    let conv_hist_bytes = hist_steps * conv_ch * 4;
                    let state_bytes =
                        cfg.deltanet_num_v_heads * cfg.deltanet_k_dim * cfg.deltanet_v_dim * 4;
                    DevQ4Attn::DeltaNet(DevQ4DeltaNet {
                        qkv_gate: up_mat(&mut allocations, &mut vram_bytes, dn.qkv_gate)?,
                        beta_alpha: up_mat(&mut allocations, &mut vram_bytes, dn.beta_alpha)?,
                        conv1d: up_f32(&mut allocations, &mut vram_bytes, &dn.conv1d)?,
                        ssm_a: up_f32(&mut allocations, &mut vram_bytes, &dn.ssm_a)?,
                        dt_bias: up_f32(&mut allocations, &mut vram_bytes, &dn.dt_bias)?,
                        ssm_norm: up_f32(&mut allocations, &mut vram_bytes, &dn.ssm_norm)?,
                        ssm_out: up_mat(&mut allocations, &mut vram_bytes, dn.ssm_out)?,
                        conv_hist: alloc_zero(&mut allocations, &mut vram_bytes, conv_hist_bytes)?,
                        conv_hist_bytes,
                        state: alloc_zero(&mut allocations, &mut vram_bytes, state_bytes)?,
                        state_bytes,
                    })
                }
                CudaQwen4AttnUpload::FullAttn(fa) => {
                    let fused_q_gate = fa.wq.rows == 2 * q_total;
                    let kv_cache_bytes =
                        cfg.full_attn_kv_heads * cfg.max_seq_len * cfg.full_attn_head_dim * 2;
                    DevQ4Attn::FullAttn(DevQ4FullAttn {
                        wq: up_mat(&mut allocations, &mut vram_bytes, fa.wq)?,
                        wk: up_mat(&mut allocations, &mut vram_bytes, fa.wk)?,
                        wv: up_mat(&mut allocations, &mut vram_bytes, fa.wv)?,
                        wo: up_mat(&mut allocations, &mut vram_bytes, fa.wo)?,
                        q_norm: up_f32(&mut allocations, &mut vram_bytes, &fa.q_norm)?,
                        k_norm: up_f32(&mut allocations, &mut vram_bytes, &fa.k_norm)?,
                        k_cache: alloc_zero(&mut allocations, &mut vram_bytes, kv_cache_bytes)?,
                        v_cache: alloc_zero(&mut allocations, &mut vram_bytes, kv_cache_bytes)?,
                        kv_cache_bytes,
                        fused_q_gate,
                    })
                }
            };
            let hc_ffn = up_hc(&mut allocations, &mut vram_bytes, layer.hc_ffn)?;
            let moe = DevQ4Moe {
                router_w: up_f32_mat(
                    &mut allocations,
                    &mut vram_bytes,
                    &layer.moe.router_w,
                    cfg.num_experts,
                    cfg.hidden_size,
                )?,
                shexp_gate_inp: up_f32(
                    &mut allocations,
                    &mut vram_bytes,
                    &layer.moe.shexp_gate_inp,
                )?,
                gate_exps: up_slab(&mut allocations, &mut vram_bytes, layer.moe.gate_exps)?,
                up_exps: up_slab(&mut allocations, &mut vram_bytes, layer.moe.up_exps)?,
                down_exps: up_slab(&mut allocations, &mut vram_bytes, layer.moe.down_exps)?,
                shexp_gate: up_mat(&mut allocations, &mut vram_bytes, layer.moe.shexp_gate)?,
                shexp_up: up_mat(&mut allocations, &mut vram_bytes, layer.moe.shexp_up)?,
                shexp_down: up_mat(&mut allocations, &mut vram_bytes, layer.moe.shexp_down)?,
            };
            layers.push(DevQ4Layer {
                hc_attn,
                ple,
                attn,
                hc_ffn,
                moe,
            });
            driver.synchronize_stream(stream)?;
        }

        let output_hc = up_hc(&mut allocations, &mut vram_bytes, upload.output_hc)?;
        let output_weight = up_mat(&mut allocations, &mut vram_bytes, upload.output_weight)?;

        let scratch = Q4CudaScratch {
            token_embd: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hidden_size * 4)?,
            ple_emb: alloc_zero(&mut allocations, &mut vram_bytes, cfg.ple_in_dim.max(1) * 4)?,
            res_hc: alloc_zero(&mut allocations, &mut vram_bytes, hc_dim * 4)?,
            hc_xn: alloc_zero(&mut allocations, &mut vram_bytes, hc_dim * 4)?,
            hc_lo_inject: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                (cfg.hc_low_rank + cfg.hc_count) * 4,
            )?,
            hc_lo_silu: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hc_low_rank * 4)?,
            hc_inject: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hc_count * 4)?,
            hc_gate: alloc_zero(&mut allocations, &mut vram_bytes, hc_dim * 4)?,
            cur: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hidden_size * 4)?,
            block_out: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hidden_size * 4)?,
            ple_key_out: alloc_zero(&mut allocations, &mut vram_bytes, hc_dim * 4)?,
            ple_val_out: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hidden_size * 4)?,
            ple_gated: alloc_zero(&mut allocations, &mut vram_bytes, hc_dim * 4)?,
            ple_normed: alloc_zero(&mut allocations, &mut vram_bytes, hc_dim * 4)?,
            dn_qkv_z: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                (conv_ch + v_total).max(1) * 4,
            )?,
            dn_qkv_conv: alloc_zero(&mut allocations, &mut vram_bytes, conv_ch.max(1) * 4)?,
            dn_ba: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                (2 * cfg.deltanet_num_v_heads).max(1) * 4,
            )?,
            dn_out: alloc_zero(&mut allocations, &mut vram_bytes, v_total.max(1) * 4)?,
            gqa_q_full: alloc_zero(&mut allocations, &mut vram_bytes, (2 * q_total).max(1) * 4)?,
            gqa_k_cur: alloc_zero(&mut allocations, &mut vram_bytes, kv_total.max(1) * 4)?,
            gqa_v_cur: alloc_zero(&mut allocations, &mut vram_bytes, kv_total.max(1) * 4)?,
            gqa_q_rot: alloc_zero(&mut allocations, &mut vram_bytes, q_total.max(1) * 4)?,
            gqa_q_gate: alloc_zero(&mut allocations, &mut vram_bytes, q_total.max(1) * 4)?,
            gqa_ctx: alloc_zero(&mut allocations, &mut vram_bytes, q_total.max(1) * 4)?,
            moe_router_logits: alloc_zero(&mut allocations, &mut vram_bytes, cfg.num_experts * 4)?,
            moe_top_ids: alloc_zero(&mut allocations, &mut vram_bytes, cfg.expert_top_k * 4)?,
            moe_top_weights: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                (cfg.expert_top_k + 1) * 4,
            )?,
            moe_hidden: alloc_zero(
                &mut allocations,
                &mut vram_bytes,
                cfg.expert_top_k * cfg.expert_ffn_dim * 4,
            )?,
            shexp_gate_out: alloc_zero(&mut allocations, &mut vram_bytes, cfg.shared_ffn_dim * 4)?,
            shexp_up_out: alloc_zero(&mut allocations, &mut vram_bytes, cfg.shared_ffn_dim * 4)?,
            shexp_hidden: alloc_zero(&mut allocations, &mut vram_bytes, cfg.shared_ffn_dim * 4)?,
            shexp_out: alloc_zero(&mut allocations, &mut vram_bytes, cfg.hidden_size * 4)?,
            logits: alloc_zero(&mut allocations, &mut vram_bytes, cfg.vocab_size * 4)?,
            argmax_s1_vals: alloc_zero(&mut allocations, &mut vram_bytes, 256 * 4)?,
            argmax_s1_idxs: alloc_zero(&mut allocations, &mut vram_bytes, 256 * 4)?,
            argmax_out: alloc_zero(&mut allocations, &mut vram_bytes, 16)?,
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
            layers,
            output_hc,
            output_weight,
            scratch,
            conv_step: 0,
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
    pub const fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }

    pub fn reset_state(&mut self) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        for layer in &self.layers {
            if let Some(p) = &layer.ple {
                if p.conv_hist_bytes > 0 {
                    self.driver
                        .memset_d8_async(p.conv_hist, 0, p.conv_hist_bytes, self.stream)?;
                }
            }
            match &layer.attn {
                DevQ4Attn::DeltaNet(dn) => {
                    if dn.conv_hist_bytes > 0 {
                        self.driver.memset_d8_async(
                            dn.conv_hist,
                            0,
                            dn.conv_hist_bytes,
                            self.stream,
                        )?;
                    }
                    if dn.state_bytes > 0 {
                        self.driver
                            .memset_d8_async(dn.state, 0, dn.state_bytes, self.stream)?;
                    }
                }
                DevQ4Attn::FullAttn(fa) => {
                    self.driver
                        .memset_d8_async(fa.k_cache, 0, fa.kv_cache_bytes, self.stream)?;
                    self.driver
                        .memset_d8_async(fa.v_cache, 0, fa.kv_cache_bytes, self.stream)?;
                }
            }
        }
        self.driver.synchronize_stream(self.stream)?;
        self.conv_step = 0;
        Ok(())
    }

    fn kv_prefix_strides(&self, prefix_len: usize) -> CoreResult<(usize, usize, usize)> {
        let head_stride = self
            .cfg
            .max_seq_len
            .checked_mul(self.cfg.full_attn_head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or(CoreError::InvalidLayout("Qwen4 CUDA KV head stride overflow"))?;
        let slice_bytes = prefix_len
            .checked_mul(self.cfg.full_attn_head_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or(CoreError::InvalidLayout("Qwen4 CUDA KV prefix slice overflow"))?;
        let total_bytes = self
            .cfg
            .full_attn_kv_heads
            .checked_mul(slice_bytes)
            .ok_or(CoreError::InvalidLayout("Qwen4 CUDA KV snapshot size overflow"))?;
        Ok((head_stride, slice_bytes, total_bytes))
    }

    /// Captures a bit-exact host snapshot of the active `[0..prefix_len]` FullAttn FP16 K/V
    /// slices, all DeltaNet recurrent states & Conv1d histories, all PLE Conv1d histories, and
    /// `conv_step`, tagged with `domain_id` for strict multi-tenant isolation.
    pub fn capture_prefix_snapshot(
        &self,
        prefix_len: usize,
        domain_id: u64,
    ) -> CoreResult<CudaQwen4PrefixSnapshot> {
        if prefix_len == 0 || prefix_len > self.cfg.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "Qwen4 CUDA snapshot prefix_len out of range",
            ));
        }
        let conv_step = u32::try_from(self.conv_step)
            .map_err(|_| CoreError::InvalidLayout("Qwen4 CUDA conv_step exceeds u32"))?;
        let (head_stride, slice_bytes, total_kv_bytes) = self.kv_prefix_strides(prefix_len)?;
        self.driver.set_current_context(self.primary_ctx)?;
        let mut snap_layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let ple_conv_hist = match &layer.ple {
                Some(p) => {
                    let mut buf = vec![0_u8; p.conv_hist_bytes];
                    self.driver
                        .memcpy_dtoh_async(&mut buf, p.conv_hist, self.stream)?;
                    Some(buf)
                }
                None => None,
            };
            let attn = match &layer.attn {
                DevQ4Attn::DeltaNet(dn) => {
                    let (mut conv_hist, mut state) =
                        (vec![0_u8; dn.conv_hist_bytes], vec![0_u8; dn.state_bytes]);
                    self.driver
                        .memcpy_dtoh_async(&mut conv_hist, dn.conv_hist, self.stream)?;
                    self.driver
                        .memcpy_dtoh_async(&mut state, dn.state, self.stream)?;
                    CudaQwen4AttnSnapshot::DeltaNet { conv_hist, state }
                }
                DevQ4Attn::FullAttn(fa) => {
                    let (mut k_prefix, mut v_prefix) =
                        (vec![0_u8; total_kv_bytes], vec![0_u8; total_kv_bytes]);
                    if slice_bytes > 0 {
                        for kvh in 0..self.cfg.full_attn_kv_heads {
                            let (dev_off, host_off) =
                                ((kvh * head_stride) as u64, kvh * slice_bytes);
                            self.driver.memcpy_dtoh_async(
                                &mut k_prefix[host_off..host_off + slice_bytes],
                                fa.k_cache + dev_off,
                                self.stream,
                            )?;
                            self.driver.memcpy_dtoh_async(
                                &mut v_prefix[host_off..host_off + slice_bytes],
                                fa.v_cache + dev_off,
                                self.stream,
                            )?;
                        }
                    }
                    CudaQwen4AttnSnapshot::FullAttn { k_prefix, v_prefix }
                }
            };
            snap_layers.push(CudaQwen4LayerSnapshot {
                ple_conv_hist,
                attn,
            });
        }
        self.driver.synchronize_stream(self.stream)?;
        Ok(CudaQwen4PrefixSnapshot {
            prefix_len,
            conv_step,
            domain_id,
            layers: snap_layers,
            zeroized: false,
        })
    }

    /// Restores a previously captured prefix snapshot into GPU VRAM after verifying `domain_id`,
    /// layer count, and exact buffer byte lengths. Resets session state cleanly before uploading
    /// all layer KV/DeltaNet/PLE buffers and restoring `conv_step`.
    pub fn restore_prefix_snapshot(
        &mut self,
        snap: &CudaQwen4PrefixSnapshot,
        domain_id: u64,
    ) -> CoreResult<()> {
        snap.validate_domain_and_active(domain_id)?;
        if snap.prefix_len == 0 || snap.prefix_len > self.cfg.max_seq_len {
            return Err(CoreError::InvalidLayout(
                "Qwen4 CUDA snapshot prefix_len exceeds session max_seq_len",
            ));
        }
        if snap.layers.len() != self.layers.len() {
            return Err(CoreError::InvalidLayout(
                "Qwen4 CUDA snapshot layer count mismatch",
            ));
        }
        let (head_stride, slice_bytes, expected_kv_bytes) =
            self.kv_prefix_strides(snap.prefix_len)?;
        for (layer, snap_l) in self.layers.iter().zip(snap.layers.iter()) {
            let ple_ok = match (&layer.ple, &snap_l.ple_conv_hist) {
                (Some(p), Some(buf)) => buf.len() == p.conv_hist_bytes,
                (None, None) => true,
                _ => false,
            };
            if !ple_ok {
                return Err(CoreError::InvalidLayout(
                    "Qwen4 CUDA snapshot PLE layout mismatch",
                ));
            }
            let attn_ok = match (&layer.attn, &snap_l.attn) {
                (
                    DevQ4Attn::DeltaNet(dn),
                    CudaQwen4AttnSnapshot::DeltaNet { conv_hist, state },
                ) => conv_hist.len() == dn.conv_hist_bytes && state.len() == dn.state_bytes,
                (
                    DevQ4Attn::FullAttn(_),
                    CudaQwen4AttnSnapshot::FullAttn { k_prefix, v_prefix },
                ) => k_prefix.len() == expected_kv_bytes && v_prefix.len() == expected_kv_bytes,
                _ => false,
            };
            if !attn_ok {
                return Err(CoreError::InvalidLayout(
                    "Qwen4 CUDA snapshot attention layout mismatch",
                ));
            }
        }

        self.reset_state()?;
        self.driver.set_current_context(self.primary_ctx)?;
        for (layer, snap_l) in self.layers.iter().zip(snap.layers.iter()) {
            if let (Some(p), Some(buf)) = (&layer.ple, &snap_l.ple_conv_hist) {
                self.driver
                    .memcpy_htod_async(p.conv_hist, buf, self.stream)?;
            }
            match (&layer.attn, &snap_l.attn) {
                (
                    DevQ4Attn::DeltaNet(dn),
                    CudaQwen4AttnSnapshot::DeltaNet { conv_hist, state },
                ) => {
                    self.driver
                        .memcpy_htod_async(dn.conv_hist, conv_hist, self.stream)?;
                    self.driver
                        .memcpy_htod_async(dn.state, state, self.stream)?;
                }
                (
                    DevQ4Attn::FullAttn(fa),
                    CudaQwen4AttnSnapshot::FullAttn { k_prefix, v_prefix },
                ) if slice_bytes > 0 => {
                    for kvh in 0..self.cfg.full_attn_kv_heads {
                        let (dev_off, host_off) = ((kvh * head_stride) as u64, kvh * slice_bytes);
                        self.driver.memcpy_htod_async(
                            fa.k_cache + dev_off,
                            &k_prefix[host_off..host_off + slice_bytes],
                            self.stream,
                        )?;
                        self.driver.memcpy_htod_async(
                            fa.v_cache + dev_off,
                            &v_prefix[host_off..host_off + slice_bytes],
                            self.stream,
                        )?;
                    }
                }
                _ => {}
            }
        }
        self.driver.synchronize_stream(self.stream)?;
        self.conv_step = snap.conv_step as usize;
        Ok(())
    }

    pub fn step_token_prefill_only(
        &mut self,
        token_embd: &[f32],
        ple_emb: Option<&[f32]>,
        pos: usize,
    ) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_step_inputs(token_embd, ple_emb)?;
        self.enqueue_decoder_layers(pos, self.conv_step, ple_emb.is_some())?;
        self.conv_step += 1;
        Ok(())
    }

    pub fn flush_stream(&self) -> CoreResult<()> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.driver.synchronize_stream(self.stream)
    }

    pub fn step_token_argmax(
        &mut self,
        token_embd: &[f32],
        ple_emb: Option<&[f32]>,
        pos: usize,
    ) -> CoreResult<u32> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_step_inputs(token_embd, ple_emb)?;
        self.enqueue_decoder_layers(pos, self.conv_step, ple_emb.is_some())?;
        self.enqueue_output_head()?;
        self.enqueue_argmax()?;
        self.conv_step += 1;
        let mut out = [0_u8; 4];
        self.driver
            .memcpy_dtoh_async(&mut out, self.scratch.argmax_out, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(u32::from_le_bytes(out))
    }

    pub fn step_token_logits(
        &mut self,
        token_embd: &[f32],
        ple_emb: Option<&[f32]>,
        pos: usize,
    ) -> CoreResult<Vec<f32>> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_step_inputs(token_embd, ple_emb)?;
        self.enqueue_decoder_layers(pos, self.conv_step, ple_emb.is_some())?;
        self.enqueue_output_head()?;
        self.conv_step += 1;
        let mut out_bytes = vec![0_u8; self.cfg.vocab_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out_bytes, self.scratch.logits, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Executes all decoder layers + `output_hc` final collapse/norm (`epilogue.post_mix_norm`,
    /// `[H]` FP32 in `self.scratch.cur`) while SKIPPING `output_weight` LM-head GEMV (`C21`, `F26`).
    pub fn step_token_post_mix_norm(
        &mut self,
        token_embd: &[f32],
        ple_emb: Option<&[f32]>,
        pos: usize,
    ) -> CoreResult<Vec<f32>> {
        self.driver.set_current_context(self.primary_ctx)?;
        self.enqueue_step_inputs(token_embd, ple_emb)?;
        self.enqueue_decoder_layers(pos, self.conv_step, ple_emb.is_some())?;
        self.enqueue_hc_mix(&self.output_hc, 0)?;
        self.conv_step += 1;
        let mut out_bytes = vec![0_u8; self.cfg.hidden_size * 4];
        self.driver
            .memcpy_dtoh_async(&mut out_bytes, self.scratch.cur, self.stream)?;
        self.driver.synchronize_stream(self.stream)?;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    fn enqueue_step_inputs(&self, token_embd: &[f32], ple_emb: Option<&[f32]>) -> CoreResult<()> {
        self.driver.memcpy_htod_async(
            self.scratch.token_embd,
            &f32_slice_to_le(token_embd),
            self.stream,
        )?;
        if let Some(p) = ple_emb {
            if !p.is_empty() {
                self.driver.memcpy_htod_async(
                    self.scratch.ple_emb,
                    &f32_slice_to_le(p),
                    self.stream,
                )?;
            }
        }
        let mut te = self.scratch.token_embd;
        let mut rh = self.scratch.res_hc;
        let mut hs = self.cfg.hidden_size as u32;
        let mut hc = self.cfg.hc_count as u32;
        let total = hs * hc;
        let mut p: [*mut c_void; 4] = [
            (&raw mut te).cast(),
            (&raw mut rh).cast(),
            (&raw mut hs).cast(),
            (&raw mut hc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.broadcast_hc,
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_gemv(&self, d_x: u64, w: DevQ4Mat, d_out: u64) -> CoreResult<()> {
        let mut x = d_x;
        let mut wp = w.d_ptr;
        let mut o = d_out;
        let mut gt = w.ggml_type;
        let mut in_u = w.cols;
        let mut out_u = w.rows;
        let mut bpr = w.blocks_per_row;
        let mut rb = w.row_bytes;
        let mut p: [*mut c_void; 8] = [
            (&raw mut x).cast(),
            (&raw mut wp).cast(),
            (&raw mut o).cast(),
            (&raw mut gt).cast(),
            (&raw mut in_u).cast(),
            (&raw mut out_u).cast(),
            (&raw mut bpr).cast(),
            (&raw mut rb).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.gemv,
                [out_u.div_ceil(4), 1, 1],
                [32, 4, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_hc_mix(&self, hc: &DevQ4Hc, inject_rows: usize) -> CoreResult<()> {
        let mut rh = self.scratch.res_hc;
        let mut nw = hc.norm;
        let mut xn = self.scratch.hc_xn;
        let mut hs = self.cfg.hidden_size as u32;
        let mut hcc = self.cfg.hc_count as u32;
        let mut eps = self.cfg.rms_eps;
        let mut p1: [*mut c_void; 6] = [
            (&raw mut rh).cast(),
            (&raw mut nw).cast(),
            (&raw mut xn).cast(),
            (&raw mut hs).cast(),
            (&raw mut hcc).cast(),
            (&raw mut eps).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.hc_grouped_rmsnorm,
                [hcc, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p1,
            )?;
        }

        self.enqueue_gemv(
            self.scratch.hc_xn,
            hc.down_inject,
            self.scratch.hc_lo_inject,
        )?;

        let mut li = self.scratch.hc_lo_inject;
        let mut ls = self.scratch.hc_lo_silu;
        let mut inj = self.scratch.hc_inject;
        let mut nlo = self.cfg.hc_low_rank as u32;
        let mut ninj = inject_rows as u32;
        let mut inv_hc = 1.0_f32 / (self.cfg.hc_count as f32);
        let mut p2: [*mut c_void; 6] = [
            (&raw mut li).cast(),
            (&raw mut ls).cast(),
            (&raw mut inj).cast(),
            (&raw mut nlo).cast(),
            (&raw mut ninj).cast(),
            (&raw mut inv_hc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.hc_scale_silu,
                [(nlo + ninj).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                self.stream,
                &mut p2,
            )?;
        }

        self.enqueue_gemv(self.scratch.hc_lo_silu, hc.up, self.scratch.hc_gate)?;

        let mut hg = self.scratch.hc_gate;
        let mut cur = self.scratch.cur;
        let mut p3: [*mut c_void; 6] = [
            (&raw mut xn).cast(),
            (&raw mut hg).cast(),
            (&raw mut cur).cast(),
            (&raw mut hs).cast(),
            (&raw mut hcc).cast(),
            (&raw mut inv_hc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.hc_mix_reduce,
                [hs.div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                self.stream,
                &mut p3,
            )
        }
    }

    fn enqueue_hc_combine(&self) -> CoreResult<()> {
        let mut rh = self.scratch.res_hc;
        let mut bo = self.scratch.block_out;
        let mut inj = self.scratch.hc_inject;
        let mut hs = self.cfg.hidden_size as u32;
        let mut hcc = self.cfg.hc_count as u32;
        let total = hs * hcc;
        let mut p: [*mut c_void; 5] = [
            (&raw mut rh).cast(),
            (&raw mut bo).cast(),
            (&raw mut inj).cast(),
            (&raw mut hs).cast(),
            (&raw mut hcc).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.hc_combine_add,
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p,
            )
        }
    }

    fn enqueue_ple(&self, ple: &DevQ4Ple, conv_step: usize) -> CoreResult<()> {
        self.enqueue_gemv(self.scratch.ple_emb, ple.key, self.scratch.ple_key_out)?;
        self.enqueue_gemv(self.scratch.ple_emb, ple.value, self.scratch.ple_val_out)?;
        {
            let mut rh = self.scratch.res_hc;
            let mut pko = self.scratch.ple_key_out;
            let mut pvo = self.scratch.ple_val_out;
            let mut nk = ple.norm_key;
            let mut nq = ple.norm_query;
            let mut nc = ple.norm_conv;
            let mut pg = self.scratch.ple_gated;
            let mut pn = self.scratch.ple_normed;
            let mut hs = self.cfg.hidden_size as u32;
            let mut hcc = self.cfg.hc_count as u32;
            let mut eps = self.cfg.rms_eps;
            let mut p: [*mut c_void; 11] = [
                (&raw mut rh).cast(),
                (&raw mut pko).cast(),
                (&raw mut pvo).cast(),
                (&raw mut nk).cast(),
                (&raw mut nq).cast(),
                (&raw mut nc).cast(),
                (&raw mut pg).cast(),
                (&raw mut pn).cast(),
                (&raw mut hs).cast(),
                (&raw mut hcc).cast(),
                (&raw mut eps).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.ple_gate_and_norm,
                    [hcc, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        {
            let hc_dim = (self.cfg.hc_count * self.cfg.hidden_size) as u32;
            let hist_steps = (self.cfg.ple_conv_kernel.saturating_sub(1)
                * self.cfg.ple_conv_dilation.max(1)) as u32;
            let mut rh = self.scratch.res_hc;
            let mut pg = self.scratch.ple_gated;
            let mut pn = self.scratch.ple_normed;
            let mut cw = ple.conv1d;
            let mut ch = ple.conv_hist;
            let mut chn = hc_dim;
            let mut ks = self.cfg.ple_conv_kernel as u32;
            let mut dil = self.cfg.ple_conv_dilation.max(1) as u32;
            let mut hs = hist_steps;
            let mut si = conv_step as u32;
            let mut p: [*mut c_void; 10] = [
                (&raw mut rh).cast(),
                (&raw mut pg).cast(),
                (&raw mut pn).cast(),
                (&raw mut cw).cast(),
                (&raw mut ch).cast(),
                (&raw mut chn).cast(),
                (&raw mut ks).cast(),
                (&raw mut dil).cast(),
                (&raw mut hs).cast(),
                (&raw mut si).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.ple_dilated_conv_add,
                    [hc_dim.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        Ok(())
    }

    fn enqueue_deltanet(&self, dn: &DevQ4DeltaNet, conv_step: usize) -> CoreResult<()> {
        let k_total = self.cfg.deltanet_num_k_heads * self.cfg.deltanet_k_dim;
        let v_total = self.cfg.deltanet_num_v_heads * self.cfg.deltanet_v_dim;
        let conv_ch = (2 * k_total + v_total) as u32;

        self.enqueue_gemv(self.scratch.cur, dn.qkv_gate, self.scratch.dn_qkv_z)?;
        self.enqueue_gemv(self.scratch.cur, dn.beta_alpha, self.scratch.dn_ba)?;

        {
            let mut qi = self.scratch.dn_qkv_z;
            let mut cw = dn.conv1d;
            let mut ch = dn.conv_hist;
            let mut qo = self.scratch.dn_qkv_conv;
            let mut chn = conv_ch;
            let mut ks = self.cfg.deltanet_conv_kernel as u32;
            let mut hs = self.cfg.deltanet_conv_kernel.saturating_sub(1) as u32;
            let mut si = conv_step as u32;
            let mut p: [*mut c_void; 8] = [
                (&raw mut qi).cast(),
                (&raw mut cw).cast(),
                (&raw mut ch).cast(),
                (&raw mut qo).cast(),
                (&raw mut chn).cast(),
                (&raw mut ks).cast(),
                (&raw mut hs).cast(),
                (&raw mut si).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.deltanet_conv1d_silu,
                    [conv_ch.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        {
            let mut qc = self.scratch.dn_qkv_conv;
            let mut qz = self.scratch.dn_qkv_z;
            let mut ba = self.scratch.dn_ba;
            let mut sa = dn.ssm_a;
            let mut dt = dn.dt_bias;
            let mut sn = dn.ssm_norm;
            let mut st = dn.state;
            let mut out = self.scratch.dn_out;
            let mut nkh = self.cfg.deltanet_num_k_heads as u32;
            let mut nvh = self.cfg.deltanet_num_v_heads as u32;
            let mut kd = self.cfg.deltanet_k_dim as u32;
            let mut vd = self.cfg.deltanet_v_dim as u32;
            let mut cc = conv_ch;
            let mut eps = self.cfg.rms_eps;
            let tg = if (kd == 128 && vd == 128) || kd > 128 || vd > 128 {
                256
            } else {
                128
            };
            let mut p: [*mut c_void; 14] = [
                (&raw mut qc).cast(),
                (&raw mut qz).cast(),
                (&raw mut ba).cast(),
                (&raw mut sa).cast(),
                (&raw mut dt).cast(),
                (&raw mut sn).cast(),
                (&raw mut st).cast(),
                (&raw mut out).cast(),
                (&raw mut nkh).cast(),
                (&raw mut nvh).cast(),
                (&raw mut kd).cast(),
                (&raw mut vd).cast(),
                (&raw mut cc).cast(),
                (&raw mut eps).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.deltanet_fused_step,
                    [nvh, 1, 1],
                    [tg, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        self.enqueue_gemv(self.scratch.dn_out, dn.ssm_out, self.scratch.block_out)?;
        self.enqueue_hc_combine()
    }

    fn enqueue_full_attn(&self, fa: &DevQ4FullAttn, pos: usize) -> CoreResult<()> {
        self.enqueue_gemv(self.scratch.cur, fa.wq, self.scratch.gqa_q_full)?;
        self.enqueue_gemv(self.scratch.cur, fa.wk, self.scratch.gqa_k_cur)?;
        self.enqueue_gemv(self.scratch.cur, fa.wv, self.scratch.gqa_v_cur)?;

        let mut nqh = self.cfg.full_attn_heads as u32;
        let mut nkvh = self.cfg.full_attn_kv_heads as u32;
        let mut hd = self.cfg.full_attn_head_dim as u32;
        let mut rd = self.cfg.partial_rotary_dim as u32;
        let mut pos_u = pos as u32;
        let mut msl = self.cfg.max_seq_len as u32;
        let mut fqg = u32::from(fa.fused_q_gate);
        let mut eps = self.cfg.rms_eps;
        let mut theta = self.cfg.rope_theta;

        {
            let mut qf = self.scratch.gqa_q_full;
            let mut kc = self.scratch.gqa_k_cur;
            let mut vc = self.scratch.gqa_v_cur;
            let mut qn = fa.q_norm;
            let mut kn = fa.k_norm;
            let mut qr = self.scratch.gqa_q_rot;
            let mut qg = self.scratch.gqa_q_gate;
            let mut kcache = fa.k_cache;
            let mut vcache = fa.v_cache;
            let qk_tg = (self.cfg.full_attn_head_dim.next_power_of_two()).clamp(32, 256) as u32;
            let mut p: [*mut c_void; 18] = [
                (&raw mut qf).cast(),
                (&raw mut kc).cast(),
                (&raw mut vc).cast(),
                (&raw mut qn).cast(),
                (&raw mut kn).cast(),
                (&raw mut qr).cast(),
                (&raw mut qg).cast(),
                (&raw mut kcache).cast(),
                (&raw mut vcache).cast(),
                (&raw mut nqh).cast(),
                (&raw mut nkvh).cast(),
                (&raw mut hd).cast(),
                (&raw mut rd).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut msl).cast(),
                (&raw mut fqg).cast(),
                (&raw mut eps).cast(),
                (&raw mut theta).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.gqa_qknorm_rope_kv_store,
                    [nqh + nkvh, 1, 1],
                    [qk_tg, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        {
            let mut qr = self.scratch.gqa_q_rot;
            let mut qg = self.scratch.gqa_q_gate;
            let mut kcache = fa.k_cache;
            let mut vcache = fa.v_cache;
            let mut ctx = self.scratch.gqa_ctx;
            let mut p: [*mut c_void; 11] = [
                (&raw mut qr).cast(),
                (&raw mut qg).cast(),
                (&raw mut kcache).cast(),
                (&raw mut vcache).cast(),
                (&raw mut ctx).cast(),
                (&raw mut nqh).cast(),
                (&raw mut nkvh).cast(),
                (&raw mut hd).cast(),
                (&raw mut pos_u).cast(),
                (&raw mut msl).cast(),
                (&raw mut fqg).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.gqa_decode_attn_gated,
                    [nqh, 1, 1],
                    [128, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        self.enqueue_gemv(self.scratch.gqa_ctx, fa.wo, self.scratch.block_out)?;
        self.enqueue_hc_combine()
    }

    fn enqueue_moe(&self, moe: &DevQ4Moe) -> CoreResult<()> {
        self.enqueue_gemv(
            self.scratch.cur,
            moe.router_w,
            self.scratch.moe_router_logits,
        )?;
        self.enqueue_gemv(
            self.scratch.cur,
            moe.shexp_gate,
            self.scratch.shexp_gate_out,
        )?;
        self.enqueue_gemv(self.scratch.cur, moe.shexp_up, self.scratch.shexp_up_out)?;

        {
            let mut rl = self.scratch.moe_router_logits;
            let mut cur = self.scratch.cur;
            let mut sgi = moe.shexp_gate_inp;
            let mut ids = self.scratch.moe_top_ids;
            let mut wts = self.scratch.moe_top_weights;
            let mut hs = self.cfg.hidden_size as u32;
            let mut ne = self.cfg.num_experts as u32;
            let mut tk = self.cfg.expert_top_k as u32;
            let mut p: [*mut c_void; 8] = [
                (&raw mut rl).cast(),
                (&raw mut cur).cast(),
                (&raw mut sgi).cast(),
                (&raw mut ids).cast(),
                (&raw mut wts).cast(),
                (&raw mut hs).cast(),
                (&raw mut ne).cast(),
                (&raw mut tk).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.moe_router_softmax_topk,
                    [1, 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        {
            let mut sg = self.scratch.shexp_gate_out;
            let mut su = self.scratch.shexp_up_out;
            let mut sh = self.scratch.shexp_hidden;
            let mut cnt = self.cfg.shared_ffn_dim as u32;
            let mut p: [*mut c_void; 4] = [
                (&raw mut sg).cast(),
                (&raw mut su).cast(),
                (&raw mut sh).cast(),
                (&raw mut cnt).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.swiglu_mul,
                    [cnt.div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }
        self.enqueue_gemv(
            self.scratch.shexp_hidden,
            moe.shexp_down,
            self.scratch.shexp_out,
        )?;

        {
            let mut x = self.scratch.cur;
            let mut gs = moe.gate_exps.d_ptr;
            let mut us = moe.up_exps.d_ptr;
            let mut ids = self.scratch.moe_top_ids;
            let mut mh = self.scratch.moe_hidden;
            let mut gt = moe.gate_exps.ggml_type;
            let mut gb = moe.gate_exps.blocks_per_row;
            let mut grb = moe.gate_exps.row_bytes;
            let mut ut = moe.up_exps.ggml_type;
            let mut ub = moe.up_exps.blocks_per_row;
            let mut urb = moe.up_exps.row_bytes;
            let mut in_u = moe.gate_exps.cols;
            let mut ffn_u = moe.gate_exps.rows;
            let mut tk = self.cfg.expert_top_k as u32;
            let mut p: [*mut c_void; 14] = [
                (&raw mut x).cast(),
                (&raw mut gs).cast(),
                (&raw mut us).cast(),
                (&raw mut ids).cast(),
                (&raw mut mh).cast(),
                (&raw mut gt).cast(),
                (&raw mut gb).cast(),
                (&raw mut grb).cast(),
                (&raw mut ut).cast(),
                (&raw mut ub).cast(),
                (&raw mut urb).cast(),
                (&raw mut in_u).cast(),
                (&raw mut ffn_u).cast(),
                (&raw mut tk).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.moe_gate_up_swiglu,
                    [ffn_u.div_ceil(2), tk, 1],
                    [32, 2, 1],
                    0,
                    self.stream,
                    &mut p,
                )?;
            }
        }

        {
            let mut mh = self.scratch.moe_hidden;
            let mut ds = moe.down_exps.d_ptr;
            let mut ids = self.scratch.moe_top_ids;
            let mut wts = self.scratch.moe_top_weights;
            let mut so = self.scratch.shexp_out;
            let mut inj = self.scratch.hc_inject;
            let mut rh = self.scratch.res_hc;
            let mut dt = moe.down_exps.ggml_type;
            let mut in_u = moe.down_exps.cols;
            let mut out_u = moe.down_exps.rows;
            let mut bpr = moe.down_exps.blocks_per_row;
            let mut rb = moe.down_exps.row_bytes;
            let mut tk = self.cfg.expert_top_k as u32;
            let mut hcc = self.cfg.hc_count as u32;
            let mut p: [*mut c_void; 14] = [
                (&raw mut mh).cast(),
                (&raw mut ds).cast(),
                (&raw mut ids).cast(),
                (&raw mut wts).cast(),
                (&raw mut so).cast(),
                (&raw mut inj).cast(),
                (&raw mut rh).cast(),
                (&raw mut dt).cast(),
                (&raw mut in_u).cast(),
                (&raw mut out_u).cast(),
                (&raw mut bpr).cast(),
                (&raw mut rb).cast(),
                (&raw mut tk).cast(),
                (&raw mut hcc).cast(),
            ];
            unsafe {
                self.driver.launch_kernel_raw(
                    self.funcs.moe_down_sum_hc,
                    [out_u.div_ceil(4), 1, 1],
                    [32, 4, 1],
                    0,
                    self.stream,
                    &mut p,
                )
            }
        }
    }

    fn enqueue_decoder_layers(
        &self,
        pos: usize,
        conv_step: usize,
        has_ple: bool,
    ) -> CoreResult<()> {
        let hc_count = self.cfg.hc_count;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                if has_ple {
                    self.enqueue_ple(ple, conv_step)?;
                }
            }
            self.enqueue_hc_mix(&layer.hc_attn, hc_count)?;
            match &layer.attn {
                DevQ4Attn::DeltaNet(dn) => self.enqueue_deltanet(dn, conv_step)?,
                DevQ4Attn::FullAttn(fa) => self.enqueue_full_attn(fa, pos)?,
            }
            self.enqueue_hc_mix(&layer.hc_ffn, hc_count)?;
            self.enqueue_moe(&layer.moe)?;
        }
        Ok(())
    }

    fn enqueue_output_head(&self) -> CoreResult<()> {
        self.enqueue_hc_mix(&self.output_hc, 0)?;
        self.enqueue_gemv(self.scratch.cur, self.output_weight, self.scratch.logits)
    }

    fn enqueue_argmax(&self) -> CoreResult<()> {
        let mut lg = self.scratch.logits;
        let mut s1v = self.scratch.argmax_s1_vals;
        let mut s1i = self.scratch.argmax_s1_idxs;
        let mut cnt = self.cfg.vocab_size as u32;
        let mut p1: [*mut c_void; 4] = [
            (&raw mut lg).cast(),
            (&raw mut s1v).cast(),
            (&raw mut s1i).cast(),
            (&raw mut cnt).cast(),
        ];
        unsafe {
            self.driver.launch_kernel_raw(
                self.funcs.argmax_stage1,
                [256, 1, 1],
                [256, 1, 1],
                0,
                self.stream,
                &mut p1,
            )?;
        }
        let mut out = self.scratch.argmax_out;
        let mut p2: [*mut c_void; 3] = [
            (&raw mut s1v).cast(),
            (&raw mut s1i).cast(),
            (&raw mut out).cast(),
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_qwen4_source_is_header_free_and_declares_all_arch_kernels() {
        assert!(!CUDA_QWEN4_RESIDENT_SOURCE.contains("#include"));
        for sym in [
            "tv_q4c_gemv",
            "tv_q4c_moe_gate_up_swiglu",
            "tv_q4c_moe_down_sum_hc",
            "tv_q4c_broadcast_hc",
            "tv_q4c_hc_grouped_rmsnorm",
            "tv_q4c_hc_scale_silu",
            "tv_q4c_hc_mix_reduce",
            "tv_q4c_hc_combine_add",
            "tv_q4c_ple_gate_and_norm",
            "tv_q4c_ple_dilated_conv_add",
            "tv_q4c_deltanet_conv1d_silu",
            "tv_q4c_deltanet_fused_step",
            "tv_q4c_gqa_qknorm_rope_kv_store",
            "tv_q4c_gqa_decode_attn_gated",
            "tv_q4c_moe_router_softmax_topk",
            "tv_q4c_swiglu_mul",
            "tv_q4c_argmax_stage1",
            "tv_q4c_argmax_stage2",
        ] {
            assert!(
                CUDA_QWEN4_RESIDENT_SOURCE.contains(sym),
                "missing Qwen4 CUDA kernel {sym}"
            );
        }
    }

    #[test]
    fn cuda_qwen4_prefix_snapshot_enforces_domain_guard_and_zeroization() {
        let mut snap = CudaQwen4PrefixSnapshot {
            prefix_len: 24,
            conv_step: 24,
            domain_id: 42,
            layers: vec![
                CudaQwen4LayerSnapshot {
                    ple_conv_hist: Some(vec![0xAA; 64]),
                    attn: CudaQwen4AttnSnapshot::DeltaNet {
                        conv_hist: vec![0xBB; 32],
                        state: vec![0xCC; 128],
                    },
                },
                CudaQwen4LayerSnapshot {
                    ple_conv_hist: None,
                    attn: CudaQwen4AttnSnapshot::FullAttn {
                        k_prefix: vec![0xDD; 96],
                        v_prefix: vec![0xEE; 96],
                    },
                },
            ],
            zeroized: false,
        };
        assert_eq!(snap.layer_count(), 2);
        assert_eq!(snap.approx_bytes(), 64 + 32 + 128 + 96 + 96);
        assert!(snap.validate_domain_and_active(42).is_ok());
        assert!(snap.validate_domain_and_active(99).is_err());

        snap.zeroize_now();
        assert!(snap.validate_domain_and_active(42).is_err());
        assert!(
            snap.layers[0]
                .ple_conv_hist
                .as_ref()
                .is_some_and(|b| b.iter().all(|&v| v == 0))
        );
        match &snap.layers[1].attn {
            CudaQwen4AttnSnapshot::FullAttn { k_prefix, v_prefix } => {
                assert!(k_prefix.iter().all(|&v| v == 0));
                assert!(v_prefix.iter().all(|&v| v == 0));
            }
            CudaQwen4AttnSnapshot::DeltaNet { .. } => unreachable!(),
        }
    }
}
