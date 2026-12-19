//! Single-`MTLCommandBuffer` full GPU-resident Apple Silicon Metal executor for
//! `inkling2_loop` (`Inkling 2 Mini` / `TML-d24-varloop`) models.
//!
//! Keeps all 24 physical layer weights (`Q8_0`, `NVFP4`, `Q5_K`, `F32`), `token_embd`,
//! `output.weight`, and all 48 effective layer KV / causal short-convolution states in
//! unified `StorageModeShared` GPU buffers and executes the entire 48-layer forward pass
//! plus 200K soft-capped LM head and GPU argmax in one concurrent `MTLCommandBuffer`.

#![allow(dead_code)]

/// Maximum number of block attention residual slots stored concurrently on GPU.
pub const MAX_INK2_RES_BLOCKS: usize = 16;

/// Hyperparameters for `MetalResidentInkling2Session`.
#[derive(Clone, Debug)]
pub struct Inkling2ResidentConfig {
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

impl Inkling2ResidentConfig {
    /// Total effective execution slots (`block_count + (loop_count - 1) * (loop_end - loop_start)`).
    #[must_use]
    pub fn effective_layer_count(&self) -> usize {
        self.block_count
            + self.loop_count.saturating_sub(1) * self.loop_end.saturating_sub(self.loop_start)
    }
}

/// Per-slot observed MoE router dispatch captured during a real Inkling 2 forward step.
#[derive(Clone, Debug)]
pub struct Ink2SlotRouterTrace {
    pub slot: usize,
    pub physical_layer: usize,
    pub pass: usize,
    pub expert_ids: Vec<u32>,
    pub expert_weights: Vec<f32>,
}

/// MoE expert slab quantization tag supported by `MetalResidentInkling2Session`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ink2MoeQuantKind {
    Nvfp4,
    Q5K,
    Q80,
}

/// Host upload descriptor for one physical layer's weights.
#[derive(Clone, Debug)]
pub struct Inkling2LayerUpload {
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
    pub ffn_gate_up_kind: Ink2MoeQuantKind,
    pub ffn_gate_up_bytes: Vec<u8>,
    pub ffn_gate_up_scales: Vec<f32>,
    pub ffn_down_kind: Ink2MoeQuantKind,
    pub ffn_down_bytes: Vec<u8>,
    pub ffn_down_scales: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
}

/// Host upload descriptor for one looped core layer's cross-pass message & gating weights.
#[derive(Clone, Debug)]
pub struct Inkling2LoopLayerUpload {
    pub msg_query: Vec<f32>,
    pub ctrl_down: [Vec<f32>; 4],
    pub ctrl_gain: [Vec<f32>; 4],
    pub ctrl_forget: [Vec<f32>; 4],
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use objc2::rc::Retained;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use objc2::runtime::ProtocolObject;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
use objc2_metal::MTLBuffer;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct GpuInk2Layer {
    pub(crate) is_swa: bool,
    pub(crate) attn_res_query: Option<MtlBuf>,
    pub(crate) attn_norm_swa: Option<MtlBuf>,
    /// Concatenated `[q_inp_norm, k_inp_norm, v_inp_norm]` (`3 * n_embd` floats) for global layers.
    pub(crate) attn_qkv_inp_norm: Option<MtlBuf>,
    pub(crate) attn_k_conv_proj_f16: Option<MtlBuf>,
    pub(crate) attn_v_conv_proj_f16: Option<MtlBuf>,
    pub(crate) wq: MtlBuf,
    pub(crate) wk: MtlBuf,
    pub(crate) wv: MtlBuf,
    pub(crate) wo: MtlBuf,
    pub(crate) wqkv_gate: MtlBuf,
    pub(crate) attn_rel: MtlBuf,
    pub(crate) attn_sink_proj_f16: MtlBuf,
    pub(crate) attn_q_clip: MtlBuf,
    pub(crate) attn_rel_clip: MtlBuf,
    pub(crate) attn_rel_bias: MtlBuf,
    pub(crate) attn_k_conv: MtlBuf,
    pub(crate) attn_v_conv: MtlBuf,
    pub(crate) attn_post_conv: MtlBuf,
    pub(crate) ffn_res_query: MtlBuf,
    pub(crate) ffn_norm: MtlBuf,
    pub(crate) ffn_gate_inp_f16: MtlBuf,
    pub(crate) exp_probs_b: Option<MtlBuf>,
    pub(crate) ffn_gate_up_kind: Ink2MoeQuantKind,
    pub(crate) ffn_gate_up: MtlBuf,
    pub(crate) ffn_gate_up_scales: MtlBuf,
    pub(crate) ffn_down_kind: Ink2MoeQuantKind,
    pub(crate) ffn_down: MtlBuf,
    pub(crate) ffn_down_scales: MtlBuf,
    pub(crate) ffn_post_conv: MtlBuf,
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct GpuInk2LoopLayer {
    pub(crate) msg_query: MtlBuf,
    pub(crate) ctrl_down_f16: [MtlBuf; 4],
    pub(crate) ctrl_gain_f16: [MtlBuf; 4],
    pub(crate) ctrl_forget_f16: [MtlBuf; 4],
}

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) struct GpuInk2SlotState {
    pub(crate) is_swa: bool,
    pub(crate) capacity: usize,
    pub(crate) k_cache: MtlBuf,
    pub(crate) v_cache: MtlBuf,
    pub(crate) pos_cache: MtlBuf,
    pub(crate) k_conv_hist: MtlBuf,
    pub(crate) v_conv_hist: MtlBuf,
    pub(crate) attn_post_hist: MtlBuf,
    pub(crate) ffn_post_hist: MtlBuf,
}

/// Non-layer host upload descriptor for streaming layer-by-layer Metal upload
/// (avoids holding all 24 quantized MoE layers simultaneously in host RAM).
#[derive(Clone, Debug)]
pub struct Inkling2HeaderUpload {
    pub config: Inkling2ResidentConfig,
    pub token_embd_q8: Vec<u8>,
    pub token_embd_norm: Vec<f32>,
    pub output_weight_q8: Vec<u8>,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub loop_layers: Vec<Inkling2LoopLayerUpload>,
}

/// Full host upload descriptor for `MetalResidentInkling2Session`.
#[derive(Clone, Debug)]
pub struct Inkling2ModelUpload {
    pub config: Inkling2ResidentConfig,
    pub token_embd_q8: Vec<u8>,
    pub token_embd_norm: Vec<f32>,
    pub output_weight_q8: Vec<u8>,
    pub output_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub layers: Vec<Inkling2LayerUpload>,
    pub loop_layers: Vec<Inkling2LoopLayerUpload>,
}

pub(crate) fn validate_header(
    c: &Inkling2ResidentConfig,
    loop_layers_len: usize,
) -> Result<(), String> {
    if c.block_count == 0
        || c.loop_start >= c.loop_end
        || c.loop_end > c.block_count
        || c.loop_count == 0
        || c.n_embd == 0
        || c.head_dim == 0
        || c.head_dim > 128
        || c.d_rel == 0
        || c.d_rel > 32
        || c.attn_res_block_size == 0
        || c.vocab_size_unpadded == 0
    {
        return Err("invalid Inkling2ResidentConfig dimensions or loop bounds".to_string());
    }
    if loop_layers_len != c.loop_end - c.loop_start {
        return Err("Inkling2ModelUpload loop_layers.len() != loop_end - loop_start".to_string());
    }
    Ok(())
}

pub(crate) fn validate_upload(u: &Inkling2ModelUpload) -> Result<(), String> {
    validate_header(&u.config, u.loop_layers.len())?;
    if u.layers.len() != u.config.block_count {
        return Err("Inkling2ModelUpload layers.len() != block_count".to_string());
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2EmbdParams {
    pub token_id: u32,
    pub n_embd: u32,
    pub blocks: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2CopyParams {
    pub src_off: u32,
    pub dst_off: u32,
    pub count: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2AddScaledParams {
    pub scale: f32,
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2RmsNormParams {
    pub n_embd: u32,
    pub dst_off: u32,
    pub eps: f32,
    pub has_gamma: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2MixDepthParams {
    pub n_embd: u32,
    pub n_blocks: u32,
    pub n_queries: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2MixDepthNormParams {
    pub n_embd: u32,
    pub n_blocks: u32,
    pub n_queries: u32,
    pub gamma_stride: u32,
    pub eps: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2GemvParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub blocks: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2WoPostConvParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub blocks: u32,
    pub n_conv: u32,
    pub add_res: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2LoopApplyParams {
    pub n_embd: u32,
    pub rank: u32,
    pub cur_off: u32,
    pub msg_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2LoopPairBatchParams {
    pub n_embd: u32,
    pub n_branches: u32,
    pub cur_base: u32,
    pub msg_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2ShortConvKParams {
    pub kv_dim: u32,
    pub head_dim: u32,
    pub n_head_kv: u32,
    pub n_conv: u32,
    pub has_dyn: u32,
    pub kv_slot: u32,
    pub pos: u32,
    pub qk_clip: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2ShortConvVParams {
    pub kv_dim: u32,
    pub head_dim: u32,
    pub n_head_kv: u32,
    pub n_conv: u32,
    pub has_dyn: u32,
    pub kv_slot: u32,
    pub eps: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2QRClipParams {
    pub n_head: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub tau: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2AttnParams {
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub cache_len: u32,
    pub pos: u32,
    pub window_limit: u32,
    pub qk_scale: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2RouterSelectParams {
    pub n_expert: u32,
    pub top_k: u32,
    pub has_bias: u32,
    pub weight_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2MoeGateUpParams {
    pub in_dim: u32,
    pub n_ff: u32,
    pub blocks: u32,
    pub top_k: u32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2MoeDownPostParams {
    pub in_dim: u32,
    pub out_dim: u32,
    pub blocks: u32,
    pub top_k: u32,
    pub n_conv: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Ink2LmHeadParams {
    pub in_dim: u32,
    pub vocab_size: u32,
    pub blocks: u32,
    pub softcap: f32,
}

/// IEEE 754 round-to-nearest-even `f32` to `f16` bit-pattern conversion.
#[inline]
pub(crate) fn f32_to_f16_bits(val: f32) -> u16 {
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
