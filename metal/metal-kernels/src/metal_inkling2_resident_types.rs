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

pub(crate) fn validate_upload(u: &Inkling2ModelUpload) -> Result<(), String> {
    let c = &u.config;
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
    if u.layers.len() != c.block_count {
        return Err("Inkling2ModelUpload layers.len() != block_count".to_string());
    }
    if u.loop_layers.len() != c.loop_end - c.loop_start {
        return Err("Inkling2ModelUpload loop_layers.len() != loop_end - loop_start".to_string());
    }
    Ok(())
}
