//! Phase 2C Batched `M = 1..8` Metal 4 NAX + Multi-Token Expert-Deduplicated Verification
//! Executor ([`Ds41MetalVerifyPipe`]) for DeepSeek-V4.1-Flash-1214.
//!
//! Compiles `MSL_DS41_VERIFY_KERNELS` in a dedicated `MTLLibrary` via
//! `compile_with_optional_metal4_nax` so Apple M5 Max (`Apple10` / Metal 4) accelerates dense
//! `M = 3..8` projections on hardware NAX Tensor Cores while all deduplicated MoE routed
//! experts and `IH-4 SWAR` projections read weights ONCE across all active tokens in `token_mask`.

use crate::metal_ds41_gemv::{Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer};

/// Maximum batch size supported by [`Ds41MetalVerifyPipe`] (DSpark `M = 6` + `M = 8` chunked prefill).
pub const DS41_VERIFY_MAX_BATCH: usize = 8;

/// GPU-deduplicated MoE routing plan for `M = 1..8` tokens in one layer.
#[derive(Clone, Debug)]
pub struct Ds41DedupRoutingBatch {
    pub unique_expert_ids: Vec<usize>,
    pub unique_masks: Vec<u32>,
    pub unique_weights: Vec<[f32; DS41_VERIFY_MAX_BATCH]>,
}

/// Resident GPU arguments for one layer's batched `M = 1..8`
/// `HC_attn -> QKV -> RoPE -> Causal SparseAttn64H -> KV Commit -> wo_ab -> HC_post -> HC_ffn -> Gate+TopK+Dedup`.
pub struct Ds41VerifyLayerAttnArgs<'a> {
    pub hc_attn_fn_w: &'a Ds41SharedBuffer,
    pub hc_attn_base: [f32; 24],
    pub hc_attn_scale: [f32; 3],
    pub attn_norm: &'a Ds41SharedBuffer,
    pub wq_a: Ds41ResidentLinearRef<'a>,
    pub q_norm: &'a Ds41SharedBuffer,
    pub wq_b: Ds41ResidentLinearRef<'a>,
    pub wkv: Ds41ResidentLinearRef<'a>,
    pub kv_norm: &'a Ds41SharedBuffer,
    pub window_kv: &'a Ds41SharedBuffer,
    pub win_size: usize,
    pub start_pos: usize,
    pub comp_packed: Option<&'a Ds41SharedBuffer>,
    pub comp_scales: Option<&'a Ds41SharedBuffer>,
    /// Flat `[m_tokens * comp_stride]` selected compressed KV indices (`-1` for unused).
    pub comp_idxs_flat: &'a [i32],
    pub comp_stride: usize,
    pub n_comp: usize,
    pub comp_offset: i32,
    pub comp_len: usize,
    pub attn_sink: &'a Ds41SharedBuffer,
    /// Flat `[m_tokens * half_rd]` precomputed FP64 `(sin, cos)` pairs cast to `f32`.
    pub rope_sincos_flat: &'a [(f32, f32)],
    pub half_rd: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub wo_a: Ds41ResidentLinearRef<'a>,
    pub o_groups: usize,
    pub o_rank: usize,
    pub group_in: usize,
    pub wo_b: Ds41ResidentLinearRef<'a>,
    pub hc_ffn_fn_w: &'a Ds41SharedBuffer,
    pub hc_ffn_base: [f32; 24],
    pub hc_ffn_scale: [f32; 3],
    pub ffn_norm: &'a Ds41SharedBuffer,
    pub gate_weight: Ds41ResidentLinearRef<'a>,
    pub gate_bias: &'a Ds41SharedBuffer,
    pub n_experts: usize,
    pub top_k: usize,
    pub gate_inv_temp: f32,
    pub routed_scaling: f32,
    pub scoring_mode: u32,
    pub norm_topk_prob: bool,
    pub rms_eps: f64,
}

/// One deduplicated routed expert entry passed to [`Ds41MetalVerifyPipe::encode_layer_moe_dedup_and_hc_post`].
#[derive(Clone, Copy)]
pub struct Ds41DedupExpertDispatch<'a> {
    pub w1: Ds41ResidentLinearRef<'a>,
    pub w2: Ds41ResidentLinearRef<'a>,
    pub w3: Ds41ResidentLinearRef<'a>,
    pub token_mask: u32,
    pub route_weights: [f32; DS41_VERIFY_MAX_BATCH],
}

/// Optional compressor & sparse indexer linear projections fused into Stage 1 of a `kv_source`
/// or `index_source` layer (`L2, L8, L14, L20, L24, L28, L32, L36`) while keeping `Ds41MetalVerifyPipe`
/// resident and overlapped with Layer `L-1`'s MoE!
pub struct Ds41VerifySourcePrecompArgs<'a> {
    pub comp_wkv: Option<(Ds41ResidentLinearRef<'a>, bool)>,
    pub comp_wgate: Option<(Ds41ResidentLinearRef<'a>, bool)>,
    pub idx_weights_proj: Option<(Ds41ResidentLinearRef<'a>, bool)>,
    pub idx_wq_b: Option<(Ds41ResidentLinearRef<'a>, bool)>,
}

/// Readback of the tiny host-needed tensors from Stage 1 of a `kv_source`/`index_source` layer
/// (`q_out`, `new_kv`, `h4`, and `attn_c` remain 100% resident on GPU for Stage 2!).
pub struct Ds41VerifySourcePrecompOut {
    pub xs: Vec<Vec<f32>>,
    pub qrs: Vec<Vec<f32>>,
    pub comp_kvs: Option<Vec<Vec<f32>>>,
    pub comp_gates: Option<Vec<Vec<f32>>>,
    pub idx_w_proj: Option<Vec<Vec<f32>>>,
    pub idx_q: Option<Vec<Vec<f32>>>,
}

#[path = "metal_ds41_verify/telemetry.rs"]
pub mod telemetry;

pub use telemetry::{
    MetalLayerExecutionRecord, MetalObservedExecutionReport, MetalPipeKind,
    summarize_metal_observed,
};

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[path = "metal_ds41_verify/metal_imp.rs"]
mod imp;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[path = "metal_ds41_verify/fallback_stub.rs"]
mod imp;

pub use imp::{
    Ds41MetalVerifyPipe, gpu_ds41_batch_bidir_attn_wo_ab, gpu_ds41_batch_gemm,
    gpu_ds41_batch_gemm_group, gpu_ds41_batch_moe_dedup, gpu_ds41_batch_sparse_attn_wo_ab,
    gpu_ds41_metal4_nax_active,
};

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[path = "metal_ds41_verify/tests.rs"]
mod tests;
