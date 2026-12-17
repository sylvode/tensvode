//! Zero-copy resident Apple Silicon Metal GPU kernels & batched command-buffer pipelines for
//! real DeepSeek-V4.1-Flash-1214 inference:
//! - [`Ds41SharedBuffer`]: single-allocation UMA `MTLBuffer` (`MTLResourceStorageModeShared`) on
//!   macOS/iOS `--features metal` (zero extra RAM, zero per-token copies), or 4-byte-aligned host
//!   backing on non-Metal builds.
//! - Vectorized 128-byte cache-line coalesced MSL GEMV kernels:
//!   - `tv_ds41_fp8_32x32_gemv`: 2D `32x32` `FP8 E4M3FN` + `UE8M0`
//!   - `tv_ds41_mxfp4_gemv`: `MXFP4` (`I8` packed) + `1x32 UE8M0`
//!   - `tv_ds41_bf16_gemv`: `BF16` (`lm_head`, router gate, BF16 projections)
//!   - `tv_ds41_wo_a_grouped_fp8_gemv` / `tv_ds41_wo_a_grouped_bf16_gemv`: block-diagonal `wo_a`
//!   - `tv_ds41_act_quant_fp8_ue8m0`: 32-lane SIMD dynamic FP8 activation quantization
//!   - `tv_ds41_swiglu_actquant_fused`: fused `clamp(limit) + SiLU + route_weight + BF16 + FP8`
//!   - `tv_ds41_moe_accum_bf16`: multi-expert FP32 accumulate + shared add + BF16 round
//!   - `tv_ds41_indexer_score_fp4`: 1M-context packed FP4+UE8M0 Indexer K-cache scorer
//! - Single-command-buffer batched pipelines (`gpu_ds41_resident_gemv_pair`,
//!   `gpu_ds41_resident_wo_ab`, `gpu_ds41_resident_moe_fused`) collapsing ~28 GPU round-trips per
//!   layer down to ~4–5.

/// Combined Metal Shading Language source for resident DeepSeek-V4.1 inference kernels.
pub const MSL_DS41_REAL_GEMV_SOURCE: &str = include_str!("metal_ds41_gemv/gemv_kernels.metal");

/// Borrowed reference to a resident linear weight matrix stored in [`Ds41SharedBuffer`].
#[derive(Clone, Copy)]
pub enum Ds41ResidentLinearRef<'a> {
    Fp8Block32 {
        weights: &'a Ds41SharedBuffer,
        scales: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    },
    Mxfp4 {
        packed: &'a Ds41SharedBuffer,
        scales: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    },
    Bf16 {
        data: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
    },
    /// Zero-LUT 4D implicit lattice SWAR (`tv.ds_ih4_swar_v1`, `0.5..=4.5 bpw`).
    Ih4Swar {
        swar_words: &'a Ds41SharedBuffer,
        scales: &'a Ds41SharedBuffer,
        rows: usize,
        cols: usize,
        group_size: usize,
        bits_per_4: u8,
    },
}

impl Ds41ResidentLinearRef<'_> {
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::Fp8Block32 { rows, .. }
            | Self::Mxfp4 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Ih4Swar { rows, .. } => *rows,
        }
    }

    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::Fp8Block32 { cols, .. }
            | Self::Mxfp4 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Ih4Swar { cols, .. } => *cols,
        }
    }

    #[must_use]
    pub const fn needs_fp8_act_quant(&self) -> bool {
        matches!(self, Self::Fp8Block32 { .. } | Self::Mxfp4 { .. })
    }
}

/// Borrowed reference to one MoE expert (`w1`, `w2`, `w3`) + routing weight for fused GPU batching.
#[derive(Clone, Copy)]
pub struct Ds41ResidentExpertRef<'a> {
    pub w1: Ds41ResidentLinearRef<'a>,
    pub w2: Ds41ResidentLinearRef<'a>,
    pub w3: Ds41ResidentLinearRef<'a>,
    pub route_weight: f32,
}

/// Resident GPU arguments for one layer's full pipelined
/// `HC_attn -> QKV -> RoPE -> KV write -> SparseAttn64H -> wo_ab -> HC_post -> HC_ffn -> Gate+TopK`.
pub struct Ds41PipeLayerAttnArgs<'a> {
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
    pub window_slot: usize,
    pub win_valid: usize,
    pub comp_packed: Option<&'a Ds41SharedBuffer>,
    pub comp_scales: Option<&'a Ds41SharedBuffer>,
    pub comp_idxs: &'a [i32],
    pub comp_offset: i32,
    pub comp_len: usize,
    pub attn_sink: &'a Ds41SharedBuffer,
    pub rope_sincos: &'a [(f32, f32)],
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


#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[path = "metal_ds41_gemv/metal_imp.rs"]
mod imp;

#[cfg(not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")))]
#[path = "metal_ds41_gemv/fallback_stub.rs"]
mod imp;

pub use imp::{
    Ds41MetalDecodePipe, Ds41SharedBuffer, gpu_ds41_bf16_gemv, gpu_ds41_fp8_32x32_gemv,
    gpu_ds41_indexer_score_fp4, gpu_ds41_mxfp4_gemv, gpu_ds41_recommended_working_set_bytes,
    gpu_ds41_resident_gemv, gpu_ds41_resident_gemv_pair, gpu_ds41_resident_moe_fused,
    gpu_ds41_resident_qkv_fused, gpu_ds41_resident_sparse_attn_wo_ab, gpu_ds41_resident_wo_ab,
};

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
#[path = "metal_ds41_gemv/tests.rs"]
mod tests;
