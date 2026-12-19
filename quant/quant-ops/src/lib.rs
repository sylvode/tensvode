//! `tensvode-quant-ops` — Canonical 64-entry `.v1` quantization operator registry (`Q08`)
//! and pure-Rust deterministic scalar reference implementations covering:
//!
//! - [`registry`]: 64-op `OpCatalog`, `ReferenceOp` trait, `OpAttrs`, `CallShape`, `OpRunStats`,
//!   `QuantOutputSpec`, and `HostQuantCall` (`Q08`, §4.2, §5.1).
//! - [`linear`]: Dynamic activation quantization (`FP8 UE8M0`, `FP4 UE8M0`, `FP4 E4M3`, `INT8`),
//!   row/tile-decoded [`QuantWeightMatrix`], `dot_grouped`, `linear_gemv`/`gemm`/`fused`,
//!   authorization-gated `weight_requantize`, tied `alias_project`, deduplicated `table_gather`,
//!   transform-domain `correction_apply`, and sharded `head_reduce_candidates` (`Q10`, `Q14`,
//!   `Q17`, `Q35`, `Q55`, `Q62`).
//! - [`moe`]: Heterogeneous `moe_bucket`/`gate_up`/`down`/`reduce`, `RouteWeightSite`,
//!   `ActClampSpec`, `MoeActivation` (3-proj `SiLuGated` & 2-proj `ReLu2TwoProj`),
//!   `channel_select`, and DeepSeek-V4.1 dual-bias `sqrtsoftplus` `ds_route` (`Q15`, `Q16`, `Q68`).
//! - [`kv`]: Cryptographically sealed `kv_encode`/`kv_decode` and tenant/lease-isolated
//!   `kv_slot_rebind` (`Q36`, `Q50`).
//! - [`ds_hc_engram`]: 4-stream DeepSeek-V4.1 Hyper-Connections (`ds_hc_mix`, `1+19` Sinkhorn,
//!   `hc_pre`, `hc_post_comb`, `hc_dspark_mean`, `Q69`) and deterministic Engram vocabulary
//!   folding, 48-prime lookup with `DEAD=-1` image barrier, and per-copy independent RMS
//!   signed-sqrt gated injection (`engram_lookup_ids`, `engram_inject`, `Q70`).

mod act_quant;
pub mod ds_hc_engram;
mod engram;
mod engram_unicode;
pub mod kv;
pub mod linear;
pub mod moe;
mod moe_route;
pub mod registry;
mod registry_ops;
mod registry_ops_ext;
mod requant;
mod weights;
mod weights_decode;
mod weights_encode;

#[cfg(test)]
mod test_cases_core;
#[cfg(test)]
mod test_cases_ds;
#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod tests;

pub use ds_hc_engram::{
    DS41_ENGRAM_COLS, DS41_ENGRAM_DEAD, DS41_ENGRAM_L1_MULTS, DS41_ENGRAM_L1_ROWS,
    DS41_ENGRAM_L14_MULTS, DS41_ENGRAM_L14_ROWS, DS41_ENGRAM_PRIME_BASE, DS41_HC_STREAMS,
    DS41_INIT_PRE_MIX, DS41_RMS_EPS, DS41_SINKHORN_EPS, DS41_SINKHORN_EXTRA_ROUNDS, DsHcMixOutput,
    EngramInjectOutput, EngramLookupOutput, HcLayerParams, HcMixCoeffs, NgramHashState,
    build_engram_vocab_map, ds_hc_compute_coeffs, ds_hc_compute_coeffs_validated, ds_hc_mix,
    ds41_engram_offsets, ds41_engram_primes, engram_inject, engram_lookup_ids,
    fold_engram_token_text, hc_dspark_mean, hc_post_comb, hc_pre,
};
pub use kv::{
    InvalidateReason, KvRebindRequest, KvRole, KvSlotLease, KvStateProtocol, SealedKvPage,
    SlotRebindOutcome, compute_kv_lcp_key, kv_decode, kv_encode, kv_slot_rebind,
};
pub use linear::{
    ActQuantMode, ActScales, AliasProjectInput, AliasProjectMode, Epilogue, HeadCandidate,
    HeadReduceOutcome, LossReport, QuantWeightMatrix, QuantizedActivation, RequantTarget,
    RequantizeOutput, SamplingRequest, VocabShardScores, activation_dequantize,
    activation_quantize, alias_project, apply_correction_before_bias, correction_apply,
    correction_factor_digest, dequantize_activation_row, dot_grouped, head_reduce_candidates,
    head_reduce_candidates_checked, linear_fused, linear_gemm, linear_gemm_quant_act, linear_gemv,
    table_gather, weight_requantize,
};
pub use moe::{
    ActClampSpec, ChannelSelectOutput, DS41_ROUTE_EPS, DS41_ROUTE_SCALE, DS41_SWIGLU_LIMIT,
    DsRouteOutput, ExpertWeights, MoeActivation, MoeBucket, MoeBucketEntry, MoeBucketPlan,
    MoeDownOutput, RouteWeightSite, TokenRoute, channel_select, ds_route, ds_route_from_logits,
    moe_bucket, moe_down, moe_forward_layer, moe_gate_up, moe_reduce,
};
pub use registry::{
    CallShape, HostQuantCall, OpAttrValue, OpAttrs, OpCatalog, OpRunStats, QuantError,
    QuantOutputSpec, ReferenceOp,
};
pub use tensvode_core_dtype::{
    bf16_to_f32, f32_to_bf16, f32_to_fp4_e2m1_rne, f32_to_fp8_e4m3_rne, fp4_e2m1_to_f32,
    fp8_e4m3_to_f32, ue8m0_to_f32,
};
pub use tensvode_quant_codec::Ih4Rate;
pub use tensvode_quant_core::{
    ALL_OP_IDS, AcceptanceKind, CancelToken, CoreError, CoreResult, DType, Digest, OpId,
    OpRegistryMeta, QuantDomain, QuantErrorCode,
};
pub use tensvode_quant_ir::ParamKey;
pub use tensvode_quant_transform::{
    LoopSafetyMode, OrthoProjectPatch, OrthoProjectSpec, apply_residual_ortho_project,
};
pub use tensvode_quant_vector::OutPairMatrix;
