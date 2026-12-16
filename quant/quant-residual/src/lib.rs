//! `tensvode-quant-residual` — Multi-stage sparse residual fitting and prefix merging
//! (`residual.fit.v1`, `residual.merge.v1`, `Q12`) with contiguous `TVQ1:residual_stage`
//! parent digest chains and per-512-group `u32` `popcnt` rank indexing for `O(1)` sparse
//! group lookup.

pub mod rank;
pub mod stage;

#[cfg(test)]
mod tests;

pub use rank::{
    RANK_STRIDE_BYTES, RANK_STRIDE_GROUPS, build_popcnt_rank_512, expected_auxiliary_index_bytes,
    lookup_sparse_group_slot, verify_popcnt_rank_512,
};
pub use stage::{
    RESIDUAL_BASE_DOMAIN, RESIDUAL_STAGE_DOMAIN, ResidualStage, base_bin1_digest,
    base_sym_int_digest, residual_fit_stage, residual_merge_prefix,
};
pub use tensvode_quant_codec::{
    Bin1BlockTensor, SymIntBlockTensor, bits_pack_lsb0, bits_unpack_lsb0, decode_bin1,
    dequantize_sym_int, quantize_bin1, quantize_sym_int,
};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};

/// Canonical versioned operator IDs implemented by `tensvode-quant-residual` (§5.1 rows 19–20).
pub const RESIDUAL_OP_IDS: [OpId; 2] = [OpId::ResidualFitV1, OpId::ResidualMergeV1];
