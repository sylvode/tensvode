//! `tensvode-quant-vector` — Deterministic K-axis vector quantization / residual VQ
//! (`vq.train.v1`, `vq.assign.v1`, `vq.gather.v1`, `Q13`) and 2D output-row pairing
//! (`tv.ds_pair_v1`, `vq.pair_pack.v1`, `Q53`).

pub mod k_vq;
pub mod out_pair;

#[cfg(test)]
mod tests;

pub use k_vq::{
    RvqStage, VQ_CODEBOOK_DOMAIN, VqCodebook, rvq_gather, rvq_train, vq_assign, vq_gather, vq_train,
};
pub use out_pair::{
    OUT_PAIR_DOMAIN, OutPairMatrix, decode_out_pair, exact_payload_bytes, exact_payload_bytes_u64,
    pack_out_pair, train_out_pair_matrix, unpack_out_pair_indices,
};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};

use rand_chacha::ChaCha8Rng;
use rand_core::RngCore;

/// Canonical versioned operator IDs implemented by `tensvode-quant-vector`
/// (§5.1 rows 21–23 & 49).
pub const VECTOR_OP_IDS: [OpId; 4] = [
    OpId::VqTrainV1,
    OpId::VqAssignV1,
    OpId::VqGatherV1,
    OpId::VqPairPackV1,
];

/// Architecture-independent unbiased uniform integer draw in `0..bound` from `ChaCha8Rng`.
pub(crate) fn next_bounded_u64(rng: &mut ChaCha8Rng, bound: u64) -> u64 {
    if bound <= 1 {
        return 0;
    }
    let threshold = bound.wrapping_neg() % bound;
    loop {
        let r = rng.next_u64();
        if r >= threshold {
            return r % bound;
        }
    }
}

/// Canonicalizes `-0.0` FP16 (`0x8000`) to `+0.0` (`0x0000`) for deterministic centroid storage.
#[inline]
pub(crate) fn canonical_f16_bits(bits: u16) -> u16 {
    if bits == 0x8000 { 0x0000 } else { bits }
}
