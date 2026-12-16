//! Deterministic K-axis vector quantization & residual VQ
//! (`vq.train.v1`, `vq.assign.v1`, `vq.gather.v1`, `Q13`).

use crate::{canonical_f16_bits, next_bounded_u64};
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;
use std::collections::BTreeSet;
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_quant_codec::{bits_pack_lsb0, bits_unpack_lsb0};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Domain tag for canonical `VqCodebook` digests (`TVQ1:vq_codebook`).
pub const VQ_CODEBOOK_DOMAIN: &str = "vq_codebook";

const OP_TRAIN: &str = "vq.train.v1";
const OP_ASSIGN: &str = "vq.assign.v1";
const OP_GATHER: &str = "vq.gather.v1";
const RVQ_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

fn qerr(code: QuantErrorCode, ctx: &'static str, detail: impl Into<String>) -> CoreError {
    CoreError::quant(code, ctx, detail)
}

fn validate_vq_geometry(dim: usize, size: usize, ctx: &'static str) -> CoreResult<()> {
    if !matches!(dim, 4 | 8 | 16) {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            ctx,
            format!("VQ subvector dim must be in {{4, 8, 16}}, got {dim}"),
        ));
    }
    if !matches!(size, 16 | 256) {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            ctx,
            format!("VQ codebook size must be in {{16, 256}}, got {size}"),
        ));
    }
    Ok(())
}

/// Deterministic FP16 vector-quantization codebook (`dim in {4, 8, 16}`, `size in {16, 256}`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VqCodebook {
    pub dim: usize,
    pub size: usize,
    /// Row-major FP16 centroids (`size * dim` entries).
    pub centroids_f16: Vec<u16>,
    /// Optional layer scope binding; mismatches are rejected with `CodebookInvalid` (exit 57).
    pub scope_layer_id: Option<u32>,
    pub seed: u64,
    pub digest: Digest,
}

impl VqCodebook {
    /// Constructs and validates a `VqCodebook`, computing its canonical `TVQ1:vq_codebook` digest.
    pub fn new(
        dim: usize,
        size: usize,
        centroids_f16: Vec<u16>,
        scope_layer_id: Option<u32>,
        seed: u64,
    ) -> CoreResult<Self> {
        validate_vq_geometry(dim, size, OP_TRAIN)?;
        let expected_len = dim.checked_mul(size).ok_or_else(|| {
            qerr(
                QuantErrorCode::CodebookInvalid,
                OP_TRAIN,
                "codebook element count overflow",
            )
        })?;
        if centroids_f16.len() != expected_len {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_TRAIN,
                format!(
                    "centroids_f16 len {} != size({size}) * dim({dim}) = {expected_len}",
                    centroids_f16.len()
                ),
            ));
        }
        for (idx, &bits) in centroids_f16.iter().enumerate() {
            if !f16_to_f32(bits).is_finite() {
                return Err(qerr(
                    QuantErrorCode::CodebookInvalid,
                    OP_TRAIN,
                    format!("non-finite FP16 centroid entry 0x{bits:04x} at flat index {idx}"),
                ));
            }
        }
        let digest = compute_codebook_digest(dim, size, &centroids_f16, scope_layer_id, seed);
        Ok(Self {
            dim,
            size,
            centroids_f16,
            scope_layer_id,
            seed,
            digest,
        })
    }

    /// Recomputes the canonical `TVQ1:vq_codebook` digest over all semantic codebook fields.
    #[must_use]
    pub fn compute_digest(&self) -> Digest {
        compute_codebook_digest(
            self.dim,
            self.size,
            &self.centroids_f16,
            self.scope_layer_id,
            self.seed,
        )
    }

    /// Validates codebook geometry, finiteness, digest integrity, and layer scope match.
    pub fn validate(&self, expected_layer_id: Option<u32>, ctx: &'static str) -> CoreResult<()> {
        validate_vq_geometry(self.dim, self.size, ctx)?;
        if self.scope_layer_id != expected_layer_id {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                ctx,
                format!(
                    "cross-layer codebook misuse: codebook scope {:?} != expected {:?}",
                    self.scope_layer_id, expected_layer_id
                ),
            ));
        }
        let expected_len = self.dim.checked_mul(self.size).ok_or_else(|| {
            qerr(
                QuantErrorCode::CodebookInvalid,
                ctx,
                "codebook element count overflow",
            )
        })?;
        if self.centroids_f16.len() != expected_len {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                ctx,
                format!(
                    "centroids_f16 len {} != expected {expected_len}",
                    self.centroids_f16.len()
                ),
            ));
        }
        for (idx, &bits) in self.centroids_f16.iter().enumerate() {
            if !f16_to_f32(bits).is_finite() {
                return Err(qerr(
                    QuantErrorCode::CodebookInvalid,
                    ctx,
                    format!("non-finite FP16 centroid 0x{bits:04x} at flat index {idx}"),
                ));
            }
        }
        let expected_digest = self.compute_digest();
        if self.digest != expected_digest {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                ctx,
                format!(
                    "codebook digest mismatch (stored {}, computed {expected_digest})",
                    self.digest
                ),
            ));
        }
        Ok(())
    }

    /// Decodes all FP16 centroids into row-major `Vec<f32>` (`size * dim`).
    pub fn centroids_f32(&self) -> CoreResult<Vec<f32>> {
        let mut out = Vec::with_capacity(self.centroids_f16.len());
        for (idx, &bits) in self.centroids_f16.iter().enumerate() {
            let v = f16_to_f32(bits);
            if !v.is_finite() {
                return Err(qerr(
                    QuantErrorCode::CodebookInvalid,
                    OP_GATHER,
                    format!("non-finite FP16 centroid 0x{bits:04x} at flat index {idx}"),
                ));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Exact codebook payload storage in bytes (`size * dim * 2`).
    #[must_use]
    pub fn codebook_bytes(&self) -> u64 {
        (self.centroids_f16.len() as u64).saturating_mul(2)
    }
}

fn compute_codebook_digest(
    dim: usize,
    size: usize,
    centroids_f16: &[u16],
    scope_layer_id: Option<u32>,
    seed: u64,
) -> Digest {
    let mut enc = CanonicalEncoder::new();
    enc.write_u64(dim as u64);
    enc.write_u64(size as u64);
    enc.write_bool(scope_layer_id.is_some());
    enc.write_u32(scope_layer_id.unwrap_or(0));
    enc.write_u64(seed);
    enc.write_u64(centroids_f16.len() as u64);
    for &bits in centroids_f16 {
        enc.write_u32(u32::from(bits));
    }
    enc.finish_domain(VQ_CODEBOOK_DOMAIN)
}

#[inline]
fn nearest_centroid(vec: &[f32], centroids_f32: &[f32], dim: usize, size: usize) -> (usize, f64) {
    let mut best_idx = 0_usize;
    let mut best_dist = f64::INFINITY;
    for c in 0..size {
        let base = c * dim;
        let mut d2 = 0.0_f64;
        for d in 0..dim {
            let diff = f64::from(vec[d]) - f64::from(centroids_f32[base + d]);
            d2 += diff * diff;
        }
        // Strict `<` breaks distance ties deterministically by minimum centroid index.
        if d2 < best_dist {
            best_dist = d2;
            best_idx = c;
        }
    }
    (best_idx, best_dist)
}

fn round_centroids_to_f16(
    src_f32: &[f32],
    dst_f16: &mut [u16],
    dst_f32: &mut [f32],
    ctx: &'static str,
) -> CoreResult<()> {
    for ((&v, bits_slot), f32_slot) in src_f32
        .iter()
        .zip(dst_f16.iter_mut())
        .zip(dst_f32.iter_mut())
    {
        if !v.is_finite() {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                ctx,
                "non-finite centroid produced during VQ training",
            ));
        }
        let bits = canonical_f16_bits(f32_to_f16(v));
        let eff = f16_to_f32(bits);
        if !eff.is_finite() {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                ctx,
                format!("centroid value {v} overflowed FP16 range"),
            ));
        }
        *bits_slot = bits;
        *f32_slot = eff;
    }
    Ok(())
}

/// Trains a deterministic K-axis FP16 VQ codebook using `ChaCha8`-seeded initialization and
/// deterministic Lloyd iterations (`vq.train.v1`, Q13).
///
/// - Rejects empty samples, `samples.len() < dim * codebook_size`, misaligned lengths, or
///   non-finite inputs with [`QuantErrorCode::CodebookInvalid`] (exit 57).
/// - Breaks assignment distance ties strictly by minimum centroid index.
/// - Refills empty clusters with the unclaimed max-squared-error sample breaking ties strictly
///   by lowest source sample index.
/// - Rounds centroids to FP16 on every iteration so training and decode match bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn vq_train(
    samples: &[f32],
    dim: usize,
    codebook_size: usize,
    seed: u64,
    max_iters: usize,
    stop_tol: f32,
    scope_layer_id: Option<u32>,
    cancel: &CancelToken,
) -> CoreResult<VqCodebook> {
    cancel.check(OP_TRAIN)?;
    validate_vq_geometry(dim, codebook_size, OP_TRAIN)?;
    if !stop_tol.is_finite() || stop_tol < 0.0 {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_TRAIN,
            format!("stop_tol ({stop_tol}) must be finite and >= 0"),
        ));
    }
    let min_elems = dim.checked_mul(codebook_size).ok_or_else(|| {
        qerr(
            QuantErrorCode::CodebookInvalid,
            OP_TRAIN,
            "dim * codebook_size overflow",
        )
    })?;
    if samples.is_empty() || !samples.len().is_multiple_of(dim) || samples.len() < min_elems {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_TRAIN,
            format!(
                "samples len {} must be a multiple of dim({dim}) and >= {min_elems}",
                samples.len()
            ),
        ));
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_TRAIN,
            "non-finite input rejected during vq.train.v1",
        ));
    }

    let num_samples = samples.len() / dim;
    // Deterministic ChaCha8 partial Fisher-Yates selection without replacement.
    let mut pool: Vec<usize> = (0..num_samples).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut init_f32 = Vec::with_capacity(min_elems);
    for i in 0..codebook_size {
        let remaining = (num_samples - i) as u64;
        let pick = i + next_bounded_u64(&mut rng, remaining) as usize;
        pool.swap(i, pick);
        let sample_idx = pool[i];
        init_f32.extend_from_slice(&samples[sample_idx * dim..(sample_idx + 1) * dim]);
    }

    let mut centroids_f16 = vec![0_u16; min_elems];
    let mut centroids_f32 = vec![0.0_f32; min_elems];
    round_centroids_to_f16(&init_f32, &mut centroids_f16, &mut centroids_f32, OP_TRAIN)?;

    let mut assignments = vec![0_usize; num_samples];
    let mut sample_errors = vec![0.0_f64; num_samples];
    let mut counts = vec![0_usize; codebook_size];
    let mut sums = vec![0.0_f64; min_elems];
    let mut next_f32_raw = vec![0.0_f32; min_elems];
    let mut next_f16 = vec![0_u16; min_elems];
    let mut next_f32 = vec![0.0_f32; min_elems];
    let mut refill_claimed = vec![false; num_samples];

    for _iter in 0..max_iters {
        cancel.check(OP_TRAIN)?;
        counts.fill(0);
        sums.fill(0.0);

        for s in 0..num_samples {
            if s.is_multiple_of(1024) {
                cancel.check(OP_TRAIN)?;
            }
            let vec = &samples[s * dim..(s + 1) * dim];
            let (best_c, best_d2) = nearest_centroid(vec, &centroids_f32, dim, codebook_size);
            assignments[s] = best_c;
            sample_errors[s] = best_d2;
            counts[best_c] += 1;
            let dst_base = best_c * dim;
            for d in 0..dim {
                sums[dst_base + d] += f64::from(vec[d]);
            }
        }

        refill_claimed.fill(false);
        for (c, &count) in counts.iter().enumerate() {
            let base = c * dim;
            if count > 0 {
                let inv = 1.0_f64 / (count as f64);
                for d in 0..dim {
                    next_f32_raw[base + d] = (sums[base + d] * inv) as f32;
                }
            } else {
                // Empty cluster: deterministically refill with max-squared-error unclaimed sample,
                // breaking ties strictly by lowest source sample index.
                let mut best_s = None;
                let mut best_err = -1.0_f64;
                for s in 0..num_samples {
                    if !refill_claimed[s] && sample_errors[s] > best_err {
                        best_err = sample_errors[s];
                        best_s = Some(s);
                    }
                }
                let chosen_s = best_s.unwrap_or(0);
                refill_claimed[chosen_s] = true;
                next_f32_raw[base..base + dim]
                    .copy_from_slice(&samples[chosen_s * dim..(chosen_s + 1) * dim]);
            }
        }

        round_centroids_to_f16(&next_f32_raw, &mut next_f16, &mut next_f32, OP_TRAIN)?;

        let mut max_shift = 0.0_f32;
        for (&old_v, &new_v) in centroids_f32.iter().zip(next_f32.iter()) {
            max_shift = max_shift.max((new_v - old_v).abs());
        }
        centroids_f16.copy_from_slice(&next_f16);
        centroids_f32.copy_from_slice(&next_f32);
        if max_shift <= stop_tol {
            break;
        }
    }

    VqCodebook::new(dim, codebook_size, centroids_f16, scope_layer_id, seed)
}

/// Assigns each `codebook.dim`-wide subvector to its nearest FP16 centroid index, breaking
/// squared-L2 ties strictly by minimum centroid index (`vq.assign.v1`, Q13).
///
/// Enforces layer scope (`codebook.scope_layer_id == expected_layer_id`); cross-layer
/// mismatch returns [`QuantErrorCode::CodebookInvalid`] (exit 57).
pub fn vq_assign(
    subvectors: &[f32],
    codebook: &VqCodebook,
    expected_layer_id: Option<u32>,
) -> CoreResult<Vec<u16>> {
    codebook.validate(expected_layer_id, OP_ASSIGN)?;
    if subvectors.is_empty() || !subvectors.len().is_multiple_of(codebook.dim) {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_ASSIGN,
            format!(
                "subvectors len {} must be a positive multiple of dim({})",
                subvectors.len(),
                codebook.dim
            ),
        ));
    }
    if subvectors.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_ASSIGN,
            "non-finite subvector element rejected in vq.assign.v1",
        ));
    }

    let centroids_f32 = codebook.centroids_f32()?;
    let num_vecs = subvectors.len() / codebook.dim;
    let mut out = Vec::with_capacity(num_vecs);
    for chunk in subvectors.chunks_exact(codebook.dim) {
        let (best_c, _) = nearest_centroid(chunk, &centroids_f32, codebook.dim, codebook.size);
        out.push(best_c as u16);
    }
    Ok(out)
}

/// Reconstructs `f32` subvectors from `indices` and `codebook` (`vq.gather.v1`, Q13).
///
/// Enforces layer scope and rejects any index `>= codebook.size` with
/// [`QuantErrorCode::CodebookInvalid`] (exit 57).
pub fn vq_gather(
    indices: &[u16],
    codebook: &VqCodebook,
    expected_layer_id: Option<u32>,
) -> CoreResult<Vec<f32>> {
    codebook.validate(expected_layer_id, OP_GATHER)?;
    let centroids_f32 = codebook.centroids_f32()?;
    let out_len = indices.len().checked_mul(codebook.dim).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_GATHER,
            "vq_gather output length overflow",
        )
    })?;
    let mut out = Vec::with_capacity(out_len);
    for (pos, &idx) in indices.iter().enumerate() {
        let idx_usize = usize::from(idx);
        if idx_usize >= codebook.size {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_GATHER,
                format!(
                    "index[{pos}] = {idx} out of range for codebook size {}",
                    codebook.size
                ),
            ));
        }
        let base = idx_usize * codebook.dim;
        out.extend_from_slice(&centroids_f32[base..base + codebook.dim]);
    }
    Ok(out)
}

/// One stage of Residual Vector Quantization (RVQ) owning an independent per-stage codebook
/// and compact LSB0 packed indices (`Q13`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RvqStage {
    pub stage_index: u8,
    pub codebook: VqCodebook,
    pub indices: Vec<u16>,
    pub bits_per_index: u8,
    pub packed_indices: Vec<u8>,
}

impl RvqStage {
    /// Total stage byte footprint: packed index stream + full FP16 codebook bytes.
    #[must_use]
    pub fn payload_bytes(&self) -> u64 {
        (self.packed_indices.len() as u64).saturating_add(self.codebook.codebook_bytes())
    }
}

/// Trains a multi-stage Residual VQ (`num_stages` stages) with independent per-stage codebooks.
#[allow(clippy::too_many_arguments)]
pub fn rvq_train(
    samples: &[f32],
    dim: usize,
    codebook_size: usize,
    num_stages: usize,
    base_seed: u64,
    max_iters: usize,
    stop_tol: f32,
    scope_layer_id: Option<u32>,
    cancel: &CancelToken,
) -> CoreResult<Vec<RvqStage>> {
    cancel.check(OP_TRAIN)?;
    if num_stages == 0 || num_stages > usize::from(u8::MAX) {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_TRAIN,
            format!("rvq num_stages ({num_stages}) must be in 1..=255"),
        ));
    }
    validate_vq_geometry(dim, codebook_size, OP_TRAIN)?;
    let bits_per_index = codebook_size.trailing_zeros() as u8;

    let mut residual = samples.to_vec();
    let mut stages = Vec::with_capacity(num_stages);

    for stage in 0..num_stages {
        cancel.check(OP_TRAIN)?;
        let stage_seed = base_seed.wrapping_add((stage as u64).wrapping_mul(RVQ_SEED_STEP));
        let codebook = vq_train(
            &residual,
            dim,
            codebook_size,
            stage_seed,
            max_iters,
            stop_tol,
            scope_layer_id,
            cancel,
        )?;
        let indices = vq_assign(&residual, &codebook, scope_layer_id)?;
        let recon = vq_gather(&indices, &codebook, scope_layer_id)?;
        for (r, &q) in residual.iter_mut().zip(recon.iter()) {
            *r -= q;
        }
        let codes_u32: Vec<u32> = indices.iter().map(|&i| u32::from(i)).collect();
        let packed_indices = bits_pack_lsb0(&codes_u32, bits_per_index)?;
        stages.push(RvqStage {
            stage_index: (stage + 1) as u8,
            codebook,
            indices,
            bits_per_index,
            packed_indices,
        });
    }

    Ok(stages)
}

/// Reconstructs subvectors by summing independent per-stage RVQ codebook lookups.
///
/// Rejects empty stage lists, non-contiguous stage indices, mismatched lengths/dims,
/// unverified shared codebooks (duplicate codebook digests), cross-layer codebooks, or
/// out-of-range/corrupted packed indices with [`QuantErrorCode::CodebookInvalid`] (exit 57).
pub fn rvq_gather(stages: &[RvqStage], expected_layer_id: Option<u32>) -> CoreResult<Vec<f32>> {
    if stages.is_empty() {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_GATHER,
            "rvq_gather requires at least one RVQ stage",
        ));
    }

    let dim = stages[0].codebook.dim;
    let num_vecs = stages[0].indices.len();
    let out_len = num_vecs.checked_mul(dim).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_GATHER,
            "rvq_gather output length overflow",
        )
    })?;
    let mut acc = vec![0.0_f32; out_len];
    let mut seen_codebooks = BTreeSet::new();

    for (idx, stage) in stages.iter().enumerate() {
        let expected_stage_idx = u8::try_from(idx + 1).map_err(|_| {
            qerr(
                QuantErrorCode::CodebookInvalid,
                OP_GATHER,
                "rvq stage count exceeds 255",
            )
        })?;
        if stage.stage_index != expected_stage_idx {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_GATHER,
                format!(
                    "expected RVQ stage_index {expected_stage_idx}, got {}",
                    stage.stage_index
                ),
            ));
        }
        stage.codebook.validate(expected_layer_id, OP_GATHER)?;
        if stage.codebook.dim != dim || stage.indices.len() != num_vecs {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_GATHER,
                format!(
                    "RVQ stage {} shape mismatch (dim={}, count={}) != ({dim}, {num_vecs})",
                    stage.stage_index,
                    stage.codebook.dim,
                    stage.indices.len()
                ),
            ));
        }
        if !seen_codebooks.insert(stage.codebook.digest) {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_GATHER,
                format!(
                    "unverified shared codebook detected at RVQ stage {}",
                    stage.stage_index
                ),
            ));
        }
        let expected_bits = stage.codebook.size.trailing_zeros() as u8;
        if stage.bits_per_index != expected_bits {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_GATHER,
                format!(
                    "RVQ stage {} bits_per_index {} != expected {expected_bits}",
                    stage.stage_index, stage.bits_per_index
                ),
            ));
        }
        let unpacked = bits_unpack_lsb0(&stage.packed_indices, num_vecs, stage.bits_per_index)?;
        for (pos, (&raw, &expected)) in unpacked.iter().zip(stage.indices.iter()).enumerate() {
            if raw != u32::from(expected) {
                return Err(qerr(
                    QuantErrorCode::CodebookInvalid,
                    OP_GATHER,
                    format!(
                        "RVQ stage {} packed_indices[{pos}] = {raw} != indices[{pos}] = {expected}",
                        stage.stage_index
                    ),
                ));
            }
        }
        let stage_recon = vq_gather(&stage.indices, &stage.codebook, expected_layer_id)?;
        for (dst, &v) in acc.iter_mut().zip(stage_recon.iter()) {
            *dst += v;
        }
    }

    Ok(acc)
}
