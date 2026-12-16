//! 2D output-row pairing vector codec (`tv.ds_pair_v1`, `vq.pair_pack.v1`, `Q53`, `DS.6`).
//!
//! Adjacent output rows `(2p, 2p+1)` at the same input column `k` share one `b`-bit index
//! (`b in 1..=9`, stored as `u16` — never truncated to `u8` for `b == 9`) referencing a
//! per-matrix `2^b × 2` FP16 codebook, multiplied by independent per-row FP16 scales.

use crate::{canonical_f16_bits, next_bounded_u64};
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;
use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_quant_codec::{bits_pack_lsb0, bits_unpack_lsb0};
use tensvode_quant_core::{
    CancelToken, CanonicalEncoder, CoreError, CoreResult, Digest, QuantErrorCode,
};

/// Domain tag for canonical `OutPairMatrix` digests (`TVQ1:out_pair`).
pub const OUT_PAIR_DOMAIN: &str = "out_pair";

const OP_PAIR_PACK: &str = "vq.pair_pack.v1";

fn qerr(code: QuantErrorCode, ctx: &'static str, detail: impl Into<String>) -> CoreError {
    CoreError::quant(code, ctx, detail)
}

fn validate_bits_per_pair(bits_per_pair: u8) -> CoreResult<usize> {
    if !(1..=9).contains(&bits_per_pair) {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_PAIR_PACK,
            format!("OutPair bits_per_pair must be in 1..=9, got {bits_per_pair}"),
        ));
    }
    Ok(1_usize << usize::from(bits_per_pair))
}

fn validate_row_scale_f16(scale_bits: u16) -> CoreResult<f32> {
    if scale_bits == 0x8000 {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_PAIR_PACK,
            "negative-zero FP16 row scale (0x8000) is forbidden",
        ));
    }
    if (scale_bits & 0x8000) != 0 {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_PAIR_PACK,
            format!("negative FP16 row scale (0x{scale_bits:04x}) is forbidden"),
        ));
    }
    let val = f16_to_f32(scale_bits);
    if !val.is_finite() {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_PAIR_PACK,
            format!("non-finite FP16 row scale (0x{scale_bits:04x}) is forbidden"),
        ));
    }
    Ok(val)
}

fn decode_codebook_2d(
    codebook_f16: &[[u16; 2]],
    expected_entries: usize,
) -> CoreResult<Vec<[f32; 2]>> {
    if codebook_f16.is_empty() || codebook_f16.len() != expected_entries {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_PAIR_PACK,
            format!(
                "OutPair codebook len {} != expected 2^b = {expected_entries}",
                codebook_f16.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(expected_entries);
    for (idx, &[b0, b1]) in codebook_f16.iter().enumerate() {
        let c0 = f16_to_f32(b0);
        let c1 = f16_to_f32(b1);
        if !c0.is_finite() || !c1.is_finite() {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_PAIR_PACK,
                format!("non-finite FP16 centroid [0x{b0:04x}, 0x{b1:04x}] at index {idx}"),
            ));
        }
        out.push([c0, c1]);
    }
    Ok(out)
}

/// Computes exact `OutPair` payload byte footprint in `u64`:
/// `ceil(ceil(N / 2) * K * b / 8) + 2 * N + 4 * (1 << b)` using overflow-checked arithmetic.
pub fn exact_payload_bytes_u64(rows: u64, cols: u64, bits_per_pair: u8) -> CoreResult<u64> {
    if rows == 0 || cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair rows and cols must be >= 1",
        ));
    }
    let _ = validate_bits_per_pair(bits_per_pair)?;
    let pair_rows = rows.div_ceil(2);
    let num_pairs = pair_rows.checked_mul(cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair pair count u64 overflow",
        )
    })?;
    let total_bits = num_pairs
        .checked_mul(u64::from(bits_per_pair))
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_PAIR_PACK,
                "OutPair total packed bits u64 overflow",
            )
        })?;
    let packed_bytes = total_bits.div_ceil(8);
    let scale_bytes = rows.checked_mul(2).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair row scale bytes u64 overflow",
        )
    })?;
    let codebook_bytes = (1_u64 << u32::from(bits_per_pair)) * 4;
    packed_bytes
        .checked_add(scale_bytes)
        .and_then(|v| v.checked_add(codebook_bytes))
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_PAIR_PACK,
                "OutPair total payload bytes u64 overflow",
            )
        })
}

/// Computes exact `OutPair` payload bytes for `(rows, cols, bits_per_pair)`.
pub fn exact_payload_bytes(rows: usize, cols: usize, bits_per_pair: u8) -> CoreResult<u64> {
    exact_payload_bytes_u64(rows as u64, cols as u64, bits_per_pair)
}

/// Packed `tv.ds_pair_v1` 2D output-row paired matrix (`N × K`, `b in 1..=9`).
///
/// Pair indices are ordered pair-row-major `[pair_p, col_k]` for `p in 0..ceil(N/2)` and
/// `k in 0..K`. When `N` is odd, the final pair's dummy second row is masked out on decode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutPairMatrix {
    pub rows: usize,
    pub cols: usize,
    pub bits_per_pair: u8,
    pub row_scales_f16: Vec<u16>,
    pub codebook_f16: Vec<[u16; 2]>,
    pub packed_indices: Vec<u8>,
}

impl OutPairMatrix {
    /// Returns the exact payload byte count (`packed_indices + 2*N + 4*2^b`).
    pub fn payload_bytes(&self) -> CoreResult<u64> {
        exact_payload_bytes(self.rows, self.cols, self.bits_per_pair)
    }

    /// Computes a canonical `TVQ1:out_pair` digest over all fields of this matrix.
    #[must_use]
    pub fn digest(&self) -> Digest {
        let mut enc = CanonicalEncoder::new();
        enc.write_u64(self.rows as u64);
        enc.write_u64(self.cols as u64);
        enc.write_u8(self.bits_per_pair);
        enc.write_u64(self.row_scales_f16.len() as u64);
        for &s in &self.row_scales_f16 {
            enc.write_u32(u32::from(s));
        }
        enc.write_u64(self.codebook_f16.len() as u64);
        for &[c0, c1] in &self.codebook_f16 {
            enc.write_u32(u32::from(c0));
            enc.write_u32(u32::from(c1));
        }
        enc.write_bytes(&self.packed_indices);
        enc.finish_domain(OUT_PAIR_DOMAIN)
    }
}

/// Validates and packs `OutPair` components into a tight LSB0 [`OutPairMatrix`] (`vq.pair_pack.v1`, Q53).
///
/// Indices are `u16` values in `0..(1 << bits_per_pair)` ordered `[pair_p * cols + col_k]`.
/// `bits_per_pair == 9` preserves all 9 bits (`0..=511`) without `u8` truncation.
pub fn pack_out_pair(
    rows: usize,
    cols: usize,
    bits_per_pair: u8,
    indices: &[u16],
    row_scales_f16: &[u16],
    codebook_f16: &[[u16; 2]],
) -> CoreResult<OutPairMatrix> {
    if rows == 0 || cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair rows and cols must be >= 1",
        ));
    }
    let codebook_size = validate_bits_per_pair(bits_per_pair)?;
    let _ = decode_codebook_2d(codebook_f16, codebook_size)?;

    if row_scales_f16.len() != rows {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            format!("row_scales_f16 len {} != rows {rows}", row_scales_f16.len()),
        ));
    }
    for &s in row_scales_f16 {
        let _ = validate_row_scale_f16(s)?;
    }

    let pair_rows = rows.div_ceil(2);
    let expected_indices = pair_rows.checked_mul(cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair pair count overflow",
        )
    })?;
    if indices.len() != expected_indices {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            format!(
                "indices len {} != ceil(rows/2)({pair_rows}) * cols({cols}) = {expected_indices}",
                indices.len()
            ),
        ));
    }

    let mut codes_u32 = Vec::with_capacity(expected_indices);
    for (pos, &idx) in indices.iter().enumerate() {
        if usize::from(idx) >= codebook_size {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_PAIR_PACK,
                format!("OutPair index[{pos}] = {idx} >= codebook size {codebook_size}"),
            ));
        }
        codes_u32.push(u32::from(idx));
    }

    let packed_indices = bits_pack_lsb0(&codes_u32, bits_per_pair)?;
    Ok(OutPairMatrix {
        rows,
        cols,
        bits_per_pair,
        row_scales_f16: row_scales_f16.to_vec(),
        codebook_f16: codebook_f16.to_vec(),
        packed_indices,
    })
}

/// Validates and unpacks the tight LSB0 `u16` pair indices from an [`OutPairMatrix`].
///
/// Rejects dirty non-zero trailing padding bits with [`QuantErrorCode::BlockGeometry`] (exit 52)
/// and rejects 8-bit truncated streams for `b == 9` with [`QuantErrorCode::CodebookInvalid`] (exit 57).
pub fn unpack_out_pair_indices(mat: &OutPairMatrix) -> CoreResult<Vec<u16>> {
    if mat.rows == 0 || mat.cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair rows and cols must be >= 1",
        ));
    }
    let codebook_size = validate_bits_per_pair(mat.bits_per_pair)?;
    let _ = decode_codebook_2d(&mat.codebook_f16, codebook_size)?;
    let pair_rows = mat.rows.div_ceil(2);
    let expected_indices = pair_rows.checked_mul(mat.cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair pair count overflow",
        )
    })?;
    let expected_bits = expected_indices
        .checked_mul(usize::from(mat.bits_per_pair))
        .ok_or_else(|| {
            qerr(
                QuantErrorCode::BlockGeometry,
                OP_PAIR_PACK,
                "OutPair total bit count overflow",
            )
        })?;
    let expected_bytes = expected_bits.div_ceil(8);
    if mat.bits_per_pair == 9
        && mat.packed_indices.len() == expected_indices
        && mat.packed_indices.len() != expected_bytes
    {
        return Err(qerr(
            QuantErrorCode::CodebookInvalid,
            OP_PAIR_PACK,
            format!(
                "OutPair b=9 stream has {} bytes (looks truncated to u8); expected {expected_bytes} bytes",
                mat.packed_indices.len()
            ),
        ));
    }

    let raw = bits_unpack_lsb0(&mat.packed_indices, expected_indices, mat.bits_per_pair)?;
    Ok(raw.into_iter().map(|v| v as u16).collect())
}

/// Decodes an [`OutPairMatrix`] back into `[rows, cols]` row-major `f32`, masking out the
/// padded dummy row whenever `rows` is odd (`Q53`).
pub fn decode_out_pair(mat: &OutPairMatrix) -> CoreResult<Vec<f32>> {
    if mat.rows == 0 || mat.cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair rows and cols must be >= 1",
        ));
    }
    let codebook_size = validate_bits_per_pair(mat.bits_per_pair)?;
    let codebook_f32 = decode_codebook_2d(&mat.codebook_f16, codebook_size)?;
    if mat.row_scales_f16.len() != mat.rows {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            format!(
                "row_scales_f16 len {} != rows {}",
                mat.row_scales_f16.len(),
                mat.rows
            ),
        ));
    }
    let mut scales_f32 = Vec::with_capacity(mat.rows);
    for &s in &mat.row_scales_f16 {
        scales_f32.push(validate_row_scale_f16(s)?);
    }

    let indices = unpack_out_pair_indices(mat)?;
    let out_len = mat.rows.checked_mul(mat.cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair output element count overflow",
        )
    })?;
    let mut out = vec![0.0_f32; out_len];
    let pair_rows = mat.rows.div_ceil(2);

    for p in 0..pair_rows {
        let r0 = p * 2;
        let r1 = r0 + 1;
        let s0 = scales_f32[r0];
        let s1 = if r1 < mat.rows {
            Some(scales_f32[r1])
        } else {
            None
        };
        let pair_base = p * mat.cols;
        let row0_base = r0 * mat.cols;
        for k in 0..mat.cols {
            let code_idx = usize::from(indices[pair_base + k]);
            let [c0, c1] = codebook_f32[code_idx];
            let v0 = s0 * c0;
            if !v0.is_finite() {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    OP_PAIR_PACK,
                    format!("non-finite decoded OutPair weight at ({r0}, {k})"),
                ));
            }
            out[row0_base + k] = v0;
            if let Some(s1_val) = s1 {
                let v1 = s1_val * c1;
                if !v1.is_finite() {
                    return Err(qerr(
                        QuantErrorCode::ScaleUnderflowOrNan,
                        OP_PAIR_PACK,
                        format!("non-finite decoded OutPair weight at ({r1}, {k})"),
                    ));
                }
                out[r1 * mat.cols + k] = v1;
            }
        }
    }

    Ok(out)
}

#[inline]
fn nearest_pair_centroid(pair: [f32; 2], has_row1: bool, centroids: &[[f32; 2]]) -> (usize, f64) {
    let mut best_idx = 0_usize;
    let mut best_dist = f64::INFINITY;
    for (c, &[c0, c1]) in centroids.iter().enumerate() {
        let d0 = f64::from(pair[0]) - f64::from(c0);
        let d2 = if has_row1 {
            let d1 = f64::from(pair[1]) - f64::from(c1);
            d0 * d0 + d1 * d1
        } else {
            d0 * d0
        };
        if d2 < best_dist {
            best_dist = d2;
            best_idx = c;
        }
    }
    (best_idx, best_dist)
}

fn round_pair_centroids_f16(
    raw: &[[f32; 2]],
    dst_f16: &mut [[u16; 2]],
    dst_f32: &mut [[f32; 2]],
) -> CoreResult<()> {
    for ((&[v0, v1], bits_slot), f32_slot) in
        raw.iter().zip(dst_f16.iter_mut()).zip(dst_f32.iter_mut())
    {
        if !v0.is_finite() || !v1.is_finite() {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_PAIR_PACK,
                "non-finite 2D centroid during OutPair training",
            ));
        }
        let b0 = canonical_f16_bits(f32_to_f16(v0));
        let b1 = canonical_f16_bits(f32_to_f16(v1));
        let e0 = f16_to_f32(b0);
        let e1 = f16_to_f32(b1);
        if !e0.is_finite() || !e1.is_finite() {
            return Err(qerr(
                QuantErrorCode::CodebookInvalid,
                OP_PAIR_PACK,
                format!("2D centroid [{v0}, {v1}] overflowed FP16 range"),
            ));
        }
        *bits_slot = [b0, b1];
        *f32_slot = [e0, e1];
    }
    Ok(())
}

/// Trains a `tv.ds_pair_v1` [`OutPairMatrix`] from row-major `weights[rows, cols]` (`Q53`).
///
/// 1. Computes per-row RMS scale narrowed to FP16 and read back (`FP16` store-then-read).
/// 2. Forms normalized 2D pairs `(w[2p, k] / s[2p], w[2p+1, k] / s[2p+1])` (padding a dummy
///    zero row when `rows` is odd, excluded from pair error on the trailing row).
/// 3. Trains `2^bits_per_pair` FP16 2D centroids deterministically via `ChaCha8` + Lloyd
///    iterations and packs tight LSB0 `b`-bit `u16` indices.
pub fn train_out_pair_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    bits_per_pair: u8,
    seed: u64,
    max_iters: usize,
    cancel: &CancelToken,
) -> CoreResult<OutPairMatrix> {
    cancel.check(OP_PAIR_PACK)?;
    if rows == 0 || cols == 0 {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair rows and cols must be >= 1",
        ));
    }
    let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair matrix element count overflow",
        )
    })?;
    if weights.len() != expected_elems {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            format!("weights len {} != expected {expected_elems}", weights.len()),
        ));
    }
    let codebook_size = validate_bits_per_pair(bits_per_pair)?;
    if weights.iter().any(|v| !v.is_finite()) {
        return Err(qerr(
            QuantErrorCode::ScaleUnderflowOrNan,
            OP_PAIR_PACK,
            "non-finite weight rejected during train_out_pair_matrix",
        ));
    }

    // 1. Per-row RMS scale with FP16 store-then-read.
    let mut row_scales_f16 = Vec::with_capacity(rows);
    let mut row_scales_eff = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        let mut sum_sq = 0.0_f64;
        for &v in row {
            let fv = f64::from(v);
            sum_sq += fv * fv;
        }
        if sum_sq == 0.0 {
            row_scales_f16.push(0x0000_u16);
            row_scales_eff.push(0.0_f32);
        } else {
            let rms = (sum_sq / (cols as f64)).sqrt() as f32;
            let s_bits = canonical_f16_bits(f32_to_f16(rms));
            let s_eff = validate_row_scale_f16(s_bits)?;
            if s_eff == 0.0 {
                return Err(qerr(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    OP_PAIR_PACK,
                    format!("non-zero row {r} RMS scale {rms:e} underflowed FP16 to 0"),
                ));
            }
            row_scales_f16.push(s_bits);
            row_scales_eff.push(s_eff);
        }
    }

    // 2. Build normalized 2D training pairs ordered [pair_p * cols + col_k].
    let pair_rows = rows.div_ceil(2);
    let num_pairs = pair_rows.checked_mul(cols).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_PAIR_PACK,
            "OutPair pair count overflow",
        )
    })?;
    let mut pairs = Vec::with_capacity(num_pairs);
    let mut pair_has_row1 = Vec::with_capacity(num_pairs);
    for p in 0..pair_rows {
        let r0 = p * 2;
        let r1 = r0 + 1;
        let has_r1 = r1 < rows;
        let s0 = row_scales_eff[r0];
        let s1 = if has_r1 { row_scales_eff[r1] } else { 0.0_f32 };
        for k in 0..cols {
            let v0 = if s0 > 0.0 {
                weights[r0 * cols + k] / s0
            } else {
                0.0_f32
            };
            let v1 = if has_r1 && s1 > 0.0 {
                weights[r1 * cols + k] / s1
            } else {
                0.0_f32
            };
            pairs.push([v0, v1]);
            pair_has_row1.push(has_r1);
        }
    }

    // 3. Deterministic ChaCha8 initialization of 2^b 2D centroids.
    let mut init_raw = vec![[0.0_f32; 2]; codebook_size];
    if num_pairs >= codebook_size {
        let mut pool: Vec<usize> = (0..num_pairs).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for c in 0..codebook_size {
            let rem = (num_pairs - c) as u64;
            let pick = c + next_bounded_u64(&mut rng, rem) as usize;
            pool.swap(c, pick);
            init_raw[c] = pairs[pool[c]];
        }
    } else {
        for (c, &pair) in pairs.iter().enumerate() {
            init_raw[c] = pair;
        }
    }

    let mut codebook_f16 = vec![[0_u16; 2]; codebook_size];
    let mut codebook_f32 = vec![[0.0_f32; 2]; codebook_size];
    round_pair_centroids_f16(&init_raw, &mut codebook_f16, &mut codebook_f32)?;

    let mut counts0 = vec![0_usize; codebook_size];
    let mut counts1 = vec![0_usize; codebook_size];
    let mut sums = vec![[0.0_f64; 2]; codebook_size];
    let mut pair_errors = vec![0.0_f64; num_pairs];
    let mut next_raw = vec![[0.0_f32; 2]; codebook_size];
    let mut next_f16 = vec![[0_u16; 2]; codebook_size];
    let mut next_f32 = vec![[0.0_f32; 2]; codebook_size];
    let mut claimed = vec![false; num_pairs];

    for _iter in 0..max_iters {
        cancel.check(OP_PAIR_PACK)?;
        counts0.fill(0);
        counts1.fill(0);
        sums.fill([0.0, 0.0]);

        for idx in 0..num_pairs {
            if idx.is_multiple_of(1024) {
                cancel.check(OP_PAIR_PACK)?;
            }
            let (best_c, best_d2) =
                nearest_pair_centroid(pairs[idx], pair_has_row1[idx], &codebook_f32);
            pair_errors[idx] = best_d2;
            counts0[best_c] += 1;
            sums[best_c][0] += f64::from(pairs[idx][0]);
            if pair_has_row1[idx] {
                counts1[best_c] += 1;
                sums[best_c][1] += f64::from(pairs[idx][1]);
            }
        }

        claimed.fill(false);
        for c in 0..codebook_size {
            if counts0[c] > 0 {
                let m0 = (sums[c][0] / (counts0[c] as f64)) as f32;
                let m1 = if counts1[c] > 0 {
                    (sums[c][1] / (counts1[c] as f64)) as f32
                } else {
                    0.0_f32
                };
                next_raw[c] = [m0, m1];
            } else {
                let mut best_p = None;
                let mut best_err = 0.0_f64;
                for p_idx in 0..num_pairs {
                    if !claimed[p_idx] && pair_errors[p_idx] > best_err {
                        best_err = pair_errors[p_idx];
                        best_p = Some(p_idx);
                    }
                }
                if let Some(chosen) = best_p {
                    claimed[chosen] = true;
                    next_raw[c] = pairs[chosen];
                } else {
                    next_raw[c] = codebook_f32[c];
                }
            }
        }

        round_pair_centroids_f16(&next_raw, &mut next_f16, &mut next_f32)?;
        let changed = next_f16 != codebook_f16;
        codebook_f16.copy_from_slice(&next_f16);
        codebook_f32.copy_from_slice(&next_f32);
        if !changed {
            break;
        }
    }

    // Final deterministic assignment against the exact stored FP16 codebook.
    let mut indices = Vec::with_capacity(num_pairs);
    for idx in 0..num_pairs {
        let (best_c, _) = nearest_pair_centroid(pairs[idx], pair_has_row1[idx], &codebook_f32);
        indices.push(best_c as u16);
    }

    pack_out_pair(
        rows,
        cols,
        bits_per_pair,
        &indices,
        &row_scales_f16,
        &codebook_f16,
    )
}
