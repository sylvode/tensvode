//! Per-512-group `u32` prefix `popcnt` rank indexing and `O(1)` sparse group lookup (`Q12`).

use tensvode_quant_core::{CoreError, CoreResult, QuantErrorCode};

/// Number of logical groups spanned by one `popcnt_rank_512` `u32` prefix-rank checkpoint.
pub const RANK_STRIDE_GROUPS: usize = 512;

/// Number of bitmap bytes spanned by one `popcnt_rank_512` checkpoint (`512 / 8 = 64`).
pub const RANK_STRIDE_BYTES: usize = RANK_STRIDE_GROUPS / 8;

const OP_RANK: &str = "residual.rank_512";

fn qerr(code: QuantErrorCode, ctx: &'static str, detail: impl Into<String>) -> CoreError {
    CoreError::quant(code, ctx, detail)
}

/// Computes the exact auxiliary index overhead (`bitmap + popcnt_rank_512`) in bytes for
/// `total_groups` without allocating bitmap buffers (overflow-checked for 4B+ group ledgers).
pub fn expected_auxiliary_index_bytes(total_groups: u64) -> CoreResult<u64> {
    let bitmap_bytes = total_groups.div_ceil(8);
    let rank_entries = total_groups.div_ceil(RANK_STRIDE_GROUPS as u64);
    let rank_bytes = rank_entries.checked_mul(4).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_RANK,
            "popcnt_rank_512 byte length u64 overflow",
        )
    })?;
    bitmap_bytes.checked_add(rank_bytes).ok_or_else(|| {
        qerr(
            QuantErrorCode::BlockGeometry,
            OP_RANK,
            "auxiliary index byte length u64 overflow",
        )
    })
}

fn validate_bitmap_geometry(
    bitmap: &[u8],
    total_groups: usize,
    ctx: &'static str,
) -> CoreResult<()> {
    let expected_bytes = total_groups.div_ceil(8);
    if bitmap.len() != expected_bytes {
        return Err(qerr(
            QuantErrorCode::ResidualChainBroken,
            ctx,
            format!(
                "group_bitmap length {} != expected {expected_bytes} for total_groups={total_groups}",
                bitmap.len()
            ),
        ));
    }
    let rem_bits = total_groups % 8;
    if rem_bits != 0
        && let Some(&last) = bitmap.last()
    {
        let tail_mask = !((1_u8 << rem_bits) - 1);
        if (last & tail_mask) != 0 {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                ctx,
                format!(
                    "dirty non-zero trailing padding bits in group_bitmap final byte 0x{last:02x}"
                ),
            ));
        }
    }
    Ok(())
}

/// Builds the per-512-group `u32` exclusive prefix `popcnt` rank table for `bitmap` (LSB0).
///
/// Rejects wrong `bitmap.len()` or non-zero trailing bitmap padding bits with
/// [`QuantErrorCode::ResidualChainBroken`] (exit 56).
pub fn build_popcnt_rank_512(bitmap: &[u8], total_groups: usize) -> CoreResult<Vec<u32>> {
    validate_bitmap_geometry(bitmap, total_groups, OP_RANK)?;
    let num_chunks = total_groups.div_ceil(RANK_STRIDE_GROUPS);
    let mut rank_512 = Vec::with_capacity(num_chunks);
    let mut running: u64 = 0;

    for chunk_idx in 0..num_chunks {
        let prefix = u32::try_from(running).map_err(|_| {
            qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_RANK,
                "active group prefix popcount exceeded u32::MAX",
            )
        })?;
        rank_512.push(prefix);

        let byte_start = chunk_idx * RANK_STRIDE_BYTES;
        let byte_end = (byte_start + RANK_STRIDE_BYTES).min(bitmap.len());
        let mut chunk_ones: u64 = 0;
        for &b in &bitmap[byte_start..byte_end] {
            chunk_ones += u64::from(b.count_ones());
        }
        running = running.checked_add(chunk_ones).ok_or_else(|| {
            qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_RANK,
                "active group popcount overflow",
            )
        })?;
    }

    Ok(rank_512)
}

/// Verifies `bitmap` geometry, trailing zero bits, and every `popcnt_rank_512` entry,
/// returning the exact total number of active groups.
pub fn verify_popcnt_rank_512(
    bitmap: &[u8],
    rank_512: &[u32],
    total_groups: usize,
) -> CoreResult<usize> {
    validate_bitmap_geometry(bitmap, total_groups, OP_RANK)?;
    let num_chunks = total_groups.div_ceil(RANK_STRIDE_GROUPS);
    if rank_512.len() != num_chunks {
        return Err(qerr(
            QuantErrorCode::ResidualChainBroken,
            OP_RANK,
            format!(
                "popcnt_rank_512 length {} != expected {num_chunks} for total_groups={total_groups}",
                rank_512.len()
            ),
        ));
    }

    let mut running: u64 = 0;
    for (chunk_idx, &recorded) in rank_512.iter().enumerate() {
        let expected = u32::try_from(running).map_err(|_| {
            qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_RANK,
                "active group prefix popcount exceeded u32::MAX",
            )
        })?;
        if recorded != expected {
            return Err(qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_RANK,
                format!(
                    "popcnt_rank_512[{chunk_idx}] = {recorded} != exact prefix popcount {expected}"
                ),
            ));
        }
        let byte_start = chunk_idx * RANK_STRIDE_BYTES;
        let byte_end = (byte_start + RANK_STRIDE_BYTES).min(bitmap.len());
        let mut chunk_ones: u64 = 0;
        for &b in &bitmap[byte_start..byte_end] {
            chunk_ones += u64::from(b.count_ones());
        }
        running = running.checked_add(chunk_ones).ok_or_else(|| {
            qerr(
                QuantErrorCode::ResidualChainBroken,
                OP_RANK,
                "active group popcount overflow",
            )
        })?;
    }

    usize::try_from(running).map_err(|_| {
        qerr(
            QuantErrorCode::ResidualChainBroken,
            OP_RANK,
            "active group count exceeds usize",
        )
    })
}

/// Pure `O(1)` sparse group slot lookup assuming `bitmap` and `rank_512` were already validated.
#[inline]
pub(crate) fn lookup_sparse_group_slot_validated(
    bitmap: &[u8],
    rank_512: &[u32],
    group_idx: usize,
) -> Option<usize> {
    let byte_idx = group_idx / 8;
    let bit_idx = group_idx % 8;
    let target_byte = bitmap[byte_idx];
    if ((target_byte >> bit_idx) & 1) == 0 {
        return None;
    }

    let chunk_idx = group_idx / RANK_STRIDE_GROUPS;
    let chunk_byte_start = chunk_idx * RANK_STRIDE_BYTES;
    let mut slot = rank_512[chunk_idx] as usize;
    for &b in &bitmap[chunk_byte_start..byte_idx] {
        slot += b.count_ones() as usize;
    }
    let low_mask = (1_u8 << bit_idx) - 1;
    slot += (target_byte & low_mask).count_ones() as usize;
    Some(slot)
}

/// Looks up the dense active-group slot index for `group_idx` using `popcnt_rank_512`.
///
/// Validates trailing bitmap padding bits and `rank_512` exact prefix popcounts; any mismatch
/// returns [`QuantErrorCode::ResidualChainBroken`] (exit 56).
pub fn lookup_sparse_group_slot(
    bitmap: &[u8],
    rank_512: &[u32],
    total_groups: usize,
    group_idx: usize,
) -> CoreResult<Option<usize>> {
    verify_popcnt_rank_512(bitmap, rank_512, total_groups)?;
    if group_idx >= total_groups {
        return Err(qerr(
            QuantErrorCode::BlockGeometry,
            OP_RANK,
            format!("group_idx {group_idx} >= total_groups {total_groups}"),
        ));
    }
    Ok(lookup_sparse_group_slot_validated(
        bitmap, rank_512, group_idx,
    ))
}
