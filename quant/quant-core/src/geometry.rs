//! Overflow-safe 64-bit integer geometry arithmetic for block storage and alignment (`Q02`).

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// Computes the checked product of tensor dimensions in `u64`, rejecting zero dims and overflow.
pub fn checked_numel_u64(dims: &[u64]) -> CoreResult<u64> {
    if dims.is_empty() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_numel_u64",
            "tensor rank must be >= 1",
        ));
    }
    let mut prod = 1_u64;
    for &d in dims {
        if d == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "checked_numel_u64",
                "tensor dimension must be >= 1",
            ));
        }
        prod = prod.checked_mul(d).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "checked_numel_u64",
                "dimension product u64 overflow",
            )
        })?;
    }
    Ok(prod)
}

/// Computes `ceil(cols / group_size)` safely.
pub fn checked_groups_per_row(cols: u64, group_size: u64) -> CoreResult<u64> {
    if cols == 0 || group_size == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_groups_per_row",
            "cols and group_size must be non-zero",
        ));
    }
    Ok(cols.div_ceil(group_size))
}

/// Computes `ceil(group_elems * bits_per_elem / 8)` safely.
pub fn checked_group_code_bytes(group_elems: u64, bits_per_elem: u64) -> CoreResult<u64> {
    if group_elems == 0 || bits_per_elem == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_group_code_bytes",
            "group_elems and bits_per_elem must be non-zero",
        ));
    }
    let total_bits = group_elems.checked_mul(bits_per_elem).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_group_code_bytes",
            "bit count u64 overflow",
        )
    })?;
    Ok(total_bits.div_ceil(8))
}

/// Computes total matrix byte storage for `rows * ceil(cols / group_size) * bytes_per_group`.
pub fn checked_matrix_storage_bytes(
    rows: u64,
    cols: u64,
    group_size: u64,
    bytes_per_group: u64,
) -> CoreResult<u64> {
    if rows == 0 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_matrix_storage_bytes",
            "rows must be non-zero",
        ));
    }
    let groups_per_row = checked_groups_per_row(cols, group_size)?;
    let total_groups = rows.checked_mul(groups_per_row).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_matrix_storage_bytes",
            "total group count u64 overflow",
        )
    })?;
    total_groups.checked_mul(bytes_per_group).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_matrix_storage_bytes",
            "total storage byte count u64 overflow",
        )
    })
}

/// Aligns `offset` upward to a power-of-two `alignment`, failing on invalid alignment or overflow.
pub fn checked_align_up(offset: u64, alignment: u64) -> CoreResult<u64> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_align_up",
            format!("alignment {alignment} must be a non-zero power of two"),
        ));
    }
    let mask = alignment - 1;
    let added = offset.checked_add(mask).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_align_up",
            "alignment addition u64 overflow",
        )
    })?;
    Ok(added & !mask)
}

/// Validates `offset + len <= limit` with overflow checks.
pub fn checked_span_end(offset: u64, len: u64, limit: u64) -> CoreResult<u64> {
    let end = offset.checked_add(len).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_span_end",
            "segment offset + len u64 overflow",
        )
    })?;
    if end > limit {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "checked_span_end",
            format!("segment end {end} exceeds shard limit {limit}"),
        ));
    }
    Ok(end)
}
