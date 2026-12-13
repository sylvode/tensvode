//! `tensvode-loader-layout` — Load-time staging copy into aligned buffers, hardware tile repacking with cost ledger,
//! and prepacked variant (`TVPK` magic) loader without polluting standard SafeTensors files.

use tensvode_backend_buffer::ManagedBuffer;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{AllocationId, ByteSize, DeviceId, IsolationDomainId};

pub const PREPACK_MAGIC: &[u8; 4] = b"TVPK";
pub const PREPACK_FORMAT_VERSION: u32 = 1;

/// Quantitative ledger recording load-time staging & layout transformation cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutRestageLedger {
    pub source_bytes: usize,
    pub staged_aligned_bytes: usize,
    pub padding_bytes: usize,
    pub tile_repacked_tensors: usize,
}

/// Copies `raw` into a zero-padded `ManagedBuffer` rounded up to `min_align` (e.g., 64B cache line or 4096B page).
pub fn stage_into_aligned_buffer(
    id: AllocationId,
    device: DeviceId,
    generation: u32,
    domain: IsolationDomainId,
    raw: &[u8],
) -> CoreResult<(ManagedBuffer, usize)> {
    stage_into_custom_aligned_buffer(id, device, generation, domain, raw, 64)
        .map(|(buf, ledger)| (buf, ledger.source_bytes))
}

pub fn stage_into_custom_aligned_buffer(
    id: AllocationId,
    device: DeviceId,
    generation: u32,
    domain: IsolationDomainId,
    raw: &[u8],
    min_align: usize,
) -> CoreResult<(ManagedBuffer, LayoutRestageLedger)> {
    if min_align == 0 || !min_align.is_power_of_two() {
        return Err(CoreError::Config(
            "staging buffer alignment must be a power of two",
        ));
    }
    let padded_len = if raw.is_empty() {
        0
    } else {
        raw.len()
            .checked_add(min_align - 1)
            .ok_or(CoreError::InvalidLayout("staging alignment overflow"))?
            & !(min_align - 1)
    };
    let mut buf =
        ManagedBuffer::allocate_zeroed(id, device, generation, domain, ByteSize(padded_len));
    if !raw.is_empty() {
        let mut guard = buf.try_borrow_write()?;
        guard.as_bytes_mut()[..raw.len()].copy_from_slice(raw);
    }
    Ok((
        buf,
        LayoutRestageLedger {
            source_bytes: raw.len(),
            staged_aligned_bytes: padded_len,
            padding_bytes: padded_len - raw.len(),
            tile_repacked_tensors: 0,
        },
    ))
}

/// Repacks a row-major `[rows, cols]` `f32` matrix into `(tile_r, tile_c)` hardware micro-panels (zero-padded at boundaries).
pub fn repack_f32_into_tiles(
    src: &[f32],
    rows: usize,
    cols: usize,
    tile_r: usize,
    tile_c: usize,
) -> CoreResult<(Vec<f32>, usize, usize)> {
    if tile_r == 0 || tile_c == 0 || src.len() != rows.saturating_mul(cols) {
        return Err(CoreError::InvalidLayout(
            "repack_f32_into_tiles invalid dimensions",
        ));
    }
    let padded_r = rows.div_ceil(tile_r) * tile_r;
    let padded_c = cols.div_ceil(tile_c) * tile_c;
    let tiles_c = padded_c / tile_c;
    let mut dst = vec![0.0_f32; padded_r * padded_c];

    for r in 0..rows {
        let tr = r / tile_r;
        let ir = r % tile_r;
        for c in 0..cols {
            let tc = c / tile_c;
            let ic = c % tile_c;
            let tile_idx = tr * tiles_c + tc;
            let dst_off = tile_idx * (tile_r * tile_c) + ir * tile_c + ic;
            dst[dst_off] = src[r * cols + c];
        }
    }
    Ok((dst, padded_r, padded_c))
}

/// Header of a prepacked hardware-accelerated artifact variant (`export-layout` -> `loader-layout`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepackedVariantHeader {
    pub format_version: u32,
    pub target_arch_tag: String,
    pub page_align: u32,
    pub tile_m: u16,
    pub tile_n: u16,
    pub payload_offset: usize,
    pub payload_len: usize,
}

/// Parses and validates a `TVPK` prepacked layout container against the active `expected_arch_tag`.
pub fn parse_prepacked_variant<'a>(
    raw: &'a [u8],
    expected_arch_tag: &str,
) -> CoreResult<(PrepackedVariantHeader, &'a [u8])> {
    if raw.len() < 24 || &raw[0..4] != PREPACK_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "missing TVPK prepacked layout magic",
        ));
    }
    let format_version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if format_version != PREPACK_FORMAT_VERSION {
        return Err(CoreError::Unsupported(
            "prepacked layout format_version mismatch; fallback to standard SafeTensors",
        ));
    }
    let page_align = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let tile_m = u16::from_le_bytes([raw[12], raw[13]]);
    let tile_n = u16::from_le_bytes([raw[14], raw[15]]);
    let tag_len = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
    let payload_len = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]) as usize;

    if tag_len == 0 || tag_len > 128 {
        return Err(CoreError::ArtifactCorrupted(
            "invalid arch_tag length in TVPK header",
        ));
    }
    let header_end = 24_usize
        .checked_add(tag_len)
        .ok_or(CoreError::ArtifactCorrupted("TVPK header offset overflow"))?;
    if header_end > raw.len() {
        return Err(CoreError::ArtifactCorrupted("truncated TVPK arch_tag"));
    }
    let arch_tag = std::str::from_utf8(&raw[24..header_end])
        .map_err(|_| CoreError::ArtifactCorrupted("non-UTF8 TVPK arch_tag"))?;
    if arch_tag != expected_arch_tag {
        return Err(CoreError::Unsupported(
            "TVPK target_arch_tag does not match active hardware device",
        ));
    }
    let align = (page_align as usize).max(1);
    if !align.is_power_of_two() {
        return Err(CoreError::ArtifactCorrupted(
            "TVPK page_align is not a power of two",
        ));
    }
    let payload_offset = header_end.div_ceil(align) * align;
    let end = payload_offset
        .checked_add(payload_len)
        .ok_or(CoreError::ArtifactCorrupted("TVPK payload bounds overflow"))?;
    if end != raw.len() {
        return Err(CoreError::ArtifactCorrupted(
            "TVPK payload length does not match container file size",
        ));
    }
    Ok((
        PrepackedVariantHeader {
            format_version,
            target_arch_tag: arch_tag.to_string(),
            page_align,
            tile_m,
            tile_n,
            payload_offset,
            payload_len,
        },
        &raw[payload_offset..end],
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn stages_page_aligned_buffers_and_repacks_tiles_accurately() {
        let (buf, ledger) = stage_into_custom_aligned_buffer(
            AllocationId(1),
            DeviceId(0),
            1,
            IsolationDomainId::try_private(7).unwrap(),
            &[1_u8, 2, 3, 4, 5],
            4096,
        )
        .unwrap();
        assert_eq!(buf.byte_len().0, 4096);
        assert_eq!(ledger.padding_bytes, 4091);

        let src = vec![1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (tiled, pr, pc) = repack_f32_into_tiles(&src, 2, 3, 2, 2).unwrap();
        assert_eq!((pr, pc), (2, 4));
        assert_eq!(tiled, vec![1.0, 2.0, 4.0, 5.0, 3.0, 0.0, 6.0, 0.0]);
    }
}
