//! `tensvode-export-layout` — Separate hardware-prepacked artifact variant generator (`TVPK` v1,
//! 16KB Apple Silicon `bytesNoCopy` page alignment & AVX-512 / Tensor Core micro-panel tiling)
//! keeping standard `.safetensors` files zero-hole clean.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_layout::{
    PREPACK_FORMAT_VERSION, PREPACK_MAGIC, parse_prepacked_variant, repack_f32_into_tiles,
};

#[must_use]
pub const fn align_up_offset(offset: usize, alignment: usize) -> usize {
    let mask = alignment.saturating_sub(1);
    (offset + mask) & !mask
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrepackTargetSpec {
    pub target_arch_tag: String,
    /// Required OS VM page alignment (e.g., `16384` for Apple Silicon Metal `bytesNoCopy`, `4096` for Linux x86_64/CUDA).
    pub page_align: u32,
    pub tile_m: u16,
    pub tile_n: u16,
}

impl PrepackTargetSpec {
    #[must_use]
    pub fn apple_silicon_16k() -> Self {
        Self {
            target_arch_tag: "apple-m-16k-simd32".to_string(),
            page_align: 16_384,
            tile_m: 8,
            tile_n: 8,
        }
    }

    #[must_use]
    pub fn x86_avx512_4k() -> Self {
        Self {
            target_arch_tag: "x86_64-avx512-zmm16".to_string(),
            page_align: 4_096,
            tile_m: 6,
            tile_n: 16,
        }
    }
}

/// Repacks `[rows, cols]` row-major FP32 weights into `(tile_m, tile_n)` micro-panels and wraps them
/// inside a page-aligned `TVPK` v1 prepacked variant container verified immediately via `parse_prepacked_variant`!
pub fn build_prepacked_tvpk_variant(
    row_major_f32: &[f32],
    rows: usize,
    cols: usize,
    spec: &PrepackTargetSpec,
) -> CoreResult<Vec<u8>> {
    let align = spec.page_align as usize;
    if align == 0
        || !align.is_power_of_two()
        || spec.target_arch_tag.is_empty()
        || spec.target_arch_tag.len() > 128
    {
        return Err(CoreError::Config(
            "invalid PrepackTargetSpec alignment or arch_tag",
        ));
    }

    let (tiled, _padded_r, _padded_c) = repack_f32_into_tiles(
        row_major_f32,
        rows,
        cols,
        spec.tile_m as usize,
        spec.tile_n as usize,
    )?;
    let payload_len = tiled
        .len()
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("TVPK payload byte overflow"))?;
    let payload_len_u32 = u32::try_from(payload_len)
        .map_err(|_| CoreError::InvalidLayout("TVPK payload exceeds u32"))?;

    let tag_bytes = spec.target_arch_tag.as_bytes();
    let header_unaligned_len = 24 + tag_bytes.len();
    let payload_offset = align_up_offset(header_unaligned_len, align);

    let mut out = Vec::with_capacity(payload_offset + payload_len);
    out.extend_from_slice(PREPACK_MAGIC);
    out.extend_from_slice(&PREPACK_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&spec.page_align.to_le_bytes());
    out.extend_from_slice(&spec.tile_m.to_le_bytes());
    out.extend_from_slice(&spec.tile_n.to_le_bytes());
    out.extend_from_slice(&(tag_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload_len_u32.to_le_bytes());
    out.extend_from_slice(tag_bytes);
    out.resize(payload_offset, 0_u8);

    for &v in &tiled {
        if !v.is_finite() {
            return Err(CoreError::NumericalFault(
                "non-finite weight rejected in build_prepacked_tvpk_variant",
            ));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }

    // Immediate round-trip structural verification through `loader-layout`!
    let (hdr, slice) = parse_prepacked_variant(&out, &spec.target_arch_tag)?;
    if hdr.payload_offset % align != 0 || slice.len() != payload_len {
        return Err(CoreError::ArtifactCorrupted(
            "TVPK self-validation failed page alignment check",
        ));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn apple_16k_tvpk_prepacked_variant_roundtrips_through_loader_layout_at_exact_16kb_offset() {
        let weights: Vec<f32> = (0..30).map(|i| (i as f32) * 0.25).collect();
        let spec = PrepackTargetSpec::apple_silicon_16k();
        let tvpk = build_prepacked_tvpk_variant(&weights, 5, 6, &spec).unwrap();

        let (hdr, payload) = parse_prepacked_variant(&tvpk, "apple-m-16k-simd32").unwrap();
        assert_eq!(hdr.payload_offset, 16_384);
        // 5x6 padded to 8x8 tile -> 64 floats * 4B = 256 bytes
        assert_eq!(payload.len(), 256);
        // Mismatched architecture tag triggers clean fallback error!
        assert!(parse_prepacked_variant(&tvpk, "x86_64-avx512-zmm16").is_err());
    }
}
