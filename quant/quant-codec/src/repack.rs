//! Lossless invertible block layout repacking (`layout.repack.v1`, Q05 / D03) and isolated
//! read-only legacy v0 decoders requiring explicit provenance proof (Q03 / D01).

use tensvode_core_dtype::f16_to_f32;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_quant_core::Digest;

/// Supported lossless invertible layout repack transformations (`layout.repack.v1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RepackKind {
    Q6kLinearToInterleaved,
    Q6kInterleavedToLinear,
    Q40AdjacentToSplitHalf,
    Q40SplitHalfToAdjacent,
}

/// Explicit provenance proof required to unlock isolated read-only legacy v0 decoders.
///
/// Missing, empty-tag, or zero-digest proofs are strictly refused with
/// [`QuantErrorCode::AmbiguousLegacy`] (exit 51).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegacyProvenanceProof {
    pub generator_tag: String,
    pub manifest_sha256: Digest,
}

impl LegacyProvenanceProof {
    /// Validates that provenance metadata is non-empty and anchored to a non-zero manifest digest.
    pub fn validate(&self, context: &'static str) -> CoreResult<()> {
        if self.generator_tag.trim().is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::AmbiguousLegacy,
                context,
                "legacy v0 provenance proof has empty generator_tag; refusing silent guess",
            ));
        }
        if self.manifest_sha256 == Digest::zero() {
            return Err(CoreError::quant(
                QuantErrorCode::AmbiguousLegacy,
                context,
                "legacy v0 provenance proof has zero manifest_sha256; refusing silent guess",
            ));
        }
        Ok(())
    }
}

fn require_provenance(
    proof: Option<&LegacyProvenanceProof>,
    context: &'static str,
) -> CoreResult<()> {
    let p = proof.ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::AmbiguousLegacy,
            context,
            "missing LegacyProvenanceProof for isolated read-only legacy v0 artifact",
        )
    })?;
    p.validate(context)
}

/// Dispatches a lossless layout repack transformation (`layout.repack.v1`).
pub fn layout_repack(kind: RepackKind, raw: &[u8]) -> CoreResult<Vec<u8>> {
    match kind {
        RepackKind::Q6kLinearToInterleaved => repack_q6k_linear_to_interleaved(raw),
        RepackKind::Q6kInterleavedToLinear => repack_q6k_interleaved_to_linear(raw),
        RepackKind::Q40AdjacentToSplitHalf => repack_q40_adjacent_to_split_half(raw),
        RepackKind::Q40SplitHalfToAdjacent => repack_q40_split_half_to_adjacent(raw),
    }
}

/// Losslessly repacks legacy linear `Q6_K` (`210 B` / `256` elems) into canonical GGML
/// four-quadrant interleaved `Q6_K` (`D03` / `Q05`).
pub fn repack_q6k_linear_to_interleaved(linear_blocks: &[u8]) -> CoreResult<Vec<u8>> {
    if linear_blocks.is_empty() || !linear_blocks.len().is_multiple_of(210) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "layout.repack.v1",
            format!(
                "Q6_K linear payload length {} must be a positive multiple of 210",
                linear_blocks.len()
            ),
        ));
    }

    let mut out = Vec::with_capacity(linear_blocks.len());
    for blk in linear_blocks.as_chunks::<210>().0 {
        let ql_in = &blk[0..128];
        let qh_in = &blk[128..192];

        // Unpack all 256 6-bit codes from legacy linear layout.
        let mut q6 = [0_u8; 256];
        for i in 0..128 {
            q6[i] = ql_in[i] & 0x0f;
            q6[i + 128] = (ql_in[i] >> 4) & 0x0f;
        }
        for i in 0..64 {
            q6[i] |= (qh_in[i] & 0x03) << 4;
            q6[i + 64] |= ((qh_in[i] >> 2) & 0x03) << 4;
            q6[i + 128] |= ((qh_in[i] >> 4) & 0x03) << 4;
            q6[i + 192] |= ((qh_in[i] >> 6) & 0x03) << 4;
        }

        // Pack into standard GGML interleaved layout.
        let mut ql_out = [0_u8; 128];
        let mut qh_out = [0_u8; 64];
        for half in 0..2 {
            let base = half * 128;
            let ql_h = &mut ql_out[half * 64..(half + 1) * 64];
            let qh_h = &mut qh_out[half * 32..(half + 1) * 32];
            for l in 0..32 {
                let q1 = q6[base + l];
                let q2 = q6[base + l + 32];
                let q3 = q6[base + l + 64];
                let q4 = q6[base + l + 96];
                ql_h[l] = (q1 & 0x0f) | ((q3 & 0x0f) << 4);
                ql_h[l + 32] = (q2 & 0x0f) | ((q4 & 0x0f) << 4);
                qh_h[l] = ((q1 >> 4) & 0x03)
                    | (((q2 >> 4) & 0x03) << 2)
                    | (((q3 >> 4) & 0x03) << 4)
                    | (((q4 >> 4) & 0x03) << 6);
            }
        }
        out.extend_from_slice(&ql_out);
        out.extend_from_slice(&qh_out);
        // Scales (192..208) and super-scale d (208..210) are invariant.
        out.extend_from_slice(&blk[192..210]);
    }
    Ok(out)
}

/// Losslessly repacks canonical GGML interleaved `Q6_K` (`210 B` / `256` elems) into legacy
/// linear `Q6_K` (exact mathematical inverse of [`repack_q6k_linear_to_interleaved`]).
pub fn repack_q6k_interleaved_to_linear(interleaved_blocks: &[u8]) -> CoreResult<Vec<u8>> {
    if interleaved_blocks.is_empty() || !interleaved_blocks.len().is_multiple_of(210) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "layout.repack.v1",
            format!(
                "Q6_K interleaved payload length {} must be a positive multiple of 210",
                interleaved_blocks.len()
            ),
        ));
    }

    let mut out = Vec::with_capacity(interleaved_blocks.len());
    for blk in interleaved_blocks.as_chunks::<210>().0 {
        let ql_in = &blk[0..128];
        let qh_in = &blk[128..192];

        let mut q6 = [0_u8; 256];
        for half in 0..2 {
            let base = half * 128;
            let ql_h = &ql_in[half * 64..(half + 1) * 64];
            let qh_h = &qh_in[half * 32..(half + 1) * 32];
            for l in 0..32 {
                q6[base + l] = (ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4);
                q6[base + l + 32] = (ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4);
                q6[base + l + 64] = (ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4);
                q6[base + l + 96] = (ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4);
            }
        }

        let mut ql_out = [0_u8; 128];
        let mut qh_out = [0_u8; 64];
        for i in 0..128 {
            ql_out[i] = (q6[i] & 0x0f) | ((q6[i + 128] & 0x0f) << 4);
        }
        for i in 0..64 {
            qh_out[i] = ((q6[i] >> 4) & 0x03)
                | (((q6[i + 64] >> 4) & 0x03) << 2)
                | (((q6[i + 128] >> 4) & 0x03) << 4)
                | (((q6[i + 192] >> 4) & 0x03) << 6);
        }
        out.extend_from_slice(&ql_out);
        out.extend_from_slice(&qh_out);
        out.extend_from_slice(&blk[192..210]);
    }
    Ok(out)
}

/// Losslessly repacks `Q4_0` (`18 B` / `32` elems) from adjacent nibble pairs (`2j`, `2j+1`) into
/// standard GGML split-half ordering (`j`, `j + 16`).
pub fn repack_q40_adjacent_to_split_half(adjacent_blocks: &[u8]) -> CoreResult<Vec<u8>> {
    if adjacent_blocks.is_empty() || !adjacent_blocks.len().is_multiple_of(18) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "layout.repack.v1",
            format!(
                "Q4_0 payload length {} must be a positive multiple of 18",
                adjacent_blocks.len()
            ),
        ));
    }

    let mut out = Vec::with_capacity(adjacent_blocks.len());
    for blk in adjacent_blocks.as_chunks::<18>().0 {
        out.extend_from_slice(&blk[0..2]);
        let mut nibs = [0_u8; 32];
        for j in 0..16 {
            let b = blk[2 + j];
            nibs[2 * j] = b & 0x0f;
            nibs[2 * j + 1] = b >> 4;
        }
        for j in 0..16 {
            out.push((nibs[j] & 0x0f) | ((nibs[j + 16] & 0x0f) << 4));
        }
    }
    Ok(out)
}

/// Losslessly repacks standard GGML split-half `Q4_0` (`18 B` / `32` elems) into adjacent pairs
/// (`2j`, `2j+1`) (exact mathematical inverse of [`repack_q40_adjacent_to_split_half`]).
pub fn repack_q40_split_half_to_adjacent(split_half_blocks: &[u8]) -> CoreResult<Vec<u8>> {
    if split_half_blocks.is_empty() || !split_half_blocks.len().is_multiple_of(18) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "layout.repack.v1",
            format!(
                "Q4_0 payload length {} must be a positive multiple of 18",
                split_half_blocks.len()
            ),
        ));
    }

    let mut out = Vec::with_capacity(split_half_blocks.len());
    for blk in split_half_blocks.as_chunks::<18>().0 {
        out.extend_from_slice(&blk[0..2]);
        let mut nibs = [0_u8; 32];
        for j in 0..16 {
            let b = blk[2 + j];
            nibs[j] = b & 0x0f;
            nibs[j + 16] = b >> 4;
        }
        for j in 0..16 {
            out.push((nibs[2 * j] & 0x0f) | ((nibs[2 * j + 1] & 0x0f) << 4));
        }
    }
    Ok(out)
}

/// Isolated read-only legacy v0 decoder for `legacy.tv_q40_f32s_v0` (`20 B` / `32` elems:
/// `4 B` FP32 scale + `16 B` split-half offset-8 nibbles).
///
/// Requires a valid [`LegacyProvenanceProof`]; missing or incomplete proof fails with
/// [`QuantErrorCode::AmbiguousLegacy`] (exit 51).
pub fn decode_legacy_q40_f32s_v0(
    raw: &[u8],
    num_elements: usize,
    proof: Option<&LegacyProvenanceProof>,
) -> CoreResult<Vec<f32>> {
    require_provenance(proof, "decode_legacy_q40_f32s_v0")?;
    if num_elements == 0 || !num_elements.is_multiple_of(32) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q40_f32s_v0",
            "legacy Q40 element count must be a positive multiple of 32",
        ));
    }
    let expected = (num_elements / 32).checked_mul(20).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q40_f32s_v0",
            "legacy Q40 byte count overflow",
        )
    })?;
    if raw.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q40_f32s_v0",
            format!(
                "legacy Q40 byte length {} != expected {expected}",
                raw.len()
            ),
        ));
    }

    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.as_chunks::<20>().0.iter().enumerate() {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        if !scale.is_finite() || scale.is_sign_negative() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_legacy_q40_f32s_v0",
                format!("invalid legacy Q40 f32 scale {scale} in block {b}"),
            ));
        }
        let base = b * 32;
        for j in 0..16 {
            let byte = blk[4 + j];
            out[base + j] = (i32::from(byte & 0x0f) - 8) as f32 * scale;
            out[base + j + 16] = (i32::from(byte >> 4) - 8) as f32 * scale;
        }
    }
    Ok(out)
}

/// Isolated read-only legacy v0 decoder for `legacy.tv_q80_f32s_v0` (`36 B` / `32` elems:
/// `4 B` FP32 scale + `32 B` signed `i8`).
///
/// Requires a valid [`LegacyProvenanceProof`]; missing or incomplete proof fails with
/// [`QuantErrorCode::AmbiguousLegacy`] (exit 51).
pub fn decode_legacy_q80_f32s_v0(
    raw: &[u8],
    num_elements: usize,
    proof: Option<&LegacyProvenanceProof>,
) -> CoreResult<Vec<f32>> {
    require_provenance(proof, "decode_legacy_q80_f32s_v0")?;
    if num_elements == 0 || !num_elements.is_multiple_of(32) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q80_f32s_v0",
            "legacy Q80 element count must be a positive multiple of 32",
        ));
    }
    let expected = (num_elements / 32).checked_mul(36).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q80_f32s_v0",
            "legacy Q80 byte count overflow",
        )
    })?;
    if raw.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q80_f32s_v0",
            format!(
                "legacy Q80 byte length {} != expected {expected}",
                raw.len()
            ),
        ));
    }

    let mut out = Vec::with_capacity(num_elements);
    for (b, blk) in raw.as_chunks::<36>().0.iter().enumerate() {
        let scale = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        if !scale.is_finite() || scale.is_sign_negative() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_legacy_q80_f32s_v0",
                format!("invalid legacy Q80 f32 scale {scale} in block {b}"),
            ));
        }
        for &q in &blk[4..36] {
            out.push(f32::from(q as i8) * scale);
        }
    }
    Ok(out)
}

/// Isolated read-only legacy v0 decoder for `legacy.tv_q6k_linear_v0` (`210 B` / `256` elems).
pub fn decode_legacy_q6k_linear_v0(
    raw: &[u8],
    num_elements: usize,
    proof: Option<&LegacyProvenanceProof>,
) -> CoreResult<Vec<f32>> {
    require_provenance(proof, "decode_legacy_q6k_linear_v0")?;
    if num_elements == 0 || !num_elements.is_multiple_of(256) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q6k_linear_v0",
            "legacy Q6K element count must be a positive multiple of 256",
        ));
    }
    let expected = (num_elements / 256).checked_mul(210).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q6k_linear_v0",
            "legacy Q6K byte count overflow",
        )
    })?;
    if raw.len() != expected {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "decode_legacy_q6k_linear_v0",
            format!(
                "legacy Q6K byte length {} != expected {expected}",
                raw.len()
            ),
        ));
    }

    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.as_chunks::<210>().0.iter().enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d_bits = u16::from_le_bytes([blk[208], blk[209]]);
        let d = f16_to_f32(d_bits);
        if !d.is_finite() {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "decode_legacy_q6k_linear_v0",
                format!("non-finite FP16 scale 0x{d_bits:04x}"),
            ));
        }

        let mut q6 = [0_u8; 256];
        for i in 0..128 {
            q6[i] = ql[i] & 0x0f;
            q6[i + 128] = (ql[i] >> 4) & 0x0f;
        }
        for i in 0..64 {
            q6[i] |= (qh[i] & 0x03) << 4;
            q6[i + 64] |= ((qh[i] >> 2) & 0x03) << 4;
            q6[i + 128] |= ((qh[i] >> 4) & 0x03) << 4;
            q6[i + 192] |= ((qh[i] >> 6) & 0x03) << 4;
        }

        let dst = &mut out[b * 256..(b + 1) * 256];
        for (sb, &sc_byte) in sc.iter().enumerate() {
            let eff = d * f32::from(sc_byte as i8);
            for i in 0..16 {
                let idx = sb * 16 + i;
                dst[idx] = (i32::from(q6[idx]) - 32) as f32 * eff;
            }
        }
    }
    Ok(out)
}
