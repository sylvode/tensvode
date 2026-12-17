//! GGML K-Quant (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) and IQ4 (`IQ4_NL`, `IQ4_XS`) block
//! geometry specifications and exact reference decoders to `f32`.

use crate::iq2s_grid::IQ2S_GRID;
use tensvode_core_dtype::{decode_bf16_le_bytes_to_f32, decode_f16_le_bytes_to_f32, f16_to_f32};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ2_S: u32 = 22;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_I8: u32 = 24;
pub const GGML_TYPE_I32: u32 = 26;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_NVFP4: u32 = 40;

/// Super-block element count for GGML K-quants and `IQ4_XS`.
pub const QK_K: usize = 256;

/// Block element count for GGML `NVFP4` (`block_nvfp4`).
pub const QK_NVFP4: usize = 64;

/// Sub-block element count for GGML `NVFP4` (`block_nvfp4`, 4 sub-blocks per block).
pub const QK_NVFP4_SUB: usize = 16;

/// Wire byte length of a single GGML `block_nvfp4` (`d[4]` UE4M3 scales + `qs[32]` nibbles).
pub const BLOCK_NVFP4_BYTES: usize = 36;

/// Non-linear 4-bit lookup table shared by `IQ4_NL` and `IQ4_XS`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Doubled FP4 E2M1 lookup table used by GGML `NVFP4` (`block_nvfp4`).
/// Values are doubled so that scaling by `ue4m3_to_f32(d[s])` (which includes `* 0.5`)
/// yields exact FP4 E2M1 magnitudes.
pub const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Converts an unsigned E4M3 (UE4M3) sub-block scale byte used in GGML `block_nvfp4`
/// to `f32`, including the `0.5` factor compensating for doubled `KVALUES_FP4` entries.
///
/// Rejects reserved sign bit (`x & 0x80 != 0`) by returning `f32::NAN` so callers never silently
/// mask bit 7 (`A1-M3`); use [`ue4m3_to_f32_checked`] for strict fail-closed decoding.
#[inline]
#[must_use]
pub fn ue4m3_to_f32(x: u8) -> f32 {
    if (x & 0x80) != 0 {
        return f32::NAN;
    }
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = i32::from((x >> 3) & 0x0F);
    let man = f32::from(x & 0x07);
    let raw = if exp == 0 {
        man * 2.0_f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2.0_f32.powi(exp - 7)
    };
    raw * 0.5
}

/// Strictly decodes a GGML `block_nvfp4` unsigned UE4M3 scale byte (`* 0.5`), failing closed
/// with [`QuantErrorCode::DomainMismatch`] if bit 7 (`0x80`) is set (`A1-M3`).
#[inline]
pub fn ue4m3_to_f32_checked(x: u8) -> CoreResult<f32> {
    if (x & 0x80) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "loader-gguf::ue4m3_to_f32_checked",
            format!("invalid GGML NVFP4 UE4M3 scale byte 0x{x:02x}: bit 7 must be 0"),
        ));
    }
    Ok(ue4m3_to_f32(x))
}

/// Returns `(block_elements, block_bytes)` for supported GGML tensor type IDs.
pub fn ggml_type_block_spec(ggml_type: u32) -> CoreResult<(usize, usize)> {
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 => Ok((1, 2)),
        GGML_TYPE_Q4_0 => Ok((32, 18)),
        GGML_TYPE_Q4_1 => Ok((32, 20)),
        GGML_TYPE_Q5_0 => Ok((32, 22)),
        GGML_TYPE_Q5_1 => Ok((32, 24)),
        GGML_TYPE_Q8_0 => Ok((32, 34)),
        GGML_TYPE_Q2_K => Ok((256, 84)),
        GGML_TYPE_Q3_K => Ok((256, 110)),
        GGML_TYPE_Q4_K => Ok((256, 144)),
        GGML_TYPE_Q5_K => Ok((256, 176)),
        GGML_TYPE_Q6_K => Ok((256, 210)),
        GGML_TYPE_IQ4_NL => Ok((32, 18)),
        GGML_TYPE_IQ2_S => Ok((256, 82)),
        GGML_TYPE_IQ4_XS => Ok((256, 136)),
        GGML_TYPE_I8 => Ok((1, 1)),
        GGML_TYPE_I32 => Ok((1, 4)),
        GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_NVFP4 => Ok((QK_NVFP4, BLOCK_NVFP4_BYTES)),
        _ => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "loader-gguf",
            format!("unsupported GGML tensor type ID {ggml_type} in block spec"),
        )),
    }
}

/// Alias for [`ggml_type_block_spec`] returning `(block_elements, block_bytes)`.
pub fn ggml_type_block_size(ggml_type: u32) -> CoreResult<(usize, usize)> {
    ggml_type_block_spec(ggml_type)
}

/// Computes the exact GGUF wire byte length for `num_elements` of `ggml_type`.
pub fn ggml_tensor_byte_len(ggml_type: u32, num_elements: usize) -> CoreResult<usize> {
    let (block_elems, block_bytes) = ggml_type_block_spec(ggml_type)?;
    if num_elements % block_elems != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "GGML tensor element count not aligned to block size",
        ));
    }
    (num_elements / block_elems)
        .checked_mul(block_bytes)
        .ok_or(CoreError::ArtifactCorrupted(
            "GGML tensor byte length overflow",
        ))
}

/// Unpacks 6-bit scale and 6-bit minimum for sub-block `j` (`0..8`) from the 12-byte
/// `scales` array in `block_q4_K` and `block_q5_K`.
#[inline]
#[must_use]
pub fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

/// Decodes GGML `Q2_K` blocks (`block_q2_K`: 84 bytes per 256 elements) into `f32`.
///
/// Layout per block:
/// - `scales: [u8; 16]` (bytes `0..16`, low 4 bits = scale, high 4 bits = min)
/// - `qs: [u8; 64]` (bytes `16..80`, four 2-bit quants per byte)
/// - `d: f16` (bytes `80..82`)
/// - `dmin: f16` (bytes `82..84`)
pub fn decode_q2_k_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q2_K element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(84)
        .ok_or(CoreError::ArtifactCorrupted("Q2_K byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q2_K tensor byte length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.chunks_exact(84) {
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));

        let mut is = 0_usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;

                let sc0 = scales[is];
                is += 1;
                let dl0 = d * f32::from(sc0 & 0x0f);
                let ml0 = dmin * f32::from(sc0 >> 4);
                for &q_byte in &q[0..16] {
                    out.push(dl0 * f32::from((q_byte >> shift) & 0x03) - ml0);
                }

                let sc1 = scales[is];
                is += 1;
                let dl1 = d * f32::from(sc1 & 0x0f);
                let ml1 = dmin * f32::from(sc1 >> 4);
                for &q_byte in &q[16..32] {
                    out.push(dl1 * f32::from((q_byte >> shift) & 0x03) - ml1);
                }
            }
        }
    }
    Ok(out)
}

/// Unpacks the 16 signed 6-bit sub-block scales (biased by +32, values in `0..=63`)
/// from the 12-byte `scales` array in `block_q3_K`.
#[inline]
#[must_use]
pub fn unpack_q3_k_scales(scales: &[u8; 12]) -> [u8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let aux0_raw = u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]]);
    let aux1_raw = u32::from_le_bytes([scales[4], scales[5], scales[6], scales[7]]);
    let tmp = u32::from_le_bytes([scales[8], scales[9], scales[10], scales[11]]);

    let aux0 = (aux0_raw & KMASK2) | ((tmp & KMASK1) << 4);
    let aux1 = (aux1_raw & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let aux2 = ((aux0_raw >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    let aux3 = ((aux1_raw >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);

    let mut out = [0_u8; 16];
    out[0..4].copy_from_slice(&aux0.to_le_bytes());
    out[4..8].copy_from_slice(&aux1.to_le_bytes());
    out[8..12].copy_from_slice(&aux2.to_le_bytes());
    out[12..16].copy_from_slice(&aux3.to_le_bytes());
    out
}

/// Decodes GGML `Q3_K` blocks (`block_q3_K`: 110 bytes per 256 elements) into `f32`.
///
/// Layout per block:
/// - `hmask: [u8; 32]` (bytes `0..32`, high sign bit per weight)
/// - `qs: [u8; 64]` (bytes `32..96`, low 2 bits per weight)
/// - `scales: [u8; 12]` (bytes `96..108`, 16 packed 6-bit scales)
/// - `d: f16` (bytes `108..110`)
pub fn decode_q3_k_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q3_K element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(110)
        .ok_or(CoreError::ArtifactCorrupted("Q3_K byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q3_K tensor byte length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.chunks_exact(110) {
        let hm = &blk[0..32];
        let qs = &blk[32..96];
        let mut raw_scales = [0_u8; 12];
        raw_scales.copy_from_slice(&blk[96..108]);
        let scales = unpack_q3_k_scales(&raw_scales);
        let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

        let mut is = 0_usize;
        let mut m = 1_u8;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;

                let dl0 = d_all * ((i32::from(scales[is]) - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let q_val =
                        i32::from((q[l] >> shift) & 0x03) - if (hm[l] & m) != 0 { 0 } else { 4 };
                    out.push(dl0 * (q_val as f32));
                }

                let dl1 = d_all * ((i32::from(scales[is]) - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let q_val = i32::from((q[l + 16] >> shift) & 0x03)
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    out.push(dl1 * (q_val as f32));
                }

                m = m.wrapping_shl(1);
            }
        }
    }
    Ok(out)
}

/// Decodes GGML `Q4_K` blocks (`block_q4_K`: 144 bytes per 256 elements) into `f32`.
///
/// Layout per block:
/// - `d: f16` (bytes `0..2`)
/// - `dmin: f16` (bytes `2..4`)
/// - `scales: [u8; 12]` (bytes `4..16`)
/// - `qs: [u8; 128]` (bytes `16..144`)
pub fn decode_q4_k_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q4_K element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(144)
        .ok_or(CoreError::ArtifactCorrupted("Q4_K byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q4_K tensor byte length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.chunks_exact(144) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut scales = [0_u8; 12];
        scales.copy_from_slice(&blk[4..16]);
        let qs = &blk[16..144];

        let mut is = 0_usize;
        for chunk_idx in 0..4 {
            let q = &qs[chunk_idx * 32..(chunk_idx + 1) * 32];
            let (sc1, m1_raw) = get_scale_min_k4(is, &scales);
            let (sc2, m2_raw) = get_scale_min_k4(is + 1, &scales);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1_raw);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2_raw);

            for &byte in q {
                out.push(d1 * f32::from(byte & 0x0f) - m1);
            }
            for &byte in q {
                out.push(d2 * f32::from(byte >> 4) - m2);
            }
            is += 2;
        }
    }
    Ok(out)
}

/// Decodes GGML `Q5_K` blocks (`block_q5_K`: 176 bytes per 256 elements) into `f32`.
///
/// Layout per block:
/// - `d: f16` (bytes `0..2`)
/// - `dmin: f16` (bytes `2..4`)
/// - `scales: [u8; 12]` (bytes `4..16`)
/// - `qh: [u8; 32]` (bytes `16..48`)
/// - `qs: [u8; 128]` (bytes `48..176`)
pub fn decode_q5_k_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q5_K element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(176)
        .ok_or(CoreError::ArtifactCorrupted("Q5_K byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q5_K tensor byte length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.chunks_exact(176) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut scales = [0_u8; 12];
        scales.copy_from_slice(&blk[4..16]);
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut is = 0_usize;
        let mut u1 = 1_u8;
        let mut u2 = 2_u8;
        for chunk_idx in 0..4 {
            let ql = &qs[chunk_idx * 32..(chunk_idx + 1) * 32];
            let (sc1, m1_raw) = get_scale_min_k4(is, &scales);
            let (sc2, m2_raw) = get_scale_min_k4(is + 1, &scales);
            let d1 = d * f32::from(sc1);
            let m1 = dmin * f32::from(m1_raw);
            let d2 = d * f32::from(sc2);
            let m2 = dmin * f32::from(m2_raw);

            for l in 0..32 {
                let hi = if (qh[l] & u1) != 0 { 16_u8 } else { 0_u8 };
                out.push(d1 * f32::from((ql[l] & 0x0f) + hi) - m1);
            }
            for l in 0..32 {
                let hi = if (qh[l] & u2) != 0 { 16_u8 } else { 0_u8 };
                out.push(d2 * f32::from((ql[l] >> 4) + hi) - m2);
            }
            is += 2;
            u1 = u1.wrapping_shl(2);
            u2 = u2.wrapping_shl(2);
        }
    }
    Ok(out)
}

/// Decodes GGML `Q6_K` blocks (`block_q6_K`: 210 bytes per 256 elements) into `f32`.
///
/// Layout per block:
/// - `ql: [u8; 128]` (bytes `0..128`)
/// - `qh: [u8; 64]` (bytes `128..192`)
/// - `scales: [i8; 16]` (bytes `192..208`)
/// - `d: f16` (bytes `208..210`)
pub fn decode_q6_k_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q6_K element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(210)
        .ok_or(CoreError::ArtifactCorrupted("Q6_K byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q6_K tensor byte length mismatch",
        ));
    }

    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

        for half in 0..2 {
            let y_base = b * QK_K + half * 128;
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];

            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) - 32;
                let q2 = i32::from((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) - 32;
                let q3 = i32::from((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) - 32;
                let q4 = i32::from((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) - 32;

                out[y_base + l] = d * f32::from(sc_h[is] as i8) * (q1 as f32);
                out[y_base + l + 32] = d * f32::from(sc_h[is + 2] as i8) * (q2 as f32);
                out[y_base + l + 64] = d * f32::from(sc_h[is + 4] as i8) * (q3 as f32);
                out[y_base + l + 96] = d * f32::from(sc_h[is + 6] as i8) * (q4 as f32);
            }
        }
    }
    Ok(out)
}

/// Decodes GGML `IQ4_NL` blocks (`block_iq4_nl`: 18 bytes per 32 elements) into `f32`.
///
/// Layout per block:
/// - `d: f16` (bytes `0..2`)
/// - `qs: [u8; 16]` (bytes `2..18`, low nibble maps to `0..16`, high nibble maps to `16..32`)
pub fn decode_iq4_nl_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % 32 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "IQ4_NL element count must be divisible by 32",
        ));
    }
    let blocks = num_elements / 32;
    let expected_bytes = blocks
        .checked_mul(18)
        .ok_or(CoreError::ArtifactCorrupted("IQ4_NL byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF IQ4_NL tensor byte length mismatch",
        ));
    }

    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.chunks_exact(18).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = b * 32;
        for j in 0..16 {
            let lo = usize::from(qs[j] & 0x0f);
            let hi = usize::from(qs[j] >> 4);
            out[base + j] = d * f32::from(KVALUES_IQ4NL[lo]);
            out[base + j + 16] = d * f32::from(KVALUES_IQ4NL[hi]);
        }
    }
    Ok(out)
}

/// Decodes GGML `IQ2_S` blocks (`block_iq2_s`: 82 bytes per 256 elements, type 22) into `f32`.
///
/// Layout per block (exact GGML `block_iq2_s`):
/// - `d: f16` (bytes `0..2`)
/// - `qs: [u8; 64]` (bytes `2..66`: `2..34` = low 8 bits of 32 grid indices, `34..66` = 32 sign masks)
/// - `qh: [u8; 8]` (bytes `66..74`: high 2 bits of 4 grid indices per 32-element group)
/// - `scales: [u8; 8]` (bytes `74..82`: low/high 4-bit unsigned sub-block scales per 16 elements)
pub fn decode_iq2_s_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "IQ2_S element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(82)
        .ok_or(CoreError::ArtifactCorrupted("IQ2_S byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF IQ2_S tensor byte length mismatch",
        ));
    }

    let mut out = Vec::with_capacity(num_elements);
    for blk in raw.chunks_exact(82) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs_lo = &blk[2..34];
        let signs = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];

        for ib32 in 0..8 {
            let db0 = d * (0.5_f32 + f32::from(scales[ib32] & 0x0f)) * 0.25_f32;
            let db1 = d * (0.5_f32 + f32::from(scales[ib32] >> 4)) * 0.25_f32;
            let qs_grp = &qs_lo[ib32 * 4..(ib32 + 1) * 4];
            let signs_grp = &signs[ib32 * 4..(ib32 + 1) * 4];
            let qh_byte = usize::from(qh[ib32]);

            for l in 0..4 {
                let dl = if l < 2 { db0 } else { db1 };
                let grid_idx = usize::from(qs_grp[l]) | ((qh_byte << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[grid_idx].to_le_bytes();
                let sign_mask = signs_grp[l];
                for (j, &g_val) in grid.iter().enumerate() {
                    let sign = if (sign_mask & (1_u8 << j)) != 0 {
                        -1.0_f32
                    } else {
                        1.0_f32
                    };
                    out.push(dl * f32::from(g_val) * sign);
                }
            }
        }
    }
    Ok(out)
}

/// Decodes GGML `IQ4_XS` blocks (`block_iq4_xs`: 136 bytes per 256 elements) into `f32`.
///
/// Layout per block:
/// - `d: f16` (bytes `0..2`)
/// - `scales_h: u16` (bytes `2..4`)
/// - `scales_l: [u8; 4]` (bytes `4..8`)
/// - `qs: [u8; 128]` (bytes `8..136`)
pub fn decode_iq4_xs_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % QK_K != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "IQ4_XS element count must be divisible by 256",
        ));
    }
    let blocks = num_elements / QK_K;
    let expected_bytes = blocks
        .checked_mul(136)
        .ok_or(CoreError::ArtifactCorrupted("IQ4_XS byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF IQ4_XS tensor byte length mismatch",
        ));
    }

    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.chunks_exact(136).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];

        for ib in 0..8 {
            let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
            let ls_hi = (((scales_h >> (2 * ib)) & 0x03) as u8) << 4;
            let ls = i32::from(ls_lo | ls_hi);
            let dl = d * ((ls - 32) as f32);
            let q4 = &qs[ib * 16..(ib + 1) * 16];
            let base = b * QK_K + ib * 32;
            for j in 0..16 {
                let lo = usize::from(q4[j] & 0x0f);
                let hi = usize::from(q4[j] >> 4);
                out[base + j] = dl * f32::from(KVALUES_IQ4NL[lo]);
                out[base + j + 16] = dl * f32::from(KVALUES_IQ4NL[hi]);
            }
        }
    }
    Ok(out)
}

/// Decodes GGML `NVFP4` (`block_nvfp4`: 36 bytes per 64 elements) directly into `out`.
///
/// Layout per block:
/// - `d: [u8; 4]` (bytes `0..4`, UE4M3 sub-block scales)
/// - `qs: [u8; 32]` (bytes `4..36`, 4 sub-blocks of 8 split-half nibble bytes each)
pub fn dequantize_nvfp4_row(raw: &[u8], out: &mut [f32]) -> CoreResult<()> {
    let num_elements = out.len();
    if num_elements % QK_NVFP4 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "NVFP4 element count must be divisible by 64",
        ));
    }
    let blocks = num_elements / QK_NVFP4;
    let expected_bytes = blocks
        .checked_mul(BLOCK_NVFP4_BYTES)
        .ok_or(CoreError::ArtifactCorrupted("NVFP4 byte count overflow"))?;
    if raw.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF NVFP4 tensor byte length mismatch",
        ));
    }

    for (b, blk) in raw.chunks_exact(BLOCK_NVFP4_BYTES).enumerate() {
        let d = &blk[0..4];
        let qs = &blk[4..36];
        let base = b * QK_NVFP4;
        for s in 0..4 {
            let scale = ue4m3_to_f32_checked(d[s])?;
            let sub_base = base + s * QK_NVFP4_SUB;
            for j in 0..8 {
                let byte = qs[s * 8 + j];
                out[sub_base + j] = f32::from(KVALUES_FP4[usize::from(byte & 0x0F)]) * scale;
                out[sub_base + j + 8] = f32::from(KVALUES_FP4[usize::from(byte >> 4)]) * scale;
            }
        }
    }
    Ok(())
}

/// Decodes GGML `NVFP4` blocks (`block_nvfp4`: 36 bytes per 64 elements) into `Vec<f32>`.
pub fn decode_nvfp4_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    let mut out = vec![0.0_f32; num_elements];
    dequantize_nvfp4_row(raw, &mut out)?;
    Ok(out)
}

/// Computes the exact dot product between a GGML `NVFP4` quantized row and an `f32` vector `x`.
pub fn dot_nvfp4_f32(raw_row: &[u8], x: &[f32]) -> CoreResult<f32> {
    let num_elements = x.len();
    if num_elements % QK_NVFP4 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "NVFP4 dot product length must be divisible by 64",
        ));
    }
    let blocks = num_elements / QK_NVFP4;
    let expected_bytes = blocks
        .checked_mul(BLOCK_NVFP4_BYTES)
        .ok_or(CoreError::ArtifactCorrupted("NVFP4 byte count overflow"))?;
    if raw_row.len() != expected_bytes {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF NVFP4 row byte length mismatch",
        ));
    }

    let mut acc = 0.0_f32;
    for (blk, x_blk) in raw_row
        .chunks_exact(BLOCK_NVFP4_BYTES)
        .zip(x.chunks_exact(QK_NVFP4))
    {
        let d = &blk[0..4];
        let qs = &blk[4..36];
        for s in 0..4 {
            let scale = ue4m3_to_f32_checked(d[s])?;
            let x_sub = &x_blk[s * QK_NVFP4_SUB..(s + 1) * QK_NVFP4_SUB];
            let mut sub_sum = 0.0_f32;
            for j in 0..8 {
                let byte = qs[s * 8 + j];
                let q_lo = f32::from(KVALUES_FP4[usize::from(byte & 0x0F)]);
                let q_hi = f32::from(KVALUES_FP4[usize::from(byte >> 4)]);
                sub_sum += q_lo * x_sub[j] + q_hi * x_sub[j + 8];
            }
            acc += scale * sub_sum;
        }
    }
    Ok(acc)
}

/// Decodes GGML `Q4_1` blocks (`20` bytes per `32` elements: `d: f16`, `m: f16`, `qs: [u8; 16]`).
pub fn decode_q4_1_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % 32 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q4_1 element count must be divisible by 32",
        ));
    }
    let expected = (num_elements / 32)
        .checked_mul(20)
        .ok_or(CoreError::ArtifactCorrupted("Q4_1 byte count overflow"))?;
    if raw.len() != expected {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q4_1 tensor byte length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.chunks_exact(20).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qs = &blk[4..20];
        let base = b * 32;
        for j in 0..16 {
            out[base + j] = f32::from(qs[j] & 0x0f) * d + m;
            out[base + j + 16] = f32::from(qs[j] >> 4) * d + m;
        }
    }
    Ok(out)
}

/// Decodes GGML `Q5_0` blocks (`22` bytes per `32` elements: `d: f16`, `qh: u32`, `qs: [u8; 16]`).
pub fn decode_q5_0_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % 32 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q5_0 element count must be divisible by 32",
        ));
    }
    let expected = (num_elements / 32)
        .checked_mul(22)
        .ok_or(CoreError::ArtifactCorrupted("Q5_0 byte count overflow"))?;
    if raw.len() != expected {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q5_0 tensor byte length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.chunks_exact(22).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let base = b * 32;
        for j in 0..16 {
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let x0 = (i32::from(qs[j] & 0x0f) | (xh0 as i32)) - 16;
            let x1 = (i32::from(qs[j] >> 4) | (xh1 as i32)) - 16;
            out[base + j] = (x0 as f32) * d;
            out[base + j + 16] = (x1 as f32) * d;
        }
    }
    Ok(out)
}

/// Decodes GGML `Q5_1` blocks (`24` bytes per `32` elements: `d: f16`, `m: f16`, `qh: u32`, `qs: [u8; 16]`).
pub fn decode_q5_1_blocks(raw: &[u8], num_elements: usize) -> CoreResult<Vec<f32>> {
    if num_elements % 32 != 0 {
        return Err(CoreError::ArtifactCorrupted(
            "Q5_1 element count must be divisible by 32",
        ));
    }
    let expected = (num_elements / 32)
        .checked_mul(24)
        .ok_or(CoreError::ArtifactCorrupted("Q5_1 byte count overflow"))?;
    if raw.len() != expected {
        return Err(CoreError::ArtifactCorrupted(
            "GGUF Q5_1 tensor byte length mismatch",
        ));
    }
    let mut out = vec![0.0_f32; num_elements];
    for (b, blk) in raw.chunks_exact(24).enumerate() {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let base = b * 32;
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) as u8) << 4;
            let xh1 = (((qh >> (j + 16)) & 1) as u8) << 4;
            out[base + j] = f32::from((qs[j] & 0x0f) | xh0) * d + m;
            out[base + j + 16] = f32::from((qs[j] >> 4) | xh1) * d + m;
        }
    }
    Ok(out)
}

/// Decodes raw GGML bytes for any supported dense, legacy-quant, K-quant, IQ4, or NVFP4
/// tensor type into finite `f32` values.
pub fn decode_ggml_bytes_to_f32(
    ggml_type: u32,
    raw: &[u8],
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    let decoded = match ggml_type {
        GGML_TYPE_F32 => {
            let expected = num_elements
                .checked_mul(4)
                .ok_or(CoreError::ArtifactCorrupted("GGUF F32 byte count overflow"))?;
            if raw.len() != expected {
                return Err(CoreError::ArtifactCorrupted(
                    "GGUF F32 tensor byte length mismatch",
                ));
            }
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }
        GGML_TYPE_F16 => decode_f16_le_bytes_to_f32(raw).ok_or(CoreError::ArtifactCorrupted(
            "GGUF F16 tensor byte length not even",
        ))?,
        GGML_TYPE_BF16 => decode_bf16_le_bytes_to_f32(raw).ok_or(CoreError::ArtifactCorrupted(
            "GGUF BF16 tensor byte length not even",
        ))?,
        GGML_TYPE_Q4_0 => crate::decode_q4_0_bytes(raw, num_elements)?,
        GGML_TYPE_Q4_1 => decode_q4_1_blocks(raw, num_elements)?,
        GGML_TYPE_Q5_0 => decode_q5_0_blocks(raw, num_elements)?,
        GGML_TYPE_Q5_1 => decode_q5_1_blocks(raw, num_elements)?,
        GGML_TYPE_Q8_0 => crate::decode_q8_0_bytes(raw, num_elements)?,
        GGML_TYPE_Q2_K => decode_q2_k_blocks(raw, num_elements)?,
        GGML_TYPE_Q3_K => decode_q3_k_blocks(raw, num_elements)?,
        GGML_TYPE_Q4_K => decode_q4_k_blocks(raw, num_elements)?,
        GGML_TYPE_Q5_K => decode_q5_k_blocks(raw, num_elements)?,
        GGML_TYPE_Q6_K => decode_q6_k_blocks(raw, num_elements)?,
        GGML_TYPE_IQ4_NL => decode_iq4_nl_blocks(raw, num_elements)?,
        GGML_TYPE_IQ2_S => decode_iq2_s_blocks(raw, num_elements)?,
        GGML_TYPE_IQ4_XS => decode_iq4_xs_blocks(raw, num_elements)?,
        GGML_TYPE_NVFP4 => decode_nvfp4_blocks(raw, num_elements)?,
        _ => {
            return Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "loader-gguf",
                format!("unsupported GGUF tensor type {ggml_type} for f32 decoding"),
            ));
        }
    };

    if decoded.len() != num_elements {
        return Err(CoreError::ArtifactCorrupted(
            "decoded GGUF tensor element count mismatch",
        ));
    }
    if decoded.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NumericalFault(
            "decoded GGUF tensor contains non-finite values",
        ));
    }
    Ok(decoded)
}

/// Alias for [`decode_ggml_bytes_to_f32`].
pub fn dequantize_row_ggml(
    ggml_type: u32,
    raw: &[u8],
    num_elements: usize,
) -> CoreResult<Vec<f32>> {
    decode_ggml_bytes_to_f32(ggml_type, raw, num_elements)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_dtype::f32_to_f16;

    fn pack_scales_mins_k4(sc: [u8; 8], mn: [u8; 8]) -> [u8; 12] {
        let mut packed = [0_u8; 12];
        for j in 0..4 {
            packed[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            packed[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
            packed[j + 8] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
        }
        packed
    }

    #[test]
    fn block_spec_matches_ggml_definitions() {
        assert_eq!(ggml_type_block_spec(GGML_TYPE_F32).unwrap(), (1, 4));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_F16).unwrap(), (1, 2));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q4_0).unwrap(), (32, 18));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q4_1).unwrap(), (32, 20));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q5_0).unwrap(), (32, 22));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q5_1).unwrap(), (32, 24));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q8_0).unwrap(), (32, 34));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q2_K).unwrap(), (256, 84));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q3_K).unwrap(), (256, 110));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q4_K).unwrap(), (256, 144));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q5_K).unwrap(), (256, 176));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_Q6_K).unwrap(), (256, 210));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_IQ4_NL).unwrap(), (32, 18));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_IQ2_S).unwrap(), (256, 82));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_IQ4_XS).unwrap(), (256, 136));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_BF16).unwrap(), (1, 2));
        assert_eq!(ggml_type_block_spec(GGML_TYPE_NVFP4).unwrap(), (64, 36));
        assert_eq!(ggml_type_block_size(GGML_TYPE_NVFP4).unwrap(), (64, 36));
        assert_eq!(
            ggml_type_block_spec(999).unwrap_err().quant_code(),
            Some(QuantErrorCode::UnknownFormat)
        );

        // Verify Q4_1 / Q5_0 / Q5_1 exact block decoding on 32-element reference blocks.
        let d_bits = f32_to_f16(0.5).to_le_bytes();
        let m_bits = f32_to_f16(-1.0).to_le_bytes();
        let mut q5_0 = [0_u8; 22];
        q5_0[0..2].copy_from_slice(&d_bits);
        q5_0[2..6].copy_from_slice(&(1_u32 | (1_u32 << 16)).to_le_bytes());
        q5_0[6] = 0x32; // lo=2 (+16 -> 18 - 16 = +2 -> +1.0), hi=3 (+16 -> 19 - 16 = +3 -> +1.5)
        let dec50 = decode_ggml_bytes_to_f32(GGML_TYPE_Q5_0, &q5_0, 32).unwrap();
        assert!((dec50[0] - 1.0).abs() < 1e-6);
        assert!((dec50[16] - 1.5).abs() < 1e-6);
        assert!((dec50[1] - (-8.0)).abs() < 1e-6);

        let mut q4_1 = [0_u8; 20];
        q4_1[0..2].copy_from_slice(&d_bits);
        q4_1[2..4].copy_from_slice(&m_bits);
        q4_1[4] = 0x42; // lo=2 -> 0.0, hi=4 -> 1.0
        let dec41 = decode_ggml_bytes_to_f32(GGML_TYPE_Q4_1, &q4_1, 32).unwrap();
        assert!((dec41[0] - 0.0).abs() < 1e-6);
        assert!((dec41[16] - 1.0).abs() < 1e-6);

        let mut q5_1 = [0_u8; 24];
        q5_1[0..2].copy_from_slice(&d_bits);
        q5_1[2..4].copy_from_slice(&m_bits);
        q5_1[4..8].copy_from_slice(&(1_u32 << 16).to_le_bytes());
        q5_1[8] = 0x22; // lo=2 -> 0.0, hi=2+16=18 -> 8.0
        let dec51 = decode_ggml_bytes_to_f32(GGML_TYPE_Q5_1, &q5_1, 32).unwrap();
        assert!((dec51[0] - 0.0).abs() < 1e-6);
        assert!((dec51[16] - 8.0).abs() < 1e-6);
    }

    #[test]
    fn nvfp4_ue4m3_dequantize_and_dot_match_exact_reference() {
        assert_eq!(ue4m3_to_f32(0x00), 0.0);
        assert_eq!(ue4m3_to_f32(0x7F), 0.0);
        // exp = 7, man = 0 => raw = 1.0 => 0.5
        assert!((ue4m3_to_f32(0x38) - 0.5).abs() < 1e-7);
        // exp = 8, man = 4 => raw = 1.5 * 2 = 3.0 => 1.5
        assert!((ue4m3_to_f32(0x44) - 1.5).abs() < 1e-7);
        // Subnormal: exp = 0, man = 4 => raw = 4 * 2^-9 = 2^-7 => 2^-8
        assert!((ue4m3_to_f32(0x04) - 2.0_f32.powi(-8)).abs() < 1e-9);

        // Two NVFP4 blocks = 128 elements = 72 bytes.
        let mut raw = vec![0_u8; 2 * BLOCK_NVFP4_BYTES];
        let scales_b0: [u8; 4] = [0x38, 0x40, 0x00, 0x44];
        let scales_b1: [u8; 4] = [0x04, 0x7F, 0x3C, 0x30];
        raw[0..4].copy_from_slice(&scales_b0);
        for i in 0..32 {
            let lo = (i % 16) as u8;
            let hi = ((i * 5 + 3) % 16) as u8;
            raw[4 + i] = lo | (hi << 4);
        }
        raw[36..40].copy_from_slice(&scales_b1);
        for i in 0..32 {
            let lo = ((i * 7 + 1) % 16) as u8;
            let hi = ((15 - (i % 16)) % 16) as u8;
            raw[40 + i] = lo | (hi << 4);
        }

        let mut row = vec![0.0_f32; 128];
        dequantize_nvfp4_row(&raw, &mut row).unwrap();
        let via_ggml = dequantize_row_ggml(GGML_TYPE_NVFP4, &raw, 128).unwrap();
        assert_eq!(row, via_ggml);

        let mut expected = vec![0.0_f32; 128];
        for b in 0..2 {
            let blk = &raw[b * 36..(b + 1) * 36];
            let d = &blk[0..4];
            let qs = &blk[4..36];
            for s in 0..4 {
                let scale = ue4m3_to_f32(d[s]);
                for j in 0..8 {
                    let byte = qs[s * 8 + j];
                    expected[b * 64 + s * 16 + j] =
                        f32::from(KVALUES_FP4[usize::from(byte & 0x0F)]) * scale;
                    expected[b * 64 + s * 16 + j + 8] =
                        f32::from(KVALUES_FP4[usize::from(byte >> 4)]) * scale;
                }
            }
        }
        for (a, b) in row.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "nvfp4 mismatch: {a} vs {b}");
        }
        // Spot-check sub-block 2 of block 0 (scale=0x00) and sub-block 1 of block 1 (scale=0x7F).
        assert!(row[32..48].iter().all(|&v| v == 0.0));
        assert!(row[80..96].iter().all(|&v| v == 0.0));

        let x: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.125).collect();
        let dot_ref: f32 = expected.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let dot_fast = dot_nvfp4_f32(&raw, &x).unwrap();
        assert!(
            (dot_fast - dot_ref).abs() < 1e-4,
            "nvfp4 dot mismatch: {dot_fast} vs {dot_ref}"
        );

        // Reject unaligned lengths and mismatched byte counts.
        assert!(dequantize_nvfp4_row(&raw, &mut vec![0.0; 63]).is_err());
        assert!(dequantize_nvfp4_row(&raw[..70], &mut vec![0.0; 128]).is_err());
        assert!(dot_nvfp4_f32(&raw, &x[..63]).is_err());
        assert!(dot_nvfp4_f32(&raw[..36], &x).is_err());
    }

    #[test]
    fn q4_k_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.25);
        let dmin_bits = f32_to_f16(0.125);
        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);
        let sc = [1, 5, 17, 63, 2, 19, 44, 61];
        let mn = [0, 3, 12, 40, 7, 21, 50, 62];
        let scales = pack_scales_mins_k4(sc, mn);

        for j in 0..8 {
            assert_eq!(get_scale_min_k4(j, &scales), (sc[j], mn[j]));
        }

        let mut blk = vec![0_u8; 144];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
        blk[4..16].copy_from_slice(&scales);
        for i in 0..128 {
            let lo = (i % 16) as u8;
            let hi = ((i * 7 + 3) % 16) as u8;
            blk[16 + i] = lo | (hi << 4);
        }

        let decoded = decode_q4_k_blocks(&blk, 256).unwrap();
        assert_eq!(decoded.len(), 256);

        let mut expected = Vec::with_capacity(256);
        for chunk_idx in 0..4 {
            let q = &blk[16 + chunk_idx * 32..16 + (chunk_idx + 1) * 32];
            let d1 = d * f32::from(sc[chunk_idx * 2]);
            let m1 = dmin * f32::from(mn[chunk_idx * 2]);
            let d2 = d * f32::from(sc[chunk_idx * 2 + 1]);
            let m2 = dmin * f32::from(mn[chunk_idx * 2 + 1]);
            for &byte in q {
                expected.push(d1 * f32::from(byte & 0x0f) - m1);
            }
            for &byte in q {
                expected.push(d2 * f32::from(byte >> 4) - m2);
            }
        }
        for (a, b) in decoded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "q4_k mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn q5_k_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.5);
        let dmin_bits = f32_to_f16(0.25);
        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);
        let sc = [2, 9, 20, 55, 3, 18, 37, 60];
        let mn = [1, 4, 15, 33, 6, 25, 48, 59];
        let scales = pack_scales_mins_k4(sc, mn);

        let mut blk = vec![0_u8; 176];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
        blk[4..16].copy_from_slice(&scales);
        for i in 0..32 {
            blk[16 + i] = ((i * 19 + 5) & 0xff) as u8;
        }
        for i in 0..128 {
            let lo = ((i * 3 + 1) % 16) as u8;
            let hi = ((i * 5 + 2) % 16) as u8;
            blk[48 + i] = lo | (hi << 4);
        }

        let decoded = decode_q5_k_blocks(&blk, 256).unwrap();
        assert_eq!(decoded.len(), 256);

        let mut expected = Vec::with_capacity(256);
        let qh = &blk[16..48];
        for chunk_idx in 0..4 {
            let ql = &blk[48 + chunk_idx * 32..48 + (chunk_idx + 1) * 32];
            let u1 = 1_u8 << (2 * chunk_idx);
            let u2 = 2_u8 << (2 * chunk_idx);
            let d1 = d * f32::from(sc[chunk_idx * 2]);
            let m1 = dmin * f32::from(mn[chunk_idx * 2]);
            let d2 = d * f32::from(sc[chunk_idx * 2 + 1]);
            let m2 = dmin * f32::from(mn[chunk_idx * 2 + 1]);
            for l in 0..32 {
                let q = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                expected.push(d1 * f32::from(q) - m1);
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                expected.push(d2 * f32::from(q) - m2);
            }
        }
        for (a, b) in decoded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "q5_k mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn q6_k_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.125);
        let d = f16_to_f32(d_bits);

        let mut blk = vec![0_u8; 210];
        for (i, slot) in blk.iter_mut().enumerate().take(128) {
            *slot = ((i * 11 + 7) & 0xff) as u8;
        }
        for i in 0..64 {
            blk[128 + i] = ((i * 23 + 13) & 0xff) as u8;
        }
        for i in 0..16 {
            let sc = (i as i8) * 5 - 35;
            blk[192 + i] = sc as u8;
        }
        blk[208..210].copy_from_slice(&d_bits.to_le_bytes());

        let decoded = decode_q6_k_blocks(&blk, 256).unwrap();
        assert_eq!(decoded.len(), 256);

        let mut expected = vec![0.0_f32; 256];
        for half in 0..2 {
            let ql = &blk[half * 64..(half + 1) * 64];
            let qh = &blk[128 + half * 32..128 + (half + 1) * 32];
            let sc = &blk[192 + half * 8..192 + (half + 1) * 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = i32::from((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) - 32;
                let q2 = i32::from((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) - 32;
                let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                expected[half * 128 + l] = d * f32::from(sc[is] as i8) * (q1 as f32);
                expected[half * 128 + l + 32] = d * f32::from(sc[is + 2] as i8) * (q2 as f32);
                expected[half * 128 + l + 64] = d * f32::from(sc[is + 4] as i8) * (q3 as f32);
                expected[half * 128 + l + 96] = d * f32::from(sc[is + 6] as i8) * (q4 as f32);
            }
        }
        for (a, b) in decoded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "q6_k mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn iq4_nl_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.0625);
        let d = f16_to_f32(d_bits);

        let mut blk = vec![0_u8; 18];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..16 {
            let lo = j as u8;
            let hi = (15 - j) as u8;
            blk[2 + j] = lo | (hi << 4);
        }

        let decoded = decode_iq4_nl_blocks(&blk, 32).unwrap();
        assert_eq!(decoded.len(), 32);
        for j in 0..16 {
            let exp_lo = d * f32::from(KVALUES_IQ4NL[j]);
            let exp_hi = d * f32::from(KVALUES_IQ4NL[15 - j]);
            assert!((decoded[j] - exp_lo).abs() < 1e-6);
            assert!((decoded[j + 16] - exp_hi).abs() < 1e-6);
        }
    }

    #[test]
    fn iq4_xs_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.03125);
        let d = f16_to_f32(d_bits);
        let sub_scales: [u8; 8] = [0, 7, 15, 31, 32, 40, 55, 63];

        let mut scales_h = 0_u16;
        let mut scales_l = [0_u8; 4];
        for (ib, &ls) in sub_scales.iter().enumerate() {
            scales_l[ib / 2] |= (ls & 0x0f) << (4 * (ib % 2));
            scales_h |= u16::from((ls >> 4) & 0x03) << (2 * ib);
        }

        let mut blk = vec![0_u8; 136];
        blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
        blk[2..4].copy_from_slice(&scales_h.to_le_bytes());
        blk[4..8].copy_from_slice(&scales_l);
        for i in 0..128 {
            let lo = (i % 16) as u8;
            let hi = ((i * 5 + 1) % 16) as u8;
            blk[8 + i] = lo | (hi << 4);
        }

        let decoded = decode_iq4_xs_blocks(&blk, 256).unwrap();
        assert_eq!(decoded.len(), 256);
        for (ib, &ls) in sub_scales.iter().enumerate() {
            let dl = d * ((i32::from(ls) - 32) as f32);
            for j in 0..16 {
                let byte = blk[8 + ib * 16 + j];
                let exp_lo = dl * f32::from(KVALUES_IQ4NL[usize::from(byte & 0x0f)]);
                let exp_hi = dl * f32::from(KVALUES_IQ4NL[usize::from(byte >> 4)]);
                assert!((decoded[ib * 32 + j] - exp_lo).abs() < 1e-6);
                assert!((decoded[ib * 32 + j + 16] - exp_hi).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn q2_k_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.25);
        let dmin_bits = f32_to_f16(0.125);
        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);

        let mut blk = vec![0_u8; 84];
        for (i, slot) in blk[0..16].iter_mut().enumerate() {
            let sc = ((i * 3 + 1) & 0x0f) as u8;
            let mn = ((i * 5 + 2) & 0x0f) as u8;
            *slot = sc | (mn << 4);
        }
        for i in 0..64 {
            blk[16 + i] = ((i * 37 + 11) & 0xff) as u8;
        }
        blk[80..82].copy_from_slice(&d_bits.to_le_bytes());
        blk[82..84].copy_from_slice(&dmin_bits.to_le_bytes());

        let decoded = decode_ggml_bytes_to_f32(GGML_TYPE_Q2_K, &blk, 256).unwrap();
        assert_eq!(decoded.len(), 256);

        let mut expected = Vec::with_capacity(256);
        let mut is = 0_usize;
        for half in 0..2 {
            let q = &blk[16 + half * 32..16 + (half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let sc0 = blk[is];
                is += 1;
                let dl0 = d * f32::from(sc0 & 0x0f);
                let ml0 = dmin * f32::from(sc0 >> 4);
                for &qb in &q[0..16] {
                    expected.push(dl0 * f32::from((qb >> shift) & 0x03) - ml0);
                }

                let sc1 = blk[is];
                is += 1;
                let dl1 = d * f32::from(sc1 & 0x0f);
                let ml1 = dmin * f32::from(sc1 >> 4);
                for &qb in &q[16..32] {
                    expected.push(dl1 * f32::from((qb >> shift) & 0x03) - ml1);
                }
            }
        }

        // Spot-check hand-computed values:
        // Element 0: half=0, j=0, l=0 -> sc0 = (1 | (2 << 4)), dl0 = 0.25 * 1 = 0.25, ml0 = 0.125 * 2 = 0.25,
        // q[0] = 11 -> (11 & 3) = 3 -> 0.25 * 3 - 0.25 = 0.5.
        assert!((decoded[0] - 0.5).abs() < 1e-6);

        for (a, b) in decoded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "q2_k mismatch: {a} vs {b}");
        }
    }

    fn pack_q3_k_scales(sc: [u8; 16]) -> [u8; 12] {
        let mut out = [0_u8; 12];
        for i in 0..8 {
            out[i] = (sc[i] & 0x0f) | ((sc[i + 8] & 0x0f) << 4);
        }
        for i in 0..4 {
            out[8 + i] = ((sc[i] >> 4) & 0x03)
                | (((sc[i + 4] >> 4) & 0x03) << 2)
                | (((sc[i + 8] >> 4) & 0x03) << 4)
                | (((sc[i + 12] >> 4) & 0x03) << 6);
        }
        out
    }

    #[test]
    fn q3_k_decoder_matches_exact_reference() {
        let d_bits = f32_to_f16(0.125);
        let d = f16_to_f32(d_bits);
        let sc_unpacked: [u8; 16] = [0, 5, 12, 19, 25, 31, 32, 33, 40, 44, 49, 53, 57, 60, 62, 63];
        let packed_scales = pack_q3_k_scales(sc_unpacked);
        assert_eq!(unpack_q3_k_scales(&packed_scales), sc_unpacked);

        let mut blk = vec![0_u8; 110];
        for (i, slot) in blk[0..32].iter_mut().enumerate() {
            *slot = ((i * 29 + 3) & 0xff) as u8;
        }
        for i in 0..64 {
            blk[32 + i] = ((i * 41 + 7) & 0xff) as u8;
        }
        blk[96..108].copy_from_slice(&packed_scales);
        blk[108..110].copy_from_slice(&d_bits.to_le_bytes());

        let decoded = decode_ggml_bytes_to_f32(GGML_TYPE_Q3_K, &blk, 256).unwrap();
        assert_eq!(decoded.len(), 256);

        let mut expected = Vec::with_capacity(256);
        let hm = &blk[0..32];
        let mut is = 0_usize;
        let mut m = 1_u8;
        for half in 0..2 {
            let q = &blk[32 + half * 32..32 + (half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let dl0 = d * ((i32::from(sc_unpacked[is]) - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let qv =
                        i32::from((q[l] >> shift) & 0x03) - if (hm[l] & m) != 0 { 0 } else { 4 };
                    expected.push(dl0 * (qv as f32));
                }
                let dl1 = d * ((i32::from(sc_unpacked[is]) - 32) as f32);
                is += 1;
                for l in 0..16 {
                    let qv = i32::from((q[l + 16] >> shift) & 0x03)
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    expected.push(dl1 * (qv as f32));
                }
                m = m.wrapping_shl(1);
            }
        }

        // Spot-check hand-computed value for element 0:
        // sc_unpacked[0] = 0 -> dl0 = 0.125 * (0 - 32) = -4.0.
        // q[0] = 7 -> (7 & 3) = 3; hm[0] = 3 -> (3 & 1) != 0 -> sub 0 -> qv = 3.
        // value = -4.0 * 3 = -12.0.
        assert!((decoded[0] - (-12.0)).abs() < 1e-6);

        for (a, b) in decoded.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "q3_k mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn q56_iq2_s_decoder_matches_exact_ggml_reference_with_sign_flips_and_high_bits() {
        assert_eq!(ggml_tensor_byte_len(GGML_TYPE_IQ2_S, 512).unwrap(), 164);

        let d0_bits = f32_to_f16(0.5);
        let d1_bits = f32_to_f16(0.25);
        let mut raw = vec![0_u8; 164];

        // Block 0: exercise all 4 high-bit pairs in qh, distinct low/high scale nibbles, and signs.
        raw[0..2].copy_from_slice(&d0_bits.to_le_bytes());
        for i in 0..32 {
            raw[2 + i] = ((i * 29 + 1) & 0xff) as u8; // qs_lo
            raw[34 + i] = ((i * 17 + 0x55) & 0xff) as u8; // signs
        }
        for ib in 0..8 {
            raw[66 + ib] = ((ib * 0x39 + 0x1b) & 0xff) as u8; // qh
            raw[74 + ib] = ((ib as u8) & 0x0f) | ((((15 - ib) as u8) & 0x0f) << 4); // scales
        }
        // Block 1: spot-check index 0 (0x0808080808080808) and index 1023 (0x2b2b2b2b2b2b2b2b)
        raw[82..84].copy_from_slice(&d1_bits.to_le_bytes());
        raw[84] = 0x00; // l=0 -> grid_idx = 0
        raw[85] = 0xff; // l=1 -> with qh bit 2..3 = 0b11 -> grid_idx = 1023
        raw[82 + 34] = 0b1010_0101; // signs for l=0
        raw[82 + 35] = 0b0000_0001; // sign flip on element 0 of l=1
        raw[82 + 66] = 0b0000_1100; // qh[0]: bits 0..1=0 for l=0, bits 2..3=3 for l=1
        raw[82 + 74] = 0x31; // scales[0]: lo=1 (db0 = 0.25 * 1.5 * 0.25 = 0.09375), hi=3

        let decoded = decode_iq2_s_blocks(&raw, 512).unwrap();
        let via_dispatch = dequantize_row_ggml(GGML_TYPE_IQ2_S, &raw, 512).unwrap();
        assert_eq!(decoded, via_dispatch);

        // Hand-verify block 1, l=0 (elements 256..264): grid[0] = [8; 8], db0 = 0.09375 -> ±0.75.
        let db0_b1 = f16_to_f32(d1_bits) * (0.5 + 1.0) * 0.25;
        for j in 0..8 {
            let sign = if (0b1010_0101_u8 & (1 << j)) != 0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            assert!((decoded[256 + j] - db0_b1 * 8.0 * sign).abs() < 1e-6);
        }
        // Hand-verify block 1, l=1 (elements 264..272): grid[1023] = [0x2b = 43; 8], sign flip on j=0.
        assert!((decoded[264] - (-db0_b1 * 43.0)).abs() < 1e-6);
        assert!((decoded[265] - (db0_b1 * 43.0)).abs() < 1e-6);

        // Verify block 0 exhaustively against independent C-formula reference.
        let d0 = f16_to_f32(d0_bits);
        for ib32 in 0..8 {
            let sc = raw[74 + ib32];
            let db = [
                d0 * (0.5 + f32::from(sc & 0x0f)) * 0.25,
                d0 * (0.5 + f32::from(sc >> 4)) * 0.25,
            ];
            for l in 0..4 {
                let q_lo = raw[2 + ib32 * 4 + l];
                let q_hi = (usize::from(raw[66 + ib32]) << (8 - 2 * l)) & 0x300;
                let g = IQ2S_GRID[usize::from(q_lo) | q_hi].to_le_bytes();
                let sm = raw[34 + ib32 * 4 + l];
                for (j, &gv) in g.iter().enumerate() {
                    let s = if (sm & (1 << j)) != 0 { -1.0 } else { 1.0 };
                    let expected = db[l / 2] * f32::from(gv) * s;
                    let idx = ib32 * 32 + l * 8 + j;
                    assert!(
                        (decoded[idx] - expected).abs() < 1e-6,
                        "iq2_s mismatch at {idx}"
                    );
                }
            }
        }

        // Reject unaligned element count or mismatched byte length.
        assert!(decode_iq2_s_blocks(&raw, 255).is_err());
        assert!(decode_iq2_s_blocks(&raw[..160], 512).is_err());
    }
}
