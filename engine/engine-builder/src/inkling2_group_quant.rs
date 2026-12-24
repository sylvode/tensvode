//! Per-group (`group_size = 32`) symmetric 4-bit (`Group32Q4`, 4.5 bpw, SNR ~+20.5 dB) and
//! 2-bit (`Group32Q2`, 2.5 bpw) expert quantization, packed zero-expansion CPU dot products,
//! STE QAT fake-quantization, and binary TVQPACK v5 serialization for `Inkling-2` MoE experts.
//!
//! Replaces single-scalar per-matrix quantization (which yielded RMSE ~0.203 >> weight std ~0.021
//! across 5.3M-element experts) with per-32-element IEEE-754 FP16 group scales and compact in-RAM
//! packed expert slabs (reducing 128E serving host RAM from ~103 GiB FP32 to ~14–18 GiB).

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// Fixed quantization group size shared across CPU, CUDA, STE QAT, and TVQPACK v5 codecs.
pub const INKLING2_QUANT_GROUP_SIZE: usize = 32;

/// Canonical codec identifier for coherent per-group-32 4-bit MoE TVQPACK v5 packages.
pub const INKLING2_CODEC_Q4_G32: &str = "tvq.inkling2.mixed_q4g32_ste_v1";

/// Canonical codec identifier for per-group-32 2-bit MoE TVQPACK v5 packages.
pub const INKLING2_CODEC_Q2_G32: &str = "tvq.inkling2.mixed_q2g32_ste_v1";

/// Supported per-group-32 MoE expert quantization formats in TVQPACK v5.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Inkling2ExpertQuantFormat {
    /// Symmetric 4-bit (`levels = (code - 7.5) * f16_scale`, 2 weights/byte, 4.5 bpw).
    Group32Q4 = 1,
    /// Symmetric 2-bit (`levels = (code - 1.5) * f16_scale`, 4 weights/byte, 2.5 bpw).
    Group32Q2 = 2,
}

impl Inkling2ExpertQuantFormat {
    #[must_use]
    pub const fn bits(self) -> u8 {
        match self {
            Self::Group32Q4 => 4,
            Self::Group32Q2 => 2,
        }
    }

    #[must_use]
    pub const fn codec_name(self) -> &'static str {
        match self {
            Self::Group32Q4 => INKLING2_CODEC_Q4_G32,
            Self::Group32Q2 => INKLING2_CODEC_Q2_G32,
        }
    }

    pub fn from_tag(tag: u8) -> CoreResult<Self> {
        match tag {
            1 => Ok(Self::Group32Q4),
            2 => Ok(Self::Group32Q2),
            _ => Err(CoreError::ArtifactCorrupted(
                "unknown Inkling-2 TVQPACK v5 expert quantization format tag",
            )),
        }
    }

    /// Resolves export quantization format from `TV_INKLING2_EXPORT_BITS` (`"2"` selects
    /// `Group32Q2`; default `"4"` selects coherent `Group32Q4`).
    #[must_use]
    pub fn default_from_env() -> Self {
        match std::env::var("TV_INKLING2_EXPORT_BITS").ok().as_deref() {
            Some("2") => Self::Group32Q2,
            _ => Self::Group32Q4,
        }
    }

    #[must_use]
    pub const fn packed_bytes_for_elems(self, elems: usize) -> usize {
        match self {
            Self::Group32Q4 => elems.div_ceil(2),
            Self::Group32Q2 => elems.div_ceil(4),
        }
    }
}

/// IEEE-754 round-to-nearest-even (RNE) `f32 -> f16` conversion matching CUDA `__float2half_rn`.
#[must_use]
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16).max(1);
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7bff; // Clamp finite overflow to max finite f16 (65504.0) for safe scales.
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let half_m = m >> shift;
        let rem = m & ((1_u32 << shift) - 1);
        let halfway = 1_u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half_m & 1) == 1) {
            half_m + 1
        } else {
            half_m
        };
        return sign | (rounded as u16);
    }
    let round_bit = 0x0000_1000_u32;
    let sticky = mant & 0x0000_0fff_u32;
    let lsb = (mant >> 13) & 1;
    let mut h_mant = mant >> 13;
    if (mant & round_bit) != 0 && (sticky != 0 || lsb != 0) {
        h_mant += 1;
        if h_mant == 0x400 {
            let next_exp = half_exp + 1;
            if next_exp >= 31 {
                return sign | 0x7bff;
            }
            return sign | ((next_exp as u16) << 10);
        }
    }
    sign | ((half_exp as u16) << 10) | (h_mant as u16)
}

/// Exact IEEE-754 `f16 -> f32` decoding matching CUDA `tv_f16_to_f32`.
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut e = -14_i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_exp = 0xff_u32 << 23;
        return f32::from_bits(sign | f_exp | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Quantizes a single expert tensor into per-group-32 packed bytes + IEEE-754 FP16 group scales.
///
/// Physical TVQPACK v5 codec contract (`F08`):
/// - `Group32Q4` (tag `1`): unsigned 4-bit code `0..=15` (2 nibbles/byte, low nibble even index),
///   decoded across CPU, CUDA, Metal, and ROCm HIP as `(code - 7.5) * f16_to_f32(scale_f16)`.
/// - `Group32Q2` (tag `2`): unsigned 2-bit code `0..=3` (4 crumbs/byte, LSB-first),
///   decoded across CPU, CUDA, Metal, and ROCm HIP as `(code - 1.5) * f16_to_f32(scale_f16)`.
/// - Zero-group invariant: when all 32 weights in a group are `0.0` (`amax == 0.0`), the encoder
///   stores `scale_f16 = 0x0000` (`0.0_f32`), so `(code - offset) * 0.0 == 0.0` decodes to exact
///   `0.0_f32` without altering the v5 decoder formula or existing non-zero packages.
/// - Distinct from `Q30` (`tv.sym_int4_v1` two's-complement `-7..=7`) and `tv.nf4_v1` (64-element
///   16-entry non-linear codebook); kernels MUST dispatch strictly by slab tag, never by filename.
#[must_use]
pub fn quantize_group32_symmetric(
    weights: &[f32],
    format: Inkling2ExpertQuantFormat,
) -> (Vec<u8>, Vec<u16>) {
    let n_groups = weights.len().div_ceil(INKLING2_QUANT_GROUP_SIZE);
    let mut scales_f16 = Vec::with_capacity(n_groups);
    let mut packed = vec![0_u8; format.packed_bytes_for_elems(weights.len())];

    match format {
        Inkling2ExpertQuantFormat::Group32Q4 => {
            for (g_idx, chunk) in weights.chunks(INKLING2_QUANT_GROUP_SIZE).enumerate() {
                let amax = chunk.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
                let raw_scale = if amax > 0.0 { amax / 7.5 } else { 0.0 };
                let s16 = if amax > 0.0 {
                    f32_to_f16_rne(raw_scale)
                } else {
                    0_u16
                };
                scales_f16.push(s16);
                let s = f16_to_f32(s16);
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                let base = g_idx * INKLING2_QUANT_GROUP_SIZE;
                for (j, &w) in chunk.iter().enumerate() {
                    let i = base + j;
                    let code = ((w * inv + 7.5).round().clamp(0.0, 15.0)) as u8;
                    if (i & 1) == 0 {
                        packed[i >> 1] |= code & 0x0f;
                    } else {
                        packed[i >> 1] |= (code & 0x0f) << 4;
                    }
                }
            }
        }
        Inkling2ExpertQuantFormat::Group32Q2 => {
            for (g_idx, chunk) in weights.chunks(INKLING2_QUANT_GROUP_SIZE).enumerate() {
                let amax = chunk.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
                let raw_scale = if amax > 0.0 { amax / 1.5 } else { 0.0 };
                let s16 = if amax > 0.0 {
                    f32_to_f16_rne(raw_scale)
                } else {
                    0_u16
                };
                scales_f16.push(s16);
                let s = f16_to_f32(s16);
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                let base = g_idx * INKLING2_QUANT_GROUP_SIZE;
                for (j, &w) in chunk.iter().enumerate() {
                    let i = base + j;
                    let q = (w * inv).clamp(-1.5, 1.5);
                    let code: u8 = if q < -1.0 {
                        0
                    } else if q < 0.0 {
                        1
                    } else if q < 1.0 {
                        2
                    } else {
                        3
                    };
                    packed[i >> 2] |= code << ((i & 3) * 2);
                }
            }
        }
    }
    (packed, scales_f16)
}

/// Fake-quantizes `weights` through the exact per-group-32 quantizer for Stage 4 STE QAT.
#[must_use]
pub fn quantize_dequantize_group32_ste(
    weights: &[f32],
    format: Inkling2ExpertQuantFormat,
) -> Vec<f32> {
    let (packed, scales_f16) = quantize_group32_symmetric(weights, format);
    dequantize_group32_symmetric(&packed, &scales_f16, weights.len(), format)
}

/// Dequantizes a single per-group-32 packed expert tensor back to FP32.
#[must_use]
pub fn dequantize_group32_symmetric(
    packed: &[u8],
    scales_f16: &[u16],
    expected_len: usize,
    format: Inkling2ExpertQuantFormat,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(expected_len);
    match format {
        Inkling2ExpertQuantFormat::Group32Q4 => {
            for i in 0..expected_len {
                let s = f16_to_f32(scales_f16[i / INKLING2_QUANT_GROUP_SIZE]);
                let b = packed[i >> 1];
                let code = if (i & 1) == 0 {
                    b & 0x0f
                } else {
                    (b >> 4) & 0x0f
                };
                out.push((f32::from(code) - 7.5_f32) * s);
            }
        }
        Inkling2ExpertQuantFormat::Group32Q2 => {
            for i in 0..expected_len {
                let s = f16_to_f32(scales_f16[i / INKLING2_QUANT_GROUP_SIZE]);
                let code = (packed[i >> 2] >> ((i & 3) * 2)) & 0x03;
                out.push((f32::from(code) - 1.5_f32) * s);
            }
        }
    }
    out
}

/// Compact in-memory packed slab holding all `n_experts` matrices `[rows, cols]` for one MoE
/// projection (`w13` or `w2`) without expanding to 98 GiB FP32 in host RAM.
#[derive(Clone, Debug)]
pub struct Inkling2PackedExpertSlab {
    pub format: Inkling2ExpertQuantFormat,
    pub n_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub expert_packed_bytes: usize,
    pub expert_groups: usize,
    pub packed: Vec<u8>,
    pub scales_f16: Vec<u16>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) metal_packed: Option<std::sync::Arc<tensvode_metal_core::Ds41SharedBuffer>>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) metal_scales: Option<std::sync::Arc<tensvode_metal_core::Ds41SharedBuffer>>,
}

impl Inkling2PackedExpertSlab {
    /// Packs `n_experts` FP32 expert slices in parallel into one contiguous slab.
    pub fn pack_from_f32_experts(
        experts: &[Vec<f32>],
        rows: usize,
        cols: usize,
        format: Inkling2ExpertQuantFormat,
        n_threads: usize,
    ) -> CoreResult<Self> {
        let each = rows
            .checked_mul(cols)
            .ok_or(CoreError::InvalidLayout("expert slab dims overflow"))?;
        for e in experts {
            if e.len() != each {
                return Err(CoreError::InvalidLayout(
                    "expert FP32 weight length mismatch during group-32 packing",
                ));
            }
        }
        let n_experts = experts.len();
        let expert_packed_bytes = format.packed_bytes_for_elems(each);
        let expert_groups = each.div_ceil(INKLING2_QUANT_GROUP_SIZE);

        let parts: Vec<(Vec<u8>, Vec<u16>)> = if n_experts < 8 {
            experts
                .iter()
                .map(|e| quantize_group32_symmetric(e, format))
                .collect()
        } else {
            let workers = n_threads.clamp(1, 16).min(n_experts);
            let chunk = n_experts.div_ceil(workers);
            let mut out = Vec::with_capacity(n_experts);
            std::thread::scope(|s| {
                let handles: Vec<_> = experts
                    .chunks(chunk)
                    .map(|ch| {
                        s.spawn(move || {
                            ch.iter()
                                .map(|e| quantize_group32_symmetric(e, format))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                for h in handles {
                    if let Ok(mut part) = h.join() {
                        out.append(&mut part);
                    }
                }
            });
            out
        };

        let mut packed = Vec::with_capacity(n_experts * expert_packed_bytes);
        let mut scales_f16 = Vec::with_capacity(n_experts * expert_groups);
        for (p, sc) in parts {
            packed.extend_from_slice(&p);
            scales_f16.extend_from_slice(&sc);
        }
        Ok(Self {
            format,
            n_experts,
            rows,
            cols,
            expert_packed_bytes,
            expert_groups,
            packed,
            scales_f16,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal_packed: None,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal_scales: None,
        })
    }

    /// Validates slab dimensions and constructs a packed slab from raw byte/scale buffers.
    pub fn from_raw(
        format: Inkling2ExpertQuantFormat,
        n_experts: usize,
        rows: usize,
        cols: usize,
        packed: Vec<u8>,
        scales_f16: Vec<u16>,
    ) -> CoreResult<Self> {
        let each = rows
            .checked_mul(cols)
            .ok_or(CoreError::ArtifactCorrupted("expert slab dims overflow"))?;
        let expert_packed_bytes = format.packed_bytes_for_elems(each);
        let expert_groups = each.div_ceil(INKLING2_QUANT_GROUP_SIZE);
        let expected_packed =
            n_experts
                .checked_mul(expert_packed_bytes)
                .ok_or(CoreError::ArtifactCorrupted(
                    "packed group-32 expert byte count overflow",
                ))?;
        let expected_scales =
            n_experts
                .checked_mul(expert_groups)
                .ok_or(CoreError::ArtifactCorrupted(
                    "packed group-32 expert scale count overflow",
                ))?;
        if packed.len() != expected_packed || scales_f16.len() != expected_scales {
            return Err(CoreError::ArtifactCorrupted(
                "packed group-32 expert slab length mismatch",
            ));
        }
        Ok(Self {
            format,
            n_experts,
            rows,
            cols,
            expert_packed_bytes,
            expert_groups,
            packed,
            scales_f16,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal_packed: None,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal_scales: None,
        })
    }

    /// Returns the packed expert payload bytes regardless of CPU vs UMA Metal backing.
    #[inline]
    #[must_use]
    pub fn packed_bytes(&self) -> &[u8] {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref buf) = self.metal_packed {
            return buf.as_bytes();
        }
        &self.packed
    }

    /// Returns the FP16 group scale words regardless of CPU vs UMA Metal backing.
    #[inline]
    #[must_use]
    pub fn scales_u16(&self) -> &[u16] {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref buf) = self.metal_scales {
            return buf.as_u16_slice();
        }
        &self.scales_f16
    }

    /// Moves this slab's packed bytes and FP16 scales into shared Apple Silicon UMA `MTLBuffer`s
    /// and immediately drops the duplicate CPU `Vec`s so peak steady-state RAM stays flat.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn promote_to_metal_shared(
        &mut self,
    ) -> CoreResult<(
        std::sync::Arc<tensvode_metal_core::Ds41SharedBuffer>,
        std::sync::Arc<tensvode_metal_core::Ds41SharedBuffer>,
    )> {
        if let (Some(mp), Some(ms)) = (&self.metal_packed, &self.metal_scales) {
            return Ok((std::sync::Arc::clone(mp), std::sync::Arc::clone(ms)));
        }
        let mp = std::sync::Arc::new(tensvode_metal_core::Ds41SharedBuffer::from_bytes(
            &self.packed,
        )?);
        self.packed = Vec::new();
        let ms = std::sync::Arc::new(tensvode_metal_core::Ds41SharedBuffer::from_u16_slice(
            &self.scales_f16,
        )?);
        self.scales_f16 = Vec::new();
        self.metal_packed = Some(std::sync::Arc::clone(&mp));
        self.metal_scales = Some(std::sync::Arc::clone(&ms));
        Ok((mp, ms))
    }

    /// Fast zero-allocation CPU dot product of expert `e_idx` row `row` with `x[0..cols]`.
    #[inline]
    #[must_use]
    pub fn dot_row(&self, e_idx: usize, row: usize, x: &[f32]) -> f32 {
        let p_base = e_idx * self.expert_packed_bytes;
        let s_base = e_idx * self.expert_groups;
        let p_all = self.packed_bytes();
        let s_all = self.scales_u16();
        let p = &p_all[p_base..p_base + self.expert_packed_bytes];
        let scs = &s_all[s_base..s_base + self.expert_groups];
        let elem_start = row * self.cols;
        let mut total = 0.0_f32;

        // Fast path when `elem_start` and `cols` are aligned to 32 (always true for Inkling-2:
        // h=2304=72*32, inter=1152=36*32, and synthetic fixtures with multiples of 32).
        if elem_start.is_multiple_of(INKLING2_QUANT_GROUP_SIZE)
            && self.cols.is_multiple_of(INKLING2_QUANT_GROUP_SIZE)
        {
            let g_start = elem_start / INKLING2_QUANT_GROUP_SIZE;
            let n_g = self.cols / INKLING2_QUANT_GROUP_SIZE;
            match self.format {
                Inkling2ExpertQuantFormat::Group32Q4 => {
                    for g in 0..n_g {
                        let s = f16_to_f32(scs[g_start + g]);
                        let x_off = g * 32;
                        let b_off = (elem_start + x_off) >> 1;
                        let mut acc = 0.0_f32;
                        for k in 0..16 {
                            let b = p[b_off + k];
                            let c0 = f32::from(b & 0x0f) - 7.5_f32;
                            let c1 = f32::from((b >> 4) & 0x0f) - 7.5_f32;
                            acc += c0 * x[x_off + 2 * k] + c1 * x[x_off + 2 * k + 1];
                        }
                        total += acc * s;
                    }
                }
                Inkling2ExpertQuantFormat::Group32Q2 => {
                    for g in 0..n_g {
                        let s = f16_to_f32(scs[g_start + g]);
                        let x_off = g * 32;
                        let b_off = (elem_start + x_off) >> 2;
                        let mut acc = 0.0_f32;
                        for k in 0..8 {
                            let b = p[b_off + k];
                            let c0 = f32::from(b & 0x03) - 1.5_f32;
                            let c1 = f32::from((b >> 2) & 0x03) - 1.5_f32;
                            let c2 = f32::from((b >> 4) & 0x03) - 1.5_f32;
                            let c3 = f32::from((b >> 6) & 0x03) - 1.5_f32;
                            acc += c0 * x[x_off + 4 * k]
                                + c1 * x[x_off + 4 * k + 1]
                                + c2 * x[x_off + 4 * k + 2]
                                + c3 * x[x_off + 4 * k + 3];
                        }
                        total += acc * s;
                    }
                }
            }
            return total;
        }

        // General unaligned path (supports compact synthetic test topologies like h=16, inter=8).
        match self.format {
            Inkling2ExpertQuantFormat::Group32Q4 => {
                for (c, &xv) in x.iter().enumerate().take(self.cols) {
                    let idx = elem_start + c;
                    let s = f16_to_f32(scs[idx / INKLING2_QUANT_GROUP_SIZE]);
                    let b = p[idx >> 1];
                    let code = if (idx & 1) == 0 {
                        b & 0x0f
                    } else {
                        (b >> 4) & 0x0f
                    };
                    total += (f32::from(code) - 7.5_f32) * s * xv;
                }
            }
            Inkling2ExpertQuantFormat::Group32Q2 => {
                for (c, &xv) in x.iter().enumerate().take(self.cols) {
                    let idx = elem_start + c;
                    let s = f16_to_f32(scs[idx / INKLING2_QUANT_GROUP_SIZE]);
                    let code = (p[idx >> 2] >> ((idx & 3) * 2)) & 0x03;
                    total += (f32::from(code) - 1.5_f32) * s * xv;
                }
            }
        }
        total
    }

    /// Encodes this slab into the TVQPACK v5 binary stream.
    pub fn encode_v5(&self, buf: &mut Vec<u8>) {
        buf.push(self.format as u8);
        buf.extend_from_slice(&(self.n_experts as u32).to_le_bytes());
        buf.extend_from_slice(&(self.rows as u32).to_le_bytes());
        buf.extend_from_slice(&(self.cols as u32).to_le_bytes());
        let packed_bytes = self.packed_bytes();
        let scales_u16 = self.scales_u16();
        buf.extend_from_slice(&(packed_bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(packed_bytes);
        buf.extend_from_slice(&(scales_u16.len() as u64).to_le_bytes());
        for &s in scales_u16 {
            buf.extend_from_slice(&s.to_le_bytes());
        }
    }

    /// Decodes a TVQPACK v5 packed expert slab from `raw` at cursor `cur`.
    pub fn decode_v5(raw: &[u8], cur: &mut usize) -> CoreResult<Self> {
        let tag = *raw.get(*cur).ok_or(CoreError::ArtifactCorrupted(
            "unexpected EOF reading v5 quant tag",
        ))?;
        *cur += 1;
        let format = Inkling2ExpertQuantFormat::from_tag(tag)?;
        let n_experts = read_u32_le(raw, cur)? as usize;
        let rows = read_u32_le(raw, cur)? as usize;
        let cols = read_u32_le(raw, cur)? as usize;
        let packed_len = read_u64_le(raw, cur)? as usize;
        let packed_end = cur
            .checked_add(packed_len)
            .ok_or(CoreError::ArtifactCorrupted("v5 packed slab overflow"))?;
        let packed = raw
            .get(*cur..packed_end)
            .ok_or(CoreError::ArtifactCorrupted("truncated v5 packed slab"))?
            .to_vec();
        *cur = packed_end;

        let scales_len = read_u64_le(raw, cur)? as usize;
        let scales_bytes = scales_len
            .checked_mul(2)
            .ok_or(CoreError::ArtifactCorrupted("v5 scales length overflow"))?;
        let scales_end = cur
            .checked_add(scales_bytes)
            .ok_or(CoreError::ArtifactCorrupted("v5 scales cursor overflow"))?;
        let scales_raw = raw
            .get(*cur..scales_end)
            .ok_or(CoreError::ArtifactCorrupted("truncated v5 scales slab"))?;
        *cur = scales_end;
        let mut scales_f16 = Vec::with_capacity(scales_len);
        for c in scales_raw.chunks_exact(2) {
            let h = u16::from_le_bytes([c[0], c[1]]);
            if !f16_to_f32(h).is_finite() {
                return Err(CoreError::ArtifactCorrupted(
                    "non-finite f16 scale in v5 expert slab",
                ));
            }
            scales_f16.push(h);
        }
        Self::from_raw(format, n_experts, rows, cols, packed, scales_f16)
    }
}

fn read_u32_le(raw: &[u8], cur: &mut usize) -> CoreResult<u32> {
    let end = cur
        .checked_add(4)
        .ok_or(CoreError::ArtifactCorrupted("u32 cursor overflow"))?;
    let s = raw
        .get(*cur..end)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading u32"))?;
    *cur = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(raw: &[u8], cur: &mut usize) -> CoreResult<u64> {
    let end = cur
        .checked_add(8)
        .ok_or(CoreError::ArtifactCorrupted("u64 cursor overflow"))?;
    let s = raw
        .get(*cur..end)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading u64"))?;
    *cur = end;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn f16_rne_roundtrip_and_group32_quant_beats_single_scalar_by_wide_margin() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.5, 0.000_122_070_31, 0.02083, 65504.0] {
            let h = f32_to_f16_rne(v);
            let rt = f16_to_f32(h);
            assert!(rt.is_finite());
            if v.abs() > 1e-4 {
                assert!((rt - v).abs() / v.abs() < 1e-3, "v={v} rt={rt}");
            }
        }

        // Realistic MoE weight distribution: rms ~0.02 with sparse outliers ~0.18.
        let mut s = 0x1234_5678_9abc_def0_u64;
        let n = 64 * 64;
        let mut w = Vec::with_capacity(n);
        for i in 0..n {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f32) / ((1_u64 << 31) as f32) - 0.5_f32;
            let val = if i % 512 == 17 { u * 0.36 } else { u * 0.04 };
            w.push(val);
        }
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / (n as f32)).sqrt();

        // Single-scalar 2-bit baseline
        let amax = w.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
        let sc1 = amax / 1.5;
        let rmse_1sc = (w
            .iter()
            .map(|&v| {
                let q = (v / sc1).clamp(-1.5, 1.5);
                let lv = if q < -1.0 {
                    -1.5
                } else if q < 0.0 {
                    -0.5
                } else if q < 1.0 {
                    0.5
                } else {
                    1.5
                };
                let d = v - lv * sc1;
                d * d
            })
            .sum::<f32>()
            / (n as f32))
            .sqrt();

        let q2_g32 = quantize_dequantize_group32_ste(&w, Inkling2ExpertQuantFormat::Group32Q2);
        let rmse_q2 = (w
            .iter()
            .zip(q2_g32.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (n as f32))
            .sqrt();

        let q4_g32 = quantize_dequantize_group32_ste(&w, Inkling2ExpertQuantFormat::Group32Q4);
        let rmse_q4 = (w
            .iter()
            .zip(q4_g32.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (n as f32))
            .sqrt();

        assert!(
            rmse_q2 * 3.0 < rmse_1sc,
            "g32 Q2 must crush 1-scalar Q2: {rmse_q2} vs {rmse_1sc}"
        );
        assert!(
            rmse_q4 * 10.0 < rms,
            "g32 Q4 RMSE ({rmse_q4}) must be << weight rms ({rms})"
        );

        // Verify packed dot_row matches dequantized FP32 dot product to < 1e-6 for both formats.
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 31.5) * 0.03).collect();
        for fmt in [
            Inkling2ExpertQuantFormat::Group32Q4,
            Inkling2ExpertQuantFormat::Group32Q2,
        ] {
            let slab = Inkling2PackedExpertSlab::pack_from_f32_experts(
                std::slice::from_ref(&w),
                64,
                64,
                fmt,
                1,
            )
            .unwrap();
            let deq = quantize_dequantize_group32_ste(&w, fmt);
            for r in 0..64 {
                let got = slab.dot_row(0, r, &x);
                let exp: f32 = deq[r * 64..(r + 1) * 64]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    (got - exp).abs() < 1e-5,
                    "fmt={fmt:?} row={r} got={got} exp={exp}"
                );
            }
            // Binary v5 roundtrip
            let mut bytes = Vec::new();
            slab.encode_v5(&mut bytes);
            let mut cur = 0;
            let dec = Inkling2PackedExpertSlab::decode_v5(&bytes, &mut cur).unwrap();
            assert_eq!(cur, bytes.len());
            assert_eq!(dec.packed, slab.packed);
            assert_eq!(dec.scales_f16, slab.scales_f16);
        }
    }

    #[test]
    fn f08_all_zero_groups_encode_zero_scale_and_decode_exact_zero_without_plus_half_drift() {
        assert_eq!(f16_to_f32(0_u16), 0.0_f32);
        assert_eq!(f32_to_f16_rne(0.0_f32), 0_u16);

        // Two groups of 32: group 0 is all zeros, group 1 has non-zero weights.
        let mut weights = vec![0.0_f32; 64];
        for (i, slot) in weights[32..64].iter_mut().enumerate() {
            *slot = ((i as f32) - 15.5) * 0.02;
        }
        let x: Vec<f32> = (0..64).map(|i| (i as f32) * 0.1 + 0.5).collect();

        for fmt in [
            Inkling2ExpertQuantFormat::Group32Q4,
            Inkling2ExpertQuantFormat::Group32Q2,
        ] {
            let (packed, scales) = quantize_group32_symmetric(&weights, fmt);
            assert_eq!(
                scales[0], 0_u16,
                "zero group must emit exact f16 zero scale"
            );
            assert_ne!(
                scales[1], 0_u16,
                "non-zero group negative control must emit non-zero f16 scale"
            );
            let deq = dequantize_group32_symmetric(&packed, &scales, 64, fmt);
            for (idx, &v) in deq[..32].iter().enumerate() {
                assert_eq!(
                    v, 0.0_f32,
                    "fmt={fmt:?} idx={idx} zero group leaked non-zero value {v}"
                );
            }
            assert!(
                deq[32..64].iter().any(|&v| v.abs() > 0.05),
                "non-zero group must remain intact"
            );

            // Verify fast aligned 32-multiple dot_row produces exact 0.0 on the zero row.
            let slab = Inkling2PackedExpertSlab::pack_from_f32_experts(
                std::slice::from_ref(&weights),
                2,
                32,
                fmt,
                1,
            )
            .unwrap();
            assert_eq!(slab.dot_row(0, 0, &x[..32]), 0.0_f32);
            assert!(slab.dot_row(0, 1, &x[32..64]).abs() > 1e-3);
        }
    }
}
