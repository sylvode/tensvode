//! Zero-LUT pure-ALU 4D implicit lattice SWAR codec (`tv.ds_ih4_swar_v1`, DS.6 / Q75).
//!
//! Supports all 9 exact half-bit rates (`0.5..=4.5 bpw`, `B_4 in {2, 4, 6, 8, 10, 12, 14, 16, 18}`
//! bits per 4 weights) with zero lookup tables and pure-register 8-op 4-point Hadamard butterfly
//! decoding.

use tensvode_core_dtype::{f16_to_f32, f32_to_f16};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};

/// All 9 discrete half-bit rates supported by `tv.ds_ih4_swar_v1` (`B_4 in {2..=18}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ih4Rate {
    Bpw05,
    Bpw10,
    Bpw15,
    Bpw20,
    Bpw25,
    Bpw30,
    Bpw35,
    Bpw40,
    Bpw45,
}

impl Ih4Rate {
    /// Canonical ascending array of all 9 half-bit rates (`0.5..=4.5 bpw`).
    pub const ALL: [Self; 9] = [
        Self::Bpw05,
        Self::Bpw10,
        Self::Bpw15,
        Self::Bpw20,
        Self::Bpw25,
        Self::Bpw30,
        Self::Bpw35,
        Self::Bpw40,
        Self::Bpw45,
    ];

    /// Total packed bits `B_4` per 4-weight micro-vector (`2, 4, ..., 18`).
    #[must_use]
    pub const fn bits_per_4(self) -> u8 {
        match self {
            Self::Bpw05 => 2,
            Self::Bpw10 => 4,
            Self::Bpw15 => 6,
            Self::Bpw20 => 8,
            Self::Bpw25 => 10,
            Self::Bpw30 => 12,
            Self::Bpw35 => 14,
            Self::Bpw40 => 16,
            Self::Bpw45 => 18,
        }
    }

    /// Nominal bits-per-weight scaled by 100 (`50, 100, ..., 450`).
    #[must_use]
    pub const fn bpw_x100(self) -> u32 {
        (self.bits_per_4() as u32) * 25
    }

    /// Frozen per-rate 4-coordinate transform-domain bit allocation `(b0, b1, b2, b3)`
    /// summing to `B_4`.
    #[must_use]
    pub const fn bit_allocation(self) -> [u8; 4] {
        match self {
            Self::Bpw05 => [1, 1, 0, 0],
            Self::Bpw10 => [1, 1, 1, 1],
            Self::Bpw15 => [2, 2, 1, 1],
            Self::Bpw20 => [2, 2, 2, 2],
            Self::Bpw25 => [3, 3, 2, 2],
            Self::Bpw30 => [3, 3, 3, 3],
            Self::Bpw35 => [4, 4, 3, 3],
            Self::Bpw40 => [4, 4, 4, 4],
            Self::Bpw45 => [5, 5, 4, 4],
        }
    }

    /// Parses a rate from its packed bit width `B_4 in {2, 4, ..., 18}`.
    pub fn from_bits_per_4(bits_per_4: u8) -> CoreResult<Self> {
        match bits_per_4 {
            2 => Ok(Self::Bpw05),
            4 => Ok(Self::Bpw10),
            6 => Ok(Self::Bpw15),
            8 => Ok(Self::Bpw20),
            10 => Ok(Self::Bpw25),
            12 => Ok(Self::Bpw30),
            14 => Ok(Self::Bpw35),
            16 => Ok(Self::Bpw40),
            18 => Ok(Self::Bpw45),
            _ => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "Ih4Rate::from_bits_per_4",
                format!("unsupported IH-4 bits_per_4={bits_per_4}; expected even value in 2..=18"),
            )),
        }
    }
}

/// Exact 8-op unnormalized 4-point Hadamard butterfly (`H_4 * c`, DS.6 / DS.10):
///
/// `t0 = c0 + c1`, `t1 = c0 - c1`, `t2 = c2 + c3`, `t3 = c2 - c3`;
/// `w = [t0 + t2, t1 + t3, t0 - t2, t1 - t3]`.
#[inline]
#[must_use]
pub fn ih4_butterfly_4(c: [f32; 4]) -> [f32; 4] {
    let t0 = c[0] + c[1];
    let t1 = c[0] - c[1];
    let t2 = c[2] + c[3];
    let t3 = c[2] - c[3];
    [t0 + t2, t1 + t3, t0 - t2, t1 - t3]
}

/// Orthogonal 4-point Hadamard transform `0.5 * H_4 * x` (self-inverse: `T(T(x)) == x`).
#[inline]
#[must_use]
pub fn ih4_ortho_transform_4(x: [f32; 4]) -> [f32; 4] {
    let b = ih4_butterfly_4(x);
    [0.5 * b[0], 0.5 * b[1], 0.5 * b[2], 0.5 * b[3]]
}

/// Pure-register zero-LUT ALU decoder for a single `B_4`-bit 4D implicit lattice quad (`Q75`).
///
/// - For `B_4 == 2` (`0.5 bpw`): decodes the 4D orthogonal diagonal half-lattice directly via
///   bitwise `(code & 1)` and `(code >> 1)` into a 4-element half-add butterfly pulse
///   `{[-1,0,-1,0], [0,+1,0,+1], [0,-1,0,-1], [+1,0,+1,0]} * scale`.
/// - For `B_4 in {4..=18}`: unpacks 4 coordinates `(q0, q1, q2, q3)` on the odd/half-integer
///   centered grid `(2*q + 1 - 2^b_t) << (b_max - b_t)` and applies `0.5 * scale * H_4 * c`.
#[inline]
#[must_use]
pub fn ih4_decode_quad_alu(code: u32, rate: Ih4Rate, scale: f32) -> [f32; 4] {
    let half_s = 0.5_f32 * scale;
    if rate == Ih4Rate::Bpw05 {
        let q0 = (code & 1) as i32;
        let q1 = ((code >> 1) & 1) as i32;
        let c0 = (2 * q0 - 1) as f32;
        let c1 = (2 * q1 - 1) as f32;
        let t0 = c0 + c1;
        let t1 = c0 - c1;
        return [half_s * t0, half_s * t1, half_s * t0, half_s * t1];
    }

    let [b0, b1, b2, b3] = rate.bit_allocation();
    let b_max = b0;
    let q0 = code & ((1_u32 << b0) - 1);
    let q1 = (code >> b0) & ((1_u32 << b1) - 1);
    let q2 = (code >> (b0 + b1)) & ((1_u32 << b2) - 1);
    let q3 = (code >> (b0 + b1 + b2)) & ((1_u32 << b3) - 1);

    let c0 = decode_coord_alu(q0, b0, b_max);
    let c1 = decode_coord_alu(q1, b1, b_max);
    let c2 = decode_coord_alu(q2, b2, b_max);
    let c3 = decode_coord_alu(q3, b3, b_max);

    let w = ih4_butterfly_4([c0, c1, c2, c3]);
    [half_s * w[0], half_s * w[1], half_s * w[2], half_s * w[3]]
}

#[inline]
fn decode_coord_alu(q: u32, bits: u8, b_max: u8) -> f32 {
    let centered = (2 * (q as i32) + 1) - (1_i32 << bits);
    let shifted = centered << (b_max - bits);
    shifted as f32
}

#[inline]
fn encode_coord_alu(c_val: f32, scale: f32, bits: u8, b_max: u8) -> u32 {
    let step = (1_u32 << (b_max - bits)) as f32;
    let levels = (1_u32 << bits) as f32;
    let q_f = ((c_val / (scale * step)) + (levels - 1.0_f32)) * 0.5_f32;
    q_f.round_ties_even().clamp(0.0_f32, levels - 1.0_f32) as u32
}

/// Encoded `tv.ds_ih4_swar_v1` weight tensor using `u32` SWAR bitplanes and FP16 per-group scales.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ih4SwarTensor {
    pub rate: Ih4Rate,
    pub group_size: usize,
    pub num_elements: usize,
    /// Little-endian FP16 per-group scales (`2` bytes per group).
    pub scales_f16_le: Vec<u8>,
    /// LSB0 `u32` SWAR bitplane words packing `num_elements / 4` `B_4`-bit quad codes.
    pub swar_words: Vec<u32>,
}

impl Ih4SwarTensor {
    /// Expected number of `u32` SWAR words for `num_elements` at `rate`.
    pub fn expected_swar_words(num_elements: usize, rate: Ih4Rate) -> CoreResult<usize> {
        if num_elements == 0 || !num_elements.is_multiple_of(4) {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "tv.ds_ih4_swar_v1",
                format!("IH-4 num_elements ({num_elements}) must be a positive multiple of 4"),
            ));
        }
        let num_quads = num_elements / 4;
        let total_bits = num_quads
            .checked_mul(usize::from(rate.bits_per_4()))
            .ok_or_else(|| {
                CoreError::quant(
                    QuantErrorCode::BlockGeometry,
                    "tv.ds_ih4_swar_v1",
                    "IH-4 total bit count overflow",
                )
            })?;
        Ok(total_bits.div_ceil(32))
    }
}

fn validate_ih4_scale_f16(scale_bits: u16, context: &'static str) -> CoreResult<f32> {
    if scale_bits == 0x8000 || (scale_bits & 0x8000) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("negative or -0.0 FP16 scale 0x{scale_bits:04x} rejected"),
        ));
    }
    let s = f16_to_f32(scale_bits);
    if !s.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("non-finite FP16 scale 0x{scale_bits:04x} rejected"),
        ));
    }
    Ok(s)
}

fn pack_codes_u32_swar(codes: &[u32], bits_per_code: u8) -> CoreResult<Vec<u32>> {
    let b = u32::from(bits_per_code);
    let mask = (1_u32 << b) - 1;
    let total_bits = codes
        .len()
        .checked_mul(usize::from(bits_per_code))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_ih4_swar",
                "SWAR bit length overflow",
            )
        })?;
    let mut words = Vec::with_capacity(total_bits.div_ceil(32));
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    for &c in codes {
        if c > mask {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "encode_ih4_swar",
                format!("quad code 0x{c:x} exceeds {bits_per_code}-bit mask"),
            ));
        }
        acc |= u64::from(c) << acc_bits;
        acc_bits += b;
        if acc_bits >= 32 {
            words.push((acc & 0xFFFF_FFFF) as u32);
            acc >>= 32;
            acc_bits -= 32;
        }
    }
    if acc_bits > 0 {
        words.push((acc & 0xFFFF_FFFF) as u32);
    }
    Ok(words)
}

fn validate_swar_header(encoded: &Ih4SwarTensor, context: &'static str) -> CoreResult<usize> {
    if encoded.group_size == 0 || !encoded.group_size.is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!(
                "IH-4 group_size ({}) must be a positive multiple of 4",
                encoded.group_size
            ),
        ));
    }
    let expected_words = Ih4SwarTensor::expected_swar_words(encoded.num_elements, encoded.rate)?;
    if encoded.swar_words.len() != expected_words {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!(
                "IH-4 swar_words len {} != expected {expected_words}",
                encoded.swar_words.len()
            ),
        ));
    }
    let num_groups = encoded.num_elements.div_ceil(encoded.group_size);
    if encoded.scales_f16_le.len() != num_groups * 2 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!(
                "IH-4 scales byte len {} != expected {}",
                encoded.scales_f16_le.len(),
                num_groups * 2
            ),
        ));
    }
    // Validate strictly zero-padded high tail bits in the final u32 SWAR word.
    let total_bits = (encoded.num_elements / 4) * usize::from(encoded.rate.bits_per_4());
    let rem_bits = total_bits % 32;
    if rem_bits != 0
        && let Some(&last_word) = encoded.swar_words.last()
    {
        let tail_mask = !((1_u32 << rem_bits) - 1);
        if (last_word & tail_mask) != 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                context,
                format!("dirty non-zero SWAR tail bits in final word 0x{last_word:08x}"),
            ));
        }
    }
    Ok(num_groups)
}

struct SwarBitReader<'a> {
    words: &'a [u32],
    word_idx: usize,
    acc: u64,
    acc_bits: u32,
}

impl<'a> SwarBitReader<'a> {
    fn new(words: &'a [u32]) -> Self {
        Self {
            words,
            word_idx: 0,
            acc: 0,
            acc_bits: 0,
        }
    }

    #[inline]
    fn read_code(&mut self, bits: u32) -> u32 {
        if self.acc_bits < bits {
            self.acc |= u64::from(self.words[self.word_idx]) << self.acc_bits;
            self.word_idx += 1;
            self.acc_bits += 32;
        }
        let mask = (1_u64 << bits) - 1;
        let code = (self.acc & mask) as u32;
        self.acc >>= bits;
        self.acc_bits -= bits;
        code
    }
}

/// Encodes `values` (length a positive multiple of 4) into `tv.ds_ih4_swar_v1` at `rate`.
pub fn encode_ih4_swar(
    values: &[f32],
    rate: Ih4Rate,
    group_size: usize,
) -> CoreResult<Ih4SwarTensor> {
    if values.is_empty() || !values.len().is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ih4_swar",
            format!(
                "IH-4 values length ({}) must be a positive multiple of 4",
                values.len()
            ),
        ));
    }
    if group_size == 0 || !group_size.is_multiple_of(4) {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "encode_ih4_swar",
            format!("IH-4 group_size ({group_size}) must be a positive multiple of 4"),
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "encode_ih4_swar",
            "non-finite weight rejected during IH-4 SWAR encode",
        ));
    }

    let [b0, b1, b2, b3] = rate.bit_allocation();
    let b_max = b0;
    let max_grid = ((1_u32 << b_max) - 1) as f32;
    let num_groups = values.len().div_ceil(group_size);
    let num_quads = values.len() / 4;

    let mut scales_f16_le = Vec::with_capacity(num_groups * 2);
    let mut quad_codes = Vec::with_capacity(num_quads);

    for group in values.chunks(group_size) {
        let active_coords = if rate == Ih4Rate::Bpw05 { 2 } else { 4 };
        let mut transformed = Vec::with_capacity(group.len() / 4);
        let mut max_c_active = 0.0_f32;
        let mut sum_abs_active = 0.0_f64;
        for quad in group.as_chunks::<4>().0 {
            let c = ih4_ortho_transform_4([quad[0], quad[1], quad[2], quad[3]]);
            for &cv in c.iter().take(active_coords) {
                let a = cv.abs();
                max_c_active = max_c_active.max(a);
                sum_abs_active += f64::from(a);
            }
            transformed.push(c);
        }

        let (scale_f16, scale_eff) = if max_c_active == 0.0 {
            (0x0000_u16, 0.0_f32)
        } else {
            // Exact Parseval L2-optimal scale in the orthogonal H_4 transform domain.
            let s_raw = if matches!(rate, Ih4Rate::Bpw05 | Ih4Rate::Bpw10) {
                (sum_abs_active / ((transformed.len() * active_coords) as f64)) as f32
            } else {
                let mut s = max_c_active / max_grid;
                for _ in 0..3 {
                    let mut num = 0.0_f64;
                    let mut den = 0.0_f64;
                    for c in &transformed {
                        let qs = [
                            encode_coord_alu(c[0], s, b0, b_max),
                            encode_coord_alu(c[1], s, b1, b_max),
                            encode_coord_alu(c[2], s, b2, b_max),
                            encode_coord_alu(c[3], s, b3, b_max),
                        ];
                        let gs = [
                            decode_coord_alu(qs[0], b0, b_max),
                            decode_coord_alu(qs[1], b1, b_max),
                            decode_coord_alu(qs[2], b2, b_max),
                            decode_coord_alu(qs[3], b3, b_max),
                        ];
                        for t in 0..4 {
                            num += f64::from(c[t]) * f64::from(gs[t]);
                            den += f64::from(gs[t]) * f64::from(gs[t]);
                        }
                    }
                    if den > 0.0 && num > 0.0 {
                        s = (num / den) as f32;
                    }
                }
                s
            };
            let s_f16 = f32_to_f16(s_raw);
            let s_eff = validate_ih4_scale_f16(s_f16, "encode_ih4_swar")?;
            if s_eff == 0.0 {
                return Err(CoreError::quant(
                    QuantErrorCode::ScaleUnderflowOrNan,
                    "encode_ih4_swar",
                    format!("non-zero IH-4 group scale {s_raw:e} underflowed FP16 to 0"),
                ));
            }
            (s_f16, s_eff)
        };
        scales_f16_le.extend_from_slice(&scale_f16.to_le_bytes());

        for c in &transformed {
            if scale_eff == 0.0 {
                quad_codes.push(0);
                continue;
            }
            let code = if rate == Ih4Rate::Bpw05 {
                let q0 = u32::from(c[0] >= 0.0);
                let q1 = u32::from(c[1] >= 0.0);
                q0 | (q1 << 1)
            } else {
                let q0 = encode_coord_alu(c[0], scale_eff, b0, b_max);
                let q1 = encode_coord_alu(c[1], scale_eff, b1, b_max);
                let q2 = encode_coord_alu(c[2], scale_eff, b2, b_max);
                let q3 = encode_coord_alu(c[3], scale_eff, b3, b_max);
                q0 | (q1 << b0) | (q2 << (b0 + b1)) | (q3 << (b0 + b1 + b2))
            };
            quad_codes.push(code);
        }
    }

    let swar_words = pack_codes_u32_swar(&quad_codes, rate.bits_per_4())?;
    Ok(Ih4SwarTensor {
        rate,
        group_size,
        num_elements: values.len(),
        scales_f16_le,
        swar_words,
    })
}

/// Decodes a `tv.ds_ih4_swar_v1` tensor back to `Vec<f32>` via pure-register ALU butterfly.
pub fn decode_ih4_swar(encoded: &Ih4SwarTensor) -> CoreResult<Vec<f32>> {
    let num_groups = validate_swar_header(encoded, "decode_ih4_swar")?;
    let mut scales = Vec::with_capacity(num_groups);
    for g in 0..num_groups {
        let bits = u16::from_le_bytes([
            encoded.scales_f16_le[g * 2],
            encoded.scales_f16_le[g * 2 + 1],
        ]);
        scales.push(validate_ih4_scale_f16(bits, "decode_ih4_swar")?);
    }

    let b4 = u32::from(encoded.rate.bits_per_4());
    let quads_per_group = encoded.group_size / 4;
    let total_quads = encoded.num_elements / 4;
    let mut reader = SwarBitReader::new(&encoded.swar_words);
    let mut out = Vec::with_capacity(encoded.num_elements);

    for q_idx in 0..total_quads {
        let scale = scales[q_idx / quads_per_group];
        let code = reader.read_code(b4);
        let w = ih4_decode_quad_alu(code, encoded.rate, scale);
        out.extend_from_slice(&w);
    }
    Ok(out)
}

/// Fused zero-LUT pure-register ALU decode + FP32 dot product (`tv.ds_ih4_swar_v1`, Q75).
///
/// Decodes each 4-weight quad in scalar registers without materializing a dequantized weight buffer.
pub fn ih4_swar_dot_f32(encoded: &Ih4SwarTensor, x: &[f32]) -> CoreResult<f32> {
    let num_groups = validate_swar_header(encoded, "ih4_swar_dot_f32")?;
    if x.len() != encoded.num_elements {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            "ih4_swar_dot_f32",
            format!(
                "dot vector length {} != encoded num_elements {}",
                x.len(),
                encoded.num_elements
            ),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            "ih4_swar_dot_f32",
            "non-finite activation vector rejected",
        ));
    }

    let mut scales = Vec::with_capacity(num_groups);
    for g in 0..num_groups {
        let bits = u16::from_le_bytes([
            encoded.scales_f16_le[g * 2],
            encoded.scales_f16_le[g * 2 + 1],
        ]);
        scales.push(validate_ih4_scale_f16(bits, "ih4_swar_dot_f32")?);
    }

    let b4 = u32::from(encoded.rate.bits_per_4());
    let quads_per_group = encoded.group_size / 4;
    let mut reader = SwarBitReader::new(&encoded.swar_words);
    let mut acc = 0.0_f32;

    for (q_idx, xq) in x.as_chunks::<4>().0.iter().enumerate() {
        let scale = scales[q_idx / quads_per_group];
        let code = reader.read_code(b4);
        let w = ih4_decode_quad_alu(code, encoded.rate, scale);
        acc += w[0] * xq[0] + w[1] * xq[1] + w[2] * xq[2] + w[3] * xq[3];
    }
    Ok(acc)
}
