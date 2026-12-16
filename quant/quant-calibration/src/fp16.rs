//! Bit-exact IEEE-754 binary16 (FP16) RNE conversion, LSB0 bit packing, and pure-ALU
//! IH-4 SWAR 4D implicit lattice helpers aligned bit-for-bit with `tensvode-quant-codec`.

use tensvode_quant_core::{CoreError, CoreResult, QuantErrorCode};

/// Converts an IEEE-754 `f32` to binary16 (`FP16`) raw bits using exact single-step
/// round-to-nearest-even (RNE).
#[must_use]
pub fn f32_to_f16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp32 = ((bits >> 23) & 0xFF) as i32;
    let mant32 = bits & 0x007F_FFFF;

    if exp32 == 0xFF {
        if mant32 == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant32 >> 13) as u16) | 0x0200;
        return sign | 0x7C00 | payload;
    }

    let unbiased = exp32 - 127;
    if exp32 == 0 || unbiased < -25 {
        return sign;
    }

    if unbiased < -14 {
        // Subnormal binary16: value = q * 2^-24 where sig = (1 << 23) | mant32.
        let sig = 0x0080_0000_u32 | mant32;
        let shift = (-1 - unbiased) as u32; // in 14..=24
        let q = sig >> shift;
        let guard_bit = 1_u32 << (shift - 1);
        let guard = (sig & guard_bit) != 0;
        let sticky = (sig & (guard_bit - 1)) != 0;
        let round_up = guard && (sticky || (q & 1) != 0);
        let q_rounded = q + u32::from(round_up);
        return sign | (q_rounded as u16);
    }

    let mut exp_out = unbiased + 15;
    let guard = (mant32 & (1_u32 << 12)) != 0;
    let sticky = (mant32 & ((1_u32 << 12) - 1)) != 0;
    let lsb = ((mant32 >> 13) & 1) != 0;
    let round_up = guard && (sticky || lsb);
    let mut mant_out = (mant32 >> 13) + u32::from(round_up);
    if mant_out >= 0x0400 {
        mant_out = 0;
        exp_out += 1;
    }
    if exp_out >= 31 {
        return sign | 0x7C00;
    }
    sign | ((exp_out as u16) << 10) | (mant_out as u16)
}

/// Converts IEEE-754 binary16 (`FP16`) raw bits to `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits) & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mut mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut exp32 = 113_u32; // 127 - 14
        while (mant & 0x0400) == 0 {
            mant <<= 1;
            exp32 -= 1;
        }
        let mant32 = (mant & 0x03FF) << 13;
        return f32::from_bits(sign | (exp32 << 23) | mant32);
    }

    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }

    let exp32 = exp + 112; // exp - 15 + 127
    f32::from_bits(sign | (exp32 << 23) | (mant << 13))
}

/// Canonicalizes negative zero FP16 (`0x8000`) to `+0.0` (`0x0000`).
#[inline]
#[must_use]
pub const fn canonical_f16_bits(bits: u16) -> u16 {
    if bits == 0x8000 { 0x0000 } else { bits }
}

/// Validates and narrows a non-negative FP32 scale to FP16 store-then-read `(bits, f32)`.
///
/// Rejects non-finite scales, negative scales, `-0.0`, and non-zero scales that underflow
/// to `0.0` in FP16 (`QuantErrorCode::ScaleUnderflowOrNan`, exit 53).
pub fn store_then_read_positive_f16_scale(
    raw_scale: f32,
    allow_zero: bool,
    context: &'static str,
) -> CoreResult<(u16, f32)> {
    if !raw_scale.is_finite() || raw_scale < 0.0 || raw_scale.to_bits() == 0x8000_0000 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("invalid scale {raw_scale:e}; expected non-negative finite value"),
        ));
    }
    if raw_scale == 0.0 {
        if allow_zero {
            return Ok((0x0000, 0.0));
        }
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            "zero scale forbidden for non-zero group",
        ));
    }
    let bits = f32_to_f16_rne(raw_scale);
    if bits == 0x8000 || (bits & 0x8000) != 0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("negative or -0.0 FP16 scale 0x{bits:04x} rejected"),
        ));
    }
    let eff = f16_to_f32(bits);
    if !eff.is_finite() {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("scale {raw_scale:e} overflowed FP16 to non-finite 0x{bits:04x}"),
        ));
    }
    if eff == 0.0 {
        return Err(CoreError::quant(
            QuantErrorCode::ScaleUnderflowOrNan,
            context,
            format!("non-zero scale {raw_scale:e} underflowed FP16 to 0"),
        ));
    }
    Ok((bits, eff))
}

/// Packs unsigned `bits`-wide codes into a compact LSB0 byte stream (zero-padded tail).
pub fn bits_pack_lsb0(codes: &[u32], bits: u8, context: &'static str) -> CoreResult<Vec<u8>> {
    if bits == 0 || bits > 32 {
        return Err(CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            format!("bit width {bits} outside 1..=32"),
        ));
    }
    let mask = if bits == 32 {
        u32::MAX
    } else {
        (1_u32 << bits) - 1
    };
    let total_bits = codes.len().checked_mul(usize::from(bits)).ok_or_else(|| {
        CoreError::quant(
            QuantErrorCode::BlockGeometry,
            context,
            "bit length overflow",
        )
    })?;
    let mut out = Vec::with_capacity(total_bits.div_ceil(8));
    let mut acc = 0_u64;
    let mut acc_bits = 0_u32;
    let b = u32::from(bits);
    for (idx, &code) in codes.iter().enumerate() {
        if code > mask {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                context,
                format!("code[{idx}]=0x{code:x} exceeds {bits}-bit mask"),
            ));
        }
        acc |= u64::from(code) << acc_bits;
        acc_bits += b;
        while acc_bits >= 8 {
            out.push((acc & 0xFF) as u8);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if acc_bits > 0 {
        out.push((acc & 0xFF) as u8);
    }
    Ok(out)
}

/// Returns the frozen 4-coordinate IH-4 bit allocation `(b0, b1, b2, b3)` for `B_4 in {2..=18}`.
pub fn ih4_bit_allocation(rate_bits_per_4: u8) -> CoreResult<[u8; 4]> {
    match rate_bits_per_4 {
        2 => Ok([1, 1, 0, 0]),
        4 => Ok([1, 1, 1, 1]),
        6 => Ok([2, 2, 1, 1]),
        8 => Ok([2, 2, 2, 2]),
        10 => Ok([3, 3, 2, 2]),
        12 => Ok([3, 3, 3, 3]),
        14 => Ok([4, 4, 3, 3]),
        16 => Ok([4, 4, 4, 4]),
        18 => Ok([5, 5, 4, 4]),
        _ => Err(CoreError::quant(
            QuantErrorCode::UnknownFormat,
            "ih4_bit_allocation",
            format!(
                "unsupported IH-4 rate_bits_per_4={rate_bits_per_4}; expected even value in 2..=18"
            ),
        )),
    }
}

/// Exact 8-op unnormalized 4-point Hadamard butterfly `H_4 * c`.
#[inline]
#[must_use]
pub fn ih4_butterfly_4(c: [f32; 4]) -> [f32; 4] {
    let t0 = c[0] + c[1];
    let t1 = c[0] - c[1];
    let t2 = c[2] + c[3];
    let t3 = c[2] - c[3];
    [t0 + t2, t1 + t3, t0 - t2, t1 - t3]
}

/// Self-inverse orthogonal 4-point Hadamard transform `0.5 * H_4 * x`.
#[inline]
#[must_use]
pub fn ih4_ortho_transform_4(x: [f32; 4]) -> [f32; 4] {
    let b = ih4_butterfly_4(x);
    [0.5 * b[0], 0.5 * b[1], 0.5 * b[2], 0.5 * b[3]]
}

#[inline]
#[must_use]
pub fn ih4_decode_coord_alu(q: u32, bits: u8, b_max: u8) -> f32 {
    let centered = (2 * (q as i32) + 1) - (1_i32 << bits);
    let shifted = centered << (b_max - bits);
    shifted as f32
}

#[inline]
#[must_use]
pub fn ih4_encode_coord_alu(c_val: f32, scale: f32, bits: u8, b_max: u8) -> u32 {
    let step = (1_u32 << (b_max - bits)) as f32;
    let levels = (1_u32 << bits) as f32;
    let q_f = ((c_val / (scale * step)) + (levels - 1.0_f32)) * 0.5_f32;
    q_f.round_ties_even().clamp(0.0_f32, levels - 1.0_f32) as u32
}

/// Pure-register zero-LUT ALU decoder for a single `B_4`-bit IH-4 SWAR quad (`tv.ds_ih4_swar_v1`).
#[must_use]
pub fn ih4_decode_quad_alu(
    code: u32,
    rate_bits_per_4: u8,
    bit_alloc: [u8; 4],
    scale: f32,
) -> [f32; 4] {
    let half_s = 0.5_f32 * scale;
    if rate_bits_per_4 == 2 {
        let q0 = (code & 1) as i32;
        let q1 = ((code >> 1) & 1) as i32;
        let c0 = (2 * q0 - 1) as f32;
        let c1 = (2 * q1 - 1) as f32;
        let t0 = c0 + c1;
        let t1 = c0 - c1;
        return [half_s * t0, half_s * t1, half_s * t0, half_s * t1];
    }
    let [b0, b1, b2, b3] = bit_alloc;
    let b_max = b0;
    let q0 = code & ((1_u32 << b0) - 1);
    let q1 = (code >> b0) & ((1_u32 << b1) - 1);
    let q2 = (code >> (b0 + b1)) & ((1_u32 << b2) - 1);
    let q3 = (code >> (b0 + b1 + b2)) & ((1_u32 << b3) - 1);

    let c0 = ih4_decode_coord_alu(q0, b0, b_max);
    let c1 = ih4_decode_coord_alu(q1, b1, b_max);
    let c2 = ih4_decode_coord_alu(q2, b2, b_max);
    let c3 = ih4_decode_coord_alu(q3, b3, b_max);
    let w = ih4_butterfly_4([c0, c1, c2, c3]);
    [half_s * w[0], half_s * w[1], half_s * w[2], half_s * w[3]]
}

/// Packs `B_4`-bit quad codes into LSB0 `u32` SWAR bitplane words (zero-padded final word).
pub fn pack_ih4_swar_words(codes: &[u32], rate_bits_per_4: u8) -> CoreResult<Vec<u32>> {
    let b = u32::from(rate_bits_per_4);
    let mask = (1_u32 << b) - 1;
    let total_bits = codes
        .len()
        .checked_mul(usize::from(rate_bits_per_4))
        .ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "pack_ih4_swar_words",
                "IH-4 SWAR bit count overflow",
            )
        })?;
    let mut words = Vec::with_capacity(total_bits.div_ceil(32));
    let mut acc = 0_u64;
    let mut acc_bits = 0_u32;
    for &c in codes {
        if c > mask {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "pack_ih4_swar_words",
                format!("quad code 0x{c:x} exceeds {rate_bits_per_4}-bit mask"),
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
