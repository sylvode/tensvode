//! Bounded exact Kulisch-style integer superaccumulators and deterministic log-linear
//! magnitude histograms guaranteeing 100% associative, commutative, bit-for-bit invariant
//! streaming Welford moments across arbitrary thread chunking trees (`Q20`).

use serde::{Deserialize, Serialize};
use tensvode_quant_core::{CanonicalEncoder, CoreError, CoreResult, QuantErrorCode};

/// Number of fixed-size magnitude histogram bins per channel (bounded O(1) memory).
pub const ABS_HIST_BINS: usize = 128;

/// Signed 384-bit two's-complement fixed-point sum representing `sum(x_i) * 2^149`.
///
/// Every finite IEEE-754 `f32` is an exact integer multiple of `2^-149` with `|x| < 2^128`,
/// so summing up to `2^64 - 1` finite `f32` values fits with zero rounding error and zero
/// overflow (`max bit = 253 + 24 + 64 = 341 < 383`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExactSum384 {
    words: [u64; 6],
}

impl ExactSum384 {
    #[must_use]
    pub const fn zero() -> Self {
        Self { words: [0; 6] }
    }

    /// Adds a finite `f32` exactly (`x * 2^149`).
    pub fn add_f32(&mut self, value: f32) {
        let bits = value.to_bits();
        let neg = (bits >> 31) != 0;
        let exp = (bits >> 23) & 0xFF;
        let frac = bits & 0x007F_FFFF;
        let (mant, shift) = if exp == 0 {
            if frac == 0 {
                return;
            }
            (u64::from(frac), 0_usize)
        } else {
            (u64::from(0x0080_0000_u32 | frac), (exp - 1) as usize)
        };
        let mut mag = [0_u64; 6];
        let word_idx = shift / 64;
        let bit_off = shift % 64;
        mag[word_idx] = mant << bit_off;
        if bit_off > 0 && word_idx + 1 < 6 {
            mag[word_idx + 1] = mant >> (64 - bit_off);
        }
        if neg {
            sub_assign_6(&mut self.words, &mag);
        } else {
            add_assign_6(&mut self.words, &mag);
        }
    }

    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        let mut out = self.words;
        add_assign_6(&mut out, &other.words);
        Self { words: out }
    }

    #[must_use]
    pub fn is_negative(&self) -> bool {
        (self.words[5] >> 63) != 0
    }

    /// Returns the exact absolute magnitude `|sum| * 2^149` as an unsigned 6-word integer.
    #[must_use]
    pub fn abs_words(&self) -> [u64; 6] {
        if self.is_negative() {
            negate_6(&self.words)
        } else {
            self.words
        }
    }

    /// Converts exact `sum / count` to `f64` with full 53-bit precision.
    #[must_use]
    pub fn mean_f64(&self, count: u64) -> f64 {
        if count == 0 {
            return 0.0;
        }
        let abs = self.abs_words();
        let sum_abs = biguint_to_f64_scaled(&abs, -149);
        let mean = sum_abs / (count as f64);
        if mean == 0.0 {
            0.0
        } else if self.is_negative() {
            -mean
        } else {
            mean
        }
    }

    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        for &w in &self.words {
            enc.write_u64(w);
        }
    }
}

/// Unsigned 640-bit fixed-point accumulator representing `sum(x_i^2) * 2^298`.
///
/// For any finite `f32`, `x^2` is an exact multiple of `2^-298` with `x^2 < 2^256`,
/// so summing up to `2^64 - 1` squares fits with zero overflow (`max bit = 554 + 64 = 618 < 640`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExactSumSq640 {
    words: [u64; 10],
}

impl ExactSumSq640 {
    #[must_use]
    pub const fn zero() -> Self {
        Self { words: [0; 10] }
    }

    /// Adds `value^2 * 2^298` exactly for any finite `f32`.
    pub fn add_f32_sq(&mut self, value: f32) {
        let bits = value.to_bits();
        let exp = (bits >> 23) & 0xFF;
        let frac = bits & 0x007F_FFFF;
        let (mant, shift) = if exp == 0 {
            if frac == 0 {
                return;
            }
            (u64::from(frac), 0_usize)
        } else {
            (u64::from(0x0080_0000_u32 | frac), (exp - 1) as usize)
        };
        let mant_sq = mant * mant; // <= 48 bits
        let shift_sq = shift * 2; // <= 506
        let word_idx = shift_sq / 64;
        let bit_off = shift_sq % 64;
        let lo = mant_sq << bit_off;
        let hi = if bit_off == 0 {
            0
        } else {
            mant_sq >> (64 - bit_off)
        };
        let s0 = u128::from(self.words[word_idx]) + u128::from(lo);
        self.words[word_idx] = s0 as u64;
        let mut carry = s0 >> 64;
        if word_idx + 1 < 10 {
            let s1 = u128::from(self.words[word_idx + 1]) + u128::from(hi) + carry;
            self.words[word_idx + 1] = s1 as u64;
            carry = s1 >> 64;
            let mut idx = word_idx + 2;
            while carry != 0 && idx < 10 {
                let s = u128::from(self.words[idx]) + carry;
                self.words[idx] = s as u64;
                carry = s >> 64;
                idx += 1;
            }
        }
    }

    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        let mut out = [0_u64; 10];
        let mut carry = 0_u128;
        for i in 0..10 {
            let s = u128::from(self.words[i]) + u128::from(other.words[i]) + carry;
            out[i] = s as u64;
            carry = s >> 64;
        }
        Self { words: out }
    }

    /// Computes exact cancellation-free `M2 = sum((x_i - mean)^2) = (N * Q - S^2) / N` in FP64.
    #[must_use]
    pub fn m2_f64(&self, sum: &ExactSum384, count: u64) -> f64 {
        if count <= 1 {
            return 0.0;
        }
        // Compute N * Q in 12 u64 words (max bit 682 < 768).
        let mut nq = [0_u64; 12];
        let n128 = u128::from(count);
        let mut carry = 0_u128;
        for i in 0..10 {
            let prod = u128::from(self.words[i]) * n128 + carry;
            nq[i] = prod as u64;
            carry = prod >> 64;
        }
        nq[10] = carry as u64;

        // Compute |S|^2 in 12 u64 words (max bit 682 < 768).
        let s_abs = sum.abs_words();
        let mut s_sq = [0_u64; 12];
        for i in 0..6 {
            let ai = u128::from(s_abs[i]);
            if ai == 0 {
                continue;
            }
            let mut c = 0_u128;
            for j in 0..6 {
                let p = ai * u128::from(s_abs[j]) + u128::from(s_sq[i + j]) + c;
                s_sq[i + j] = p as u64;
                c = p >> 64;
            }
            let mut k = i + 6;
            while c != 0 && k < 12 {
                let p = u128::from(s_sq[k]) + c;
                s_sq[k] = p as u64;
                c = p >> 64;
                k += 1;
            }
        }

        // Exact difference D = N * Q - S^2 >= 0 (guaranteed by Cauchy-Schwarz).
        let mut diff = [0_u64; 12];
        let mut borrow = 0_u128;
        for i in 0..12 {
            let lhs = u128::from(nq[i]);
            let rhs = u128::from(s_sq[i]) + borrow;
            if lhs >= rhs {
                diff[i] = (lhs - rhs) as u64;
                borrow = 0;
            } else {
                diff[i] = ((1_u128 << 64) + lhs - rhs) as u64;
                borrow = 1;
            }
        }
        let d_f64 = biguint_to_f64_scaled(&diff, -298);
        let m2 = d_f64 / (count as f64);
        if m2 <= 0.0 { 0.0 } else { m2 }
    }

    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        for &w in &self.words {
            enc.write_u64(w);
        }
    }
}

fn add_assign_6(dst: &mut [u64; 6], rhs: &[u64; 6]) {
    let mut carry = 0_u128;
    for i in 0..6 {
        let s = u128::from(dst[i]) + u128::from(rhs[i]) + carry;
        dst[i] = s as u64;
        carry = s >> 64;
    }
}

fn sub_assign_6(dst: &mut [u64; 6], rhs: &[u64; 6]) {
    let mut borrow = 0_u128;
    for i in 0..6 {
        let lhs = u128::from(dst[i]);
        let r = u128::from(rhs[i]) + borrow;
        if lhs >= r {
            dst[i] = (lhs - r) as u64;
            borrow = 0;
        } else {
            dst[i] = ((1_u128 << 64) + lhs - r) as u64;
            borrow = 1;
        }
    }
}

fn negate_6(src: &[u64; 6]) -> [u64; 6] {
    let mut out = [0_u64; 6];
    let mut carry = 1_u128;
    for i in 0..6 {
        let s = u128::from(!src[i]) + carry;
        out[i] = s as u64;
        carry = s >> 64;
    }
    out
}

/// Converts a little-endian unsigned multi-word integer `val` to `val * 2^exp_shift` in FP64
/// using exact round-to-nearest-even from the top 53 significant bits.
fn biguint_to_f64_scaled(words: &[u64], exp_shift: i32) -> f64 {
    let mut top_idx = None;
    for (idx, &w) in words.iter().enumerate().rev() {
        if w != 0 {
            top_idx = Some(idx);
            break;
        }
    }
    let Some(hi_word_idx) = top_idx else {
        return 0.0;
    };
    let leading = words[hi_word_idx].leading_zeros() as usize;
    let msb = hi_word_idx * 64 + (63 - leading); // index of highest set bit

    if msb <= 52 {
        let sig = words[0];
        return (sig as f64) * 2.0_f64.powi(exp_shift);
    }

    let drop_bits = msb - 52;
    let q = extract_bits_53(words, drop_bits);
    let guard = get_bit(words, drop_bits - 1);
    let sticky = has_any_bit_below(words, drop_bits - 1);
    let round_up = guard && (sticky || (q & 1) != 0);
    let sig = q + u64::from(round_up);
    let total_exp = (drop_bits as i32) + exp_shift;
    (sig as f64) * 2.0_f64.powi(total_exp)
}

fn extract_bits_53(words: &[u64], start_bit: usize) -> u64 {
    let w_idx = start_bit / 64;
    let b_off = start_bit % 64;
    let lo = words[w_idx] >> b_off;
    let hi = if b_off == 0 || w_idx + 1 >= words.len() {
        0
    } else {
        words[w_idx + 1] << (64 - b_off)
    };
    (lo | hi) & ((1_u64 << 53) - 1)
}

fn get_bit(words: &[u64], bit_idx: usize) -> bool {
    let w_idx = bit_idx / 64;
    let b_off = bit_idx % 64;
    w_idx < words.len() && ((words[w_idx] >> b_off) & 1) != 0
}

fn has_any_bit_below(words: &[u64], bit_limit: usize) -> bool {
    if bit_limit == 0 {
        return false;
    }
    let full_words = bit_limit / 64;
    let rem_bits = bit_limit % 64;
    for &w in words.iter().take(full_words.min(words.len())) {
        if w != 0 {
            return true;
        }
    }
    if rem_bits > 0 && full_words < words.len() {
        let mask = (1_u64 << rem_bits) - 1;
        if (words[full_words] & mask) != 0 {
            return true;
        }
    }
    false
}

/// Bounded 128-bin deterministic log-linear magnitude histogram for associative quantile estimation.
///
/// - Bin `0`: exact `0.0`
/// - Bin `1`: `(0, 2^-15)`
/// - Bins `2..=125`: 31 octaves `[-15..=15]` with 4 uniform linear sub-bins per octave (`[2^-15, 2^16)`)
/// - Bin `126`: `[2^16, 2^32)`
/// - Bin `127`: `[2^32, f32::MAX]`
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterministicAbsHist {
    bins: Vec<u64>,
}

impl Default for DeterministicAbsHist {
    fn default() -> Self {
        Self::new()
    }
}

impl DeterministicAbsHist {
    #[must_use]
    pub fn new() -> Self {
        Self {
            bins: vec![0_u64; ABS_HIST_BINS],
        }
    }

    pub fn observe_abs(&mut self, abs_val: f32) {
        let idx = abs_hist_bin_index(abs_val);
        self.bins[idx] = self.bins[idx].saturating_add(1);
    }

    #[must_use]
    pub fn merge(&self, other: &Self) -> Self {
        let mut bins = vec![0_u64; ABS_HIST_BINS];
        for i in 0..ABS_HIST_BINS {
            bins[i] = self.bins[i].saturating_add(other.bins[i]);
        }
        Self { bins }
    }

    /// Estimates the `q`-th quantile (`q in [0.0, 1.0]`) of observed magnitudes `|x|`.
    pub fn quantile(&self, q: f64, total_count: u64, abs_max: f64) -> CoreResult<f64> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(CoreError::quant(
                QuantErrorCode::ScaleUnderflowOrNan,
                "DeterministicAbsHist::quantile",
                format!("quantile q must be in [0.0, 1.0], got {q}"),
            ));
        }
        if total_count == 0 {
            return Ok(0.0);
        }
        if q == 1.0 {
            return Ok(abs_max);
        }
        let target = q * (total_count as f64);
        let mut cum = 0_u64;
        for (idx, &cnt) in self.bins.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let next_cum = cum.saturating_add(cnt);
            if (next_cum as f64) >= target {
                let (lo, hi_raw) = abs_hist_bin_bounds(idx);
                let hi = hi_raw.min(abs_max);
                let lo_clamped = lo.min(hi);
                let frac = ((target - (cum as f64)).max(0.0) / (cnt as f64)).min(1.0);
                return Ok(lo_clamped + frac * (hi - lo_clamped));
            }
            cum = next_cum;
        }
        Ok(abs_max)
    }

    pub fn canonical_encode(&self, enc: &mut CanonicalEncoder) {
        enc.write_u64(self.bins.len() as u64);
        for &c in &self.bins {
            enc.write_u64(c);
        }
    }
}

#[inline]
fn abs_hist_bin_index(abs_val: f32) -> usize {
    if abs_val == 0.0 {
        return 0;
    }
    let bits = abs_val.to_bits() & 0x7FFF_FFFF;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp < -15 {
        return 1;
    }
    if exp >= 32 {
        return 127;
    }
    if exp >= 16 {
        return 126;
    }
    let octave = (exp + 15) as usize; // 0..=30
    let sub = ((bits >> 21) & 0x3) as usize; // 0..=3
    2 + octave * 4 + sub
}

#[inline]
fn abs_hist_bin_bounds(idx: usize) -> (f64, f64) {
    match idx {
        0 => (0.0, 0.0),
        1 => (0.0, 2.0_f64.powi(-15)),
        2..=125 => {
            let rel = idx - 2;
            let octave = (rel / 4) as i32 - 15;
            let sub = (rel % 4) as f64;
            let base = 2.0_f64.powi(octave);
            (base * (1.0 + 0.25 * sub), base * (1.0 + 0.25 * (sub + 1.0)))
        }
        126 => (2.0_f64.powi(16), 2.0_f64.powi(32)),
        _ => (2.0_f64.powi(32), f64::from(f32::MAX)),
    }
}
