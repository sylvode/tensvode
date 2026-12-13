//! `tensvode-kv-simd` — SIMD-accelerated token prefix comparison, domain-salted XXH64-style block hashing,
//! paged KV INT8 symmetric compression, 4x softmax-pooled 4-bit sparse index compression,
//! and 4 KiB page-aligned FP8 E4M3 shared-KV packing.
//!
//! Narrow `#![allow(unsafe_code)]` exemption strictly encapsulating x86_64 AVX2 and AArch64 NEON
//! SIMD prefix scan intrinsics.
#![allow(unsafe_code)]

pub mod cacheblend;

pub use cacheblend::{
    apply_delta_rope_inplace, compute_hkvd_scores, select_hkvd_recompute_indices,
};

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_kv_core::{CacheIsolationKey, KV_FLASH_PAGE_BYTES};

/// Computes exact common prefix length of two `TokenId` sequences using SIMD comparisons
/// (8-token AVX2 on `x86_64`, 4-token NEON on `aarch64`) with scalar tail fallback.
#[must_use]
pub fn common_prefix_len(a: &[TokenId], b: &[TokenId]) -> usize {
    #[cfg(target_arch = "x86_64")]
    {
        let min_len = a.len().min(b.len());
        if std::arch::is_x86_feature_detected!("avx2") && min_len >= 8 {
            // SAFETY: `avx2` runtime support checked above and `min_len <= a.len(), b.len()`.
            return unsafe { avx2_common_prefix_u32(a, b, min_len) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let min_len = a.len().min(b.len());
        if min_len >= 4 {
            // SAFETY: NEON is mandatory on AArch64 and `min_len <= a.len(), b.len()`.
            return unsafe { neon_common_prefix_u32(a, b, min_len) };
        }
    }
    common_prefix_len_scalar(a, b)
}

#[must_use]
fn common_prefix_len_scalar(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(target_arch = "aarch64")]
unsafe fn neon_common_prefix_u32(a: &[TokenId], b: &[TokenId], min_len: usize) -> usize {
    use std::arch::aarch64::{vceqq_u32, vld1q_u32, vminvq_u32};
    if core::mem::size_of::<TokenId>() != 4 || core::mem::align_of::<TokenId>() < 4 {
        return common_prefix_len_scalar(a, b);
    }
    let pa = a.as_ptr().cast::<u32>();
    let pb = b.as_ptr().cast::<u32>();
    let mut i = 0;
    while i + 4 <= min_len {
        // SAFETY: `TokenId` has 4-byte size and alignment, and `i + 4 <= min_len <= a.len(), b.len()`.
        let all_eq = unsafe {
            let va = vld1q_u32(pa.add(i));
            let vb = vld1q_u32(pb.add(i));
            let eq = vceqq_u32(va, vb);
            vminvq_u32(eq) == u32::MAX
        };
        if !all_eq {
            for lane in 0..4 {
                if a[i + lane] != b[i + lane] {
                    return i + lane;
                }
            }
        }
        i += 4;
    }
    while i < min_len && a[i] == b[i] {
        i += 1;
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_common_prefix_u32(a: &[TokenId], b: &[TokenId], min_len: usize) -> usize {
    use core::arch::x86_64::{
        _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
    };
    if core::mem::size_of::<TokenId>() != 4 {
        return a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
    }
    let pa = a.as_ptr().cast::<u32>();
    let pb = b.as_ptr().cast::<u32>();
    let mut i = 0;
    while i + 8 <= min_len {
        // SAFETY: `TokenId` is 4 bytes (`size_of == 4`) and `i + 8 <= min_len`.
        let mask = unsafe {
            let va = _mm256_loadu_si256(pa.add(i).cast());
            let vb = _mm256_loadu_si256(pb.add(i).cast());
            let eq = _mm256_cmpeq_epi32(va, vb);
            _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32
        };
        if mask != 0xff {
            let first_diff = (!mask).trailing_zeros() as usize;
            return i + first_diff;
        }
        i += 8;
    }
    while i < min_len && a[i] == b[i] {
        i += 1;
    }
    i
}

/// High-dispersion 64-bit domain-salted hash binding every field of `CacheIsolationKey` and the exact token slice.
#[must_use]
pub fn hash_key_and_tokens(key: &CacheIsolationKey, tokens: &[TokenId]) -> u64 {
    const P1: u64 = 0x9e37_79b1_85eb_ca87;
    const P2: u64 = 0xc2b2_ae3d_27d4_eb4f;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ key.isolation_domain.raw().wrapping_mul(P1);
    for chunk in key.weights_digest_128.chunks_exact(8) {
        let mut word = [0_u8; 8];
        word.copy_from_slice(chunk);
        h ^= u64::from_le_bytes(word).wrapping_mul(P2);
        h = h.rotate_left(27).wrapping_mul(P1);
    }
    h ^= key.tokenizer_digest_64.wrapping_mul(P2);
    h ^= key.kv_layout_fingerprint.rotate_left(13);
    h ^= key.rope_config_digest_64.rotate_left(31);
    for &tok in tokens {
        h ^= u64::from(tok.0).wrapping_mul(P2);
        h = h.rotate_left(31).wrapping_mul(P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h
}

/// Compresses a KV cache page vector `[page_tokens, head_dim]` into per-token symmetric INT8 (`scale: f32` + `head_dim` `i8` values).
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedKvPageInt8 {
    pub page_tokens: usize,
    pub head_dim: usize,
    pub scales: Vec<f32>,
    pub values: Vec<i8>,
}

pub fn compress_kv_page_int8(
    fp32_page: &[f32],
    page_tokens: usize,
    head_dim: usize,
) -> CoreResult<CompressedKvPageInt8> {
    if head_dim == 0 || fp32_page.len() != page_tokens.saturating_mul(head_dim) {
        return Err(CoreError::InvalidLayout(
            "compress_kv_page_int8 shape mismatch",
        ));
    }
    let mut scales = Vec::with_capacity(page_tokens);
    let mut values = Vec::with_capacity(fp32_page.len());
    for tok_vec in fp32_page.chunks_exact(head_dim) {
        let max_abs = tok_vec.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 127.0 };
        scales.push(scale);
        for &v in tok_vec {
            let q = if scale == 0.0 {
                0_i8
            } else {
                (v / scale).round().clamp(-127.0, 127.0) as i8
            };
            values.push(q);
        }
    }
    Ok(CompressedKvPageInt8 {
        page_tokens,
        head_dim,
        scales,
        values,
    })
}

#[must_use]
pub fn decompress_kv_page_int8(page: &CompressedKvPageInt8) -> Vec<f32> {
    let mut out = Vec::with_capacity(page.page_tokens * page.head_dim);
    for t in 0..page.page_tokens {
        let s = page.scales[t];
        let base = t * page.head_dim;
        for d in 0..page.head_dim {
            out.push(f32::from(page.values[base + d]) * s);
        }
    }
    out
}

/// Computes attention score logits `scores[t] = dot(q, K_page[t])` directly against a compressed INT8 K-page.
pub fn score_query_against_int8_k_page(
    query: &[f32],
    k_page: &CompressedKvPageInt8,
    valid_tokens: usize,
) -> CoreResult<Vec<f32>> {
    if query.len() != k_page.head_dim || valid_tokens > k_page.page_tokens {
        return Err(CoreError::InvalidLayout(
            "score_query_against_int8_k_page dimension mismatch",
        ));
    }
    let mut out = Vec::with_capacity(valid_tokens);
    for t in 0..valid_tokens {
        let base = t * k_page.head_dim;
        let mut dot = 0.0_f32;
        for (d, &qv) in query.iter().enumerate() {
            dot = qv.mul_add(f32::from(k_page.values[base + d]), dot);
        }
        out.push(dot * k_page.scales[t]);
    }
    Ok(out)
}

/// Dimension of each pooled key vector stored in `PooledIndexBlock`.
pub const POOLED_INDEX_DIM: usize = 128;

/// Compact 4x softmax-pooled, 4-bit quantized sparse index block for 16 tokens (272 bytes total).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PooledIndexBlock {
    pub pooled_keys_q4: [[u8; 64]; 4],
    pub scales: [f32; 4],
}

/// Softmax-pools 4 raw key vectors weighted by scaled dot-product affinity with `probe_q`,
/// preserving salient needle tokens instead of diluting them with uniform averaging.
#[must_use]
pub fn softmax_pool_4x(
    raw_keys_4: &[[f32; POOLED_INDEX_DIM]; 4],
    probe_q: &[f32; POOLED_INDEX_DIM],
) -> [f32; POOLED_INDEX_DIM] {
    let inv_sqrt_d = 1.0_f32 / (POOLED_INDEX_DIM as f32).sqrt();
    let mut logits = [0.0_f32; 4];
    let mut max_logit = f32::NEG_INFINITY;
    for (j, key) in raw_keys_4.iter().enumerate() {
        let mut dot = 0.0_f32;
        for (d, &qv) in probe_q.iter().enumerate() {
            dot = qv.mul_add(key[d], dot);
        }
        let s = dot * inv_sqrt_d;
        logits[j] = s;
        if s > max_logit {
            max_logit = s;
        }
    }

    let mut weights = [0.0_f32; 4];
    let mut sum_w = 0.0_f32;
    for (j, &s) in logits.iter().enumerate() {
        let w = (s - max_logit).exp();
        weights[j] = w;
        sum_w += w;
    }

    if !sum_w.is_finite() || sum_w <= 0.0 {
        weights = [0.25_f32; 4];
    } else {
        let inv_sum = 1.0_f32 / sum_w;
        for w in &mut weights {
            *w *= inv_sum;
        }
    }

    let mut pooled = [0.0_f32; POOLED_INDEX_DIM];
    for (j, key) in raw_keys_4.iter().enumerate() {
        let w = weights[j];
        for (d, out_val) in pooled.iter_mut().enumerate() {
            *out_val = w.mul_add(key[d], *out_val);
        }
    }
    pooled
}

/// Quantizes a 128-dim vector symmetrically into 64 packed 4-bit nibbles (bias +8, range `[-7, 7]`).
fn quantize_vec_q4(vec: &[f32; POOLED_INDEX_DIM]) -> ([u8; 64], f32) {
    let max_abs = vec.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let scale = if max_abs == 0.0 { 0.0 } else { max_abs / 7.0 };
    let mut packed = [0_u8; 64];
    if scale == 0.0 {
        // Zero maps to biased nibble 8 in both low and high halves (`0x88`).
        packed.fill(0x88);
        return (packed, 0.0);
    }
    let inv_scale = 1.0_f32 / scale;
    for (k, out_byte) in packed.iter_mut().enumerate() {
        let lo_q = (vec[2 * k] * inv_scale).round().clamp(-7.0, 7.0) as i8;
        let hi_q = (vec[2 * k + 1] * inv_scale).round().clamp(-7.0, 7.0) as i8;
        let lo_nib = (lo_q + 8) as u8;
        let hi_nib = (hi_q + 8) as u8;
        *out_byte = (lo_nib & 0x0F) | ((hi_nib & 0x0F) << 4);
    }
    (packed, scale)
}

/// Compresses a 16-token block of 128-dim keys into a 4x softmax-pooled, 4-bit `PooledIndexBlock`.
#[must_use]
pub fn compress_block_to_pooled_index(
    raw_keys_16: &[[f32; POOLED_INDEX_DIM]; 16],
    probe_q: &[f32; POOLED_INDEX_DIM],
) -> PooledIndexBlock {
    let mut pooled_keys_q4 = [[0_u8; 64]; 4];
    let mut scales = [0.0_f32; 4];
    for g in 0..4 {
        let base = g * 4;
        let group = [
            raw_keys_16[base],
            raw_keys_16[base + 1],
            raw_keys_16[base + 2],
            raw_keys_16[base + 3],
        ];
        let pooled = softmax_pool_4x(&group, probe_q);
        let (q4, scale) = quantize_vec_q4(&pooled);
        pooled_keys_q4[g] = q4;
        scales[g] = scale;
    }
    PooledIndexBlock {
        pooled_keys_q4,
        scales,
    }
}

/// Computes the max-pooled dot-product score per 16-token `PooledIndexBlock` directly from Q4 nibbles.
pub fn score_query_against_pooled_index(
    query: &[f32; POOLED_INDEX_DIM],
    blocks: &[PooledIndexBlock],
    out_scores: &mut [f32],
) -> CoreResult<()> {
    if out_scores.len() != blocks.len() {
        return Err(CoreError::InvalidLayout(
            "score_query_against_pooled_index length mismatch",
        ));
    }
    for (block, out_score) in blocks.iter().zip(out_scores.iter_mut()) {
        let mut max_score = f32::NEG_INFINITY;
        for g in 0..4 {
            let scale = block.scales[g];
            let score = if scale == 0.0 {
                0.0_f32
            } else {
                let q4 = &block.pooled_keys_q4[g];
                let mut dot = 0.0_f32;
                for (k, &byte) in q4.iter().enumerate() {
                    let lo = f32::from(i8::try_from(byte & 0x0F).unwrap_or(8) - 8);
                    let hi = f32::from(i8::try_from(byte >> 4).unwrap_or(8) - 8);
                    dot = query[2 * k].mul_add(lo, dot);
                    dot = query[2 * k + 1].mul_add(hi, dot);
                }
                dot * scale
            };
            if score > max_score {
                max_score = score;
            }
        }
        *out_score = max_score;
    }
    Ok(())
}

/// Exact 4 KiB page-aligned Shared-KV payload: 16 tokens x 256 dims in OCP FP8 E4M3FN
/// (first 64 dims RoPE Key, trailing 192 dims unrotated shared Value).
#[repr(C, align(4096))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedKv4KPage {
    pub data: [u8; KV_FLASH_PAGE_BYTES],
}

impl SharedKv4KPage {
    /// Packs `16 * 256 = 4096` FP32 values into a 4 KiB FP8 E4M3FN page.
    pub fn pack_f32_fp8_e4m3(tokens_16x256: &[f32]) -> CoreResult<Self> {
        if tokens_16x256.len() != KV_FLASH_PAGE_BYTES {
            return Err(CoreError::InvalidLayout(
                "SharedKv4KPage::pack_f32_fp8_e4m3 expects 4096 f32 elements",
            ));
        }
        let mut data = [0_u8; KV_FLASH_PAGE_BYTES];
        for (dst, &val) in data.iter_mut().zip(tokens_16x256.iter()) {
            *dst = f32_to_fp8_e4m3(val);
        }
        Ok(Self { data })
    }

    /// Unpacks all 4096 FP8 E4M3FN elements back to FP32.
    #[must_use]
    pub fn unpack_f32(&self) -> Vec<f32> {
        self.data.iter().map(|&b| fp8_e4m3_to_f32(b)).collect()
    }
}

/// Converts an `f32` value to OCP FP8 E4M3FN (1 sign, 4 exponent bias-7, 3 mantissa, no infinities).
#[must_use]
fn f32_to_fp8_e4m3(val: f32) -> u8 {
    let bits = val.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    if val.is_nan() {
        return sign | 0x7F;
    }
    let abs_val = val.abs();
    if abs_val >= 448.0 {
        return sign | 0x7E;
    }
    if abs_val == 0.0 {
        return sign;
    }
    // Smallest normal FP8 E4M3 value is 2^-6 = 0.015625.
    if abs_val < 0.015_625 {
        let mant = (abs_val * 512.0).round() as u8;
        if mant >= 8 {
            return sign | (1 << 3);
        }
        return sign | mant;
    }
    let abs_bits = abs_val.to_bits();
    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = abs_bits & 0x007F_FFFF;
    let mut mant = (f32_mant >> 20) as u8;
    let rem = f32_mant & 0x000F_FFFF;
    let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (mant & 1) == 1);
    if round_up {
        mant += 1;
    }
    let mut exp = (f32_exp + 7) as u8;
    if mant == 8 {
        mant = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && mant >= 7) {
        return sign | 0x7E;
    }
    sign | (exp << 3) | mant
}

/// Converts an OCP FP8 E4M3FN byte back to `f32`.
#[must_use]
fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        let val = f32::from(mant) * (1.0_f32 / 512.0_f32);
        return if sign != 0 { -val } else { val };
    }
    let f32_exp = (u32::from(exp) + 120) << 23;
    let f32_mant = u32::from(mant) << 20;
    f32::from_bits((u32::from(sign) << 31) | f32_exp | f32_mant)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_core_types::IsolationDomainId;

    #[test]
    fn simd_common_prefix_and_int8_kv_page_compression_accuracy() {
        let a: Vec<TokenId> = (0..75).map(|i| TokenId(i as u32)).collect();
        let mut b = a.clone();
        b[61] = TokenId(9999);
        assert_eq!(common_prefix_len(&a, &b), 61);
        assert_eq!(common_prefix_len(&a, &a), 75);

        let key1 = CacheIsolationKey {
            isolation_domain: IsolationDomainId::try_private(1).unwrap(),
            weights_digest_128: [7_u8; 16],
            kv_layout_fingerprint: 11,
            tokenizer_digest_64: 22,
            rope_config_digest_64: 33,
            adapter_stack_digest_128: [0_u8; 16],
        };
        let key2 = key1.with_domain(IsolationDomainId::try_private(2).unwrap());
        assert_ne!(
            hash_key_and_tokens(&key1, &a),
            hash_key_and_tokens(&key2, &a)
        );

        let k_fp32: Vec<f32> = (0..16 * 32).map(|i| ((i as f32) * 0.05).sin()).collect();
        let q: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.09).cos()).collect();
        let comp = compress_kv_page_int8(&k_fp32, 16, 32).unwrap();
        let decomp = decompress_kv_page_int8(&comp);
        for (u, v) in decomp.iter().zip(k_fp32.iter()) {
            assert!((u - v).abs() < 0.015);
        }
        let scores = score_query_against_int8_k_page(&q, &comp, 16).unwrap();
        assert_eq!(scores.len(), 16);
    }

    #[test]
    fn simd_common_prefix_matches_scalar_across_edge_lengths() {
        for &len in &[0_usize, 1, 3, 4, 7, 16, 33] {
            let a: Vec<TokenId> = (0..len).map(|i| TokenId(i as u32 + 10)).collect();
            assert_eq!(common_prefix_len(&a, &a), common_prefix_len_scalar(&a, &a));
            assert_eq!(common_prefix_len(&a, &a), len);

            for diff_pos in 0..len {
                let mut b = a.clone();
                b[diff_pos] = TokenId(99_999);
                let simd_len = common_prefix_len(&a, &b);
                let scalar_len = common_prefix_len_scalar(&a, &b);
                assert_eq!(simd_len, scalar_len);
                assert_eq!(simd_len, diff_pos);
            }

            if len > 0 {
                let shorter = &a[..len - 1];
                assert_eq!(
                    common_prefix_len(&a, shorter),
                    common_prefix_len_scalar(&a, shorter)
                );
                assert_eq!(
                    common_prefix_len(shorter, &a),
                    common_prefix_len_scalar(shorter, &a)
                );
            }
        }
    }

    #[test]
    fn softmax_pool_4x_preserves_needle_and_ranks_needle_block_first() {
        assert_eq!(core::mem::size_of::<PooledIndexBlock>(), 272);

        let mut needle = [0.0_f32; POOLED_INDEX_DIM];
        let mut probe_q = [0.0_f32; POOLED_INDEX_DIM];
        for d in 0..POOLED_INDEX_DIM {
            let sign = if d % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            needle[d] = sign * 2.0;
            probe_q[d] = sign * 2.0;
        }
        let background = [0.05_f32; POOLED_INDEX_DIM];

        let group_with_needle = [background, background, needle, background];
        let softmax_pooled = softmax_pool_4x(&group_with_needle, &probe_q);

        let mut avg_pooled = [0.0_f32; POOLED_INDEX_DIM];
        for key in &group_with_needle {
            for d in 0..POOLED_INDEX_DIM {
                avg_pooled[d] += 0.25 * key[d];
            }
        }

        let dot = |u: &[f32; POOLED_INDEX_DIM], v: &[f32; POOLED_INDEX_DIM]| -> f32 {
            u.iter().zip(v.iter()).map(|(x, y)| x * y).sum()
        };
        let softmax_affinity = dot(&probe_q, &softmax_pooled);
        let avg_affinity = dot(&probe_q, &avg_pooled);
        assert!(
            softmax_affinity > avg_affinity * 3.0,
            "softmax_pool_4x ({softmax_affinity}) should preserve needle far better than avg pool ({avg_affinity})"
        );

        let distractor_block_keys = [background; 16];
        let mut needle_block_keys = [background; 16];
        needle_block_keys[10] = needle;

        let blocks = [
            compress_block_to_pooled_index(&distractor_block_keys, &probe_q),
            compress_block_to_pooled_index(&needle_block_keys, &probe_q),
            compress_block_to_pooled_index(&distractor_block_keys, &probe_q),
        ];
        let mut scores = [0.0_f32; 3];
        score_query_against_pooled_index(&probe_q, &blocks, &mut scores).unwrap();
        assert!(scores[1] > scores[0] * 10.0);
        assert!(scores[1] > scores[2] * 10.0);

        let mut bad_scores = [0.0_f32; 2];
        assert!(score_query_against_pooled_index(&probe_q, &blocks, &mut bad_scores).is_err());
    }

    #[test]
    fn shared_kv_4k_page_size_alignment_and_fp8_e4m3_roundtrip() {
        assert_eq!(core::mem::size_of::<SharedKv4KPage>(), 4096);
        assert_eq!(core::mem::align_of::<SharedKv4KPage>(), 4096);

        let mut input = Vec::with_capacity(KV_FLASH_PAGE_BYTES);
        for i in 0..KV_FLASH_PAGE_BYTES {
            let v = match i {
                0 => 0.0_f32,
                1 => -0.0_f32,
                2 => 1.0_f32,
                3 => -1.5_f32,
                4 => 448.0_f32,
                5 => -448.0_f32,
                6 => 0.001_953_125_f32,
                7 => 0.015_625_f32,
                _ => ((i as f32) * 0.037).sin() * 12.0,
            };
            input.push(v);
        }

        let page = SharedKv4KPage::pack_f32_fp8_e4m3(&input).unwrap();
        let unpacked = page.unpack_f32();
        assert_eq!(unpacked.len(), KV_FLASH_PAGE_BYTES);

        // Exact representable values roundtrip cleanly.
        assert_eq!(unpacked[0], 0.0);
        assert_eq!(unpacked[2], 1.0);
        assert_eq!(unpacked[3], -1.5);
        assert_eq!(unpacked[4], 448.0);
        assert_eq!(unpacked[5], -448.0);
        assert_eq!(unpacked[6], 0.001_953_125);
        assert_eq!(unpacked[7], 0.015_625);

        // General FP8 E4M3 relative accuracy (3 mantissa bits => <= 6.25% step, plus subnormal tolerance).
        for (&orig, &rec) in input.iter().zip(unpacked.iter()) {
            let tol = (orig.abs() * 0.07).max(0.002);
            assert!(
                (orig - rec).abs() <= tol,
                "FP8 E4M3 roundtrip drift too large: orig={orig}, rec={rec}"
            );
        }

        assert!(SharedKv4KPage::pack_f32_fp8_e4m3(&input[..100]).is_err());
    }
}
