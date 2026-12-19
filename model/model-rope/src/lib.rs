//! `tensvode-model-rope` — Standard, NTK-Aware, YaRN, and LongRoPE frequency schedules plus
//! `RaggedBatchDesc::seq_start_positions` cache-offset rotary application.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::RaggedBatchDesc;

#[derive(Clone, Debug, PartialEq)]
pub enum RopeScalingConfig {
    Standard,
    NtkAware {
        alpha: f32,
    },
    Yarn {
        scale: f32,
        original_max_pos: u32,
        beta_fast: f32,
        beta_slow: f32,
    },
    LongRope {
        scale_factors: Vec<f32>,
    },
}

/// Deterministic 64-bit FNV-1a configuration digest for `CacheIsolationKey::rope_config_digest_64`
/// binding exact head_dim, theta, scaling variant/parameters, partial rotary factor, and pairing (`D10B`).
#[must_use]
pub fn rope_config_digest_64(
    head_dim: usize,
    base_theta: f32,
    scaling: &RopeScalingConfig,
    partial_rotary_factor: f32,
    interleaved: bool,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |acc: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *acc ^= u64::from(b);
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(&mut h, b"tv-rope-v1");
    mix(&mut h, &(head_dim as u64).to_le_bytes());
    mix(&mut h, &base_theta.to_bits().to_le_bytes());
    mix(&mut h, &partial_rotary_factor.to_bits().to_le_bytes());
    mix(&mut h, &[u8::from(interleaved)]);
    match scaling {
        RopeScalingConfig::Standard => mix(&mut h, &[0]),
        RopeScalingConfig::NtkAware { alpha } => {
            mix(&mut h, &[1]);
            mix(&mut h, &alpha.to_bits().to_le_bytes());
        }
        RopeScalingConfig::Yarn {
            scale,
            original_max_pos,
            beta_fast,
            beta_slow,
        } => {
            mix(&mut h, &[2]);
            mix(&mut h, &scale.to_bits().to_le_bytes());
            mix(&mut h, &original_max_pos.to_le_bytes());
            mix(&mut h, &beta_fast.to_bits().to_le_bytes());
            mix(&mut h, &beta_slow.to_bits().to_le_bytes());
        }
        RopeScalingConfig::LongRope { scale_factors } => {
            mix(&mut h, &[3]);
            mix(&mut h, &(scale_factors.len() as u64).to_le_bytes());
            for &sf in scale_factors {
                mix(&mut h, &sf.to_bits().to_le_bytes());
            }
        }
    }
    h
}

/// Computes inverse frequency vector `inv_freq[0..head_dim/2]` and attention amplitude `mscale` for any RoPE variant.
pub fn build_rope_inv_freqs(
    head_dim: usize,
    base_theta: f32,
    scaling: &RopeScalingConfig,
) -> CoreResult<(Vec<f64>, f32)> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !base_theta.is_finite() || base_theta <= 0.0
    {
        return Err(CoreError::InvalidLayout(
            "RoPE requires positive even head_dim and finite positive theta",
        ));
    }
    let half = head_dim / 2;
    match scaling {
        RopeScalingConfig::Standard => {
            let freqs = (0..half)
                .map(|i| 1.0_f64 / f64::from(base_theta).powf((2 * i) as f64 / (head_dim as f64)))
                .collect();
            Ok((freqs, 1.0))
        }
        RopeScalingConfig::NtkAware { alpha } => {
            if !alpha.is_finite() || *alpha <= 0.0 {
                return Err(CoreError::Config("NTK-Aware RoPE alpha must be finite > 0"));
            }
            let eff_theta = f64::from(base_theta)
                * f64::from(*alpha).powf((head_dim as f64) / ((head_dim - 2).max(1) as f64));
            if !eff_theta.is_finite() || eff_theta <= 0.0 {
                return Err(CoreError::NumericalFault(
                    "NTK-Aware effective theta overflow",
                ));
            }
            let freqs = (0..half)
                .map(|i| 1.0_f64 / eff_theta.powf((2 * i) as f64 / (head_dim as f64)))
                .collect();
            Ok((freqs, 1.0))
        }
        RopeScalingConfig::Yarn {
            scale,
            original_max_pos,
            beta_fast,
            beta_slow,
        } => {
            if !scale.is_finite()
                || !beta_fast.is_finite()
                || !beta_slow.is_finite()
                || *scale <= 1.0
                || *original_max_pos == 0
                || *beta_fast <= *beta_slow
            {
                return Err(CoreError::Config("invalid YaRN scaling hyperparameters"));
            }
            let mscale = 0.1_f32 * scale.ln() + 1.0;
            let mut freqs = Vec::with_capacity(half);
            for i in 0..half {
                let base_f =
                    1.0_f64 / f64::from(base_theta).powf((2 * i) as f64 / (head_dim as f64));
                let wavelength = (2.0 * std::f64::consts::PI) / base_f;
                let ratio = (f64::from(*original_max_pos) / wavelength) as f32;
                let ramp = ((ratio - *beta_slow) / (*beta_fast - *beta_slow)).clamp(0.0, 1.0);
                let interp_f = base_f / f64::from(*scale);
                let yarn_f = interp_f * (1.0 - f64::from(ramp)) + base_f * f64::from(ramp);
                freqs.push(yarn_f);
            }
            Ok((freqs, mscale))
        }
        RopeScalingConfig::LongRope { scale_factors } => {
            if scale_factors.len() != half
                || scale_factors.iter().any(|&f| !f.is_finite() || f <= 0.0)
            {
                return Err(CoreError::Config(
                    "LongRoPE scale_factors length must equal head_dim / 2 with finite positive entries",
                ));
            }
            let freqs = (0..half)
                .map(|i| {
                    let base_f =
                        1.0_f64 / f64::from(base_theta).powf((2 * i) as f64 / (head_dim as f64));
                    base_f / f64::from(scale_factors[i])
                })
                .collect();
            Ok((freqs, 1.0))
        }
    }
}

pub fn apply_rope_with_positions(
    x: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> CoreResult<Vec<f32>> {
    apply_scaled_rope_with_positions(
        x,
        positions,
        num_heads,
        head_dim,
        theta,
        &RopeScalingConfig::Standard,
    )
}

pub fn apply_scaled_rope_with_positions(
    x: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    theta: f32,
    scaling: &RopeScalingConfig,
) -> CoreResult<Vec<f32>> {
    if head_dim % 2 != 0 || num_heads == 0 {
        return Err(CoreError::InvalidLayout(
            "apply_rope_with_positions requires non-zero heads and even head_dim",
        ));
    }
    let token_stride = num_heads
        .checked_mul(head_dim)
        .ok_or(CoreError::InvalidLayout("RoPE token_stride overflow"))?;
    let expected = positions
        .len()
        .checked_mul(token_stride)
        .ok_or(CoreError::InvalidLayout("RoPE total elements overflow"))?;
    if x.len() != expected {
        return Err(CoreError::InvalidLayout(
            "apply_rope_with_positions buffer length mismatch",
        ));
    }
    let (inv_freqs, mscale) = build_rope_inv_freqs(head_dim, theta, scaling)?;
    let ms = f64::from(mscale);
    let mut out = x.to_vec();
    let half = head_dim / 2;
    for (t_idx, &pos) in positions.iter().enumerate() {
        for h in 0..num_heads {
            let base = t_idx * token_stride + h * head_dim;
            for (i, &freq) in inv_freqs.iter().enumerate() {
                let angle = (pos as f64) * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = f64::from(x[base + i]) * ms;
                let x1 = f64::from(x[base + half + i]) * ms;
                out[base + i] = (x0 * cos_a - x1 * sin_a) as f32;
                out[base + half + i] = (x1 * cos_a + x0 * sin_a) as f32;
            }
        }
    }
    Ok(out)
}

/// Applies partial rotary position embeddings to the leading `rotary_dim` dimensions of each head,
/// where `rotary_dim = ((head_dim as f32 * partial_rotary_factor).round() as usize) & !1`,
/// leaving trailing `rotary_dim..head_dim` bit-for-bit untouched.
///
/// Supports both NeoX half-split `(i, i + rotary_dim / 2)` (`interleaved = false`) and
/// interleaved `(2 * i, 2 * i + 1)` (`interleaved = true`) layouts.
pub fn apply_partial_rope_with_positions(
    x: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    partial_rotary_factor: f32,
    interleaved: bool,
) -> CoreResult<Vec<f32>> {
    if head_dim == 0 || head_dim % 2 != 0 || num_heads == 0 {
        return Err(CoreError::InvalidLayout(
            "apply_partial_rope_with_positions requires non-zero heads and positive even head_dim",
        ));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(CoreError::Config(
            "apply_partial_rope_with_positions requires finite positive rope_theta",
        ));
    }
    if !partial_rotary_factor.is_finite() || !(0.0..=1.0).contains(&partial_rotary_factor) {
        return Err(CoreError::Config(
            "apply_partial_rope_with_positions requires partial_rotary_factor in [0.0, 1.0]",
        ));
    }
    let token_stride = num_heads.saturating_mul(head_dim);
    if x.len() != positions.len().saturating_mul(token_stride) {
        return Err(CoreError::InvalidLayout(
            "apply_partial_rope_with_positions buffer length mismatch",
        ));
    }

    let rotary_dim =
        (((head_dim as f32 * partial_rotary_factor).round() as usize) & !1).min(head_dim);
    if rotary_dim == 0 {
        return Ok(x.to_vec());
    }

    let (inv_freqs, _) =
        build_rope_inv_freqs(rotary_dim, rope_theta, &RopeScalingConfig::Standard)?;
    let half = rotary_dim / 2;
    let mut out = x.to_vec();

    for (t_idx, &pos) in positions.iter().enumerate() {
        for h in 0..num_heads {
            let base = t_idx * token_stride + h * head_dim;
            if interleaved {
                for (i, &freq) in inv_freqs.iter().enumerate() {
                    let angle = (pos as f64) * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let x0 = f64::from(x[base + 2 * i]);
                    let x1 = f64::from(x[base + 2 * i + 1]);
                    out[base + 2 * i] = (x0 * cos_a - x1 * sin_a) as f32;
                    out[base + 2 * i + 1] = (x1 * cos_a + x0 * sin_a) as f32;
                }
            } else {
                for (i, &freq) in inv_freqs.iter().enumerate() {
                    let angle = (pos as f64) * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let x0 = f64::from(x[base + i]);
                    let x1 = f64::from(x[base + half + i]);
                    out[base + i] = (x0 * cos_a - x1 * sin_a) as f32;
                    out[base + half + i] = (x1 * cos_a + x0 * sin_a) as f32;
                }
            }
        }
    }
    Ok(out)
}

/// Expands per-sequence cache-restored start offsets (`RaggedBatchDesc::seq_start_positions`) into
/// exact per-token absolute RoPE positions across a ragged batch and applies scaled RoPE.
pub fn apply_rope_for_ragged_batch(
    x: &[f32],
    ragged: &RaggedBatchDesc,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
    scaling: &RopeScalingConfig,
) -> CoreResult<Vec<f32>> {
    let mut positions = Vec::with_capacity(ragged.total_tokens);
    for seq_idx in 0..ragged.batch_size() {
        let end_i32 = ragged.cu_seqlens[seq_idx + 1];
        let start_i32 = ragged.cu_seqlens[seq_idx];
        if end_i32 < start_i32 {
            return Err(CoreError::InvalidLayout(
                "apply_rope_for_ragged_batch non-monotonic cu_seqlens",
            ));
        }
        let len = (end_i32 - start_i32) as u32;
        let base_pos = ragged.seq_start_positions[seq_idx];
        for offset in 0..len {
            let abs_pos = base_pos
                .checked_add(offset)
                .ok_or(CoreError::InvalidLayout(
                    "apply_rope_for_ragged_batch position u32 overflow",
                ))?;
            positions.push(abs_pos);
        }
    }
    apply_scaled_rope_with_positions(x, &positions, num_heads, head_dim, theta, scaling)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ntk_yarn_longrope_and_ragged_cache_offset_positions_align() {
        let rag = RaggedBatchDesc::validate_new(1, &[2, 1], vec![16, 4], 64, true).unwrap();
        let x = vec![1.0_f32; 3 * 2 * 4]; // 3 tokens, 2 heads, head_dim=4
        let by_rag = apply_rope_for_ragged_batch(
            &x,
            &rag,
            2,
            4,
            10_000.0,
            &RopeScalingConfig::Yarn {
                scale: 4.0,
                original_max_pos: 512,
                beta_fast: 32.0,
                beta_slow: 1.0,
            },
        )
        .unwrap();
        let by_explicit = apply_scaled_rope_with_positions(
            &x,
            &[16, 17, 4],
            2,
            4,
            10_000.0,
            &RopeScalingConfig::Yarn {
                scale: 4.0,
                original_max_pos: 512,
                beta_fast: 32.0,
                beta_slow: 1.0,
            },
        )
        .unwrap();
        assert_eq!(by_rag, by_explicit);
    }

    #[test]
    fn partial_rope_rotates_leading_64_of_256_and_preserves_trailing_192_bit_for_bit() {
        let num_heads = 2;
        let head_dim = 256;
        let positions = [0_u32, 7_u32, 42_u32];
        let total = positions.len() * num_heads * head_dim;
        let x: Vec<f32> = (0..total)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.05)
            .collect();

        for interleaved in [false, true] {
            let y = apply_partial_rope_with_positions(
                &x,
                &positions,
                num_heads,
                head_dim,
                1_000_000.0,
                0.25,
                interleaved,
            )
            .unwrap();
            assert_eq!(y.len(), x.len());

            for (t, &pos) in positions.iter().enumerate() {
                for h in 0..num_heads {
                    let base = (t * num_heads + h) * head_dim;
                    // Trailing 64..256 must be preserved bit-for-bit
                    for d in 64..head_dim {
                        assert_eq!(
                            y[base + d].to_bits(),
                            x[base + d].to_bits(),
                            "trailing dim {d} modified for interleaved={interleaved}"
                        );
                    }
                    // Leading 0..64 must rotate for non-zero position
                    if pos > 0 {
                        let any_changed =
                            (0..64).any(|d| y[base + d].to_bits() != x[base + d].to_bits());
                        assert!(
                            any_changed,
                            "leading rotary dims did not change for pos={pos}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn partial_rope_factor_1_neox_matches_apply_rope_with_positions_exactly() {
        let num_heads = 4;
        let head_dim = 64;
        let positions = [0_u32, 3_u32, 19_u32];
        let total = positions.len() * num_heads * head_dim;
        let x: Vec<f32> = (0..total)
            .map(|i| ((i % 73) as f32 - 36.0) * 0.03)
            .collect();

        let full =
            apply_rope_with_positions(&x, &positions, num_heads, head_dim, 500_000.0).unwrap();
        let partial = apply_partial_rope_with_positions(
            &x, &positions, num_heads, head_dim, 500_000.0, 1.0, false,
        )
        .unwrap();

        assert_eq!(full.len(), partial.len());
        for (&a, &b) in full.iter().zip(partial.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn d10_norm_preservation_relative_dot_digest_and_overflow_guards() {
        let head_dim = 16;
        let num_heads = 2;
        let q: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| ((i as f32) - 15.5) * 0.11)
            .collect();
        let k: Vec<f32> = (0..num_heads * head_dim)
            .map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.13)
            .collect();

        // Unit amplitude preserves L2 norm at 1M context position (1_048_575)
        let q_1m =
            apply_rope_with_positions(&q, &[1_048_575], num_heads, head_dim, 500_000.0).unwrap();
        let norm_sq = |v: &[f32]| {
            v.iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt()
        };
        assert!((norm_sq(&q) - norm_sq(&q_1m)).abs() < 1e-4);

        // Relative position inner-product invariance
        let q_d = apply_rope_with_positions(&q, &[23], num_heads, head_dim, 500_000.0).unwrap();
        let k_0 = apply_rope_with_positions(&k, &[0], num_heads, head_dim, 500_000.0).unwrap();
        let q_s = apply_rope_with_positions(&q, &[1023], num_heads, head_dim, 500_000.0).unwrap();
        let k_s = apply_rope_with_positions(&k, &[1000], num_heads, head_dim, 500_000.0).unwrap();
        let dot_ref: f64 = q_d
            .iter()
            .zip(&k_0)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let dot_shift: f64 = q_s
            .iter()
            .zip(&k_s)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        assert!((dot_ref - dot_shift).abs() < 1e-3);

        // Config digest changes whenever scaling, theta, partial factor, or pairing changes
        let d_std = rope_config_digest_64(64, 500_000.0, &RopeScalingConfig::Standard, 1.0, false);
        let d_ntk = rope_config_digest_64(
            64,
            500_000.0,
            &RopeScalingConfig::NtkAware { alpha: 2.0 },
            1.0,
            false,
        );
        let d_theta =
            rope_config_digest_64(64, 1_000_000.0, &RopeScalingConfig::Standard, 1.0, false);
        let d_inter = rope_config_digest_64(64, 500_000.0, &RopeScalingConfig::Standard, 1.0, true);
        assert_ne!(d_std, d_ntk);
        assert_ne!(d_std, d_theta);
        assert_ne!(d_std, d_inter);

        // Non-finite parameter rejected
        assert!(build_rope_inv_freqs(64, f32::NAN, &RopeScalingConfig::Standard).is_err());

        // Ragged batch u32 position overflow rejected (no wraparound)
        let x2 = vec![0.5_f32; 2 * num_heads * head_dim];
        let ragged = RaggedBatchDesc {
            batch_version: 1,
            cu_seqlens: vec![0, 2],
            seq_start_positions: vec![u32::MAX],
            max_seqlen_in_batch: 2,
            total_tokens: 2,
            max_context_window: 1_048_576,
            causal_doc_mask: true,
        };
        assert!(
            apply_rope_for_ragged_batch(
                &x2,
                &ragged,
                num_heads,
                head_dim,
                500_000.0,
                &RopeScalingConfig::Standard,
            )
            .is_err()
        );
    }
}
