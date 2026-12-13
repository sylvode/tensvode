//! Selective KV recomputation primitives for non-prefix chunk blending:
//! - FP64-accumulated Layer-1 Value L2-squared deviation scoring (HKVD)
//! - Deterministic Top-K + boundary anchor token index selection
//! - In-place relative delta-RoPE rotation over the rotary prefix of each KV head

use tensvode_core_error::{CoreError, CoreResult};

/// Computes per-token Layer-1 Value L2-squared deviation (HKVD: High-KV-Deviation):
/// `sum_d (new_v[t, d] - old_v[t, d])^2` using FP64 accumulation for numerical stability.
pub fn compute_hkvd_scores(
    old_v: &[f32],
    new_v: &[f32],
    num_tokens: usize,
    v_dim: usize,
) -> CoreResult<Vec<f32>> {
    if v_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "compute_hkvd_scores requires non-zero v_dim",
        ));
    }
    let expected = num_tokens
        .checked_mul(v_dim)
        .ok_or(CoreError::InvalidLayout(
            "compute_hkvd_scores shape overflow",
        ))?;
    if old_v.len() != expected || new_v.len() != expected {
        return Err(CoreError::InvalidLayout(
            "compute_hkvd_scores buffer length mismatch",
        ));
    }

    let mut scores = Vec::with_capacity(num_tokens);
    for (old_tok, new_tok) in old_v.chunks_exact(v_dim).zip(new_v.chunks_exact(v_dim)) {
        let mut acc = 0.0_f64;
        for (&o, &n) in old_tok.iter().zip(new_tok.iter()) {
            let diff = f64::from(n) - f64::from(o);
            acc = diff.mul_add(diff, acc);
        }
        scores.push(acc as f32);
    }
    Ok(scores)
}

/// Deterministically selects the top `ceil(num_tokens * recompute_ratio)` highest-HKVD token
/// indices (tie-broken by lowest token index) plus all mandatory `chunk_boundaries` anchor
/// tokens. The returned index vector is sorted in ascending order and deduplicated.
pub fn select_hkvd_recompute_indices(
    hkvd_scores: &[f32],
    recompute_ratio: f32,
    chunk_boundaries: &[usize],
) -> CoreResult<Vec<usize>> {
    if !recompute_ratio.is_finite() || !(0.0..=1.0).contains(&recompute_ratio) {
        return Err(CoreError::Config(
            "select_hkvd_recompute_indices requires recompute_ratio in [0.0, 1.0]",
        ));
    }
    let num_tokens = hkvd_scores.len();
    for &boundary in chunk_boundaries {
        if boundary >= num_tokens {
            return Err(CoreError::InvalidLayout(
                "select_hkvd_recompute_indices boundary index out of bounds",
            ));
        }
    }
    if num_tokens == 0 {
        return Ok(Vec::new());
    }

    let top_k = ((num_tokens as f32) * recompute_ratio).ceil() as usize;
    let top_k = top_k.min(num_tokens);

    let mut selected = Vec::with_capacity(top_k.saturating_add(chunk_boundaries.len()));
    if top_k == num_tokens {
        selected.extend(0..num_tokens);
    } else if top_k > 0 {
        let mut ranked: Vec<(usize, f32)> = hkvd_scores.iter().copied().enumerate().collect();
        let cmp =
            |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        ranked.select_nth_unstable_by(top_k - 1, cmp);
        selected.extend(ranked[..top_k].iter().map(|&(idx, _)| idx));
    }

    selected.extend_from_slice(chunk_boundaries);
    selected.sort_unstable();
    selected.dedup();
    Ok(selected)
}

/// Applies an in-place relative positional RoPE shift (`delta_pos = new_pos - old_pos`)
/// exclusively to the leading rotary prefix `0..rotary_dim` of every KV head using NeoX
/// half-split pairing `(i, i + rotary_dim / 2)`, leaving trailing unrotated dimensions
/// `rotary_dim..head_dim` bit-for-bit untouched.
pub fn apply_delta_rope_inplace(
    k_tensor: &mut [f32],
    num_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    delta_pos: i32,
    rope_theta: f32,
) -> CoreResult<()> {
    if num_kv_heads == 0 || head_dim == 0 {
        return Err(CoreError::InvalidLayout(
            "apply_delta_rope_inplace requires non-zero num_kv_heads and head_dim",
        ));
    }
    if rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Err(CoreError::InvalidLayout(
            "apply_delta_rope_inplace requires even rotary_dim <= head_dim",
        ));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(CoreError::Config(
            "apply_delta_rope_inplace requires finite positive rope_theta",
        ));
    }
    let token_stride = num_kv_heads
        .checked_mul(head_dim)
        .ok_or(CoreError::InvalidLayout(
            "apply_delta_rope_inplace token stride overflow",
        ))?;
    let expected_len = num_tokens
        .checked_mul(token_stride)
        .ok_or(CoreError::InvalidLayout(
            "apply_delta_rope_inplace tensor length overflow",
        ))?;
    if k_tensor.len() != expected_len {
        return Err(CoreError::InvalidLayout(
            "apply_delta_rope_inplace buffer length mismatch",
        ));
    }
    if delta_pos == 0 || rotary_dim == 0 || num_tokens == 0 {
        return Ok(());
    }

    let half = rotary_dim / 2;
    let theta_f64 = f64::from(rope_theta);
    let inv_rotary = 1.0_f64 / (rotary_dim as f64);
    let delta_f64 = f64::from(delta_pos);

    let mut cos_sin = Vec::with_capacity(half);
    for i in 0..half {
        let exponent = -((2 * i) as f64) * inv_rotary;
        let inv_freq = theta_f64.powf(exponent);
        let angle = delta_f64 * inv_freq;
        let (sin_a, cos_a) = angle.sin_cos();
        cos_sin.push((cos_a, sin_a));
    }

    for token_slice in k_tensor.chunks_exact_mut(token_stride) {
        for head_slice in token_slice.chunks_exact_mut(head_dim) {
            for (i, &(cos_a, sin_a)) in cos_sin.iter().enumerate() {
                let x0 = f64::from(head_slice[i]);
                let x1 = f64::from(head_slice[half + i]);
                head_slice[i] = (x0 * cos_a - x1 * sin_a) as f32;
                head_slice[half + i] = (x1 * cos_a + x0 * sin_a) as f32;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn hkvd_scores_and_top15_selection_with_boundaries_are_deterministic() {
        let num_tokens = 20;
        let v_dim = 8;
        let old_v = vec![1.0_f32; num_tokens * v_dim];
        let mut new_v = old_v.clone();

        // Inject large deviations on tokens 3, 11, and 17 (top 15% of 20 tokens = 3 tokens).
        for d in 0..v_dim {
            new_v[3 * v_dim + d] += 2.0; // score = 8 * 4 = 32
            new_v[11 * v_dim + d] += 3.0; // score = 8 * 9 = 72
            new_v[17 * v_dim + d] += 4.0; // score = 8 * 16 = 128
            // Smaller deviation on token 7.
            new_v[7 * v_dim + d] += 0.5; // score = 8 * 0.25 = 2
        }

        let scores = compute_hkvd_scores(&old_v, &new_v, num_tokens, v_dim).unwrap();
        assert_eq!(scores.len(), num_tokens);
        assert!((scores[3] - 32.0).abs() < 1e-5);
        assert!((scores[11] - 72.0).abs() < 1e-5);
        assert!((scores[17] - 128.0).abs() < 1e-5);
        assert!((scores[7] - 2.0).abs() < 1e-5);
        assert_eq!(scores[0], 0.0);

        // Mandatory boundary anchors at 0 and 10 (plus duplicate 10 and already-selected 17).
        let selected = select_hkvd_recompute_indices(&scores, 0.15, &[10, 0, 17, 10]).unwrap();
        assert_eq!(selected, vec![0, 3, 10, 11, 17]);
    }

    #[test]
    fn hkvd_selection_tie_breaks_by_lowest_token_index() {
        let scores = [5.0_f32, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        // ceil(10 * 0.2) = 2 -> must pick lowest indices 0 and 1 among the 5.0 ties.
        let selected = select_hkvd_recompute_indices(&scores, 0.2, &[8]).unwrap();
        assert_eq!(selected, vec![0, 1, 8]);
    }

    #[test]
    fn delta_rope_roundtrip_restores_rotary_prefix_and_preserves_tail_bits() {
        let num_tokens = 6;
        let num_kv_heads = 3;
        let head_dim = 16;
        let rotary_dim = 8;
        let rope_theta = 10_000.0_f32;
        let delta = 512_i32;

        let original: Vec<f32> = (0..num_tokens * num_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.173).sin() * 3.5 + 0.25)
            .collect();
        let mut shifted = original.clone();

        apply_delta_rope_inplace(
            &mut shifted,
            num_tokens,
            num_kv_heads,
            head_dim,
            rotary_dim,
            delta,
            rope_theta,
        )
        .unwrap();

        // Rotary prefix must have changed; trailing unrotated dims must be bit-for-bit identical.
        let mut rotary_changed = false;
        for t in 0..num_tokens {
            for h in 0..num_kv_heads {
                let base = (t * num_kv_heads + h) * head_dim;
                for d in 0..rotary_dim {
                    if shifted[base + d].to_bits() != original[base + d].to_bits() {
                        rotary_changed = true;
                    }
                }
                for d in rotary_dim..head_dim {
                    assert_eq!(
                        shifted[base + d].to_bits(),
                        original[base + d].to_bits(),
                        "unrotated dim {d} must remain bit-for-bit identical after +delta"
                    );
                }
            }
        }
        assert!(
            rotary_changed,
            "rotary prefix must change for non-zero delta"
        );

        // Applying -delta must invert +delta to < 1e-5 while keeping tail bit-exact.
        apply_delta_rope_inplace(
            &mut shifted,
            num_tokens,
            num_kv_heads,
            head_dim,
            rotary_dim,
            -delta,
            rope_theta,
        )
        .unwrap();

        for t in 0..num_tokens {
            for h in 0..num_kv_heads {
                let base = (t * num_kv_heads + h) * head_dim;
                for d in 0..rotary_dim {
                    let err = (shifted[base + d] - original[base + d]).abs();
                    assert!(
                        err < 1e-5,
                        "roundtrip drift too large at token={t} head={h} dim={d}: err={err}"
                    );
                }
                for d in rotary_dim..head_dim {
                    assert_eq!(
                        shifted[base + d].to_bits(),
                        original[base + d].to_bits(),
                        "unrotated dim {d} must remain bit-for-bit identical after -delta"
                    );
                }
            }
        }
    }

    #[test]
    fn cacheblend_primitives_reject_invalid_inputs() {
        assert!(compute_hkvd_scores(&[], &[], 0, 0).is_err());
        assert!(compute_hkvd_scores(&[1.0], &[1.0, 2.0], 1, 2).is_err());
        assert!(select_hkvd_recompute_indices(&[1.0, 2.0], -0.1, &[]).is_err());
        assert!(select_hkvd_recompute_indices(&[1.0, 2.0], 1.5, &[]).is_err());
        assert!(select_hkvd_recompute_indices(&[1.0, 2.0], 0.5, &[2]).is_err());

        let mut buf = vec![0.0_f32; 8];
        assert!(apply_delta_rope_inplace(&mut buf, 1, 1, 8, 5, 4, 10_000.0).is_err());
        assert!(apply_delta_rope_inplace(&mut buf, 1, 1, 8, 10, 4, 10_000.0).is_err());
        assert!(apply_delta_rope_inplace(&mut buf, 1, 1, 8, 4, 4, 0.0).is_err());
        assert!(apply_delta_rope_inplace(&mut buf, 2, 1, 8, 4, 4, 10_000.0).is_err());
    }
}
