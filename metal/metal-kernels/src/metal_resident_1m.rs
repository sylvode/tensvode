//! 1M Context Engineering Helpers for Apple Silicon Metal Resident Engines:
//! - YaRN / NTK-by-parts RoPE inverse-frequency computation (`compute_yarn_inv_freqs_f32`)
//! - Dynamic growing KV cache allocation (`4096 -> 8192 -> ... -> 1,048,576`) so booting at
//!   1M logical context costs only `< 50 MiB` initial KV and grows seamlessly on demand.

use tensvode_core_error::{CoreError, CoreResult};

pub const DEFAULT_INITIAL_RESIDENT_KV_TOKENS: usize = 4096;

/// Resolves initial KV allocation capacity for a session whose logical ceiling is `max_seq_len`.
/// Honors optional `TV_INITIAL_KV_TOKENS`, otherwise boots at `min(max_seq_len, 4096)`.
#[must_use]
pub fn initial_kv_capacity_for_1m(max_seq_len: usize) -> usize {
    let init = std::env::var("TV_INITIAL_KV_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_INITIAL_RESIDENT_KV_TOKENS);
    max_seq_len.min(init).max(1)
}

/// Computes doubling next KV capacity sufficient to hold `needed_tokens` up to `max_seq_len`.
pub fn next_growing_kv_capacity(
    current_cap: usize,
    needed_tokens: usize,
    max_seq_len: usize,
) -> CoreResult<usize> {
    if needed_tokens > max_seq_len {
        return Err(CoreError::ResourceExhausted(
            "requested sequence length exceeds ResidentTransformerSpec.max_seq_len",
        ));
    }
    let mut cap = current_cap.max(1);
    while cap < needed_tokens {
        cap = cap.saturating_mul(2).min(max_seq_len);
    }
    Ok(cap)
}

/// Computes RoPE inverse frequencies with optional YaRN NTK-by-parts frequency scaling
/// (Peng et al., ICLR 2024). When `scale <= 1.0`, matches standard FP64 RoPE bit-for-bit.
///
/// Activated when `TV_ROPE_SCALE_FACTOR > 1.0` OR (`TV_ROPE_YARN=1` and `target_ctx > native_ctx`).
#[must_use]
pub fn compute_yarn_inv_freqs_f32(head_dim: usize, rope_theta: f32, target_ctx: usize) -> Vec<f32> {
    let native_ctx = std::env::var("TV_ROPE_ORIG_CTX")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v >= 256)
        .unwrap_or(32_768);
    let explicit_scale = std::env::var("TV_ROPE_SCALE_FACTOR")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let yarn_flag = std::env::var("TV_ROPE_YARN")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let scale = if let Some(s) = explicit_scale {
        s
    } else if yarn_flag && target_ctx > native_ctx {
        target_ctx as f64 / native_ctx as f64
    } else {
        1.0
    };
    compute_yarn_inv_freqs_explicit(head_dim, rope_theta, native_ctx, scale, 32.0, 1.0)
}

/// Pure deterministic YaRN NTK-by-parts RoPE inverse frequency formula.
#[must_use]
pub fn compute_yarn_inv_freqs_explicit(
    head_dim: usize,
    rope_theta: f32,
    native_ctx: usize,
    scale: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> Vec<f32> {
    let half_dim = head_dim / 2;
    let theta = f64::from(rope_theta);
    let hd = head_dim as f64;
    if scale <= 1.0 + 1e-9 {
        return (0..half_dim)
            .map(|i| (1.0_f64 / theta.powf((2 * i) as f64 / hd)) as f32)
            .collect();
    }
    let low_wl = (native_ctx as f64) / beta_fast.max(1e-6);
    let high_wl = (native_ctx as f64) / beta_slow.max(1e-6);
    let span = (high_wl - low_wl).max(1e-6);
    (0..half_dim)
        .map(|i| {
            let base = 1.0_f64 / theta.powf((2 * i) as f64 / hd);
            let wl = (2.0 * core::f64::consts::PI) / base;
            let ramp = ((wl - low_wl) / span).clamp(0.0, 1.0);
            let interp = base / scale;
            ((1.0 - ramp) * base + ramp * interp) as f32
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn yarn_preserves_high_freq_interpolates_low_freq_and_grows_to_1m() {
        let base = compute_yarn_inv_freqs_explicit(64, 10_000.0, 32_768, 1.0, 32.0, 1.0);
        let yarn = compute_yarn_inv_freqs_explicit(64, 10_000.0, 32_768, 32.0, 32.0, 1.0);
        assert_eq!(base.len(), 32);
        // High-frequency dim 0 (wavelength ~6.28 << 1024) stays untouched!
        assert!((base[0] - yarn[0]).abs() < 1e-6);
        // Low-frequency dim 31 (wavelength ~45k > 32768) smoothly scales down by 1/32!
        assert!((yarn[31] - base[31] / 32.0).abs() < base[31] * 0.05);
        for i in 0..32 {
            assert!(yarn[i].is_finite() && yarn[i] > 0.0 && yarn[i] <= base[i] + 1e-7);
        }

        // Dynamic KV capacity doubles smoothly up to 1M (1,048,576)!
        let mut cap = 4096_usize;
        for needed in [4097, 16_384, 65_537, 524_289, 1_048_576] {
            cap = next_growing_kv_capacity(cap, needed, 1_048_576).unwrap();
            assert!(cap >= needed && cap <= 1_048_576);
        }
        assert_eq!(cap, 1_048_576);
        assert!(next_growing_kv_capacity(cap, 1_048_577, 1_048_576).is_err());
    }
}
