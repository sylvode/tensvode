//! 1M Context Engineering Helpers for NVIDIA CUDA Resident Engines:
//! - YaRN / NTK-by-parts RoPE inverse-frequency computation (`compute_cuda_yarn_inv_freqs_f32`)
//! - Dynamic growing KV cache allocation (`4096 -> 8192 -> ... -> 1,048,576`) so booting at
//!   1M logical context costs only `< 50 MiB` initial VRAM and grows seamlessly via `cuMemcpyDtoD`.

use tensvode_core_error::{CoreError, CoreResult};

pub const DEFAULT_CUDA_INITIAL_KV_TOKENS: usize = 4096;

#[must_use]
pub fn initial_cuda_kv_capacity_for_1m(max_seq_len: usize) -> usize {
    let init = std::env::var("TV_INITIAL_KV_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_CUDA_INITIAL_KV_TOKENS);
    max_seq_len.min(init).max(1)
}

pub fn next_growing_cuda_kv_capacity(
    current_cap: usize,
    needed_tokens: usize,
    max_seq_len: usize,
) -> CoreResult<usize> {
    if needed_tokens > max_seq_len {
        return Err(CoreError::ResourceExhausted(
            "requested sequence length exceeds CudaResidentSpec.max_seq_len",
        ));
    }
    let mut cap = current_cap.max(1);
    while cap < needed_tokens {
        cap = cap.saturating_mul(2).min(max_seq_len);
    }
    Ok(cap)
}

/// Computes RoPE inverse frequencies with optional YaRN NTK-by-parts scaling for 1M context.
#[must_use]
pub fn compute_cuda_yarn_inv_freqs_f32(
    head_dim: usize,
    rope_theta: f32,
    target_ctx: usize,
) -> Vec<f32> {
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
    compute_cuda_yarn_inv_freqs_explicit(head_dim, rope_theta, native_ctx, scale, 32.0, 1.0)
}

#[must_use]
pub fn compute_cuda_yarn_inv_freqs_explicit(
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
    fn cuda_yarn_scaling_and_1m_kv_growth_policy_verified() {
        let base = compute_cuda_yarn_inv_freqs_explicit(128, 1_000_000.0, 32_768, 1.0, 32.0, 1.0);
        let yarn = compute_cuda_yarn_inv_freqs_explicit(128, 1_000_000.0, 32_768, 32.0, 32.0, 1.0);
        assert_eq!(base.len(), 64);
        assert!((base[0] - yarn[0]).abs() < 1e-6);
        assert!(yarn[63] < base[63]);
        assert_eq!(
            next_growing_cuda_kv_capacity(4096, 524_289, 1_048_576).unwrap(),
            1_048_576
        );
        assert!(next_growing_cuda_kv_capacity(4096, 1_048_577, 1_048_576).is_err());
    }
}
