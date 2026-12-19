//! `tensvode-cpu-scalar` — Single-threaded deterministic scalar reference kernels verified against
//! hand-computed matrices and FP64 truth.

use tensvode_core_error::{CoreError, CoreResult};

/// Explicit numeric precision & reduction order metadata recorded for CPU MatMul paths (`D03A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulPrecisionMetadata {
    pub mul_dtype: &'static str,
    pub accum_dtype: &'static str,
    pub writeback_dtype: &'static str,
    pub reduction_order: &'static str,
    pub branch_label: &'static str,
}

/// Deterministic row-major FP32 matrix multiplication: `C[m, n] = A[m, k] * B[k, n]`.
///
/// Enforces checked element/byte products (`D03A`), returns an empty unallocated vector when
/// `m == 0 || n == 0`, and returns all zeros when `k == 0`.
pub fn matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> CoreResult<Vec<f32>> {
    let a_elems = m
        .checked_mul(k)
        .ok_or(CoreError::InvalidLayout("matmul_f32 m*k element overflow"))?;
    let b_elems = k
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("matmul_f32 k*n element overflow"))?;
    let out_elems = m
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("matmul_f32 m*n element overflow"))?;
    let _ = a_elems
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("matmul_f32 A byte size overflow"))?;
    let _ = b_elems
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("matmul_f32 B byte size overflow"))?;
    let out_bytes = out_elems
        .checked_mul(4)
        .ok_or(CoreError::InvalidLayout("matmul_f32 C byte size overflow"))?;
    if out_bytes > (isize::MAX as usize) {
        return Err(CoreError::InvalidLayout(
            "matmul_f32 output allocation exceeds isize::MAX bytes",
        ));
    }
    if a.len() != a_elems || b.len() != b_elems {
        return Err(CoreError::InvalidLayout(
            "matmul_f32 input slice length mismatch",
        ));
    }
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    if k == 0 {
        return Ok(vec![0.0_f32; out_elems]);
    }
    let mut out = vec![0.0_f32; out_elems];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[row * k + p]) * f64::from(b[p * n + col]);
            }
            out[row * n + col] = acc as f32;
        }
    }
    Ok(out)
}

/// Runs [`matmul_f32`] and returns explicit [`MatmulPrecisionMetadata`] (`D03A`).
pub fn matmul_f32_with_metadata(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> CoreResult<(Vec<f32>, MatmulPrecisionMetadata)> {
    let out = matmul_f32(a, b, m, k, n)?;
    let meta = MatmulPrecisionMetadata {
        mul_dtype: "f64",
        accum_dtype: "f64",
        writeback_dtype: "f32",
        reduction_order: "left_to_right_k",
        branch_label: if n == 1 { "scalar_gemv" } else { "scalar_gemm" },
    };
    Ok((out, meta))
}

/// RMSNorm with FP32/FP64 high-precision variance accumulation.
pub fn rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> CoreResult<Vec<f32>> {
    if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
        return Err(CoreError::InvalidLayout("rmsnorm_f32 dimension mismatch"));
    }
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let slice = &x[r * hidden..(r + 1) * hidden];
        let mean_sq = slice
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / (hidden as f64);
        let inv_rms = 1.0_f64 / (mean_sq + f64::from(eps)).sqrt();
        for c in 0..hidden {
            out[r * hidden + c] = (f64::from(slice[c]) * inv_rms * f64::from(weight[c])) as f32;
        }
    }
    Ok(out)
}

/// Applies Rotary Position Embedding (RoPE) given explicit per-token absolute positions.
pub fn rope_f32(
    x: &[f32],
    positions: &[u32],
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> CoreResult<Vec<f32>> {
    if head_dim % 2 != 0 || num_heads == 0 {
        return Err(CoreError::InvalidLayout(
            "rope_f32 requires non-zero heads and even head_dim",
        ));
    }
    let token_stride = num_heads * head_dim;
    if x.len() != positions.len() * token_stride {
        return Err(CoreError::InvalidLayout("rope_f32 buffer length mismatch"));
    }
    let mut out = x.to_vec();
    let half = head_dim / 2;
    for (t_idx, &pos) in positions.iter().enumerate() {
        for h in 0..num_heads {
            let base = t_idx * token_stride + h * head_dim;
            for i in 0..half {
                let exponent = (2 * i) as f64 / (head_dim as f64);
                let freq = 1.0_f64 / f64::from(theta).powf(exponent);
                let angle = (pos as f64) * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let x0 = f64::from(x[base + i]);
                let x1 = f64::from(x[base + half + i]);
                out[base + i] = (x0 * cos_a - x1 * sin_a) as f32;
                out[base + half + i] = (x1 * cos_a + x0 * sin_a) as f32;
            }
        }
    }
    Ok(out)
}

/// Fused SwiGLU gated activation: `silu(gate) * up`.
pub fn swiglu_f32(gate: &[f32], up: &[f32]) -> CoreResult<Vec<f32>> {
    if gate.len() != up.len() {
        return Err(CoreError::InvalidLayout(
            "swiglu_f32 gate/up length mismatch",
        ));
    }
    let mut out = Vec::with_capacity(gate.len());
    for (&g, &u) in gate.iter().zip(up.iter()) {
        let gf = f64::from(g);
        let silu = gf / (1.0 + (-gf).exp());
        out.push((silu * f64::from(u)) as f32);
    }
    Ok(out)
}

/// Grouped-Query Attention (GQA) supporting causal + optional sliding window or full bidirectional attention.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_f32(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    q_len: usize,
    kv_len: usize,
    q_start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
    sliding_window: Option<usize>,
) -> CoreResult<Vec<f32>> {
    if num_kv_heads == 0 || num_q_heads % num_kv_heads != 0 || head_dim == 0 {
        return Err(CoreError::InvalidLayout("invalid GQA head configuration"));
    }
    if q.len() != q_len * num_q_heads * head_dim
        || k_cache.len() != kv_len * num_kv_heads * head_dim
        || v_cache.len() != kv_len * num_kv_heads * head_dim
    {
        return Err(CoreError::InvalidLayout(
            "GQA tensor slice dimension mismatch",
        ));
    }
    let group_ratio = num_q_heads / num_kv_heads;
    let scale = 1.0_f64 / (head_dim as f64).sqrt();
    let mut out = vec![0.0_f32; q.len()];

    for qi in 0..q_len {
        let abs_q_pos = q_start_pos + qi;
        for qh in 0..num_q_heads {
            let kvh = qh / group_ratio;
            let q_off = (qi * num_q_heads + qh) * head_dim;
            let mut scores = Vec::with_capacity(kv_len);
            let mut max_score = f64::NEG_INFINITY;

            for ki in 0..kv_len {
                let masked_out = (causal && ki > abs_q_pos)
                    || sliding_window.is_some_and(|w| abs_q_pos >= ki && (abs_q_pos - ki) >= w);
                if masked_out {
                    scores.push(f64::NEG_INFINITY);
                    continue;
                }
                let k_off = (ki * num_kv_heads + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_off + d]) * f64::from(k_cache[k_off + d]);
                }
                let s = dot * scale;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }

            if !max_score.is_finite() {
                return Err(CoreError::NumericalFault(
                    "all keys masked out in GQA attention",
                ));
            }

            let mut exp_sum = 0.0_f64;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_score).exp();
                    exp_sum += *s;
                } else {
                    *s = 0.0;
                }
            }

            let out_off = (qi * num_q_heads + qh) * head_dim;
            for (ki, &score) in scores.iter().enumerate() {
                let prob = score / exp_sum;
                if prob == 0.0 {
                    continue;
                }
                let v_off = (ki * num_kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    out[out_off + d] += (prob * f64::from(v_cache[v_off + d])) as f32;
                }
            }
        }
    }
    Ok(out)
}

/// Gated linear recurrent state scan for `model-recurrent` (`h_t = decay * h_{t-1} + input_t`),
/// returning `(outputs [seq_len * dim], trajectory_states [(seq_len) * dim])` so speculative
/// commit can slice the exact step `a` state without mutating `h_init` in place!
pub fn linear_recurrent_scan_f32(
    h_init: &[f32],
    inputs: &[f32],
    decay: &[f32],
    seq_len: usize,
    dim: usize,
) -> CoreResult<(Vec<f32>, Vec<Vec<f32>>)> {
    if h_init.len() != dim || decay.len() != dim || inputs.len() != seq_len * dim {
        return Err(CoreError::InvalidLayout(
            "linear_recurrent_scan_f32 dimension mismatch",
        ));
    }
    let mut cur = h_init.to_vec();
    let mut outputs = Vec::with_capacity(seq_len * dim);
    let mut trajectory = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        for d in 0..dim {
            cur[d] =
                (f64::from(decay[d]) * f64::from(cur[d]) + f64::from(inputs[t * dim + d])) as f32;
        }
        outputs.extend_from_slice(&cur);
        trajectory.push(cur.clone());
    }
    Ok((outputs, trajectory))
}

/// Numerically stable FP64 Softmax used by `decode-verify` and loss verification (`D04B`).
/// Subtracts `max_l` and keeps `log_z = sum_exp.ln()` shifted without adding `max_l` back.
pub fn stable_softmax_f64(logits: &[f64]) -> CoreResult<Vec<f64>> {
    if logits.is_empty() {
        return Err(CoreError::InvalidLayout(
            "empty logits in stable_softmax_f64",
        ));
    }
    if logits.iter().any(|x| x.is_nan() || (*x == f64::INFINITY)) {
        return Err(CoreError::NumericalFault(
            "NaN or +Inf detected in stable_softmax_f64 logits",
        ));
    }
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_l.is_finite() {
        return Err(CoreError::GrammarDeadlock("all logits are -infinity"));
    }
    let sum_exp: f64 = logits
        .iter()
        .map(|&x| {
            if x.is_finite() {
                (x - max_l).exp()
            } else {
                0.0
            }
        })
        .sum();
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return Err(CoreError::NumericalFault(
            "non-positive or non-finite softmax partition function",
        ));
    }
    let log_z = sum_exp.ln();
    Ok(logits
        .iter()
        .map(|&x| {
            if x.is_finite() {
                ((x - max_l) - log_z).exp()
            } else {
                0.0
            }
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_matmul_and_recurrent_trajectory_match_truth() {
        // Hand-computed 2x3 * 3x2: [[1, 2, 3], [4, 5, 6]] * [[7, 8], [9, 1], [2, 3]] = [[31, 19], [85, 55]]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 1.0, 2.0, 3.0];
        let c = matmul_f32(&a, &b, 2, 3, 2).unwrap();
        assert_eq!(c, vec![31.0, 19.0, 85.0, 55.0]);

        // Linear recurrence h' = 10*h + t: h_0 = 0, inputs [2, 4] -> trajectory [2, 24]
        let (_, traj) = linear_recurrent_scan_f32(&[0.0], &[2.0, 4.0], &[10.0], 2, 1).unwrap();
        assert_eq!(traj, vec![vec![2.0], vec![24.0]]);

        // D04B: 2^53 and 2^54 equal logits MUST yield [0.5, 0.5] summing to 1.0 (not [1.0, 1.0]).
        for shift in [(1_u64 << 53) as f64, (1_u64 << 54) as f64] {
            let p = stable_softmax_f64(&[shift, shift]).unwrap();
            assert!((p[0] - 0.5).abs() < 1e-14 && (p[1] - 0.5).abs() < 1e-14);
            assert!(((p[0] + p[1]) - 1.0).abs() < 1e-14);
        }
        assert!(stable_softmax_f64(&[f64::INFINITY, 0.0]).is_err());
        assert!(stable_softmax_f64(&[f64::NEG_INFINITY, f64::NEG_INFINITY]).is_err());
    }
}
