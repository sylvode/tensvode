//! `tensvode-model-recurrent` — Linear-attention / SSM recurrent block supporting non-destructive
//! speculative trajectory staging (`h_init` never mutated until atomic `decode-commit`!).

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Debug)]
pub struct LinearRecurrentLayer {
    pub in_proj_weight: Vec<f32>,
    pub out_proj_weight: Vec<f32>,
    pub decay: Vec<f32>,
    pub hidden_dim: usize,
}

impl LinearRecurrentLayer {
    /// Computes `[seq_len, hidden_dim]` output and returns the full per-step state trajectory
    /// `Vec<Vec<f32>>` of length `seq_len` without modifying `h_init`.
    pub fn forward_staged(
        &self,
        x: &[f32],
        seq_len: usize,
        h_init: &[f32],
        backend: &dyn ComputeBackend,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<(Vec<f32>, Vec<Vec<f32>>)> {
        let u = backend.matmul_f32(
            x,
            &self.in_proj_weight,
            seq_len,
            self.hidden_dim,
            self.hidden_dim,
            ctx,
        )?;
        if h_init.len() != self.hidden_dim
            || self.decay.len() != self.hidden_dim
            || u.len() != seq_len * self.hidden_dim
        {
            return Err(CoreError::InvalidLayout(
                "LinearRecurrentLayer dimension mismatch",
            ));
        }
        if !h_init.iter().all(|v| v.is_finite())
            || !self.decay.iter().all(|v| v.is_finite())
            || !u.iter().all(|v| v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "LinearRecurrentLayer received non-finite input, decay, or initial state",
            ));
        }
        let mut cur = h_init.to_vec();
        let mut states_flat = Vec::with_capacity(seq_len * self.hidden_dim);
        let mut trajectory = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            for (d, cur_val) in cur.iter_mut().enumerate() {
                let next = (f64::from(self.decay[d]) * f64::from(*cur_val)
                    + f64::from(u[t * self.hidden_dim + d])) as f32;
                if !next.is_finite() {
                    return Err(CoreError::InvalidLayout(
                        "LinearRecurrentLayer produced non-finite recurrent state",
                    ));
                }
                *cur_val = next;
            }
            states_flat.extend_from_slice(&cur);
            trajectory.push(cur.clone());
        }
        let out = backend.matmul_f32(
            &states_flat,
            &self.out_proj_weight,
            seq_len,
            self.hidden_dim,
            self.hidden_dim,
            ctx,
        )?;
        if !out.iter().all(|v| v.is_finite()) {
            return Err(CoreError::InvalidLayout(
                "LinearRecurrentLayer produced non-finite output",
            ));
        }
        Ok((out, trajectory))
    }
}

/// Configuration for a `Qwen4-35B-A3B` style GatedDeltaNet linear-recurrent attention layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GatedDeltaNetConfig {
    pub hidden_dim: usize,
    pub num_key_heads: usize,
    pub num_value_heads: usize,
    pub key_head_dim: usize,
    pub value_head_dim: usize,
    pub conv_kernel_dim: usize,
}

impl GatedDeltaNetConfig {
    pub fn validate(&self) -> CoreResult<()> {
        if self.hidden_dim == 0
            || self.num_key_heads == 0
            || self.num_value_heads == 0
            || self.key_head_dim == 0
            || self.value_head_dim == 0
            || self.conv_kernel_dim == 0
        {
            return Err(CoreError::Config(
                "GatedDeltaNetConfig requires all dimensions to be > 0",
            ));
        }
        if self.num_value_heads % self.num_key_heads != 0 {
            return Err(CoreError::Config(
                "GatedDeltaNetConfig requires num_value_heads to be a multiple of num_key_heads",
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn q_dim(&self) -> usize {
        self.num_key_heads * self.key_head_dim
    }

    #[inline]
    pub const fn k_dim(&self) -> usize {
        self.num_key_heads * self.key_head_dim
    }

    #[inline]
    pub const fn v_dim(&self) -> usize {
        self.num_value_heads * self.value_head_dim
    }

    #[inline]
    pub const fn conv_dim(&self) -> usize {
        self.q_dim() + self.k_dim() + self.v_dim()
    }

    #[inline]
    pub const fn recurrent_state_len(&self) -> usize {
        self.num_value_heads * self.key_head_dim * self.value_head_dim
    }
}

/// Cloneable recurrent state for `GatedDeltaNetLayer`, enabling exact speculative rollback.
///
/// - `conv_buffer`: rolling causal conv1d ring buffer of shape `[conv_kernel_dim, conv_dim]`.
/// - `conv_pos`: ring write cursor in `0..conv_kernel_dim`.
/// - `recurrent_state`: FP32 matrix state `S` of shape `[num_value_heads, key_head_dim, value_head_dim]`.
#[derive(Clone, Debug, PartialEq)]
pub struct GatedDeltaNetState {
    pub conv_buffer: Vec<f32>,
    pub conv_pos: usize,
    pub recurrent_state: Vec<f32>,
}

impl GatedDeltaNetState {
    pub fn zeros(config: &GatedDeltaNetConfig) -> CoreResult<Self> {
        config.validate()?;
        Ok(Self {
            conv_buffer: vec![0.0_f32; config.conv_kernel_dim * config.conv_dim()],
            conv_pos: 0,
            recurrent_state: vec![0.0_f32; config.recurrent_state_len()],
        })
    }

    pub fn validate(&self, config: &GatedDeltaNetConfig) -> CoreResult<()> {
        config.validate()?;
        if self.conv_buffer.len() != config.conv_kernel_dim * config.conv_dim()
            || self.conv_pos >= config.conv_kernel_dim
            || self.recurrent_state.len() != config.recurrent_state_len()
        {
            return Err(CoreError::InvalidLayout(
                "GatedDeltaNetState shape does not match GatedDeltaNetConfig",
            ));
        }
        Ok(())
    }
}

/// GatedDeltaNet recurrent layer implementing causal depthwise `conv1d` + SiLU, L2-normalized Q/K,
/// sigmoid decay `alpha` and update rate `beta`, FP32 Delta-rule matrix state update, and gated output.
#[derive(Clone, Debug)]
pub struct GatedDeltaNetLayer {
    pub config: GatedDeltaNetConfig,
    /// `[hidden_dim, conv_dim]` row-major projection producing concatenated `[q, k, v]`.
    pub qkv_proj_weight: Vec<f32>,
    /// `[hidden_dim, v_dim]` row-major projection producing output gate logits `g`.
    pub gate_proj_weight: Vec<f32>,
    /// `[hidden_dim, num_value_heads]` row-major projection producing decay logits for `alpha`.
    pub alpha_proj_weight: Vec<f32>,
    /// `[hidden_dim, num_value_heads]` row-major projection producing update logits for `beta`.
    pub beta_proj_weight: Vec<f32>,
    /// `[conv_dim, conv_kernel_dim]` causal depthwise conv1d weights (oldest tap at index `0`).
    pub conv_weight: Vec<f32>,
    /// `[conv_dim]` causal depthwise conv1d bias.
    pub conv_bias: Vec<f32>,
    /// `[v_dim, hidden_dim]` row-major output projection.
    pub out_proj_weight: Vec<f32>,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

fn matvec_in_out(x: &[f32], weight: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_dim];
    for (i, &xi) in x.iter().enumerate().take(in_dim) {
        let row = &weight[i * out_dim..(i + 1) * out_dim];
        for (dst, &w) in out.iter_mut().zip(row.iter()) {
            *dst = xi.mul_add(w, *dst);
        }
    }
    out
}

fn l2_normalize_heads(buf: &mut [f32], num_heads: usize, head_dim: usize) {
    const EPS: f32 = 1e-6_f32;
    for h in 0..num_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        let mut sq_sum = 0.0_f32;
        for &v in head.iter() {
            sq_sum = v.mul_add(v, sq_sum);
        }
        let inv_norm = 1.0_f32 / (sq_sum + EPS).sqrt();
        for v in head.iter_mut() {
            *v *= inv_norm;
        }
    }
}

impl GatedDeltaNetLayer {
    pub fn validate(&self) -> CoreResult<()> {
        self.config.validate()?;
        let h = self.config.hidden_dim;
        let conv_dim = self.config.conv_dim();
        let v_dim = self.config.v_dim();
        let n_vh = self.config.num_value_heads;
        if self.qkv_proj_weight.len() != h * conv_dim
            || self.gate_proj_weight.len() != h * v_dim
            || self.alpha_proj_weight.len() != h * n_vh
            || self.beta_proj_weight.len() != h * n_vh
            || self.conv_weight.len() != conv_dim * self.config.conv_kernel_dim
            || self.conv_bias.len() != conv_dim
            || self.out_proj_weight.len() != v_dim * h
        {
            return Err(CoreError::InvalidLayout(
                "GatedDeltaNetLayer weight dimensions do not match config",
            ));
        }
        Ok(())
    }

    /// Executes a single recurrent step atomically: computes candidate state first, verifies
    /// finiteness of every updated buffer/matrix/output element, and only commits to `state`
    /// on success so numerical anomalies never leave a half-updated state.
    pub fn forward_step(
        &self,
        x_row: &[f32],
        state: &mut GatedDeltaNetState,
    ) -> CoreResult<Vec<f32>> {
        self.validate()?;
        state.validate(&self.config)?;
        let hidden_dim = self.config.hidden_dim;
        if x_row.len() != hidden_dim {
            return Err(CoreError::InvalidLayout(
                "GatedDeltaNetLayer::forward_step input length mismatch",
            ));
        }
        if !x_row.iter().all(|v| v.is_finite())
            || !state.conv_buffer.iter().all(|v| v.is_finite())
            || !state.recurrent_state.iter().all(|v| v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "GatedDeltaNetLayer::forward_step received non-finite input or state",
            ));
        }

        let conv_dim = self.config.conv_dim();
        let conv_k = self.config.conv_kernel_dim;
        let q_dim = self.config.q_dim();
        let k_dim = self.config.k_dim();
        let v_dim = self.config.v_dim();
        let n_kh = self.config.num_key_heads;
        let n_vh = self.config.num_value_heads;
        let dk = self.config.key_head_dim;
        let dv = self.config.value_head_dim;

        let mut candidate = state.clone();

        // 1. Input projections
        let raw_qkv = matvec_in_out(x_row, &self.qkv_proj_weight, hidden_dim, conv_dim);
        let gate_logits = matvec_in_out(x_row, &self.gate_proj_weight, hidden_dim, v_dim);
        let alpha_logits = matvec_in_out(x_row, &self.alpha_proj_weight, hidden_dim, n_vh);
        let beta_logits = matvec_in_out(x_row, &self.beta_proj_weight, hidden_dim, n_vh);

        // 2. Rolling causal depthwise conv1d + SiLU on candidate state
        let write_start = candidate.conv_pos * conv_dim;
        candidate.conv_buffer[write_start..write_start + conv_dim].copy_from_slice(&raw_qkv);
        candidate.conv_pos = (candidate.conv_pos + 1) % conv_k;

        let mut conv_out = vec![0.0_f32; conv_dim];
        for (c, out_c) in conv_out.iter_mut().enumerate() {
            let mut acc = self.conv_bias[c];
            let w_base = c * conv_k;
            for k_idx in 0..conv_k {
                let ring_slot = (candidate.conv_pos + k_idx) % conv_k;
                let tap = candidate.conv_buffer[ring_slot * conv_dim + c];
                acc = self.conv_weight[w_base + k_idx].mul_add(tap, acc);
            }
            *out_c = silu_f32(acc);
        }

        // 3. Split Q, K, V and L2-normalize Q and K per head
        let mut q = conv_out[0..q_dim].to_vec();
        let mut k = conv_out[q_dim..q_dim + k_dim].to_vec();
        let v = &conv_out[q_dim + k_dim..conv_dim];
        l2_normalize_heads(&mut q, n_kh, dk);
        l2_normalize_heads(&mut k, n_kh, dk);

        // 4. Exact FP32 Delta-rule recurrent matrix update per value head:
        //    S_t = alpha * S_{t-1} + beta * (v - S_{t-1}^T k) k^T   (stored as [dk, dv])
        //    y   = sigmoid(g) * (S_t^T q)
        let group_size = n_vh / n_kh;
        let head_mat_stride = dk * dv;
        let mut gated_y = vec![0.0_f32; v_dim];
        let mut pred_v = vec![0.0_f32; dv];

        for vh in 0..n_vh {
            let kh = vh / group_size;
            let q_h = &q[kh * dk..(kh + 1) * dk];
            let k_h = &k[kh * dk..(kh + 1) * dk];
            let v_h = &v[vh * dv..(vh + 1) * dv];
            let g_h = &gate_logits[vh * dv..(vh + 1) * dv];
            let y_h = &mut gated_y[vh * dv..(vh + 1) * dv];

            let alpha = sigmoid_f32(alpha_logits[vh]);
            let beta = sigmoid_f32(beta_logits[vh]);
            let s_mat =
                &mut candidate.recurrent_state[vh * head_mat_stride..(vh + 1) * head_mat_stride];

            // Compute pred_v = S_{t-1}^T k  (length dv)
            pred_v.fill(0.0_f32);
            for (i, &ki) in k_h.iter().enumerate() {
                let s_row = &s_mat[i * dv..(i + 1) * dv];
                for (p, &s_ij) in pred_v.iter_mut().zip(s_row.iter()) {
                    *p = ki.mul_add(s_ij, *p);
                }
            }

            // Update S_t[i, j] = alpha * S_{t-1}[i, j] + beta * k[i] * (v[j] - pred_v[j])
            // and accumulate read_out[j] = sum_i S_t[i, j] * q[i]
            y_h.fill(0.0_f32);
            for i in 0..dk {
                let ki = k_h[i];
                let qi = q_h[i];
                let beta_ki = beta * ki;
                let s_row = &mut s_mat[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    let delta_j = v_h[j] - pred_v[j];
                    let updated = alpha.mul_add(s_row[j], beta_ki * delta_j);
                    s_row[j] = updated;
                    y_h[j] = qi.mul_add(updated, y_h[j]);
                }
            }

            for j in 0..dv {
                y_h[j] *= sigmoid_f32(g_h[j]);
            }
        }

        // 5. Output projection back to hidden_dim and atomic pre-commit finiteness verification
        let out = matvec_in_out(&gated_y, &self.out_proj_weight, v_dim, hidden_dim);
        if !candidate.conv_buffer.iter().all(|v| v.is_finite())
            || !candidate.recurrent_state.iter().all(|v| v.is_finite())
            || !out.iter().all(|v| v.is_finite())
        {
            return Err(CoreError::InvalidLayout(
                "GatedDeltaNetLayer::forward_step produced non-finite state or output; aborted before commit",
            ));
        }
        *state = candidate;
        Ok(out)
    }

    /// Evaluates a sequence of `seq_len` steps starting from `base_state` without mutating
    /// `base_state`, returning `[seq_len, hidden_dim]` outputs and the full per-step state
    /// trajectory for exact speculative rollback at any slot `a`.
    pub fn forward_staged_trajectory(
        &self,
        x: &[f32],
        seq_len: usize,
        base_state: &GatedDeltaNetState,
    ) -> CoreResult<(Vec<f32>, Vec<GatedDeltaNetState>)> {
        self.validate()?;
        base_state.validate(&self.config)?;
        let hidden_dim = self.config.hidden_dim;
        if x.len() != seq_len.saturating_mul(hidden_dim) {
            return Err(CoreError::InvalidLayout(
                "GatedDeltaNetLayer::forward_staged_trajectory input length mismatch",
            ));
        }

        let mut cur_state = base_state.clone();
        let mut out = Vec::with_capacity(seq_len * hidden_dim);
        let mut trajectory = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let row = &x[t * hidden_dim..(t + 1) * hidden_dim];
            let step_out = self.forward_step(row, &mut cur_state)?;
            out.extend_from_slice(&step_out);
            trajectory.push(cur_state.clone());
        }
        Ok((out, trajectory))
    }
}

/// Checkpoint summary attached to recurrent slot commits and segment recovery (D11B).
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentCheckpointRecord {
    pub consumed_pos: usize,
    pub accepted_len: usize,
    pub conv_pos: usize,
    pub state_norm_l2: f64,
    pub max_abs_state: f64,
}

impl RecurrentCheckpointRecord {
    #[must_use]
    pub fn from_delta_state(
        consumed_pos: usize,
        accepted_len: usize,
        state: &GatedDeltaNetState,
    ) -> Self {
        let mut sq = 0.0_f64;
        let mut max_abs = 0.0_f64;
        for &v in &state.recurrent_state {
            let fv = f64::from(v);
            sq += fv * fv;
            max_abs = max_abs.max(fv.abs());
        }
        Self {
            consumed_pos,
            accepted_len,
            conv_pos: state.conv_pos,
            state_norm_l2: sq.sqrt(),
            max_abs_state: max_abs,
        }
    }
}

/// Finite-step transient gain measurement for a single horizon `k` (D11A).
#[derive(Clone, Debug, PartialEq)]
pub struct FiniteStepGainPoint {
    pub steps: usize,
    pub operator_norm_2: f64,
    pub calibrated: bool,
}

/// Non-normal / finite-horizon dynamical stability diagnostic (D11A).
#[derive(Clone, Debug, PartialEq)]
pub struct RecurrentStabilityDiagnostic {
    pub dim: usize,
    pub max_row_l2_norm: f64,
    pub calibrated_max_steps: usize,
    pub horizon_gains: Vec<FiniteStepGainPoint>,
    pub max_observed_gain: f64,
    pub transient_amplification_detected: bool,
    pub any_unverified_horizon: bool,
}

fn matmul_sq_f64(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; d * d];
    for i in 0..d {
        for k in 0..d {
            let aik = a[i * d + k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..d {
                out[i * d + j] += aik * b[k * d + j];
            }
        }
    }
    out
}

fn mat_pow_f64(a: &[f64], d: usize, mut exp: usize) -> Vec<f64> {
    let mut res = vec![0.0_f64; d * d];
    for i in 0..d {
        res[i * d + i] = 1.0;
    }
    let mut base = a.to_vec();
    while exp > 0 {
        if (exp & 1) == 1 {
            res = matmul_sq_f64(&res, &base, d);
        }
        exp >>= 1;
        if exp > 0 {
            base = matmul_sq_f64(&base, &base, d);
        }
    }
    res
}

fn operator_norm_2_f64(m: &[f64], d: usize) -> f64 {
    if d == 0 {
        return 0.0;
    }
    let mut best_sigma = 0.0_f64;
    for start in 0..d {
        let mut v = vec![0.0_f64; d];
        v[start] = 1.0;
        for _ in 0..32 {
            let mut u = vec![0.0_f64; d];
            for i in 0..d {
                let mut acc = 0.0_f64;
                for j in 0..d {
                    acc += m[i * d + j] * v[j];
                }
                u[i] = acc;
            }
            let u_norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if u_norm <= 1e-30 {
                break;
            }
            best_sigma = best_sigma.max(u_norm);
            for x in &mut u {
                *x /= u_norm;
            }
            let mut vn = vec![0.0_f64; d];
            for j in 0..d {
                let mut acc = 0.0_f64;
                for i in 0..d {
                    acc += m[i * d + j] * u[i];
                }
                vn[j] = acc;
            }
            let v_norm = vn.iter().map(|x| x * x).sum::<f64>().sqrt();
            if v_norm <= 1e-30 {
                break;
            }
            for x in &mut vn {
                *x /= v_norm;
            }
            v = vn;
        }
    }
    best_sigma
}

/// Diagnoses finite-step operator-norm product gains `||A^k||_2` across `horizons` (e.g.
/// `[1, 2, 4, 8, 16]`), explicitly flagging transient amplification for non-normal matrices
/// and marking horizons above `calibrated_max_steps` as unverified (D11A).
pub fn diagnose_linear_step_gain(
    transition_matrix: &[f64],
    dim: usize,
    horizons: &[usize],
    calibrated_max_steps: usize,
) -> CoreResult<RecurrentStabilityDiagnostic> {
    if dim == 0 || transition_matrix.len() != dim.saturating_mul(dim) {
        return Err(CoreError::InvalidLayout(
            "transition_matrix must be square dim x dim with dim > 0",
        ));
    }
    if !transition_matrix.iter().all(|v| v.is_finite()) {
        return Err(CoreError::InvalidLayout(
            "transition_matrix contains non-finite entries",
        ));
    }
    let mut max_row_l2_norm = 0.0_f64;
    for r in 0..dim {
        let row_norm = transition_matrix[r * dim..(r + 1) * dim]
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        max_row_l2_norm = max_row_l2_norm.max(row_norm);
    }

    let mut horizon_gains = Vec::with_capacity(horizons.len());
    let mut max_observed_gain = 0.0_f64;
    let mut any_unverified_horizon = false;
    for &steps in horizons {
        let ak = mat_pow_f64(transition_matrix, dim, steps);
        let gain = operator_norm_2_f64(&ak, dim);
        let calibrated = steps <= calibrated_max_steps;
        if !calibrated {
            any_unverified_horizon = true;
        }
        max_observed_gain = max_observed_gain.max(gain);
        horizon_gains.push(FiniteStepGainPoint {
            steps,
            operator_norm_2: gain,
            calibrated,
        });
    }

    Ok(RecurrentStabilityDiagnostic {
        dim,
        max_row_l2_norm,
        calibrated_max_steps,
        horizon_gains,
        max_observed_gain,
        transient_amplification_detected: max_observed_gain > 1.0 + 1e-9,
        any_unverified_horizon,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn deterministic_weights(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(37).wrapping_add(seed.wrapping_mul(131))) % 997) as f32;
                ((x / 997.0) - 0.5) * 2.0 * scale
            })
            .collect()
    }

    fn build_test_layer(config: GatedDeltaNetConfig) -> GatedDeltaNetLayer {
        let h = config.hidden_dim;
        let conv_dim = config.conv_dim();
        let v_dim = config.v_dim();
        let n_vh = config.num_value_heads;
        GatedDeltaNetLayer {
            qkv_proj_weight: deterministic_weights(h * conv_dim, 1, 0.25),
            gate_proj_weight: deterministic_weights(h * v_dim, 2, 0.25),
            alpha_proj_weight: deterministic_weights(h * n_vh, 3, 0.3),
            beta_proj_weight: deterministic_weights(h * n_vh, 4, 0.3),
            conv_weight: deterministic_weights(conv_dim * config.conv_kernel_dim, 5, 0.4),
            conv_bias: deterministic_weights(conv_dim, 6, 0.1),
            out_proj_weight: deterministic_weights(v_dim * h, 7, 0.25),
            config,
        }
    }

    #[test]
    fn staged_trajectory_matches_sequential_steps_and_preserves_base_state() {
        let cfg = GatedDeltaNetConfig {
            hidden_dim: 8,
            num_key_heads: 2,
            num_value_heads: 4,
            key_head_dim: 4,
            value_head_dim: 4,
            conv_kernel_dim: 4,
        };
        let layer = build_test_layer(cfg.clone());
        let base_state = GatedDeltaNetState::zeros(&cfg).unwrap();
        let base_snapshot = base_state.clone();

        let seq_len = 6;
        let x = deterministic_weights(seq_len * cfg.hidden_dim, 11, 0.8);

        let (staged_out, trajectory) = layer
            .forward_staged_trajectory(&x, seq_len, &base_state)
            .unwrap();
        assert_eq!(base_state, base_snapshot);
        assert_eq!(trajectory.len(), seq_len);

        let mut seq_state = base_state.clone();
        let mut seq_out = Vec::with_capacity(staged_out.len());
        for t in 0..seq_len {
            let row = &x[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim];
            let step_y = layer.forward_step(row, &mut seq_state).unwrap();
            seq_out.extend_from_slice(&step_y);
            assert_eq!(trajectory[t], seq_state);
        }

        for (&a, &b) in staged_out.iter().zip(seq_out.iter()) {
            assert!((a - b).abs() <= 1e-6, "mismatch: {a} vs {b}");
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn speculative_rollback_to_slot_reproduces_exact_continuation() {
        let cfg = GatedDeltaNetConfig {
            hidden_dim: 6,
            num_key_heads: 2,
            num_value_heads: 2,
            key_head_dim: 4,
            value_head_dim: 3,
            conv_kernel_dim: 3,
        };
        let layer = build_test_layer(cfg.clone());
        let base_state = GatedDeltaNetState::zeros(&cfg).unwrap();

        let draft_len = 5;
        let accept_slot = 2; // accept tokens 0, 1, 2; reject 3, 4
        let draft_x = deterministic_weights(draft_len * cfg.hidden_dim, 21, 0.7);
        let (_, draft_traj) = layer
            .forward_staged_trajectory(&draft_x, draft_len, &base_state)
            .unwrap();

        // Rollback to accepted slot and continue with new verified tokens
        let cont_len = 3;
        let cont_x = deterministic_weights(cont_len * cfg.hidden_dim, 99, 0.7);
        let rollback_state = draft_traj[accept_slot].clone();
        let (rollback_out, rollback_traj) = layer
            .forward_staged_trajectory(&cont_x, cont_len, &rollback_state)
            .unwrap();

        // Reference: run accepted prefix 0..=accept_slot then continuation directly from base_state
        let mut ref_state = base_state;
        for t in 0..=accept_slot {
            let row = &draft_x[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim];
            let _ = layer.forward_step(row, &mut ref_state).unwrap();
        }
        let mut ref_out = Vec::new();
        for t in 0..cont_len {
            let row = &cont_x[t * cfg.hidden_dim..(t + 1) * cfg.hidden_dim];
            let step_y = layer.forward_step(row, &mut ref_state).unwrap();
            ref_out.extend_from_slice(&step_y);
        }

        assert_eq!(rollback_out.len(), ref_out.len());
        for (&a, &b) in rollback_out.iter().zip(ref_out.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(rollback_traj[cont_len - 1], ref_state);
    }

    #[test]
    fn d11_non_finite_step_aborts_atomically_and_non_normal_gain_is_detected() {
        let cfg = GatedDeltaNetConfig {
            hidden_dim: 4,
            num_key_heads: 1,
            num_value_heads: 2,
            key_head_dim: 2,
            value_head_dim: 2,
            conv_kernel_dim: 3,
        };
        let layer = build_test_layer(cfg.clone());
        let mut state = GatedDeltaNetState::zeros(&cfg).unwrap();
        let valid_x = vec![0.25_f32; cfg.hidden_dim];
        let _ = layer.forward_step(&valid_x, &mut state).unwrap();
        let committed_snapshot = state.clone();

        // Inject NaN input: forward_step must fail and leave state bit-for-bit intact
        let bad_x = vec![0.1, f32::NAN, 0.2, 0.3];
        assert!(layer.forward_step(&bad_x, &mut state).is_err());
        assert_eq!(state, committed_snapshot);

        // Non-normal matrix [[0.9, 5.0], [0.0, 0.9]] has eigenvalues 0.9 < 1,
        // yet transient finite-step gain amplifies > 1 across horizons [1, 2, 4, 8, 16].
        let a = [0.9_f64, 5.0, 0.0, 0.9];
        let diag = diagnose_linear_step_gain(&a, 2, &[1, 2, 4, 8, 16], 8).unwrap();
        assert!(diag.transient_amplification_detected);
        assert!(diag.max_observed_gain > 5.0);
        assert!(diag.any_unverified_horizon);
        assert!(!diag.horizon_gains.last().unwrap().calibrated);

        // Contractive orthogonal rotation has gain == 1.0 (no amplification)
        let rot = [0.6_f64, -0.8, 0.8, 0.6];
        let diag_rot = diagnose_linear_step_gain(&rot, 2, &[1, 2, 4, 8], 8).unwrap();
        assert!(!diag_rot.transient_amplification_detected);
        assert!(!diag_rot.any_unverified_horizon);

        // Checkpoint summary tracks exact conv_pos and norm
        let ckpt = RecurrentCheckpointRecord::from_delta_state(1, 1, &state);
        assert_eq!(ckpt.conv_pos, state.conv_pos);
        assert!(ckpt.state_norm_l2.is_finite());
    }
}
