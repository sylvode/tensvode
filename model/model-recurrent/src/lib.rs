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
        let mut cur = h_init.to_vec();
        let mut states_flat = Vec::with_capacity(seq_len * self.hidden_dim);
        let mut trajectory = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            for (d, cur_val) in cur.iter_mut().enumerate() {
                *cur_val = (f64::from(self.decay[d]) * f64::from(*cur_val)
                    + f64::from(u[t * self.hidden_dim + d])) as f32;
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

    /// Executes a single recurrent step, mutating `state` in place and returning `[hidden_dim]`.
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

        let conv_dim = self.config.conv_dim();
        let conv_k = self.config.conv_kernel_dim;
        let q_dim = self.config.q_dim();
        let k_dim = self.config.k_dim();
        let v_dim = self.config.v_dim();
        let n_kh = self.config.num_key_heads;
        let n_vh = self.config.num_value_heads;
        let dk = self.config.key_head_dim;
        let dv = self.config.value_head_dim;

        // 1. Input projections
        let raw_qkv = matvec_in_out(x_row, &self.qkv_proj_weight, hidden_dim, conv_dim);
        let gate_logits = matvec_in_out(x_row, &self.gate_proj_weight, hidden_dim, v_dim);
        let alpha_logits = matvec_in_out(x_row, &self.alpha_proj_weight, hidden_dim, n_vh);
        let beta_logits = matvec_in_out(x_row, &self.beta_proj_weight, hidden_dim, n_vh);

        // 2. Rolling causal depthwise conv1d + SiLU
        let write_start = state.conv_pos * conv_dim;
        state.conv_buffer[write_start..write_start + conv_dim].copy_from_slice(&raw_qkv);
        state.conv_pos = (state.conv_pos + 1) % conv_k;

        let mut conv_out = vec![0.0_f32; conv_dim];
        for (c, out_c) in conv_out.iter_mut().enumerate() {
            let mut acc = self.conv_bias[c];
            let w_base = c * conv_k;
            for k_idx in 0..conv_k {
                let ring_slot = (state.conv_pos + k_idx) % conv_k;
                let tap = state.conv_buffer[ring_slot * conv_dim + c];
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
                &mut state.recurrent_state[vh * head_mat_stride..(vh + 1) * head_mat_stride];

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

        // 5. Output projection back to hidden_dim
        let out = matvec_in_out(&gated_y, &self.out_proj_weight, v_dim, hidden_dim);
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
}
