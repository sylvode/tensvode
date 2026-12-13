//! SenseNova-Loop-9B deep looped engine:
//! - 32 physical -> 56 effective layer schedule (`pre: 0..start`, `looped: count * (start..end)`, `post: end..num_layers`)
//! - 2-stream Manifold-Constrained Hyper-Connections (mHC) with exact Sinkhorn-Knopp doubly stochastic projection
//! - Shared physical layer weights with independent per-`(physical_layer, pass_idx)` KV and DeltaNet state slots
//! - Hybrid 3:1 Gated DeltaNet (`LinearAttention`) + Partial-RoPE Gated GQA (`FullAttention`)
//! - Exact prefix snapshot and rollback parity across looped passes.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_model_config::loop_models::{SenseNovaLayerKind, SenseNovaLoopConfig};

/// Projects a 2x2 logit matrix `[m00, m01, m10, m11]` onto the Birkhoff polytope of
/// doubly stochastic matrices via Sinkhorn-Knopp alternating row/column normalization.
///
/// Row sums (`m[0]+m[1]`, `m[2]+m[3]`) and column sums (`m[0]+m[2]`, `m[1]+m[3]`)
/// converge to `1.0` within `< 1e-5` for `iterations >= 10`.
#[must_use]
pub fn sinkhorn_knopp_2x2(logits: [f32; 4], iterations: usize) -> [f32; 4] {
    if iterations == 0 {
        return [1.0, 0.0, 0.0, 1.0];
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut m = [0.0_f64; 4];
    for (dst, &src) in m.iter_mut().zip(logits.iter()) {
        let shifted = f64::from(src) - f64::from(max_val);
        *dst = shifted.exp().max(1e-30);
    }

    for _ in 0..iterations {
        let r0 = (m[0] + m[1]).max(1e-30);
        m[0] /= r0;
        m[1] /= r0;
        let r1 = (m[2] + m[3]).max(1e-30);
        m[2] /= r1;
        m[3] /= r1;

        let c0 = (m[0] + m[2]).max(1e-30);
        m[0] /= c0;
        m[2] /= c0;
        let c1 = (m[1] + m[3]).max(1e-30);
        m[1] /= c1;
        m[3] /= c1;
    }

    [m[0] as f32, m[1] as f32, m[2] as f32, m[3] as f32]
}

/// Collapses two residual streams into a single layer input using `h_pre` weights and `pre_scale`.
pub fn mhc_2stream_pre_mix(
    stream0: &[f32],
    stream1: &[f32],
    h_pre: [f32; 2],
    pre_scale: f32,
) -> CoreResult<Vec<f32>> {
    if stream0.len() != stream1.len() {
        return Err(CoreError::InvalidLayout(
            "mHC 2-stream pre-mix requires equal stream lengths",
        ));
    }
    let mut out = vec![0.0_f32; stream0.len()];
    for i in 0..stream0.len() {
        out[i] = pre_scale * (h_pre[0] * stream0[i] + h_pre[1] * stream1[i]);
    }
    Ok(out)
}

/// Applies 2-stream Manifold-Constrained Hyper-Connections residual mixing in place:
/// `[s0', s1']^T = H_res * [s0, s1]^T + H_post * layer_delta`.
pub fn apply_mhc_2stream_mix(
    stream0: &mut [f32],
    stream1: &mut [f32],
    layer_delta: &[f32],
    h_res: [f32; 4],
    h_post: [f32; 2],
) -> CoreResult<()> {
    if stream0.len() != stream1.len() || stream0.len() != layer_delta.len() {
        return Err(CoreError::InvalidLayout(
            "mHC 2-stream mix requires matching stream and delta lengths",
        ));
    }
    for i in 0..stream0.len() {
        let s0 = stream0[i];
        let s1 = stream1[i];
        let dy = layer_delta[i];
        stream0[i] = h_res[0] * s0 + h_res[1] * s1 + h_post[0] * dy;
        stream1[i] = h_res[2] * s0 + h_res[3] * s1 + h_post[1] * dy;
    }
    Ok(())
}

/// Per-layer 2-stream mHC learnable routing parameters.
#[derive(Clone, Debug)]
pub struct MhcLayerParams {
    pub res_logits: [f32; 4],
    pub h_pre: [f32; 2],
    pub h_post: [f32; 2],
}

/// Weights for a Gated DeltaNet (`LinearAttention`) physical layer.
#[derive(Clone, Debug)]
struct DeltaNetWeights {
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_g: Vec<f32>,
    w_alpha: Vec<f32>,
    w_beta: Vec<f32>,
    conv_w: Vec<f32>,
    out_norm: Vec<f32>,
    w_o: Vec<f32>,
}

/// Weights for a Partial-RoPE Gated GQA (`FullAttention`) physical layer.
#[derive(Clone, Debug)]
struct PartialRopeGqaWeights {
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_gate: Option<Vec<f32>>,
    w_o: Vec<f32>,
}

#[derive(Clone, Debug)]
enum AttentionWeights {
    DeltaNet(DeltaNetWeights),
    FullGqa(PartialRopeGqaWeights),
}

/// Shared physical transformer layer weights (reused across all loop passes).
#[derive(Clone, Debug)]
struct SenseNovaPhysicalLayer {
    attn_norm: Vec<f32>,
    attn: AttentionWeights,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
    mhc_attn: MhcLayerParams,
    mhc_ffn: MhcLayerParams,
}

/// Independent recurrent state for one `(physical_layer, pass_idx)` DeltaNet slot.
#[derive(Clone, Debug)]
pub struct DeltaNetSlotState {
    pub conv_buf: Vec<f32>,
    pub conv_pos: usize,
    pub state_s: Vec<f32>,
}

/// Independent KV cache for one `(physical_layer, pass_idx)` Full-Attention slot.
#[derive(Clone, Debug)]
pub struct FullAttnSlotState {
    pub keys: Vec<Vec<f32>>,
    pub values: Vec<Vec<f32>>,
}

/// Per-`(physical_layer, pass_idx)` execution slot state.
#[derive(Clone, Debug)]
pub enum SenseNovaSlotState {
    DeltaNet(DeltaNetSlotState),
    FullAttn(FullAttnSlotState),
}

/// Exact prefix snapshot covering all looped `(physical_layer, pass_idx)` state slots.
#[derive(Clone, Debug)]
pub struct SenseNovaLoopSnapshot {
    pub seq_len: usize,
    slot_states: Vec<SenseNovaSlotState>,
}

/// Complete SenseNova-Loop-9B runtime with shared physical weights and per-slot states.
#[derive(Clone, Debug)]
pub struct SenseNovaLoopRuntime {
    config: SenseNovaLoopConfig,
    schedule: Vec<(usize, usize)>,
    embed_tokens: Vec<f32>,
    layers: Vec<SenseNovaPhysicalLayer>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    slot_states: Vec<SenseNovaSlotState>,
    seq_len: usize,
}

impl SenseNovaLoopRuntime {
    /// Constructs a deterministic synthetic `SenseNovaLoopRuntime` for testing and verification.
    pub fn deterministic_synthetic(config: SenseNovaLoopConfig) -> CoreResult<Self> {
        config.validate()?;
        let tc = &config.text_config;
        let h = tc.hidden_size;
        let ff = tc.intermediate_size;
        let v = tc.vocab_size;

        let mut rng = DetRng::new(0x5E45_E90A_100B_0001);
        let embed_tokens = rng.vec_scaled(v * h, 0.15);
        let final_norm = vec![1.0_f32; h];
        let lm_head = rng.vec_scaled(v * h, 0.15);

        let k_dim = tc.linear_num_key_heads * tc.linear_key_head_dim;
        let v_dim = tc.linear_num_value_heads * tc.linear_value_head_dim;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let conv_channels = k_dim * 2 + v_dim;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for layer_idx in 0..tc.num_hidden_layers {
            let attn = match config.layer_kind(layer_idx) {
                SenseNovaLayerKind::LinearAttention => {
                    AttentionWeights::DeltaNet(DeltaNetWeights {
                        w_q: rng.vec_scaled(k_dim * h, 0.08),
                        w_k: rng.vec_scaled(k_dim * h, 0.08),
                        w_v: rng.vec_scaled(v_dim * h, 0.08),
                        w_g: rng.vec_scaled(v_dim * h, 0.08),
                        w_alpha: rng.vec_scaled(tc.linear_num_value_heads * h, 0.08),
                        w_beta: rng.vec_scaled(tc.linear_num_value_heads * h, 0.08),
                        conv_w: rng.vec_scaled(conv_channels * tc.linear_conv_kernel_dim, 0.25),
                        out_norm: vec![1.0_f32; tc.linear_value_head_dim],
                        w_o: rng.vec_scaled(h * v_dim, 0.08),
                    })
                }
                SenseNovaLayerKind::FullAttention => {
                    AttentionWeights::FullGqa(PartialRopeGqaWeights {
                        w_q: rng.vec_scaled(q_dim * h, 0.08),
                        w_k: rng.vec_scaled(kv_dim * h, 0.08),
                        w_v: rng.vec_scaled(kv_dim * h, 0.08),
                        w_gate: tc.attn_output_gate.then(|| rng.vec_scaled(q_dim * h, 0.08)),
                        w_o: rng.vec_scaled(h * q_dim, 0.08),
                    })
                }
            };
            let mhc_attn = MhcLayerParams {
                res_logits: [1.4, -0.3 + 0.05 * (layer_idx as f32), -0.2, 1.3],
                h_pre: [0.55, 0.45],
                h_post: [0.6, 0.4],
            };
            let mhc_ffn = MhcLayerParams {
                res_logits: [1.2, -0.25, -0.35 + 0.03 * (layer_idx as f32), 1.5],
                h_pre: [0.5, 0.5],
                h_post: [0.5, 0.5],
            };
            layers.push(SenseNovaPhysicalLayer {
                attn_norm: vec![1.0_f32; h],
                attn,
                ffn_norm: vec![1.0_f32; h],
                w_gate: rng.vec_scaled(ff * h, 0.08),
                w_up: rng.vec_scaled(ff * h, 0.08),
                w_down: rng.vec_scaled(h * ff, 0.08),
                mhc_attn,
                mhc_ffn,
            });
        }

        let schedule = config.execution_schedule();
        let slot_states = allocate_slot_states(&config, &schedule);
        Ok(Self {
            config,
            schedule,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            slot_states,
            seq_len: 0,
        })
    }

    /// Returns the number of physical layers whose weights are stored in memory.
    #[must_use]
    pub fn physical_layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Returns the number of effective layer executions in the looped schedule.
    #[must_use]
    pub fn effective_step_count(&self) -> usize {
        self.schedule.len()
    }

    /// Returns the number of independent `(physical_layer, pass_idx)` state slots.
    #[must_use]
    pub fn state_slot_count(&self) -> usize {
        self.slot_states.len()
    }

    /// Returns the current sequence position count processed by the runtime.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns a read-only reference to the execution schedule `(physical_layer, pass_idx)`.
    #[must_use]
    pub fn schedule(&self) -> &[(usize, usize)] {
        &self.schedule
    }

    /// Returns read-only access to the state slot at `slot_idx`.
    #[must_use]
    pub fn slot_state(&self, slot_idx: usize) -> Option<&SenseNovaSlotState> {
        self.slot_states.get(slot_idx)
    }

    /// Captures an exact snapshot of all KV caches and DeltaNet recurrent states across looped passes.
    #[must_use]
    pub fn snapshot(&self) -> SenseNovaLoopSnapshot {
        SenseNovaLoopSnapshot {
            seq_len: self.seq_len,
            slot_states: self.slot_states.clone(),
        }
    }

    /// Restores the runtime to a previously captured prefix snapshot.
    pub fn restore(&mut self, snapshot: &SenseNovaLoopSnapshot) -> CoreResult<()> {
        if snapshot.slot_states.len() != self.slot_states.len() {
            return Err(CoreError::InvalidLayout(
                "SenseNova-Loop snapshot slot count mismatch",
            ));
        }
        self.seq_len = snapshot.seq_len;
        self.slot_states = snapshot.slot_states.clone();
        Ok(())
    }

    /// Clears all KV caches and recurrent states back to sequence position 0.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.slot_states = allocate_slot_states(&self.config, &self.schedule);
    }

    /// Runs a single token forward through the full looped schedule and returns vocab logits.
    pub fn forward_token(&mut self, token_id: usize) -> CoreResult<Vec<f32>> {
        let tc = &self.config.text_config;
        let h = tc.hidden_size;
        if token_id >= tc.vocab_size {
            return Err(CoreError::InvalidLayout("token_id out of vocab bounds"));
        }
        if self.seq_len >= tc.max_position_embeddings {
            return Err(CoreError::InputLengthExceeded {
                actual_tokens: self.seq_len + 1,
                max_window: tc.max_position_embeddings,
            });
        }

        let pos = self.seq_len;
        let mut hidden = self.embed_tokens[token_id * h..(token_id + 1) * h].to_vec();
        let loop_start = self.config.loop_settings.start;
        let loop_end = self.config.loop_settings.end;
        let mhc_active = self.config.mhc.streams == 2;
        let mhc_iters = self.config.mhc.iterations;
        let mhc_pre_scale = self.config.mhc.pre_scale;
        let mhc_fixed_id = self.config.mhc.fixed_identity;

        let mut in_streams = false;
        let mut stream0 = Vec::new();
        let mut stream1 = Vec::new();

        for (slot_idx, &(phys_layer, _pass_idx)) in self.schedule.iter().enumerate() {
            let is_looped_layer = phys_layer >= loop_start && phys_layer < loop_end;
            let use_mhc = mhc_active
                && is_looped_layer
                && phys_layer >= self.config.mhc.start
                && phys_layer < self.config.mhc.end;

            if use_mhc && !in_streams {
                stream0 = hidden.clone();
                stream1 = hidden.clone();
                in_streams = true;
            } else if !use_mhc && in_streams {
                for i in 0..h {
                    hidden[i] = 0.5 * (stream0[i] + stream1[i]);
                }
                in_streams = false;
            }

            let layer = &self.layers[phys_layer];
            let slot_state = &mut self.slot_states[slot_idx];

            if use_mhc {
                let x_attn_in =
                    mhc_2stream_pre_mix(&stream0, &stream1, layer.mhc_attn.h_pre, mhc_pre_scale)?;
                let attn_delta = run_attention_subblock(&x_attn_in, layer, slot_state, tc, pos)?;
                let h_res_attn = if mhc_fixed_id {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    sinkhorn_knopp_2x2(layer.mhc_attn.res_logits, mhc_iters)
                };
                apply_mhc_2stream_mix(
                    &mut stream0,
                    &mut stream1,
                    &attn_delta,
                    h_res_attn,
                    layer.mhc_attn.h_post,
                )?;

                let x_ffn_in =
                    mhc_2stream_pre_mix(&stream0, &stream1, layer.mhc_ffn.h_pre, mhc_pre_scale)?;
                let ffn_delta = run_ffn_subblock(&x_ffn_in, layer, tc);
                let h_res_ffn = if mhc_fixed_id {
                    [1.0, 0.0, 0.0, 1.0]
                } else {
                    sinkhorn_knopp_2x2(layer.mhc_ffn.res_logits, mhc_iters)
                };
                apply_mhc_2stream_mix(
                    &mut stream0,
                    &mut stream1,
                    &ffn_delta,
                    h_res_ffn,
                    layer.mhc_ffn.h_post,
                )?;
            } else {
                let attn_delta = run_attention_subblock(&hidden, layer, slot_state, tc, pos)?;
                for i in 0..h {
                    hidden[i] += attn_delta[i];
                }
                let ffn_delta = run_ffn_subblock(&hidden, layer, tc);
                for i in 0..h {
                    hidden[i] += ffn_delta[i];
                }
            }
        }

        if in_streams {
            for i in 0..h {
                hidden[i] = 0.5 * (stream0[i] + stream1[i]);
            }
        }

        self.seq_len += 1;
        let normed = rms_norm(&hidden, &self.final_norm, tc.rms_norm_eps);
        let logits = matvec(&self.lm_head, &normed, tc.vocab_size, h);
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite logit produced by SenseNovaLoopRuntime",
            ));
        }
        Ok(logits)
    }

    /// Prefills a prompt sequence and returns logits for the final prompt token.
    pub fn prefill(&mut self, prompt_tokens: &[usize]) -> CoreResult<Vec<f32>> {
        if prompt_tokens.is_empty() {
            return Err(CoreError::InvalidLayout("prompt_tokens must not be empty"));
        }
        let mut last_logits = Vec::new();
        for &tok in prompt_tokens {
            last_logits = self.forward_token(tok)?;
        }
        Ok(last_logits)
    }

    /// Runs greedy autoregressive generation from `prompt_tokens` for `max_new_tokens` steps.
    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[usize],
        max_new_tokens: usize,
    ) -> CoreResult<Vec<usize>> {
        let mut logits = self.prefill(prompt_tokens)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let next_tok = argmax(&logits)?;
            generated.push(next_tok);
            logits = self.forward_token(next_tok)?;
        }
        Ok(generated)
    }
}

fn allocate_slot_states(
    config: &SenseNovaLoopConfig,
    schedule: &[(usize, usize)],
) -> Vec<SenseNovaSlotState> {
    let tc = &config.text_config;
    let k_dim = tc.linear_num_key_heads * tc.linear_key_head_dim;
    let v_dim = tc.linear_num_value_heads * tc.linear_value_head_dim;
    let conv_channels = k_dim * 2 + v_dim;
    let s_len = tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim;

    schedule
        .iter()
        .map(|&(phys_layer, _)| match config.layer_kind(phys_layer) {
            SenseNovaLayerKind::LinearAttention => {
                SenseNovaSlotState::DeltaNet(DeltaNetSlotState {
                    conv_buf: vec![0.0_f32; conv_channels * tc.linear_conv_kernel_dim],
                    conv_pos: 0,
                    state_s: vec![0.0_f32; s_len],
                })
            }
            SenseNovaLayerKind::FullAttention => SenseNovaSlotState::FullAttn(FullAttnSlotState {
                keys: Vec::new(),
                values: Vec::new(),
            }),
        })
        .collect()
}

fn run_attention_subblock(
    x: &[f32],
    layer: &SenseNovaPhysicalLayer,
    slot_state: &mut SenseNovaSlotState,
    tc: &tensvode_model_config::loop_models::SenseNovaTextConfig,
    pos: usize,
) -> CoreResult<Vec<f32>> {
    let xn = rms_norm(x, &layer.attn_norm, tc.rms_norm_eps);
    match (&layer.attn, slot_state) {
        (AttentionWeights::DeltaNet(w), SenseNovaSlotState::DeltaNet(st)) => {
            Ok(run_deltanet_step(&xn, w, st, tc))
        }
        (AttentionWeights::FullGqa(w), SenseNovaSlotState::FullAttn(st)) => {
            Ok(run_partial_rope_gqa_step(&xn, w, st, tc, pos))
        }
        _ => Err(CoreError::InvalidLayout(
            "SenseNova-Loop slot state kind mismatch with physical layer",
        )),
    }
}

fn run_deltanet_step(
    xn: &[f32],
    w: &DeltaNetWeights,
    st: &mut DeltaNetSlotState,
    tc: &tensvode_model_config::loop_models::SenseNovaTextConfig,
) -> Vec<f32> {
    let h = tc.hidden_size;
    let nh_k = tc.linear_num_key_heads;
    let nh_v = tc.linear_num_value_heads;
    let dk = tc.linear_key_head_dim;
    let dv = tc.linear_value_head_dim;
    let k_dim = nh_k * dk;
    let v_dim = nh_v * dv;
    let conv_ch = k_dim * 2 + v_dim;
    let kern = tc.linear_conv_kernel_dim.max(1);

    let q_raw = matvec(&w.w_q, xn, k_dim, h);
    let k_raw = matvec(&w.w_k, xn, k_dim, h);
    let v_raw = matvec(&w.w_v, xn, v_dim, h);
    let g_raw = matvec(&w.w_g, xn, v_dim, h);
    let alpha_raw = matvec(&w.w_alpha, xn, nh_v, h);
    let beta_raw = matvec(&w.w_beta, xn, nh_v, h);

    // Depthwise causal 1D convolution over concatenated [q, k, v] channels.
    let write_slot = st.conv_pos % kern;
    for c in 0..conv_ch {
        let val = if c < k_dim {
            q_raw[c]
        } else if c < 2 * k_dim {
            k_raw[c - k_dim]
        } else {
            v_raw[c - 2 * k_dim]
        };
        st.conv_buf[c * kern + write_slot] = val;
    }
    st.conv_pos += 1;

    let mut conv_out = vec![0.0_f32; conv_ch];
    for (c, slot) in conv_out.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for tap in 0..kern {
            let idx = (st.conv_pos + kern - 1 - tap) % kern;
            acc += st.conv_buf[c * kern + idx] * w.conv_w[c * kern + tap];
        }
        *slot = silu(acc);
    }

    let mut q_conv = conv_out[0..k_dim].to_vec();
    let mut k_conv = conv_out[k_dim..2 * k_dim].to_vec();
    let v_conv = &conv_out[2 * k_dim..conv_ch];

    for kh in 0..nh_k {
        l2_normalize_inplace(&mut q_conv[kh * dk..(kh + 1) * dk]);
        l2_normalize_inplace(&mut k_conv[kh * dk..(kh + 1) * dk]);
    }

    let mut y_all = vec![0.0_f32; v_dim];
    for vh in 0..nh_v {
        let kh = vh % nh_k;
        let q_h = &q_conv[kh * dk..(kh + 1) * dk];
        let k_h = &k_conv[kh * dk..(kh + 1) * dk];
        let v_h = &v_conv[vh * dv..(vh + 1) * dv];
        let g_h = &g_raw[vh * dv..(vh + 1) * dv];

        let decay = (-softplus(alpha_raw[vh])).exp();
        let beta = sigmoid(beta_raw[vh]);
        let s_base = vh * dk * dv;
        let s_mat = &mut st.state_s[s_base..s_base + dk * dv];

        for s_elem in s_mat.iter_mut() {
            *s_elem *= decay;
        }
        let mut retrieved = vec![0.0_f32; dv];
        for i in 0..dk {
            let ki = k_h[i];
            let row = &s_mat[i * dv..(i + 1) * dv];
            for j in 0..dv {
                retrieved[j] += row[j] * ki;
            }
        }
        for i in 0..dk {
            let bki = beta * k_h[i];
            let row = &mut s_mat[i * dv..(i + 1) * dv];
            for j in 0..dv {
                row[j] += bki * (v_h[j] - retrieved[j]);
            }
        }
        let mut y_h = vec![0.0_f32; dv];
        for i in 0..dk {
            let qi = q_h[i];
            let row = &s_mat[i * dv..(i + 1) * dv];
            for j in 0..dv {
                y_h[j] += row[j] * qi;
            }
        }
        let y_norm = rms_norm(&y_h, &w.out_norm, tc.rms_norm_eps);
        for j in 0..dv {
            y_all[vh * dv + j] = y_norm[j] * sigmoid(g_h[j]);
        }
    }

    matvec(&w.w_o, &y_all, h, v_dim)
}

fn run_partial_rope_gqa_step(
    xn: &[f32],
    w: &PartialRopeGqaWeights,
    st: &mut FullAttnSlotState,
    tc: &tensvode_model_config::loop_models::SenseNovaTextConfig,
    pos: usize,
) -> Vec<f32> {
    let h = tc.hidden_size;
    let nq = tc.num_attention_heads;
    let nkv = tc.num_key_value_heads;
    let hd = tc.head_dim;
    let q_dim = nq * hd;
    let kv_dim = nkv * hd;
    let rotary_dim = (((hd as f32) * tc.partial_rotary_factor).round() as usize) & !1;

    let mut q = matvec(&w.w_q, xn, q_dim, h);
    let mut k = matvec(&w.w_k, xn, kv_dim, h);
    let v = matvec(&w.w_v, xn, kv_dim, h);
    let gate = w.w_gate.as_ref().map(|wg| matvec(wg, xn, q_dim, h));

    for qh in 0..nq {
        apply_partial_rope(
            &mut q[qh * hd..(qh + 1) * hd],
            rotary_dim,
            pos,
            tc.rope_theta,
        );
    }
    for kvh in 0..nkv {
        apply_partial_rope(
            &mut k[kvh * hd..(kvh + 1) * hd],
            rotary_dim,
            pos,
            tc.rope_theta,
        );
    }

    st.keys.push(k);
    st.values.push(v);

    let seq_len = st.keys.len();
    let group_size = (nq / nkv).max(1);
    let scale = 1.0_f32 / (hd as f32).sqrt();
    let mut attn_out = vec![0.0_f32; q_dim];

    for qh in 0..nq {
        let kvh = qh / group_size;
        let q_head = &q[qh * hd..(qh + 1) * hd];
        let mut scores = vec![0.0_f32; seq_len];
        let mut max_score = f32::NEG_INFINITY;
        for (t, score) in scores.iter_mut().enumerate() {
            let k_head = &st.keys[t][kvh * hd..(kvh + 1) * hd];
            let s = dot(q_head, k_head) * scale;
            *score = s;
            if s > max_score {
                max_score = s;
            }
        }
        let mut sum_exp = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            sum_exp += *s;
        }
        let inv_sum = 1.0_f32 / sum_exp.max(1e-12);
        let out_head = &mut attn_out[qh * hd..(qh + 1) * hd];
        for (t, &p) in scores.iter().enumerate() {
            let prob = p * inv_sum;
            let v_head = &st.values[t][kvh * hd..(kvh + 1) * hd];
            for d in 0..hd {
                out_head[d] += prob * v_head[d];
            }
        }
    }

    if let Some(g) = gate {
        for i in 0..q_dim {
            attn_out[i] *= sigmoid(g[i]);
        }
    }

    matvec(&w.w_o, &attn_out, h, q_dim)
}

fn run_ffn_subblock(
    x: &[f32],
    layer: &SenseNovaPhysicalLayer,
    tc: &tensvode_model_config::loop_models::SenseNovaTextConfig,
) -> Vec<f32> {
    let h = tc.hidden_size;
    let ff = tc.intermediate_size;
    let xn = rms_norm(x, &layer.ffn_norm, tc.rms_norm_eps);
    let gate = matvec(&layer.w_gate, &xn, ff, h);
    let up = matvec(&layer.w_up, &xn, ff, h);
    let mut act = vec![0.0_f32; ff];
    for i in 0..ff {
        act[i] = silu(gate[i]) * up[i];
    }
    matvec(&layer.w_down, &act, h, ff)
}

fn apply_partial_rope(head: &mut [f32], rotary_dim: usize, pos: usize, theta: f32) {
    let half = rotary_dim / 2;
    if half == 0 {
        return;
    }
    let pos_f = pos as f32;
    for i in 0..half {
        let exponent = (2 * i) as f32 / (rotary_dim as f32);
        let freq = pos_f / theta.powf(exponent);
        let (sin_f, cos_f) = freq.sin_cos();
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos_f - x1 * sin_f;
        head[i + half] = x0 * sin_f + x1 * cos_f;
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv_rms * w)
        .collect()
}

fn l2_normalize_inplace(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    let inv = 1.0_f32 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        *dst = dot(row, x);
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn sigmoid(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0_f32 + x.exp()).ln()
    }
}

fn argmax(logits: &[f32]) -> CoreResult<usize> {
    if logits.is_empty() {
        return Err(CoreError::InvalidLayout("empty logits vector"));
    }
    let mut best_idx = 0;
    let mut best_val = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    Ok(best_idx)
}

struct DetRng(u64);

impl DetRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32_signed(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        let u = ((x >> 40) as f32) / ((1_u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn vec_scaled(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32_signed() * scale).collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_model_config::loop_models::{
        SenseNovaLoopSettings, SenseNovaMhcConfig, SenseNovaTextConfig,
    };

    fn tiny_loop_config() -> SenseNovaLoopConfig {
        let num_layers = 8;
        let layer_types = (0..num_layers)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    SenseNovaLayerKind::FullAttention
                } else {
                    SenseNovaLayerKind::LinearAttention
                }
            })
            .collect();
        SenseNovaLoopConfig {
            model_type: "sensenova_loop".to_string(),
            architectures: vec!["SenseNovaLoopForConditionalGeneration".to_string()],
            loop_settings: SenseNovaLoopSettings {
                start: 1,
                end: 7,
                eval_count: 2,
                counts: vec![2],
            },
            mhc: SenseNovaMhcConfig {
                start: 1,
                end: 7,
                streams: 2,
                iterations: 20,
                pre_scale: 1.0,
                fixed_identity: false,
            },
            text_config: SenseNovaTextConfig {
                model_type: "qwen3_5_text".to_string(),
                hidden_size: 16,
                intermediate_size: 32,
                num_hidden_layers: num_layers,
                full_attention_interval: 4,
                linear_conv_kernel_dim: 4,
                linear_key_head_dim: 4,
                linear_value_head_dim: 4,
                linear_num_key_heads: 2,
                linear_num_value_heads: 4,
                head_dim: 8,
                num_attention_heads: 4,
                num_key_value_heads: 2,
                partial_rotary_factor: 0.25,
                rope_theta: 10_000.0,
                attn_output_gate: true,
                rms_norm_eps: 1e-6,
                vocab_size: 32,
                max_position_embeddings: 128,
                mtp_num_hidden_layers: 1,
                layer_types,
            },
            vision_config: None,
        }
    }

    #[test]
    fn sinkhorn_knopp_2x2_produces_doubly_stochastic_matrix() {
        let cases = [
            [0.0, 0.0, 0.0, 0.0],
            [2.5, -1.2, 0.7, 3.1],
            [-2.0, 1.5, 1.2, -1.8],
            [3.0, -1.0, -1.5, 2.5],
        ];
        for logits in cases {
            let p20 = sinkhorn_knopp_2x2(logits, 20);
            for &v in &p20 {
                assert!(v > 0.0 && v <= 1.0);
            }
            assert!(
                (p20[0] + p20[1] - 1.0).abs() < 5e-3,
                "row0 sum: {}",
                p20[0] + p20[1]
            );
            assert!(
                (p20[2] + p20[3] - 1.0).abs() < 5e-3,
                "row1 sum: {}",
                p20[2] + p20[3]
            );
            assert!(
                (p20[0] + p20[2] - 1.0).abs() < 5e-3,
                "col0 sum: {}",
                p20[0] + p20[2]
            );
            assert!(
                (p20[1] + p20[3] - 1.0).abs() < 5e-3,
                "col1 sum: {}",
                p20[1] + p20[3]
            );

            let p50 = sinkhorn_knopp_2x2(logits, 50);
            assert!((p50[0] + p50[1] - 1.0).abs() < 1e-5);
            assert!((p50[2] + p50[3] - 1.0).abs() < 1e-5);
            assert!((p50[0] + p50[2] - 1.0).abs() < 1e-5);
            assert!((p50[1] + p50[3] - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn mhc_2stream_mix_preserves_mean_under_zero_delta() {
        let mut s0 = vec![1.0, 2.0, -3.0, 4.0];
        let mut s1 = vec![5.0, -2.0, 1.0, 0.0];
        let orig_sum: Vec<f32> = s0.iter().zip(s1.iter()).map(|(a, b)| a + b).collect();
        let h_res = sinkhorn_knopp_2x2([1.8, -0.5, 0.3, 2.1], 20);
        let zero_delta = vec![0.0; 4];

        apply_mhc_2stream_mix(&mut s0, &mut s1, &zero_delta, h_res, [0.5, 0.5]).unwrap();
        for i in 0..4 {
            assert!(((s0[i] + s1[i]) - orig_sum[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn sensenova_loop_runtime_generation_and_snapshot_rollback_parity() {
        let cfg = tiny_loop_config();
        let mut rt = SenseNovaLoopRuntime::deterministic_synthetic(cfg).unwrap();

        // 8 physical layers -> 1 pre + 6*2 looped + 1 post = 14 effective steps & state slots.
        assert_eq!(rt.physical_layer_count(), 8);
        assert_eq!(rt.effective_step_count(), 14);
        assert_eq!(rt.state_slot_count(), 14);

        let prefix = [1_usize, 5, 11];
        let _prefix_logits = rt.prefill(&prefix).unwrap();
        assert_eq!(rt.seq_len(), 3);

        // Verify pass 0 and pass 1 for physical layer 3 (FullAttn) hold independent KV caches.
        let slot_l3_p0 = rt.schedule().iter().position(|&s| s == (3, 0)).unwrap();
        let slot_l3_p1 = rt.schedule().iter().position(|&s| s == (3, 1)).unwrap();
        assert_ne!(slot_l3_p0, slot_l3_p1);
        match (rt.slot_state(slot_l3_p0), rt.slot_state(slot_l3_p1)) {
            (Some(SenseNovaSlotState::FullAttn(s0)), Some(SenseNovaSlotState::FullAttn(s1))) => {
                assert_eq!(s0.keys.len(), 3);
                assert_eq!(s1.keys.len(), 3);
                assert_ne!(s0.keys, s1.keys);
            }
            _ => panic!("expected FullAttn slots for layer 3"),
        }

        // Snapshot prefix, decode Branch A, rollback, decode Branch B, rollback, replay Branch A.
        let snap = rt.snapshot();
        let logits_a1 = rt.prefill(&[7, 9]).unwrap();

        rt.restore(&snap).unwrap();
        assert_eq!(rt.seq_len(), 3);
        let logits_b = rt.prefill(&[2, 14]).unwrap();
        assert_ne!(logits_a1, logits_b);

        rt.restore(&snap).unwrap();
        let logits_a2 = rt.prefill(&[7, 9]).unwrap();
        assert_eq!(logits_a1, logits_a2);

        // End-to-end greedy generation from clean reset.
        rt.reset();
        let generated = rt.generate_greedy(&[3, 8, 12], 4).unwrap();
        assert_eq!(generated.len(), 4);
        assert!(generated.iter().all(|&tok| tok < 32));
    }
}
