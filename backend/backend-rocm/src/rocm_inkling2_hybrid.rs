//! Hybrid projection methods (`DeviceExecutionMode::Hybrid` / `Resident` / `Streamed`) on
//! [`RocmInkling2CausalResident`]: `project_attn_inputs` returning `(q, k, v, sink, rel, gate)` in
//! exact order, `project_wo`, `project_router`, `run_moe_v5_situ`, `run_moe_2bit_situ`,
//! `run_loop_controller`, and `project_lm_head`.

use tensvode_core_error::{CoreError, CoreResult};

#[cfg(unix)]
use crate::rocm_inkling2_resident::RocmInkling2CausalResident;

#[cfg(unix)]
impl RocmInkling2CausalResident {
    /// Runs Q, K, V, Sink, optional Rel, and optional Gate projections for `layer_idx`,
    /// returning `(q, k, v, sink, rel, gate)` in that exact order.
    #[allow(clippy::type_complexity)]
    pub fn project_attn_inputs(
        &mut self,
        layer_idx: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
    ) -> CoreResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Option<Vec<f32>>,
        Option<Vec<f32>>,
    )> {
        let h = self.spec.hidden_size;
        if q_in.len() != h || k_in.len() != h || v_in.len() != h {
            return Err(CoreError::InvalidLayout(
                "project_attn_inputs q_in/k_in/v_in length != hidden_size",
            ));
        }
        let (base, offs) = self.acquire_layer_base_ptr(layer_idx)?;
        self.d_q_norm.copy_f32_from_host(q_in)?;
        self.d_k_norm.copy_f32_from_host(k_in)?;
        self.d_v_norm.copy_f32_from_host(v_in)?;

        let q_dim = self.spec.q_dim();
        let kv_dim = self.spec.kv_dim();
        let n_head = self.spec.num_attention_heads;
        let d_rel = self.spec.relative_length.max(1);

        self.enqueue_gemv_bf16(
            base + offs.wq as u64,
            self.d_q_norm.device_ptr_u64(),
            self.d_q.device_ptr_u64(),
            q_dim,
            h,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.wk as u64,
            self.d_k_norm.device_ptr_u64(),
            self.d_k.device_ptr_u64(),
            kv_dim,
            h,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.wv as u64,
            self.d_v_norm.device_ptr_u64(),
            self.d_v.device_ptr_u64(),
            kv_dim,
            h,
        )?;
        self.enqueue_gemv_bf16(
            base + offs.sink as u64,
            self.d_q_norm.device_ptr_u64(),
            self.d_sink.device_ptr_u64(),
            n_head,
            h,
        )?;
        if let Some(rel_off) = offs.rel_proj {
            self.enqueue_gemv_bf16(
                base + rel_off as u64,
                self.d_q_norm.device_ptr_u64(),
                self.d_rel.device_ptr_u64(),
                n_head * d_rel,
                h,
            )?;
        }
        if let Some(gate_off) = offs.gate {
            self.enqueue_gemv_bf16(
                base + gate_off as u64,
                self.d_q_norm.device_ptr_u64(),
                self.d_gate.device_ptr_u64(),
                q_dim,
                h,
            )?;
        }
        self.sync_compute_with_event("ink2.project_attn_inputs")?;

        let q = self.d_q.read_f32_vec(q_dim)?;
        let k = self.d_k.read_f32_vec(kv_dim)?;
        let v = self.d_v.read_f32_vec(kv_dim)?;
        let sink = self.d_sink.read_f32_vec(n_head)?;
        let rel = match offs.rel_proj {
            Some(_) => Some(self.d_rel.read_f32_vec(n_head * d_rel)?),
            None => None,
        };
        let gate = match offs.gate {
            Some(_) => Some(self.d_gate.read_f32_vec(q_dim)?),
            None => None,
        };
        Ok((q, k, v, sink, rel, gate))
    }

    pub fn project_wo(&mut self, layer_idx: usize, attn_out: &[f32]) -> CoreResult<Vec<f32>> {
        let q_dim = self.spec.q_dim();
        let h = self.spec.hidden_size;
        if attn_out.len() != q_dim {
            return Err(CoreError::InvalidLayout("project_wo attn_out len != q_dim"));
        }
        let (base, offs) = self.acquire_layer_base_ptr(layer_idx)?;
        self.d_attn_out.copy_f32_from_host(attn_out)?;
        self.enqueue_gemv_bf16(
            base + offs.wo as u64,
            self.d_attn_out.device_ptr_u64(),
            self.d_wo_out.device_ptr_u64(),
            h,
            q_dim,
        )?;
        self.sync_compute_with_event("ink2.project_wo")?;
        self.d_wo_out.read_f32_vec(h)
    }

    pub fn project_router(&mut self, layer_idx: usize, ffn_normed: &[f32]) -> CoreResult<Vec<f32>> {
        let h = self.spec.hidden_size;
        let n_exp = self.spec.n_routed_experts;
        if ffn_normed.len() != h {
            return Err(CoreError::InvalidLayout(
                "project_router ffn_normed len != hidden_size",
            ));
        }
        let (base, offs) = self.acquire_layer_base_ptr(layer_idx)?;
        self.d_ffn_norm.copy_f32_from_host(ffn_normed)?;
        self.enqueue_gemv_bf16(
            base + offs.router_w as u64,
            self.d_ffn_norm.device_ptr_u64(),
            self.d_router_logits.device_ptr_u64(),
            n_exp,
            h,
        )?;
        self.sync_compute_with_event("ink2.project_router")?;
        self.d_router_logits.read_f32_vec(n_exp)
    }

    /// Executes per-layer TVQPACK v5 (`tag=1` Q4 / `tag=2` Q2) grouped SITU MoE in canonical
    /// `0..top_k` slot reduction order.
    pub fn run_moe_v5_situ(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<Vec<f32>> {
        let h = self.spec.hidden_size;
        let max_k = self
            .spec
            .num_experts_per_tok
            .min(self.spec.n_routed_experts)
            .max(1);
        if x.len() != h
            || exp_ids.is_empty()
            || exp_ids.len() > max_k
            || exp_ids.len() != exp_weights.len()
            || exp_ids.iter().any(|&id| id >= self.spec.n_routed_experts)
        {
            return Err(CoreError::InvalidLayout(
                "run_moe_v5_situ invalid activation or expert selection",
            ));
        }
        let (base, offs) = self.acquire_layer_base_ptr(layer_idx)?;
        let ids_u32: Vec<u32> = exp_ids.iter().map(|&id| id as u32).collect();
        self.d_ffn_norm.copy_f32_from_host(x)?;
        self.d_exp_ids.copy_u32_from_host(&ids_u32)?;
        self.d_exp_weights.copy_f32_from_host(exp_weights)?;
        self.enqueue_moe_situ_from_base(
            base,
            &offs,
            self.d_ffn_norm.device_ptr_u64(),
            self.d_exp_ids.device_ptr_u64(),
            self.d_exp_weights.device_ptr_u64(),
            self.d_moe_out.device_ptr_u64(),
            exp_ids.len(),
            situ_beta,
            situ_linear_beta,
        )?;
        self.sync_compute_with_event("ink2.run_moe_v5_situ")?;
        self.d_moe_out.read_f32_vec(h)
    }

    /// Trait-compatible alias forwarding directly to [`Self::run_moe_v5_situ`].
    pub fn run_moe_2bit_situ(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        exp_ids: &[usize],
        exp_weights: &[f32],
        situ_beta: f32,
        situ_linear_beta: f32,
    ) -> CoreResult<Vec<f32>> {
        self.run_moe_v5_situ(
            layer_idx,
            x,
            exp_ids,
            exp_weights,
            situ_beta,
            situ_linear_beta,
        )
    }

    pub fn run_loop_controller(
        &mut self,
        core_idx: usize,
        slot: usize,
        gate_in_2h: &[f32],
    ) -> CoreResult<(Vec<f32>, Vec<f32>)> {
        let h = self.spec.hidden_size;
        if gate_in_2h.len() != 2 * h || slot >= 4 {
            return Err(CoreError::InvalidLayout(
                "run_loop_controller invalid gate_in_2h or slot",
            ));
        }
        let ctrl = &self
            .loop_layers
            .get(core_idx)
            .ok_or(CoreError::InvalidLayout("loop core_idx out of bounds"))?
            .ctrls[slot];
        self.d_gate_in_2h.copy_f32_from_host(gate_in_2h)?;
        self.enqueue_gemv_bf16(
            ctrl.d_down.device_ptr_u64()?,
            self.d_gate_in_2h.device_ptr_u64(),
            self.d_ctrl_h.device_ptr_u64(),
            ctrl.rank,
            2 * h,
        )?;
        self.enqueue_gemv_bf16(
            ctrl.d_gain.device_ptr_u64()?,
            self.d_ctrl_h.device_ptr_u64(),
            self.d_ctrl_gain.device_ptr_u64(),
            h,
            ctrl.rank,
        )?;
        self.enqueue_gemv_bf16(
            ctrl.d_forget.device_ptr_u64()?,
            self.d_ctrl_h.device_ptr_u64(),
            self.d_ctrl_forget.device_ptr_u64(),
            h,
            ctrl.rank,
        )?;
        self.sync_compute_with_event("ink2.run_loop_controller")?;
        Ok((
            self.d_ctrl_gain.read_f32_vec(h)?,
            self.d_ctrl_forget.read_f32_vec(h)?,
        ))
    }

    pub fn project_lm_head(&mut self, final_hidden: &[f32]) -> CoreResult<Vec<f32>> {
        let h = self.spec.hidden_size;
        if final_hidden.len() != h {
            return Err(CoreError::InvalidLayout(
                "project_lm_head final_hidden len != hidden_size",
            ));
        }
        self.d_final_hidden.copy_f32_from_host(final_hidden)?;
        self.enqueue_gemv_bf16(
            self.d_lm_head_bf16.device_ptr_u64()?,
            self.d_final_hidden.device_ptr_u64(),
            self.d_logits.device_ptr_u64(),
            self.spec.vocab_size,
            h,
        )?;
        self.sync_compute_with_event("ink2.project_lm_head")?;
        self.d_logits.read_f32_vec(self.spec.vocab_size)
    }
}
