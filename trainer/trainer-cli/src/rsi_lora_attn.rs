//! Exact analytical forward & backward pass for Transformer attention output-projection
//! (`gqa_blocks.<last>.o_proj`) LoRA fine-tuning through frozen `n2` RMSNorm, `SwiGLU` FFN,
//! residual connections, `final_norm` RMSNorm, and `lm_head`.

use tensvode_backend_core::{ComputeBackend, ExecutionContext};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;
use tensvode_model_core::HybridSecurityModel;

use crate::rsi_sft::MaskedSftSample;

/// Frozen prefix activations entering `gqa_blocks.<last>.o_proj` for supervised positions only.
#[derive(Clone, Debug)]
pub struct CachedLastOProjBatch {
    /// Residual input entering the last GQA block `[n_sup, hidden_dim]`.
    pub x_in_rows: Vec<f32>,
    /// Attention output before `o_proj` `[n_sup, q_dim]`.
    pub attn_rows: Vec<f32>,
    /// Supervised target token IDs `[n_sup]`.
    pub tgts: Vec<usize>,
}

/// Runs frozen layers `0..last` and the frozen Q/K/V + attention kernel of layer `last` ONCE
/// per sample, caching only the supervised positions (`target_ids[t] == Some(tgt)`).
pub fn cache_last_gqa_oproj_inputs(
    model: &HybridSecurityModel,
    samples: &[MaskedSftSample],
) -> CoreResult<Vec<CachedLastOProjBatch>> {
    if !model.recurrent_blocks.is_empty() || model.gqa_blocks.is_empty() {
        return Err(CoreError::Unsupported(
            "gqa_blocks.<last>.o_proj LoRA training requires a pure GQA Transformer model",
        ));
    }
    let last_idx = model.gqa_blocks.len() - 1;
    let hidden_dim = model.config.hidden_dim;
    let q_dim = model.gqa_blocks[last_idx].1.o_proj.in_features;

    let backend: Box<dyn ComputeBackend> = {
        #[cfg(feature = "cpu")]
        {
            Box::new(tensvode_cpu_core::CpuBackend::new(4))
        }
        #[cfg(not(feature = "cpu"))]
        {
            Box::new(tensvode_engine_sdk::PortableScalarBackend::new())
        }
    };
    let mut ctx = ExecutionContext::eager();
    let mut batches = Vec::with_capacity(samples.len());

    for sample in samples {
        let seq_len = sample.input_ids.len();
        let toks: Vec<TokenId> = sample.input_ids.iter().map(|&id| TokenId(id)).collect();
        let mut x = model.embedding.forward(&toks)?;

        for (n1, attn, n2, ffn) in &model.gqa_blocks[..last_idx] {
            let normed = n1.forward(&x, backend.as_ref(), &mut ctx)?;
            let (attn_out, _, _) = attn.forward_with_kv(
                &normed,
                seq_len,
                0,
                &[],
                &[],
                true,
                backend.as_ref(),
                &mut ctx,
            )?;
            for (dst, &a) in x.iter_mut().zip(attn_out.iter()) {
                *dst += a;
            }
            let normed2 = n2.forward(&x, backend.as_ref(), &mut ctx)?;
            let ffn_out = ffn.forward(&normed2, seq_len, backend.as_ref(), &mut ctx)?;
            for (dst, &f) in x.iter_mut().zip(ffn_out.iter()) {
                *dst += f;
            }
        }

        // Last block: run n1 + Q/K/V + causal GQA attention up to (not including) o_proj.
        let (last_n1, last_attn, _, _) = &model.gqa_blocks[last_idx];
        let normed = last_n1.forward(&x, backend.as_ref(), &mut ctx)?;
        let q_raw = last_attn
            .q_proj
            .forward(&normed, seq_len, None, backend.as_ref(), &mut ctx)?;
        let k_raw = last_attn
            .k_proj
            .forward(&normed, seq_len, None, backend.as_ref(), &mut ctx)?;
        let v_new = last_attn
            .v_proj
            .forward(&normed, seq_len, None, backend.as_ref(), &mut ctx)?;
        let (attn_pre_o, _, _) =
            last_attn.attend_from_qkv(q_raw, k_raw, v_new, seq_len, 0, &[], &[], true)?;

        let mut x_in_rows = Vec::new();
        let mut attn_rows = Vec::new();
        let mut tgts = Vec::new();
        for (t, tgt_opt) in sample.target_ids.iter().enumerate() {
            if let Some(tgt) = *tgt_opt {
                x_in_rows.extend_from_slice(&x[t * hidden_dim..(t + 1) * hidden_dim]);
                attn_rows.extend_from_slice(&attn_pre_o[t * q_dim..(t + 1) * q_dim]);
                tgts.push(tgt);
            }
        }
        batches.push(CachedLastOProjBatch {
            x_in_rows,
            attn_rows,
            tgts,
        });
    }
    Ok(batches)
}

/// Computes exact cross-entropy loss and exact analytical `(grad_a, grad_b)` for a LoRA adapter
/// attached to `gqa_blocks.<last>.o_proj`, backpropagating through `lm_head` -> `final_norm` ->
/// last-block `SwiGLU FFN` + residual -> `o_proj`.
pub fn last_oproj_lora_loss_and_grads(
    model: &HybridSecurityModel,
    batch: &CachedLastOProjBatch,
    lora_a: &[f32],
    lora_b: &[f32],
    rank: usize,
    scaling: f32,
) -> CoreResult<(f64, Vec<f32>, Vec<f32>)> {
    let last_idx = model.gqa_blocks.len() - 1;
    let (_, last_attn, n2, ffn) = &model.gqa_blocks[last_idx];
    let q_dim = last_attn.o_proj.in_features;
    let h_dim = model.config.hidden_dim;
    let f_dim = ffn.gate_proj.out_features;
    let v_dim = model.config.vocab_size;
    let n_pos = batch.tgts.len();
    if n_pos == 0 {
        return Err(CoreError::Config(
            "zero supervised positions in o_proj batch",
        ));
    }

    let w_o = &last_attn.o_proj.weight;
    let w_gate = &ffn.gate_proj.weight;
    let w_up = &ffn.up_proj.weight;
    let w_down = &ffn.down_proj.weight;
    let w_lm = &model.heads.lm_head.weight;
    let g2 = &n2.weight;
    let gf = &model.final_norm.weight;
    let eps2 = f64::from(n2.eps);
    let epsf = f64::from(model.final_norm.eps);

    let inv_n = 1.0_f64 / (n_pos as f64);
    let s = f64::from(scaling);
    let mut grad_a = vec![0.0_f32; q_dim * rank];
    let mut grad_b = vec![0.0_f32; rank * h_dim];
    let mut total_loss = 0.0_f64;

    // Reusable per-token scratch buffers.
    let mut low = vec![0.0_f64; rank];
    let mut x_mid = vec![0.0_f64; h_dim];
    let mut n2_out = vec![0.0_f64; h_dim];
    let mut gate = vec![0.0_f64; f_dim];
    let mut up = vec![0.0_f64; f_dim];
    let mut sg = vec![0.0_f64; f_dim];
    let mut act = vec![0.0_f64; f_dim];
    let mut x_out = vec![0.0_f64; h_dim];
    let mut fh = vec![0.0_f64; h_dim];
    let mut logits = vec![0.0_f64; v_dim];
    let mut d_fh = vec![0.0_f64; h_dim];
    let mut d_x_out = vec![0.0_f64; h_dim];
    let mut d_act = vec![0.0_f64; f_dim];
    let mut d_g = vec![0.0_f64; f_dim];
    let mut d_u = vec![0.0_f64; f_dim];
    let mut d_n2 = vec![0.0_f64; h_dim];
    let mut d_x_mid = vec![0.0_f64; h_dim];
    let mut d_low = vec![0.0_f64; rank];

    for p in 0..n_pos {
        let x_in = &batch.x_in_rows[p * h_dim..(p + 1) * h_dim];
        let attn = &batch.attn_rows[p * q_dim..(p + 1) * q_dim];
        let tgt = batch.tgts[p];

        // 1. o_proj + LoRA + residual -> x_mid
        low.fill(0.0);
        for (i, &ai) in attn.iter().enumerate() {
            let af = f64::from(ai);
            let a_row = &lora_a[i * rank..(i + 1) * rank];
            for k in 0..rank {
                low[k] += af * f64::from(a_row[k]);
            }
        }
        for (j, &xi) in x_in.iter().enumerate() {
            x_mid[j] = f64::from(xi);
        }
        for (i, &ai) in attn.iter().enumerate() {
            let af = f64::from(ai);
            let wo_row = &w_o[i * h_dim..(i + 1) * h_dim];
            for (dst, &w) in x_mid.iter_mut().zip(wo_row.iter()) {
                *dst += af * f64::from(w);
            }
        }
        for k in 0..rank {
            let sl = s * low[k];
            let b_row = &lora_b[k * h_dim..(k + 1) * h_dim];
            for (dst, &bv) in x_mid.iter_mut().zip(b_row.iter()) {
                *dst += sl * f64::from(bv);
            }
        }

        // 2. RMSNorm n2 -> SwiGLU FFN -> residual -> x_out
        let r2 = rmsnorm_fwd_f64(&x_mid, g2, eps2, &mut n2_out);
        matvec_rowmajor_f64(&n2_out, w_gate, h_dim, f_dim, &mut gate);
        matvec_rowmajor_f64(&n2_out, w_up, h_dim, f_dim, &mut up);
        for f in 0..f_dim {
            let sig = 1.0 / (1.0 + (-gate[f]).exp());
            sg[f] = gate[f] * sig;
            act[f] = sg[f] * up[f];
        }
        matvec_rowmajor_f64(&act, w_down, f_dim, h_dim, &mut x_out);
        for j in 0..h_dim {
            x_out[j] += x_mid[j];
        }

        // 3. final_norm -> lm_head -> cross-entropy loss
        let rf = rmsnorm_fwd_f64(&x_out, gf, epsf, &mut fh);
        matvec_rowmajor_f64(&fh, w_lm, h_dim, v_dim, &mut logits);

        let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let z_tgt = logits[tgt];
        let mut sum_exp = 0.0_f64;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            sum_exp += *l;
        }
        let log_z = max_l + sum_exp.ln();
        total_loss += log_z - z_tgt;

        // 4. Backward: d_logits -> d_fh -> d_x_out
        let inv_sum = 1.0 / sum_exp;
        for (v, l) in logits.iter_mut().enumerate() {
            let mut d = *l * inv_sum;
            if v == tgt {
                d -= 1.0;
            }
            *l = d * inv_n;
        }
        matvec_transposed_f64(&logits, w_lm, h_dim, v_dim, &mut d_fh);
        rmsnorm_bwd_f64(&x_out, gf, rf, &d_fh, &mut d_x_out);

        // 5. Backward through SwiGLU FFN + residual -> d_x_mid (= d_o_out)
        matvec_transposed_f64(&d_x_out, w_down, f_dim, h_dim, &mut d_act);
        for f in 0..f_dim {
            let sig = 1.0 / (1.0 + (-gate[f]).exp());
            let d_silu = sig * (1.0 + gate[f] * (1.0 - sig));
            d_u[f] = d_act[f] * sg[f];
            d_g[f] = d_act[f] * up[f] * d_silu;
        }
        matvec_transposed_f64(&d_g, w_gate, h_dim, f_dim, &mut d_n2);
        matvec_transposed_add_f64(&d_u, w_up, h_dim, f_dim, &mut d_n2);
        rmsnorm_bwd_f64(&x_mid, g2, r2, &d_n2, &mut d_x_mid);
        for j in 0..h_dim {
            d_x_mid[j] += d_x_out[j];
        }

        // 6. Backward into LoRA A and B on o_proj
        d_low.fill(0.0);
        for k in 0..rank {
            let sl = s * low[k];
            let gb_row = &mut grad_b[k * h_dim..(k + 1) * h_dim];
            let b_row = &lora_b[k * h_dim..(k + 1) * h_dim];
            let mut acc = 0.0_f64;
            for ((gb, &bv), &do_val) in gb_row.iter_mut().zip(b_row.iter()).zip(d_x_mid.iter()) {
                *gb += (sl * do_val) as f32;
                acc += do_val * f64::from(bv);
            }
            d_low[k] = s * acc;
        }
        for (i, &ai) in attn.iter().enumerate() {
            let af = f64::from(ai);
            let ga_row = &mut grad_a[i * rank..(i + 1) * rank];
            for k in 0..rank {
                ga_row[k] += (af * d_low[k]) as f32;
            }
        }
    }

    Ok((total_loss * inv_n, grad_a, grad_b))
}

fn rmsnorm_fwd_f64(x: &[f64], gamma: &[f32], eps: f64, out: &mut [f64]) -> f64 {
    let n = x.len();
    let mean_sq = x.iter().map(|&v| v * v).sum::<f64>() / (n as f64);
    let r = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * r * f64::from(gamma[i]);
    }
    r
}

fn rmsnorm_bwd_f64(x: &[f64], gamma: &[f32], r: f64, d_out: &[f64], d_x: &mut [f64]) {
    let n = x.len();
    let mut dot = 0.0_f64;
    for i in 0..n {
        dot += d_out[i] * f64::from(gamma[i]) * x[i];
    }
    let scale = (dot / (n as f64)) * r * r;
    for i in 0..n {
        d_x[i] = r * (d_out[i] * f64::from(gamma[i]) - scale * x[i]);
    }
}

fn matvec_rowmajor_f64(x: &[f64], w: &[f32], in_d: usize, out_d: usize, y: &mut [f64]) {
    y.fill(0.0);
    for (i, &xi) in x.iter().enumerate().take(in_d) {
        let row = &w[i * out_d..(i + 1) * out_d];
        for (dst, &wv) in y.iter_mut().zip(row.iter()) {
            *dst += xi * f64::from(wv);
        }
    }
}

fn matvec_transposed_f64(dy: &[f64], w: &[f32], in_d: usize, out_d: usize, dx: &mut [f64]) {
    for (i, dst) in dx.iter_mut().enumerate().take(in_d) {
        let row = &w[i * out_d..(i + 1) * out_d];
        let mut acc = 0.0_f64;
        for (&d, &wv) in dy.iter().zip(row.iter()) {
            acc += d * f64::from(wv);
        }
        *dst = acc;
    }
}

fn matvec_transposed_add_f64(dy: &[f64], w: &[f32], in_d: usize, out_d: usize, dx: &mut [f64]) {
    for (i, dst) in dx.iter_mut().enumerate().take(in_d) {
        let row = &w[i * out_d..(i + 1) * out_d];
        let mut acc = 0.0_f64;
        for (&d, &wv) in dy.iter().zip(row.iter()) {
            acc += d * f64::from(wv);
        }
        *dst += acc;
    }
}
