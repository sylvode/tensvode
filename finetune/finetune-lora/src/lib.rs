//! `tensvode-finetune-lora` — Low-Rank Adaptation (`LoRA`) and Weight-Decomposed (`DoRA`)
//! initialization, forward pass, and exact analytical backward gradients sharing `model-linear::LoraBranch`.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_finetune_core::LoraHyperparams;
pub use tensvode_model_linear::LoraBranch;

#[must_use]
pub fn init_zero_b_lora_branch(
    adapter_id: &str,
    in_features: usize,
    out_features: usize,
    cfg: &LoraHyperparams,
) -> LoraBranch {
    let r = cfg.rank.max(1);
    let mut lora_a = Vec::with_capacity(in_features * r);
    let bound = 1.0_f32 / (in_features.max(1) as f32).sqrt();
    let mut state = 0x5456_4C4F_5241_2026_u64;
    for _ in 0..(in_features * r) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let u = (((z ^ (z >> 31)) >> 40) as f32) / ((1_u32 << 24) as f32);
        lora_a.push((u * 2.0 - 1.0) * bound);
    }
    let lora_b = vec![0.0_f32; r * out_features];
    LoraBranch::new(adapter_id, r, cfg.scaling(), lora_a, lora_b)
}

/// Initializes a DoRA branch (`dora_magnitude = [1.0; out_features]` multiplier on top of $W_0 + s A B$).
pub fn init_dora_branch(
    adapter_id: &str,
    base_weight: &[f32],
    in_features: usize,
    out_features: usize,
    cfg: &LoraHyperparams,
) -> CoreResult<LoraBranch> {
    if base_weight.len() != in_features.saturating_mul(out_features) {
        return Err(CoreError::InvalidLayout(
            "init_dora_branch base_weight shape mismatch",
        ));
    }
    let mut branch = init_zero_b_lora_branch(adapter_id, in_features, out_features, cfg);
    branch.dora_magnitude = Some(vec![1.0_f32; out_features]);
    Ok(branch)
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraBackwardGrads {
    pub d_input: Vec<f32>,
    pub d_lora_a: Vec<f32>,
    pub d_lora_b: Vec<f32>,
    pub d_dora_mag: Option<Vec<f32>>,
}

/// Computes forward output `y = (x * W_base + s * (x * A) * B) ⊙ m` AND exact analytical backward gradients
/// `(d_input, d_lora_a, d_lora_b, d_dora_mag)` without computing or storing `d_base_weight`!
#[allow(clippy::too_many_arguments)]
pub fn lora_forward_and_backward(
    x: &[f32],
    base_weight: &[f32],
    d_out: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    branch: &LoraBranch,
) -> CoreResult<(Vec<f32>, LoraBackwardGrads)> {
    let r = branch.rank;
    if x.len() != rows * in_features
        || base_weight.len() != in_features * out_features
        || d_out.len() != rows * out_features
        || branch.lora_a.len() != in_features * r
        || branch.lora_b.len() != r * out_features
    {
        return Err(CoreError::InvalidLayout(
            "lora_forward_and_backward dimension mismatch",
        ));
    }
    if let Some(m) = &branch.dora_magnitude {
        if m.len() != out_features {
            return Err(CoreError::InvalidLayout("DoRA magnitude length mismatch"));
        }
    }

    let mut h = vec![0.0_f64; rows * r];
    for row in 0..rows {
        for k in 0..r {
            let mut acc = 0.0_f64;
            for i in 0..in_features {
                acc += f64::from(x[row * in_features + i]) * f64::from(branch.lora_a[i * r + k]);
            }
            h[row * r + k] = acc;
        }
    }

    let s = f64::from(branch.scaling);
    let mut pre_mag = vec![0.0_f64; rows * out_features];
    for row in 0..rows {
        for col in 0..out_features {
            let mut base_acc = 0.0_f64;
            for i in 0..in_features {
                base_acc += f64::from(x[row * in_features + i])
                    * f64::from(base_weight[i * out_features + col]);
            }
            let mut lora_acc = 0.0_f64;
            for k in 0..r {
                lora_acc += h[row * r + k] * f64::from(branch.lora_b[k * out_features + col]);
            }
            pre_mag[row * out_features + col] = base_acc + s * lora_acc;
        }
    }

    let mut y = vec![0.0_f32; rows * out_features];
    let mut d_pre = vec![0.0_f64; rows * out_features];
    let d_dora_mag = if let Some(mag) = &branch.dora_magnitude {
        let mut dm = vec![0.0_f64; out_features];
        for row in 0..rows {
            for (col, (&mv_f32, dm_slot)) in mag.iter().zip(dm.iter_mut()).enumerate() {
                let idx = row * out_features + col;
                let mv = f64::from(mv_f32);
                y[idx] = (pre_mag[idx] * mv) as f32;
                *dm_slot += f64::from(d_out[idx]) * pre_mag[idx];
                d_pre[idx] = f64::from(d_out[idx]) * mv;
            }
        }
        Some(dm.into_iter().map(|v| v as f32).collect())
    } else {
        for ((y_slot, d_pre_slot), (&pm, &do_val)) in y
            .iter_mut()
            .zip(d_pre.iter_mut())
            .zip(pre_mag.iter().zip(d_out.iter()))
        {
            *y_slot = pm as f32;
            *d_pre_slot = f64::from(do_val);
        }
        None
    };

    let mut d_b = vec![0.0_f32; r * out_features];
    for k in 0..r {
        for col in 0..out_features {
            let mut acc = 0.0_f64;
            for row in 0..rows {
                acc += h[row * r + k] * d_pre[row * out_features + col];
            }
            d_b[k * out_features + col] = (s * acc) as f32;
        }
    }

    let mut dh = vec![0.0_f64; rows * r];
    for row in 0..rows {
        for k in 0..r {
            let mut acc = 0.0_f64;
            for col in 0..out_features {
                acc += d_pre[row * out_features + col]
                    * f64::from(branch.lora_b[k * out_features + col]);
            }
            dh[row * r + k] = s * acc;
        }
    }

    let mut d_a = vec![0.0_f32; in_features * r];
    for i in 0..in_features {
        for k in 0..r {
            let mut acc = 0.0_f64;
            for row in 0..rows {
                acc += f64::from(x[row * in_features + i]) * dh[row * r + k];
            }
            d_a[i * r + k] = acc as f32;
        }
    }

    let mut d_x = vec![0.0_f32; rows * in_features];
    for row in 0..rows {
        for i in 0..in_features {
            let mut acc = 0.0_f64;
            for col in 0..out_features {
                acc += d_pre[row * out_features + col]
                    * f64::from(base_weight[i * out_features + col]);
            }
            for k in 0..r {
                acc += dh[row * r + k] * f64::from(branch.lora_a[i * r + k]);
            }
            d_x[row * in_features + i] = acc as f32;
        }
    }

    Ok((
        y,
        LoraBackwardGrads {
            d_input: d_x,
            d_lora_a: d_a,
            d_lora_b: d_b,
            d_dora_mag,
        },
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn dora_and_lora_analytical_gradients_match_finite_differences_and_start_as_identity() {
        let cfg = LoraHyperparams {
            rank: 2,
            alpha: 4.0,
            dropout: 0.0,
            target_modules: vec!["q_proj".to_string()],
        };
        let w = vec![0.5_f32, -0.3, 0.2, 0.7, -0.4, 0.6];
        let x = vec![1.0_f32, -0.5, 0.8];
        let dout = vec![0.7_f32, -1.2];

        let mut br = init_dora_branch("sec-dora", &w, 3, 2, &cfg).unwrap();
        let (y_init, _) = lora_forward_and_backward(&x, &w, &dout, 1, 3, 2, &br).unwrap();
        let y_base0 = 1.0 * 0.5 + (-0.5) * 0.2 + 0.8 * (-0.4);
        assert!((y_init[0] - y_base0).abs() < 1e-6);

        br.lora_b = vec![0.3, -0.2, 0.4, 0.5];
        br.dora_magnitude = Some(vec![1.1, 0.9]);
        let (_, grads) = lora_forward_and_backward(&x, &w, &dout, 1, 3, 2, &br).unwrap();

        let eps = 1e-3_f32;
        let mut br_p = br.clone();
        br_p.lora_a[0] += eps;
        let (yp, _) = lora_forward_and_backward(&x, &w, &dout, 1, 3, 2, &br_p).unwrap();
        let mut br_m = br;
        br_m.lora_a[0] -= eps;
        let (ym, _) = lora_forward_and_backward(&x, &w, &dout, 1, 3, 2, &br_m).unwrap();
        let lp: f32 = yp.iter().zip(dout.iter()).map(|(a, b)| a * b).sum();
        let lm: f32 = ym.iter().zip(dout.iter()).map(|(a, b)| a * b).sum();
        let fd = (lp - lm) / (2.0 * eps);
        assert!((grads.d_lora_a[0] - fd).abs() < 1e-3);
    }
}
