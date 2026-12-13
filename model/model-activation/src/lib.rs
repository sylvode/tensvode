//! `tensvode-model-activation` — SiLU, GELU, ReLU2, and gated fused activations (`SwiGLU`, `GeGLU`).

use tensvode_core_error::{CoreError, CoreResult};

#[must_use]
pub fn apply_silu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let vf = f64::from(v);
            (vf / (1.0 + (-vf).exp())) as f32
        })
        .collect()
}

#[must_use]
pub fn apply_gelu_tanh(x: &[f32]) -> Vec<f32> {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    x.iter()
        .map(|&v| {
            let vf = f64::from(v);
            let inner = SQRT_2_OVER_PI * (vf + 0.044_715 * vf * vf * vf);
            (0.5 * vf * (1.0 + inner.tanh())) as f32
        })
        .collect()
}

#[must_use]
pub fn apply_relu2(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| {
            let r = v.max(0.0);
            r * r
        })
        .collect()
}

pub fn apply_swiglu(gate: &[f32], up: &[f32]) -> CoreResult<Vec<f32>> {
    if gate.len() != up.len() {
        return Err(CoreError::InvalidLayout(
            "apply_swiglu gate/up length mismatch",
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

pub fn apply_geglu(gate: &[f32], up: &[f32]) -> CoreResult<Vec<f32>> {
    if gate.len() != up.len() {
        return Err(CoreError::InvalidLayout(
            "apply_geglu gate/up length mismatch",
        ));
    }
    let g_act = apply_gelu_tanh(gate);
    Ok(g_act
        .iter()
        .zip(up.iter())
        .map(|(&ga, &u)| ga * u)
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn activations_satisfy_zero_and_positive_asymptotes() {
        assert_eq!(apply_relu2(&[-2.0, 0.0, 3.0]), vec![0.0, 0.0, 9.0]);
        let sw = apply_swiglu(&[0.0, 4.0], &[2.0, 1.0]).unwrap();
        assert!(sw[0].abs() < 1e-6 && (sw[1] - 3.928).abs() < 0.01);
        let gg = apply_geglu(&[0.0, 3.0], &[5.0, 2.0]).unwrap();
        assert!(gg[0].abs() < 1e-6 && (gg[1] - 5.99).abs() < 0.02);
    }
}
