//! `tensvode-finetune-merge` — Read-only FP32 LoRA/DoRA base folding and multi-adapter
//! Linear / TIES-Merging task arithmetic (never mutating `base_weight` in place).

use tensvode_core_error::{CoreError, CoreResult};
pub use tensvode_model_linear::LoraBranch;

/// Read-only fold of a single LoRA / DoRA branch into a freshly allocated FP32 matrix:
/// $W_{\text{merged}} = (W_{\text{base}} + s \cdot A B) \odot m_{\text{dora}}$.
pub fn merge_lora_readonly(
    base_weight: &[f32],
    in_features: usize,
    out_features: usize,
    branch: &LoraBranch,
) -> CoreResult<Vec<f32>> {
    if base_weight.len() != in_features * out_features
        || branch.lora_a.len() != in_features * branch.rank
        || branch.lora_b.len() != branch.rank * out_features
    {
        return Err(CoreError::InvalidLayout(
            "merge_lora_readonly dimension mismatch",
        ));
    }
    if let Some(m) = &branch.dora_magnitude {
        if m.len() != out_features {
            return Err(CoreError::InvalidLayout(
                "DoRA magnitude length mismatch in merge_lora_readonly",
            ));
        }
    }

    let mut merged = base_weight.to_vec();
    let scale = f64::from(branch.scaling);
    for r in 0..in_features {
        for c in 0..out_features {
            let mut acc = 0.0_f64;
            for p in 0..branch.rank {
                acc += f64::from(branch.lora_a[r * branch.rank + p])
                    * f64::from(branch.lora_b[p * out_features + c]);
            }
            let mag = branch
                .dora_magnitude
                .as_ref()
                .map_or(1.0_f64, |mv| f64::from(mv[c]));
            merged[r * out_features + c] =
                ((f64::from(merged[r * out_features + c]) + scale * acc) * mag) as f32;
        }
    }
    Ok(merged)
}

/// Materializes dense task delta $\Delta W = s \cdot A B$ (`[in_features, out_features]`) in FP32.
pub fn materialize_adapter_delta(
    in_features: usize,
    out_features: usize,
    branch: &LoraBranch,
) -> CoreResult<Vec<f32>> {
    let zeros = vec![0.0_f32; in_features * out_features];
    let mut plain_branch = branch.clone();
    plain_branch.dora_magnitude = None;
    merge_lora_readonly(&zeros, in_features, out_features, &plain_branch)
}

/// TIES-Merging (Yadav et al.: Trim, Elect Sign, Disjoint Merge) across multiple domain security adapters
/// folded read-only onto `base_weight`!
pub fn merge_multi_adapters_ties_readonly(
    base_weight: &[f32],
    in_features: usize,
    out_features: usize,
    weighted_adapters: &[(&LoraBranch, f32)],
    keep_density: f32,
) -> CoreResult<Vec<f32>> {
    let numel = in_features.saturating_mul(out_features);
    if base_weight.len() != numel || !(0.0..=1.0).contains(&keep_density) {
        return Err(CoreError::InvalidLayout(
            "invalid base_weight or keep_density in merge_multi_adapters_ties_readonly",
        ));
    }
    if weighted_adapters.is_empty() {
        return Ok(base_weight.to_vec());
    }

    let keep_k = ((numel as f32) * keep_density).ceil() as usize;
    let mut trimmed_deltas: Vec<(Vec<f64>, f64)> = Vec::with_capacity(weighted_adapters.len());

    for &(br, coef) in weighted_adapters {
        let delta = materialize_adapter_delta(in_features, out_features, br)?;
        let mut mags: Vec<f32> = delta.iter().map(|v| v.abs()).collect();
        mags.sort_by(|a, b| b.total_cmp(a));
        let thresh = if keep_k == 0 {
            f32::INFINITY
        } else if keep_k >= mags.len() {
            0.0
        } else {
            mags[keep_k - 1]
        };
        let trimmed: Vec<f64> = delta
            .into_iter()
            .map(|v| if v.abs() >= thresh { f64::from(v) } else { 0.0 })
            .collect();
        trimmed_deltas.push((trimmed, f64::from(coef)));
    }

    let mut out = base_weight.to_vec();
    for (idx, dst) in out.iter_mut().enumerate() {
        let mut mass_vote = 0.0_f64;
        for (td, coef) in &trimmed_deltas {
            mass_vote += (*coef) * td[idx];
        }
        if mass_vote == 0.0 {
            continue;
        }
        let elected_positive = mass_vote > 0.0;
        let mut disjoint_sum = 0.0_f64;
        let mut agree_count = 0_usize;
        for (td, coef) in &trimmed_deltas {
            let val = (*coef) * td[idx];
            if (elected_positive && val > 0.0) || (!elected_positive && val < 0.0) {
                disjoint_sum += val;
                agree_count += 1;
            }
        }
        if agree_count > 0 {
            let delta_ties = disjoint_sum / (agree_count as f64);
            *dst = (f64::from(*dst) + delta_ties) as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ties_merging_resolves_sign_conflicts_and_never_mutates_readonly_base_weights() {
        let base = vec![1.0_f32, -1.0, 0.5, 0.25];
        let base_copy = base.clone();
        let b1 = LoraBranch::new("waf", 1, 1.0, vec![1.0, 0.0], vec![0.4, -0.4]);
        let b2 = LoraBranch::new("dlp", 1, 1.0, vec![1.0, 0.0], vec![0.6, 0.1]);

        let merged =
            merge_multi_adapters_ties_readonly(&base, 2, 2, &[(&b1, 1.0), (&b2, 1.0)], 1.0)
                .unwrap();
        assert_eq!(base, base_copy);
        assert!((merged[0] - 1.5).abs() < 1e-6);
        assert!((merged[1] + 1.4).abs() < 1e-6);
    }
}
