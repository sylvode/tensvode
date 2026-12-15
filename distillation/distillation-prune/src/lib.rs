//! `tensvode-distillation-prune` — Structured Wanda (`|W| * ||X||_2`) & First-Order Taylor
//! channel/head pruning with GQA KV-group preservation and SwiGLU FFN slicing.

use tensvode_core_error::{CoreError, CoreResult};

pub mod causal_ablation;
pub use causal_ablation::{
    AttributionEvidence, AttributionLabel, AttributionVerdict, BootstrapConfidenceInterval,
    CausalInterventionKind, DomainExpertProfile, DomainProfileAccumulator, ImportanceEstimate,
    InterventionMeasurement, PairwiseInteractionReport, TransferControlEvidence,
    assign_attribution_label, bootstrap_mean_ci, compute_pairwise_interaction,
};

#[must_use]
pub fn channel_l2_importance(weight: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut scores = vec![0.0_f64; cols];
    for r in 0..rows {
        for (c, slot) in scores.iter_mut().enumerate() {
            let v = f64::from(weight[r * cols + c]);
            *slot += v * v;
        }
    }
    scores.into_iter().map(|s| s.sqrt() as f32).collect()
}

/// Wanda (Pruning by Weights and Activations, Sun et al.): scores output channel $j$
/// via $S_{ij} = |W_{ij}| \cdot \|X_i\|_2$ without needing Hessian inversion!
pub fn wanda_output_channel_importance(
    weight: &[f32],
    in_activation_l2: &[f32],
    in_features: usize,
    out_features: usize,
) -> CoreResult<Vec<f32>> {
    if weight.len() != in_features.saturating_mul(out_features)
        || in_activation_l2.len() != in_features
    {
        return Err(CoreError::InvalidLayout(
            "wanda_output_channel_importance shape mismatch",
        ));
    }
    let mut scores = vec![0.0_f64; out_features];
    for (i, &act_raw) in in_activation_l2.iter().enumerate() {
        let act = f64::from(act_raw.abs());
        for (j, slot) in scores.iter_mut().enumerate() {
            *slot += f64::from(weight[i * out_features + j].abs()) * act;
        }
    }
    Ok(scores.into_iter().map(|s| s as f32).collect())
}

/// First-order Taylor expansion importance $I_j = \sum_i |W_{ij} \cdot \frac{\partial \mathcal{L}}{\partial W_{ij}}|$.
pub fn taylor_output_channel_importance(
    weight: &[f32],
    grad: &[f32],
    in_features: usize,
    out_features: usize,
) -> CoreResult<Vec<f32>> {
    if weight.len() != in_features.saturating_mul(out_features) || grad.len() != weight.len() {
        return Err(CoreError::InvalidLayout(
            "taylor_output_channel_importance shape mismatch",
        ));
    }
    let mut scores = vec![0.0_f64; out_features];
    for i in 0..in_features {
        for (j, slot) in scores.iter_mut().enumerate() {
            let idx = i * out_features + j;
            *slot += (f64::from(weight[idx]) * f64::from(grad[idx])).abs();
        }
    }
    Ok(scores.into_iter().map(|s| s as f32).collect())
}

#[derive(Clone, Debug, PartialEq)]
pub struct PrunedSwiGluWeights {
    pub kept_channels: Vec<usize>,
    pub new_inter_dim: usize,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
pub fn prune_swiglu_ffn_structured(
    gate_proj: &[f32],
    up_proj: &[f32],
    down_proj: &[f32],
    hidden_dim: usize,
    inter_dim: usize,
    channel_scores: &[f32],
    target_inter_dim: usize,
    alignment_multiple: usize,
) -> CoreResult<PrunedSwiGluWeights> {
    let hw = hidden_dim.saturating_mul(inter_dim);
    if gate_proj.len() != hw
        || up_proj.len() != hw
        || down_proj.len() != hw
        || channel_scores.len() != inter_dim
        || target_inter_dim == 0
        || target_inter_dim > inter_dim
    {
        return Err(CoreError::InvalidLayout(
            "prune_swiglu_ffn_structured invalid dimensions",
        ));
    }
    let align = alignment_multiple.max(1);
    let k = target_inter_dim
        .div_ceil(align)
        .saturating_mul(align)
        .min(inter_dim);

    let mut ranked: Vec<(usize, f32)> = channel_scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut kept: Vec<usize> = ranked[..k].iter().map(|p| p.0).collect();
    kept.sort_unstable();

    let mut new_gate = Vec::with_capacity(hidden_dim * k);
    let mut new_up = Vec::with_capacity(hidden_dim * k);
    for h in 0..hidden_dim {
        for &ch in &kept {
            new_gate.push(gate_proj[h * inter_dim + ch]);
            new_up.push(up_proj[h * inter_dim + ch]);
        }
    }

    let mut new_down = Vec::with_capacity(k * hidden_dim);
    for &ch in &kept {
        new_down.extend_from_slice(&down_proj[ch * hidden_dim..(ch + 1) * hidden_dim]);
    }

    Ok(PrunedSwiGluWeights {
        kept_channels: kept,
        new_inter_dim: k,
        gate_proj: new_gate,
        up_proj: new_up,
        down_proj: new_down,
    })
}

pub fn select_top_gqa_kv_groups(
    q_head_scores: &[f32],
    num_kv_heads: usize,
    keep_kv_heads: usize,
) -> CoreResult<(Vec<usize>, Vec<usize>)> {
    if num_kv_heads == 0
        || q_head_scores.is_empty()
        || q_head_scores.len() % num_kv_heads != 0
        || keep_kv_heads == 0
        || keep_kv_heads > num_kv_heads
    {
        return Err(CoreError::InvalidLayout(
            "invalid GQA head counts in select_top_gqa_kv_groups",
        ));
    }
    let ratio = q_head_scores.len() / num_kv_heads;
    let mut group_scores: Vec<(usize, f32)> = (0..num_kv_heads)
        .map(|kv| {
            let sum: f32 = q_head_scores[kv * ratio..(kv + 1) * ratio].iter().sum();
            (kv, sum)
        })
        .collect();
    group_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut kept_kv: Vec<usize> = group_scores[..keep_kv_heads].iter().map(|p| p.0).collect();
    kept_kv.sort_unstable();
    let mut kept_q = Vec::with_capacity(keep_kv_heads * ratio);
    for &kv in &kept_kv {
        for offset in 0..ratio {
            kept_q.push(kv * ratio + offset);
        }
    }
    Ok((kept_kv, kept_q))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn structured_wanda_pruning_slices_swiglu_aligned_and_preserves_gqa_head_groups() {
        let hidden = 2_usize;
        let inter = 6_usize;
        let gate = vec![
            0.1_f32, 2.0, 0.2, 3.0, 0.05, 1.5, 0.1, 1.0, 0.1, 2.5, 0.02, 1.8,
        ];
        let up = gate.clone();
        let down = vec![1.0_f32; inter * hidden];
        let act_l2 = vec![1.0_f32, 2.0];

        let scores = wanda_output_channel_importance(&gate, &act_l2, hidden, inter).unwrap();
        let pruned =
            prune_swiglu_ffn_structured(&gate, &up, &down, hidden, inter, &scores, 3, 2).unwrap();
        assert_eq!(pruned.new_inter_dim, 4);
        assert!(pruned.kept_channels.contains(&1));
        assert!(pruned.kept_channels.contains(&3));
        assert!(pruned.kept_channels.contains(&5));

        let q_scores = [0.2_f32, 0.3, 1.5, 1.8, 0.1, 0.1, 1.2, 1.1];
        let (kv_kept, q_kept) = select_top_gqa_kv_groups(&q_scores, 4, 2).unwrap();
        assert_eq!(kv_kept, vec![1, 3]);
        assert_eq!(q_kept, vec![2, 3, 6, 7]);
    }
}
