//! `tensvode-optimizer-core` — `Optimizer` trait, parameter groups (decayed matrices vs
//! no-decay Bias/Norm vs LoRA/DoRA adapters), 3D-parallel orthogonal `shard_groups` bitflags,
//! and unanimous `all_grads_finite` commit guard.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

pub const SHARD_AXIS_REPLICATED: u8 = 0;
pub const SHARD_AXIS_DP_ZERO: u8 = 1 << 0;
pub const SHARD_AXIS_TP: u8 = 1 << 1;
pub const SHARD_AXIS_CP: u8 = 1 << 2;

/// Canonical parameter grouping determining weight decay & learning rate multipliers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamGroupKind {
    /// Dense 2D+ weight matrices receiving decoupled weight decay.
    WeightDecayMatrix,
    /// 1D biases, RMSNorm/LayerNorm/QKNorm scales, and recurrent decay gates (zero weight decay!).
    NoDecayBiasOrNorm,
    /// LoRA / DoRA low-rank adapter matrices (`lora_a`, `lora_b`, `dora_mag`) supporting custom LR ratio.
    AdapterLowRank,
}

impl ParamGroupKind {
    #[must_use]
    pub fn classify_by_name_and_ndim(name: &str, ndim: usize) -> Self {
        let lower = name.to_ascii_lowercase();
        if lower.contains("lora_") || lower.contains("dora_") || lower.contains("adapter") {
            return Self::AdapterLowRank;
        }
        if ndim <= 1
            || lower.ends_with(".bias")
            || lower.contains("norm")
            || lower.contains("rec_decay")
        {
            return Self::NoDecayBiasOrNorm;
        }
        Self::WeightDecayMatrix
    }

    #[must_use]
    pub const fn uses_weight_decay(self) -> bool {
        matches!(self, Self::WeightDecayMatrix)
    }
}

#[derive(Clone, Debug)]
pub struct ShardedParamGrad {
    pub param_id: ParamId,
    pub shard_groups: u8,
    pub weight_decay: bool,
    pub master_weights: Vec<f32>,
    pub grads: Vec<f32>,
}

impl ShardedParamGrad {
    /// Local FP64 squared L2 norm of `grads`.
    #[must_use]
    pub fn local_grad_sq_norm_f64(&self) -> f64 {
        self.grads
            .iter()
            .map(|&g| {
                let g64 = f64::from(g);
                g64 * g64
            })
            .sum()
    }

    #[must_use]
    pub fn grads_all_finite(&self) -> bool {
        self.master_weights.len() == self.grads.len()
            && self.grads.iter().all(|g| g.is_finite())
            && self.master_weights.iter().all(|w| w.is_finite())
    }
}

/// Checks whether EVERY parameter shard has matching weight/grad lengths and strictly finite FP32 values.
#[must_use]
pub fn all_grads_finite(params: &[ShardedParamGrad]) -> bool {
    params.iter().all(ShardedParamGrad::grads_all_finite)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptimizerStepReport {
    pub committed: bool,
    pub update_step: u64,
    pub skipped_non_finite: bool,
}

/// Unified stateful optimizer contract enforcing unanimous finiteness commit semantics:
/// when `all_grads_finite` is false (or `global_vote_finite` is false), ZERO weights, ZERO moments,
/// and ZERO `update_step` counters may mutate!
pub trait StatefulOptimizer {
    fn update_step(&self) -> u64;

    fn step_guarded(
        &mut self,
        params: &mut [ShardedParamGrad],
        lr: f64,
        global_vote_finite: bool,
    ) -> CoreResult<OptimizerStepReport>;
}

pub fn validate_param_grad_shapes(params: &[ShardedParamGrad]) -> CoreResult<()> {
    for p in params {
        if p.master_weights.len() != p.grads.len() {
            return Err(CoreError::InvalidLayout(
                "ShardedParamGrad master_weights and grads length mismatch",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_param_groups_and_rejects_nan_or_inf_in_finiteness_guard() {
        assert_eq!(
            ParamGroupKind::classify_by_name_and_ndim("blk.0.attn_q.weight", 2),
            ParamGroupKind::WeightDecayMatrix
        );
        assert_eq!(
            ParamGroupKind::classify_by_name_and_ndim("blk.0.attn_norm.weight", 1),
            ParamGroupKind::NoDecayBiasOrNorm
        );
        assert_eq!(
            ParamGroupKind::classify_by_name_and_ndim("blk.0.q_proj.lora_a", 2),
            ParamGroupKind::AdapterLowRank
        );

        let clean = ShardedParamGrad {
            param_id: ParamId(0),
            shard_groups: SHARD_AXIS_REPLICATED,
            weight_decay: true,
            master_weights: vec![1.0, -2.0],
            grads: vec![0.25, -0.5],
        };
        assert!(all_grads_finite(std::slice::from_ref(&clean)));

        let mut poisoned = clean;
        poisoned.grads[1] = f32::NAN;
        assert!(!all_grads_finite(&[poisoned]));
    }
}
