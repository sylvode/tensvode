//! `tensvode-finetune-core` — Parameter freeze/trainable graph topology, input-activation gradient
//! retention across frozen base layers, and LoRA / rsLoRA hyperparameter contracts.

use std::collections::BTreeMap;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

#[derive(Clone, Debug, PartialEq)]
pub struct LoraHyperparams {
    pub rank: usize,
    pub alpha: f32,
    pub dropout: f32,
    pub target_modules: Vec<String>,
}

impl LoraHyperparams {
    #[must_use]
    pub fn scaling(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / (self.rank as f32)
        }
    }

    /// Rank-Stabilized LoRA scaling $\alpha / \sqrt{r}$ preventing gradient collapse at higher ranks ($r \ge 32$).
    #[must_use]
    pub fn rslora_scaling(&self) -> f32 {
        if self.rank == 0 {
            0.0
        } else {
            self.alpha / (self.rank as f32).sqrt()
        }
    }

    pub fn validate(&self) -> CoreResult<()> {
        if self.rank == 0 || self.rank > 512 {
            return Err(CoreError::Config("LoRA rank must lie in 1..=512"));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(CoreError::Config("LoRA alpha must be finite and > 0"));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(CoreError::Config("LoRA dropout must lie in [0.0, 1.0)"));
        }
        if self.target_modules.is_empty() {
            return Err(CoreError::Config("LoRA target_modules cannot be empty"));
        }
        Ok(())
    }

    #[must_use]
    pub fn matches_module_path(&self, module_name: &str) -> bool {
        self.target_modules
            .iter()
            .any(|pat| module_name.ends_with(pat) || module_name.contains(pat))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerGradFlowEntry {
    pub param_id: ParamId,
    pub name: String,
    pub num_elements: usize,
    pub weight_trainable: bool,
    /// Critical PEFT invariant: even when `weight_trainable == false` on layer $l$,
    /// `needs_input_activation_grad` MUST be `true` if ANY earlier layer $l' < l$ has a trainable adapter!
    pub needs_input_activation_grad: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FreezeTopologyPlan {
    pub entries: BTreeMap<ParamId, LayerGradFlowEntry>,
    pub trainable_elements: usize,
    pub frozen_elements: usize,
}

impl FreezeTopologyPlan {
    /// Builds an ordered layer freeze plan propagating `needs_input_activation_grad` forward from the
    /// earliest trainable parameter/adapter so backprop never prematurely stops at an upper frozen weight!
    #[must_use]
    pub fn build_sequential(layers: &[(ParamId, String, usize, bool)]) -> Self {
        let mut entries = BTreeMap::new();
        let mut upstream_has_trainable = false;
        let mut trainable_elements = 0_usize;
        let mut frozen_elements = 0_usize;

        for (pid, name, numel, trainable) in layers {
            let needs_in_grad = upstream_has_trainable;
            if *trainable {
                upstream_has_trainable = true;
                trainable_elements += *numel;
            } else {
                frozen_elements += *numel;
            }
            entries.insert(
                *pid,
                LayerGradFlowEntry {
                    param_id: *pid,
                    name: name.clone(),
                    num_elements: *numel,
                    weight_trainable: *trainable,
                    needs_input_activation_grad: needs_in_grad,
                },
            );
        }
        Self {
            entries,
            trainable_elements,
            frozen_elements,
        }
    }

    #[must_use]
    pub fn trainable_fraction(&self) -> f64 {
        let total = self.trainable_elements + self.frozen_elements;
        if total == 0 {
            0.0
        } else {
            (self.trainable_elements as f64) / (total as f64)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn freeze_topology_preserves_input_activation_gradients_across_upper_frozen_base_weights() {
        let cfg = LoraHyperparams {
            rank: 16,
            alpha: 32.0,
            dropout: 0.05,
            target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
        };
        cfg.validate().unwrap();
        assert!((cfg.scaling() - 2.0).abs() < 1e-6);
        assert!((cfg.rslora_scaling() - 8.0).abs() < 1e-6);
        assert!(cfg.matches_module_path("blk.0.attn.q_proj"));
        assert!(!cfg.matches_module_path("blk.0.norm"));

        let plan = FreezeTopologyPlan::build_sequential(&[
            (ParamId(0), "emb.weight".to_string(), 10_000, false),
            (ParamId(1), "blk.0.q_proj.lora_a".to_string(), 512, true),
            (
                ParamId(2),
                "blk.1.ffn.base_weight".to_string(),
                8_192,
                false,
            ),
        ]);
        // Layer 0 has no upstream trainable params -> no input grad needed
        assert!(!plan.entries[&ParamId(0)].needs_input_activation_grad);
        // Layer 2 is frozen, BUT layer 1 is trainable upstream -> MUST propagate `dX` through layer 2!
        assert!(!plan.entries[&ParamId(2)].weight_trainable);
        assert!(plan.entries[&ParamId(2)].needs_input_activation_grad);
        assert!(plan.trainable_fraction() < 0.05);
    }
}
