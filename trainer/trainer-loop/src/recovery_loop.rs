//! Full Recovery & Reload Loop (`A4.09`):
//! supports `R0` (unrecovered baseline), `R1` (short screening on down-proj / router correction),
//! and `R2` (extended whitelist: down-proj, router, optional LoRA/bridge/MTP) with strict frozen-tensor
//! byte-identity checks, dev/protected early stopping, re-pack/re-quantize delivery reload evaluation,
//! and automatic fallback to `R0` if delivery evaluation fails to improve (never substituting float eval!).

use std::collections::BTreeMap;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::ParamId;

/// Recovery training stage (`A4.09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryStage {
    /// Unrecovered baseline (zero training steps; always retained as fallback candidate).
    R0Unrecovered,
    /// Short screening restricted to down-proj and/or router correction.
    R1ShortScreening,
    /// Extended recovery over frozen dev winner whitelist (down-proj, router, optional LoRA/bridge/MTP).
    R2ExtendedRecovery,
}

/// Architectural role of each tensor in a pruned/edited model undergoing recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryTensorRole {
    DownProj,
    RouterCorrection,
    LoraAdapter,
    Bridge,
    MtpHead,
    /// Read-only quantized base payload — MUST remain byte-identical!
    QuantizedBaseWeight,
    /// Read-only frozen stem/attention weight — MUST remain byte-identical!
    FrozenStem,
}

/// Explicit parameter-role whitelist enforced at every step of recovery training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecoveryWhitelist {
    pub allow_down_proj: bool,
    pub allow_router_correction: bool,
    pub allow_lora_adapter: bool,
    pub allow_bridge: bool,
    pub allow_mtp_head: bool,
}

impl RecoveryWhitelist {
    #[must_use]
    pub const fn r0_empty() -> Self {
        Self {
            allow_down_proj: false,
            allow_router_correction: false,
            allow_lora_adapter: false,
            allow_bridge: false,
            allow_mtp_head: false,
        }
    }

    #[must_use]
    pub const fn r1_screening(down_proj: bool, router_correction: bool) -> Self {
        Self {
            allow_down_proj: down_proj,
            allow_router_correction: router_correction,
            allow_lora_adapter: false,
            allow_bridge: false,
            allow_mtp_head: false,
        }
    }

    #[must_use]
    pub const fn r2_extended(lora: bool, bridge: bool, mtp: bool) -> Self {
        Self {
            allow_down_proj: true,
            allow_router_correction: true,
            allow_lora_adapter: lora,
            allow_bridge: bridge,
            allow_mtp_head: mtp,
        }
    }

    #[must_use]
    pub const fn allows(&self, role: RecoveryTensorRole) -> bool {
        match role {
            RecoveryTensorRole::DownProj => self.allow_down_proj,
            RecoveryTensorRole::RouterCorrection => self.allow_router_correction,
            RecoveryTensorRole::LoraAdapter => self.allow_lora_adapter,
            RecoveryTensorRole::Bridge => self.allow_bridge,
            RecoveryTensorRole::MtpHead => self.allow_mtp_head,
            RecoveryTensorRole::QuantizedBaseWeight | RecoveryTensorRole::FrozenStem => false,
        }
    }
}

/// Delivery quantization & packing target used for independent reload evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryQuantFormat {
    /// Symmetric per-tensor Q8_0-style 8-bit integer packing with FP32 scale.
    Int8Symmetric,
    /// Symmetric 4-bit Q4_0-style group-4 packing with FP32 scale per block.
    Int4Block4,
    /// Unquantized FP32 delivery (exact copy).
    Fp32Reference,
}

/// Quantized/repacked delivery payload produced from FP32 training weights and reloaded independently.
#[derive(Clone, Debug, PartialEq)]
pub struct RepackedDeliveryArtifact {
    pub format: DeliveryQuantFormat,
    pub content_tag: u64,
    pub reloaded_weights: BTreeMap<ParamId, Vec<f32>>,
}

/// Re-packs and re-quantizes weights into the target delivery format, then decodes/reloads them
/// so delivery evaluation reflects genuine quantization/repack distortion!
pub fn repack_and_reload_delivery(
    weights: &BTreeMap<ParamId, Vec<f32>>,
    format: DeliveryQuantFormat,
) -> CoreResult<RepackedDeliveryArtifact> {
    let mut reloaded = BTreeMap::new();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for (&pid, vals) in weights {
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NumericalFault(
                "non-finite weight cannot be repacked for delivery",
            ));
        }
        let decoded = match format {
            DeliveryQuantFormat::Fp32Reference => vals.clone(),
            DeliveryQuantFormat::Int8Symmetric => quant_dequant_symmetric(vals, 127.0, vals.len().max(1)),
            DeliveryQuantFormat::Int4Block4 => quant_dequant_symmetric(vals, 7.0, 4),
        };
        for &v in &decoded {
            for b in v.to_bits().to_le_bytes() {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        reloaded.insert(pid, decoded);
    }
    Ok(RepackedDeliveryArtifact {
        format,
        content_tag: hash,
        reloaded_weights: reloaded,
    })
}

fn quant_dequant_symmetric(vals: &[f32], qmax: f32, block_size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(vals.len());
    for block in vals.chunks(block_size.max(1)) {
        let max_abs = block.iter().fold(0.0_f32, |a, &v| a.max(v.abs()));
        if max_abs == 0.0 {
            out.extend(std::iter::repeat_n(0.0_f32, block.len()));
            continue;
        }
        let scale = max_abs / qmax;
        for &v in block {
            let q = (v / scale).round().clamp(-qmax, qmax);
            out.push(q * scale);
        }
    }
    out
}

/// Evaluation receipt distinguishing reloaded delivery metrics from training float-only metrics!
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryEvalReceipt {
    pub stage: RecoveryStage,
    /// MUST be `true` for candidate selection; float-only evals (`false`) are strictly rejected!
    pub is_reloaded_delivery_eval: bool,
    pub delivery_format: DeliveryQuantFormat,
    pub delivery_content_tag: u64,
    pub dev_kl_to_teacher: f64,
    pub protected_domain_loss: f64,
}

/// Selects between `R0` and a recovered candidate strictly on RELOADED delivery evaluation!
/// Rejects float-only substitution (`is_reloaded_delivery_eval == false`) and falls back to `R0`
/// if delivery KL does not improve or protected domain violates `max_protected_loss`!
pub fn select_recovery_candidate_on_delivery(
    r0_delivery: &RecoveryEvalReceipt,
    candidate_delivery: &RecoveryEvalReceipt,
    max_protected_loss: f64,
    min_improvement_eps: f64,
) -> CoreResult<(RecoveryStage, bool)> {
    if !r0_delivery.is_reloaded_delivery_eval || !candidate_delivery.is_reloaded_delivery_eval {
        return Err(CoreError::Config(
            "float-only evaluation cannot substitute for reloaded delivery evaluation",
        ));
    }
    if r0_delivery.delivery_format != candidate_delivery.delivery_format {
        return Err(CoreError::Config(
            "R0 and candidate must be evaluated in the same delivery format",
        ));
    }
    if !candidate_delivery.dev_kl_to_teacher.is_finite()
        || !candidate_delivery.protected_domain_loss.is_finite()
    {
        return Ok((RecoveryStage::R0Unrecovered, true));
    }
    let protected_ok = candidate_delivery.protected_domain_loss <= max_protected_loss;
    let improved = candidate_delivery.dev_kl_to_teacher + min_improvement_eps
        < r0_delivery.dev_kl_to_teacher;
    if protected_ok && improved {
        Ok((candidate_delivery.stage, false))
    } else {
        Ok((RecoveryStage::R0Unrecovered, true))
    }
}

/// Complete report returned by [`RecoveryTrainer::run_recovery_and_reload`].
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryRunOutcome {
    pub requested_stage: RecoveryStage,
    pub selected_stage: RecoveryStage,
    pub fell_back_to_r0: bool,
    pub steps_executed: usize,
    pub early_stop_reason: Option<&'static str>,
    pub teacher_self_loss: f64,
    pub r0_delivery_eval: RecoveryEvalReceipt,
    pub candidate_float_eval: RecoveryEvalReceipt,
    pub candidate_delivery_eval: RecoveryEvalReceipt,
    pub selected_weights: BTreeMap<ParamId, Vec<f32>>,
}

/// Recovery trainer enforcing whitelist immutability, dev/protected early stopping,
/// delivery repack-and-reload evaluation, and automatic `R0` fallback (`A4.09`).
#[derive(Clone, Debug)]
pub struct RecoveryTrainer {
    pub stage: RecoveryStage,
    pub whitelist: RecoveryWhitelist,
    pub delivery_format: DeliveryQuantFormat,
    pub max_protected_loss: f64,
    pub early_stop_patience: usize,
    pub lr: f32,
    pub max_steps: usize,
}

impl RecoveryTrainer {
    /// Runs recovery training from `r0_weights` toward `teacher_target` on `dev_inputs` and
    /// `protected_inputs`, verifying byte-identical frozen tensors at every step, repacking/reloading
    /// the delivery artifact, comparing `R0` vs candidate vs teacher, and falling back to `R0` on degradation.
    #[allow(clippy::too_many_arguments)]
    pub fn run_recovery_and_reload(
        &self,
        r0_weights: &BTreeMap<ParamId, Vec<f32>>,
        roles: &BTreeMap<ParamId, RecoveryTensorRole>,
        teacher_weights: &BTreeMap<ParamId, Vec<f32>>,
        dev_inputs: &[Vec<f32>],
        protected_inputs: &[Vec<f32>],
        gradient_sign_override: f32,
    ) -> CoreResult<RecoveryRunOutcome> {
        if dev_inputs.is_empty() || protected_inputs.is_empty() {
            return Err(CoreError::Config(
                "RecoveryTrainer requires non-empty dev and protected inputs",
            ));
        }
        for pid in r0_weights.keys() {
            if !roles.contains_key(pid) || !teacher_weights.contains_key(pid) {
                return Err(CoreError::InvalidLayout(
                    "RecoveryTrainer role/teacher map missing ParamId",
                ));
            }
        }
        if self.stage == RecoveryStage::R1ShortScreening
            && (self.whitelist.allow_lora_adapter
                || self.whitelist.allow_bridge
                || self.whitelist.allow_mtp_head)
        {
            return Err(CoreError::Config(
                "R1ShortScreening whitelist permits only down_proj and/or router_correction",
            ));
        }

        // Snapshot frozen tensors (anything NOT allowed by whitelist) for byte-exact enforcement!
        let frozen_snapshots: BTreeMap<ParamId, Vec<u32>> = r0_weights
            .iter()
            .filter(|(pid, _)| !self.whitelist.allows(roles[pid]))
            .map(|(&pid, w)| (pid, w.iter().map(|v| v.to_bits()).collect()))
            .collect();

        let eval_weights = |w: &BTreeMap<ParamId, Vec<f32>>,
                            inputs: &[Vec<f32>]|
         -> CoreResult<f64> {
            let mut sum = 0.0_f64;
            for x in inputs {
                let y_s = eval_linear_sum(w, x)?;
                let y_t = eval_linear_sum(teacher_weights, x)?;
                let d = y_s - y_t;
                sum += d * d;
            }
            Ok(sum / (inputs.len() as f64))
        };

        // 1. Evaluate R0 in RELOADED delivery format!
        let r0_repacked = repack_and_reload_delivery(r0_weights, self.delivery_format)?;
        let r0_delivery_eval = RecoveryEvalReceipt {
            stage: RecoveryStage::R0Unrecovered,
            is_reloaded_delivery_eval: true,
            delivery_format: self.delivery_format,
            delivery_content_tag: r0_repacked.content_tag,
            dev_kl_to_teacher: eval_weights(&r0_repacked.reloaded_weights, dev_inputs)?,
            protected_domain_loss: eval_weights(&r0_repacked.reloaded_weights, protected_inputs)?,
        };
        let teacher_self_loss = eval_weights(teacher_weights, dev_inputs)?;

        // 2. Run whitelisted recovery steps with early stopping & frozen byte-identity checks!
        let mut working = r0_weights.clone();
        let mut best_dev = eval_weights(&working, dev_inputs)?;
        let mut best_weights = working.clone();
        let mut stale_steps = 0_usize;
        let mut steps_executed = 0_usize;
        let mut early_stop_reason = None;

        if self.stage != RecoveryStage::R0Unrecovered {
            for _step in 0..self.max_steps {
                steps_executed += 1;
                // Compute analytical gradients ONLY for whitelisted roles
                let mut grads: BTreeMap<ParamId, Vec<f32>> = BTreeMap::new();
                for (&pid, w) in &working {
                    if !self.whitelist.allows(roles[&pid]) {
                        continue;
                    }
                    let mut g = vec![0.0_f32; w.len()];
                    let inv_n = 2.0_f32 / (dev_inputs.len() as f32);
                    for x in dev_inputs {
                        let diff = (eval_linear_sum(&working, x)?
                            - eval_linear_sum(teacher_weights, x)?)
                            as f32;
                        for (i, slot) in g.iter_mut().enumerate() {
                            let xi = x[i % x.len()];
                            *slot += inv_n * diff * xi * gradient_sign_override;
                        }
                    }
                    grads.insert(pid, g);
                }
                for (pid, g) in grads {
                    let w = working.get_mut(&pid).ok_or(CoreError::InvalidLayout("missing w"))?;
                    for (wi, &gi) in w.iter_mut().zip(&g) {
                        *wi -= self.lr * gi;
                    }
                }
                // Strict byte-identical check on EVERY frozen tensor after every step!
                for (&pid, expected_bits) in &frozen_snapshots {
                    let cur_bits: Vec<u32> = working[&pid].iter().map(|v| v.to_bits()).collect();
                    if cur_bits != *expected_bits {
                        return Err(CoreError::NumericalFault(
                            "whitelist violation: frozen tensor mutated during recovery",
                        ));
                    }
                }

                let cur_dev = eval_weights(&working, dev_inputs)?;
                let cur_prot = eval_weights(&working, protected_inputs)?;
                if cur_prot > self.max_protected_loss {
                    early_stop_reason = Some("protected_domain_violation");
                    break;
                }
                if cur_dev + 1e-9 < best_dev {
                    best_dev = cur_dev;
                    best_weights = working.clone();
                    stale_steps = 0;
                } else {
                    stale_steps += 1;
                    if stale_steps >= self.early_stop_patience {
                        early_stop_reason = Some("dev_patience_exhausted");
                        break;
                    }
                }
            }
        }

        // 3. Record float-only diagnostic eval (NEVER used for selection!)
        let candidate_float_eval = RecoveryEvalReceipt {
            stage: self.stage,
            is_reloaded_delivery_eval: false,
            delivery_format: DeliveryQuantFormat::Fp32Reference,
            delivery_content_tag: 0,
            dev_kl_to_teacher: eval_weights(&best_weights, dev_inputs)?,
            protected_domain_loss: eval_weights(&best_weights, protected_inputs)?,
        };

        // 4. Repack, re-quantize, reload, and evaluate in delivery format!
        let cand_repacked = repack_and_reload_delivery(&best_weights, self.delivery_format)?;
        let candidate_delivery_eval = RecoveryEvalReceipt {
            stage: self.stage,
            is_reloaded_delivery_eval: true,
            delivery_format: self.delivery_format,
            delivery_content_tag: cand_repacked.content_tag,
            dev_kl_to_teacher: eval_weights(&cand_repacked.reloaded_weights, dev_inputs)?,
            protected_domain_loss: eval_weights(&cand_repacked.reloaded_weights, protected_inputs)?,
        };

        // 5. Select strictly on reloaded delivery evaluation (auto-fallback to R0 on failure!).
        let (selected_stage, fell_back_to_r0) = select_recovery_candidate_on_delivery(
            &r0_delivery_eval,
            &candidate_delivery_eval,
            self.max_protected_loss,
            1e-6,
        )?;
        let selected_weights = if fell_back_to_r0 {
            r0_repacked.reloaded_weights
        } else {
            cand_repacked.reloaded_weights
        };

        Ok(RecoveryRunOutcome {
            requested_stage: self.stage,
            selected_stage,
            fell_back_to_r0,
            steps_executed,
            early_stop_reason,
            teacher_self_loss,
            r0_delivery_eval,
            candidate_float_eval,
            candidate_delivery_eval,
            selected_weights,
        })
    }
}

fn eval_linear_sum(weights: &BTreeMap<ParamId, Vec<f32>>, x: &[f32]) -> CoreResult<f64> {
    if x.is_empty() {
        return Err(CoreError::InvalidLayout("empty input vector"));
    }
    let mut acc = 0.0_f64;
    for w in weights.values() {
        for (i, &wi) in w.iter().enumerate() {
            acc += f64::from(wi) * f64::from(x[i % x.len()]);
        }
    }
    Ok(acc)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    type RecoveryFixture = (
        BTreeMap<ParamId, Vec<f32>>,
        BTreeMap<ParamId, RecoveryTensorRole>,
        BTreeMap<ParamId, Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
    );

    fn fixture_recovery_problem() -> RecoveryFixture {
        let p_base = ParamId(0);
        let p_stem = ParamId(1);
        let p_down = ParamId(2);
        let p_router = ParamId(3);
        let p_bridge = ParamId(4);

        let teacher = BTreeMap::from([
            (p_base, vec![0.5_f32, -0.3, 0.4, 0.2]),
            (p_stem, vec![0.2_f32, 0.4, -0.1, 0.3]),
            (p_down, vec![0.6_f32, -0.5, 0.7, -0.2]),
            (p_router, vec![0.3_f32, 0.2, -0.4, 0.5]),
            (p_bridge, vec![0.1_f32, -0.2, 0.3, 0.1]),
        ]);
        // Pruned R0 model has damaged down_proj & router weights, intact quantized base/stem
        let r0 = BTreeMap::from([
            (p_base, teacher[&p_base].clone()),
            (p_stem, teacher[&p_stem].clone()),
            (p_down, vec![0.0_f32, 0.0, 0.0, 0.0]),
            (p_router, vec![0.0_f32, 0.0, 0.0, 0.0]),
            (p_bridge, vec![0.0_f32, 0.0, 0.0, 0.0]),
        ]);
        let roles = BTreeMap::from([
            (p_base, RecoveryTensorRole::QuantizedBaseWeight),
            (p_stem, RecoveryTensorRole::FrozenStem),
            (p_down, RecoveryTensorRole::DownProj),
            (p_router, RecoveryTensorRole::RouterCorrection),
            (p_bridge, RecoveryTensorRole::Bridge),
        ]);
        let dev = vec![
            vec![1.0, 0.2, -0.5, 0.8],
            vec![-0.4, 0.9, 0.3, -0.2],
            vec![0.6, -0.7, 0.5, 0.4],
            vec![-0.3, -0.2, 0.9, 0.6],
        ];
        let prot = vec![
            vec![0.5, 0.5, -0.3, 0.2],
            vec![-0.2, 0.6, 0.4, -0.5],
        ];
        (r0, roles, teacher, dev, prot)
    }

    #[test]
    fn t_a4_09_pos() {
        let (r0, roles, teacher, dev, prot) = fixture_recovery_problem();
        let trainer = RecoveryTrainer {
            stage: RecoveryStage::R2ExtendedRecovery,
            whitelist: RecoveryWhitelist::r2_extended(false, true, false),
            delivery_format: DeliveryQuantFormat::Int8Symmetric,
            max_protected_loss: 1.0,
            early_stop_patience: 10,
            lr: 0.08,
            max_steps: 40,
        };
        let out = trainer
            .run_recovery_and_reload(&r0, &roles, &teacher, &dev, &prot, 1.0)
            .unwrap();

        assert_eq!(out.selected_stage, RecoveryStage::R2ExtendedRecovery);
        assert!(!out.fell_back_to_r0);
        assert!(out.candidate_delivery_eval.is_reloaded_delivery_eval);
        assert!(out.r0_delivery_eval.is_reloaded_delivery_eval);
        assert_eq!(out.teacher_self_loss, 0.0);
        assert!(
            out.candidate_delivery_eval.dev_kl_to_teacher
                < out.r0_delivery_eval.dev_kl_to_teacher * 0.2
        );
        // Frozen tensors remained byte-identical in delivery format compared to R0 delivery!
        let r0_deliv = repack_and_reload_delivery(&r0, DeliveryQuantFormat::Int8Symmetric).unwrap();
        assert_eq!(out.selected_weights[&ParamId(0)], r0_deliv.reloaded_weights[&ParamId(0)]);
        assert_eq!(out.selected_weights[&ParamId(1)], r0_deliv.reloaded_weights[&ParamId(1)]);
    }

    #[test]
    fn t_a4_09_neg() {
        let (r0, roles, teacher, dev, prot) = fixture_recovery_problem();

        // 1. Degrading recovery (wrong sign / bad update) MUST automatically fall back to R0!
        let bad_trainer = RecoveryTrainer {
            stage: RecoveryStage::R2ExtendedRecovery,
            whitelist: RecoveryWhitelist::r2_extended(false, true, false),
            delivery_format: DeliveryQuantFormat::Int4Block4,
            max_protected_loss: 0.5,
            early_stop_patience: 3,
            lr: 0.25,
            max_steps: 10,
        };
        let out = bad_trainer
            .run_recovery_and_reload(&r0, &roles, &teacher, &dev, &prot, -1.0)
            .unwrap();
        assert_eq!(out.selected_stage, RecoveryStage::R0Unrecovered);
        assert!(out.fell_back_to_r0);
        assert!(out.early_stop_reason.is_some());

        // 2. Float-only evaluation CANNOT substitute for reloaded delivery evaluation!
        assert!(select_recovery_candidate_on_delivery(
            &out.r0_delivery_eval,
            &out.candidate_float_eval, // is_reloaded_delivery_eval == false!
            10.0,
            1e-6,
        ).is_err());

        // 3. R1 screening rejects unauthorized extended whitelist (e.g. LoRA/bridge)
        let bad_r1 = RecoveryTrainer {
            stage: RecoveryStage::R1ShortScreening,
            whitelist: RecoveryWhitelist::r2_extended(true, true, false),
            delivery_format: DeliveryQuantFormat::Int8Symmetric,
            max_protected_loss: 1.0,
            early_stop_patience: 5,
            lr: 0.05,
            max_steps: 5,
        };
        assert!(bad_r1
            .run_recovery_and_reload(&r0, &roles, &teacher, &dev, &prot, 1.0)
            .is_err());
    }
}
