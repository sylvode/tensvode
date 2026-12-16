//! `tensvode-quant-recovery` — Zero-folding-drift grouped FP16-scale QAT (`qat.fake_quant.v1`,
//! `qat.ste.v1`, `Q37`), frozen-base QLoRA & bare-GGUF training guards, transform-domain low-rank
//! error correction fitting (`correction.fit.v1`, `Q55`), four-arm subprocess disk-reload
//! evaluation (`recovery.compare.v1`, `Q39`), and A → B modular supernet handoff
//! (`AHandoffManifest`, `Q41`).

pub mod correction;
pub mod frozen_base;
pub mod handoff;
pub mod qat;
pub mod reload_eval;

#[cfg(test)]
mod test_fixtures;
#[cfg(test)]
mod tests;

pub use correction::{CorrectionFitStats, LowRankCorrection, correction_fit_svd_or_power_iter};
pub use frozen_base::{
    BaseSourceKind, FrozenBaseGuard, TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF,
    guard_base_source_for_training,
};
pub use handoff::{
    AHandoffManifest, ApprovedVariantEntry, HANDOFF_MANIFEST_DOMAIN, HANDOFF_SCHEMA_V1,
    SUBNET_BINDING_DOMAIN, extract_standalone_subnet_package,
    verify_standalone_subnet_without_parent,
};
pub use qat::{
    QAT_DISCRETE_CODES_DOMAIN, QatForwardSaved, QatGroupConfig, QatSteGrads, qat_fake_quant,
    qat_fake_quant_with_frozen_codes, qat_fake_quant_with_scales, qat_ste_backward,
    qat_ste_backward_cancellable,
};
pub use reload_eval::{
    ArmEvalReceipt, RECOVERY_COMPARE_DOMAIN, RecoveryArmKind, RecoveryComparisonReport,
    ReloadSourceKind, compare_four_arms, compute_mean_nll_f64, evaluate_reloaded_logits_vs_master,
};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};
