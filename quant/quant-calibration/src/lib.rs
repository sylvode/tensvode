//! `tensvode-quant-calibration` — Source-clustered 4-split leakage guard (`Q20`), bounded
//! parallel-mergeable streaming moments (`stats.observe.v1`), cold-expert `p90` conservative
//! prior, FP64 full-vocabulary perturbation scoring (`stats.score.v1`, `Q21`), deterministic
//! Cholesky GPTQ (`gptq.fit_block.v1`, `Q54`), and FP64 reverse `LDLQ` error feedback for
//! `IH-4 SWAR`, `OutPair`, and `ScalarSymInt` with end-to-end layer sensitivity (`ldlq.fit_pairs.v1`,
//! `Q76`, DS.6 item 2).

mod exact_acc;
mod fp16;
pub mod gptq;
pub mod ldlq;
mod ldlq_targets;
pub mod sensitivity;
pub mod sink_calibrate;
pub mod splits;
pub mod stats;
mod stats_score;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_fit;

/// Global baseline context window (`1,048,576` tokens / 1M context) used for calibration provenance.
pub const BASELINE_CONTEXT_TOKENS_1M: u64 = 1_048_576;

pub use gptq::{
    GPTQ_FIT_RECIPE_DOMAIN, GptqConfig, GptqFitResult, apply_hessian_damping, cholesky_lower_f64,
    compute_damped_hessian, explicit_quadratic_loss_tr, gptq_fit_block, gptq_fit_from_hessian,
    invert_spd_via_cholesky_f64,
};
pub use ldlq::{
    DownActivationCaptureSpec, DownActivationProvenance, LDLQ_RECIPE_DOMAIN, LdlqConfig,
    LdlqEncodedPayload, LdlqFeedbackMode, LdlqFitResult, LdlqQuantTarget, ModelFamilyQuantProfile,
    capture_down_proj_activations, ldlq_fit_family_projection, ldlq_fit_from_hessian,
    ldlq_fit_pairs, reverse_ldl_factor_f64,
};
pub use sensitivity::{
    EndToEndSensitivityReport, LayerRateAllocation, LayerSensitivityInput, RateCandidateEval,
    SENSITIVITY_REPORT_DOMAIN, collect_end_to_end_layer_sensitivity,
};
pub use sink_calibrate::{
    ATTN_SINK_CALIBRATE_DOMAIN, SinkCalibrationConfig, SinkCalibrationResult, SinkHeadStats,
    calibrate_attention_sinks, fold_head_scales_into_wq_wk,
};
pub use splits::{
    HOLDOUT_EXPOSED_EXIT_CODE, SPLIT_MANIFEST_DOMAIN, SplitManifest, SplitRole, SplitSample,
    guard_calibration_split, holdout_exposed_exit_code, is_forbidden_selection_split,
};
pub use stats::{
    CHANNEL_FOLD_DOMAIN, CHANNEL_MOMENTS_DOMAIN, ChannelFoldGuard, ChannelObserveStats,
    ExpertRouteStats, ExpertSensitivityRecord, ExpertStatStatus, LayerAttributionReport,
    PerturbationScore, STATS_OBSERVE_DOMAIN, StreamingChannelMoments, WeightOrientation,
    apply_cold_expert_p90_prior, attribute_first_exceeded_layer, score_layer_trace_attribution,
    stats_observe_activations, stats_score_layer_perturbation,
    stats_score_layer_perturbation_with_targets, validate_canonical_nk_shape,
    validate_no_zero_loss_cold_experts,
};
pub use tensvode_quant_core::{CancelToken, CoreError, CoreResult, Digest, OpId, QuantErrorCode};
