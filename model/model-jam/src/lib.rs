//! `tensvode-model-jam` — Standalone native Rust `JAM-LIBERO-Small` causal world/policy predictor
//! (`tv-jam-predictor/v1`), pure-Rust restricted PyTorch `.ckpt` decomposition, analytical input
//! & attention-LoRA backward pass, and `tv-jev-jam-composite/v1` parallel residual bridge for JEV.

pub mod composite_release;
pub mod full_adjoints;
pub mod jam_bundle;
pub mod jam_ckpt_parser;
pub mod jam_lora_backward;
pub mod jam_predictor;
pub mod jam_schema;

pub use composite_release::{
    CompositeCalibrationDoc, CompositeProvenanceDoc, CompositeReleaseManifest, JamAdapterGradients,
    JamCompositeAdapterWeights, JamResidualPredictor, load_composite_release_strict,
    publish_composite_release_atomic, resolve_composite_release_dir,
    rollback_composite_release_atomic, run_fixed_composite_candidate_probe,
};
pub use full_adjoints::{JamWindowBackwardInput, JamWindowBackwardOutput};
pub use jam_bundle::{
    JamBundleVerifyReceipt, JamStandaloneBundle, PREDICTOR_MANIFEST_FILE,
    PREDICTOR_SAFETENSORS_FILE, PREDICTOR_TENSOR_INDEX_FILE,
    encode_canonical_predictor_safetensors, materialize_jam_predictor_from_source,
    materialize_jam_predictor_from_source_with_profile, validate_bundle_member_no_symlink,
    verify_jam_predictor_bundle, verify_safetensors_payload_equivalence,
    write_jam_predictor_bundle_atomic,
};
pub use jam_ckpt_parser::{
    ExtractedJamPredictorPayload, ParsedJamCheckpoint, ParsedTorchTensorRef, StorageDType,
    extract_jam_predictor_from_ckpt, extract_jam_predictor_from_ckpt_with_profile,
    inspect_jam_pytorch_ckpt, inspect_jam_pytorch_ckpt_with_profile,
    verify_parent_ema_reconstruction,
};
pub use jam_lora_backward::{
    JAM_LORA_SITES, JamAttentionLora, JamLoraGradients, JamLoraSiteWeights, JamWorldBackwardResult,
};
pub use jam_predictor::{
    JamDeviceBackend, JamExecutionReceipt, JamLayerWeights, JamPolicyOutput, JamPolicySlidingCache,
    JamSharedCausalPredictor, JamWorldCondition, JamWorldOutput,
};
pub use jam_schema::{
    JAM_LICENSE_NOTE, JAM_MODEL_CARD_URL, JAM_ROBOTWIN_LICENSE_NOTE, JAM_ROBOTWIN_MODEL_CARD_URL,
    JamActionNormBounds, JamPredictorConfig, JamPredictorManifest, JamTensorIndexEntry,
    PINNED_JAM_CKPT_BYTES, PINNED_JAM_CKPT_SHA256, PINNED_JAM_CODE_REPO, PINNED_JAM_CODE_REVISION,
    PINNED_JAM_EMA_TOTAL_TENSORS, PINNED_JAM_FORMAT_VERSION,
    PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_BYTES,
    PINNED_JAM_PREDICTOR_CANONICAL_SAFETENSORS_SHA256, PINNED_JAM_PREDICTOR_RAW_BYTES,
    PINNED_JAM_PREDICTOR_TENSOR_COUNT, PINNED_JAM_PREDICTOR_TOTAL_ELEMENTS, PINNED_JAM_PROFILE_ID,
    PINNED_JAM_PROFILES, PINNED_JAM_ROBOTWIN_ACTION_PREFIX_VERSION, PINNED_JAM_ROBOTWIN_CKPT_BYTES,
    PINNED_JAM_ROBOTWIN_CKPT_SHA256, PINNED_JAM_ROBOTWIN_EMA_TOTAL_TENSORS,
    PINNED_JAM_ROBOTWIN_PREDICTOR_CANONICAL_SAFETENSORS_BYTES,
    PINNED_JAM_ROBOTWIN_PREDICTOR_CANONICAL_SAFETENSORS_SHA256,
    PINNED_JAM_ROBOTWIN_PREDICTOR_RAW_BYTES, PINNED_JAM_ROBOTWIN_PREDICTOR_TENSOR_COUNT,
    PINNED_JAM_ROBOTWIN_PREDICTOR_TOTAL_ELEMENTS, PINNED_JAM_ROBOTWIN_PROFILE_ID,
    PINNED_JAM_ROBOTWIN_WEIGHTS_REPO, PINNED_JAM_ROBOTWIN_WEIGHTS_REVISION,
    PINNED_JAM_WEIGHTS_REPO, PINNED_JAM_WEIGHTS_REVISION, PinnedJamProfileSpec, erf_f64,
    expected_predictor_tensor_specs, gelu_exact_f64, gelu_exact_grad_f64,
    lookup_pinned_jam_profile, lookup_pinned_jam_profile_by_ckpt, silu_f64, silu_grad_f64,
};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod jam_verification_tests;
