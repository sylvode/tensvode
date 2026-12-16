//! Frozen-base QLoRA & quantized recovery base-source digest guard (`Q37`, §10).
//!
//! Strictly enforces `train_lora_or_sft_direct_on_gguf = unsupported` (refusing bare GGUF
//! training with [`QuantErrorCode::LossyNotAuthorized`], exit 59) and verifies 100% bit-identical
//! SHA-256 invariance of every frozen base weight segment across training steps (failing closed
//! with [`QuantErrorCode::MerkleVerifyFailed`], exit 62, on any base mutation).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use tensvode_quant_core::{CoreError, CoreResult, Digest, QuantErrorCode};
use tensvode_quant_ir::{validate_no_host_path, validate_non_empty_id};

/// Capability policy string recording that bare GGUF direct LoRA/SFT training is unsupported (§10).
pub const TRAIN_LORA_OR_SFT_DIRECT_ON_GGUF: &str = "unsupported";

/// Source artifact classification for recovery / QLoRA base weights (§10, `Q37`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BaseSourceKind {
    /// Source-locked high-precision or official native Safetensors master weights.
    LockedSafetensors,
    /// Cryptographically signed read-only `TVQPACK` base with explicit trainable whitelist.
    SignedTvqpack,
    /// Bare GGUF file: direct LoRA/SFT/recovery training is strictly unsupported (exit 59).
    BareGguf,
}

/// Hard policy gate enforcing `train_lora_or_sft_direct_on_gguf = unsupported` (exit 59).
pub fn guard_base_source_for_training(kind: BaseSourceKind) -> CoreResult<()> {
    if kind == BaseSourceKind::BareGguf {
        return Err(CoreError::quant(
            QuantErrorCode::LossyNotAuthorized,
            "FrozenBaseGuard",
            "train_lora_or_sft_direct_on_gguf = unsupported: bare GGUF base training is strictly refused",
        ));
    }
    Ok(())
}

/// Read-only base digest guard for QLoRA / quantized recovery training (`Q37`, §10).
///
/// Always fails closed on [`BaseSourceKind::BareGguf`] with [`QuantErrorCode::LossyNotAuthorized`]
/// (exit 59) and verifies bit-identical SHA-256 invariance of every frozen base segment after
/// training steps (failing closed with [`QuantErrorCode::MerkleVerifyFailed`], exit 62, on any
/// missing segment or single-bit base mutation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenBaseGuard {
    pub base_source_kind: BaseSourceKind,
    pub frozen_segment_digests: BTreeMap<String, Digest>,
    pub trainable_whitelist: BTreeSet<String>,
}

impl FrozenBaseGuard {
    /// Constructs and validates a [`FrozenBaseGuard`] from precomputed base segment SHA-256 digests.
    pub fn new(
        base_source_kind: BaseSourceKind,
        frozen_segment_digests: BTreeMap<String, Digest>,
        trainable_whitelist: BTreeSet<String>,
    ) -> CoreResult<Self> {
        let guard = Self {
            base_source_kind,
            frozen_segment_digests,
            trainable_whitelist,
        };
        guard.validate()?;
        Ok(guard)
    }

    /// Constructs a [`FrozenBaseGuard`] by hashing raw base weight segments with SHA-256.
    pub fn from_raw_segments<T: AsRef<[u8]>>(
        base_source_kind: BaseSourceKind,
        base_segments: &BTreeMap<String, T>,
        trainable_whitelist: BTreeSet<String>,
    ) -> CoreResult<Self> {
        guard_base_source_for_training(base_source_kind)?;
        let mut digests = BTreeMap::new();
        for (name, bytes) in base_segments {
            digests.insert(name.clone(), Digest::hash_raw(bytes.as_ref()));
        }
        Self::new(base_source_kind, digests, trainable_whitelist)
    }

    /// Re-validates base source policy, identifier hygiene, non-zero digests, and frozen/trainable
    /// disjointness.
    pub fn validate(&self) -> CoreResult<()> {
        guard_base_source_for_training(self.base_source_kind)?;
        if self.frozen_segment_digests.is_empty() {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "FrozenBaseGuard::validate",
                "frozen_segment_digests must be non-empty",
            ));
        }
        for (name, digest) in &self.frozen_segment_digests {
            validate_non_empty_id("FrozenBaseGuard.frozen_segment_digests", name)?;
            validate_no_host_path("FrozenBaseGuard.frozen_segment_digests", name)?;
            if *digest == Digest::zero() {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "FrozenBaseGuard::validate",
                    format!("frozen segment `{name}` has zero SHA-256 digest"),
                ));
            }
        }
        for trainable in &self.trainable_whitelist {
            validate_non_empty_id("FrozenBaseGuard.trainable_whitelist", trainable)?;
            validate_no_host_path("FrozenBaseGuard.trainable_whitelist", trainable)?;
            if self.frozen_segment_digests.contains_key(trainable) {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "FrozenBaseGuard::validate",
                    format!(
                        "parameter `{trainable}` cannot appear in both frozen_segment_digests and trainable_whitelist"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Verifies that `param_name` is explicitly permitted to receive gradient updates.
    pub fn assert_trainable_param(&self, param_name: &str) -> CoreResult<()> {
        guard_base_source_for_training(self.base_source_kind)?;
        if self.frozen_segment_digests.contains_key(param_name) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "FrozenBaseGuard::assert_trainable_param",
                format!("parameter `{param_name}` belongs to frozen base and cannot be trained"),
            ));
        }
        if !self.trainable_whitelist.contains(param_name) {
            return Err(CoreError::quant(
                QuantErrorCode::DomainMismatch,
                "FrozenBaseGuard::assert_trainable_param",
                format!("parameter `{param_name}` is absent from trainable_whitelist"),
            ));
        }
        Ok(())
    }

    /// Verifies that every frozen base segment is present and 100% bit-identical to its recorded
    /// SHA-256 digest after training steps (`MerkleVerifyFailed`, exit 62, on any mutation).
    pub fn verify_base_unchanged<T: AsRef<[u8]>>(
        &self,
        current_segments: &BTreeMap<String, T>,
    ) -> CoreResult<()> {
        self.validate()?;
        for (name, expected) in &self.frozen_segment_digests {
            let Some(bytes) = current_segments.get(name) else {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "FrozenBaseGuard::verify_base_unchanged",
                    format!("frozen base segment `{name}` missing after training step"),
                ));
            };
            let actual = Digest::hash_raw(bytes.as_ref());
            if actual != *expected {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "FrozenBaseGuard::verify_base_unchanged",
                    format!(
                        "frozen base segment `{name}` mutated: expected {expected}, got {actual}"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Precomputed-digest variant of [`Self::verify_base_unchanged`].
    pub fn verify_base_digests_unchanged(
        &self,
        current_digests: &BTreeMap<String, Digest>,
    ) -> CoreResult<()> {
        self.validate()?;
        for (name, expected) in &self.frozen_segment_digests {
            let Some(&actual) = current_digests.get(name) else {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "FrozenBaseGuard::verify_base_digests_unchanged",
                    format!("frozen base segment `{name}` missing from post-step digest map"),
                ));
            };
            if actual != *expected {
                return Err(CoreError::quant(
                    QuantErrorCode::MerkleVerifyFailed,
                    "FrozenBaseGuard::verify_base_digests_unchanged",
                    format!(
                        "frozen base segment `{name}` digest mutated: expected {expected}, got {actual}"
                    ),
                ));
            }
        }
        Ok(())
    }
}
