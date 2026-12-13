//! `tensvode-dataset-core` — Security training sample schema (`SampleUid`, `event_group_id`,
//! temporal split tag, and finite non-negative supervision weights).

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::TokenId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SampleUid(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DatasetSplit {
    Train,
    Validation,
    TestHoldout,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecurityTrainingSample {
    pub sample_id: u64,
    /// Security incident / host session group ID: samples sharing `event_group_id` MUST never cross splits!
    pub event_group_id: String,
    pub timestamp_epoch_sec: u64,
    pub split: DatasetSplit,
    pub raw_bytes: Vec<u8>,
    pub class_label: usize,
    /// Optional positive contrastive pair payload.
    pub positive_pair_bytes: Option<Vec<u8>>,
}

impl SecurityTrainingSample {
    #[must_use]
    pub const fn uid(&self) -> SampleUid {
        SampleUid(self.sample_id)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizedTrainingSample {
    pub sample_id: u64,
    pub input_tokens: Vec<TokenId>,
    /// Target token per position (`None` for prompt/masked/padding slots excluded from loss denominator `D_local`).
    pub loss_targets: Vec<Option<usize>>,
    pub class_label: usize,
}

impl TokenizedTrainingSample {
    #[must_use]
    pub fn valid_target_count(&self) -> usize {
        self.loss_targets.iter().filter(|t| t.is_some()).count()
    }
}

/// Sample wrapper attaching a strictly validated finite non-negative supervision weight $w_i \in [0, \infty)$.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedTokenizedSample {
    pub inner: TokenizedTrainingSample,
    pub supervision_weight: f32,
}

impl WeightedTokenizedSample {
    pub fn try_new(inner: TokenizedTrainingSample, supervision_weight: f32) -> CoreResult<Self> {
        if !supervision_weight.is_finite() || supervision_weight < 0.0 {
            return Err(CoreError::Config(
                "sample supervision_weight must be finite and non-negative",
            ));
        }
        Ok(Self {
            inner,
            supervision_weight,
        })
    }

    #[must_use]
    pub fn weighted_valid_mass(&self) -> f64 {
        (self.inner.valid_target_count() as f64) * f64::from(self.supervision_weight)
    }
}

/// Random-access deterministic training dataset contract.
pub trait IndexedDataset {
    type Item;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn get_at(&self, index: usize) -> CoreResult<Self::Item>;
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn enforces_finite_non_negative_supervision_weight_and_counts_valid_targets() {
        let tok = TokenizedTrainingSample {
            sample_id: 7,
            input_tokens: vec![TokenId(1), TokenId(2), TokenId(3)],
            loss_targets: vec![None, Some(2), Some(3)],
            class_label: 1,
        };
        assert_eq!(tok.valid_target_count(), 2);
        assert!(WeightedTokenizedSample::try_new(tok.clone(), -0.1).is_err());
        assert!(WeightedTokenizedSample::try_new(tok.clone(), f32::NAN).is_err());

        let ws = WeightedTokenizedSample::try_new(tok, 1.5).unwrap();
        assert!((ws.weighted_valid_mass() - 3.0).abs() < 1e-6);
    }
}
