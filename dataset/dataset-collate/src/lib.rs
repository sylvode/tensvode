//! `tensvode-dataset-collate` — Dynamic padded & zero-padding `RaggedBatchDesc` micro-batch
//! collation with exact `local_valid_tokens` (`D_local`) and finite supervision weight vectors.

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_shape::RaggedBatchDesc;
use tensvode_core_types::TokenId;
use tensvode_dataset_core::{TokenizedTrainingSample, WeightedTokenizedSample};

#[derive(Clone, Debug)]
pub struct CollatedBatch {
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub padded_inputs: Vec<TokenId>,
    pub flat_targets: Vec<Option<usize>>,
    pub class_labels: Vec<usize>,
    pub local_valid_tokens: usize,
}

#[must_use]
pub fn collate_padded_batch(
    samples: &[TokenizedTrainingSample],
    pad_token: TokenId,
) -> CollatedBatch {
    let bsz = samples.len();
    let max_len = samples
        .iter()
        .map(|s| s.input_tokens.len())
        .max()
        .unwrap_or(0);
    let mut padded_inputs = Vec::with_capacity(bsz * max_len);
    let mut flat_targets = Vec::with_capacity(bsz * max_len);
    let mut class_labels = Vec::with_capacity(bsz);
    let mut valid = 0_usize;

    for s in samples {
        class_labels.push(s.class_label);
        for pos in 0..max_len {
            if pos < s.input_tokens.len() {
                padded_inputs.push(s.input_tokens[pos]);
                let t = s.loss_targets[pos];
                if t.is_some() {
                    valid += 1;
                }
                flat_targets.push(t);
            } else {
                padded_inputs.push(pad_token);
                flat_targets.push(None);
            }
        }
    }

    CollatedBatch {
        batch_size: bsz,
        max_seq_len: max_len,
        padded_inputs,
        flat_targets,
        class_labels,
        local_valid_tokens: valid,
    }
}

/// Zero-padding ragged micro-batch uniting `RaggedBatchDesc` with per-token supervision weights
/// and exact `weighted_valid_denominator` for distributed global-denominator loss reduction.
#[derive(Clone, Debug)]
pub struct RaggedWeightedBatch {
    pub ragged_desc: RaggedBatchDesc,
    pub packed_tokens: Vec<TokenId>,
    pub packed_targets: Vec<Option<usize>>,
    pub token_weights: Vec<f32>,
    pub class_labels: Vec<usize>,
    pub local_valid_tokens: usize,
    pub weighted_valid_denominator: f64,
}

pub fn collate_ragged_weighted_batch(
    batch_version: u64,
    samples: &[WeightedTokenizedSample],
    max_context_window: u32,
) -> CoreResult<RaggedWeightedBatch> {
    if samples.is_empty() {
        return Err(CoreError::InvalidLayout(
            "cannot build RaggedWeightedBatch from empty sample slice",
        ));
    }
    let mut seq_lengths = Vec::with_capacity(samples.len());
    let mut seq_starts = Vec::with_capacity(samples.len());
    let mut packed_tokens = Vec::new();
    let mut packed_targets = Vec::new();
    let mut token_weights = Vec::new();
    let mut class_labels = Vec::with_capacity(samples.len());
    let mut valid_count = 0_usize;
    let mut weighted_denom = 0.0_f64;

    for ws in samples {
        let len = ws.inner.input_tokens.len();
        if len == 0 || len != ws.inner.loss_targets.len() {
            return Err(CoreError::InvalidLayout(
                "invalid empty or mismatched sample in collate_ragged_weighted_batch",
            ));
        }
        let len_u32 = u32::try_from(len)
            .map_err(|_| CoreError::InvalidLayout("sequence length u32 overflow"))?;
        seq_lengths.push(len_u32);
        seq_starts.push(0_u32);
        class_labels.push(ws.inner.class_label);

        for pos in 0..len {
            packed_tokens.push(ws.inner.input_tokens[pos]);
            let tgt = ws.inner.loss_targets[pos];
            packed_targets.push(tgt);
            if tgt.is_some() {
                valid_count += 1;
                token_weights.push(ws.supervision_weight);
                weighted_denom += f64::from(ws.supervision_weight);
            } else {
                token_weights.push(0.0);
            }
        }
    }

    let ragged_desc = RaggedBatchDesc::validate_new(
        batch_version,
        &seq_lengths,
        seq_starts,
        max_context_window,
        true,
    )?;

    Ok(RaggedWeightedBatch {
        ragged_desc,
        packed_tokens,
        packed_targets,
        token_weights,
        class_labels,
        local_valid_tokens: valid_count,
        weighted_valid_denominator: weighted_denom,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn ragged_weighted_collation_builds_valid_descriptor_and_exact_weighted_denominator() {
        let s1 = WeightedTokenizedSample::try_new(
            TokenizedTrainingSample {
                sample_id: 1,
                input_tokens: vec![TokenId(4), TokenId(5)],
                loss_targets: vec![None, Some(5)],
                class_label: 0,
            },
            2.0,
        )
        .unwrap();
        let s2 = WeightedTokenizedSample::try_new(
            TokenizedTrainingSample {
                sample_id: 2,
                input_tokens: vec![TokenId(7), TokenId(8), TokenId(9)],
                loss_targets: vec![Some(8), Some(9), None],
                class_label: 1,
            },
            0.5,
        )
        .unwrap();
        let batch = collate_ragged_weighted_batch(1, &[s1, s2], 128).unwrap();
        assert_eq!(batch.ragged_desc.cu_seqlens, vec![0, 2, 5]);
        assert_eq!(batch.local_valid_tokens, 3);
        // 1 * 2.0 + 2 * 0.5 = 3.0
        assert!((batch.weighted_valid_denominator - 3.0).abs() < 1e-9);
    }
}
