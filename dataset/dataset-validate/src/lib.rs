//! `tensvode-dataset-validate` — Enforces zero `event_group_id` cross-split leakage and strict
//! chronological holdout separation (`train_ts <= cutoff < test_ts`)

use std::collections::{HashMap, HashSet};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_dataset_core::{DatasetSplit, SecurityTrainingSample};
use tensvode_dataset_manifest::DatasetManifest;

pub fn validate_leakage_free_splits(
    samples: &[SecurityTrainingSample],
    manifest: &DatasetManifest,
) -> CoreResult<()> {
    let mut group_to_split: HashMap<&str, DatasetSplit> = HashMap::new();
    let mut seen_ids: HashSet<u64> = HashSet::new();

    for s in samples {
        if !seen_ids.insert(s.sample_id) {
            return Err(CoreError::Config("duplicate sample_id in dataset"));
        }
        if let Some(&prev_split) = group_to_split.get(s.event_group_id.as_str()) {
            if prev_split != s.split {
                return Err(CoreError::Config(
                    "data leakage detected: same event_group_id spans multiple splits",
                ));
            }
        } else {
            group_to_split.insert(s.event_group_id.as_str(), s.split);
        }

        if s.split == DatasetSplit::Train
            && s.timestamp_epoch_sec > manifest.temporal_cutoff_train_max_sec
        {
            return Err(CoreError::Config(
                "temporal leakage detected: training sample timestamp exceeds temporal cutoff",
            ));
        }
        if s.split == DatasetSplit::TestHoldout
            && s.timestamp_epoch_sec <= manifest.temporal_cutoff_train_max_sec
        {
            return Err(CoreError::Config(
                "temporal leakage detected: test holdout sample does not postdate training cutoff",
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_event_group_and_temporal_split_leakage() {
        let manifest = DatasetManifest {
            dataset_id: "sec-audit-v1".to_string(),
            version: "1.0".to_string(),
            license_spdx: "Apache-2.0".to_string(),
            train_samples: 1,
            val_samples: 0,
            test_samples: 1,
            temporal_cutoff_train_max_sec: 1_700_000_000,
        };
        let leaked = vec![
            SecurityTrainingSample {
                sample_id: 1,
                event_group_id: "incident-42".to_string(),
                timestamp_epoch_sec: 1_690_000_000,
                split: DatasetSplit::Train,
                raw_bytes: b"sshd failed".to_vec(),
                class_label: 1,
                positive_pair_bytes: None,
            },
            SecurityTrainingSample {
                sample_id: 2,
                event_group_id: "incident-42".to_string(), // LEAKED into TestHoldout!
                timestamp_epoch_sec: 1_710_000_000,
                split: DatasetSplit::TestHoldout,
                raw_bytes: b"sshd retry".to_vec(),
                class_label: 1,
                positive_pair_bytes: None,
            },
        ];
        assert!(validate_leakage_free_splits(&leaked, &manifest).is_err());
    }
}
