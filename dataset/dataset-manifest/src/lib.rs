//! `tensvode-dataset-manifest` — Dataset provenance, SPDX license audit, shard digest verification,
//! and temporal/event/host cluster boundary metadata.

use tensvode_core_error::{CoreError, CoreResult};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitGroupingRule {
    IncidentEventGroup,
    HostSessionCluster,
    MalwareCampaignFamily,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardIntegrityEntry {
    pub shard_name: String,
    pub row_count: usize,
    pub fnv1a_digest_hex: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetManifest {
    pub dataset_id: String,
    pub version: String,
    pub license_spdx: String,
    pub train_samples: usize,
    pub val_samples: usize,
    pub test_samples: usize,
    pub temporal_cutoff_train_max_sec: u64,
}

impl DatasetManifest {
    #[must_use]
    pub const fn total_declared_samples(&self) -> usize {
        self.train_samples + self.val_samples + self.test_samples
    }

    pub fn validate_provenance(&self) -> CoreResult<()> {
        if self.dataset_id.trim().is_empty()
            || self.version.trim().is_empty()
            || self.license_spdx.trim().is_empty()
        {
            return Err(CoreError::Config(
                "dataset manifest requires non-empty dataset_id, version, and license_spdx",
            ));
        }
        if self.train_samples == 0 {
            return Err(CoreError::Config(
                "dataset manifest requires train_samples >= 1",
            ));
        }
        if self.temporal_cutoff_train_max_sec == 0 {
            return Err(CoreError::Config(
                "dataset manifest requires explicit positive temporal_cutoff_train_max_sec",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn to_kv_manifest_text(&self, grouping: SplitGroupingRule) -> String {
        let group_str = match grouping {
            SplitGroupingRule::IncidentEventGroup => "event_group",
            SplitGroupingRule::HostSessionCluster => "host_cluster",
            SplitGroupingRule::MalwareCampaignFamily => "campaign_family",
        };
        format!(
            "dataset_id={}\nversion={}\nlicense_spdx={}\ntrain_samples={}\nval_samples={}\ntest_samples={}\ntemporal_cutoff_train_max_sec={}\ngrouping_rule={}\n",
            self.dataset_id,
            self.version,
            self.license_spdx,
            self.train_samples,
            self.val_samples,
            self.test_samples,
            self.temporal_cutoff_train_max_sec,
            group_str
        )
    }

    pub fn parse_kv_manifest_text(text: &str) -> CoreResult<(Self, SplitGroupingRule)> {
        let mut dataset_id = String::new();
        let mut version = String::new();
        let mut license_spdx = String::new();
        let mut train_samples = 0_usize;
        let mut val_samples = 0_usize;
        let mut test_samples = 0_usize;
        let mut cutoff = 0_u64;
        let mut rule = SplitGroupingRule::IncidentEventGroup;

        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                return Err(CoreError::Config(
                    "invalid key=value line in DatasetManifest",
                ));
            };
            match k.trim() {
                "dataset_id" => dataset_id = v.trim().to_string(),
                "version" => version = v.trim().to_string(),
                "license_spdx" => license_spdx = v.trim().to_string(),
                "train_samples" => {
                    train_samples = v
                        .trim()
                        .parse()
                        .map_err(|_| CoreError::Config("bad train_samples"))?;
                }
                "val_samples" => {
                    val_samples = v
                        .trim()
                        .parse()
                        .map_err(|_| CoreError::Config("bad val_samples"))?;
                }
                "test_samples" => {
                    test_samples = v
                        .trim()
                        .parse()
                        .map_err(|_| CoreError::Config("bad test_samples"))?;
                }
                "temporal_cutoff_train_max_sec" => {
                    cutoff = v
                        .trim()
                        .parse()
                        .map_err(|_| CoreError::Config("bad temporal_cutoff_train_max_sec"))?;
                }
                "grouping_rule" => {
                    rule = match v.trim() {
                        "event_group" => SplitGroupingRule::IncidentEventGroup,
                        "host_cluster" => SplitGroupingRule::HostSessionCluster,
                        "campaign_family" => SplitGroupingRule::MalwareCampaignFamily,
                        _ => return Err(CoreError::Config("unknown grouping_rule")),
                    };
                }
                _ => {}
            }
        }
        let m = Self {
            dataset_id,
            version,
            license_spdx,
            train_samples,
            val_samples,
            test_samples,
            temporal_cutoff_train_max_sec: cutoff,
        };
        m.validate_provenance()?;
        Ok((m, rule))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn dataset_manifest_validates_provenance_and_roundtrips_kv_text() {
        let m = DatasetManifest {
            dataset_id: "sylvode-sec-logs".to_string(),
            version: "0.1.0".to_string(),
            license_spdx: "Apache-2.0".to_string(),
            train_samples: 1024,
            val_samples: 128,
            test_samples: 128,
            temporal_cutoff_train_max_sec: 1_760_000_000,
        };
        let txt = m.to_kv_manifest_text(SplitGroupingRule::HostSessionCluster);
        let (parsed, rule) = DatasetManifest::parse_kv_manifest_text(&txt).unwrap();
        assert_eq!(parsed, m);
        assert_eq!(rule, SplitGroupingRule::HostSessionCluster);
        assert_eq!(parsed.total_declared_samples(), 1280);
    }
}
