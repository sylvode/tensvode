//! Full candidate freeze manifest (`U28`, `candidate-manifest.json`).
//!
//! Records workspace commit, Rust toolchain (`1.100.1`), default-off safety switches
//! (`auto_activate = false`, `allow_generated_code = false`), and honest per-item status
//! separating `code_complete`, `scope_verified`, and `blocked_missing_device`.

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

pub const TV_CANDIDATE_MANIFEST_SCHEMA_V1: &str = "tv.tune.candidate_manifest.v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateItemStatus {
    CodeComplete,
    ScopeVerified,
    BlockedMissingDevice,
    NotExecuted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateWorkItemEntry {
    pub id: String,
    pub area: String,
    pub status: CandidateItemStatus,
    pub evidence_file: String,
    pub notes: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateFreezeManifest {
    pub schema: String,
    pub git_commit: String,
    pub rust_version: String,
    pub context_baseline_tokens: u64,
    pub default_auto_activate: bool,
    pub default_allow_generated_code: bool,
    pub default_allow_fallback: bool,
    pub items: Vec<CandidateWorkItemEntry>,
}

impl CandidateFreezeManifest {
    pub fn validate(&self) -> CoreResult<()> {
        if self.schema != TV_CANDIDATE_MANIFEST_SCHEMA_V1 {
            return Err(CoreError::Config("unexpected candidate manifest schema"));
        }
        if self.git_commit.trim().is_empty() {
            return Err(CoreError::Config("git_commit must be non-empty"));
        }
        if self.context_baseline_tokens < 1_048_576 {
            return Err(CoreError::Config(
                "context_baseline_tokens below mandatory 1M baseline",
            ));
        }
        if self.default_auto_activate
            || self.default_allow_generated_code
            || self.default_allow_fallback
        {
            return Err(CoreError::Config(
                "default governance switches must remain fail-closed (false)",
            ));
        }
        if self.items.is_empty() {
            return Err(CoreError::Config(
                "candidate manifest items must be non-empty",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u28_enforces_default_off_switches_and_1m_baseline() {
        let mut m = CandidateFreezeManifest {
            schema: TV_CANDIDATE_MANIFEST_SCHEMA_V1.to_string(),
            git_commit: "43d6362".to_string(),
            rust_version: env!("CARGO_PKG_RUST_VERSION").to_string(),
            context_baseline_tokens: 1_048_576,
            default_auto_activate: false,
            default_allow_generated_code: false,
            default_allow_fallback: false,
            items: vec![CandidateWorkItemEntry {
                id: "U28".into(),
                area: "freeze".into(),
                status: CandidateItemStatus::ScopeVerified,
                evidence_file: "candidate-manifest.json".into(),
                notes: "unit verified".into(),
            }],
        };
        m.validate().unwrap();
        assert_eq!(m.rust_version, "1.100.1");

        m.default_auto_activate = true;
        assert!(m.validate().is_err());
    }
}
