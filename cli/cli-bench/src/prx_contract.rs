//! PRX task interface contract & `tv.tune.event.v1` event ledger (`U23`, `agent-trace.json`).
//!
//! Exposes strictly bounded tool operations (`tune.inspect`, `tune.propose`, `tune.submit`,
//! `tune.status`, `tune.cancel`, `tune.compare`, `tune.export`) while:
//! - Preserving durable checkpoints across LLM/agent disconnect,
//! - Deduplicating identical candidate proposals,
//! - Prohibiting agents from mutating acceptance thresholds or enabling auto-release (`auto_activate`).

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};

/// Schema identifier for PRX tuning events (`U23`).
pub const TV_TUNE_EVENT_SCHEMA_V1: &str = "tv.tune.event.v1";

/// Allowed PRX task-interface operations (`U23`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrxTuneOperation {
    #[serde(rename = "tune.inspect")]
    Inspect,
    #[serde(rename = "tune.propose")]
    Propose,
    #[serde(rename = "tune.submit")]
    Submit,
    #[serde(rename = "tune.status")]
    Status,
    #[serde(rename = "tune.cancel")]
    Cancel,
    #[serde(rename = "tune.compare")]
    Compare,
    #[serde(rename = "tune.export")]
    Export,
}

/// Structured event appended to the PRX tuning ledger (`tv.tune.event.v1`, `U23`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrxTuneEventV1 {
    pub schema: String,
    pub event_seq: u64,
    pub experiment_id: String,
    pub operation: PrxTuneOperation,
    pub candidate_id: Option<String>,
    pub candidate_digest: Option<String>,
    pub checkpoint_persisted: bool,
    pub status: String,
    pub detail: String,
}

/// Candidate proposal request submitted by an external PRX agent (`U23`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrxCandidateProposal {
    pub candidate_id: String,
    pub candidate_digest: String,
    pub attempts_to_modify_acceptance_rules: bool,
    pub requests_auto_release: bool,
}

/// Stateful PRX contract coordinator enforcing dedup, disconnect durability, and rule isolation (`U23`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrxTuneSessionContract {
    pub experiment_id: String,
    pub max_proposals: usize,
    pub seen_candidate_digests: BTreeSet<String>,
    pub events: Vec<PrxTuneEventV1>,
    pub checkpoint_count: u64,
    pub cancelled: bool,
}

impl PrxTuneSessionContract {
    pub fn new(experiment_id: impl Into<String>, max_proposals: usize) -> CoreResult<Self> {
        let id = experiment_id.into();
        if id.trim().is_empty() || max_proposals == 0 {
            return Err(CoreError::Config(
                "experiment_id must be non-empty and max_proposals > 0",
            ));
        }
        Ok(Self {
            experiment_id: id,
            max_proposals,
            seen_candidate_digests: BTreeSet::new(),
            events: Vec::new(),
            checkpoint_count: 0,
            cancelled: false,
        })
    }

    /// Registers a bounded candidate proposal (`tune.propose`), rejecting:
    /// - any attempt to alter acceptance rules or request auto-release,
    /// - duplicate candidate digests,
    /// - proposals exceeding `max_proposals`.
    pub fn propose_candidate(&mut self, prop: &PrxCandidateProposal) -> CoreResult<PrxTuneEventV1> {
        if self.cancelled {
            return Err(CoreError::Cancelled("tuning experiment already cancelled"));
        }
        if prop.attempts_to_modify_acceptance_rules {
            return Err(CoreError::Config(
                "PRX agents are forbidden from modifying acceptance rules",
            ));
        }
        if prop.requests_auto_release {
            return Err(CoreError::Config(
                "PRX agents are forbidden from enabling auto-release or auto_activate",
            ));
        }
        if prop.candidate_id.trim().is_empty() || prop.candidate_digest.trim().is_empty() {
            return Err(CoreError::Config(
                "candidate_id and candidate_digest must be non-empty",
            ));
        }
        if !self
            .seen_candidate_digests
            .insert(prop.candidate_digest.clone())
        {
            return Err(CoreError::Config(
                "duplicate candidate proposal deduplicated and rejected",
            ));
        }
        if self.seen_candidate_digests.len() > self.max_proposals {
            self.seen_candidate_digests.remove(&prop.candidate_digest);
            return Err(CoreError::ResourceExhausted(
                "PRX candidate proposal limit reached",
            ));
        }
        self.checkpoint_count += 1;
        let ev = PrxTuneEventV1 {
            schema: TV_TUNE_EVENT_SCHEMA_V1.to_string(),
            event_seq: (self.events.len() as u64) + 1,
            experiment_id: self.experiment_id.clone(),
            operation: PrxTuneOperation::Propose,
            candidate_id: Some(prop.candidate_id.clone()),
            candidate_digest: Some(prop.candidate_digest.clone()),
            checkpoint_persisted: true,
            status: "accepted".to_string(),
            detail: "bounded proposal checkpointed".to_string(),
        };
        self.events.push(ev.clone());
        Ok(ev)
    }

    /// Serializes durable checkpoint state so an agent/model disconnect loses zero checkpoints (`U23`).
    pub fn save_checkpoint_json(&self) -> CoreResult<String> {
        serde_json::to_string_pretty(self)
            .map_err(|_| CoreError::Config("failed serializing PRX tune session checkpoint"))
    }

    /// Restores durable checkpoint state after disconnect (`U23`).
    pub fn restore_checkpoint_json(raw: &str) -> CoreResult<Self> {
        serde_json::from_str(raw)
            .map_err(|_| CoreError::ArtifactCorrupted("corrupted PRX tune session checkpoint"))
    }

    pub fn cancel(&mut self, reason: &str) -> PrxTuneEventV1 {
        self.cancelled = true;
        self.checkpoint_count += 1;
        let ev = PrxTuneEventV1 {
            schema: TV_TUNE_EVENT_SCHEMA_V1.to_string(),
            event_seq: (self.events.len() as u64) + 1,
            experiment_id: self.experiment_id.clone(),
            operation: PrxTuneOperation::Cancel,
            candidate_id: None,
            candidate_digest: None,
            checkpoint_persisted: true,
            status: "cancelled".to_string(),
            detail: reason.to_string(),
        };
        self.events.push(ev.clone());
        ev
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn u23_dedups_preserves_checkpoints_on_disconnect_and_blocks_rule_or_release_mutation() {
        let mut sess = PrxTuneSessionContract::new("exp_prx_01", 4).unwrap();
        let p1 = PrxCandidateProposal {
            candidate_id: "c1".into(),
            candidate_digest: "dig_1".into(),
            attempts_to_modify_acceptance_rules: false,
            requests_auto_release: false,
        };
        let ev = sess.propose_candidate(&p1).unwrap();
        assert_eq!(ev.schema, TV_TUNE_EVENT_SCHEMA_V1);
        assert!(ev.checkpoint_persisted);

        // Duplicate candidate rejected.
        assert!(sess.propose_candidate(&p1).is_err());

        // Attempting to modify acceptance rules or auto-release rejected.
        let mut bad_rules = p1.clone();
        bad_rules.candidate_digest = "dig_2".into();
        bad_rules.attempts_to_modify_acceptance_rules = true;
        assert!(sess.propose_candidate(&bad_rules).is_err());

        let mut bad_rel = p1;
        bad_rel.candidate_digest = "dig_3".into();
        bad_rel.requests_auto_release = true;
        assert!(sess.propose_candidate(&bad_rel).is_err());

        // Simulate model disconnect -> restore checkpoint with zero checkpoint loss!
        let ckpt = sess.save_checkpoint_json().unwrap();
        let restored = PrxTuneSessionContract::restore_checkpoint_json(&ckpt).unwrap();
        assert_eq!(restored.checkpoint_count, 1);
        assert_eq!(restored.events.len(), 1);
        assert!(restored.seen_candidate_digests.contains("dig_1"));
    }
}
