//! Experimental Module Registry & A1 Re-entry Lineage Store (`B1.10`, Spec §13.5).
//!
//! Indexes verified experimental components by `(domain, task, device, evidence_digest)`,
//! preserves immutable acyclic DAG lineage (`parent_digest -> child_digest`) and explicit
//! rejection reasons, enables clean re-entry into A1 with a new parent digest while keeping
//! earlier generations intact and replayable, and strictly forbids auto-promoting unreviewed
//! artifacts to production or overwriting parent lineage.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use tensvode_model_ir::{is_valid_sha256_hex, sha256_hex};

use crate::diy_actions::{
    DiyActionError, DiyErrorCode, ResearchErrorCode, push_json_str, push_str_array,
};

/// Lifecycle state for a registered module in [`ModuleRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModuleLifecycleState {
    Experimental,
    ReviewedCandidate,
    ProductionApproved,
    Rejected,
    Revoked,
}

impl ModuleLifecycleState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Experimental => "experimental",
            Self::ReviewedCandidate => "reviewed_candidate",
            Self::ProductionApproved => "production_approved",
            Self::Rejected => "rejected",
            Self::Revoked => "revoked",
        }
    }
}

/// Multi-dimensional index key required by `B1.10`: `(domain, task, device, evidence_digest)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModuleIndexKey {
    pub domain: String,
    pub task: String,
    pub device: String,
    pub evidence_digest: String,
}

/// Immutable lineage record stored for each generation in [`ModuleRegistry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleLineageRecord {
    pub module_id: String,
    pub generation: u64,
    pub artifact_digest: String,
    pub parent_digest: Option<String>,
    pub domain: String,
    pub task: String,
    pub device: String,
    pub evidence_digest: String,
    pub state: ModuleLifecycleState,
    pub proposer: String,
    pub reviewed_by: Option<String>,
    pub approval_digest: Option<String>,
    pub rejection_reasons: Vec<String>,
    pub source_handoff_digest: Option<String>,
    pub registered_at_unix: u64,
}

impl ModuleLineageRecord {
    #[must_use]
    pub fn index_key(&self) -> ModuleIndexKey {
        ModuleIndexKey {
            domain: self.domain.clone(),
            task: self.task.clone(),
            device: self.device.clone(),
            evidence_digest: self.evidence_digest.clone(),
        }
    }

    #[must_use]
    pub fn to_canonical_json(&self) -> String {
        let mut out = String::with_capacity(384);
        out.push('{');
        out.push_str("\"approval_digest\":");
        match &self.approval_digest {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"artifact_digest\":");
        push_json_str(&mut out, &self.artifact_digest);
        out.push_str(",\"device\":");
        push_json_str(&mut out, &self.device);
        out.push_str(",\"domain\":");
        push_json_str(&mut out, &self.domain);
        out.push_str(",\"evidence_digest\":");
        push_json_str(&mut out, &self.evidence_digest);
        let _ = write!(out, ",\"generation\":{},\"module_id\":", self.generation);
        push_json_str(&mut out, &self.module_id);
        out.push_str(",\"parent_digest\":");
        match &self.parent_digest {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"proposer\":");
        push_json_str(&mut out, &self.proposer);
        let _ = write!(
            out,
            ",\"registered_at_unix\":{},\"rejection_reasons\":",
            self.registered_at_unix
        );
        push_str_array(&mut out, &self.rejection_reasons);
        out.push_str(",\"reviewed_by\":");
        match &self.reviewed_by {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"source_handoff_digest\":");
        match &self.source_handoff_digest {
            Some(v) => push_json_str(&mut out, v),
            None => out.push_str("null"),
        }
        out.push_str(",\"state\":");
        push_json_str(&mut out, self.state.as_str());
        out.push_str(",\"task\":");
        push_json_str(&mut out, &self.task);
        out.push('}');
        out
    }
}

/// Verified A1 re-entry descriptor linking a registered B1/A4 module as the parent for a new
/// generation while keeping every earlier generation immutable and replayable (`B1.10`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct A1ReentrySpec {
    pub reentry_id: String,
    pub source_artifact_digest: String,
    pub new_parent_digest: String,
    pub next_generation: u64,
    pub ancestor_chain: Vec<String>,
    pub prior_evidence_digest: String,
    pub domain: String,
    pub task: String,
    pub device: String,
}

/// Append-only acyclic DAG module registry (`B1.10`).
#[derive(Clone, Debug, Default)]
pub struct ModuleRegistry {
    records: BTreeMap<String, ModuleLineageRecord>,
    index: BTreeMap<ModuleIndexKey, Vec<String>>,
    children: BTreeMap<String, Vec<String>>,
}

impl ModuleRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a verified experimental (or explicitly rejected) component into the DAG.
    ///
    /// Strictly rejects:
    /// - Auto-promoting unreviewed artifacts directly to `ProductionApproved`.
    /// - Overwriting an existing `artifact_digest` (immutable parent lineage).
    /// - Missing parent digest, self-parent, or cyclic lineage.
    /// - Invalid 64-hex SHA-256 digests or empty metadata fields.
    pub fn register_experimental(
        &mut self,
        record: ModuleLineageRecord,
    ) -> Result<String, Box<DiyActionError>> {
        let req_id = format!("reg-{}", record.module_id);
        if record.module_id.trim().is_empty()
            || record.domain.trim().is_empty()
            || record.task.trim().is_empty()
            || record.device.trim().is_empty()
            || record.proposer.trim().is_empty()
        {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "module_id, domain, task, device, and proposer must be non-empty",
                "module.metadata",
                "non-empty registration fields",
                record.module_id,
                req_id,
                None,
            )));
        }
        if !is_valid_sha256_hex(&record.artifact_digest)
            || !is_valid_sha256_hex(&record.evidence_digest)
        {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "artifact_digest and evidence_digest must be 64-char lowercase SHA-256 hex",
                "module.digests",
                "64-char lowercase hex SHA-256",
                format!(
                    "artifact={} evidence={}",
                    record.artifact_digest, record.evidence_digest
                ),
                req_id,
                None,
            )));
        }
        if record.state == ModuleLifecycleState::ProductionApproved {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::PowerRevoked),
                "unreviewed experimental artifacts cannot be auto-promoted to production on registration",
                "module.state",
                "experimental | rejected",
                record.state.as_str(),
                req_id,
                Some(record.artifact_digest),
            )));
        }
        if record.state == ModuleLifecycleState::Rejected && record.rejection_reasons.is_empty() {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ReceiptIncomplete),
                "rejected modules must preserve explicit rejection_reasons",
                "module.rejection_reasons",
                "non-empty rejection_reasons",
                "[]",
                req_id,
                Some(record.artifact_digest),
            )));
        }
        if self.records.contains_key(&record.artifact_digest) {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ParentDependency),
                "cannot overwrite existing artifact_digest in immutable lineage DAG",
                "module.artifact_digest",
                "unique unseen artifact_digest",
                record.artifact_digest.clone(),
                req_id,
                Some(record.artifact_digest),
            )));
        }

        if let Some(ref parent) = record.parent_digest {
            if !is_valid_sha256_hex(parent) {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::InvalidRequest,
                    "parent_digest must be valid 64-char lowercase SHA-256 hex",
                    "module.parent_digest",
                    "64-char lowercase hex SHA-256",
                    parent.clone(),
                    req_id,
                    None,
                )));
            }
            if parent == &record.artifact_digest {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Compose(tensvode_core_error::ComposeErrorCode::GraphCycle),
                    "self-referential parent_digest creates lineage cycle",
                    "module.parent_digest",
                    "parent_digest != artifact_digest",
                    parent.clone(),
                    req_id,
                    Some(record.artifact_digest),
                )));
            }
            let Some(parent_rec) = self.records.get(parent) else {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Research(ResearchErrorCode::ParentDependency),
                    "parent_digest does not exist in ModuleRegistry",
                    "module.parent_digest",
                    "registered parent_digest",
                    parent.clone(),
                    req_id,
                    Some(record.artifact_digest),
                )));
            };
            if parent_rec.state == ModuleLifecycleState::Revoked {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Research(ResearchErrorCode::ArtifactRevoked),
                    "cannot derive child module from a revoked parent artifact",
                    "module.parent_digest",
                    "non-revoked parent artifact",
                    parent.clone(),
                    req_id,
                    Some(parent.clone()),
                )));
            }
            if record.generation <= parent_rec.generation {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Compose(tensvode_core_error::ComposeErrorCode::GraphCycle),
                    "child generation must strictly exceed parent generation",
                    "module.generation",
                    format!("> {}", parent_rec.generation),
                    record.generation.to_string(),
                    req_id,
                    Some(parent.clone()),
                )));
            }
            // Walk ancestors to verify strict DAG acyclicity.
            let mut cur = parent_rec.parent_digest.as_deref();
            let mut visited = BTreeSet::new();
            visited.insert(parent.as_str());
            while let Some(anc) = cur {
                if anc == record.artifact_digest || !visited.insert(anc) {
                    return Err(Box::new(DiyActionError::new(
                        DiyErrorCode::Compose(tensvode_core_error::ComposeErrorCode::GraphCycle),
                        "lineage DAG cycle detected while validating parent_digest",
                        "module.parent_digest",
                        "acyclic lineage DAG",
                        anc.to_string(),
                        req_id,
                        Some(record.artifact_digest),
                    )));
                }
                cur = self
                    .records
                    .get(anc)
                    .and_then(|r| r.parent_digest.as_deref());
            }
            self.children
                .entry(parent.clone())
                .or_default()
                .push(record.artifact_digest.clone());
        }

        let digest = record.artifact_digest.clone();
        let key = record.index_key();
        self.index.entry(key).or_default().push(digest.clone());
        self.records.insert(digest.clone(), record);
        Ok(digest)
    }

    /// Independent review transition (`Experimental -> ReviewedCandidate` or `Rejected`).
    /// Strictly rejects `SELF_REVIEW` (`reviewer == proposer`).
    pub fn review_candidate(
        &mut self,
        artifact_digest: &str,
        reviewer: &str,
        accepted: bool,
        reasons: Vec<String>,
    ) -> Result<(), Box<DiyActionError>> {
        let req_id = format!(
            "review-{}",
            &artifact_digest[..artifact_digest.len().min(12)]
        );
        let Some(rec) = self.records.get_mut(artifact_digest) else {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "artifact_digest not found in ModuleRegistry",
                "artifact_digest",
                "registered artifact_digest",
                artifact_digest,
                req_id,
                None,
            )));
        };
        if rec.state == ModuleLifecycleState::Revoked {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ArtifactRevoked),
                "cannot review a revoked artifact",
                "module.state",
                "non-revoked artifact",
                "revoked",
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        if reviewer.trim().is_empty() || reviewer.trim() == rec.proposer.trim() {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::SelfReview),
                "independent reviewer must differ from module proposer",
                "reviewer",
                format!("reviewer != {}", rec.proposer),
                reviewer,
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        if accepted {
            rec.state = ModuleLifecycleState::ReviewedCandidate;
            rec.reviewed_by = Some(reviewer.trim().to_string());
        } else {
            if reasons.is_empty() {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Research(ResearchErrorCode::ReceiptIncomplete),
                    "rejecting a candidate requires at least one explicit rejection reason",
                    "reasons",
                    "non-empty rejection reasons",
                    "[]",
                    req_id,
                    Some(artifact_digest.to_string()),
                )));
            }
            rec.state = ModuleLifecycleState::Rejected;
            rec.reviewed_by = Some(reviewer.trim().to_string());
            rec.rejection_reasons.extend(reasons);
        }
        Ok(())
    }

    /// Promotes a `ReviewedCandidate` to `ProductionApproved` ONLY with independent reviewer and
    /// explicit signed `approval_digest`. Unreviewed `Experimental` artifacts are rejected!
    pub fn promote_to_production(
        &mut self,
        artifact_digest: &str,
        approver: &str,
        approval_digest: &str,
    ) -> Result<(), Box<DiyActionError>> {
        let req_id = format!(
            "promote-{}",
            &artifact_digest[..artifact_digest.len().min(12)]
        );
        let Some(rec) = self.records.get_mut(artifact_digest) else {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "artifact_digest not found in ModuleRegistry",
                "artifact_digest",
                "registered artifact_digest",
                artifact_digest,
                req_id,
                None,
            )));
        };
        if rec.state == ModuleLifecycleState::Revoked {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ArtifactRevoked),
                "revoked artifact cannot be promoted to production",
                "module.state",
                "reviewed_candidate",
                "revoked",
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        if rec.state != ModuleLifecycleState::ReviewedCandidate {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::PowerRevoked),
                "only independently reviewed candidates may be promoted to production",
                "module.state",
                "reviewed_candidate",
                rec.state.as_str(),
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        if approver.trim().is_empty() || approver.trim() == rec.proposer.trim() {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::SelfReview),
                "production approver must differ from module proposer",
                "approver",
                format!("approver != {}", rec.proposer),
                approver,
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        if !is_valid_sha256_hex(approval_digest) {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ReceiptIncomplete),
                "production promotion requires a 64-hex approval_digest",
                "approval_digest",
                "64-char lowercase hex SHA-256",
                approval_digest,
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        rec.state = ModuleLifecycleState::ProductionApproved;
        rec.approval_digest = Some(approval_digest.to_string());
        Ok(())
    }

    /// Revokes an artifact and returns all transitive descendant digests impacted by revocation.
    pub fn revoke(
        &mut self,
        artifact_digest: &str,
        reason: &str,
    ) -> Result<Vec<String>, Box<DiyActionError>> {
        let req_id = format!(
            "revoke-{}",
            &artifact_digest[..artifact_digest.len().min(12)]
        );
        if reason.trim().is_empty() {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "revocation requires a non-empty reason",
                "reason",
                "non-empty revocation reason",
                "<empty>",
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        let Some(rec) = self.records.get_mut(artifact_digest) else {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "artifact_digest not found for revocation",
                "artifact_digest",
                "registered artifact_digest",
                artifact_digest,
                req_id,
                None,
            )));
        };
        rec.state = ModuleLifecycleState::Revoked;
        rec.rejection_reasons.push(format!("revoked: {reason}"));

        let mut affected = Vec::new();
        let mut queue = VecDeque::new();
        if let Some(kids) = self.children.get(artifact_digest) {
            for k in kids {
                queue.push_back(k.clone());
            }
        }
        let mut seen = BTreeSet::new();
        while let Some(d) = queue.pop_front() {
            if !seen.insert(d.clone()) {
                continue;
            }
            affected.push(d.clone());
            if let Some(kids) = self.children.get(&d) {
                for k in kids {
                    queue.push_back(k.clone());
                }
            }
        }
        Ok(affected)
    }

    /// Queries registered modules by `(domain, task, device, evidence_digest)`.
    #[must_use]
    pub fn query_by_key(
        &self,
        domain: &str,
        task: &str,
        device: &str,
        evidence_digest: &str,
    ) -> Vec<&ModuleLineageRecord> {
        let key = ModuleIndexKey {
            domain: domain.to_string(),
            task: task.to_string(),
            device: device.to_string(),
            evidence_digest: evidence_digest.to_string(),
        };
        self.index
            .get(&key)
            .map(|digests| digests.iter().filter_map(|d| self.records.get(d)).collect())
            .unwrap_or_default()
    }

    /// Fetches a single immutable lineage record by `artifact_digest`.
    #[must_use]
    pub fn get(&self, artifact_digest: &str) -> Option<&ModuleLineageRecord> {
        self.records.get(artifact_digest)
    }

    /// Returns the complete ordered ancestor lineage from generation 0 root to `artifact_digest`,
    /// proving earlier generations remain intact and replayable.
    pub fn lineage_chain(
        &self,
        artifact_digest: &str,
    ) -> Result<Vec<&ModuleLineageRecord>, Box<DiyActionError>> {
        let mut chain = Vec::new();
        let mut cur = Some(artifact_digest);
        let mut visited = BTreeSet::new();
        while let Some(d) = cur {
            if !visited.insert(d) {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Compose(tensvode_core_error::ComposeErrorCode::GraphCycle),
                    "cycle encountered while traversing lineage chain",
                    "lineage",
                    "acyclic parent chain",
                    d,
                    "lineage_chain",
                    Some(d.to_string()),
                )));
            }
            let Some(rec) = self.records.get(d) else {
                return Err(Box::new(DiyActionError::new(
                    DiyErrorCode::Research(ResearchErrorCode::ParentDependency),
                    "missing lineage node",
                    "artifact_digest",
                    "registered artifact_digest",
                    d,
                    "lineage_chain",
                    None,
                )));
            };
            chain.push(rec);
            cur = rec.parent_digest.as_deref();
        }
        chain.reverse();
        Ok(chain)
    }

    /// Cleanly re-enters a registered non-revoked module into stage A1 as a new parent digest
    /// for a subsequent experiment round, while preserving every prior generation replayably!
    pub fn reenter_as_a1_parent(
        &self,
        artifact_digest: &str,
        next_experiment_tag: &str,
    ) -> Result<A1ReentrySpec, Box<DiyActionError>> {
        let req_id = format!("reenter-{next_experiment_tag}");
        if next_experiment_tag.trim().is_empty() {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::InvalidRequest,
                "next_experiment_tag must be non-empty",
                "next_experiment_tag",
                "non-empty experiment tag",
                "<empty>",
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        let Some(rec) = self.records.get(artifact_digest) else {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ParentDependency),
                "source artifact_digest not registered",
                "artifact_digest",
                "registered artifact_digest",
                artifact_digest,
                req_id,
                None,
            )));
        };
        if matches!(
            rec.state,
            ModuleLifecycleState::Revoked | ModuleLifecycleState::Rejected
        ) {
            return Err(Box::new(DiyActionError::new(
                DiyErrorCode::Research(ResearchErrorCode::ArtifactRevoked),
                "revoked or rejected modules cannot re-enter A1 as active parents",
                "module.state",
                "experimental | reviewed_candidate | production_approved",
                rec.state.as_str(),
                req_id,
                Some(artifact_digest.to_string()),
            )));
        }
        let chain = self.lineage_chain(artifact_digest)?;
        let ancestor_chain: Vec<String> = chain.iter().map(|r| r.artifact_digest.clone()).collect();
        let seed_payload = format!(
            "tv-a1-reentry/v1|src={}|ev={}|gen={}|tag={}",
            rec.artifact_digest, rec.evidence_digest, rec.generation, next_experiment_tag
        );
        let new_parent_digest = sha256_hex(seed_payload.as_bytes());
        let reentry_id = format!("a1-reentry-{}", &new_parent_digest[..12]);
        Ok(A1ReentrySpec {
            reentry_id,
            source_artifact_digest: rec.artifact_digest.clone(),
            new_parent_digest,
            next_generation: rec.generation.saturating_add(1),
            ancestor_chain,
            prior_evidence_digest: rec.evidence_digest.clone(),
            domain: rec.domain.clone(),
            task: rec.task.clone(),
            device: rec.device.clone(),
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn hex_tag(label: &str) -> String {
        sha256_hex(label.as_bytes())
    }

    #[test]
    fn t_b1_10_pos() {
        let mut reg = ModuleRegistry::new();
        let gen0_digest = hex_tag("mod-gen0-weights");
        let ev0_digest = hex_tag("ev-gen0-dev");
        let gen0 = ModuleLineageRecord {
            module_id: "qwen4-code-gen0".to_string(),
            generation: 0,
            artifact_digest: gen0_digest.clone(),
            parent_digest: None,
            domain: "code".to_string(),
            task: "rust-fix".to_string(),
            device: "apple-m5-metal".to_string(),
            evidence_digest: ev0_digest.clone(),
            state: ModuleLifecycleState::Experimental,
            proposer: "autopilot-a".to_string(),
            reviewed_by: None,
            approval_digest: None,
            rejection_reasons: Vec::new(),
            source_handoff_digest: Some(hex_tag("handoff-0")),
            registered_at_unix: 1_760_000_000,
        };
        reg.register_experimental(gen0).unwrap();

        // Independent reviewer marks gen0 as reviewed candidate.
        reg.review_candidate(&gen0_digest, "verifier-b", true, Vec::new())
            .unwrap();
        assert_eq!(
            reg.get(&gen0_digest).unwrap().state,
            ModuleLifecycleState::ReviewedCandidate
        );

        // Clean A1 re-entry produces a distinct new parent digest for round 2 while keeping gen0 intact.
        let reentry = reg
            .reenter_as_a1_parent(&gen0_digest, "round-2-prune-width")
            .unwrap();
        assert_ne!(reentry.new_parent_digest, gen0_digest);
        assert_eq!(reentry.next_generation, 1);
        assert_eq!(reentry.ancestor_chain, vec![gen0_digest.clone()]);

        // Register round-2 child referencing gen0 as immutable parent.
        let ev1_digest = hex_tag("ev-gen1-dev");
        let gen1 = ModuleLineageRecord {
            module_id: "qwen4-code-gen1".to_string(),
            generation: reentry.next_generation,
            artifact_digest: reentry.new_parent_digest.clone(),
            parent_digest: Some(gen0_digest.clone()),
            domain: reentry.domain.clone(),
            task: reentry.task.clone(),
            device: reentry.device.clone(),
            evidence_digest: ev1_digest.clone(),
            state: ModuleLifecycleState::Experimental,
            proposer: "autopilot-a".to_string(),
            reviewed_by: None,
            approval_digest: None,
            rejection_reasons: Vec::new(),
            source_handoff_digest: Some(hex_tag("handoff-1")),
            registered_at_unix: 1_760_001_000,
        };
        reg.register_experimental(gen1).unwrap();

        // Query by exact (domain, task, device, evidence_digest) and replay full ancestry!
        let found_gen0 = reg.query_by_key("code", "rust-fix", "apple-m5-metal", &ev0_digest);
        assert_eq!(found_gen0.len(), 1);
        assert_eq!(found_gen0[0].artifact_digest, gen0_digest);
        let found_gen1 = reg.query_by_key("code", "rust-fix", "apple-m5-metal", &ev1_digest);
        assert_eq!(found_gen1.len(), 1);

        let chain = reg.lineage_chain(&reentry.new_parent_digest).unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].artifact_digest, gen0_digest);
        assert_eq!(chain[1].artifact_digest, reentry.new_parent_digest);
    }

    #[test]
    fn t_b1_10_neg() {
        let mut reg = ModuleRegistry::new();
        let d0 = hex_tag("neg-gen0");
        let ev = hex_tag("neg-ev");

        // 1. Reject auto-promoting unreviewed artifact directly to ProductionApproved on registration!
        let auto_prod = ModuleLineageRecord {
            module_id: "sneaky-prod".to_string(),
            generation: 0,
            artifact_digest: d0.clone(),
            parent_digest: None,
            domain: "code".to_string(),
            task: "patch".to_string(),
            device: "cpu".to_string(),
            evidence_digest: ev.clone(),
            state: ModuleLifecycleState::ProductionApproved,
            proposer: "worker-1".to_string(),
            reviewed_by: None,
            approval_digest: None,
            rejection_reasons: Vec::new(),
            source_handoff_digest: None,
            registered_at_unix: 1_760_000_000,
        };
        let err_auto = reg.register_experimental(auto_prod).unwrap_err();
        assert_eq!(
            err_auto.code,
            DiyErrorCode::Research(ResearchErrorCode::PowerRevoked)
        );

        // Register cleanly as Experimental.
        let valid_gen0 = ModuleLineageRecord {
            module_id: "base-gen0".to_string(),
            generation: 0,
            artifact_digest: d0.clone(),
            parent_digest: None,
            domain: "code".to_string(),
            task: "patch".to_string(),
            device: "cpu".to_string(),
            evidence_digest: ev.clone(),
            state: ModuleLifecycleState::Experimental,
            proposer: "worker-1".to_string(),
            reviewed_by: None,
            approval_digest: None,
            rejection_reasons: Vec::new(),
            source_handoff_digest: None,
            registered_at_unix: 1_760_000_000,
        };
        reg.register_experimental(valid_gen0.clone()).unwrap();

        // 2. Reject promoting unreviewed Experimental module directly to production!
        let err_unrev = reg
            .promote_to_production(&d0, "approver-2", &hex_tag("sig"))
            .unwrap_err();
        assert_eq!(
            err_unrev.code,
            DiyErrorCode::Research(ResearchErrorCode::PowerRevoked)
        );

        // 3. Reject self-review (reviewer == proposer)!
        let err_self = reg
            .review_candidate(&d0, "worker-1", true, Vec::new())
            .unwrap_err();
        assert_eq!(
            err_self.code,
            DiyErrorCode::Research(ResearchErrorCode::SelfReview)
        );

        // 4. Reject overwriting existing parent lineage digest!
        let overwrite = ModuleLineageRecord {
            module_id: "overwrite-parent".to_string(),
            generation: 1,
            artifact_digest: d0.clone(),
            parent_digest: None,
            ..valid_gen0.clone()
        };
        let err_ow = reg.register_experimental(overwrite).unwrap_err();
        assert_eq!(
            err_ow.code,
            DiyErrorCode::Research(ResearchErrorCode::ParentDependency)
        );

        // 5. Reject revoking parent and attempting re-entry!
        let affected = reg.revoke(&d0, "evidence retracted").unwrap();
        assert!(affected.is_empty());
        let err_rev = reg.reenter_as_a1_parent(&d0, "round-2").unwrap_err();
        assert_eq!(
            err_rev.code,
            DiyErrorCode::Research(ResearchErrorCode::ArtifactRevoked)
        );
    }
}
